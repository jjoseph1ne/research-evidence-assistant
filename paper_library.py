"""Version-pinned, explicitly approved arXiv HTML import into a local library.

Imported documents are local only and never packaged into the demo. Restart the
research app after import. Built-in historical fixtures remain unchanged.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.error import HTTPError, URLError
from urllib.request import Request

from discovery import normalize_id, fetch_public
from discovery_plan import read_report

ROOT = Path(__file__).resolve().parent / 'dynamic_papers'
MAX_HTML = 20 * 1024 * 1024
MAX_RECORD = 512 * 1024


def version_id(value):
    identifier = normalize_id(value)
    if not re.search(r'v[1-9]\d*$', identifier):
        raise ValueError('Exact arXiv version required, e.g. 2512.05076v2')
    return identifier


def key_for(identifier):
    return 'arxiv-' + version_id(identifier).replace('/', '-')


class Identity(HTMLParser):
    """Read the arXiv document watermark and document title, not bibliography IDs."""
    def __init__(self):
        super().__init__()
        self.active = None
        self.values = {'watermark': [], 'title': [], 'license': []}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'div' and attrs.get('id') == 'watermark-tr':
            self.active = ('watermark', 'div')
        elif tag == 'title':
            self.active = ('title', 'title')
        elif tag == 'a' and attrs.get('id') == 'license-tr':
            self.active = ('license', 'a')

    def handle_endtag(self, tag):
        if self.active and tag == self.active[1]:
            self.active = None

    def handle_data(self, data):
        if self.active:
            self.values[self.active[0]].append(data)

    def result(self):
        return {k: ' '.join(' '.join(v).split()) for k, v in self.values.items()}


def inspect_html(raw, identifier, expected_title=None):
    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_HTML:
        raise ValueError('Empty or oversized arXiv HTML')
    # Lazy import avoids a cycle when lesson_01 loads the local library.
    from lesson_01 import Paragraphs, Tables
    text = raw.decode('utf-8', errors='strict')
    identity = Identity()
    identity.feed(text)
    meta = identity.result()
    if not re.match(r'^arXiv:' + re.escape(identifier) + r'(?:\s|$)', meta['watermark']):
        raise ValueError('HTML watermark does not verify the requested arXiv version')
    if not meta['title'] or len(meta['title']) > 1000:
        raise ValueError('HTML title is absent or oversized')
    if expected_title and ' '.join(expected_title.split()).casefold() != meta['title'].casefold():
        raise ValueError('HTML title does not match selected metadata; inspect manually')
    if not meta['license'].startswith('License:'):
        raise ValueError('HTML license notice missing; inspect source before importing')
    p, t = Paragraphs(include_appendix=True), Tables()
    p.feed(text)
    t.feed(text)
    if len(p.rows) < 5:
        raise ValueError('HTML has fewer than five searchable paragraphs; PDF processing is pending')
    ids = [i for i, _ in p.rows + t.rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate evidence locators; import rejected')
    return {'title': meta['title'], 'license_notice': meta['license'],
            'paragraph_count': len(p.rows), 'table_or_equation_count': len(t.rows),
            'artifact_sha256': hashlib.sha256(raw).hexdigest()}


def selected_metadata(report, identifier):
    # A screened report wraps the original discovery report. Screen labels do not
    # authorize any download. The caller still explicitly selects the exact ID.
    report = report.get('source_report', report)
    if report.get('provider') != 'arxiv' or report.get('schema_version') != 1:
        raise ValueError('Expected arXiv discovery report')
    matches = [v for c in report['candidates'] for k, v in c['versions'].items() if k == identifier]
    if len(matches) != 1 or matches[0].get('arxiv_id_versioned') != identifier:
        raise ValueError('Selected version is absent or ambiguous in the report')
    record = matches[0]
    if not isinstance(record.get('title'), str) or not record['title'].strip():
        raise ValueError('Missing selected title')
    return {'title': record['title'], 'authors': record.get('authors', []),
            'published': record.get('published'), 'updated': record.get('updated'),
            'doi': record.get('doi'), 'question': report['question'],
            'occurrences': record.get('occurrences', [])}


def import_paper(identifier, *, approve=False, report=None, root=ROOT, fetch=fetch_public):
    if approve is not True:
        raise ValueError('Explicit human approval of the public paper is required')
    identifier = version_id(identifier)
    key = key_for(identifier)
    root = Path(root)
    target = root / key
    if target.exists() or target.is_symlink():
        raise ValueError('This exact paper version is already registered; no overwrite')
    meta = selected_metadata(report, identifier) if report is not None else None
    url = 'https://arxiv.org/html/' + identifier
    request = Request(url, headers={'User-Agent': 'ResearchEvidenceAssistant/1.0'})
    try:
        with fetch(request, timeout=30) as response:
            raw = response.read(MAX_HTML + 1)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise RuntimeError('Versioned arXiv HTML unavailable; no evidence imported. PDF worker is pending.') from exc
    facts = inspect_html(raw, identifier, meta['title'] if meta else None)
    record = {**facts, 'schema_version': 1, 'id': key, 'arxiv_id_versioned': identifier,
              'arxiv_id': re.sub(r'v\d+$', '', identifier), 'url': url,
              'document_status': 'parsed_html', 'coverage': 'searchable_html_paragraphs_and_tables_only',
              'approved_at': datetime.now(timezone.utc).isoformat(), 'selection': 'explicit_human',
              'discovery_metadata': meta}
    encoded = json.dumps(record, ensure_ascii=False, indent=2).encode('utf-8')
    if len(encoded) > MAX_RECORD:
        raise ValueError('Import provenance record exceeds size limit')
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink():
        raise ValueError('Refusing symlink library')
    # Atomic per-version directory publication; a failed import leaves no usable record.
    with tempfile.TemporaryDirectory(prefix='.import-', dir=root) as temp:
        staged = Path(temp) / key
        staged.mkdir()
        (staged / 'paper.html').write_bytes(raw)
        (staged / 'record.json').write_bytes(encoded)
        if target.exists() or target.is_symlink():
            raise ValueError('This exact version is already registered')
        os.rename(staged, target)
    return record


def load_imports(root=ROOT):
    root = Path(root)
    if root.is_symlink():
        raise ValueError('Refusing symlink library')
    if not root.exists():
        return {}
    records = {}
    for folder in sorted(root.glob('arxiv-*')):
        record_path, artifact = folder / 'record.json', folder / 'paper.html'
        if folder.is_symlink() or record_path.is_symlink() or artifact.is_symlink():
            raise ValueError('Symlink in dynamic paper library')
        if record_path.stat().st_size > MAX_RECORD or artifact.stat().st_size > MAX_HTML:
            raise ValueError('Oversized local paper record or artifact')
        record = json.loads(record_path.read_text(encoding='utf-8'))
        identifier = version_id(record['arxiv_id_versioned'])
        if (folder.name != key_for(identifier) or record['id'] != folder.name or
                record['url'] != 'https://arxiv.org/html/' + identifier or
                record.get('selection') != 'explicit_human' or record.get('document_status') != 'parsed_html' or
                record['artifact_sha256'] != hashlib.sha256(artifact.read_bytes()).hexdigest()):
            raise ValueError(f'Invalid or changed paper artifact: {folder.name}')
        records[folder.name] = {**record, 'path': artifact}
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('import')
    p.add_argument('identifier')
    p.add_argument('--report')
    p.add_argument('--approve', action='store_true', required=True,
                   help='Confirm this exact public paper version and local-only research use')
    sub.add_parser('list')
    args = parser.parse_args()
    try:
        if args.action == 'import':
            result = import_paper(args.identifier, approve=args.approve,
                                  report=read_report(args.report) if args.report else None)
        else:
            result = {k: {n: v for n, v in r.items() if n != 'path'} for k, r in load_imports().items()}
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f'Library operation failed: {exc}\n')


if __name__ == '__main__':
    main()
