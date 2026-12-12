"""Local browser discovery sessions. Public requests require explicit confirmation.

Plans and results stay server-side; a browser cannot substitute query text or
metadata during approval. Saved reports are local and ignored by Git.
"""
from collections import OrderedDict
import json
from pathlib import Path
import threading
import time
from uuid import uuid4

from discovery import discover
from generic_planning import validate_saved_plan
from readiness.schema import canonical_hash
from discovery_plan import plan_queries, screen_report, MAX_REPORT
from paper_library import ROOT, import_paper, load_imports, version_id


class DiscoveryWorkspace:
    def __init__(self, papers, *, root=ROOT, reports=None, search_fn=discover, import_fn=import_paper):
        self.papers = papers
        self.root = Path(root)
        self.reports = Path(reports) if reports is not None else ROOT.parent / 'reports' / 'discovery_sessions'
        self.search_fn = search_fn
        self.import_fn = import_fn
        self.sessions = OrderedDict()
        self.lock = threading.RLock()

    def _session(self, token):
        if not isinstance(token, str) or token not in self.sessions:
            raise ValueError('Search plan is invalid. Generate a new one.')
        session = self.sessions[token]
        if time.monotonic() - session['created'] > 1800:
            del self.sessions[token]
            raise ValueError('Search plan has expired. Generate a new one.')
        return session

    def plan(self, body, *, proposed=None):
        limit = body.get('limit', 10)
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError('Choose 1–20 results per query.')
        plan = (validate_saved_plan(proposed) if proposed is not None else
                plan_queries(body.get('question'), body.get('concepts')))
        binding = canonical_hash({'plan': plan, 'limit': limit})
        token = uuid4().hex
        with self.lock:
            self.sessions[token] = {'created':time.monotonic(), 'plan':plan, 'limit':limit, 'report':None, 'hash':binding, 'bound':body.get('bound') is True}
            while len(self.sessions) > 8:
                self.sessions.popitem(last=False)
        return {'session_id':token, 'plan':plan, 'limit':limit, 'plan_hash':binding}

    def _save_report(self, token, report):
        raw = json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8")
        if len(raw) > MAX_REPORT:
            raise ValueError("Search report too large. Reduce the results per query.")
        self.reports.mkdir(parents=True, exist_ok=True)
        path = self.reports / (token + ".json")
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)

    def search(self, body):
        if body.get('approve_public_query') is not True:
            raise ValueError('Approve the public queries before searching.')
        with self.lock:
            session = self._session(body.get('session_id'))
            if session['bound'] and (body.get('plan_hash') != session['hash'] or
                    canonical_hash({'plan': session['plan'], 'limit': session['limit']}) != session['hash']):
                raise ValueError('Search consent does not match the preview')
            if session['report'] is not None:
                return {'session_id':body['session_id'], 'report':session['report']}
            plan = session['plan']
            report = screen_report(self.search_fn(plan['question'], plan['queries'], limit=session['limit']))
            report['plan'] = plan
            self._save_report(body['session_id'], report)
            session['report'] = report
            return {'session_id':body['session_id'], 'report':report}

    def decision(self, body):
        from datetime import datetime, timezone
        from copy import deepcopy
        identifier = version_id(body.get('versioned_id'))
        decision, reason = body.get('decision'), body.get('reason', '')
        if decision not in ('exclude', 'pending') or not isinstance(reason,str) or len(reason)>500:
            raise ValueError('Invalid screening decision or reason.')
        if decision == 'exclude' and not reason.strip():
            raise ValueError('Enter an exclusion reason.')
        with self.lock:
            session = self._session(body.get('session_id'))
            if session['report'] is None:
                raise ValueError('Run the search first.')
            report = deepcopy(session['report'])
            item = next((r for r in report['screening'] if r['versioned_id']==identifier),None)
            if item is None:
                raise ValueError('The selected version is outside these search results.')
            if item.get('human_decision', None) and item['human_decision']['decision']=='imported':
                raise ValueError('An imported version cannot be overwritten.')
            item['human_decision'] = {'decision':decision,'reason':reason.strip(),'at':datetime.now(timezone.utc).isoformat()}
            self._save_report(body['session_id'], report)
            session['report'] = report
            return {'report':report}

    def import_selected(self, body):
        if body.get('approve') is not True:
            raise ValueError('Approve the selected version for local research.')
        identifier = version_id(body.get('versioned_id'))
        with self.lock:
            if body.get('session_id') is not None:
                session = self._session(body['session_id'])
                report = session['report']
                if report is None:
                    raise ValueError('Run the search first.')
                item = next((r for r in report['screening'] if r['versioned_id']==identifier),None)
                if item is None:
                    raise ValueError('The selected version is outside these search results.')
                if (item.get('human_decision') or {}).get('decision') == 'exclude':
                    raise ValueError('Undo the exclusion first.')
            else:
                report = None  # Explicit direct version import, separate from discovery.
            record = self.import_fn(identifier, approve=True, report=report, root=self.root)
            imported = load_imports(self.root)
            # Existing mappings are shared by lesson_01 and the live harness.
            # Add verified records only; never replace the dictionary object.
            for key, value in imported.items():
                if key in self.papers and self.papers[key].get('artifact_sha256') != value['artifact_sha256']:
                    raise ValueError('The loaded paper version changed. Library update stopped.')
            self.papers.update(imported)
            if report is not None:
                from copy import deepcopy
                from datetime import datetime, timezone
                updated = deepcopy(report)
                item = next(r for r in updated['screening'] if r['versioned_id']==identifier)
                item['human_decision'] = {'decision':'imported','reason':'Explicit exact-version local import','at':datetime.now(timezone.utc).isoformat()}
                self._save_report(body['session_id'], updated)
                session['report'] = updated
                report = updated
            return {'paper':record, 'report':report, 'scope_status':'selected_exact_version_for_local_library'}

    def library(self):
        with self.lock:
            return [{'id':key, 'title':value['title'],
                     'document_status':value.get('document_status','builtin_html'),
                     **{field:value[field] for field in ('arxiv_id_versioned','coverage','artifact_sha256','license_notice','url') if field in value}}
                    for key,value in self.papers.items()]
