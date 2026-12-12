"""Transparent, bounded query planning and abstract screening (no model calls).

The automatic profile is intentionally limited to camera/time control in video
world models. Other research questions require researcher-supplied concepts.
Screening suggestions never authorize imports or scientific claims.
"""
import argparse
import json
from pathlib import Path
import re

from discovery import discover, normalize_id, DiscoveryError

CAMERA = re.compile(r'\bcamera\b|\bviewpoints?\b|\bcamera poses?\b', re.I)
TIME = re.compile(r'\b(?:time|temporal|retiming|retime|scene dynamics|animation time|bullet[- ]time|slow motion|reverse playback)\b', re.I)
VIDEO = re.compile(r'\b(?:video|world models?|4d|generative)\b', re.I)
INDEPENDENCE = re.compile(r'\b(?:decoupl\w*|independen\w*|separat\w*)\b', re.I)
RESTORATION = re.compile(r'\b(?:deblurring|denoising|restoration|super.resolution)\b', re.I)
CONTROL = re.compile(r'\b(?:control\w*|controllab\w*|conditioning|conditioned|trajectory|trajectories|viewpoint)\b', re.I)
NEGATIVE = re.compile(r'\b(?:not|never|cannot|can not|fail\w*|lack\w*|unable|without|limitation\w*|existing methods|prior work|fundamentally couple)\b', re.I)
# A separate screening version preserves the original search-profile identity.
SCREENING_RULE_VERSION = 'camera_time_screen_v2'
# Alternative terminology in world models. Keep these as narrow, sentence-level
# matches; generic co-occurrence of time and camera is insufficient.
INDEPENDENT_AXES = re.compile(r'\bindependently\s+(?:specified|controlled|selected|conditioned)\s+(?:times?\s+and\s+viewpoints?|viewpoints?\s+and\s+times?)\b', re.I)
STATE_DECOUPLING = re.compile(r'\b(?:separat\w*|decoupl\w*|disentangl\w*)\s+(?:the\s+)?scene[- ]state evolution\s+from\s+camera[- ]dependent observation\b', re.I)
EVENT_REFERENCES = re.compile(r'\bcamera,?\s+and\s+event[- ]time references\b', re.I)
TRANSFER_CAMERA = re.compile(r'\btemporal transfer\s*\(camera movement[^)]*\)', re.I)
PROFILE = 'camera_time_video_v1'
MAX_REPORT = 4 * 1024 * 1024


def profile_for(question):
    if not isinstance(question, str) or not 5 <= len(question.strip()) <= 500:
        raise ValueError('Research question must contain 5–500 characters')
    return PROFILE if CAMERA.search(question) and TIME.search(question) and VIDEO.search(question) else None


def plan_queries(question, concepts=None):
    profile = profile_for(question)
    if concepts is not None:
        if not isinstance(concepts, (list, tuple)) or not 2 <= len(concepts) <= 5:
            raise ValueError('Supply 2–5 explicit English search concepts')
        if any(not isinstance(c, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 -]{1,59}', c.strip()) for c in concepts):
            raise ValueError('Concepts must be plain English words or phrases (2–60 characters)')
        queries = [' AND '.join(f'all:"{c.strip()}"' for c in concepts)]
        method = 'researcher_concepts'
    elif profile:
        # Scope-preserving vocabulary variants, not named-paper lookups.
        queries = [
            '(cat:cs.CV OR cat:cs.AI OR cat:cs.GR) AND (ti:decoupled OR abs:decouple OR abs:independently) AND (ti:camera OR abs:camera) AND (ti:time OR abs:"temporal control" OR abs:"scene dynamics") AND (abs:"video generation" OR abs:"video diffusion" OR abs:"world model")',
            '(cat:cs.CV OR cat:cs.GR) AND (all:"animation time" OR all:"world time" OR all:retiming OR all:"bullet time") AND (all:"camera control" OR all:"camera pose" OR all:"camera trajectory") AND (all:video OR all:"world model")',
            '(cat:cs.CV OR cat:cs.AI OR cat:cs.GR) AND (abs:"independent control" OR abs:"separate control" OR abs:"temporal control") AND (abs:"camera motion" OR abs:"camera viewpoint" OR abs:"camera trajectories") AND (abs:"video generation" OR abs:"video diffusion" OR abs:"world model")'
        ]
        method = PROFILE
    else:
        raise ValueError('No supported automatic query profile for this question; provide explicit --concept terms or use discovery.py --query')
    return {'question': question.strip(), 'method': method, 'profile': profile,
            'queries': list(dict.fromkeys(queries)), 'scope_status': 'not_approved',
            'query_status': 'proposed_requires_public_query_confirmation'}


def screen_record(question, record):
    profile = profile_for(question)
    if not isinstance(record, dict) or not isinstance(record.get('title'), str) or not isinstance(record.get('abstract'), str):
        raise ValueError('Missing paper title or abstract')
    title, abstract = record['title'], record['abstract']
    match_kind = None
    # Work on sentences, preserving the exact text used in the explanation.
    sentences = [title] + [s.strip() for s in re.split(r'(?<=[.!?])\s+', abstract) if s.strip()]
    if not profile:
        label, evidence = 'unassessed', []
        reason = 'No supported relevance profile; manual screening required.'
    else:
        direct = [s for s in sentences if CAMERA.search(s) and TIME.search(s) and INDEPENDENCE.search(s)
                  and not NEGATIVE.search(s)]
        axes = [s for s in sentences if INDEPENDENT_AXES.search(s) and not NEGATIVE.search(s)]
        state = [s for s in sentences if STATE_DECOUPLING.search(s) and not NEGATIVE.search(s)]
        methods = [s for s in sentences if CAMERA.search(s) and CONTROL.search(s)]
        related = [s for s in sentences if (EVENT_REFERENCES.search(s) or TRANSFER_CAMERA.search(s)) and not NEGATIVE.search(s)]
        if direct and VIDEO.search(title+' '+abstract):
            label, evidence = 'direct_candidate', direct[:2]
            match_kind = 'explicit_camera_time'
            reason = 'Explicit camera/time and separation language in the same title or abstract sentence.'
        elif axes and VIDEO.search(title+' '+abstract):
            label, evidence = 'direct_candidate', axes[:2]
            match_kind = 'independent_time_viewpoint'
            reason = 'Explicit independent time and viewpoint requests; verify the actual control task in full text.'
        elif state and VIDEO.search(title+' '+abstract):
            label, evidence = 'direct_candidate', state[:2]
            match_kind = 'state_observation_separation'
            reason = 'Explicit separation of scene-state evolution and camera-dependent observation; predictive-state mechanism, not yet verified as video retiming.'
        elif related and VIDEO.search(title+' '+abstract):
            label, evidence = 'method_candidate', related[:2]
            match_kind = 'related_reference_or_transfer'
            reason = 'Related camera/event-time references or temporal transfer; independent retiming is not established by the abstract.'
        elif methods and VIDEO.search(title+' '+abstract):
            label, evidence = 'method_candidate', methods[:2]
            reason = 'Camera-control language found; no qualifying explicit independent time-control sentence.'
        elif RESTORATION.search(title) and not methods:
            label, evidence = 'exclusion_candidate', [title]
            reason = 'Restoration task in title; no camera-control sentence matched.'
        else:
            label, evidence = 'unassessed', []
            reason = 'Rules did not establish an interpretable match; manual screening required.'
    return {'suggestion': label, 'reason': reason, 'matched_text': evidence,
            'basis': 'title_and_abstract_only', 'profile': profile,
            'screening_rule_version': SCREENING_RULE_VERSION, 'match_kind': match_kind, 'human_decision': None}


def screen_report(report):
    if not isinstance(report, dict) or report.get('provider') != 'arxiv' or report.get('schema_version') != 1:
        raise ValueError('Expected discovery schema version 1 arXiv report')
    question = report.get('question')
    profile_for(question)
    candidates = report.get('candidates')
    if not isinstance(candidates, list) or len(candidates) > 60:
        raise ValueError('Invalid or oversized candidate list')
    results, seen = [], set()
    for candidate in candidates:
        key = candidate['arxiv_id']
        if normalize_id(key) != key or key in seen or re.search(r'v\d+$', key):
            raise ValueError('Invalid or duplicate canonical ID')
        seen.add(key)
        versions = candidate['versions']
        if not isinstance(versions, dict) or not versions or len(versions)>60:
            raise ValueError('Invalid paper versions')
        for version, record in versions.items():
            if normalize_id(version) != version or record.get('arxiv_id') != key or record.get('arxiv_id_versioned') != version or re.sub(r'v\d+$','',version) != key:
                raise ValueError('Inconsistent paper identifiers')
            results.append({'arxiv_id': key, 'versioned_id': version, 'title': record['title'],
                            **screen_record(question, record)})
    order = {'direct_candidate': 0, 'method_candidate': 1, 'unassessed': 2, 'exclusion_candidate': 3}
    return {'question': question, 'profile': profile_for(question), 'source_report': report,
            'ranking': 'heuristic_suggestions_not_gold_labels', 'scope_status': 'not_approved',
            'screening': sorted(results, key=lambda r: (order[r['suggestion']],
                {'explicit_camera_time': 0, 'independent_time_viewpoint': 1,
                 'state_observation_separation': 2}.get(r['match_kind'], 0)))}


def read_report(path):
    path = Path(path)
    if path.stat().st_size > MAX_REPORT:
        raise ValueError('Report exceeds size limit')
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('plan', 'search'):
        p = sub.add_parser(action)
        p.add_argument('--question', required=True)
        p.add_argument('--concept', action='append')
        if action == 'search':
            p.add_argument('--approve-public-query', action='store_true', required=True,
                           help='Confirm proposed queries may be sent to public arXiv')
            p.add_argument('--limit', type=int, default=10)
    p = sub.add_parser('screen')
    p.add_argument('report')
    args = parser.parse_args()
    try:
        if args.action == 'screen':
            result = screen_report(read_report(args.report))
        else:
            plan = plan_queries(args.question, args.concept)
            result = plan if args.action == 'plan' else screen_report(discover(plan['question'], plan['queries'], limit=args.limit))
            if args.action == 'search':
                result['plan'] = plan
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (DiscoveryError, ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f'Planning/screening failed: {exc}\n')


if __name__ == '__main__':
    main()
