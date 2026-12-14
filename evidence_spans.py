"""Content-addressed spans over the exact normalized HTML evidence supplied to review."""
import re
from readiness.schema import canonical_hash


def spans_for(context, artifact):
    spans = {}
    for source in context:
        text = source['text']
        pattern = r'[\s\S]+' if source.get("full_unit_declaration") else r'[^\n]{1,700}(?=\s|$)|[^\n]{1,700}'
        for part in re.finditer(pattern, text):
            identity = {'artifact': artifact, 'source_id': source['id'],
                        'source_sha256': source['sha256'], 'start': part.start(),
                        'end': part.end(), 'text': part[0]}
            spans['span:' + canonical_hash(identity)] = identity
    return spans


def exact_citations(reply, spans):
    if not isinstance(reply, dict) or set(reply) != {'checks', 'conflicts'}:
        raise ValueError('Invalid span review envelope')

    def resolve(item, check):
        fields = {'span_id', 'reason'} | ({'status'} if check else set())
        if not isinstance(item, dict) or set(item) != fields:
            raise ValueError('Expected span reference only')
        span_id = item['span_id']
        if not isinstance(span_id, str):
            raise ValueError('Invalid span reference')
        span = spans.get(span_id)
        if span is None and not (check and span_id == '' and item['status'] in ('uncertain','not_applicable')):
            raise ValueError('Span not in frozen review context')
        return {**{k: v for k, v in item.items() if k != 'span_id'},
                'source_id': span['source_id'] if span else '',
                'quote': span['text'] if span else ''}

    return {'checks': {k: resolve(v, True) for k, v in reply['checks'].items()},
            'conflicts': [resolve(v, False) for v in reply['conflicts']]}


def normalize_named_checks(reply, expected):
    """Convert a complete named-check list without changing any judgment."""
    if isinstance(reply, list):
        items, key, conflicts = reply, 'check', []
        if reply and all(isinstance(item, dict) and 'name' in item for item in reply):
            key = 'name'
    elif isinstance(reply, dict) and set(reply) == {'checks', 'conflicts'} and isinstance(reply['checks'], list):
        items, key, conflicts = reply['checks'], 'check', reply['conflicts']
    else:
        return reply
    if not isinstance(conflicts, list):
        raise ValueError('Invalid conflicts list')
    checks = {}
    for item in items:
        if not isinstance(item, dict) or set(item) != {key, 'status', 'span_id', 'reason'}:
            raise ValueError('Ambiguous named checks array')
        name = item[key]
        if not isinstance(name, str) or name not in expected or name in checks:
            raise ValueError('Unknown or duplicate check')
        checks[name] = {k: v for k, v in item.items() if k != key}
    if checks.keys() != set(expected):
        raise ValueError('Incomplete named checks')
    return {'checks': checks, 'conflicts': conflicts}


def normalize_deepseek_checks(reply, expected, spans):
    """Accept unambiguous JSON-object mode variants before citation validation."""
    def rename(item):
        aliases = set(item) & {"check", "check_id", "name"} if isinstance(item, dict) else set()
        if len(aliases) != 1:
            raise ValueError("Expected exactly one check name field")
        alias = aliases.pop()
        return {**{k: v for k, v in item.items() if k != alias}, "check": item[alias]}

    if isinstance(reply, list):
        reply = {"checks": [rename(item) for item in reply], "conflicts": []}
    elif isinstance(reply, dict) and isinstance(reply.get("checks"), list):
        reply = {**reply, "checks": [rename(item) for item in reply["checks"]]}
    reply = normalize_named_checks(reply, expected)
    if (not isinstance(reply, dict) or set(reply) != {"checks", "conflicts"}
            or not isinstance(reply["checks"], dict) or set(reply["checks"]) != set(expected)
            or not isinstance(reply["conflicts"], list)):
        raise ValueError("Expected six named checks and a conflicts list")

    def resolve_locator(item):
        if not isinstance(item, dict) or not isinstance(item.get("span_id"), str):
            raise ValueError("Invalid span reference")
        locator = item["span_id"]
        if not locator or locator in spans:
            return item
        matches = [span_id for span_id, span in spans.items() if span["source_id"] == locator]
        if len(matches) != 1:
            raise ValueError("Source locator does not identify exactly one frozen span")
        return {**item, "span_id": matches[0]}

    return {"checks": {key: resolve_locator(item) for key, item in reply["checks"].items()},
            "conflicts": [resolve_locator(item) for item in reply["conflicts"]]}


def normalize_single_verdict(reply, claim):
    if not isinstance(reply, list):
        return reply
    if (len(reply)!=1 or not isinstance(reply[0],dict)
        or set(reply[0])!={'claim','verdict','span_ids','reason'}
        or reply[0]['claim']!=claim):
        raise ValueError('Ambiguous verdict array')
    return {k:v for k,v in reply[0].items() if k!='claim'}
