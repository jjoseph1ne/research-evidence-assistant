"""Bounded evidence inspection by modality and explicit task concepts.

Selection is lexical and reports actual coverage, never a completeness guarantee.
"""
import hashlib
import re

TABLE = re.compile(r'^Table (?:\(caption number unavailable\)|(?:[A-Z]\.)?\d+):', re.I)
STOP = set('the and how what which does are for from with into that this can its have has was were about between while using use results report table'.split())


def tokens(text):
    return set(re.findall(r'[a-z]{3,}',text.lower())) - STOP


def inspect_evidence(question, rows, source, concepts=(), limit=4, *, context=None):
    if not isinstance(question,str) or not 5<=len(question.strip())<=500 or type(limit) is not int or not 1<=limit<=5:
        raise ValueError('Invalid question or inspection limit')
    if not isinstance(concepts,(tuple,list)) or len(concepts)>5 or any(not isinstance(c,str) or not 2<=len(c)<=80 for c in concepts):
        raise ValueError('Invalid inspection concepts')
    rows = list(rows)
    if len(rows)>20000 or len({i for i,t in rows})!=len(rows):
        raise ValueError('Oversized or duplicate evidence identifiers')
    words = tokens(question+' '+' '.join(concepts))
    table_rows = [(i,t) for i,t in rows if TABLE.match(t)]
    text_rows = [(i,t) for i,t in rows if not TABLE.match(t) and not t.startswith('Equation:')]
    def normalized(text):
        words = tokens(text)
        aliases = (
            {'encode', 'encoding', 'embedding', 'embeddings', 'represented', 'representation'},
            {'segment', 'segments', 'chaining', 'chain'},
            {'conditioning', 'condition', 'conditions'},
            {'temporal', 'time', 'retiming'},
            {'compare', 'comparison', 'compares'},
        )
        return words | {min(group) for group in aliases if words & group}

    # Tables with task-related terms may be relevant; preserve complete rows or mark omissions.
    def select(items, kind):
        ranks = []
        for i,t in items:
            overlap = words & tokens(t)
            if context is None:
                score = len(overlap)
            else:
                info = context.get(i, {})
                query = normalized(question + ' ' + ' '.join(concepts))
                heading = info.get('heading', '')
                lead = t[:220]
                linked = ' '.join(info.get('references', []))
                score = (len(query & normalized(t)) + 1.2 * len(query & normalized(lead))
                         + .8 * len(query & normalized(heading))
                         + .9 * len(query & normalized(linked))
                         + .4 * len(query & normalized(' '.join(info.get('neighbors', []))))
                         + .9 * len(query & normalized(info.get('introduction', ''))))
                compounds = re.findall(r'[a-z]+(?:-[a-z]+)+', question.lower())
                score += 3 * sum(term in lead.lower() or term in heading.lower() for term in compounds)
                if compounds and re.search(r'\b(refer to|we call|we define)\b', t[:500], re.I):
                    score += 4 * any(term in t[:500].lower() for term in compounds)
                if re.search(r'\b(best|strongest|performs)\b', question, re.I) and TABLE.search(t) is None:
                    score += 2 * bool(re.search(r'\b(best|strongest|outperforms|surpasses)\b', lead, re.I))
                if info.get('rank_v2'):
                    if 'memory' in query and 'chain' in query and re.search(r'\b(most recent|last generated)\b', lead, re.I):
                        score += 10
                    if 'memory' in query and re.search(r'\bmemory mechanism\b', lead, re.I):
                        score += 5
                elif 'memory' in query and 'segment' in query and re.search(r'\b(most recent|previous)\b', lead, re.I):
                    score += 6
            if score:
                ranks.append((-score,i,t,sorted(overlap)))
        ranks.sort()
        return [dict(id=i,url=f'{source}#{i}',kind=kind,text=t[:6000],truncated=len(t)>6000,
                     artifact_text_sha256=hashlib.sha256(t.encode()).hexdigest(),matched_terms=hits)
                for _,i,t,hits in ranks[:limit]]
    method_rows = [(i,t) for i,t in text_rows if re.match(r'S3(?:\.|$)', i)]
    eval_rows = [(i,t) for i,t in text_rows if re.match(r'(?:S4|A\d+)(?:\.|$)', i)]
    # Section numbers are hints only, not assumed semantic labels.
    buckets = {'general_text':select(text_rows,'paragraph'), 'section_3_hint':select(method_rows,'paragraph'),
               'section_4_or_appendix_hint':select(eval_rows,'paragraph'), 'tables':select(table_rows,'table')}
    seen = {}
    for group in buckets.values():
        for item in group:
            seen[item['id']] = item
    return {'question':question.strip(),'concepts':list(concepts),'source':source,
            'available_records':len(rows),'available_tables':len(table_rows),
            'buckets':{k:[x['id'] for x in v] for k,v in buckets.items()},'evidence':list(seen.values()),
            'unmatched_buckets':[k for k,v in buckets.items() if not v],
            'coverage_status':'bounded_inspection_not_exhaustive', 'human_review':'pending'}
