"""Bounded evidence inspection by modality and explicit task concepts.

Selection is lexical and reports actual coverage, never a completeness guarantee.
"""
import hashlib
import re
from retrieval.bm25 import bm25, fuse


def search_terms(text):
    return [word for word in re.findall(r"[a-z]{3,}|\d+", text.lower()) if word not in STOP]


def trigrams(terms):
    return {word[i:i+3] for word in terms for i in range(len(word) - 2)}

TABLE = re.compile(r'^Table (?:\(caption number unavailable\)|(?:[A-Z]\.)?\d+):', re.I)
STOP = set('the and how what which does are for from with into that this can its have has was were about between while using use results report table'.split())


def tokens(text):
    return set(re.findall(r'[a-z]{3,}',text.lower())) - STOP


HYBRID_VERSIONS = {"hybrid_v1", "hybrid_v2", "hybrid_v3"}


def inspect_evidence(question, rows, source, concepts=(), limit=4, *, context=None, version="lexical_v1", semantic_scores=None):
    if not isinstance(question,str) or not 5<=len(question.strip())<=500 or type(limit) is not int or not 1<=limit<=5:
        raise ValueError('Invalid question or inspection limit')
    if not isinstance(concepts,(tuple,list)) or len(concepts)>5 or any(not isinstance(c,str) or not 2<=len(c)<=80 for c in concepts):
        raise ValueError('Invalid inspection concepts')
    rows = list(rows)
    if len(rows)>20000 or len({i for i,t in rows})!=len(rows):
        raise ValueError('Oversized or duplicate evidence identifiers')
    if version not in HYBRID_VERSIONS | {"lexical_v1", "legacy_aliases", "legacy_rank_v2"}:
        raise ValueError("Unknown retrieval version")
    words = tokens(question+' '+' '.join(concepts))
    table_rows = [(i,t) for i,t in rows if TABLE.match(t)]
    text_rows = [(i,t) for i,t in rows if not TABLE.match(t) and not t.startswith('Equation:')]
    def normalized(text):
        words = tokens(text)
        aliases = (
            {'encode', 'encoding', 'embedding', 'embeddings', 'represented', 'representation'},
            {'conditioning', 'condition', 'conditions'},
            {'compare', 'comparison', 'compares'},
        )
        if version.startswith("legacy_"):
            aliases += ({"segment", "segments", "chaining", "chain"}, {"temporal", "time", "retiming"})
        return words | {min(group) for group in aliases if words & group}

    def hybrid(items, kind):
        query = question + " " + " ".join(concepts)
        query_terms = search_terms(query)
        query_words = set(query_terms)
        docs = {key: search_terms(text) for key, text in items}
        body_scores = bm25(query_terms, docs)
        lexical = body_scores.copy()
        for key, text in items:
            info = (context or {}).get(key, {})
            for field, weight in (("heading", .8), ("references", .9), ("neighbors", .4), ("introduction", .3)):
                value = info.get(field, "")
                if isinstance(value, list):
                    value = " ".join(value)
                lexical[key] += weight * len(query_words & set(search_terms(value)))
        # Character trigrams provide a separate spelling/morphology route.
        query_grams = trigrams(query_terms)
        similarities = {}
        for key, words_in_doc in docs.items():
            grams = trigrams(words_in_doc)
            similarities[key] = len(query_grams & grams) / max(1, len(query_grams | grams))
        channels = {"bm25": lexical, "trigram": similarities}
        if semantic_scores is not None:
            channels["semantic"] = {key: semantic_scores[key] for key, _ in items}
        if version in {"hybrid_v2", "hybrid_v3"}:
            # Filter before ranking so a first-place weak match gains no RRF credit.
            thresholds = {"bm25": 0, "trigram": .15, "semantic": .5}
            channels = {name: {key: score for key, score in scores.items()
                               if score > 0 and score >= thresholds[name]}
                        for name, scores in channels.items()}
        fused = fuse(channels)
        ordered = sorted(fused.items(), key=lambda item: (-item[1][0], item[0]))
        if version == "hybrid_v3" and kind == "paragraph" and ordered:
            strongest = min(body_scores, key=lambda key: (-body_scores[key], key))
            if body_scores[strongest] > 0:
                ordered = [(strongest, fused[strongest])] + [item for item in ordered if item[0] != strongest]

        if version == "hybrid_v1" and not fused and kind == "table" and items and re.search(
                r"\b(?:compar\w*|metric\w*|score\w*|values?|error\w*|how many|how much|\d+)\b", query, re.I):
            ordered = [(min(docs), (0, {"table_fallback": {"score": 0, "rank": 1}}))]
        lookup = dict(items)
        return [dict(id=key, url=f"{source}#{key}", kind=kind, text=lookup[key][:6000],
                     truncated=len(lookup[key]) > 6000,
                     artifact_text_sha256=hashlib.sha256(lookup[key].encode()).hexdigest(),
                     matched_terms=sorted(words & tokens(lookup[key])),
                     retrieval_score=score, retrieval_channels=hits)
                for key, (score, hits) in ordered[:limit]]

    # Tables with task-related terms may be relevant; preserve complete rows or mark omissions.
    def select(items, kind):
        if version in HYBRID_VERSIONS:
            return hybrid(items, kind)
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
                if version == 'legacy_rank_v2':
                    if 'memory' in query and 'chain' in query and re.search(r'\b(most recent|last generated)\b', lead, re.I):
                        score += 10
                    if 'memory' in query and re.search(r'\bmemory mechanism\b', lead, re.I):
                        score += 5
                elif version == 'legacy_aliases' and 'memory' in query and 'segment' in query and re.search(r'\b(most recent|previous)\b', lead, re.I):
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
    return {**({"retrieval_version": version} if version in HYBRID_VERSIONS else {}), 'question':question.strip(),'concepts':list(concepts),'source':source,
            'available_records':len(rows),'available_tables':len(table_rows),
            'buckets':{k:[x['id'] for x in v] for k,v in buckets.items()},'evidence':list(seen.values()),
            'unmatched_buckets':[k for k,v in buckets.items() if not v],
            'coverage_status':'bounded_inspection_not_exhaustive', 'human_review':'pending'}
