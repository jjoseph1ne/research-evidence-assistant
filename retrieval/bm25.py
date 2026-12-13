"""Deterministic BM25 and reciprocal rank fusion."""
from collections import Counter
from math import log


def bm25(query, documents):
    counts = {key: Counter(words) for key, words in documents.items()}
    sizes = {key: sum(count.values()) for key, count in counts.items()}
    average = sum(sizes.values()) / max(1, len(sizes)) or 1
    weights = {
        word: log(1 + (len(counts) - df + .5) / (df + .5))
        for word in sorted(set(query))
        if (df := sum(word in count for count in counts.values()))
    }
    return {
        key: sum(weight * freq * 2.2 / (freq + 1.2 * (.25 + .75 * sizes[key] / average))
                 for word, weight in weights.items() if (freq := count[word]))
        for key, count in counts.items()
    }


def fuse(channels):
    scores = {}
    for name, values in channels.items():
        ranked = sorted(((-score, key) for key, score in values.items() if score > 0))
        for rank, (negative, key) in enumerate(ranked, 1):
            scores.setdefault(key, {})[name] = {"score": -negative, "rank": rank}
    return {key: (sum(1 / (60 + row["rank"]) for row in hits.values()), hits)
            for key, hits in scores.items()}
