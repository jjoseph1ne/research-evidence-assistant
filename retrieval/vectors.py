"""Offline vector cache. Populate externally with a chosen embedding model."""
import hashlib
import json
import math
from pathlib import Path


def load_scores(path, model, query, rows):
    cache = json.loads(Path(path).read_text())
    if cache["model"] != model:
        raise ValueError("Embedding model does not match cache")
    def vector(text):
        key = hashlib.sha256(text.encode()).hexdigest()
        return cache["vectors"][key]
    needle = vector(query)
    def cosine(value):
        if len(value) != len(needle) or not all(math.isfinite(x) for x in value + needle):
            raise ValueError("Invalid cached vector")
        denominator = math.hypot(*value) * math.hypot(*needle)
        return sum(a * b for a, b in zip(value, needle)) / denominator if denominator else 0
    return {key: cosine(vector(text)) for key, text in rows}
