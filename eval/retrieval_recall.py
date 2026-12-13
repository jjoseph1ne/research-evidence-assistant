"""Evaluate locator recall without a model. k is the limit per evidence bucket."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from evidence_coverage import HYBRID_VERSIONS, inspect_evidence
from lesson_01 import Paragraphs, Tables
from retrieval_context import build_context
from retrieval.vectors import load_scores


def load_snapshot(snapshots, paper):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", paper["version"]):
        raise ValueError("Expected a portable version identifier")
    path = Path(snapshots) / (paper["version"] + ".html")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != paper["sha256"]:
        raise ValueError("Paper snapshot hash mismatch")
    html = raw.decode()
    rows = []
    for parser in (Paragraphs(include_appendix=True), Tables()):
        parser.feed(html)
        rows.extend(parser.rows)
    return path, html, rows


def evaluate(dataset, snapshots, version, k, vector_cache=None, embedding_model=None):
    cases = []
    for task in dataset["tasks"]:
        paper = dataset["papers"][task["paper"]]
        _, html, rows = load_snapshot(snapshots, paper)
        anchors = set(task["anchors"])
        if not anchors or not anchors <= dict(rows).keys():
            raise ValueError("Missing or invalid annotated locator: " + task["id"])
        concepts = task.get("concepts", [])
        scores = (load_scores(vector_cache, embedding_model, task["question"] + " " + " ".join(concepts), rows)
                  if vector_cache and version in HYBRID_VERSIONS else None)
        report = inspect_evidence(task["question"], rows, paper["url"], concepts, k,
                                  context=build_context(rows, html), version=version, semantic_scores=scores)
        returned = [entry["id"] for entry in report["evidence"]]
        cases.append(dict(id=task["id"], found=sorted(anchors.intersection(returned)),
                          missed=sorted(anchors.difference(returned)), any_evidence=bool(returned)))
    hits = sum(len(case["found"]) for case in cases)
    total = hits + sum(len(case["missed"]) for case in cases)
    return dict(version=version, k_per_bucket=k, hits=hits, anchors=total,
                recall=hits / total if total else None, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--vector-cache")
    parser.add_argument("--embedding-model")
    args = parser.parse_args()
    if bool(args.vector_cache) != bool(args.embedding_model):
        parser.error("Specify both vector cache and embedding model")
    data = json.loads(args.dataset.read_text())
    print(json.dumps({"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                      "results": [evaluate(data, args.snapshots, version, args.k, args.vector_cache, args.embedding_model)
                      for version in ("lexical_v1", "hybrid_v1", "hybrid_v2", "hybrid_v3")]}, indent=2))


if __name__ == "__main__":
    main()
