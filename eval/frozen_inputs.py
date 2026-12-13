"""Adapt a locally held review packet or rubric array to retrieval-only input."""
import argparse
import json
from pathlib import Path


def dataset_from_packet(papers, packet, *, exclude=()):
    tasks = packet["tasks"] if isinstance(packet, dict) else packet
    return {
        "papers": {
            paper["version"]: dict(version=paper["version"], sha256=paper["artifact_sha256"], url=paper["url"])
            for paper in papers
        },
        "tasks": [
            dict(id=task["id"], paper=task["paper"], question=task["question"],
                 anchors=[evidence["id"] for evidence in task["evidence"]])
            for task in tasks if task["id"] not in exclude
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("papers", type=Path)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--exclude", nargs="*", default=[])
    args = parser.parse_args()
    print(json.dumps(dataset_from_packet(json.loads(args.papers.read_text()),
                                         json.loads(args.packet.read_text()), exclude=args.exclude),
                     sort_keys=True))


if __name__ == "__main__":
    main()
