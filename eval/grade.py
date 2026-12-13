"""Score predictions using a label file kept out of model messages."""
import argparse
import json
from pathlib import Path


def grade(predictions, labels):
    if set(predictions) != set(labels):
        raise ValueError("Predictions do not match the labeled cases")
    correct = fixed = hits = emitted = covered = required = 0
    states = dict(not_run_budget=0, review_unavailable=0, empty=0)
    for key, label in labels.items():
        prediction = predictions[key]
        status = prediction.get("status")
        if status in states:
            states[status] += 1
            prediction = {}
        if "label" in label:
            fixed += 1
            correct += prediction.get("verdict") == label["label"]
        else:
            findings = prediction.get("findings", [])
            if not findings and status not in states:
                states["empty"] += 1
            distinct = set(findings)
            if not set(label["required"]) <= set(label["acceptable"]):
                raise ValueError("Required findings must also be acceptable")
            hits += len(distinct.intersection(label["acceptable"]))
            emitted += len(findings)
            required += len(label["required"])
            covered += len(distinct.intersection(label["required"]))
    return dict(fixed_accuracy=correct / fixed if fixed else None, fixed_correct=correct, fixed_total=fixed,
                precision=hits / emitted if emitted else None, correct_findings=hits, emitted=emitted,
                coverage=covered / required if required else None, covered=covered, required=required, states=states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    print(json.dumps(grade(json.loads(args.predictions.read_text()), json.loads(args.labels.read_text())), indent=2))


if __name__ == "__main__":
    main()
