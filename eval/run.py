"""Run a public grading example or a user-configured compatible chat evaluation."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from eval.grade import grade
from eval.workflow import run_workflow
from eval.transports import Transport, digest


def run(inputs, labels, transport, retrieval_version, *, snapshots=None):
    if snapshots is not None:
        predictions, workflow = run_workflow(inputs, labels, transport, retrieval_version, snapshots)
    else:
        predictions = run_chat(inputs, labels, transport)
        workflow = {}
    return dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                model=transport.config["model"], cassette_sha256=digest(transport.records),
                inputs_sha256=digest(inputs), labels_sha256=digest(labels), transport_events=transport.events, prompt_sha256=digest(transport.prompt_hashes),
                retrieval_version=retrieval_version, requests=transport.requests,
                live_requests=transport.live_requests, estimated_cost_upper_usd=transport.reserved_usd,
                scores=grade(predictions, labels), predictions=predictions, **workflow)


def run_chat(inputs, labels, transport):
    identifiers = [case["id"] for case in inputs]
    if len(set(identifiers)) != len(identifiers) or set(identifiers) != set(labels):
        raise ValueError("Input IDs must uniquely match the scoring labels")
    predictions = {}
    for case in inputs:
        try:
            raw = transport(case["messages"], os.environ.get("RESEARCH_MODEL_API_KEY"))
            prediction = json.loads(raw["content"])
            if not isinstance(prediction, dict):
                raise ValueError("Expected JSON object")
            if "findings" in prediction and (
                    not isinstance(prediction["findings"], list) or
                    not all(isinstance(x, str) for x in prediction["findings"])):
                raise ValueError("Expected a list of findings")
        except (ValueError, KeyError, OSError):
            prediction = {"status": "review_unavailable"}
        except RuntimeError as exc:
            prediction = {"status": "not_run_budget" if "budget exhausted" in str(exc) else "review_unavailable"}
        predictions[case["id"]] = prediction
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "labels", "config", "cassette", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--retrieval-version", choices=("provided_evidence", "lexical_v1", "hybrid_v1", "hybrid_v2", "hybrid_v3"))
    parser.add_argument("--snapshots", type=Path, help="Enable the application workflow")
    parser.add_argument("--record-workflow", action="store_true")
    parser.add_argument("--approve-paid", action="store_true")
    parser.add_argument("--requests", type=int, default=0)
    parser.add_argument("--usd", type=float, default=0)
    args = parser.parse_args()
    if args.approve_paid and not (args.requests > 0 and 0 < args.usd < float("inf")):
        parser.error("Paid mode requires positive request and cost ceilings")
    if args.output.exists():
        parser.error("Choose a new report path")
    if args.record_workflow and not (args.snapshots and args.approve_paid and not args.cassette.exists()):
        parser.error("Workflow recording requires snapshots, paid approval, and a new cassette path")
    if args.snapshots and args.approve_paid and not args.record_workflow:
        parser.error("Workflow recording requires --record-workflow")
    config = json.loads(args.config.read_text())
    transport = Transport(config, args.cassette, approve_paid=args.approve_paid,
                          request_cap=args.requests, usd_cap=args.usd, record_workflow=args.record_workflow)
    report = run(json.loads(args.inputs.read_text()), json.loads(args.labels.read_text()),
                 transport, args.retrieval_version or ("hybrid_v2" if args.snapshots else "provided_evidence"),
                 snapshots=args.snapshots)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
