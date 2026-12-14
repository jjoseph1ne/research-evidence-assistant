"""Run the application workflow against local snapshots and a replay transport."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from eval.retrieval_recall import load_snapshot
from v2_workflow import V2Store, V2Workflow


def review_output_mode(transport):
    """Use verified schema for new Virginia Qwen recordings; preserve historical replay."""
    cfg = transport.config
    if "review_output" in cfg:
        return cfg["review_output"]
    hostname = (urlsplit(cfg["endpoint"]).hostname or "").lower()
    if transport.record_workflow and cfg["model"] == "qwen4-max" and hostname.endswith(".us-east-1.maas.aliyuncs.com"):
        return "json_schema"
    return "json_object"


def run_workflow(dataset, labels, transport, version, snapshots):
    if transport.approve_paid and not transport.record_workflow:
        raise ValueError("Application evaluation is replay-only unless recording is explicitly enabled")
    api_key = os.environ.get("RESEARCH_MODEL_API_KEY") if transport.approve_paid else "offline-replay"
    if not api_key:
        raise ValueError("Set RESEARCH_MODEL_API_KEY locally")
    tasks = dataset["tasks"]
    ids = [task["id"] for task in tasks]
    if len(set(ids)) != len(ids) or set(ids) != set(labels):
        raise ValueError("Input IDs must uniquely match the scoring labels")
    if any("label" in label for label in labels.values()):
        raise ValueError("Application workflow mode scores open tasks")
    papers, rows = {}, {}
    for key in {task["paper"] for task in tasks}:
        spec = dataset["papers"][key]
        path, _, rows[key] = load_snapshot(snapshots, spec)
        papers[key] = dict(path=path, title=spec.get("title", key), url=spec["url"],
                           arxiv_id_versioned=spec["version"], artifact_sha256=spec["sha256"])
    predictions, traces = {}, {}
    with TemporaryDirectory(prefix="research-replay-") as directory:
        flow = V2Workflow(papers, V2Store(Path(directory)), rows_fn=rows.__getitem__)
        for task in tasks:
            key = task["id"]
            rid = flow.start(task["question"], task["paper"], retrieval=version)["id"]
            inspection = flow.inspect(rid, task.get("concepts", []))
            extraction = None
            reviews = []
            prediction = {"status": "empty"}
            if inspection["evidence"]:
                extraction = flow.extract(rid, consent=True, request_fn=transport,
                                          api_key=api_key, span_protocol=True, intent=task.get("intent"))
                if extraction.get("candidate_count"):
                    reviews = flow.review(rid, consent=True, request_fn=transport,
                                          api_key=api_key, citation_protocol="span_v1",
                                          review_output=review_output_mode(transport))["results"]
                    prediction = {"findings": [r["claim_id"] for r in reviews
                                               if r["review_status"] == "model_supported_pending_human"]}
                    if reviews and all(r["review_status"] == "review_unavailable" for r in reviews):
                        prediction = {"status": "review_unavailable"}
                elif extraction.get("status") == "extraction_unavailable":
                    prediction = {"status": "review_unavailable"}
            predictions[key] = prediction
            traces[key] = dict(retrieved=[e["id"] for e in inspection["evidence"]],
                               unmatched_buckets=inspection["unmatched_buckets"],
                               extraction=extraction, draft=flow.export(rid),
                               review_states=[r["review_status"] for r in reviews])
    return predictions, {"workflow": traces, "finding_policy": "model_supported_pending_human"}
