"""Dependency-free validation of version 1 research evidence and claim records."""

import hashlib
import json
import re

VERSION = "1.0"
MODALITIES = {"text", "table", "figure", "video_frame"}
CATEGORIES = {"direct_finding", "interpretation", "cross_paper_inference", "hypothesis"}
VERIFICATION = {"unverified", "evidence_checked", "model_audited", "insufficient", "human_verified"}
APPROVAL = {"pending", "accepted", "needs_revision", "rejected"}
HASH = re.compile(r"[0-9a-f]{64}\Z")


def canonical_hash(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def evidence_id(record):
    identity = {k: record[k] for k in ("paper_id", "document_version", "artifact_sha256",
                                      "modality", "locator")}
    return "ev:" + canonical_hash(identity)[:24]


def _required(record, keys):
    if not isinstance(record, dict):
        raise ValueError("Record must be an object")
    missing = [k for k in keys if k not in record]
    if missing:
        raise ValueError("Missing: " + ", ".join(missing))


def validate_evidence(record):
    _required(record, ("record_type", "schema_version", "evidence_id", "paper_id",
                       "document_version", "source_url", "artifact_sha256", "modality",
                       "original", "original_sha256", "locator", "context", "caption",
                       "extraction"))
    if record["record_type"] != "evidence" or record["schema_version"] != VERSION:
        raise ValueError("Unsupported evidence record/version")
    if record["modality"] not in MODALITIES:
        raise ValueError("Unknown modality")
    for field in ("paper_id", "document_version", "source_url"):
        if not isinstance(record[field], str) or not record[field].strip():
            raise ValueError("Invalid " + field)
    if not record["source_url"].startswith("https://"):
        raise ValueError("Original source must be an HTTPS URL")
    if not all(isinstance(record[x], str) and HASH.fullmatch(record[x])
               for x in ("artifact_sha256", "original_sha256")):
        raise ValueError("Invalid SHA-256")
    original = record["original"]
    if not isinstance(original, dict) or ("text" in original) == ("asset_ref" in original):
        raise ValueError("Original must contain exactly one of text or asset_ref")
    if not all(isinstance(v, str) and v.strip() for v in original.values()):
        raise ValueError("Original content/reference is empty")
    if canonical_hash(original) != record["original_sha256"]:
        raise ValueError("Original content digest mismatch")
    locator = record["locator"]
    if not isinstance(locator, dict) or not any(k in locator for k in
                                                  ("section", "page", "paragraph", "timestamp_ms")):
        raise ValueError("Evidence location missing")
    if "page" in locator and (not isinstance(locator["page"], int) or locator["page"] < 1):
        raise ValueError("Invalid page")
    if "bbox" in locator:
        b = locator["bbox"]
        if ("page" not in locator or not isinstance(b, list) or len(b) != 4
                or any(not isinstance(x, (int, float)) for x in b)
                or b[0] >= b[2] or b[1] >= b[3]):
            raise ValueError("Invalid bounding box")
    if record["modality"] == "video_frame" and ("timestamp_ms" not in locator or
            not isinstance(locator["timestamp_ms"], int) or locator["timestamp_ms"] < 0):
        raise ValueError("Video frame requires nonnegative timestamp_ms")
    if record["modality"] in {"figure", "video_frame"} and "asset_ref" not in original:
        raise ValueError("Visual evidence requires an immutable asset reference")
    if not isinstance(record["context"], str) or not isinstance(record["caption"], str):
        raise ValueError("Invalid context/caption")
    extraction = record["extraction"]
    _required(extraction, ("method", "version"))
    if not all(isinstance(extraction[x], str) and extraction[x].strip()
               for x in ("method", "version")):
        raise ValueError("Invalid extraction provenance")
    if record["evidence_id"] != evidence_id(record):
        raise ValueError("Evidence ID does not match immutable identity")
    return True


def validate_claim(record):
    _required(record, ("record_type", "schema_version", "claim_id", "text", "category",
                       "supporting_evidence_ids", "conflicting_evidence_ids", "scope",
                       "assumptions", "verification_status", "human_approval_status",
                       "revision_history"))
    if record["record_type"] != "claim" or record["schema_version"] != VERSION:
        raise ValueError("Unsupported claim record/version")
    if not all(isinstance(record[k], str) and record[k].strip()
               for k in ("claim_id", "text", "scope")):
        raise ValueError("Invalid claim identity/text/scope")
    if record["category"] not in CATEGORIES or record["verification_status"] not in VERIFICATION:
        raise ValueError("Invalid category or verification status")
    if record["human_approval_status"] not in APPROVAL:
        raise ValueError("Invalid human approval status")
    for key in ("supporting_evidence_ids", "conflicting_evidence_ids"):
        value = record[key]
        if not isinstance(value, list) or any(not isinstance(x, str) or not x.startswith("ev:")
                                              for x in value) or len(value) != len(set(value)):
            raise ValueError("Invalid evidence ID list: " + key)
    if set(record["supporting_evidence_ids"]) & set(record["conflicting_evidence_ids"]):
        raise ValueError("Evidence cannot simultaneously support and conflict")
    if (record["category"] != "hypothesis" and not record["supporting_evidence_ids"]
            and record["verification_status"] not in {"unverified", "insufficient"}):
        raise ValueError("Factual claim has no supporting evidence")
    if not isinstance(record["assumptions"], list) or any(not isinstance(x, str) for x in record["assumptions"]):
        raise ValueError("Invalid assumptions")
    history = record["revision_history"]
    if not isinstance(history, list):
        raise ValueError("Invalid revision history")
    for i, item in enumerate(history, 1):
        _required(item, ("revision", "actor", "timestamp", "rationale"))
        if item["revision"] != i or item["actor"] not in {"system", "model", "human"}:
            raise ValueError("Invalid revision entry")
    if record["human_approval_status"] == "accepted":
        if record["verification_status"] != "human_verified" or not history or history[-1]["actor"] != "human":
            raise ValueError("Only a human-reviewed claim can be accepted")
    if record["verification_status"] == "human_verified" and (not history or history[-1]["actor"] != "human"):
        raise ValueError("Human verification requires a human revision")
    return True


def authorize_claim_transition(before, after, actor):
    validate_claim(before)
    validate_claim(after)
    if actor not in {"system", "model", "human"}:
        raise ValueError("Unknown actor")
    if before["claim_id"] != after["claim_id"] or before["schema_version"] != after["schema_version"]:
        raise ValueError("Claim identity changed")
    if actor != "human" and (after["verification_status"] == "human_verified" or
                             after["human_approval_status"] != before["human_approval_status"]):
        raise ValueError("Only a human may finalize or change approval")
    if actor != "human":
        # Categories are semantic types, not a confidence score. Changing a category
        # (including hypothesis -> finding) requires an explicit human decision.
        if after["category"] != before["category"]:
            raise ValueError("Only a human may change a claim category")
        semantic_fields = ("text", "scope", "assumptions", "supporting_evidence_ids",
                           "conflicting_evidence_ids")
        if any(before[k] != after[k] for k in semantic_fields):
            if (after["verification_status"] not in {"unverified", "insufficient"}
                    or after["human_approval_status"] != "pending"):
                raise ValueError("Edited claims must return to unverified/pending review")
    if len(after["revision_history"]) != len(before["revision_history"]) + 1:
        raise ValueError("Transition must append exactly one revision")
    if after["revision_history"][:-1] != before["revision_history"] or after["revision_history"][-1]["actor"] != actor:
        raise ValueError("Revision history was rewritten")
    return True


OBJECTION_ORIGINS = {
    "truncated_source": "structural", "missing_named_table": "structural",
    "model_contradicted": "model_review", "model_uncertain": "model_review",
    "reversed_direction": "deterministic",
}


def validate_objection(item):
    _required(item, ("id", "kind", "origin", "status", "created_at"))
    if (item["kind"] not in OBJECTION_ORIGINS or OBJECTION_ORIGINS[item["kind"]] != item["origin"]
            or item["status"] not in {"open", "dismissed", "confirmed"}
            or not isinstance(item["created_at"], str) or not item["created_at"]):
        raise ValueError("Invalid objection")
    identity = {key: item[key] for key in ("kind", "origin", "created_at")}
    identity["details"] = item.get("details", {})
    if item["id"] != "obj:" + canonical_hash(identity):
        raise ValueError("Objection identity changed")
    return True
