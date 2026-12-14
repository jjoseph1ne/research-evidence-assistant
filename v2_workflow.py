"""Additive local V2 run service. Model output is always a pending candidate."""
from copy import deepcopy
from research_intent import from_question
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4

from claim_review import review_bundle
from table_extraction import bind_table, comparison_context, explicit_unit, has_external_unit_context, table_index
from retrieval_context import build_context
from evidence_coverage import inspect_evidence
from lesson_01 import load_evidence
from readiness.schema import VERSION, canonical_hash, evidence_id, validate_claim, validate_evidence, validate_objection, OBJECTION_ORIGINS
from structured_claims import extract_results, validate_results, FIELDS
from lesson_04_deepseek import missing_named_tables

ID = re.compile(r"[0-9a-f]{32}\Z")
MAX_RUN = 2_000_000


def now():
    return datetime.now(timezone.utc).isoformat()


def objection(details, created_at):
    kind = details.get("type")
    if kind is None:
        if details.get("directional_check") == "reversed_direction_flag":
            kind = "reversed_direction"
        elif details.get("review_status") == "objection_requires_resolution":
            kind = "model_contradicted"
        else:
            kind = "model_uncertain"
    item = dict(kind=kind, origin=OBJECTION_ORIGINS[kind], created_at=details.get("at", created_at),
                details=details)
    return dict(item, id="obj:" + canonical_hash(item), status="open")


def objection_view(run, candidate):
    claim_id = candidate["claim"]["claim_id"]
    events = {}
    for event in run["events"]:
        if event["type"] != "objection_resolution" or event["claim_id"] != claim_id:
            continue
        if event["objection_id"] in events:
            raise ValueError("Objection resolution history was rewritten")
        events[event["objection_id"]] = event
    result = {}
    reserved_ids = {item["id"] for item in candidate["objections"] if "id" in item}
    for index, raw in enumerate(candidate["objections"]):
        item = deepcopy(raw) if "id" in raw else objection({**raw, **({"legacy_index": index} if candidate["objections"].index(raw) != index else {})}, run["created_at"])
        validate_objection(item)
        if item["status"] != "open":
            raise ValueError("Stored objection resolutions must be append-only events")
        if item["id"] in result:
            original = item
            occurrence = index
            while item["id"] in result or item["id"] in reserved_ids:
                item = objection({**original.get("details", {}), "type": original["kind"],
                                  "at": original["created_at"], "duplicate_index": occurrence},
                                 original["created_at"])
                occurrence += 1
            validate_objection(item)
        event = events.get(item["id"])
        if event:
            if (event["resolution"] not in {"confirmed", "dismissed"} or
                    not isinstance(event.get("reason"), str) or not event["reason"].strip() or
                    (event["actor"] != "human" and not
                     (event["actor"] == "system" and item["kind"] == "missing_named_table"
                      and event["resolution"] == "dismissed")) or
                    (item["kind"] == "reversed_direction" and event["resolution"] == "dismissed")):
                raise ValueError("Invalid objection resolution")
            item.update(status=event["resolution"], resolution=deepcopy(event))
            validate_objection(item)
        result[item["id"]] = item
    if events.keys() - result.keys():
        raise ValueError("Resolution references an unknown objection")
    return list(result.values())


def can_accept(run, candidate):
    reviews = candidate["reviews"]
    objections = objection_view(run, candidate)
    return (bool(reviews) and not candidate["claim"]["conflicting_evidence_ids"]
            and all(item["status"] == "dismissed" for item in objections)
            and (reviews[-1]["review_status"] == "model_supported_pending_human"
                 or (bool(objections) and reviews[-1]["review_status"] in
                     {"uncertain_requires_review", "objection_requires_resolution"})
                 ) and reviews[-1].get("directional_check") != "reversed_direction_flag")


class V2Store:
    def __init__(self, root):
        self.root = Path(root)
        if self.root.is_symlink():
            raise ValueError("Symlink run directory")
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, run_id):
        if not isinstance(run_id, str) or not ID.fullmatch(run_id):
            raise ValueError("Invalid V2 run ID")
        if self.root.is_symlink():
            raise ValueError("Symlink run directory")
        path = self.root / (run_id + ".json")
        if path.is_symlink():
            raise ValueError("Symlink V2 run")
        return path

    def get(self, run_id):
        path = self._path(run_id)
        if not path.is_file() or path.stat().st_size > MAX_RUN:
            raise ValueError("V2 run missing or oversized")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("id") != run_id or record.get("schema_version") != "v2.0":
            raise ValueError("V2 run identity mismatch")
        return record

    def save(self, record, *, create=False):
        path = self._path(record["id"])
        if create != (not path.exists()):
            raise ValueError("V2 run overwrite or missing predecessor")
        raw = json.dumps(record, ensure_ascii=False, indent=2).encode()
        if len(raw) > MAX_RUN:
            raise ValueError("V2 run exceeds size limit")
        fd, name = tempfile.mkstemp(prefix=".v2-", dir=self.root)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            os.replace(name, path)
        finally:
            if os.path.exists(name):
                os.unlink(name)


class V2Workflow:
    def __init__(self, papers, store, *, rows_fn=load_evidence):
        self.papers = papers
        self.store = store
        self.rows_fn = rows_fn

    def _artifact(self, paper):
        if not isinstance(paper, str) or paper not in self.papers:
            raise ValueError("Unknown paper")
        entry = self.papers[paper]
        path = Path(entry["path"])
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file() or path.stat().st_size > 20 * 1024 * 1024:
            raise ValueError("Missing, linked or oversized paper artifact")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if entry.get("artifact_sha256") and digest != entry["artifact_sha256"]:
            raise ValueError("Paper artifact changed")
        version = entry.get("arxiv_id_versioned") or "snapshot-sha256:" + digest
        return entry, digest, version

    def _context(self, run, rows):
        if run["configuration"].get("retrieval") not in {"html_context_v1", "html_context_v2", "lexical_v1", "hybrid_v1", "hybrid_v2", "hybrid_v3", "legacy_aliases", "legacy_rank_v2"}:
            return None
        raw = Path(self.papers[run["paper_id"]]["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != run["artifact_sha256"]:
            raise ValueError("Paper artifact changed during retrieval")
        return build_context(rows, raw.decode("utf-8"))

    def _get(self, run_id):
        run = self.store.get(run_id)
        _, digest, version = self._artifact(run["paper_id"])
        if digest != run["artifact_sha256"] or version != run["document_version"]:
            raise ValueError("Paper artifact/version changed since this run")
        if run["question"] != run["authorized_scope"]:
            raise ValueError("Run scope changed")
        rows = dict(self.rows_fn(run["paper_id"])) if run["inspections"] else {}
        for eid, record in run["evidence"].items():
            validate_evidence(record)
            locator = record["locator"]["paragraph"]
            if (eid != record["evidence_id"] or record["paper_id"] != run["paper_id"]
                    or record["document_version"] != version or record["artifact_sha256"] != digest
                    or record["original"]["text"] != rows.get(locator)
                    or record["source_url"] != run["paper_url"] + "#" + locator):
                raise ValueError("Canonical evidence differs from the selected artifact")
        version = run["configuration"]["retrieval"]
        versions = (version,)
        if version in {"html_context_v1", "html_context_v2"}:
            versions = ("lexical_v1", "legacy_aliases", "legacy_rank_v2")
        context = self._context(run, list(rows.items())) if run["inspections"] else None
        ids_by_locator = {e["locator"]["paragraph"]: eid for eid, e in run["evidence"].items()}

        def matches(snapshot, version):
            expected = inspect_evidence(
                run["question"], list(rows.items()), run["paper_url"], snapshot["concepts"],
                limit=snapshot.get("limit", 4), context=context, version=version,
            )
            if "limit" in snapshot:
                expected["limit"] = snapshot["limit"]
            expected["paper"] = run["paper_id"]
            expected["canonical_evidence_ids"] = [ids_by_locator.get(e["id"]) for e in expected["evidence"]]
            return expected == snapshot and None not in expected["canonical_evidence_ids"]

        for version in versions:
            if all(matches(snapshot, version) for snapshot in run["inspections"]):
                break
        else:
            raise ValueError("Inspection snapshot differs from the selected artifact")
        if version != run["configuration"]["retrieval"]:
            run["configuration"]["resolved_retrieval"] = version
        for candidate in run["candidates"]:
            claim, structured = candidate["claim"], candidate["structured"]
            validate_claim(claim)
            inspection = run["inspections"][candidate["inspection_index"]]
            units = set()
            if "table_binding" in candidate:
                html = Path(self.papers[run["paper_id"]]["path"]).read_text(encoding="utf-8")
                tables = table_index(html, inspection)
                bound = bind_table(candidate["table_binding"], tables)
                # Existing claims can retain an unspecified unit, but will not be exempted at review.
                if structured["unit"] == "not_reported" and explicit_unit(candidate["table_binding"], tables):
                    bound["unit"] = "not_reported"
                if bound != {key: structured[key] for key in FIELDS}:
                    raise ValueError("Table binding differs from the selected artifact")
                units.add((bound["source_id"], bound["unit"]))
            original = validate_results({"results": [{k: structured[k] for k in FIELDS}],
                                         "missing_evidence": []}, inspection,
                                        verified_table_units=units)["results"][0]
            records = [run["evidence"].get(eid) for eid in claim["supporting_evidence_ids"]]
            if (original != structured or claim["claim_id"] != structured["claim_id"]
                    or claim["text"] != structured["quote"] or len(records) != 1
                    or not records[0] or records[0]["locator"]["paragraph"] != structured["source_id"]):
                raise ValueError("Candidate or supporting evidence changed")
        return run

    def start(self, question, paper, scope=None, *, retrieval="hybrid_v2"):
        if retrieval not in {"lexical_v1", "hybrid_v1", "hybrid_v2", "hybrid_v3"}:
            raise ValueError("Unknown retrieval version")
        if not isinstance(question, str) or not 5 <= len(question.strip()) <= 500:
            raise ValueError("Question must be 5–500 characters")
        if scope is None:
            scope = question
        if not isinstance(scope, str) or scope != question:
            raise ValueError("Initial authorized scope must be the exact question")
        entry, digest, version = self._artifact(paper)
        run = {"schema_version": "v2.0", "id": uuid4().hex, "created_at": now(),
               "question": question, "authorized_scope": scope, "paper_id": paper,
               "document_version": version, "artifact_sha256": digest,
               "paper_url": entry["url"], "paper_title": entry["title"],
               "consents": [], "configuration": {"mode": "local_v2", "max_model_requests": 0, "retrieval": retrieval},
               "inspections": [], "evidence": {}, "candidates": [], "events": []}
        self.store.save(run, create=True)
        return deepcopy(run)

    def get(self, run_id):
        run = self._get(run_id)
        for candidate in run["candidates"]:
            candidate["objections"] = objection_view(run, candidate)
        return run

    def inspect(self, run_id, concepts=(), *, limit=4):
        run = self._get(run_id)
        rows = list(self.rows_fn(run["paper_id"]))
        inspection = inspect_evidence(run["question"], rows,
                                      run["paper_url"], concepts, limit=limit, context=self._context(run, rows),
                                      version=run["configuration"].get("resolved_retrieval", run["configuration"]["retrieval"]))
        if limit != 4:
            inspection["limit"] = limit
        inspection["paper"] = run["paper_id"]
        full_rows = dict(rows)
        ids = []
        for item in inspection["evidence"]:
            full_text = full_rows.get(item["id"])
            if (not isinstance(full_text, str) or not full_text.startswith(item["text"]) or
                    hashlib.sha256(full_text.encode()).hexdigest() != item["artifact_text_sha256"]):
                raise ValueError("Bounded excerpt differs from source artifact")
            record = {"record_type": "evidence", "schema_version": VERSION,
                      "paper_id": run["paper_id"], "document_version": run["document_version"],
                      "source_url": item["url"], "artifact_sha256": run["artifact_sha256"],
                      "modality": "table" if item["kind"] == "table" else "text",
                      "original": {"text": full_text}, "locator": {"paragraph": item["id"]},
                      "context": "Full extracted HTML record; inspection contains the bounded excerpt and truncation flag", "caption": "",
                      "extraction": {"method": "lesson_01 HTML parser + bounded evidence_coverage", "version": "1"}}
            record["original_sha256"] = canonical_hash(record["original"])
            record["evidence_id"] = evidence_id(record)
            validate_evidence(record)
            prior = run["evidence"].get(record["evidence_id"])
            if prior is not None and prior != record:
                raise ValueError("Evidence ID content conflict")
            run["evidence"][record["evidence_id"]] = record
            ids.append(record["evidence_id"])
        inspection["canonical_evidence_ids"] = ids
        run["inspections"].append(inspection)
        run["events"].append({"type": "inspection", "at": now(), "evidence_ids": ids})
        tables = [row for row in inspection["evidence"] if row["kind"] == "table"]
        for candidate in run["candidates"]:
            for item in objection_view(run, candidate):
                if item["kind"] != "missing_named_table" or item["status"] != "open":
                    continue
                quote = candidate["structured"]["quote"]
                if tables and not missing_named_tables(quote, tables):
                    run["events"].append(dict(type="objection_resolution", at=now(),
                        claim_id=candidate["claim"]["claim_id"], objection_id=item["id"],
                        resolution="dismissed", reason="Later inspection returned the referenced tables.",
                        actor="system", inspection_index=len(run["inspections"]) - 1))
        self.store.save(run)
        return deepcopy(inspection)

    def _latest_bundle(self, run):
        if not run["inspections"]:
            raise ValueError("Inspect local evidence first")
        inspection = deepcopy(run["inspections"][-1])
        ids = inspection.pop("canonical_evidence_ids")
        if len(ids) != len(inspection["evidence"]):
            raise ValueError("Inspection evidence count changed")
        for item, eid in zip(inspection["evidence"], ids):
            record = run["evidence"].get(eid)
            if (not record or record["locator"]["paragraph"] != item["id"] or
                    not record["original"]["text"].startswith(item["text"]) or
                    hashlib.sha256(record["original"]["text"].encode()).hexdigest() != item["artifact_text_sha256"]):
                raise ValueError("Inspection evidence changed")
            validate_evidence(record)
        return inspection, ids

    def extract(self, run_id, *, consent=False, request_fn=None, api_key=None, intent=None, span_protocol=False):
        if consent is not True or request_fn is None or not api_key:
            raise ValueError("Separate paid model-input consent and transport required")
        run = self._get(run_id)
        inspection, ids = self._latest_bundle(run)
        replies = []
        diagnostics = {}
        def capture(messages, key):
            reply = request_fn(messages, key)
            if isinstance(reply, dict) and isinstance(reply.get("content"), str):
                content = reply["content"][:40000].replace(key, "[redacted]")
                replies.append(content)
            return reply
        try:
            table_html = None
            if span_protocol and any(e.get("kind") == "table" for e in inspection["evidence"]):
                table_html = Path(self.papers[run["paper_id"]]["path"]).read_text(encoding="utf-8")
            claims = extract_results(inspection, api_key, capture, intent=intent,
                                     span_protocol=span_protocol, table_html=table_html, diagnostics=diagnostics)
        except (ValueError, RuntimeError, OSError, TypeError, KeyError) as exc:
            run["events"].append({"type": "extraction_unavailable", "at": now(),
                                  "error": type(exc).__name__, "empty_reason": "extraction_failure", "raw_replies": replies,
                                  "diagnostics": diagnostics})
            self.store.save(run)
            return {"status": "extraction_unavailable", "empty_reason": "extraction_failure",
                    "diagnostics": diagnostics}
        diagnostics["candidate_validation"] = {
            "accepted": len(claims["results"]), "rejected": len(claims.get("rejected_candidates", [])),
        }
        run["consents"].append({"type": "paid_extraction", "at": now(), "max_calls": 1,
                                "question_sha256": hashlib.sha256(run["question"].encode()).hexdigest()})
        for item in claims["results"]:
            if any(x["claim"]["claim_id"] == item["claim_id"] for x in run["candidates"]):
                continue
            self._add_candidate(run, inspection, ids, item)
            binding = claims.get("table_bindings", {}).get(item["claim_id"])
            if binding is not None:
                run["candidates"][-1]["table_binding"] = binding
        run["events"].append({"type": "extraction", "at": now(),
                              "claim_ids": [x["claim_id"] for x in claims["results"]],
                              "missing_evidence": claims["missing_evidence"], "empty_reason": claims.get("empty_reason", "none"),
                              "rejected_candidates": claims.get("rejected_candidates", []),
                              "format_note": claims.get("format_note"), "diagnostics": diagnostics,
                              "clarification_options": claims.get("clarification_options", []),
                              "research_intent": from_question(inspection["question"], intent), "raw_replies": replies})
        self.store.save(run)
        return deepcopy({"claims": claims, "candidate_count": len(run["candidates"]), "diagnostics": diagnostics})

    def _add_candidate(self, run, inspection, ids, item):
        source = next((x for x in inspection["evidence"] if x["id"] == item["source_id"]), None)
        if source is None:
            raise ValueError("Candidate source outside inspection")
        eid = ids[inspection["evidence"].index(source)]
        claim = {"record_type": "claim", "schema_version": VERSION,
                 "claim_id": item["claim_id"], "text": item["quote"],
                 "category": "direct_finding", "supporting_evidence_ids": [eid],
                 "conflicting_evidence_ids": [], "scope": run["authorized_scope"],
                 "assumptions": ["source-backed candidate; semantic judgment pending independent review"],
                 "verification_status": "unverified", "human_approval_status": "pending",
                 "revision_history": []}
        validate_claim(claim)
        run["candidates"].append({"claim": claim, "structured": item,
                                  "inspection_index": len(run["inspections"]) - 1,
                                  "reviews": [], "objections": [
                                      objection({"type": reason}, now()) for reason in (
                                          ["truncated_source"] if source["truncated"] else []
                                      ) + (["missing_named_table"] if missing_named_tables(
                                          item["quote"], [e for e in inspection["evidence"] if e["kind"] == "table"]) else [])
                                  ]})

    def review(self, run_id, *, consent=False, request_fn=None, api_key=None, max_claims=3, citation_protocol="span_v1", review_output="json_object"):
        if consent is not True or request_fn is None or not api_key:
            raise ValueError("Separate paid review consent and transport required")
        if type(max_claims) is not int or not 1 <= max_claims <= 3:
            raise ValueError("Review budget must be 1–3")
        run = self._get(run_id)
        inspection, _ = self._latest_bundle(run)
        indexed = [x for x in run["candidates"] if x["inspection_index"] == len(run["inspections"]) - 1
                   and x["claim"]["human_approval_status"] == "pending"]
        if not indexed:
            raise ValueError("No pending candidates for current inspection")
        raw = {"results": [x["structured"] for x in indexed],
               "missing_evidence": []}
        # Use the existing reconstruction and six-check reviewer, not a second parser.
        bundle = {"inspection": inspection, "claims": {
            "question": inspection["question"], "results": raw["results"],
            "missing_evidence": raw["missing_evidence"],
            "validation_status": "structural_checks_passed", "semantic_status": "pending_human_review",
            "coverage_status": inspection["coverage_status"]}}
        rows = list(self.rows_fn(run["paper_id"]))
        bound_candidates = [x for x in indexed if "table_binding" in x]
        verified_unitless_claim_ids = set()
        annotations = {}
        if bound_candidates:
            html = Path(self.papers[run["paper_id"]]["path"]).read_text(encoding="utf-8")
            tables = table_index(html, inspection)
            for candidate in bound_candidates:
                binding = candidate["table_binding"]
                cid = candidate["claim"]["claim_id"]
                table = tables[binding["table_id"]]
                annotations[cid] = dict(source_id=table["source"]["id"], notes=table["notes"],
                                        unit=explicit_unit(binding, tables), comparison=comparison_context(binding, table), cells={
                    check: table["rows"][binding[role + "_row_id"]][binding["value_column_id"]]
                    for check, role in (("baseline_mapping", "baseline"), ("result_mapping", "result"))
                    if role + "_row_id" in binding
                })
                if (candidate["structured"]["unit"] == "not_reported"
                        and not has_external_unit_context(binding, tables)):
                    verified_unitless_claim_ids.add(cid)
        output = review_bundle(bundle, rows, run["paper_url"],
                               run["paper_id"], api_key, request_fn, max_claims, context=self._context(run, rows),
                               artifact=run["artifact_sha256"] if citation_protocol == "span_v1" else None,
                               retrieval_version=run["configuration"].get("resolved_retrieval", run["configuration"]["retrieval"]),
                               verified_unitless_claim_ids=verified_unitless_claim_ids, table_annotations=annotations, review_output=review_output)
        run["consents"].append({"type": "paid_review", "at": now(), "max_calls": max_claims})
        by_id = {x["claim"]["claim_id"]: x for x in indexed}
        for result in output["results"]:
            candidate = by_id[result["claim_id"]]
            if isinstance(result.get("raw_review"), dict):
                content = result["raw_review"].get("content", "")
                result["raw_review"] = {"content": content[:40000].replace(api_key, "[redacted]")} if isinstance(content, str) else {}
            candidate["reviews"].append(result)
            if (result.get("directional_check") == "reversed_direction_flag" or
                    result["review_status"] in {"uncertain_requires_review", "objection_requires_resolution"}):
                candidate["objections"].append(objection({
                    "at": now(), "review_status": result["review_status"],
                    "review_index": len(candidate["reviews"]) - 1,
                    "review": result.get("review"), "directional_check": result.get("directional_check"),
                }, now()))
        run["events"].append({"type": "review", "at": now(), "claim_ids": list(by_id)})
        self.store.save(run)
        return deepcopy(output)

    def decide(self, run_id, claim_id, decision, reason):
        if decision not in {"accepted", "needs_revision", "rejected"} or not isinstance(reason, str) or not reason.strip() or len(reason) > 1000:
            raise ValueError("Human decision and reason required")
        run = self._get(run_id)
        candidate = next((x for x in run["candidates"] if x["claim"]["claim_id"] == claim_id), None)
        if candidate is None:
            raise ValueError("Unknown claim")
        self._record_decision(run, candidate, decision, reason)
        self.store.save(run)
        return deepcopy(candidate)

    def resolve_objection(self, run_id, claim_id, objection_id, resolution, reason, *, actor):
        if actor != "human":
            raise ValueError("Only a human can resolve an objection")
        if resolution not in {"dismissed", "confirmed"} or not isinstance(reason, str) or not reason.strip() or len(reason) > 1000:
            raise ValueError("Provide a resolution and human reason")
        run = self._get(run_id)
        candidate = next((c for c in run["candidates"] if c["claim"]["claim_id"] == claim_id), None)
        item = next((o for o in objection_view(run, candidate) if o["id"] == objection_id), None) if candidate else None
        if not item or item["status"] != "open":
            raise ValueError("Unknown or resolved objection")
        if resolution == "dismissed" and item["kind"] == "reversed_direction":
            raise ValueError("Confirm or revise a reversed direction")
        decision = "rejected" if resolution == "confirmed" else candidate["claim"]["human_approval_status"]
        if decision != candidate["claim"]["human_approval_status"]:
            self._record_decision(run, candidate, decision, reason)
        else:
            history = candidate["claim"]["revision_history"]
            history.append(dict(revision=len(history) + 1, actor="human", timestamp=now(), rationale=reason))

        run["events"].append(dict(type="objection_resolution", at=now(), claim_id=claim_id,
                                  objection_id=objection_id, resolution=resolution, reason=reason, actor="human"))
        self.store.save(run)
        return objection_view(run, candidate)

    def _record_decision(self, run, candidate, decision, reason):
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 1000:
            raise ValueError("Human decision reason required")
        claim = candidate["claim"]
        if decision == "accepted":
            if not can_accept(run, candidate):
                raise ValueError("Unresolved objection or incomplete review blocks acceptance")
            for eid in claim["supporting_evidence_ids"]:
                validate_evidence(run["evidence"][eid])
            claim["verification_status"] = "human_verified"
        else:
            claim["verification_status"] = "unverified"
        claim["human_approval_status"] = decision
        claim["revision_history"].append({"revision": len(claim["revision_history"]) + 1,
                                          "actor": "human", "timestamp": now(), "rationale": reason})
        validate_claim(claim)
        run["events"].append({"type": "human_decision", "at": now(),
                              "claim_id": claim["claim_id"], "decision": decision, "reason": reason})

    def revise(self, run_id, claim_id, changes, reason):
        if not isinstance(changes, dict) or not changes or not changes.keys() <= FIELDS:
            raise ValueError("Provide revised structured fields only")
        run = self._get(run_id)
        prior = next((c for c in run["candidates"] if c["claim"]["claim_id"] == claim_id), None)
        if prior is None or prior["inspection_index"] != len(run["inspections"]) - 1:
            raise ValueError("Revision requires a candidate from the current inspection")
        if "table_binding" in prior:
            raise ValueError("Table-bound claims must be re-extracted by selecting cells")
        inspection, _ = self._latest_bundle(run)
        item = {k: prior["structured"][k] for k in FIELDS} | changes
        revised = validate_results({"results": [item], "missing_evidence": []}, inspection)["results"][0]
        if any(c["claim"]["claim_id"] == revised["claim_id"] for c in run["candidates"]):
            raise ValueError("Revision must change the candidate and cannot replace existing history")
        self._record_decision(run, prior, "needs_revision", reason)
        self._add_candidate(run, inspection, run["inspections"][-1]["canonical_evidence_ids"], revised)
        run["candidates"][-1]["supersedes"] = claim_id
        self.store.save(run)
        return deepcopy(run["candidates"][-1])

    def export(self, run_id, *, final=False):
        run = self._get(run_id)
        claims = []
        for candidate in run["candidates"]:
            claim = candidate["claim"]
            validate_claim(claim)
            if final and (claim["human_approval_status"] != "accepted" or
                          claim["verification_status"] != "human_verified" or not can_accept(run, candidate)):
                continue
            for eid in claim["supporting_evidence_ids"]:
                if eid not in run["evidence"]:
                    raise ValueError("Supporting evidence missing")
                validate_evidence(run["evidence"][eid])
            claims.append({"claim": deepcopy(claim), "structured": deepcopy(candidate["structured"]),
                           "reviews": deepcopy(candidate["reviews"]),
                           "review_status": candidate["reviews"][-1]["review_status"] if candidate["reviews"] else "not_reviewed",
                           "objections": objection_view(run, candidate),
                           **({"table_binding": deepcopy(candidate["table_binding"])}
                              if "table_binding" in candidate else {})})
        if final and not claims:
            raise ValueError("No human-verified, unobstructed claims for final export")
        return {"export_type": "final_findings" if final else "draft_with_unresolved_states",
                "run_id": run["id"], "question": run["question"], "paper_id": run["paper_id"],
                "document_version": run["document_version"], "artifact_sha256": run["artifact_sha256"],
                "claims": claims, "evidence": [deepcopy(run["evidence"][eid]) for claim in claims
                                              for eid in claim["claim"]["supporting_evidence_ids"]]}
