"""Local browser workspace for the Research Evidence Assistant.

Run: python3 research_app.py --fixture
     python3 research_app.py --live
The live mode reads DEEPSEEK_API_KEY or the macOS Keychain on the server.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import time
from urllib.parse import urlparse
from uuid import uuid4
from threading import RLock
from v2_workflow import V2Workflow, V2Store
from generic_planning import propose
from lesson_04_deepseek import deepseek_request

from lesson_01 import PAPERS, load_evidence
from discovery_workspace import DiscoveryWorkspace
from lesson_04_deepseek import audit_card, audit_field, read_key_from_keychain, run_live


ROOT = Path(__file__).parent
WEB = ROOT / "research_web" / "index.html"
RUNS = ROOT / "app_runs"
FIELDS = ("mechanism", "measured", "next_step")
DECISIONS = ("accepted", "needs_revision", "rejected")
FIXTURE_QUESTION = "How does SpaceTimePilot evaluate independent animation-time control?"


def fixture_card(paper):
    """Curated, fixed example tied to saved SpaceTimePilot passages."""
    if paper != "spacetimepilot":
        raise ValueError("演示模式只提供 SpaceTimePilot 固定样例")
    wanted = ("S3.SS2.SSS1.p4.1", "S4.SS1.SSS1.p1.1")
    paragraphs = dict(load_evidence(paper))
    hits = [{"paragraph": passage_id, "text": paragraphs[passage_id],
             "url": f"{PAPERS[paper]['url']}#{passage_id}"} for passage_id in wanted]
    return {
        "mechanism": "论文使用独立的动画时间信号。源与目标时间先做正弦嵌入，再经两层一维卷积映射到视频潜变量帧，随后加到相机特征和视频 token 上。",
        "measured": "时间控制实验固定目标相机，只改变时间信号；在合成 Cam×Time 测试场景中评估倒放、慢放、子弹时间等模式，并报告 PSNR、SSIM 和 LPIPS。",
        "next_step": "在有匹配真值的动态场景里固定相机，分别要求正常播放与倒放，比较逐帧图像误差，并记录场景状态是否对应指定时间。",
        "sources": hits, "queries": ["time embedding 1D convolution", "fixed camera pose varying temporal control"],
        "trace": [
            {"type": "tool_request", "turn": 1, "tool": "find_evidence",
             "query": "time embedding 1D convolution"},
            {"type": "tool_result", "turn": 1, "source_ids": [wanted[0]]},
            {"type": "tool_request", "turn": 2, "tool": "find_evidence",
             "query": "fixed camera pose varying temporal control"},
            {"type": "tool_result", "turn": 2, "source_ids": [wanted[1]]},
        ],
    }


def analyze(question, paper, mode, fixture=False, run_fn=run_live, audit_fn=audit_card,
            graph_audit_fn=audit_field):
    if not isinstance(question, str) or not 5 <= len(question.strip()) <= 500:
        raise ValueError("研究问题需为 5–500 个字符")
    if paper not in PAPERS:
        raise ValueError("未知论文")
    if mode not in ("single", "reviewed", "graph"):
        raise ValueError("未知分析模式")
    if fixture and (paper != "spacetimepilot" or question.strip() != FIXTURE_QUESTION):
        raise ValueError("演示模式使用固定问题；请选择实时模式来提问其他内容")
    started = time.monotonic()
    if fixture:
        card = fixture_card(paper)
        audit = {field: {"status": "fixture", "reason": "脚本演示，未调用 DeepSeek。"}
                 for field in FIELDS} if mode != "single" else None
    else:
        key = os.environ.get("DEEPSEEK_API_KEY") or read_key_from_keychain()
        if not key:
            raise RuntimeError("未找到 DeepSeek API key；请先在终端运行 lesson_04_deepseek.py --save-key")
        card = run_fn(question, key, paper=paper)
        if mode == "reviewed":
            audit = audit_fn(question, card, key)
        elif mode == "graph":
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(lambda field: graph_audit_fn(question, card, key, field), FIELDS))
            audit = dict(zip(FIELDS, results))
        else:
            audit = None
    record = {
        "id": uuid4().hex, "created_at": datetime.now(timezone.utc).isoformat(),
        "question": question.strip(), "paper": paper, "paper_title": PAPERS[paper]["title"],
        "mode": mode, "fixture": fixture,
        "reviewer_branches": 3 if mode == "graph" else (1 if mode == "reviewed" else 0),
        "latency_seconds": round(time.monotonic() - started, 2),
        "card": {field: card[field] for field in FIELDS},
        "sources": [{"id": s["paragraph"], "text": s["text"], "url": s["url"]}
                    for s in card["sources"]],
        "queries": card["queries"], "trace": card.get("trace", []),
        "audit": audit, "feedback": {},
        "retrieved_passages": card.get("retrieved_passages"),
    }
    if PAPERS[paper].get("artifact_sha256"):
        record["paper_provenance"] = {key: PAPERS[paper][key] for key in
            ("arxiv_id_versioned", "artifact_sha256", "url", "coverage", "license_notice")}
    return record


def review_saved(source, mode, fixture=False, audit_fn=audit_card,
                 graph_audit_fn=audit_field):
    """Review a frozen saved card, without rerunning research or retrieval."""
    if mode not in ("reviewed", "graph"):
        raise ValueError("固定研究卡只能选择整卡核查或三项并行核查")
    if not source.get("card") or not source.get("sources"):
        raise ValueError("来源记录缺少研究卡或引用")
    started = time.monotonic()
    card = {**source["card"], "queries": source["queries"],
            "sources": [{"paragraph": item["id"], "text": item["text"],
                         "url": item["url"]} for item in source["sources"]],
            "trace": source.get("trace", []),
            "retrieved_passages": source.get("retrieved_passages")}
    if fixture:
        audit = {field: {"status": "fixture", "reason": "脚本演示，未调用 DeepSeek。"}
                 for field in FIELDS}
    else:
        key = os.environ.get("DEEPSEEK_API_KEY") or read_key_from_keychain()
        if not key:
            raise RuntimeError("未找到 DeepSeek API key；请先在终端运行 lesson_04_deepseek.py --save-key")
        if mode == "reviewed":
            audit = audit_fn(source["question"], card, key)
        else:
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(lambda field: graph_audit_fn(source["question"], card, key, field), FIELDS))
            audit = dict(zip(FIELDS, results))
    return {
        "id": uuid4().hex, "created_at": datetime.now(timezone.utc).isoformat(),
        "question": source["question"], "paper": source["paper"],
        "paper_title": source["paper_title"], "mode": mode, "fixture": fixture,
        "parent_id": source["id"], "evaluation_kind": "fixed_card_review",
        "reviewer_branches": 1 if mode == "reviewed" else 3,
        "latency_seconds": round(time.monotonic() - started, 2),
        "card": source["card"].copy(), "sources": [item.copy() for item in source["sources"]],
        "queries": source["queries"].copy(), "trace": source.get("trace", []).copy(),
        "audit": audit, "feedback": {},
        "retrieved_passages": source.get("retrieved_passages"),
        **({"paper_provenance": source["paper_provenance"]} if "paper_provenance" in source else {}),
    }


def compare_runs(left, right):
    """Compare saved outputs for the same research question without model calls."""
    if left["paper"] != right["paper"] or left["question"].strip() != right["question"].strip():
        raise ValueError("只能对照同一篇论文、同一个研究问题的记录")

    def summary(record):
        audit = record.get("audit") or {}
        statuses = [item.get("status", "") for item in audit.values()]
        return {
            "id": record["id"], "mode": record["mode"], "fixture": record["fixture"],
            "reviewer_branches": record.get("reviewer_branches", {"single": 0, "reviewed": 1, "graph": 3}.get(record["mode"], 0)),
            "latency_seconds": record["latency_seconds"],
            "query_count": len(record["queries"]), "source_count": len(record["sources"]),
            "review_status": "fixture" if record["fixture"] and audit else (
                "completed" if audit else "not_run"),
            "audit_statuses": statuses,
            "card": record["card"], "sources": record["sources"], "audit": record["audit"],
        }

    right_ids = {source["id"] for source in right["sources"]}
    return {"question": left["question"], "paper_title": left["paper_title"],
            "same_card": (left["card"] == right["card"] and left["sources"] == right["sources"]),
            "fixed_card_pair": (left.get("evaluation_kind") == "fixed_card_review"
                                and right.get("evaluation_kind") == "fixed_card_review"
                                and left.get("parent_id") == right.get("parent_id")),
            "shared_source_ids": [source["id"] for source in left["sources"]
                                  if source["id"] in right_ids],
            "left": summary(left), "right": summary(right)}


class RunStore:
    def __init__(self, root=RUNS):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, record):
        path = self.root / f"{record['id']}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    def get(self, run_id):
        if not isinstance(run_id, str) or len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
            raise ValueError("无效记录编号")
        path = self.root / f"{run_id}.json"
        if not path.is_file():
            raise ValueError("找不到该记录")
        return json.loads(path.read_text(encoding="utf-8"))

    def list(self):
        records = []
        for path in self.root.glob("*.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            records.append({key: record[key] for key in
                            ("id", "created_at", "question", "paper", "mode", "fixture")})
        return sorted(records, key=lambda item: item["created_at"], reverse=True)[:100]

    def feedback(self, run_id, field, decision, note):
        if field not in FIELDS or decision not in DECISIONS:
            raise ValueError("无效的反馈字段或决定")
        if not isinstance(note, str) or len(note) > 1000:
            raise ValueError("反馈说明不能超过 1000 字")
        record = self.get(run_id)
        record["feedback"][field] = {"decision": decision, "note": note.strip(),
                                     "updated_at": datetime.now(timezone.utc).isoformat()}
        self.save(record)
        return record


def make_handler(store, fixture, discovery_workspace=None, *, v2=None, model_request=None):
    workspace = discovery_workspace if discovery_workspace is not None else DiscoveryWorkspace(PAPERS)

    lock = RLock()
    csrf = uuid4().hex

    def workflow():
        nonlocal v2
        if v2 is None:
            v2 = V2Workflow(workspace.papers, V2Store(store.root / "v2"))
        return v2

    def model(body):
        if body.get("approve_paid_public_input") is not True:
            raise ValueError("Confirm public input and the paid request budget")
        if model_request is not None:
            return model_request, "offline-fixture"
        if fixture:
            raise ValueError("No model transport configured in fixture mode")
        key = os.environ.get("DEEPSEEK_API_KEY") or read_key_from_keychain()
        if not key:
            raise ValueError("DeepSeek API key unavailable")
        return deepseek_request, key

    def dispatch(action, body):
        if action == "plan":
            proposed = None
            if body.get("planner") == "model":
                request, key = model(body)
                proposed = propose(body.get("question"), key, request)
            return workspace.plan({**body, "bound": True}, proposed=proposed)
        if action in {"search", "screen", "import"}:
            if fixture and discovery_workspace is None and action != "screen":
                raise ValueError("External requests are disabled in fixture mode")
            if action == "import" and not body.get("session_id"):
                raise ValueError("Select an exact version from the reviewed search")
            return {"search": workspace.search, "screen": workspace.decision,
                    "import": workspace.import_selected}[action](body)
        flow = workflow()
        rid = body.get("run_id")
        if action == "start":
            return flow.start(body.get("question"), body.get("paper"))
        if action == "get":
            return flow.get(rid)
        if action == "inspect":
            return flow.inspect(rid, body.get("concepts", []))
        if action in {"extract", "review"}:
            request, key = model(body)
            return getattr(flow, action)(rid, consent=True, request_fn=request, api_key=key)
        if action == "decision":
            return flow.decide(rid, body.get("claim_id"), body.get("decision"), body.get("reason"))
        if action == "revise":
            return flow.revise(rid, body.get("claim_id"), body.get("changes"), body.get("reason"))
        if action == "export":
            return flow.export(rid, final=body.get("final") is True)
        raise ValueError("Unknown V2 action")

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, value):
            data = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def check_discovery_origin(self):
            port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            host = self.headers.get("Host")
            origin = self.headers.get("Origin")
            return host in hosts and (origin is None or origin == f"http://{host}")

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                data = WEB.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/api/v2/config":
                if not self.check_discovery_origin():
                    return self.send_json(403, {"error": "Local origin required"})
                self.send_json(200, {"csrf": csrf, "fixture": fixture or model_request is not None,
                                     "mock_model": model_request is not None})
            elif path == "/api/config":
                self.send_json(200, {"fixture": fixture,
                                     "fixture_question": FIXTURE_QUESTION if fixture else None,
                                     "papers": [{"id": k, "title": v["title"]}
                                                for k, v in PAPERS.items()]})
            elif path == "/api/discovery/library":
                if not self.check_discovery_origin():
                    return self.send_json(403, {"error": "仅允许本地同源请求"})
                self.send_json(200, workspace.library())
            elif path == "/api/runs":
                self.send_json(200, store.list())
            elif path.startswith("/api/runs/"):
                try:
                    self.send_json(200, store.get(path.removeprefix("/api/runs/")))
                except ValueError as exc:
                    self.send_json(404, {"error": str(exc)})
            else:
                self.send_json(404, {"error": "未知路径"})

        def do_POST(self):
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self.send_json(415, {"error": "只接受 JSON"})
            path = urlparse(self.path).path
            if path.startswith("/api/discovery/") and not self.check_discovery_origin():
                return self.send_json(403, {"error": "仅允许本地同源请求"})
            if path.startswith("/api/v2/") and (not self.check_discovery_origin() or
                    self.headers.get("X-Research-CSRF") != csrf):
                return self.send_json(403, {"error": "Local origin and session token required"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 10000:
                    raise ValueError("请求大小不正确")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("请求必须是对象")
                path = urlparse(self.path).path
                if path.startswith("/api/v2/"):
                    with lock:
                        self.send_json(200, dispatch(path.removeprefix("/api/v2/"), body))
                elif path == "/api/discovery/plan":
                    self.send_json(200, workspace.plan(body))
                elif path == "/api/discovery/search":
                    self.send_json(200, workspace.search(body))
                elif path == "/api/discovery/decision":
                    self.send_json(200, workspace.decision(body))
                elif path == "/api/discovery/import":
                    self.send_json(200, workspace.import_selected(body))
                elif path == "/api/analyze":
                    record = analyze(body.get("question"), body.get("paper"),
                                     body.get("mode"), fixture=fixture)
                    store.save(record)
                    self.send_json(200, record)
                elif path == "/api/feedback":
                    record = store.feedback(body.get("id"), body.get("field"),
                                            body.get("decision"), body.get("note", ""))
                    self.send_json(200, record)
                elif path == "/api/compare":
                    self.send_json(200, compare_runs(store.get(body.get("left_id")),
                                                      store.get(body.get("right_id"))))
                elif path == "/api/review-saved":
                    source = store.get(body.get("source_id"))
                    record = review_saved(source, body.get("mode"), fixture=fixture)
                    store.save(record)
                    self.send_json(200, record)
                else:
                    self.send_json(404, {"error": "未知路径"})
            except (ValueError, json.JSONDecodeError) as exc:
                self.send_json(400, {"error": str(exc)})
            except (RuntimeError, OSError) as exc:
                self.send_json(503, {"error": str(exc)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fixture", action="store_true", help="Scripted, free demonstration")
    group.add_argument("--live", action="store_true", help="Use DeepSeek and saved key")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(RunStore(), args.fixture))
    print(f"研究助手已启动：http://127.0.0.1:{args.port}  模式：{'演示' if args.fixture else 'DeepSeek 实时'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
