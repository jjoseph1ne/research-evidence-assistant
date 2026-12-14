"""Replay by default. Live chat uses an explicit ceiling and never retries."""
import hashlib
import json
import math
from time import monotonic
from tempfile import NamedTemporaryFile
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class BudgetExceeded(RuntimeError):
    pass


class Transport:
    def __init__(self, config, cassette, *, approve_paid=False, request_cap=0, usd_cap=0, record_workflow=False):
        if (not isinstance(config["model"], str) or not config["model"] or
                type(config["max_tokens"]) is not int or config["max_tokens"] < 1):
            raise ValueError("Specify a model and positive output token ceiling")
        for key in ("input_usd_per_million", "output_usd_per_million"):
            if type(config[key]) not in (int, float) or not math.isfinite(config[key]) or config[key] < 0:
                raise ValueError("Invalid configured token pricing")
        if record_workflow and (not approve_paid or request_cap < 1 or not 0 < usd_cap < math.inf or Path(cassette).exists()):
            raise ValueError("Recording requires paid approval, finite budgets, and a new cassette")
        self.record_workflow = record_workflow
        self.events = []
        self.config = config
        self.path = Path(cassette)
        self.records = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.approve_paid = approve_paid
        self.request_cap = request_cap
        self.usd_cap = usd_cap
        self.requests = 0
        self.live_requests = 0
        self.reserved_usd = 0
        self.prompt_hashes = []

    def __call__(self, messages, api_key, *, response_format=None):
        cfg = self.config
        payload = dict(model=cfg["model"], messages=messages, max_tokens=cfg["max_tokens"],
                       response_format=response_format if response_format is not None else {"type": "json_object"})
        for option in ("enable_thinking", "thinking"):
            if option in cfg:
                payload[option] = cfg[option]
        key = digest([cfg["endpoint"], payload])
        self.requests += 1
        self.prompt_hashes.append(digest(messages))
        if key in self.records:
            reply = self.records[key]
            self.events.append({"request_sha256": key, "mode": "replay"})
            if reply.get("finish_reason", "stop") != "stop":
                raise RuntimeError("Incomplete model output")
            return reply
        if not self.approve_paid:
            raise LookupError("Missing cassette reply for " + key)
        if not api_key:
            raise ValueError("Set RESEARCH_MODEL_API_KEY locally")
        if self.live_requests >= self.request_cap:
            self.events.append({"request_sha256": key, "mode": "budget_blocked"})
            raise BudgetExceeded("Request budget exhausted")
        url = urlsplit(cfg["endpoint"])
        if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("Expected a credential-free HTTPS endpoint")
        body = json.dumps(payload, ensure_ascii=False).encode()
        # Conservative configured allowance. Include provider reasoning tokens in max_tokens.
        input_bound = len(body) + 1024
        reserve = (input_bound * cfg["input_usd_per_million"] +
                   cfg["max_tokens"] * cfg["output_usd_per_million"]) / 1_000_000
        if not 0 < reserve <= self.usd_cap - self.reserved_usd:
            self.events.append({"request_sha256": key, "mode": "budget_blocked"})
            raise BudgetExceeded("Cost budget exhausted or pricing invalid")
        self.reserved_usd += reserve
        self.live_requests += 1
        request = Request(url.geturl(), data=body, headers={
            "Content-Type": "application/json", "Authorization": "Bearer " + api_key,
        })
        started = monotonic()
        event = {"request_sha256": key, "mode": "live", "reserved_usd": reserve}
        self.events.append(event)
        try:
            with build_opener(NoRedirect()).open(request, timeout=60) as response:
                if response_format is not None:
                    event["http_status"] = response.status
                parsed = json.loads(response.read(1_000_000))
            choice = parsed["choices"][0]
            reply = {
                "content": (choice["message"].get("content") or "").replace(api_key, "[redacted]"),
                "finish_reason": choice["finish_reason"],
            }
            usage = parsed.get("usage") or {}
            event.update(finish_reason=reply["finish_reason"],
                         model=str(parsed.get("model", cfg["model"])).replace(api_key, "[redacted]"),
                         usage={k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                                if type(usage.get(k)) is int})
            self.records[key] = reply
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as temporary:
                temporary.write(json.dumps(self.records, indent=2) + "\n")
            Path(temporary.name).replace(self.path)
            if reply["finish_reason"] != "stop":
                raise RuntimeError("Incomplete model output")
            return reply
        except HTTPError as exc:
            event.update(http_status=exc.code, error_body=exc.read(65536).decode("utf-8", errors="replace").replace(api_key, "[redacted]"))
            raise
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
            event["error"] = type(exc).__name__
            raise
        finally:
            event["seconds"] = round(monotonic() - started, 6)
