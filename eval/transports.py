"""Replay by default. Live chat uses an explicit ceiling and never retries."""
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Transport:
    def __init__(self, config, cassette, *, approve_paid=False, request_cap=0, usd_cap=0):
        if (not isinstance(config["model"], str) or not config["model"] or
                type(config["max_tokens"]) is not int or config["max_tokens"] < 1):
            raise ValueError("Specify a model and positive output token ceiling")
        for key in ("input_usd_per_million", "output_usd_per_million"):
            if type(config[key]) not in (int, float) or not math.isfinite(config[key]) or config[key] < 0:
                raise ValueError("Invalid configured token pricing")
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

    def __call__(self, messages, api_key):
        cfg = self.config
        payload = dict(model=cfg["model"], messages=messages, max_tokens=cfg["max_tokens"],
                       response_format={"type": "json_object"})
        for option in ("enable_thinking", "thinking"):
            if option in cfg:
                payload[option] = cfg[option]
        key = digest([cfg["endpoint"], payload])
        self.requests += 1
        self.prompt_hashes.append(digest(messages))
        if key in self.records:
            return self.records[key]
        if not self.approve_paid:
            raise LookupError("Missing cassette reply for " + key)
        if not api_key:
            raise ValueError("Set RESEARCH_MODEL_API_KEY locally")
        if self.live_requests >= self.request_cap:
            raise RuntimeError("Request budget exhausted")
        url = urlsplit(cfg["endpoint"])
        if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("Expected a credential-free HTTPS endpoint")
        body = json.dumps(payload, ensure_ascii=False).encode()
        # Conservative configured allowance. Include provider reasoning tokens in max_tokens.
        input_bound = len(body) + 1024
        reserve = (input_bound * cfg["input_usd_per_million"] +
                   cfg["max_tokens"] * cfg["output_usd_per_million"]) / 1_000_000
        if not 0 < reserve <= self.usd_cap - self.reserved_usd:
            raise RuntimeError("Cost budget exhausted or pricing invalid")
        self.reserved_usd += reserve
        self.live_requests += 1
        request = Request(url.geturl(), data=body, headers={
            "Content-Type": "application/json", "Authorization": "Bearer " + api_key,
        })
        with build_opener(NoRedirect()).open(request, timeout=60) as response:
            choice = json.loads(response.read(1_000_000))["choices"][0]
        if choice["finish_reason"] != "stop":
            raise RuntimeError("Incomplete model output")
        reply = {"content": choice["message"]["content"].replace(api_key, "[redacted]")}
        self.records[key] = reply
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.records, indent=2) + "\n")
        temporary.replace(self.path)
        return reply
