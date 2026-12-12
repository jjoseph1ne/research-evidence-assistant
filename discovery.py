"""Bounded arXiv discovery; metadata only. No LLM or automatic paper import.

CLI: python3 discovery.py --question '...' --query 'cat:cs.CV AND all:"video diffusion"'
Only explicitly supplied public search queries are sent to arXiv.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import re
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
import xml.etree.ElementTree as ET

from vendor.paper_lookup.atom import NS, collapse_ws, parse_entry

ENDPOINT = "https://export.arxiv.org/api/query"
MAX_BYTES = 2 * 1024 * 1024
MODERN = r"\d{4}\.\d{4,5}"
LEGACY = r"[a-z][a-z0-9.-]*/\d{7}"
ID_PATTERN = re.compile(rf"(?:{MODERN}|{LEGACY})(?:v[1-9]\d*)?", re.ASCII)


class DiscoveryError(RuntimeError):
    """An explicit provider or validation failure, never an empty search."""


def normalize_id(value):
    if not isinstance(value, str):
        raise ValueError("Expected an arXiv ID or URL")
    value = value.strip()
    if value.lower().startswith("arxiv:"):
        value = value[6:]
    if "://" in value:
        parts = urlsplit(value)
        if (parts.scheme not in ("http", "https") or parts.netloc.lower() not in
                ("arxiv.org", "www.arxiv.org", "export.arxiv.org") or parts.query):
            raise ValueError("Only arXiv paper URLs are supported")
        match = re.fullmatch(r"/(?:abs|html|pdf)/(.+?)/?", parts.path)
        if not match:
            raise ValueError("Expected arXiv paper URL")
        value = match.group(1).removesuffix(".pdf")
    if not ID_PATTERN.fullmatch(value):
        raise ValueError("Invalid arXiv ID")
    return value


def parse_feed(raw):
    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_BYTES:
        raise DiscoveryError("Empty or oversized arXiv response")
    if raw.strip().startswith(b"Rate exceeded"):
        raise DiscoveryError("arXiv throttled request (plain-text rate limit)")
    # External documents are untrusted; forbid declarations and entity expansion.
    if re.search(br"<!\s*(?:DOCTYPE|ENTITY)", raw, re.I) or b"\x00" in raw:
        raise DiscoveryError("Unsafe XML declaration or encoding")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise DiscoveryError("Malformed arXiv XML") from exc
    if root.tag != f"{{{NS['atom']}}}feed":
        raise DiscoveryError("Expected Atom feed")
    entries = root.findall("atom:entry", NS)
    if any(collapse_ws(e.findtext("atom:title", namespaces=NS)) == "Error" for e in entries):
        raise DiscoveryError("arXiv returned an HTTP-200 error feed")
    results = []
    for entry in entries:
        try:
            raw_id = collapse_ws(entry.findtext("atom:id", namespaces=NS))
            if not raw_id.startswith(("https://arxiv.org/abs/", "http://arxiv.org/abs/")):
                raise ValueError("Unexpected identifier origin")
            canonical = normalize_id(raw_id)
            record = parse_entry(entry)
            if canonical != record["arxiv_id_versioned"] or not record["title"]:
                raise ValueError("Missing or inconsistent metadata")
        except ValueError as exc:
            raise DiscoveryError("Invalid paper metadata in feed") from exc
        # Construct links from validated identifiers, never follow arbitrary feed URLs.
        record["abstract_url"] = f"https://arxiv.org/abs/{canonical}"
        record["pdf_url"] = f"https://arxiv.org/pdf/{canonical}"
        record["document_status"] = "metadata_only"
        results.append(record)
    total = collapse_ws(root.findtext("opensearch:totalResults", namespaces=NS))
    if not total.isdigit() or int(total) < len(results):
        raise DiscoveryError("Missing or inconsistent result count")
    return {"total_results": int(total), "returned": len(results),
            "query_as_executed": collapse_ws(root.findtext("atom:title", namespaces=NS)),
            "entries": results}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch_public(request, timeout):
    return build_opener(NoRedirect()).open(request, timeout=timeout)


class ArxivClient:
    # Serialize all legacy API requests in this process. Use one CLI instance at a time.
    _lock = threading.Lock()
    _last_completed = None

    def __init__(self, fetch=fetch_public, clock=time.monotonic, sleep=time.sleep):
        self.fetch, self.clock, self.sleep = fetch, clock, sleep

    def search(self, query, limit=10):
        if not isinstance(query, str) or not 1 <= len(query.strip()) <= 500:
            raise ValueError("Search query must contain 1–500 characters")
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("Result limit must be 1–20")
        url = ENDPOINT + "?" + urlencode({"search_query": query.strip(), "start": 0,
                                          "max_results": limit, "sortBy": "relevance"})
        request = Request(url, headers={"User-Agent": "ResearchEvidenceAssistant/1.0"})
        with self._lock:
            cls = type(self)
            if cls._last_completed is not None:
                self.sleep(max(0, 3 - (self.clock() - cls._last_completed)))
            try:
                with self.fetch(request, timeout=15) as response:
                    raw = response.read(MAX_BYTES + 1)
            except HTTPError as exc:
                raise DiscoveryError(f"arXiv HTTP {exc.code}; request stopped") from exc
            except (URLError, TimeoutError, OSError) as exc:
                raise DiscoveryError("arXiv network request failed") from exc
            finally:
                cls._last_completed = self.clock()
        result = parse_feed(raw)
        if result["returned"] > limit:
            raise DiscoveryError("Provider exceeded requested result limit")
        return {**result, "query": query.strip(), "request_url": url,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "response_sha256": hashlib.sha256(raw).hexdigest(),
                "partial": result["total_results"] > result["returned"]}


def discover(question, queries, client=None, limit=10):
    if not isinstance(question, str) or not 5 <= len(question.strip()) <= 500:
        raise ValueError("Research question must contain 5–500 characters")
    if not isinstance(queries, (list, tuple)) or not 1 <= len(queries) <= 3:
        raise ValueError("Provide 1–3 explicit arXiv queries")
    if any(not isinstance(q, str) or not 1 <= len(q.strip()) <= 500 for q in queries):
        raise ValueError("Search query must contain 1–500 characters")
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("Result limit must be 1–20")
    client = client or ArxivClient()
    searches, candidates = [], {}
    for query in dict.fromkeys(q.strip() for q in queries):
        result = client.search(query, limit)
        searches.append({k: v for k, v in result.items() if k != "entries"})
        for rank, item in enumerate(result["entries"], 1):
            key = item["arxiv_id"]
            candidate = candidates.setdefault(key, {"arxiv_id": key, "versions": {},
                                                    "screening_status": "pending_human_review"})
            version = item["arxiv_id_versioned"]
            record = candidate["versions"].setdefault(version, {**item, "occurrences": []})
            record["occurrences"].append({"query": query, "rank": rank,
                                          "response_sha256": result["response_sha256"]})
    return {"schema_version": 1, "question": question.strip(), "provider": "arxiv",
            "searches": searches, "candidates": list(candidates.values()),
            "scope_status": "not_approved", "ranking": "provider_order_only"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True)
    parser.add_argument("--query", action="append", required=True)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    try:
        result = discover(args.question, args.query, limit=args.limit)
    except (DiscoveryError, ValueError) as exc:
        parser.exit(1, f"Discovery failed: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
