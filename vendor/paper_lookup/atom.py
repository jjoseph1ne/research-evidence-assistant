"""Adapted parser functions from K-Dense paper-lookup (MIT).

Upstream commit 06ce43d059369d7e1d7c3dad9f9df57c120f9368.
Sources: skills/paper-lookup/scripts/arxiv_atom.py and _common.py.
See LICENSE. Only pure parser functions are retained; CLI, sys.path mutation,
filesystem writes and process exits are excluded.
"""
import re
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET

NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE = re.compile(r"\s+")


def collapse_ws(text):
    if not text:
        return ""
    return _WHITESPACE.sub(" ", _CONTROL.sub("", text)).strip()


def split_version(arxiv_id):
    base, separator, version = arxiv_id.rpartition("v")
    if separator and version.isdigit() and base:
        return base, version
    return arxiv_id, None


def id_from_url(url):
    path = urlsplit(url).path.rstrip("/")
    return path.split("/abs/", 1)[1] if "/abs/" in path else path.rsplit("/", 1)[-1]


def link_for(entry, *, rel, mime=None):
    for link in entry.findall("atom:link", NS):
        if link.get("rel") != rel:
            continue
        if mime and link.get("type") != mime:
            continue
        return link.get("href")
    return None


def parse_entry(entry):
    raw_id = collapse_ws(entry.findtext("atom:id", namespaces=NS))
    versioned = id_from_url(raw_id) if raw_id else ""
    arxiv_id, version = split_version(versioned)
    categories = [term for term in (c.get("term") for c in entry.findall("atom:category", NS)) if term]
    primary = entry.find("arxiv:primary_category", NS)
    return {
        "arxiv_id": arxiv_id,
        "arxiv_id_versioned": versioned or None,
        "version": version,
        "title": collapse_ws(entry.findtext("atom:title", namespaces=NS)),
        "abstract": collapse_ws(entry.findtext("atom:summary", namespaces=NS)),
        "authors": [collapse_ws(name) for name in
                    (a.findtext("atom:name", namespaces=NS) for a in entry.findall("atom:author", NS))
                    if collapse_ws(name)],
        "published": collapse_ws(entry.findtext("atom:published", namespaces=NS)) or None,
        "updated": collapse_ws(entry.findtext("atom:updated", namespaces=NS)) or None,
        "primary_category": primary.get("term") if primary is not None else None,
        "categories": categories,
        "doi": collapse_ws(entry.findtext("arxiv:doi", namespaces=NS)) or None,
        "journal_ref": collapse_ws(entry.findtext("arxiv:journal_ref", namespaces=NS)) or None,
        "comment": collapse_ws(entry.findtext("arxiv:comment", namespaces=NS)) or None,
        "abstract_url": link_for(entry, rel="alternate", mime="text/html"),
        "pdf_url": link_for(entry, rel="related", mime="application/pdf"),
    }
