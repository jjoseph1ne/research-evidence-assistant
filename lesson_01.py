"""Lesson 1: a visible tool loop over one real research paper.

Run: python3 lesson_01.py
This scripted model is a free stand-in for a language model. The search tool
and the request -> tool -> observation loop are real Python code.
"""

from html.parser import HTMLParser
from pathlib import Path
import json
import hashlib
import re


PAPER = Path(__file__).parent / "data" / "spacetimepilot.html"
SOURCE = "https://arxiv.org/html/2512.25075"
LIBRARY = Path(__file__).parent / "papers.json"


def load_library(path=LIBRARY):
    root = path.parent
    records = json.loads(path.read_text(encoding="utf-8"))
    builtins = {key: {"path": root / value["file"], "url": value["url"],
                      "title": value["title"]} for key, value in records.items()}
    from paper_library import load_imports
    imported = load_imports(root / "dynamic_papers")
    if set(builtins) & set(imported):
        raise ValueError("Imported library key conflicts with built-in library")
    return {**builtins, **imported}


PAPERS = load_library()


class Paragraphs(HTMLParser):
    def __init__(self, include_appendix=False):
        super().__init__()
        self.include_appendix = include_appendix
        self.rows = []
        self.current_id = None
        self.depth = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "p" and "ltx_p" in attrs.get("class", "").split():
            self.current_id = attrs.get("id")
            self.depth = 1
            self.parts = []
        elif self.current_id is not None:
            self.depth += 1

    def handle_endtag(self, tag):
        if self.current_id is None:
            return
        self.depth -= 1
        if self.depth == 0:
            text = " ".join(" ".join(self.parts).split())
            if text and (self.current_id.startswith("S") or
                         self.include_appendix and self.current_id.startswith("A")):
                self.rows.append((self.current_id, text))
            self.current_id = None

    def handle_data(self, data):
        if self.current_id is not None:
            self.parts.append(data)


def load_paragraphs(include_appendix=False):
    parser = Paragraphs(include_appendix=include_appendix)
    parser.feed(PAPER.read_text(encoding="utf-8"))
    return parser.rows


class Tables(HTMLParser):
    """Extract leaf tables using their actual caption, not LaTeXML element IDs."""

    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
            "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__()
        self.stack = []
        self.captions = {}
        self.notes = {}
        self.tables = []
        self.serial = 0

    def _active(self, name):
        return next((node for node in reversed(self.stack) if node["tag"] == name), None)

    def handle_starttag(self, tag, attrs):
        if tag in self.VOID:
            return
        attrs = dict(attrs)
        self.serial += 1
        node = {"tag": tag, "key": self.serial}
        classes = attrs.get("class", "").split()
        if tag in {"caption", "figcaption"} or any(
                re.search(r"(?:table.?note|tablenote|footnote|ltx_note)", name, re.I) for name in classes):
            node["parts"] = []
            node["note"] = tag not in {"caption", "figcaption"}
            node["owner"] = self.stack[-1]["key"] if self.stack else None
        elif tag == "table":
            parent = self._active("table")
            if parent is not None:
                parent["layout"] = True
            node.update(id=attrs.get("id"), ancestors=[x["key"] for x in self.stack],
                        rows=[], grid=[], geometry=[], layout=False, cells=None, cell_parts=None,
                        merged=False,
                        equation="ltx_eqn_table" in attrs.get("class", "").split())
        elif tag == "tr":
            table = self._active("table")
            if table is not None:
                table["cells"] = []
                table["cell_geometry"] = []
        elif tag in {"td", "th"}:
            table = self._active("table")
            if table is not None and table["cells"] is not None:
                table["cell_parts"] = []
                table["cell_geometry"].append((attrs.get("rowspan", "1"), attrs.get("colspan", "1"), tag, attrs.get("id")))
                table["merged"] |= any(attrs.get(key, "1") != "1" for key in ("rowspan", "colspan"))
        self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in self.VOID:
            self.handle_endtag(tag)

    def handle_data(self, data):
        cap = self._active("figcaption") or self._active("caption")
        if cap is not None:
            cap["parts"].append(data)
        note = next((node for node in reversed(self.stack) if node.get("note")), None)
        if note is not None:
            note["parts"].append(data)
        table = self._active("table")
        if table is not None and table["cell_parts"] is not None:
            table["cell_parts"].append(data)

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        pos = next((i for i in range(len(self.stack) - 1, -1, -1)
                    if self.stack[i]["tag"] == tag), None)
        if pos is None:
            return
        node = self.stack[pos]
        table = self._active("table")
        if node.get("note"):
            text = " ".join(" ".join(node["parts"]).split())
            self.notes.setdefault(node["owner"], []).append(text)
        if tag in {"figcaption", "caption"}:
            text = " ".join(" ".join(node["parts"]).split())
            self.captions.setdefault(node["owner"], []).append(text)
        elif tag in {"td", "th"} and table is not None and table["cell_parts"] is not None:
            table["cells"].append(" ".join(" ".join(table["cell_parts"]).split()))
            table["cell_parts"] = None
        elif tag == "tr" and table is not None and table["cells"] is not None:
            table["grid"].append(table["cells"])
            table["geometry"].append(table["cell_geometry"])
            table["rows"].append(" | ".join(table["cells"]))
            table["cells"] = None
        elif tag == "table":
            if node["id"] and node["id"].startswith(("S", "A")) and node["rows"] and not node["layout"]:
                self.tables.append(node)
        del self.stack[pos:]

    @property
    def rows(self):
        result = []
        for table in self.tables:
            if table["equation"]:
                result.append((table["id"], "Equation: " + " ; ".join(table["rows"])))
                continue
            label = "Table (caption number unavailable)"
            # Resolve after parsing so captions following a table are handled, too.
            for key in [table["key"], *reversed(table["ancestors"])]:
                captions = self.captions.get(key, [])
                matches = [re.match(r"Table\s+((?:[A-Z]\.)?\d+)\s*[:.]", c, re.I)
                           for c in captions]
                numbers = {m.group(1) for m in matches if m}
                if numbers:
                    if len(numbers) == 1:
                        label = "Table " + next(iter(numbers))
                    break
            result.append((table["id"], label + ": " + " ; ".join(table["rows"])))
        return result


def load_evidence(paper="spacetimepilot"):
    """Return searchable main/appendix paragraphs plus numeric tables."""
    record = PAPERS[paper]
    if record.get("artifact_sha256"):
        path = record["path"]
        if path.is_symlink() or path.parent.is_symlink() or path.stat().st_size > 20 * 1024 * 1024:
            raise ValueError("Unsafe imported paper artifact")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["artifact_sha256"]:
            raise ValueError("Imported paper artifact changed; research stopped")
        source = raw.decode("utf-8")
    else:
        source = record["path"].read_text(encoding="utf-8")
    paragraphs = Paragraphs(include_appendix=True)
    paragraphs.feed(source)
    tables = Tables()
    tables.feed(source)
    return paragraphs.rows + tables.rows


def find_evidence(query, paragraphs, limit=3, source=SOURCE):
    """Return matching paragraphs with stable links to their source positions."""
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", query) if len(w) > 2]
    if not words:
        return []
    matches = []
    for paragraph_id, text in paragraphs:
        haystack = text.lower()
        dehyphenated = haystack.replace("-", "")
        # A distinctive phrase is more useful than many scattered common words.
        phrase_hits = max(haystack.count(query.lower()),
                          dehyphenated.count(query.lower().replace("-", "")))
        score = 100 * phrase_hits
        score += 5 * sum(word in haystack or word in dehyphenated for word in words)
        score += sum(min(max(haystack.count(word), dehyphenated.count(word)), 3)
                     for word in words)
        if score:
            matches.append((phrase_hits, score, paragraph_id, text))
    if any(phrase_hits for phrase_hits, _, _, _ in matches):
        matches = [row for row in matches if row[0]]
    matches.sort(key=lambda row: (-row[1], row[2]))
    return [
        {"paragraph": paragraph_id, "url": f"{source}#{paragraph_id}", "text": text}
        for _, _, paragraph_id, text in matches[:limit]
    ]


class ScriptedModel:
    """Free stand-in with the same reply shape used by the harness."""

    def respond(self, messages):
        observations = [item["content"] for item in messages if item["role"] == "tool"]
        if not observations:
            return {"tool_calls": [{"name": "find_evidence", "arguments": {
                "query": "dedicated time control parameter"
            }}]}
        if len(observations) == 1:
            return {"tool_calls": [{"name": "find_evidence", "arguments": {
                "query": "source-aware camera conditioning"
            }}]}
        time_hit, camera_hit = observations[0][0], observations[1][0]
        return {"content": (
            f"The method uses a separate animation-time signal [{time_hit['paragraph']}] "
            f"and camera conditioning [{camera_hit['paragraph']}]. "
            "These passages alone do not establish real-time interaction or persistent memory."
        )}


def run_agent(prompt, model, paragraphs, max_turns=3):
    """Ask the model, execute its requested tool, then return observations to it."""
    messages = [{"role": "user", "content": prompt}]
    trace = {"tool_queries": [], "observations": [], "answer": ""}
    for _ in range(max_turns):
        reply = model.respond(messages)
        calls = reply.get("tool_calls", [])
        if not calls:
            trace["answer"] = reply["content"]
            return trace
        messages.append({"role": "assistant", "content": reply})
        for call in calls:
            if call.get("name") != "find_evidence":
                raise ValueError("Unknown tool")
            query = call.get("arguments", {}).get("query")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("The evidence query must be nonempty text")
            observation = find_evidence(query, paragraphs)
            trace["tool_queries"].append(query)
            trace["observations"].append(observation)
            messages.append({"role": "tool", "content": observation})
    raise RuntimeError("The agent reached its turn limit without an answer")


def run_lesson():
    paragraphs = load_paragraphs()
    print(f"Loaded {len(paragraphs)} paper paragraphs from {PAPER.name}.\n")
    prompt = "How does SpaceTimePilot control animation time separately from the camera?"
    print(f"USER: {prompt}\n")
    trace = run_agent(prompt, ScriptedModel(), paragraphs)
    for query, observation in zip(trace["tool_queries"], trace["observations"]):
        print(f"MODEL REQUESTS TOOL: find_evidence(query={query!r})")
        print("TOOL RETURNS:")
        for item in observation:
            print(f"- {item['paragraph']}: {item['text'][:220]}...")
            print(f"  {item['url']}")
        print()
    print(f"SCRIPTED MODEL ANSWER: {trace['answer']}")


if __name__ == "__main__":
    run_lesson()
