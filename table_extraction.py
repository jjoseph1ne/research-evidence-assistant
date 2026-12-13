"""Conservative ID selection for rectangular comparison tables."""
import re
from decimal import Decimal

from lesson_01 import Tables
from readiness.schema import canonical_hash

NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
MEASUREMENT = re.compile(
    rf"(?P<value>{NUMBER})(?:\s*(?P<unit>%|[a-zA-Zµμ][a-zA-Zµμ/]*))?"
    rf"(?:\s*\(\s*(?P<delta>[+-](?:\d+(?:\.\d+)?|\.\d+))\s*\))?"
)
SELECTORS = {"table_id", "subject_column_id", "group_column_id", "value_column_id",
             "baseline_row_id", "result_row_id", "baseline_cell_id", "result_cell_id"}


def table_index(html, inspection):
    if not html:
        return {}
    parser = Tables()
    parser.feed(html)
    evidence = {e["id"]: e for e in inspection["evidence"] if e.get("kind") == "table" and not e["truncated"]}
    index = {}
    for table, (_, flattened) in zip(parser.tables, parser.rows, strict=True):
        source = evidence.get(table["id"])
        grid = table["grid"]
        if (not source or flattened != source["text"] or table["merged"] or table["equation"]
                or len(grid) < 3 or len(grid[0]) < 3 or any(len(row) != len(grid[0]) for row in grid)):
            continue
        key = "table:" + canonical_hash([source["url"], source["artifact_text_sha256"], grid])
        columns = {f"c{i}": label for i, label in enumerate(grid[0])}
        rows = {f"r{i}": {col: {"id": f"r{i}:{col}", "text": value}
                          for col, value in zip(columns, row, strict=True)}
                for i, row in enumerate(grid[1:], 1)}
        owners = [table["key"], *table["ancestors"][-2:]]
        notes = [text for owner in owners for text in
                 (*parser.captions.get(owner, []), *parser.notes.get(owner, []))]
        index[key] = {"columns": columns, "rows": rows, "source": source, "notes": notes}
    return index


def bind_table(selection, index, subject="unknown"):
    if set(selection) != SELECTORS or any(not isinstance(v, str) for v in selection.values()):
        raise ValueError("Expected table, row, column and cell IDs only")
    try:
        table = index[selection["table_id"]]
        rows, columns = table["rows"], table["columns"]
        base, result = (rows[selection[k]] for k in ("baseline_row_id", "result_row_id"))
        subject_col, group_col, val_col = (selection[k] for k in
                                           ("subject_column_id", "group_column_id", "value_column_id"))
        cells = base[val_col], result[val_col]
        groups = base[group_col]["text"], result[group_col]["text"]
        header = columns[val_col]
        subject_values = []
        for target in (selection["baseline_row_id"], selection["result_row_id"]):
            # Blank cells in a leading group column continue the nearest named group.
            subject_values.append(next((row[subject_col]["text"] for row in
                                        reversed(list(rows.values())[:int(target[1:])])
                                        if row[subject_col]["text"]), ""))
    except (KeyError, IndexError) as exc:
        raise ValueError("Unknown table, row or column ID") from exc
    if (len({subject_col, group_col, val_col}) != 3 or subject_col != "c0"
            or base is result or not all(groups) or groups[0] == groups[1] or not header
            or not subject_values[0] or subject_values[0] != subject_values[1]):
        raise ValueError("Rows do not bind distinct comparisons for one subject")
    if subject != "unknown" and subject_values[0].casefold() != subject.casefold():
        raise ValueError("Selected table rows do not match the required subject")
    if [cell["id"] for cell in cells] != [selection["baseline_cell_id"], selection["result_cell_id"]]:
        raise ValueError("Cell does not belong to the chosen row and column")
    first, second = (MEASUREMENT.fullmatch(cell["text"]) for cell in cells)
    if not first or not second or first["delta"]:
        raise ValueError("Expected one measurement per cell")
    if second["delta"] and Decimal(second["value"]) - Decimal(first["value"]) != Decimal(second["delta"]):
        raise ValueError("Parenthetical change does not match the selected baseline")
    if first["unit"] != second["unit"]:
        raise ValueError("Selected measurements use different units")
    external = explicit_unit(selection, index)
    if first["unit"] and external and first["unit"] != external["unit"]:
        raise ValueError("Printed cell and table units disagree")
    source = table["source"]
    return dict(metric=header, task=subject_values[0], baseline=groups[0], configuration=groups[1],
                baseline_value=first["value"], result_value=second["value"],
                unit=first["unit"] or (external["unit"] if external else "not_reported"), source_id=source["id"], quote=source["text"])


# Trust only explicit markers here. Unrecognized parenthetical column
# qualifiers and relevant table annotations remain for a human to inspect.
UNIT = r"%|×|x|\$|USD|EUR|GBP|GFLOPs?|TFLOPs?|ms|msec|sec\.?|s|us|µs|ns|Hz|kHz|MHz|GHz|dB|fps|MB|GB|mm|cm|kg|J|W|°C|°F|M"
UNIT_MARKER = re.compile(
    r"%|×|\$|°[CF]|\b(?:percent(?:ages?)?|units?|basis points|milliseconds?|seconds?|minutes?|hours?|"
    r"meters?|metres?|kilograms?|bytes?|tokens per second)\b|"
    r"(?<![\w'’])(?:" + UNIT + r")(?!\w)",
    re.I,
)


def explicit_unit(selection, index):
    table = index[selection["table_id"]]
    header = table["columns"][selection["value_column_id"]]
    header_match = re.search(r"(?:[\[(](" + UNIT + r")[)\]]|\s(" + UNIT + r"))\s*$", header, re.I)
    if header_match:
        unit = next(x for x in header_match.groups() if x)
        if header_match.group(1) or len(unit) != 1 or not unit.isalpha():
            return dict(unit=unit, origin="column_header", text=header)
    declarations = []
    if any(re.search(r"\b(?:except|excluding|unless|other than)\b", note, re.I) for note in table["notes"]):
        return None
    for note in table["notes"]:
        common = re.search(r"\ball values are in (seconds|milliseconds)\b|"
                           r"\baccuracy is reported in (%) for all columns\b", note, re.I)
        if common:
            declarations.append(dict(unit=next(x for x in common.groups() if x),
                                     origin="table_annotation", text=common[0]))
            continue
        match = re.search(r"\b(?:all (?:metrics|values|results|measurements) (?:are|in|use)|units?\s*:)"
                          r"[^.!?]{0,60}?(?:[([](" + UNIT + r")[)\]]|\bin\s+(" + UNIT + r")|\s(" + UNIT + r"))"
                          r"(?=\s*(?:[.,;]|$))", note, re.I)
        if match:
            declarations.append(dict(unit=next(x for x in match.groups() if x), origin="table_annotation", text=match[0]))
    if len({d["unit"].casefold() for d in declarations}) > 1:
        return None
    return declarations[0] if declarations else None


def has_external_unit_context(selection, index):
    table = index[selection["table_id"]]
    header = table["columns"][selection["value_column_id"]]
    return bool(UNIT_MARKER.search(header) or re.search(r"[\[(]", header)
                or any(UNIT_MARKER.search(note) for note in table["notes"]))
