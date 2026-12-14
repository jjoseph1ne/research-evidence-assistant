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



CONFIG_SELECTORS = SELECTORS - {"subject_column_id"} | {"comparison_mode", "fixed_column_ids"}


def expand_grid(table):
    """Map logical coordinates back to original HTML cells; reject ambiguous layouts."""
    grid = table["grid"]
    slots = {}
    for r, (row, geometry) in enumerate(zip(grid, table["geometry"], strict=True)):
        c = 0
        for physical, (text, (height, width, tag, html_id)) in enumerate(zip(row, geometry, strict=True)):
            while (r, c) in slots:
                c += 1
            if any(not re.fullmatch(r"[1-9][0-9]?", size) for size in (height, width)):
                raise ValueError("Unsupported table span")
            h, w = int(height), int(width)
            if r + h > len(grid) or c + w > 100:
                raise ValueError("Out-of-bounds table span")
            cell = dict(id=f"r{r}:c{c}", text=text, original_row=r, original_cell=physical,
                        html_id=html_id, tag=tag, rowspan=h, colspan=w)
            for y in range(r, r + h):
                for x in range(c, c + w):
                    if (y, x) in slots:
                        raise ValueError("Overlapping table cells")
                    slots[y, x] = cell
            c += w
    width = max(c for _, c in slots) + 1
    if len(slots) != len(grid) * width:
        raise ValueError("Nonrectangular expanded grid")
    headers = 0
    for r in range(len(grid)):
        row = [slots[r, c] for c in range(width)]
        # HTML header rows or grouped labels with no measured values.
        if all(cell["tag"] == "th" for cell in row) or (
                any(cell["colspan"] > 1 for cell in row)
                and not any(MEASUREMENT.fullmatch(cell["text"]) for cell in row)):
            headers += 1
        else:
            break
    if not 0 < headers <= len(grid) - 2:
        raise ValueError("Ambiguous merged table header")
    columns, paths = {}, {}
    for c in range(width):
        col = f"c{c}"
        path = {slots[r, c]["id"]: slots[r, c] for r in range(headers)}
        paths[col] = [cell for cell in path.values() if cell["text"]]
        if paths[col] and paths[col][-1]["colspan"] > 1:
            raise ValueError("Merged heading lacks a leaf column label")
        columns[col] = paths[col][-1]["text"] if paths[col] else ""
    rows = {f"r{r}": {f"c{c}": slots[r, c] for c in range(width)} for r in range(headers, len(grid))}
    return columns, rows, paths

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
        if (not source or flattened != source["text"] or table["equation"]
                or len(grid) < 3):
            continue
        key = "table:" + canonical_hash([source["url"], source["artifact_text_sha256"], grid])
        paths = None
        if table["merged"]:
            try:
                columns, rows, paths = expand_grid(table)
            except ValueError:
                continue
        else:
            if len(grid[0]) < 3 or any(len(row) != len(grid[0]) for row in grid):
                continue
            columns = {f"c{i}": label for i, label in enumerate(grid[0])}
            rows = {f"r{i}": {col: {"id": f"r{i}:{col}", "text": value}
                              for col, value in zip(columns, row, strict=True)}
                    for i, row in enumerate(grid[1:], 1)}
        owners = [table["key"], *table["ancestors"][-2:]]
        notes = [text for owner in owners for text in
                 (*parser.captions.get(owner, []), *parser.notes.get(owner, []))]
        index[key] = {"columns": columns, "rows": rows, "source": source, "notes": notes}
        if paths is not None:
            index[key]["header_paths"] = paths
    return index


CLASSIFICATION_SELECTORS = {"comparison_mode", "table_id", "subject_column_id", "value_column_id",
                            "result_row_id", "result_cell_id"}


def bind_classification(selection, index, subject):
    if set(selection) != CLASSIFICATION_SELECTORS or not all(isinstance(v, str) for v in selection.values()):
        raise ValueError("Expected qualitative table cell selection")
    try:
        table = index[selection["table_id"]]
        row = table["rows"][selection["result_row_id"]]
        column = selection["value_column_id"]
        subject_col = selection["subject_column_id"]
        label, cell = row[subject_col]["text"], row[column]
        header = table["columns"][column]
    except KeyError as exc:
        raise ValueError("Unknown table, row or column ID") from exc
    if (subject_col != "c0" or column == subject_col or not label or not header
            or cell["id"] != selection["result_cell_id"] or not re.search(r"[A-Za-z]", cell["text"])
            or re.match(r"^[+-]?(?:\d|[<>≥≤])", cell["text"])
            or any(cell.get(k, 1) != 1 for k in ("rowspan", "colspan"))
            or (subject != "unknown" and label.casefold() != subject.casefold())):
        raise ValueError("Cell does not bind a qualitative classification to the selected subject and column")
    source = table["source"]
    return dict(metric=header, task=label, configuration=cell["text"], baseline="unknown",
                baseline_value="unknown", result_value="unknown", unit="not_reported",
                source_id=source["id"], quote=source["text"])


def bind_table(selection, index, subject="unknown"):
    if selection.get("comparison_mode") == "classification":
        return bind_classification(selection, index, subject)
    cross = selection.get("comparison_mode") == "cross_configuration"
    expected = CONFIG_SELECTORS if cross else SELECTORS
    if set(selection) != expected or any(not isinstance(v, str) for k, v in selection.items() if k != "fixed_column_ids"):
        raise ValueError("Expected table, row, column and cell IDs only")
    try:
        table = index[selection["table_id"]]
        rows, columns = table["rows"], table["columns"]
        base_id, result_id = selection["baseline_row_id"], selection["result_row_id"]
        base, result = rows[base_id], rows[result_id]
        group_col, val_col = selection["group_column_id"], selection["value_column_id"]
        cells = base[val_col], result[val_col]
        groups = base[group_col]["text"], result[group_col]["text"]
        header = columns[val_col]
        if cross:
            fixed = selection["fixed_column_ids"]
            if (not isinstance(fixed, list) or not all(isinstance(col, str) for col in fixed)
                    or len(set(fixed)) != len(fixed) or any(col in {group_col, val_col} for col in fixed)):
                raise ValueError("Invalid fixed condition columns")
            if any(not base[col]["text"] or base[col]["text"] != result[col]["text"] for col in fixed):
                raise ValueError("Selected rows disagree on fixed experimental conditions")
            task = columns[group_col]
        else:
            subject_col = selection["subject_column_id"]
            if len({subject_col, group_col, val_col}) != 3 or subject_col != "c0":
                raise ValueError("Rows do not bind distinct comparisons for one subject")
            subjects = []
            for target in (base_id, result_id):
                earlier = (row for key, row in rows.items() if int(key[1:]) <= int(target[1:]))
                subjects.append(next((row[subject_col]["text"] for row in reversed(list(earlier))
                                      if row[subject_col]["text"]), ""))
            if subjects[0] != subjects[1]:
                raise ValueError("Rows do not bind distinct comparisons for one subject")
            task = subjects[0]
    except KeyError as exc:
        raise ValueError("Unknown table, row or column ID") from exc
    if (group_col == val_col or base is result or not all(groups) or groups[0] == groups[1]
            or not header or not task):
        raise ValueError("Rows do not bind distinct comparisons")
    if subject != "unknown" and task.casefold() != subject.casefold():
        raise ValueError("Selected table rows do not match the required subject")
    if (cells[0]["id"] == cells[1]["id"]
            or any(cell.get("colspan", 1) != 1 or cell.get("rowspan", 1) != 1 for cell in cells)
            or [cell["id"] for cell in cells] != [selection["baseline_cell_id"], selection["result_cell_id"]]):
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
    return dict(metric=header, task=task, baseline=groups[0], configuration=groups[1],
                baseline_value=first["value"], result_value=second["value"],
                unit=first["unit"] or (external["unit"] if external else "not_reported"), source_id=source["id"], quote=source["text"])


def comparison_context(selection, table):
    """Expose source-backed conditions and header provenance to the reviewer."""
    column = selection["value_column_id"]
    context = {}
    if column in table.get("header_paths", {}):
        context["metric_header_path"] = table["header_paths"][column]
    if selection.get("comparison_mode") == "cross_configuration":
        base = table["rows"][selection["baseline_row_id"]]
        result = table["rows"][selection["result_row_id"]]
        group = selection["group_column_id"]
        fixed = selection["fixed_column_ids"]
        context["configuration_labels"] = [base[group], result[group]]
        context["fixed_conditions"] = [
            {"column": table["columns"][col], "baseline": base[col], "result": result[col]}
            for col in fixed
        ]
        context["other_varying_columns"] = [
            {"column": label, "baseline": base[col], "result": result[col]}
            for col, label in table["columns"].items()
            if col not in {group, column} and base[col]["text"] != result[col]["text"]
        ]
    return context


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
