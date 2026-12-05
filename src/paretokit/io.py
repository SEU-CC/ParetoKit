"""Read and write UTF-8 CSV tables or JSON record arrays."""

import csv
import json
from collections.abc import Iterable, Mapping
from math import isfinite
from pathlib import Path


def _format(path: Path) -> str:
    extension = path.suffix.lower()
    if extension not in (".csv", ".json"):
        raise ValueError("candidate files must use a .csv or .json extension")
    return extension


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("JSON objects must have unique keys")
    return result


def _json_number(text: str) -> float:
    value = float(text)
    if not isfinite(value):
        raise ValueError("JSON numbers must be finite")
    return value


def read_candidates(path: str | Path) -> list[dict[str, object]]:
    """Read a CSV header and rows as text, or a JSON array of row objects."""
    path = Path(path)
    extension = _format(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if extension == ".json":
            rows = json.load(
                stream, object_pairs_hook=_unique_object,
                parse_float=_json_number, parse_constant=_json_number,
            )
            if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                raise ValueError("JSON candidates must be an array of objects")
            return rows

        reader = csv.reader(stream, strict=True)
        header = next(reader, None)
        if header is None:
            return []
        if not header or any(not name.strip() for name in header) or len(set(header)) != len(header):
            raise ValueError("CSV must have a header with unique, nonempty column names")
        rows = []
        for cells in reader:
            if not cells:
                continue
            if len(cells) != len(header):
                raise ValueError(f"CSV line {reader.line_num} has the wrong number of columns")
            rows.append(dict(zip(header, cells)))
        return rows


def write_candidates(path: str | Path, records: Iterable[Mapping[str, object]]) -> None:
    """Write records in input order. CSV missing values are blank, JSON uses null."""
    path = Path(path)
    extension = _format(path)
    rows = [dict(row) for row in records]
    if any(not isinstance(key, str) or not key.strip() for row in rows for key in row):
        raise ValueError("output column names must be nonempty strings")
    if extension == ".json":
        content = json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        path.write_text(content, encoding="utf-8")
        return

    fields = list(dict.fromkeys(key for row in rows for key in row))
    if rows and not fields:
        raise ValueError("CSV rows need at least one column")
    if any(isinstance(cell, (Mapping, list, tuple)) for row in rows for cell in row.values()):
        raise ValueError("CSV fields must be scalar. Use JSON for nested metadata")
    with path.open("w", encoding="utf-8", newline="") as stream:
        if fields:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
