"""Read the predictions.jsonl files of `clickwise run` for the summaries."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

Row = dict[str, Any]


def _clean(row: Row) -> Row:
    """Points as (x, y) tuples."""
    out = dict(row)
    for key in ("point", "proposed_point"):
        if out.get(key) is not None:
            out[key] = tuple(out[key])
    return out


def read(paths: Iterable[str | Path]) -> list[Row]:
    """Rows of every file."""
    return [
        _clean(json.loads(line))
        for path in map(Path, paths)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def by_model_method(rows: Iterable[Row], **where: Any) -> dict[tuple[str, str], dict[str, Row]]:
    """{(model, method): {sample id: row}} of the rows whose fields equal `where`."""
    out: dict[tuple[str, str], dict[str, Row]] = defaultdict(dict)
    for row in rows:
        if all(row.get(k) == v for k, v in where.items()):
            key = (row["model"], row["method"])
            if row["id"] in out[key]:
                raise ValueError(f"two predictions for {row['id']} of {key}")
            out[key][row["id"]] = row
    return out
