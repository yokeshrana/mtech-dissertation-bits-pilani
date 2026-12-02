"""Shared data I/O: reading and writing routing examples as JSON lines.

Dataset download, intent mapping, splitting and conversation building live in 01_data_preparation.
"""
from __future__ import annotations

import json
from pathlib import Path

from .schema import Example

# --------------------------------------------------------------------------- IO


def save_jsonl(examples: list[Example], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[Example]:
    with Path(path).open(encoding="utf-8") as f:
        return [Example.from_dict(json.loads(line)) for line in f if line.strip()]
