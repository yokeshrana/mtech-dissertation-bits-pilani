"""Shared helpers for QLoRA training data (05_qlora_finetuning: gold labels; 06_distillation: teacher labels).

Records use the chat `messages` format that `mlx_lm lora` expects, built with the same prompt as inference.
`budget_subset` gives both techniques the SAME questions for a label budget N, so gold_N and distill_N differ only
in who labelled them (human vs teacher LLM); subsets are nested (the 100 questions of N=100 contain those of N=50).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .prompts import sft_record
from .schema import Example


def budget_subset(train: list[Example], n: int, n_pool: int, seed: int = 42) -> list[Example]:
    """The first `n` questions of a fixed shuffle of the labelling pool train[:n_pool] (nested across n)."""
    if n > n_pool:
        raise ValueError(f"budget {n} is larger than the labelling pool {n_pool}")
    pool = list(train[:n_pool])
    random.Random(seed).shuffle(pool)
    return pool[:n]


def validation_records(val: list[Example], n_valid: int, rng: random.Random) -> list[dict]:
    """Gold-labelled validation examples used only to monitor training loss."""
    return [sft_record(e, e.label) for e in rng.sample(val, min(n_valid, len(val)))]


def write_sft(dirpath: Path, train_recs: list[dict], valid_recs: list[dict], info: dict) -> None:
    dirpath.mkdir(parents=True, exist_ok=True)
    for name, recs in (("train", train_recs), ("valid", valid_recs)):
        with (dirpath / f"{name}.jsonl").open("w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (dirpath / "info.json").write_text(json.dumps(info, indent=2))
    print(f"wrote {dirpath}: train={len(train_recs)} valid={len(valid_recs)} {info}")
