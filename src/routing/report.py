"""Shared analysis helpers: load saved predictions by spec, cost per query, write result tables.

A spec is `router` or `router:tag` (the tag given at inference, e.g. slm_qlora:gold_500).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import metrics as M
from .io import load_predictions, pred_path

TABLES, FIGS = Path("results/tables"), Path("results/figures")




def parse_spec(spec):
    r, _, tag = spec.partition(":")
    return r, tag


def load(preds_dir, ds, spec, split, mode):
    r, tag = parse_spec(spec)
    return load_predictions(pred_path(preds_dir, ds, r, split, mode, tag))


def costs_of(p, cfg):
    price = cfg["cost"][p["meta"]["price_key"]]
    return M.cost_per_query(p["in_tok"], p["out_tok"], price["input_per_1m"], price["output_per_1m"])


def write_table(name, rows):
    TABLES.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with (TABLES / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(), w.writerows(rows)
    fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(fmt(r[k]) for k in keys) + " |" for r in rows]
    (TABLES / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def is_one_hot(probs):
    return bool(np.all(probs.max(1) > 0.999))


