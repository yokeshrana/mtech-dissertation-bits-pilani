"""Shared inference runner: every technique routes, times and saves predictions the same way.

A technique's run script builds its router, then calls `route_and_save`. Saved files:
results/preds/<dataset>__<router>__<split>__<mode>[__<tag>].npz (+ .json metadata), read by all analyses.
"""
from __future__ import annotations

import argparse
import platform

import numpy as np
import yaml

from .backends import MLXBackend
from .data import load_jsonl
from .io import peak_rss_mb, pred_path, save_predictions
from .metrics import accuracy
from .routers import PromptedRouter


def base_parser(description: str, splits=("train", "val", "test")) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--dataset", required=True, help="banking77 | clinc150")
    ap.add_argument("--split", default="test", choices=list(splits))
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--data", default="data/processed", help="prepared data (01_data_preparation)")
    ap.add_argument("--out", default="results/preds", help="where predictions are saved")
    ap.add_argument("--tag", default="", help="suffix of the prediction file, e.g. gold_500")
    return ap


def add_model_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--model", help="override the model name from the config")


def load_config(path: str) -> dict:
    return yaml.safe_load(open(path))


def load_split(a, conv: bool = False, mode: str = "last", conv_file: str | None = None, limit: int | None = None):
    """(train examples, examples to route). conv=True reads the synthetic conversations (07_summary_routing)."""
    d = f"{a.data}/{a.dataset}"
    train = load_jsonl(f"{d}/train.jsonl")
    if conv:
        default = f"conv_{a.split}_summ.jsonl" if mode == "summary" else f"conv_{a.split}.jsonl"
        data = load_jsonl(f"{d}/{conv_file or default}")
    else:
        data = load_jsonl(f"{d}/{a.split}.jsonl")
    if limit:
        data = data[:limit]
    return train, data


def prompted_router(cfg: dict, router: str, model: str | None = None, adapter: str | None = None):
    """Build a PromptedRouter from the config. router: slm_prompted | slm_qlora | llm_prompted.
    Returns (router, model_name, price_key)."""
    key = "llm" if router == "llm_prompted" else "slm"
    model_name = model or cfg["models"][key]
    rc = cfg["routers"][router]
    r = PromptedRouter(MLXBackend(model_name, adapter), router, shots_per_agent=rc["shots_per_agent"],
                       decoding=rc["decoding"], seed=cfg["seed"])
    return r, model_name, key


def route_and_save(router, a, train, data, model_name: str, price_key: str, mode: str = "last",
                   conv: bool = False, adapter: str | None = None, fit_router: bool = True):
    """Optionally fit the router, route examples, and save predictions with metadata."""
    if fit_router:
        router.fit(train)
    out = router.route(data, mode=mode)
    y = np.array([e.label for e in data])
    backend = getattr(router, "backend", None)
    meta = {
        "router": router.name, "dataset": a.dataset, "split": a.split, "mode": mode,
        "input": "conv" if conv else "single", "model": model_name, "adapter": adapter, "price_key": price_key,
        "n": len(data), "peak_rss_mb": peak_rss_mb(), "peak_model_mem_mb": backend.peak_memory_mb() if backend else None,
        "machine": platform.platform(), "processor": platform.processor(), "tag": a.tag,
        "parse_failures": getattr(router, "parse_failures", 0), "decoding": getattr(router, "decoding", None),
        "shots_per_agent": getattr(router, "shots_per_agent", None),
    }
    path = pred_path(a.out, a.dataset, router.name, a.split, f"conv-{mode}" if conv else mode, a.tag)
    save_predictions(path, out, y, [e.id for e in data], meta)
    print(f"{router.name}: n={len(data)} acc={accuracy(out.probs, y):.4f} -> {path}.npz")
    return path
