"""Shared inference runner: every technique routes, times and saves predictions the same way.

A technique's run script builds its router, then calls `route_and_save`. Saved files:
results/preds/<dataset>__<router>__<split>__<mode>[__<tag>].npz (+ .json metadata), read by all analyses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import yaml

from .backends import MLXBackend
from .data import load_jsonl
from .io import PredictionCheckpoint, peak_rss_mb, pred_path, save_predictions
from .metrics import accuracy
from .prompts import prompt_digest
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
    Returns (router, model_name, price_key); the model load time is kept on the router."""
    key = "llm" if router == "llm_prompted" else "slm"
    model_name = model or cfg["models"][key]
    rc = cfg["routers"][router]
    started = time.perf_counter()
    backend = MLXBackend(model_name, adapter)
    r = PromptedRouter(backend, router, shots_per_agent=rc["shots_per_agent"], decoding=rc["decoding"],
                       seed=cfg["seed"], calibrate=rc.get("calibrate", False))
    r.model_load_time_s = time.perf_counter() - started
    return r, model_name, key


def _examples_digest(examples) -> str:
    digest = hashlib.sha256()
    for example in examples:
        serialized = json.dumps(example.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        digest.update(serialized.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _checkpoint_signature(router, a, train, data, model_name: str, price_key: str, mode: str,
                          conv: bool, adapter: str | None) -> str:
    settings = {
        key: getattr(router, key)
        for key in ("decoding", "shots_per_agent", "seed", "calibrate")
        if hasattr(router, key)
    }
    if getattr(router, "decoding", None):
        settings["prompt_digest"] = prompt_digest(router.decoding, a.dataset)
    encoder = getattr(router, "encoder", None)
    if encoder is not None:
        settings["encoder"] = getattr(encoder, "name", None)
    classifier = getattr(router, "clf", None)
    if classifier is not None and hasattr(classifier, "get_params"):
        settings["classifier_params"] = classifier.get_params(deep=False)
    run = {
        "router": router.name,
        "dataset": a.dataset,
        "split": a.split,
        "mode": mode,
        "conv": conv,
        "model": model_name,
        "adapter": adapter,
        "price_key": price_key,
        "tag": a.tag,
        "settings": settings,
        "train_digest": _examples_digest(train),
        "data_digest": _examples_digest(data),
    }
    serialized = json.dumps(run, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode()).hexdigest()


def route_and_save(router, a, train, data, model_name: str, price_key: str, mode: str = "last",
                   conv: bool = False, adapter: str | None = None, fit_router: bool = True,
                   model_load_time_s: float | None = None, fit_time_s: float | None = None):
    """Optionally fit the router, route examples, and save predictions with metadata.

    One untimed warm-up query runs first, so one-off compilation and GPU start-up are not counted as latency."""
    if model_load_time_s is None:
        model_load_time_s = getattr(router, "model_load_time_s", None)
    if fit_router:
        fit_started = time.perf_counter()
        router.fit(train)
        fit_time_s = time.perf_counter() - fit_started
    path = pred_path(a.out, a.dataset, router.name, a.split, f"conv-{mode}" if conv else mode, a.tag)
    ids = [e.id for e in data]
    y = np.array([e.label for e in data])
    signature = _checkpoint_signature(router, a, train, data, model_name, price_key, mode, conv, adapter)
    checkpoint_path = Path(f"{path}.checkpoint.jsonl")

    with PredictionCheckpoint(checkpoint_path, signature, ids, y) as checkpoint:
        resume_from = checkpoint.completed
        if resume_from:
            print(f"{router.name}: resuming from {resume_from}/{len(data)} checkpointed inputs")
        pending = data[resume_from:]
        if pending:
            router.route_one(pending[0], mode)  # warm-up, not saved
            if hasattr(router, "parse_failures"):
                router.parse_failures = 0
            inference_started = time.perf_counter()
            elapsed_before_resume = checkpoint.elapsed_s

            def save_result(index, probs, latency_s, input_tokens, output_tokens):
                checkpoint.append(
                    resume_from + index,
                    probs,
                    latency_s,
                    input_tokens,
                    output_tokens,
                    elapsed_before_resume + time.perf_counter() - inference_started,
                )

            router.route(
                pending,
                mode=mode,
                on_result=save_result,
                progress_initial=resume_from,
                progress_total=len(data),
            )
        out = checkpoint.to_output()
        inference_time_s = checkpoint.elapsed_s
        avg_inference_time_per_utterance_s = float(out.latency_s.mean())
        backend = getattr(router, "backend", None)
        meta = {
            "router": router.name, "dataset": a.dataset, "split": a.split, "mode": mode,
            "input": "conv" if conv else "single", "model": model_name, "adapter": adapter, "price_key": price_key,
            "n": len(data), "peak_rss_mb": peak_rss_mb(),
            "peak_model_mem_mb": backend.peak_memory_mb() if backend else None,
            "model_load_time_s": model_load_time_s, "fit_time_s": fit_time_s,
            "inference_time_s": inference_time_s,
            "avg_inference_time_per_utterance_s": avg_inference_time_per_utterance_s,
            "machine": platform.platform(), "processor": platform.processor(), "tag": a.tag,
            "parse_failures": getattr(router, "parse_failures", 0), "decoding": getattr(router, "decoding", None),
            "shots_per_agent": getattr(router, "shots_per_agent", None),
            "calibrate": getattr(router, "calibrate", None),
            "letter_prior": prior.tolist() if (prior := getattr(router, "letter_prior", None)) is not None else None,
            "prompt_digest": prompt_digest(router.decoding, a.dataset) if getattr(router, "decoding", None) else None,
        }
        save_predictions(path, out, y, ids, meta)
        checkpoint.complete()

    timings = []
    if model_load_time_s is not None:
        timings.append(f"model_load={model_load_time_s:.2f}s")
    if fit_time_s is not None:
        timings.append(f"fit={fit_time_s:.2f}s")
    timings.append(f"inference={inference_time_s:.2f}s")
    timings.append(f"avg_per_utterance={avg_inference_time_per_utterance_s:.3f}s")
    print(f"{router.name}: {' '.join(timings)} n={len(data)} acc={accuracy(out.probs, y):.4f} -> {path}.npz")
    return path
