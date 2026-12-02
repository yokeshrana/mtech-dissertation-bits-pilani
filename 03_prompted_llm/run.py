#!/usr/bin/env python
"""03_prompted_llm · Prompted LLM (reference router, distillation teacher): inference only (no training).

Qwen2.5-7B is shown the four agents and 5 examples per agent, and answers in JSON, e.g. {"agent": "disputes"}.

  python 03_prompted_llm/run.py --dataset banking77 --split test

Writes results/preds/<dataset>__llm_prompted__<split>__last.npz (+ .json). Probabilities are one-hot (no confidence).
"""
import os
import time
from pathlib import Path

from routing.runner import add_model_args, base_parser, load_config, load_split, prompted_router, route_and_save


def configure_model_cache() -> None:
    cache_dir = Path(__file__).resolve().parent / "models" / "huggingface"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(cache_dir / "hub")


def main():
    ap = base_parser(__doc__.splitlines()[0])
    add_model_args(ap)
    a = ap.parse_args()
    configure_model_cache()
    cfg = load_config(a.config)

    model_load_started = time.perf_counter()
    router, model_name, price_key = prompted_router(cfg, "llm_prompted", a.model)
    model_load_time_s = time.perf_counter() - model_load_started
    train, data = load_split(a)              # train.jsonl supplies the few-shot examples
    route_and_save(router, a, train, data, model_name, price_key, model_load_time_s=model_load_time_s)


if __name__ == "__main__":
    main()
