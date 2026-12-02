#!/usr/bin/env python
"""04_prompted_slm · Prompted small language model: inference only (no training).

Qwen2.5-1.5B is shown the four agents and 3 examples per agent, and answers with one letter (A-D);
the scores of the four letters give the probability of each agent.

  python 04_prompted_slm/run.py --dataset banking77 --split test

Writes results/preds/<dataset>__slm_prompted__<split>__last.npz (+ .json).
"""
import os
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

    router, model_name, price_key = prompted_router(cfg, "slm_prompted", a.model)
    train, data = load_split(a)              # train.jsonl supplies the few-shot examples
    route_and_save(router, a, train, data, model_name, price_key)


if __name__ == "__main__":
    main()
