#!/usr/bin/env python
"""03_prompted_llm · Prompted LLM (reference router, distillation teacher): inference only (no training).

Qwen2.5-7B is shown the dataset's agent card (what each of the four agents handles) and 5 examples per agent, and
answers in JSON, e.g. {"agent": "disputes"}.

  python 03_prompted_llm/run.py --dataset banking77 --split test

Writes results/preds/<dataset>__llm_prompted__<split>__last.npz (+ .json). Probabilities are one-hot (no confidence).
"""
from routing.runner import add_model_args, base_parser, load_config, load_split, prompted_router, route_and_save


def main():
    ap = base_parser(__doc__.splitlines()[0])
    add_model_args(ap)
    a = ap.parse_args()
    cfg = load_config(a.config)

    router, model_name, price_key = prompted_router(cfg, "llm_prompted", a.model)
    train, data = load_split(a)              # train.jsonl supplies the few-shot examples
    route_and_save(router, a, train, data, model_name, price_key)


if __name__ == "__main__":
    main()
