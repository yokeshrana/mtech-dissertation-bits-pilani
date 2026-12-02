#!/usr/bin/env python
"""04_prompted_slm · Prompted small language model: inference only (no training).

Qwen2.5-1.5B is shown the dataset's agent card and 3 examples per agent, and answers with one letter (A-D); the
scores of the four letters give the probability of each agent. Contextual calibration (routers.slm_prompted.calibrate
in the config) divides these by the letter probabilities for content-free inputs, removing the model's letter bias.

  python 04_prompted_slm/run.py --dataset banking77 --split test

Writes results/preds/<dataset>__slm_prompted__<split>__last.npz (+ .json).
"""
from routing.runner import add_model_args, base_parser, load_config, load_split, prompted_router, route_and_save


def main():
    ap = base_parser(__doc__.splitlines()[0])
    add_model_args(ap)
    a = ap.parse_args()
    cfg = load_config(a.config)

    router, model_name, price_key = prompted_router(cfg, "slm_prompted", a.model)
    train, data = load_split(a)              # train.jsonl supplies the few-shot examples
    route_and_save(router, a, train, data, model_name, price_key)


if __name__ == "__main__":
    main()
