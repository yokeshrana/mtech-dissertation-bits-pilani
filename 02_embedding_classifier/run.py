#!/usr/bin/env python
"""02_embedding_classifier · Embedding router (classic ML baseline): train the classifier and run inference.

The sentence encoder is frozen; only the logistic-regression classifier is trained, on train.jsonl, at the
start of every run (seconds). Then every example of --split is routed and the predictions are saved.

  python 02_embedding_classifier/run.py --dataset banking77 --split test

Writes results/preds/<dataset>__embedding__<split>__last.npz (+ .json).
"""
from embedding_router import EmbeddingRouter, SentenceEncoder
from routing.runner import base_parser, load_config, load_split, route_and_save


def main():
    ap = base_parser(__doc__.splitlines()[0])
    a = ap.parse_args()
    cfg = load_config(a.config)

    encoder = SentenceEncoder(cfg["models"]["encoder"])           # frozen: never trained
    router = EmbeddingRouter(encoder, C=cfg["routers"]["embedding"]["C"], name="embedding")
    train, data = load_split(a)
    route_and_save(router, a, train, data, model_name=encoder.name, price_key="embedding")


if __name__ == "__main__":
    main()
