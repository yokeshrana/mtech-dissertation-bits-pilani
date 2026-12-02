#!/usr/bin/env python
"""02_embedding_classifier · Embedding router (classic ML baseline): train the classifier and run inference.

The sentence encoder is frozen; only the logistic-regression classifier is trained on train.jsonl. By default, the
fitted classifier is saved so it can be reused for another split or for single-utterance inference.

  python 02_embedding_classifier/run.py --dataset banking77 --split val
  python 02_embedding_classifier/run.py --dataset banking77 --split test --load-model

Writes 02_embedding_classifier/models/<dataset>.joblib and results/preds/<dataset>__embedding__<split>__last.npz (+ .json).
"""
from embedding_router import EmbeddingRouter, SentenceEncoder, default_model_path
from routing.runner import base_parser, load_config, load_split, route_and_save


def main():
    ap = base_parser(__doc__.splitlines()[0])
    ap.add_argument("--model-path", help="saved classifier path (default: 02_embedding_classifier/models/<dataset>.joblib)")
    ap.add_argument("--load-model", action="store_true", help="reuse the saved classifier instead of fitting a new one")
    a = ap.parse_args()
    if a.dataset not in {"banking77", "clinc150"}:
        ap.error("--dataset must be banking77 or clinc150")
    train, data = load_split(a)
    model_path = a.model_path or default_model_path(a.dataset)

    if a.load_model:
        router = EmbeddingRouter.load(model_path, dataset=a.dataset)
    else:
        cfg = load_config(a.config)
        encoder = SentenceEncoder(cfg["models"]["encoder"])
        router = EmbeddingRouter(encoder, C=cfg["routers"]["embedding"]["C"], name="embedding")
        router.fit(train)
        router.save(model_path, dataset=a.dataset)

    route_and_save(
        router,
        a,
        train,
        data,
        model_name=router.encoder.name,
        price_key="embedding",
        fit_router=False,
    )


if __name__ == "__main__":
    main()
