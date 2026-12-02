#!/usr/bin/env python
"""02_embedding_classifier · Embedding router (classic ML baseline): train the classifier and run inference.

The sentence encoder is frozen; only the logistic-regression classifier is trained on train.jsonl. By default, the
fitted classifier is saved so it can be reused for another split or for single-utterance inference.
With --budget N the classifier is trained only on the N questions of that label budget (routing.sft.budget_subset,
the same questions as gold_N / distill_N) and nothing is saved: the classic-ML point of the label-budget curve.

  python 02_embedding_classifier/run.py --dataset banking77 --split val
  python 02_embedding_classifier/run.py --dataset banking77 --split test --load-model
  python 02_embedding_classifier/run.py --dataset banking77 --split test --budget 500    # tag budget_500

Writes 02_embedding_classifier/models/<dataset>.joblib and results/preds/<dataset>__embedding__<split>__last.npz (+ .json).
"""
import time

from embedding_router import EmbeddingRouter, SentenceEncoder, default_model_path
from routing.runner import base_parser, load_config, load_split, route_and_save
from routing.sft import budget_subset


def main():
    ap = base_parser(__doc__.splitlines()[0])
    ap.add_argument("--model-path", help="saved classifier path (default: 02_embedding_classifier/models/<dataset>.joblib)")
    ap.add_argument("--load-model", action="store_true", help="reuse the saved classifier instead of fitting a new one")
    ap.add_argument("--budget", type=int, help="train on this label budget only (not saved; tag budget_<N>)")
    ap.add_argument("--n-pool", type=int, default=3000, help="labelling pool for --budget")
    a = ap.parse_args()
    if a.dataset not in {"banking77", "clinc150"}:
        ap.error("--dataset must be banking77 or clinc150")
    if a.budget and a.load_model:
        ap.error("--budget trains a new classifier; do not combine it with --load-model")
    train, data = load_split(a)
    if a.budget:
        cfg = load_config(a.config)
        train = budget_subset(train, a.budget, a.n_pool, cfg["seed"])
        a.tag = a.tag or f"budget_{a.budget}"
    model_path = a.model_path or default_model_path(a.dataset)

    model_load_started = time.perf_counter()
    if a.load_model:
        router = EmbeddingRouter.load(model_path, dataset=a.dataset)
    else:
        cfg = load_config(a.config)
        encoder = SentenceEncoder(cfg["models"]["encoder"])
        router = EmbeddingRouter(encoder, C=cfg["routers"]["embedding"]["C"], name="embedding")
    model_load_time_s = time.perf_counter() - model_load_started

    fit_time_s = None
    if not a.load_model:
        fit_started = time.perf_counter()
        router.fit(train)
        fit_time_s = time.perf_counter() - fit_started
        if not a.budget:
            router.save(model_path, dataset=a.dataset)

    route_and_save(
        router,
        a,
        train,
        data,
        model_name=router.encoder.name,
        price_key="embedding",
        fit_router=False,
        model_load_time_s=model_load_time_s,
        fit_time_s=fit_time_s,
    )


if __name__ == "__main__":
    main()
