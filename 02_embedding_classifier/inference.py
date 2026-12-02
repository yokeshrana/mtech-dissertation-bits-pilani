#!/usr/bin/env python
"""02_embedding_classifier · Run inference on one utterance using a saved classifier.

  python 02_embedding_classifier/inference.py --dataset banking77 --text "My transfer has not arrived"
"""
import argparse
import json
from pathlib import Path

from embedding_router import EmbeddingRouter, default_model_path
from routing.schema import AGENTS


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=("banking77", "clinc150"))
    ap.add_argument("--text", required=True, help="customer utterance to route")
    ap.add_argument("--model-path", help="saved classifier path (default: 02_embedding_classifier/models/<dataset>.joblib)")
    args = ap.parse_args()
    if not args.text.strip():
        ap.error("--text must not be empty")

    model_path = Path(args.model_path) if args.model_path else default_model_path(args.dataset)
    router = EmbeddingRouter.load(model_path, dataset=args.dataset)
    probs = router.predict_text(args.text)
    prediction = {
        "utterance": args.text,
        "agent": AGENTS[int(probs.argmax())],
        "probabilities": {agent: float(probs[i]) for i, agent in enumerate(AGENTS)},
    }
    print(json.dumps(prediction, indent=2))


if __name__ == "__main__":
    main()
