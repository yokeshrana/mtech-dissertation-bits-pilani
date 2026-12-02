"""02_embedding_classifier: embedding router = frozen pretrained sentence encoder + logistic regression (classic ML baseline)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from routing.routers import Router
from routing.schema import AGENTS, K, Example

# ------------------------------------------------------------------ embedding router


def default_model_path(dataset: str) -> Path:
    return Path("02_embedding_classifier") / "models" / f"{dataset}.joblib"


class SentenceEncoder:
    """Frozen pretrained sentence encoder (Sentence-BERT family), on the Apple-silicon GPU (MPS) when available."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from routing.cache import configure_model_cache

        configure_model_cache()
        import torch
        from sentence_transformers import SentenceTransformer  # lazy

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = SentenceTransformer(model, device=self.device)
        self.name = model

    def fit(self, texts: Sequence[str]) -> "SentenceEncoder":
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False))


class EmbeddingRouter(Router):
    """Frozen encoder + lightweight (multinomial logistic regression) classifier."""

    def __init__(self, encoder=None, C: float = 10.0, name: str = "embedding"):
        from sklearn.linear_model import LogisticRegression

        self.encoder = encoder if encoder is not None else SentenceEncoder()
        self.clf = LogisticRegression(C=C, max_iter=2000)
        self.name = name

    def fit(self, train: Sequence[Example]) -> "EmbeddingRouter":
        texts = [render_text(e, "last") for e in train]
        self.encoder.fit(texts)
        self.clf.fit(self.encoder.encode(texts), [e.label for e in train])
        return self

    def save(self, path: str | Path, dataset: str) -> None:
        import joblib

        if not hasattr(self.clf, "classes_"):
            raise RuntimeError("fit the embedding router before saving it")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "format_version": 1,
                "dataset": dataset,
                "encoder_name": self.encoder.name,
                "agent_names": AGENTS,
                "classifier": self.clf,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, dataset: str | None = None) -> "EmbeddingRouter":
        import joblib
        from sklearn.linear_model import LogisticRegression

        artifact = joblib.load(path)
        if not isinstance(artifact, dict) or artifact.get("format_version") != 1:
            raise ValueError(f"unsupported embedding model artifact: {path}")
        if dataset is not None and artifact.get("dataset") != dataset:
            raise ValueError(
                f"model dataset {artifact.get('dataset')!r} does not match requested dataset {dataset!r}"
            )
        if artifact.get("agent_names") != AGENTS:
            raise ValueError("model agent order does not match the current project schema")
        encoder_name = artifact.get("encoder_name")
        classifier = artifact.get("classifier")
        if not isinstance(encoder_name, str) or not isinstance(classifier, LogisticRegression):
            raise ValueError(f"invalid embedding model artifact: {path}")
        if not np.array_equal(classifier.classes_, np.arange(K)):
            raise ValueError("model classes do not match the current agent labels")

        router = cls(SentenceEncoder(encoder_name), C=classifier.C)
        router.clf = classifier
        return router

    def predict_text(self, text: str) -> np.ndarray:
        if not hasattr(self.clf, "classes_"):
            raise RuntimeError("fit or load the embedding router before making predictions")
        raw = self.clf.predict_proba(self.encoder.encode([text]))[0]
        probs = np.zeros(K)
        probs[self.clf.classes_] = raw
        return probs

    def route_one(self, ex: Example, mode: str):
        text = render_text(ex, mode)
        probs = self.predict_text(text)
        n_tok = max(1, int(len(text.split()) * 1.3))
        return probs, n_tok, 0


def render_text(ex: Example, mode: str) -> str:
    """Plain text fed to non-generative routers."""
    if mode == "last":
        return ex.latest
    if mode == "full":
        return " ".join(t.text for t in ex.turns)
    if mode == "summary":
        return f"{ex.summary} {ex.latest}"
    raise ValueError(mode)


