"""02_embedding_classifier: embedding router = frozen pretrained sentence encoder + logistic regression (classic ML baseline)."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from routing.routers import Router
from routing.schema import K, Example

# ------------------------------------------------------------------ embedding router


class SentenceEncoder:
    """Frozen pretrained sentence encoder (Sentence-BERT family), on the Apple-silicon GPU (MPS) when available."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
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

    def route_one(self, ex: Example, mode: str):
        text = render_text(ex, mode)
        raw = self.clf.predict_proba(self.encoder.encode([text]))[0]
        probs = np.zeros(K)
        probs[self.clf.classes_] = raw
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


