"""One local Hugging Face cache for every model in the project (language models and the sentence encoder).

Models are downloaded once into <repo>/models/huggingface (git-ignored) and shared by all techniques.
Call configure_model_cache() before importing mlx_lm or sentence_transformers. A user-set HF_HOME is respected.
"""
from __future__ import annotations

import os
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parents[2] / "models" / "huggingface"


def configure_model_cache() -> Path:
    home = Path(os.environ.setdefault("HF_HOME", str(CACHE_DIR)))
    os.environ.setdefault("HF_HUB_CACHE", str(home / "hub"))
    Path(os.environ["HF_HUB_CACHE"]).mkdir(parents=True, exist_ok=True)
    return home
