"""Saving/loading router predictions so analysis never needs the models."""
from __future__ import annotations

import json
import resource
import sys
from pathlib import Path

import numpy as np

from .routers import RouterOutput


def peak_rss_mb() -> float:
    """Peak resident memory of this process (macOS reports bytes, Linux kilobytes)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def pred_path(out_dir: str | Path, dataset: str, router: str, split: str, mode: str, tag: str = "") -> Path:
    suffix = f"__{tag}" if tag else ""
    return Path(out_dir) / f"{dataset}__{router}__{split}__{mode}{suffix}"


def save_predictions(path: Path, out: RouterOutput, y: np.ndarray, ids: list[str], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        Path(f"{path}.npz"), probs=out.probs, latency=out.latency_s, in_tok=out.input_tokens,
        out_tok=out.output_tokens, y=y, ids=np.array(ids),
    )
    Path(f"{path}.json").write_text(json.dumps(meta, indent=2))


def load_predictions(path: Path) -> dict:
    z = np.load(Path(f"{path}.npz"), allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(Path(f"{path}.json").read_text())
    return d
