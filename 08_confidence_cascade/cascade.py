"""08_confidence_cascade: confidence-based cascade (embedding -> small model -> LLM), simulated from saved predictions.

Every stage's predictions are computed independently for all queries; the cascade then
decides per query where to stop. Cost/latency of a query = sum over the stages that were
actually invoked (a sequential cascade pays for every stage it tried).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Stage:
    name: str
    probs: np.ndarray    # (n, K) calibrated probabilities
    latency: np.ndarray  # (n,) seconds
    cost: np.ndarray     # (n,) USD


def simulate(stages: list[Stage], thresholds: list[float]) -> dict[str, np.ndarray]:
    """Escalate while top-label confidence < threshold; the last stage always answers."""
    assert len(thresholds) == len(stages) - 1
    n = stages[0].probs.shape[0]
    pred = np.zeros(n, dtype=int)
    cost = np.zeros(n)
    lat = np.zeros(n)
    used = np.full(n, len(stages) - 1)
    active = np.ones(n, dtype=bool)
    for i, st in enumerate(stages):
        cost[active] += st.cost[active]
        lat[active] += st.latency[active]
        if i == len(stages) - 1:
            pred[active] = st.probs[active].argmax(1)
            break
        accept = active & (st.probs.max(1) >= thresholds[i])
        pred[accept] = st.probs[accept].argmax(1)
        used[accept] = i
        active = active & ~accept
    return {"pred": pred, "cost": cost, "latency": lat, "stage": used}


def summarize(sim: dict[str, np.ndarray], y: np.ndarray, n_stages: int) -> dict:
    return {
        "accuracy": float((sim["pred"] == y).mean()),
        "cost_per_1k": float(sim["cost"].mean() * 1000),
        "mean_latency_ms": float(sim["latency"].mean() * 1e3),
        "stage_fractions": [float((sim["stage"] == i).mean()) for i in range(n_stages)],
    }


def threshold_grid(lo: float = 0.4, hi: float = 1.0, step: float = 0.02) -> np.ndarray:
    # values above 1 mean "never accept at this stage"
    return np.append(np.arange(lo, hi + 1e-9, step), 1.01)


def sweep(stages: list[Stage], y: np.ndarray, grid: np.ndarray | None = None) -> list[dict]:
    """All threshold combinations -> list of {thresholds, accuracy, cost_per_1k, ...}."""
    grid = threshold_grid() if grid is None else grid
    rows = []
    combos = [[t] for t in grid] if len(stages) == 2 else [[a, b] for a in grid for b in grid]
    for th in combos:
        s = summarize(simulate(stages, th), y, len(stages))
        s["thresholds"] = [float(t) for t in th]
        rows.append(s)
    return rows


def tune_thresholds(val_stages: list[Stage], y_val: np.ndarray, delta: float = 0.01,
                    grid: np.ndarray | None = None) -> tuple[list[float], dict]:
    """Cheapest thresholds whose validation accuracy is within `delta` of the last stage
    (the LLM). Falls back to the most accurate setting if none is feasible."""
    rows = sweep(val_stages, y_val, grid)
    ref = float((val_stages[-1].probs.argmax(1) == y_val).mean())
    feasible = [r for r in rows if r["accuracy"] >= ref - delta]
    best = min(feasible, key=lambda r: (r["cost_per_1k"], -r["accuracy"])) if feasible else max(
        rows, key=lambda r: (r["accuracy"], -r["cost_per_1k"]))
    return best["thresholds"], {**best, "reference_accuracy": ref, "feasible": bool(feasible)}
