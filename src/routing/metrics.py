"""Evaluation metrics, calibration, and statistical tests."""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    return float((probs.argmax(1) == y).mean())


def macro_f1(probs: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y, probs.argmax(1), average="macro", labels=sorted(set(y.tolist()))))


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error on the top-label confidence (Guo et al., 2017)."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def reliability_bins(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[tuple[float, float, int]]:
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        rows.append((float(conf[m].mean()) if m.any() else float("nan"),
                     float(correct[m].mean()) if m.any() else float("nan"), int(m.sum())))
    return rows


def nll(probs: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], eps, 1.0)).mean())


def apply_temperature(probs: np.ndarray, T: float, eps: float = 1e-12) -> np.ndarray:
    z = np.log(np.clip(probs, eps, 1.0)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(probs: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling (Guo et al., 2017) on validation probabilities."""
    res = minimize_scalar(lambda lt: nll(apply_temperature(probs, float(np.exp(lt))), y),
                          bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def latency_summary(lat: np.ndarray) -> dict[str, float]:
    return {"mean_ms": float(lat.mean() * 1e3), "p50_ms": float(np.percentile(lat, 50) * 1e3),
            "p95_ms": float(np.percentile(lat, 95) * 1e3), "p99_ms": float(np.percentile(lat, 99) * 1e3)}


def cost_per_query(in_tok: np.ndarray, out_tok: np.ndarray, in_per_1m: float, out_per_1m: float) -> np.ndarray:
    return (in_tok * in_per_1m + out_tok * out_per_1m) / 1e6


def cost_per_1k(costs: np.ndarray) -> float:
    return float(costs.mean() * 1000)


# ------------------------------------------------------------------ significance


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """Exact two-sided McNemar test on paired correctness."""
    a, b = correct_a.astype(bool), correct_b.astype(bool)
    n01 = int((~a & b).sum())  # only B right
    n10 = int((a & ~b).sum())  # only A right
    n = n01 + n10
    p = 1.0 if n == 0 else float(stats.binomtest(min(n01, n10), n, 0.5).pvalue)
    return {"only_a": n10, "only_b": n01, "p": p}


def paired_bootstrap_diff(correct_a: np.ndarray, correct_b: np.ndarray, n_boot: int = 10000,
                          seed: int = 0, alpha: float = 0.05) -> dict[str, float]:
    """Accuracy(A) - Accuracy(B) with a percentile bootstrap CI over queries."""
    d = correct_a.astype(float) - correct_b.astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    return {"diff": float(d.mean()), "lo": float(np.percentile(boots, 100 * alpha / 2)),
            "hi": float(np.percentile(boots, 100 * (1 - alpha / 2)))}


def wilcoxon_paired(x: np.ndarray, y: np.ndarray) -> float:
    if np.allclose(x, y):
        return 1.0
    return float(stats.wilcoxon(x, y).pvalue)


def holm(pvals: list[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values (same order as input)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
