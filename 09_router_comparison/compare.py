#!/usr/bin/env python
"""09_router_comparison · Final comparison table of all routers, with paired significance tests against a reference.

  python 09_router_comparison/compare.py --dataset banking77 --ref llm_prompted \
      --specs embedding llm_prompted slm_prompted slm_qlora:gold_500 slm_qlora:distill_3000

Per router: accuracy (bootstrap CI), macro-F1, ECE, latency, tokens, cost per 1,000 queries, memory, and vs the
reference: accuracy difference (CI), exact McNemar, Holm-adjusted p, Wilcoxon on latency.
Writes results/tables/compare_<dataset>_<split>_<mode>.md and .csv.
"""
import argparse

import numpy as np
import yaml

from routing import metrics as M
from routing.report import costs_of, is_one_hot, load, write_table


def compare(a, cfg):
    ref_correct = None
    loaded = {s: load(a.preds, a.dataset, s, a.split, a.mode) for s in a.specs}
    ref = None
    if a.ref:
        ref = loaded.get(a.ref) or load(a.preds, a.dataset, a.ref, a.split, a.mode)
        ref_correct = ref["probs"].argmax(1) == ref["y"]
    rows, pvals = [], []
    for s, p in loaded.items():
        y, probs = p["y"], p["probs"]
        correct = probs.argmax(1) == y
        lat = M.latency_summary(p["latency"])
        boot = M.paired_bootstrap_diff(correct, np.zeros_like(correct), a.n_boot, seed=0)  # CI for acc itself
        row = {
            "router": s, "n": len(y), "accuracy": float(correct.mean()),
            "acc_ci95": f"[{boot['lo']:.3f}, {boot['hi']:.3f}]", "macro_f1": M.macro_f1(probs, y),
            "ece": M.ece(probs, y) if not is_one_hot(probs) else float("nan"),
            "mean_ms": lat["mean_ms"], "p95_ms": lat["p95_ms"],
            "mean_in_tok": float(p["in_tok"].mean()), "cost_per_1k_usd": M.cost_per_1k(costs_of(p, cfg)),
            # two different measures, kept apart: MLX peak model memory (language models only)
            # and whole-process peak RSS (all routers, includes Python + libraries)
            "model_mem_mb": p["meta"].get("peak_model_mem_mb") or "",
            "process_rss_mb": p["meta"].get("peak_rss_mb"),
            "parse_fail": p["meta"].get("parse_failures", 0),
        }
        if ref_correct is not None and s != a.ref:
            mc = M.mcnemar_exact(correct, ref_correct)
            d = M.paired_bootstrap_diff(correct, ref_correct, a.n_boot, seed=1)
            row.update({"diff_vs_ref": d["diff"], "diff_ci95": f"[{d['lo']:.3f}, {d['hi']:.3f}]", "mcnemar_p": mc["p"],
                        "latency_wilcoxon_p": M.wilcoxon_paired(p["latency"], ref["latency"])})
            pvals.append((len(rows), mc["p"]))
        rows.append(row)
    if pvals:
        adj = M.holm([p for _, p in pvals])
        for (i, _), q in zip(pvals, adj):
            rows[i]["p_holm"] = q
    for r in rows:  # uniform columns
        for k in ("diff_vs_ref", "diff_ci95", "mcnemar_p", "latency_wilcoxon_p", "p_holm"):
            r.setdefault(k, "")
    write_table(f"compare_{a.dataset}_{a.split}_{a.mode}", rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--specs", nargs="+", required=True, help="router or router:tag, in table order")
    ap.add_argument("--ref", help="reference router for the significance tests, e.g. llm_prompted")
    ap.add_argument("--split", default="test")
    ap.add_argument("--mode", default="last")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--preds", default="results/preds")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--config", default="configs/config.yaml")
    a = ap.parse_args()
    compare(a, yaml.safe_load(open(a.config)))


if __name__ == "__main__":
    main()
