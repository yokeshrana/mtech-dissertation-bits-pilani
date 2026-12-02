#!/usr/bin/env python
"""07_summary_routing · Step 3: compare last / full / summary routing.

  python 07_summary_routing/analyze_summary.py --dataset banking77

Accuracy overall and by conversation kind (consistent / shift / elliptical), input tokens, latency and cost
(router only, and router + summariser), plus Holm-corrected McNemar tests between the three inputs.
Writes results/tables/summary_<dataset>_<router>.md and summary_<dataset>_<router>_tests.md.
"""
import argparse

import numpy as np
import yaml

from routing import metrics as M
from routing.data import load_jsonl
from routing.io import load_predictions, pred_path
from routing.report import write_table


def analyze_summary(a, cfg):
    d = f"{a.data}/{a.dataset}"
    convs = {e.id: e for e in load_jsonl(f"{d}/conv_{a.split}_summ.jsonl")}
    rows, correct = [], {}
    for mode in ("last", "full", "summary"):
        p = load_predictions(pred_path(a.preds, a.dataset, a.router, a.split, f"conv-{mode}", a.tag))
        y = p["y"]
        c = p["probs"].argmax(1) == y
        correct[mode] = c
        kinds = np.array([convs[str(i)].kind for i in p["ids"]])
        extra_lat = np.array([convs[str(i)].extra.get("summary_latency_s", 0.0) for i in p["ids"]]) if mode == "summary" else 0
        s_in = np.array([convs[str(i)].extra.get("summary_in_tok", 0) for i in p["ids"]]) if mode == "summary" else 0
        s_out = np.array([convs[str(i)].extra.get("summary_out_tok", 0) for i in p["ids"]]) if mode == "summary" else 0
        price = cfg["cost"][p["meta"]["price_key"]]
        cost_router = M.cost_per_query(p["in_tok"], p["out_tok"], price["input_per_1m"], price["output_per_1m"])
        cost_total = cost_router + (M.cost_per_query(s_in, s_out, price["input_per_1m"], price["output_per_1m"]) if mode == "summary" else 0)
        row = {"mode": mode, "accuracy": float(c.mean()), "macro_f1": M.macro_f1(p["probs"], y)}
        for k in ("consistent", "shift", "elliptical"):
            row[f"acc_{k}"] = float(c[kinds == k].mean()) if (kinds == k).any() else float("nan")
        row.update({
            "mean_in_tok": float(p["in_tok"].mean()), "router_ms": float(p["latency"].mean() * 1e3),
            "router+summariser_ms": float((p["latency"] + extra_lat).mean() * 1e3),
            "cost_per_1k_router": M.cost_per_1k(cost_router), "cost_per_1k_total": M.cost_per_1k(cost_total),
        })
        rows.append(row)
    write_table(f"summary_{a.dataset}_{a.router}", rows)
    tests = []
    for x, y_ in (("summary", "full"), ("summary", "last"), ("full", "last")):
        mc = M.mcnemar_exact(correct[x], correct[y_])
        bd = M.paired_bootstrap_diff(correct[x], correct[y_], cfg["stats"]["n_boot"], seed=5)
        tests.append({"A": x, "B": y_, "acc_diff": bd["diff"], "ci95": f"[{bd['lo']:.3f}, {bd['hi']:.3f}]", "mcnemar_p": mc["p"]})
    adj = M.holm([t["mcnemar_p"] for t in tests])
    for t, q in zip(tests, adj):
        t["p_holm"] = q
    write_table(f"summary_{a.dataset}_{a.router}_tests", tests)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--router", default="llm_prompted")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default="")
    ap.add_argument("--preds", default="results/preds")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--config", default="configs/config.yaml")
    a = ap.parse_args()
    analyze_summary(a, yaml.safe_load(open(a.config)))


if __name__ == "__main__":
    main()
