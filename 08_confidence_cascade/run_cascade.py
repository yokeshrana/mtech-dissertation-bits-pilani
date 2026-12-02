#!/usr/bin/env python
"""08_confidence_cascade · Step 2: the confidence cascade embedding -> QLoRA small model -> prompted LLM.

  python 08_confidence_cascade/run_cascade.py --dataset banking77
  python 08_confidence_cascade/run_cascade.py --dataset banking77 \
      --stages embedding slm_qlora:gold_1000 llm_prompted          # choose the stages

1. Temperatures are fitted per stage on validation (as in calibration.py).
2. Thresholds t1, t2 are tuned on VALIDATION: the cheapest pair within delta of the best single stage on validation
   (the reference; usually the LLM, but whichever router is most accurate alone).
3. The tuned cascade is evaluated on TEST: accuracy, cost and latency savings, share of queries per stage,
   McNemar and bootstrap vs the reference and vs always using the LLM, non-inferiority to the reference at delta.
Writes results/tables/cascade_<dataset>*.{md,csv,json} and results/figures/cascade_pareto_<dataset>.png.
"""
import argparse
import csv
import json

import numpy as np
import yaml

from routing import metrics as M
from routing.report import FIGS, TABLES, costs_of, is_one_hot, load, write_table

import cascade  # sibling module: the cascade simulation and threshold tuning


def build_stages(a, cfg, split, temps=None):
    stages, temps_out, first = [], {}, None
    for s in cfg["cascade"]["stages"] if not a.stages else a.stages:
        p = load(a.preds, a.dataset, s, split, a.mode)
        first = first or p
        if not (np.array_equal(p["ids"], first["ids"]) and np.array_equal(p["y"], first["y"])):
            raise SystemExit(f"{s} {split} predictions are not over the same examples as {a.stages or cfg['cascade']['stages']}[0]")
        probs = p["probs"]
        if is_one_hot(probs):
            T = 1.0
        elif temps is None:
            v = load(a.preds, a.dataset, s, "val", a.mode)
            T = M.fit_temperature(v["probs"], v["y"])
        else:
            T = temps[s]
        temps_out[s] = T
        stages.append(cascade.Stage(s, M.apply_temperature(probs, T) if T != 1.0 else probs, p["latency"], costs_of(p, cfg)))
        y = p["y"]
    return stages, y, temps_out


def run_cascade(a, cfg):
    delta = a.delta if a.delta is not None else cfg["cascade"]["delta"]
    val_stages, y_val, temps = build_stages(a, cfg, "val")
    th, info = cascade.tune_thresholds(val_stages, y_val, delta)
    print(f"validation-tuned thresholds {th} (feasible={info['feasible']}, reference={info['reference_stage']} "
          f"val acc={info['reference_accuracy']:.4f})")
    test_stages, y, _ = build_stages(a, cfg, "test", temps=temps)
    sim = cascade.simulate(test_stages, th)
    res = cascade.summarize(sim, y, len(test_stages))
    llm = test_stages[-1]
    ref = next(st for st in test_stages if st.name == info["reference_stage"])
    casc_correct = sim["pred"] == y
    vs = {}
    for label, st, seed in (("reference", ref, 3), ("llm", llm, 4)):
        other = st.probs.argmax(1) == y
        vs[label] = (M.mcnemar_exact(casc_correct, other),
                     M.paired_bootstrap_diff(casc_correct, other, cfg["stats"]["n_boot"], seed=seed))
    rows = []
    for st in test_stages:
        rows.append({"system": st.name, "accuracy": float((st.probs.argmax(1) == y).mean()),
                     "cost_per_1k_usd": float(st.cost.mean() * 1000), "mean_ms": float(st.latency.mean() * 1e3),
                     "stage_fractions": ""})
    rows.append({"system": f"cascade(th={[round(t, 2) for t in th]})", "accuracy": res["accuracy"],
                 "cost_per_1k_usd": res["cost_per_1k"], "mean_ms": res["mean_latency_ms"],
                 "stage_fractions": json.dumps([round(f, 3) for f in res["stage_fractions"]])})
    write_table(f"cascade_{a.dataset}", rows)
    stat = {"reference_stage": ref.name, "delta": delta, "thresholds": th}
    for label, st in (("reference", ref), ("llm", llm)):
        mc, d = vs[label]
        stat.update({
            f"cost_saving_vs_{label}": 1 - res["cost_per_1k"] / (st.cost.mean() * 1000),
            f"latency_saving_vs_{label}": 1 - res["mean_latency_ms"] / (st.latency.mean() * 1e3),
            f"acc_diff_vs_{label}": d["diff"], f"acc_diff_vs_{label}_ci95": [d["lo"], d["hi"]],
            f"mcnemar_p_vs_{label}": mc["p"],
        })
    stat["non_inferior_to_reference_at_delta"] = bool(vs["reference"][1]["lo"] > -delta)
    print(json.dumps(stat, indent=2))
    (TABLES / f"cascade_{a.dataset}_stats.json").write_text(json.dumps(stat, indent=2))
    sweep = cascade.sweep(test_stages, y)
    with (TABLES / f"cascade_{a.dataset}_sweep.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["thresholds", "accuracy", "cost_per_1k_usd", "mean_latency_ms"])
        for r in sweep:
            w.writerow([json.dumps(r["thresholds"]), r["accuracy"], r["cost_per_1k"], r["mean_latency_ms"]])
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        FIGS.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter([r["cost_per_1k"] for r in sweep], [r["accuracy"] for r in sweep], s=6, alpha=0.3, label="threshold sweep")
        for st in test_stages:
            ax.scatter(st.cost.mean() * 1000, (st.probs.argmax(1) == y).mean(), marker="s", s=50, label=st.name)
        ax.scatter(res["cost_per_1k"], res["accuracy"], marker="*", s=140, c="k", label="tuned cascade")
        ax.set(xlabel="cost per 1,000 queries (USD, proxy)", ylabel="test accuracy", title=f"Cascade: {a.dataset}")
        ax.legend(fontsize=7), fig.tight_layout()
        fig.savefig(FIGS / f"cascade_pareto_{a.dataset}.png", dpi=150)
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--stages", nargs="+", help="stage specs; default: cascade.stages in the config")
    ap.add_argument("--delta", type=float, help="max accuracy drop vs the LLM on validation (default: config)")
    ap.add_argument("--mode", default="last")
    ap.add_argument("--preds", default="results/preds")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--config", default="configs/config.yaml")
    a = ap.parse_args()
    run_cascade(a, yaml.safe_load(open(a.config)))


if __name__ == "__main__":
    main()
