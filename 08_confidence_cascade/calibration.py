#!/usr/bin/env python
"""08_confidence_cascade · Step 1: calibration of router confidences with temperature scaling.

  python 08_confidence_cascade/calibration.py --dataset banking77 \
      --specs embedding slm_prompted slm_qlora:distill_3000

For each router, one temperature is fitted on VALIDATION predictions (minimising NLL) and applied to TEST.
Reports ECE and NLL before / after and draws reliability diagrams. The prompted LLM is skipped: its JSON answer
has no confidence. Writes results/tables/calibration_<dataset>.md and results/figures/reliability_*.png.
"""
import argparse

import yaml

from routing import metrics as M
from routing.report import FIGS, is_one_hot, load, write_table


def calibrate(a, cfg):
    rows = []
    for s in a.specs:
        v = load(a.preds, a.dataset, s, "val", a.mode)
        t = load(a.preds, a.dataset, s, a.split, a.mode)
        if is_one_hot(t["probs"]):
            print(f"skip {s}: one-hot outputs carry no confidence")
            continue
        T = M.fit_temperature(v["probs"], v["y"])
        cal = M.apply_temperature(t["probs"], T)
        rows.append({
            "router": s, "T": T, "ece_before": M.ece(t["probs"], t["y"]), "ece_after": M.ece(cal, t["y"]),
            "nll_before": M.nll(t["probs"], t["y"]), "nll_after": M.nll(cal, t["y"]),
        })
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            FIGS.mkdir(parents=True, exist_ok=True)
            fig, ax = plt.subplots(figsize=(4, 4))
            for lab, pr in (("raw", t["probs"]), ("temp-scaled", cal)):
                b = [(c, acc) for c, acc, n in M.reliability_bins(pr, t["y"]) if n]
                ax.plot(*zip(*b), marker="o", label=lab)
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.set(xlabel="confidence", ylabel="accuracy", title=f"{s} reliability")
            ax.legend(), fig.tight_layout()
            fig.savefig(FIGS / f"reliability_{a.dataset}_{s.replace(':', '_')}.png", dpi=150)
            plt.close(fig)
        except ImportError:
            pass
    if rows:
        write_table(f"calibration_{a.dataset}", rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--specs", nargs="+", required=True, help="router or router:tag")
    ap.add_argument("--split", default="test")
    ap.add_argument("--mode", default="last")
    ap.add_argument("--preds", default="results/preds")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--config", default="configs/config.yaml")
    a = ap.parse_args()
    calibrate(a, yaml.safe_load(open(a.config)))


if __name__ == "__main__":
    main()
