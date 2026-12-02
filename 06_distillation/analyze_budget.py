#!/usr/bin/env python
"""06_distillation · Step 5: label-budget analysis — does a distilled student match its teacher when labels are scarce?

  python 06_distillation/analyze_budget.py --dataset banking77 --budgets 50 100 250 500 1000 3000

For each budget N the same N training questions were labelled by humans (05: slm_qlora:gold_N), by the teacher LLM
(06: slm_qlora:distill_N) and used to train the embedding classifier (02: embedding:budget_N). Per N: test accuracy
of the three, the teacher's own test accuracy, the teacher's agreement with gold on those N questions, and paired
tests distilled-vs-gold and distilled-vs-teacher (exact McNemar, bootstrap CI, Holm over all N). Missing runs are
left blank. Writes results/tables/distill_<dataset>.md/.csv and results/figures/distill_curve_<dataset>.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from routing import metrics as M
from routing.io import pred_path
from routing.report import FIGS, write_table


def correct_or_none(preds, dataset, router, split, tag=""):
    path = pred_path(preds, dataset, router, split, "last", tag)
    if not Path(f"{path}.npz").exists():
        return None
    z = np.load(f"{path}.npz", allow_pickle=False)
    return z["probs"].argmax(1) == z["y"]


def analyze_budget(a, cfg):
    n_boot = cfg["stats"]["n_boot"]
    teacher = correct_or_none(a.preds, a.dataset, "llm_prompted", a.split)
    rows, tests = [], []
    for n in a.budgets:
        gold = correct_or_none(a.preds, a.dataset, "slm_qlora", a.split, f"gold_{n}")
        dist = correct_or_none(a.preds, a.dataset, "slm_qlora", a.split, f"distill_{n}")
        emb = correct_or_none(a.preds, a.dataset, "embedding", a.split, f"budget_{n}")
        info = Path(a.sft) / a.dataset / f"distill_{n}" / "info.json"
        agreement = json.loads(info.read_text())["teacher_agreement_with_gold"] if info.exists() else ""
        row = {
            "n_labels": n,
            "acc_gold_qlora": float(gold.mean()) if gold is not None else "",
            "acc_distill_qlora": float(dist.mean()) if dist is not None else "",
            "acc_embedding": float(emb.mean()) if emb is not None else "",
            "acc_teacher": float(teacher.mean()) if teacher is not None else "",
            "teacher_agreement_on_n": agreement,
            "distill_minus_gold": "", "diff_ci95": "", "mcnemar_p": "",
            "distill_minus_teacher": "", "vs_teacher_ci95": "", "vs_teacher_mcnemar_p": "",
        }
        if dist is not None and gold is not None:
            d = M.paired_bootstrap_diff(dist, gold, n_boot, seed=n)
            row.update(distill_minus_gold=d["diff"], diff_ci95=f"[{d['lo']:.3f}, {d['hi']:.3f}]",
                       mcnemar_p=M.mcnemar_exact(dist, gold)["p"])
            tests.append((len(rows), "mcnemar_p"))
        if dist is not None and teacher is not None:
            d = M.paired_bootstrap_diff(dist, teacher, n_boot, seed=n + 1)
            row.update(distill_minus_teacher=d["diff"], vs_teacher_ci95=f"[{d['lo']:.3f}, {d['hi']:.3f}]",
                       vs_teacher_mcnemar_p=M.mcnemar_exact(dist, teacher)["p"])
            tests.append((len(rows), "vs_teacher_mcnemar_p"))
        rows.append(row)
    for r in rows:
        r["p_holm_gold"], r["p_holm_teacher"] = "", ""
    if tests:
        adj = M.holm([rows[i][k] for i, k in tests])
        for (i, k), q in zip(tests, adj):
            rows[i]["p_holm_gold" if k == "mcnemar_p" else "p_holm_teacher"] = q
    if not any(r["acc_gold_qlora"] != "" or r["acc_distill_qlora"] != "" or r["acc_embedding"] != "" for r in rows):
        raise SystemExit(f"no label-budget predictions for {a.dataset}: run 02, 05 and 06 first")
    write_table(f"distill_{a.dataset}", rows)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        FIGS.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for key, label, marker in (("acc_gold_qlora", "QLoRA SLM, gold labels", "o"),
                                   ("acc_distill_qlora", "QLoRA SLM, teacher labels (distilled)", "s"),
                                   ("acc_embedding", "embedding classifier, gold labels", "^")):
            pts = [(r["n_labels"], r[key]) for r in rows if r[key] != ""]
            if pts:
                ax.plot(*zip(*pts), marker=marker, label=label)
        if teacher is not None:
            ax.axhline(teacher.mean(), color="k", ls="--", lw=1, label="teacher (prompted LLM)")
        ax.set(xscale="log", xlabel="labelled training questions (N)", ylabel=f"{a.split} accuracy",
               title=f"Label budget: {a.dataset}")
        ax.legend(fontsize=7), fig.tight_layout()
        fig.savefig(FIGS / f"distill_curve_{a.dataset}.png", dpi=150)
        plt.close(fig)
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--budgets", type=int, nargs="+", default=[50, 100, 250, 500, 1000, 3000])
    ap.add_argument("--split", default="test")
    ap.add_argument("--preds", default="results/preds")
    ap.add_argument("--sft", default="data/sft", help="where make_sft_distill.py wrote info.json")
    ap.add_argument("--config", default="configs/config.yaml")
    a = ap.parse_args()
    analyze_budget(a, yaml.safe_load(open(a.config)))


if __name__ == "__main__":
    main()
