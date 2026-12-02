#!/usr/bin/env python
"""06_distillation · Step 2: turn the teacher's answers into QLoRA training data for the student.

  python 06_distillation/make_sft_distill.py --dataset banking77 --n 500

Takes the same N questions as gold_N (routing.sft.budget_subset over the teacher-labelled pool), labels them with the
teacher's answers from step 1, and writes data/sft/<dataset>/distill_N/{train,valid}.jsonl + info.json.
info.json records teacher_agreement_with_gold on these N questions (report it). This is hard-label distillation: the
student learns the teacher's chosen agent.
"""
import argparse
import random
from pathlib import Path

import numpy as np

from routing.data import load_jsonl
from routing.io import load_predictions, pred_path
from routing.prompts import sft_record
from routing.sft import budget_subset, validation_records, write_sft


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, help="number of teacher-labelled questions (default: the whole pool)")
    ap.add_argument("--n-pool", type=int, default=3000, help="labelling pool: the first N_POOL training questions")
    ap.add_argument("--n-valid", type=int, default=200)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--preds", default="results/preds")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    n = a.n or a.n_pool

    d = f"{a.data}/{a.dataset}"
    train, val = load_jsonl(f"{d}/train.jsonl"), load_jsonl(f"{d}/val.jsonl")
    valid = validation_records(val, a.n_valid, random.Random(a.seed))

    teacher = load_predictions(pred_path(a.preds, a.dataset, "llm_prompted", "train", "last"))
    teacher_label = {str(i): int(p.argmax()) for i, p in zip(teacher["ids"], teacher["probs"])}
    chosen = budget_subset(train, n, a.n_pool, a.seed)
    missing = [e.id for e in chosen if e.id not in teacher_label]
    if missing:
        raise SystemExit(f"{len(missing)} questions have no teacher label; run label_with_teacher.py with --n-pool {a.n_pool}")
    records = [sft_record(e, teacher_label[e.id]) for e in chosen]   # label = teacher's answer, not gold
    agree = [teacher_label[e.id] == e.label for e in chosen]
    info = {"kind": "distill", "n": len(records), "n_pool": a.n_pool, "teacher_agreement_with_gold": float(np.mean(agree))}
    write_sft(Path(a.out) / a.dataset / f"distill_{n}", records, valid, info)


if __name__ == "__main__":
    main()
