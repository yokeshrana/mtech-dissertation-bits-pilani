#!/usr/bin/env python
"""distillation · Step 2: turn the teacher's answers into QLoRA training data for the student.

  python 06_distillation/make_sft_distill.py --dataset banking77 --n-pool 3000

Reads the teacher labels from step 1 and writes data/sft/<dataset>/distill_<N_POOL>/{train,valid}.jsonl + info.json.
info.json records teacher_agreement_with_gold: how often the teacher's label equals the gold label (report it).
This is hard-label distillation: the student learns the teacher's chosen agent.
"""
import argparse
import random
from pathlib import Path

import numpy as np

from routing.data import load_jsonl
from routing.io import load_predictions, pred_path
from routing.prompts import sft_record
from routing.sft import validation_records, write_sft


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n-pool", type=int, default=3000)
    ap.add_argument("--n-valid", type=int, default=200)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--preds", default="results/preds")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    d = f"{a.data}/{a.dataset}"
    train, val = load_jsonl(f"{d}/train.jsonl"), load_jsonl(f"{d}/val.jsonl")
    rng = random.Random(a.seed)
    valid = validation_records(val, a.n_valid, rng)

    teacher = load_predictions(pred_path(a.preds, a.dataset, "llm_prompted", "train", "last"))
    by_id = {e.id: e for e in train}
    order = list(range(len(teacher["ids"])))
    rng.shuffle(order)
    records, agree = [], []
    for i in order[: a.n_pool]:
        example = by_id[str(teacher["ids"][i])]
        teacher_label = int(teacher["probs"][i].argmax())
        records.append(sft_record(example, teacher_label))       # label = teacher's answer, not gold
        agree.append(teacher_label == example.label)
    info = {"kind": "distill", "n": len(records), "teacher_agreement_with_gold": float(np.mean(agree))}
    write_sft(Path(a.out) / a.dataset / f"distill_{a.n_pool}", records, valid, info)


if __name__ == "__main__":
    main()
