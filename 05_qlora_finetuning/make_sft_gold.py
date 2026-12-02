#!/usr/bin/env python
"""05_qlora_finetuning · Step 1: build QLoRA training data from N human (gold) labels.

  python 05_qlora_finetuning/make_sft_gold.py --dataset banking77 --n 500

Takes the N questions of the label budget (routing.sft.budget_subset: the same questions 06_distillation labels with
the teacher) with their gold agent, plus 200 validation examples to monitor training, and writes
data/sft/<dataset>/gold_N/{train,valid}.jsonl + info.json.
"""
import argparse
import random
from pathlib import Path

from routing.data import load_jsonl
from routing.prompts import sft_record
from routing.sft import budget_subset, validation_records, write_sft


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=100, help="number of gold labels (label budget)")
    ap.add_argument("--n-pool", type=int, default=3000, help="labelling pool: the first N_POOL training questions")
    ap.add_argument("--n-valid", type=int, default=200)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    d = f"{a.data}/{a.dataset}"
    train, val = load_jsonl(f"{d}/train.jsonl"), load_jsonl(f"{d}/val.jsonl")
    valid = validation_records(val, a.n_valid, random.Random(a.seed))
    chosen = budget_subset(train, a.n, a.n_pool, a.seed)
    records = [sft_record(e, e.label) for e in chosen]          # label = human (gold) label
    write_sft(Path(a.out) / a.dataset / f"gold_{a.n}", records, valid, {"kind": "gold", "n": len(records), "n_pool": a.n_pool})


if __name__ == "__main__":
    main()
