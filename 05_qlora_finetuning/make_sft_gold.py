#!/usr/bin/env python
"""05_qlora_finetuning · Step 1: build QLoRA training data from N human (gold) labels.

  python 05_qlora_finetuning/make_sft_gold.py --dataset banking77 --n 500

Takes N random examples of train.jsonl with their gold agent, plus 200 validation examples to monitor training,
and writes data/sft/<dataset>/gold_N/{train,valid}.jsonl + info.json.
"""
import argparse
import random
from pathlib import Path

from routing.data import load_jsonl
from routing.prompts import sft_record
from routing.sft import validation_records, write_sft


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=100, help="number of gold labels (label budget)")
    ap.add_argument("--n-valid", type=int, default=200)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    d = f"{a.data}/{a.dataset}"
    train, val = load_jsonl(f"{d}/train.jsonl"), load_jsonl(f"{d}/val.jsonl")
    rng = random.Random(a.seed)
    valid = validation_records(val, a.n_valid, rng)
    chosen = rng.sample(train, min(a.n, len(train)))
    records = [sft_record(e, e.label) for e in chosen]          # label = human (gold) label
    write_sft(Path(a.out) / a.dataset / f"gold_{a.n}", records, valid, {"kind": "gold", "n": len(records)})


if __name__ == "__main__":
    main()
