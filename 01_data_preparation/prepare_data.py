#!/usr/bin/env python
"""01_data_preparation · Prepare the data.

Downloads Banking77 and CLINC150 from Hugging Face, maps every intent to one of the four agents, writes
train / val / test splits and the synthetic conversations used by 07_summary_routing.

  python 01_data_preparation/prepare_data.py            # both datasets in the config

Writes data/processed/<dataset>/{train,val,test}.jsonl, conv_{val,test}.jsonl and stats.json.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from dataset_prep import build_conversations, load_splits
from routing.data import save_jsonl
from routing.schema import AGENTS


def prepare(name: str, cfg: dict, out: Path) -> dict:
    splits = load_splits(name, cfg["val_frac"], cfg["seed"])
    d = out / name
    stats = {}
    for split, examples in splits.items():
        save_jsonl(examples, d / f"{split}.jsonl")
        per_agent = Counter(e.label for e in examples)
        stats[split] = {"n": len(examples), "agents": {AGENTS[k]: v for k, v in sorted(per_agent.items())}}
    cv = cfg["conversations"]
    for split in ("val", "test"):
        convs = build_conversations(splits[split], cv["mix"], cv["min_hist"], cv["max_hist"], cv["seed"])
        save_jsonl(convs, d / f"conv_{split}.jsonl")
        stats[f"conv_{split}"] = dict(Counter(c.kind for c in convs))
    (d / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for name in cfg["datasets"]:
        stats = prepare(name, cfg, Path(a.out))
        print(name, json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
