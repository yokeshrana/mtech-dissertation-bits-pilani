#!/usr/bin/env python
"""07_summary_routing · Step 1: summarise each conversation (everything before the latest customer message).

  python 07_summary_routing/summarize.py --dataset banking77 --split test

Writes conv_<split>_summ.jsonl. The summary covers everything BEFORE the latest user
message; per-example summariser tokens/latency are stored in `extra` so the analysis can
report router-only cost and router+summariser cost.
"""
import argparse
import time

import yaml

from routing.data import load_jsonl, save_jsonl

SYSTEM = (
    "You summarize customer-support conversations for a routing system. In at most 40 words, "
    "state what the customer is trying to do or what problem they have, and anything still "
    "unresolved. Output only the summary."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--data", default="data/processed")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    model = cfg["models"]["summarizer"]
    from routing.backends import MLXBackend

    backend = MLXBackend(model)

    d = f"{a.data}/{a.dataset}"
    convs = load_jsonl(f"{d}/conv_{a.split}.jsonl")
    for i, ex in enumerate(convs):
        hist = "\n".join(f"{t.role.capitalize()}: {t.text}" for t in ex.history)
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Conversation so far:\n{hist}"}]
        t0 = time.perf_counter()
        res = backend.generate(msgs, max_tokens=80)
        ex.summary = res.text.strip()
        ex.extra.update(summary_in_tok=res.prompt_tokens, summary_out_tok=res.completion_tokens,
                        summary_latency_s=time.perf_counter() - t0)
        if i % 50 == 0:
            print(f"{i}/{len(convs)}", flush=True)
    out = f"{d}/conv_{a.split}_summ.jsonl"
    save_jsonl(convs, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
