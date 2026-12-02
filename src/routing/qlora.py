"""Shared QLoRA training: ONE fixed configuration for every student (outline scope), used by 05_qlora_finetuning and
06_distillation.

  python -m routing.qlora data/sft/banking77/gold_500 adapters/banking77_gold_500

4-bit quantized base model + LoRA adapters, trained with MLX on Apple silicon. Training length is set in EPOCHS (passes
over the training data), not in optimizer steps, so a 50-example and a 3,000-example student see their data the same
number of times; MIN_ITERS keeps the smallest budgets from stopping after a handful of updates. The number of steps is
iters = max(MIN_ITERS, ceil(EPOCHS * n_train / batch_size)) and is written to <adapter>/training.json.
Report these settings in the dissertation and never change them between runs. Flag names follow recent mlx-lm
releases; if one is rejected, check `python -m mlx_lm lora --help` and update QLORA_ARGS here (once, for all runs).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"   # 4-bit base => QLoRA
EPOCHS = 3
MIN_ITERS = 100
QLORA_ARGS = {
    "batch-size": 4,
    "num-layers": 16,
    "learning-rate": 1e-4,
    "seed": 42,
}


def n_records(sft_dir: str) -> int:
    with (Path(sft_dir) / "train.jsonl").open() as f:
        return sum(1 for line in f if line.strip())


def schedule(n_train: int) -> dict[str, int]:
    """Optimizer steps for `n_train` examples under the fixed epoch budget."""
    iters = max(MIN_ITERS, math.ceil(EPOCHS * n_train / QLORA_ARGS["batch-size"]))
    return {"iters": iters, "steps-per-eval": max(1, iters // 5), "save-every": iters}


def command(sft_dir: str, adapter_dir: str, model: str = DEFAULT_MODEL) -> list[str]:
    cmd = [sys.executable, "-m", "mlx_lm", "lora", "--model", model, "--train", "--data", sft_dir,
           "--adapter-path", adapter_dir, "--mask-prompt"]
    for k, v in {**QLORA_ARGS, **schedule(n_records(sft_dir))}.items():
        cmd += [f"--{k}", str(v)]
    return cmd


def train(sft_dir: str, adapter_dir: str, model: str = DEFAULT_MODEL) -> None:
    from .cache import configure_model_cache

    configure_model_cache()
    cmd = command(sft_dir, adapter_dir, model)
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    n = n_records(sft_dir)
    info = {"model": model, "sft_dir": sft_dir, "n_train": n, "epochs": EPOCHS, "min_iters": MIN_ITERS,
            **QLORA_ARGS, **schedule(n)}
    (Path(adapter_dir) / "training.json").write_text(json.dumps(info, indent=2))


def main():
    ap = argparse.ArgumentParser(description="QLoRA training with the single fixed configuration")
    ap.add_argument("sft_dir", help="folder with train.jsonl and valid.jsonl (from make_sft_*.py)")
    ap.add_argument("adapter_dir", help="where the trained adapter is written")
    ap.add_argument("--model", default=os.environ.get("MODEL", DEFAULT_MODEL))
    a = ap.parse_args()
    train(a.sft_dir, a.adapter_dir, a.model)


if __name__ == "__main__":
    main()
