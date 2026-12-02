"""Shared QLoRA training: ONE fixed configuration for every student (outline scope), used by 05_qlora_finetuning and distillation.

  python -m routing.qlora data/sft/banking77/gold_500 adapters/banking77_gold_500

4-bit quantized base model + LoRA adapters, trained with MLX on Apple silicon. Report these settings in the
dissertation and never change them between runs. Flag names follow recent mlx-lm releases; if one is rejected,
check `python -m mlx_lm lora --help` and update QLORA_ARGS here (once, for all runs).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

DEFAULT_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"   # 4-bit base => QLoRA
QLORA_ARGS = {
    "iters": 600,
    "batch-size": 4,
    "num-layers": 16,
    "learning-rate": 1e-4,
    "steps-per-eval": 100,
    "save-every": 200,
    "seed": 42,
}


def command(sft_dir: str, adapter_dir: str, model: str = DEFAULT_MODEL) -> list[str]:
    cmd = [sys.executable, "-m", "mlx_lm", "lora", "--model", model, "--train", "--data", sft_dir,
           "--adapter-path", adapter_dir, "--mask-prompt"]
    for k, v in QLORA_ARGS.items():
        cmd += [f"--{k}", str(v)]
    return cmd


def train(sft_dir: str, adapter_dir: str, model: str = DEFAULT_MODEL) -> None:
    cmd = command(sft_dir, adapter_dir, model)
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description="QLoRA training with the single fixed configuration")
    ap.add_argument("sft_dir", help="folder with train.jsonl and valid.jsonl (from make_sft_*.py)")
    ap.add_argument("adapter_dir", help="where the trained adapter is written")
    ap.add_argument("--model", default=os.environ.get("MODEL", DEFAULT_MODEL))
    a = ap.parse_args()
    train(a.sft_dir, a.adapter_dir, a.model)


if __name__ == "__main__":
    main()
