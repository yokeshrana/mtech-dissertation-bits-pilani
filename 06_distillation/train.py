#!/usr/bin/env python
"""distillation · Step 3: QLoRA training of the small model (single fixed configuration, shared with 05_qlora_finetuning and distillation).

  python 06_distillation/train.py data/sft/banking77/distill_3000 adapters/banking77_distill_3000

Trains LoRA adapters on a frozen 4-bit Qwen2.5-1.5B with MLX (Apple silicon). The settings are in
src/routing/qlora.py (QLORA_ARGS) so that every student is trained identically.
"""
from routing.qlora import main

if __name__ == "__main__":
    main()
