#!/usr/bin/env python
"""05_qlora_finetuning · Step 2: QLoRA training of the small model (single fixed configuration, shared with 06_distillation).

  python 05_qlora_finetuning/train.py data/sft/banking77/gold_500 adapters/banking77_gold_500

Trains LoRA adapters on a frozen 4-bit Qwen2.5-1.5B with MLX (Apple silicon) for a fixed number of epochs. The settings
are in src/routing/qlora.py (EPOCHS, MIN_ITERS, QLORA_ARGS) so that every student is trained identically.
"""
from routing.qlora import main

if __name__ == "__main__":
    main()
