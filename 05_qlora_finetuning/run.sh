#!/usr/bin/env bash
# 05_qlora_finetuning · QLoRA small model on N gold labels: build data -> train -> inference, for each budget N.
#   BUDGETS="50 100 250 500 1000 3000"   label budgets (default: all six; the same list is used by 02 and 06)
#   N_POOL=3000                          labelling pool shared with 06_distillation
source "$(dirname "$0")/../tools/common.sh"
for ds in $DATASETS; do for N in $BUDGETS; do
  step "1 · training data · $ds · gold_$N";   py make_sft_gold.py --dataset "$ds" --n "$N" --n-pool "$N_POOL"
  step "2 · QLoRA training · $ds · gold_$N"
  py train.py "data/sft/$ds/gold_$N" "adapters/${ds}_gold_$N"
  for split in val test; do
    step "3 · inference · $ds · gold_$N · $split"
    py run.py --config "$CONFIG" --dataset "$ds" --split "$split" \
      --adapter "adapters/${ds}_gold_$N" --tag "gold_$N"
  done
done; done
