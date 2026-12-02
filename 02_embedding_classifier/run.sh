#!/usr/bin/env bash
# 02_embedding_classifier · embedding router: classifier training + inference happen in one run (seconds).
# Then the same classifier trained on each label budget (BUDGETS) for the label-budget curve of 06_distillation.
source "$(dirname "$0")/../tools/common.sh"
for ds in $DATASETS; do
  step "embedding router · $ds · fit and validation"
  py run.py --config "$CONFIG" --dataset "$ds" --split val
  step "embedding router · $ds · saved model and test"
  py run.py --config "$CONFIG" --dataset "$ds" --split test --load-model
  for N in $BUDGETS; do
    step "embedding router · $ds · label budget $N · test"
    py run.py --config "$CONFIG" --dataset "$ds" --split test --budget "$N" --n-pool "$N_POOL"
  done
done
