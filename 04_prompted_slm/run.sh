#!/usr/bin/env bash
# 04_prompted_slm · prompted small model: inference only.
source "$(dirname "$0")/../tools/common.sh"
for ds in $DATASETS; do for split in val test; do
  step "prompted SLM · $ds · $split"
  py run.py --config "$CONFIG" --dataset "$ds" --split "$split"
done; done
