#!/usr/bin/env bash
# 03_prompted_llm · prompted LLM (reference router): inference only.
source "$(dirname "$0")/../tools/common.sh"
for ds in $DATASETS; do for split in val test; do
  step "prompted LLM · $ds · $split"
  py run.py --config "$CONFIG" --dataset "$ds" --split "$split"
done; done
