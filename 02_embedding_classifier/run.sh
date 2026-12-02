#!/usr/bin/env bash
# 02_embedding_classifier · embedding router: classifier training + inference happen in one run (seconds).
source "$(dirname "$0")/../tools/common.sh"
for ds in $DATASETS; do for split in val test; do
  step "embedding router · $ds · $split"
  py run.py --config "$CONFIG" --dataset "$ds" --split "$split"
done; done
