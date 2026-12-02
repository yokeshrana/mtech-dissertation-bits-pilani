#!/usr/bin/env bash
# 09_router_comparison · final comparison table: every router with test predictions, prompted LLM as reference.
source "$(dirname "$0")/../tools/common.sh"
for ds in $DATASETS; do
  specs=()
  for router in embedding llm_prompted slm_prompted slm_qlora; do       # table order = technique order
    for f in results/preds/${ds}__${router}__test__last*.npz; do
      [ -e "$f" ] || continue
      tag="$(basename "$f" .npz | sed -n 's/.*__test__last__//p')"
      [[ "$tag" == budget_* ]] && continue                              # label-budget runs: see 06 analysis
      specs+=("$router${tag:+:$tag}")
    done
  done
  [ ${#specs[@]} -gt 0 ] || { echo "no test predictions for $ds: run the router techniques (02_embedding_classifier … 06_distillation) first"; continue; }
  step "comparison · $ds · ${specs[*]}"
  py compare.py --config "$CONFIG" --dataset "$ds" --specs "${specs[@]}" --ref llm_prompted
done
