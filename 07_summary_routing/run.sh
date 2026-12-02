#!/usr/bin/env bash
# 07_summary_routing · summary-conditioned routing: summarise -> route with last / full / summary -> compare.
source "$(dirname "$0")/../tools/common.sh"
for ds in $DATASETS; do
  step "1 · summarise test conversations · $ds"
  py summarize.py --config "$CONFIG" --dataset "$ds" --split test
  for mode in last full summary; do
    step "2 · route conversations · $ds · input = $mode"
    py route_conversations.py --config "$CONFIG" --dataset "$ds" --split test --mode "$mode"
  done
  step "3 · compare the three inputs · $ds"
  py analyze_summary.py --config "$CONFIG" --dataset "$ds"
done
