#!/usr/bin/env bash
# Run every technique in order. Same environment variables as the individual run.sh files.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
for t in 01_data_preparation 02_embedding_classifier 03_prompted_llm 04_prompted_slm 05_qlora_finetuning \
         06_distillation 07_summary_routing 08_confidence_cascade 09_router_comparison; do
  echo; echo "################ $t ################"
  bash "$HERE/$t/run.sh"
done
echo; echo "ALL TECHNIQUES DONE"
