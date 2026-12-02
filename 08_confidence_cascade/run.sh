#!/usr/bin/env bash
# 08_confidence_cascade · calibration + cascade, from saved predictions of 02_embedding_classifier, 04_prompted_slm, 05_qlora_finetuning or distillation, and 03_prompted_llm.
#   STAGES="embedding slm_qlora:distill_3000 llm_prompted"   cascade stages (default: cascade.stages in the config)
source "$(dirname "$0")/../tools/common.sh"
if [ -z "${STAGES:-}" ]; then
  STAGES="$(python -c "import yaml; print(' '.join(yaml.safe_load(open('$CONFIG'))['cascade']['stages']))")"
fi
QLORA_STAGE="$(echo "$STAGES" | tr ' ' '\n' | grep '^slm_qlora')"
for ds in $DATASETS; do
  step "1 · calibration (temperature fitted on validation) · $ds"
  py calibration.py --config "$CONFIG" --dataset "$ds" --specs embedding slm_prompted "$QLORA_STAGE"
  step "2 · cascade $STAGES · $ds"
  py run_cascade.py --config "$CONFIG" --dataset "$ds" --stages $STAGES
done
