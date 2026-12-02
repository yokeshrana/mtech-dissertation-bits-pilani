#!/usr/bin/env bash
# distillation · distillation: teacher labels -> student training data -> QLoRA training -> student inference.
#   N_POOL=3000   training questions labelled by the teacher
source "$(dirname "$0")/../tools/common.sh"
N_POOL="${N_POOL:-3000}"
for ds in $DATASETS; do
  step "1 · teacher (prompted LLM) labels $N_POOL training questions · $ds"
  py label_with_teacher.py --config "$CONFIG" --dataset "$ds" --n-pool "$N_POOL"
  step "2 · student training data from teacher labels · $ds"
  py make_sft_distill.py --dataset "$ds" --n-pool "$N_POOL"
  step "3 · QLoRA training of the student · $ds"
  py train.py "data/sft/$ds/distill_$N_POOL" "adapters/${ds}_distill_$N_POOL"
  for split in val test; do
    step "4 · student inference · $ds · $split"
    py run_student.py --config "$CONFIG" --dataset "$ds" --split "$split" \
      --adapter "adapters/${ds}_distill_$N_POOL" --tag "distill_$N_POOL"
  done
done
