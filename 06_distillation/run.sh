#!/usr/bin/env bash
# 06_distillation · teacher labels the pool -> for each budget N: student training data (same questions as gold_N)
# -> QLoRA training -> student inference; then the label-budget analysis (needs 02 and 05 runs for the same budgets).
#   BUDGETS="50 100 250 500 1000 3000"   budgets (default: same as 05_qlora_finetuning)
#   N_POOL=3000                          training questions labelled by the teacher
source "$(dirname "$0")/../tools/common.sh"
for ds in $DATASETS; do
  step "1 · teacher (prompted LLM) labels $N_POOL training questions · $ds"
  py label_with_teacher.py --config "$CONFIG" --dataset "$ds" --n-pool "$N_POOL"
  for N in $BUDGETS; do
    step "2 · student training data from teacher labels · $ds · distill_$N"
    py make_sft_distill.py --dataset "$ds" --n "$N" --n-pool "$N_POOL"
    step "3 · QLoRA training of the student · $ds · distill_$N"
    py train.py "data/sft/$ds/distill_$N" "adapters/${ds}_distill_$N"
    for split in val test; do
      step "4 · student inference · $ds · distill_$N · $split"
      py run_student.py --config "$CONFIG" --dataset "$ds" --split "$split" \
        --adapter "adapters/${ds}_distill_$N" --tag "distill_$N"
    done
  done
  step "5 · label-budget analysis (gold vs distilled vs embedding) · $ds"
  py analyze_budget.py --config "$CONFIG" --dataset "$ds" --budgets $BUDGETS
done
