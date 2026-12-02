# Distillation (the LLM teaches the small model)

The prompted LLM (**teacher**) labels training questions; the small model (**student**) is trained with the same QLoRA
configuration as `05_qlora_finetuning`, but on the teacher's labels instead of human labels. Question: does the student match
its teacher, and how does it compare with a student trained on the same number of human labels?

For every label budget N (50, 100, 250, 500, 1,000, 3,000) the gold student `gold_N` (05) and the distilled student
`distill_N` (06) are trained on the **same N questions**; only the labels differ. The embedding classifier trained on
those N gold labels (`embedding:budget_N`, 02) gives the classic-ML point of the same curve.

This is **hard-label** distillation: the student learns the teacher's chosen agent, not its probabilities.

Objective 3 · Papers: Hinton et al. [6], Distilling step-by-step [7], QLoRA [8]

```mermaid
flowchart LR
    P["train.jsonl<br/>(gold labels not used)"] --> T["1 · teacher labels"] --> S["2 · training data per N"] --> Q["3 · QLoRA training"] --> R["4 · student inference"] --> A["5 · label-budget analysis"]
```

## Files

| File | Step | What it does |
|---|---|---|
| `label_with_teacher.py` | 1 | the prompted LLM routes the labelling pool (first 3,000 training questions) |
| `make_sft_distill.py` | 2 | teacher answers for the N questions of a budget → student training data; records `teacher_agreement_with_gold` |
| `train.py` | 3 | QLoRA training (shared fixed configuration) |
| `run_student.py` | 4 | inference with the student adapter |
| `analyze_budget.py` | 5 | gold vs distilled vs embedding vs teacher for every N: table, paired tests, figure |
| `run.sh` | all | steps 1–5 for both datasets |

## Data

| Step | Reads | Writes |
|---|---|---|
| 1 | first 3,000 questions of `train.jsonl` | `results/preds/<dataset>__llm_prompted__train__last.npz` |
| 2 | teacher labels + `val.jsonl` (200, gold, to monitor training) | `data/sft/<dataset>/distill_N/` |
| 3 | `data/sft/<dataset>/distill_N/` | `adapters/<dataset>_distill_N/` |
| 4 | `val.jsonl`, `test.jsonl` + the adapter | `results/preds/<dataset>__slm_qlora__<split>__last__distill_N.npz` |
| 5 | test predictions of `gold_N`, `distill_N`, `budget_N`, the teacher; `info.json` | `results/tables/distill_<dataset>.md`, `results/figures/distill_curve_<dataset>.png` |

## Training

Run every command from the repository root (after `pip install -e .`).

```bash
python 06_distillation/label_with_teacher.py --dataset banking77 --n-pool 3000     # ≈ 30 min
python 06_distillation/make_sft_distill.py   --dataset banking77 --n 500           # prints teacher_agreement_with_gold
python 06_distillation/train.py data/sft/banking77/distill_500 adapters/banking77_distill_500
```

## Inference and analysis

```bash
python 06_distillation/run_student.py --dataset banking77 --split test \
  --adapter adapters/banking77_distill_500 --tag distill_500
python 06_distillation/analyze_budget.py --dataset banking77      # after 02, 05 and 06 runs for the budgets
```

## Everything

```bash
bash 06_distillation/run.sh
BUDGETS="100 1000" DATASETS=banking77 bash 06_distillation/run.sh
```

The table reports, per N: accuracy of the gold student, distilled student, embedding classifier and teacher; the
teacher's agreement with gold on those N questions; distilled − gold and distilled − teacher with bootstrap 95%
intervals and exact McNemar p-values (Holm-adjusted).
