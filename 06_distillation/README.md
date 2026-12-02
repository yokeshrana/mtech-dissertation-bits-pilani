# Distillation (the LLM teaches the small model)

The prompted LLM (**teacher**) labels training questions; the small model (**student**) is trained with the same QLoRA
configuration as `05_qlora_finetuning`, but on the teacher's labels instead of human labels. Question: does the student match
its teacher, and how many human labels would `05_qlora_finetuning` need to do as well?

This is **hard-label** distillation: the student learns the teacher's chosen agent, not its probabilities.

Objective 3 · Papers: Hinton et al. [6], Distilling step-by-step [7], QLoRA [8]

```mermaid
flowchart LR
    P["train.jsonl<br/>(gold labels not used)"] --> T["1 · teacher labels"] --> S["2 · training data"] --> Q["3 · QLoRA training"] --> R["4 · student inference"]
```

## Files

| File | Step | What it does |
|---|---|---|
| `label_with_teacher.py` | 1 | the prompted LLM routes the first 3,000 training questions |
| `make_sft_distill.py` | 2 | teacher answers → student training data; records `teacher_agreement_with_gold` |
| `train.py` | 3 | QLoRA training (shared fixed configuration) |
| `run_student.py` | 4 | inference with the student adapter |
| `run.sh` | all | steps 1–4 for both datasets |

## Data

| Step | Reads | Writes |
|---|---|---|
| 1 | first 3,000 questions of `train.jsonl` | `results/preds/<dataset>__llm_prompted__train__last.npz` |
| 2 | teacher labels + `val.jsonl` (200, gold, to monitor training) | `data/sft/<dataset>/distill_3000/` |
| 3 | `data/sft/<dataset>/distill_3000/` | `adapters/<dataset>_distill_3000/` |
| 4 | `val.jsonl`, `test.jsonl` + the adapter | `results/preds/<dataset>__slm_qlora__<split>__last__distill_3000.npz` |

## Training

Run every command from the repository root (after `pip install -e .`).

```bash
python 06_distillation/label_with_teacher.py --dataset banking77 --n-pool 3000     # ≈ 30 min
python 06_distillation/make_sft_distill.py   --dataset banking77 --n-pool 3000     # prints teacher_agreement_with_gold
python 06_distillation/train.py data/sft/banking77/distill_3000 adapters/banking77_distill_3000
```

## Inference

```bash
python 06_distillation/run_student.py --dataset banking77 --split test \
  --adapter adapters/banking77_distill_3000 --tag distill_3000
```

## Everything

```bash
bash 06_distillation/run.sh
N_POOL=1000 DATASETS=banking77 bash 06_distillation/run.sh
```

Report `teacher_agreement_with_gold` from `data/sft/<dataset>/distill_3000/info.json`.
