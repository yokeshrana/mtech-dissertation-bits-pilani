# QLoRA fine-tuning on gold labels

The same small model as `04_prompted_slm`, fine-tuned with **QLoRA** (frozen 4-bit model + small trainable LoRA adapters)
on **N human-labelled examples**, for N = 50, 100, 250, 500, 1,000 and 3,000. These are the "scarce labels" baselines
that `06_distillation` is compared with: for each N, `06_distillation` trains on the **same N questions** labelled by
the teacher instead of humans (`routing.sft.budget_subset`).

Objectives 2 and 3 · Papers: QLoRA [8], LoRA [9]

## Files

| File | Step | What it does |
|---|---|---|
| `make_sft_gold.py` | 1 | takes the N questions of the label budget with gold labels, writes chat-format training data |
| `train.py` | 2 | QLoRA training (calls the shared fixed configuration in `src/routing/qlora.py`) |
| `run.py` | 3 | inference with the trained adapter |
| `run.sh` | all | steps 1–3 for every budget and dataset |

## Data

| Step | Reads | Writes |
|---|---|---|
| 1 | `train.jsonl` (N of the first 3,000 questions, gold labels), `val.jsonl` (200, to monitor training) | `data/sft/<dataset>/gold_N/` |
| 2 | `data/sft/<dataset>/gold_N/` | `adapters/<dataset>_gold_N/` (+ `training.json`) |
| 3 | `val.jsonl`, `test.jsonl` + the adapter | `results/preds/<dataset>__slm_qlora__<split>__last__gold_N.npz` |

## Training

One fixed configuration for every run: 4-bit base, LoRA on 16 layers, learning rate 1e-4, batch size 4, prompt
masked, seed 42, and **3 epochs** (at least 100 steps). Training length is set in passes over the data, not in steps,
so a 50-example and a 3,000-example student see their data equally often: steps = max(100, ⌈3 × N / 4⌉), e.g. 100 for
N = 50, 750 for N = 1,000 and 2,250 for N = 3,000. The settings used are written to `adapters/<name>/training.json`.

Run every command from the repository root (after `pip install -e .`).

```bash
python 05_qlora_finetuning/make_sft_gold.py --dataset banking77 --n 500
python 05_qlora_finetuning/train.py data/sft/banking77/gold_500 adapters/banking77_gold_500
```

## Inference

```bash
python 05_qlora_finetuning/run.py --dataset banking77 --split test \
  --adapter adapters/banking77_gold_500 --tag gold_500
```

## Everything

```bash
bash 05_qlora_finetuning/run.sh                                         # 6 budgets × 2 datasets
BUDGETS="100 500" DATASETS=banking77 bash 05_qlora_finetuning/run.sh    # a subset
```
