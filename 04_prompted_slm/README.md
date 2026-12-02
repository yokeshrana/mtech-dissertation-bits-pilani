# Prompted small language model

An off-the-shelf small open-weight model (`Qwen2.5-1.5B-Instruct`, 4-bit) is shown the four agents and **3 examples per
agent**, and answers with one letter (A = payments, B = disputes, C = account access, D = general help). The scores of
the four letters give a probability for each agent.

Objective 2

## Files

| File | What it does |
|---|---|
| `run.py` | builds the prompted router from the config and runs inference |
| `run.sh` | both datasets, validation + test |

Shared code it uses: `PromptedRouter` (`src/routing/routers.py`), prompts (`src/routing/prompts.py`), MLX backend
(`src/routing/backends.py`).

## Data

Few-shot examples from `train.jsonl`; inference on `val.jsonl`, `test.jsonl`.

## Training

None. (`05_qlora_finetuning` fine-tunes this same model.)

## Inference

Run every command from the repository root (after `pip install -e .`).

```bash
python 04_prompted_slm/run.py --dataset banking77 --split test
bash 04_prompted_slm/run.sh
```

## Output

`results/preds/<dataset>__slm_prompted__<split>__last.npz` (+ `.json`).

## Model cache

Model blobs in `04_prompted_slm/models/huggingface/` are tracked with Git LFS. Transient download files and Hugging
Face's Xet logs are excluded from Git.
