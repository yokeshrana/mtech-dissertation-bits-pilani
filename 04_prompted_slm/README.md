# Prompted small language model

An off-the-shelf small open-weight model (`Qwen2.5-1.5B-Instruct`, 4-bit) is shown the dataset's agent card and **3 examples
per agent**, and answers with one letter (A = payments, B = disputes, C = account access, D = general help). The scores
of the four letters give a probability for each agent.

**Contextual calibration** (Zhao et al. [13]): a small model prefers some letters whatever the question; the first
prompt version answered "A" for 76% of CLINC150 test queries. The router therefore scores three content-free inputs
(`N/A`, `[MASK]`, empty) with the same examples, averages their letter probabilities into a prior, and divides every
answer by it. Switch it off with `calibrate: false` under `routers.slm_prompted` in the config. The prior is saved in
the prediction JSON (`letter_prior`).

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

`results/preds/<dataset>__slm_prompted__<split>__last.npz` (+ `.json`). First-prompt-version results are kept as
`slm_prompted:descv1`.

## Model cache

Models are cached in the shared `models/huggingface/` folder at the repository root (excluded from Git).
