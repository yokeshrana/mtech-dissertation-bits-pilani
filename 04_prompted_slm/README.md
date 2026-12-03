# Prompted small language model

An off-the-shelf small open-weight model (`Qwen2.5-1.5B-Instruct`, 4-bit) is shown the dataset's agent card and **3 examples
per agent**, and answers with one letter (A = payments, B = disputes, C = account access, D = general help). The scores
of the four letters give a probability for each agent.

**Contextual calibration** (Zhao et al. [13]) reduces a model's preference for particular answer letters independent of
the query. The router scores three content-free inputs (`N/A`, `[MASK]`, empty) with the same examples, averages their
letter probabilities into a prior, and divides every answer by it. Switch it off with `calibrate: false` under
`routers.slm_prompted` in the config. The prior is saved in the prediction JSON (`letter_prior`).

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
Keep this model's Hugging Face cache inside this module:

```bash
export HF_HOME="$PWD/04_prompted_slm/models/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
python 04_prompted_slm/run.py --dataset banking77 --split test
bash 04_prompted_slm/run.sh
```

The cache is excluded from Git.

## Output

`results/preds/<dataset>__slm_prompted__<split>__last.npz` (+ `.json`).

## Latest measurements

| Dataset | Split | n | Accuracy | Average inference / utterance | Total inference |
|---|---|---:|---:|---:|---:|
| Banking77 | Validation | 1,003 | 64.01% | 0.271 s | 272.29 s |
| Banking77 | Test | 3,080 | 60.94% | 0.237 s | 731.54 s |
| CLINC150 | Validation | 600 | 80.50% | 0.100 s | 60.16 s |
| CLINC150 | Test | 900 | 79.67% | 0.103 s | 92.58 s |

The four inference stages took about 19 minutes in total on the machine used for these measurements; runtime depends on
hardware. Inference excludes model loading, few-shot selection, contextual calibration, and the untimed warm-up query.
See [Results](../docs/RESULTS.md) for the comparison with the other routers.
