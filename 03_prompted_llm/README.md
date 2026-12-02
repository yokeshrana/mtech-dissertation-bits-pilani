# Prompted LLM (reference router)

The common production approach: a larger open-weight LLM (`Qwen2.5-7B-Instruct`, 4-bit) is shown the four agents and
**5 examples per agent**, and answers in JSON, e.g. `{"agent": "disputes"}`. It is the reference every router is compared
with, the **teacher** in `06_distillation`, the router in `07_summary_routing`, and the last stage of `08_confidence_cascade`.

Objective 2

## Files

| File | What it does |
|---|---|
| `run.py` | builds the prompted LLM router and runs inference |
| `run.sh` | both datasets, validation + test |

## Data

Few-shot examples from `train.jsonl`; inference on `val.jsonl`, `test.jsonl`.

## Training

None.

## Inference

Run every command from the repository root (after `pip install -e .`).

```bash
python 03_prompted_llm/run.py --dataset banking77 --split test
bash 03_prompted_llm/run.sh                # about 1 hour on a MacBook for both datasets
```

Approximate times: Banking77 test 31 min, val 10 min; CLINC150 test 9 min, val 6 min.

## Output

`results/preds/<dataset>__llm_prompted__<split>__last.npz` (+ `.json`). The JSON answer names one agent, so probabilities are
one-hot: no confidence score, ECE shows `nan`. Unparseable answers count as `general_help` (`parse_fail` column).
