# Prompted LLM (reference router)

The common production approach: a larger open-weight LLM (`Qwen2.5-7B-Instruct`, 4-bit) is shown the dataset's **agent card**
(what each of the four agents handles) and **5 examples per agent**, and answers in JSON, e.g. `{"agent": "disputes"}`. It is the reference every router is compared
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
On first use, the model downloads to the shared cache `models/huggingface/` at the repository root (used by every
technique, excluded from Git).

```bash
python 03_prompted_llm/run.py --dataset banking77 --split test
bash 03_prompted_llm/run.sh                # about 1 hour on a MacBook for both datasets
```

Measured inference durations with the first prompt version (`descv1`): Banking77 validation 12m49s; Banking77 test
2,811.59s in the timing metadata (progress bar: 4,219s); CLINC150 validation 348.81s; CLINC150 test 510.92s. See [Results](../docs/RESULTS.md#measurement-details)
for model-load and setup times.
One untimed warm-up query runs first. Each run also prints and records `model_load_time_s`, `fit_time_s`, `inference_time_s`, and
`avg_inference_time_per_utterance_s` in its prediction JSON sidecar.
The first includes model download on a cache miss; `fit_time_s` measures few-shot example selection, not model training.
If a run is interrupted, rerun the same command to resume from its `results/preds/*.checkpoint.jsonl` file.
Completed checkpoints are retained; remove the matching checkpoint file to force a fresh inference run.

## Agent card

The system prompt lists what each agent handles, written per dataset from the intent mapping (`AGENT_CARDS` in
`src/routing/schema.py`, shown in [INTENT_MAPPING.md](../docs/INTENT_MAPPING.md)). The first prompt version used four
short descriptions shared by both datasets; its predictions are kept as the baseline `llm_prompted:descv1`.

## Output

`results/preds/<dataset>__llm_prompted__<split>__last.npz` (+ `.json`). The JSON answer names one agent, so probabilities are
one-hot: no confidence score, ECE shows `nan`. Unparseable answers count as `general_help` (`parse_fail` column).
