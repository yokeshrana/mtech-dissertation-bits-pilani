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
Keep this model's Hugging Face cache inside this module:

```bash
export HF_HOME="$PWD/03_prompted_llm/models/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
python 03_prompted_llm/run.py --dataset banking77 --split test
bash 03_prompted_llm/run.sh
```

The cache is excluded from Git.

Latest measured results with the current agent cards:

| Dataset | Split | n | Accuracy | Average inference / utterance | Total inference |
|---|---|---:|---:|---:|---:|
| Banking77 | Validation | 1,003 | 84.45% | 0.837 s | 840.05 s |
| Banking77 | Test | 3,080 | 86.10% | 0.843 s | 2,596.25 s |
| CLINC150 | Validation | 600 | 97.83% | 0.680 s | 408.15 s |
| CLINC150 | Test | 900 | 95.00% | 0.678 s | 610.33 s |

The four inference stages took about 74 minutes in total on the machine used for these measurements; runtime depends on
hardware. See [Results](../docs/RESULTS.md#measurement-details) for model-load and setup timings. One untimed warm-up
query runs first. Each run also prints and records `model_load_time_s`, `fit_time_s`, `inference_time_s`, and
`avg_inference_time_per_utterance_s` in its prediction JSON sidecar.
The first includes model download on a cache miss; `fit_time_s` measures few-shot example selection, not model training.
If a run is interrupted, rerun the same command to resume from its `results/preds/*.checkpoint.jsonl` file.
Completed checkpoints are retained; remove the matching checkpoint file to force a fresh inference run.

## Agent card

The system prompt lists what each agent handles, written per dataset from the intent mapping (`AGENT_CARDS` in
`src/routing/schema.py`, shown in [INTENT_MAPPING.md](../docs/INTENT_MAPPING.md)).

## Output

`results/preds/<dataset>__llm_prompted__<split>__last.npz` (+ `.json`). The JSON answer names one agent, so probabilities are
one-hot: no confidence score, ECE shows `nan`. Unparseable answers count as `general_help` (`parse_fail` column).
