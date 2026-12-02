# Results

!!! info "Experiments in progress"
    Full experimental runs are under way. Results are added here once they are complete.

## Planned results

| Section | Source table | Answers |
|---|---|---|
| Router comparison (both datasets) | `compare_<dataset>_test_last` | RQ1: accuracy, macro-F1, latency, memory, cost, significance vs. the LLM |
| Distillation and label scarcity | compare table with `gold_N` and `distill_M` rows | RQ2: does a distilled small model match its teacher? |
| Summary vs full history | `summary_<dataset>_<router>` and `_tests` | RQ3: accuracy, input tokens, latency by conversation kind |
| Calibration | `calibration_<dataset>` and reliability figures | RQ4: ECE before and after temperature scaling |
| Cascade | `cascade_<dataset>`, `_stats.json`, sweep figure | RQ4: cost and latency savings, stage fractions, non-inferiority |

Definitions of every column and test are in [Methodology](METHODOLOGY.md#how-to-read-the-compare-table);
limitations are in [threats to validity](METHODOLOGY.md#threats-to-validity).

## Runtime timings

Each run prints phase durations and stores them in the prediction JSON sidecar. The measured fields are:

| Field | Meaning |
|---|---|
| `model_load_time_s` | Time to initialize/load the encoder or language model; includes a model download on a cache miss. |
| `fit_time_s` | Embedding training time (encoding the training set and fitting logistic regression); for prompted LLM, few-shot example selection only, not weight training. `null` when reusing a fitted embedding classifier. |
| `inference_time_s` | Elapsed time measured around `router.route`; excludes data loading and saving predictions. |
| `avg_inference_time_per_utterance_s` | Mean of the individual per-input latency measurements; for single-utterance inputs, this is the average latency per utterance. |

### Measurements

#### Inference by split

| Router | Dataset / split | Inference total | Average per utterance |
|---|---|---|---|
| Embedding | Banking77 / validation | 3.86s | 0.003772s |
| Embedding | Banking77 / test (saved classifier) | 10.94s | 0.003549s |
| Embedding | CLINC150 / validation | 2.28s | 0.003788s |
| Embedding | CLINC150 / test (saved classifier) | 3.29s | 0.003654s |
| Prompted LLM | Banking77 / validation (initial uncached run) | 769s (progress: 12m49s) | 0.767238s |
| Prompted LLM | Banking77 / test | 2,811.59s (progress: 4,219s) | 0.912762s |
| Prompted LLM | CLINC150 / validation | 348.81s | 0.581269s |
| Prompted LLM | CLINC150 / test | 510.92s | 0.567608s |

#### Model load and training

| Router | Dataset / split | Model load | Training / setup |
|---|---|---|---|
| Embedding | Banking77 / validation | 3.73s | 2.19s |
| Embedding | Banking77 / test (saved classifier) | 4.63s | Not run |
| Embedding | CLINC150 / validation | 3.51s | 0.70s |
| Embedding | CLINC150 / test (saved classifier) | 3.01s | Not run |
| Prompted LLM | Banking77 / validation (initial uncached run) | 4m21s to fetch 9 model files; initialization not separately timed | Not separately timed |
| Prompted LLM | Banking77 / test | 3.34s | <0.01s |
| Prompted LLM | CLINC150 / validation | 3.02s | <0.01s |
| Prompted LLM | CLINC150 / test | 2.57s | <0.01s |

The Banking77 test progress bar elapsed time (4,219s) differs from its `inference_time_s` metadata (2,811.59s); both values are retained as recorded.
Embedding classifier training took 2.19s for Banking77 and 0.70s for CLINC150, 2.89s total across both datasets. The prompted LLM is not trained; its setup time is few-shot example selection.

### Checkpoint and resume

The shared runner flushes each completed prediction to a `*.checkpoint.jsonl` file beside its output. Rerunning the same
command resumes at the first incomplete input; retained complete checkpoints also prevent completed inference stages
from running again. The router is still initialized and any setup or fitting happens before the checkpoint is read.
Checkpoints are matched against the ordered training and inference data and router settings. A mismatch stops with an
error instead of mixing results; remove the checkpoint file to start that run fresh.

## Implementation status

| Component | Code | Run on real models |
|---|---|---|
| `01_data_preparation` (Banking77, CLINC150) | done | yes |
| `02_embedding_classifier` | done | full run completed |
| `03_prompted_llm` | done | full run completed |
| `04_prompted_slm` | done | not yet |
| `05_qlora_finetuning` (QLoRA training + inference) | done | not yet |
| `06_distillation` | done | not yet |
| `07_summary_routing` | done | not yet |
| `08_confidence_cascade` | done | not yet |
| `09_router_comparison` | done | not yet |
