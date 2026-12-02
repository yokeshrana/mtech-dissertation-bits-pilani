# Results

!!! info "Experiments in progress"
    Module-level results are added as runs complete. Prompted SLM inference is complete; downstream fine-tuning,
    distillation, routing, and comparison experiments remain in progress.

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

Each run prints phase durations and stores them in the prediction JSON sidecar. Durations below one second are shown in
milliseconds; longer durations use seconds or minutes. The measured fields are:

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
| Embedding | Banking77 / validation | 3.86 s | 3.772 ms |
| Embedding | Banking77 / test (saved classifier) | 10.94 s | 3.549 ms |
| Embedding | CLINC150 / validation | 2.28 s | 3.788 ms |
| Embedding | CLINC150 / test (saved classifier) | 3.29 s | 3.654 ms |
| Prompted LLM | Banking77 / validation (initial uncached run) | 769 s (progress: 12 min 49 s) | 767.238 ms |
| Prompted LLM | Banking77 / test | 2,811.59 s (progress: 4,219 s) | 912.762 ms |
| Prompted LLM | CLINC150 / validation | 348.81 s | 581.269 ms |
| Prompted LLM | CLINC150 / test | 510.92 s | 567.608 ms |

#### Prompted SLM inference by dataset

##### Banking77

| Split | Inference total | Average per utterance |
|---|---|---|
| Validation | 133.24 s | 132 ms |
| Test | 454.80 s | 147 ms |

##### CLINC150

| Split | Inference total | Average per utterance |
|---|---|---|
| Validation | 49.21 s | 82 ms |
| Test | 75.84 s | 84 ms |

#### Model load and training

| Router | Dataset / split | Model load | Training / setup |
|---|---|---|---|
| Embedding | Banking77 / validation | 3.73 s | 2.19 s |
| Embedding | Banking77 / test (saved classifier) | 4.63 s | Not run |
| Embedding | CLINC150 / validation | 3.51 s | 700 ms |
| Embedding | CLINC150 / test (saved classifier) | 3.01 s | Not run |
| Prompted LLM | Banking77 / validation (initial uncached run) | 4 min 21 s to fetch 9 model files; initialization not separately timed | Not separately timed |
| Prompted LLM | Banking77 / test | 3.34 s | <10 ms |
| Prompted LLM | CLINC150 / validation | 3.02 s | <10 ms |
| Prompted LLM | CLINC150 / test | 2.57 s | <10 ms |
| Prompted SLM | Banking77 / validation | Not separately timed | <10 ms (few-shot setup) |
| Prompted SLM | Banking77 / test | Not separately timed | <10 ms (few-shot setup) |
| Prompted SLM | CLINC150 / validation | Not separately timed | <10 ms (few-shot setup) |
| Prompted SLM | CLINC150 / test | Not separately timed | <10 ms (few-shot setup) |

The Banking77 test progress bar elapsed time (4,219 s) differs from its `inference_time_s` metadata (2,811.59 s); both values are retained as recorded.
Embedding classifier training took 2.19 s for Banking77 and 700 ms for CLINC150, 2.89 s total across both datasets. The prompted LLM and SLM are not trained; their setup time is few-shot example selection. The SLM runner does not separately time model loading.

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
| `04_prompted_slm` | done | full run completed |
| `05_qlora_finetuning` (QLoRA training + inference) | done | not yet |
| `06_distillation` | done | not yet |
| `07_summary_routing` | done | not yet |
| `08_confidence_cascade` | done | not yet |
| `09_router_comparison` | done | not yet |
