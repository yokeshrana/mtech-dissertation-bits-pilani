# Results

Interim results are available for the embedding classifier, prompted LLM, and prompted SLM on Banking77 and CLINC150.
The test predictions also support quality, calibration, resource, and paired-comparison metrics for these three routers.
QLoRA and the later experiments remain pending.

!!! info "Study status"
    Prompted LLM and SLM inference are complete. QLoRA fine-tuning, distillation, summary routing, confidence cascade, and
    the final comparison including QLoRA remain pending.

## Inference latency

Each router has its own column. In each cell, average latency per utterance appears first, followed by total inference
time. Durations under one second use milliseconds.

<div class="results-comparison" markdown>

| Dataset | Split | Embedding<br>classifier | Prompted<br>LLM | Prompted<br>SLM |
|---|---|---:|---:|---:|
| Banking77 | Validation | <span class="results-average">3.772 ms</span><span class="results-total">3.86 s</span> | <span class="results-average">837.1 ms</span><span class="results-total">840.05 s</span> | <span class="results-average">270.6 ms</span><span class="results-total">272.29 s</span> |
| Banking77 | Test | <span class="results-average">3.549 ms</span><span class="results-total">10.94 s</span> | <span class="results-average">842.6 ms</span><span class="results-total">2,596.25 s</span> | <span class="results-average">236.7 ms</span><span class="results-total">731.54 s</span> |
| CLINC150 | Validation | <span class="results-average">3.788 ms</span><span class="results-total">2.28 s</span> | <span class="results-average">679.9 ms</span><span class="results-total">408.15 s</span> | <span class="results-average">100.0 ms</span><span class="results-total">60.16 s</span> |
| CLINC150 | Test | <span class="results-average">3.654 ms</span><span class="results-total">3.29 s</span> | <span class="results-average">677.8 ms</span><span class="results-total">610.33 s</span> | <span class="results-average">102.5 ms</span><span class="results-total">92.58 s</span> |
</div>

Embedding timings are from its saved run; the prompted LLM and SLM timings are from their latest runs. Inference time
excludes model loading, few-shot setup, and the untimed warm-up query.

## Test-set comparison

On the latest test predictions, accuracy for the embedding classifier, prompted LLM, and prompted SLM is 95.3%, 86.1%,
and 60.9% on Banking77, and 96.8%, 95.0%, and 79.7% on CLINC150, respectively. QLoRA predictions are not yet available.

The embedding classifier remains the most accurate on both datasets. The prompted LLM is 9.19 percentage points below
the embedding classifier on Banking77 and 1.78 points below it on CLINC150. The prompted SLM is faster on average than
the prompted LLM, but has lower test accuracy on both datasets.

??? note "Additional quality and resource metrics"

    Accuracy intervals are bootstrap 95% confidence intervals. ECE is unavailable for the one-hot prompted-LLM outputs.
    The memory column shows peak model memory / peak process RSS in MB. Cost is a token-price proxy per 1,000 queries
    based on the placeholder prices in the configuration, not billed cloud spend.

    | Dataset | Router | Accuracy (95% CI) | Macro-F1 | ECE | P95 latency (ms) | Cost proxy (USD / 1k) | Model / RSS (MB) |
    |---|---|---:|---:|---:|---:|---:|---:|
    | Banking77 | Embedding classifier | 95.29% [94.5, 96.0] | 94.98% | 0.0198 | 4.491 | $0.000138 | — / 761 |
    | Banking77 | Prompted LLM | 86.10% [84.8, 87.3] | 85.73% | n/a | 895.7 | $0.3253 | 5,030 / 3,222 |
    | Banking77 | Prompted SLM | 60.94% [59.3, 62.7] | 57.88% | 0.1740 | 865.9 | $0.03398 | 1,948 / 1,417 |
    | CLINC150 | Embedding classifier | 96.78% [95.6, 97.9] | 94.49% | 0.0170 | 4.548 | $0.0001193 | — / 747 |
    | CLINC150 | Prompted LLM | 95.00% [93.6, 96.3] | 93.73% | n/a | 694.6 | $0.2522 | 4,964 / 3,440 |
    | CLINC150 | Prompted SLM | 79.67% [77.0, 82.2] | 80.51% | 0.0541 | 113.0 | $0.02570 | 1,799 / 1,426 |

??? note "Paired test comparison against the prompted LLM"

    Accuracy differences are in percentage points. Confidence intervals use 10,000 paired bootstrap resamples;
    p-values are exact McNemar tests adjusted with Holm correction across the two comparisons for each dataset.

    | Dataset | Router | Accuracy difference (95% CI, pp) | Adjusted p |
    |---|---|---:|---:|
    | Banking77 | Embedding classifier | +9.19 [+7.9, +10.5] | 4.778e-45 |
    | Banking77 | Prompted SLM | -25.16 [-27.2, -23.1] | 3.368e-114 |
    | CLINC150 | Embedding classifier | +1.78 [+0.2, +3.4] | 0.04405 |
    | CLINC150 | Prompted SLM | -15.33 [-18.2, -12.4] | 1.042e-25 |

## Planned analyses

??? note "Research questions and upcoming results"

    - **Router comparison (RQ1):** the final comparison will add QLoRA results to the current three-router test results.
    - **Distillation and label scarcity (RQ2):** for each label budget N, `distill_<dataset>` compares the gold student, the distilled student (same N questions, teacher labels), the embedding classifier and the teacher.
    - **Summary vs. full history (RQ3):** `summary_<dataset>_<router>` and `_tests` compare accuracy, input tokens, and latency.
    - **Calibration and cascade (RQ4):** `calibration_<dataset>`, `cascade_<dataset>`, and figures evaluate reliability, cost, and latency against the best single router.

    Metric definitions, statistical tests, and validity limitations are described in [Methodology](METHODOLOGY.md).

## Measurement details

??? note "Model loading and setup timings"

    **Banking77**

    - **Embedding:** validation model load 3.73 s and fit 2.19 s; test model load 4.63 s with the saved classifier (no fit).
    - **Prompted LLM:** model load was 2.06 s for validation and 2.77 s for test; few-shot setup was under 1 ms for both.
    - **Prompted SLM:** model load was 4.77 s for validation and 2.14 s for test; few-shot setup was 0.62 s and 0.33 s, respectively.

    **CLINC150**

    - **Embedding:** validation model load 3.51 s and fit 700 ms; test model load 3.01 s with the saved classifier (no fit).
    - **Prompted LLM:** validation model load was 2.75 s and test model load was 2.49 s; few-shot setup was under 1 ms for both.
    - **Prompted SLM:** model load was 2.47 s for validation and 1.96 s for test; few-shot setup was 0.25 s for both.

    The prompted LLM and SLM use few-shot examples and are not fine-tuned. Model loading and few-shot setup are recorded
    separately from inference.

??? note "Timing definitions"

    - **Model load (`model_load_time_s`):** Time to initialize or load the encoder or language model; includes a model download on a cache miss.
    - **Fit/setup (`fit_time_s`):** Embedding training time, or few-shot selection and contextual-calibration setup for prompted routers; this is not language-model weight training. `null` when reusing a fitted embedding classifier.
    - **Inference (`inference_time_s`):** Elapsed time measured around `router.route`; excludes data loading and saving predictions.
    - **Average (`avg_inference_time_per_utterance_s`):** Mean of individual per-input latency measurements.

??? note "Checkpoint and resume"

    The shared runner flushes each completed prediction to a `*.checkpoint.jsonl` file beside its output. Rerunning the
    same command resumes at the first incomplete input; retained complete checkpoints also prevent completed inference
    stages from running again. The router is still initialized and any setup or fitting happens before the checkpoint is
    read. Checkpoints are matched against the ordered training and inference data, router settings and a hash of the system prompt. A mismatch stops
    with an error instead of mixing results; remove the checkpoint file to start that run fresh.

??? note "Implementation status"

    Code is implemented for `01_data_preparation` through `09_router_comparison`.

    **Real-model runs complete:** data preparation, embedding classifier, prompted LLM, and prompted SLM.

    **Pending:** QLoRA fine-tuning, distillation, summary routing, confidence cascade, and final router comparison.
