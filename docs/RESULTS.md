# Results

Interim results are available for the embedding classifier, prompted LLM, and prompted SLM on Banking77 and CLINC150.
The test predictions also support quality, calibration, resource, and paired-comparison metrics for these three routers.
QLoRA and the later experiments remain pending.

!!! info "Study status"
    The prompted LLM and prompted SLM results on this page come from the first prompt version (`descv1`): four short
    agent descriptions shared by both datasets and uncalibrated letter scores. Error analysis of these runs led to two
    changes, agent cards per dataset and contextual calibration of the small model's letter scores
    ([Methodology](METHODOLOGY.md#prompting-the-language-model-routers)); runs with the revised prompts are pending and
    will be reported next to these as the `descv1` baseline. QLoRA fine-tuning, distillation, summary routing,
    confidence cascade, and the final router comparison are pending.

## Inference latency

Each router has its own column. In each cell, average latency per utterance appears first, followed by total inference
time. Durations under one second use milliseconds.

<div class="results-comparison" markdown>

| Dataset | Split | Embedding<br>classifier | Prompted<br>LLM | Prompted<br>SLM |
|---|---|---:|---:|---:|
| Banking77 | Validation | <span class="results-average">3.772 ms</span><span class="results-total">3.86 s</span> | <span class="results-average">767.238 ms</span><span class="results-total">769 s</span> | <span class="results-average">132 ms</span><span class="results-total">133.24 s</span> |
| Banking77 | Test | <span class="results-average">3.549 ms</span><span class="results-total">10.94 s</span> | <span class="results-average">912.762 ms</span><span class="results-total">2,811.59 s</span> | <span class="results-average">147 ms</span><span class="results-total">454.80 s</span> |
| CLINC150 | Validation | <span class="results-average">3.788 ms</span><span class="results-total">2.28 s</span> | <span class="results-average">581.269 ms</span><span class="results-total">348.81 s</span> | <span class="results-average">82 ms</span><span class="results-total">49.21 s</span> |
| CLINC150 | Test | <span class="results-average">3.654 ms</span><span class="results-total">3.29 s</span> | <span class="results-average">567.608 ms</span><span class="results-total">510.92 s</span> | <span class="results-average">84 ms</span><span class="results-total">75.84 s</span> |
</div>

The Banking77 prompted-LLM validation run was initially uncached. Its Banking77 test progress timer reported 4,219 s,
while the recorded inference duration was 2,811.59 s; the table uses the recorded inference duration.

## Test-set comparison

On the current test predictions, accuracy for the embedding classifier, prompted LLM, and prompted SLM is 95.3%, 77.9%,
and 71.9% on Banking77, and 96.8%, 82.9%, and 44.7% on CLINC150, respectively. These are interim results; QLoRA
predictions are not yet available.

Two patterns in the errors of the first prompt version:

- **Prompted LLM:** the least accurate intents are mostly those listed as arguable in the
  [intent mapping](INTENT_MAPPING.md): on Banking77 `get_physical_card` (0% correct), `contactless_not_working`,
  `virtual_card_not_working`, `declined_card_payment` and `card_swallowed`; on CLINC150 `transactions` (17%), which the
  short `payments` description ("pending or failed transactions") pointed to the wrong agent.
- **Prompted SLM on CLINC150:** 681 of 900 test queries were routed to `payments` (option "A"), against 210 true
  `payments` queries. The low accuracy, and macro-F1 above accuracy, come from this letter bias.

??? note "Additional quality and resource metrics"

    Accuracy intervals are bootstrap 95% confidence intervals. ECE is unavailable for the one-hot prompted-LLM outputs.
    The memory column shows peak model memory / peak process RSS in MB. Cost is a token-price proxy per 1,000 queries
    based on the placeholder prices in the configuration, not billed cloud spend.

    | Dataset | Router | Accuracy (95% CI) | Macro-F1 | ECE | P95 latency (ms) | Cost proxy (USD / 1k) | Model / RSS (MB) |
    |---|---|---:|---:|---:|---:|---:|---:|
    | Banking77 | Embedding classifier | 95.29% [94.5, 96.0] | 94.98% | 0.0198 | 4.491 | $0.000138 | — / 761 |
    | Banking77 | Prompted LLM | 77.92% [76.4, 79.4] | 76.95% | n/a | 1,694 | $0.2596 | 5,020 / 3,163 |
    | Banking77 | Prompted SLM | 71.92% [70.3, 73.5] | 70.78% | 0.1325 | 439 | $0.02303 | 1,791 / 1,430 |
    | CLINC150 | Embedding classifier | 96.78% [95.6, 97.9] | 94.49% | 0.0170 | 4.548 | $0.0001193 | — / 747 |
    | CLINC150 | Prompted LLM | 82.89% [80.4, 85.3] | 82.25% | n/a | 579.5 | $0.2329 | 4,935 / 4,846 |
    | CLINC150 | Prompted SLM | 44.67% [41.4, 47.9] | 55.97% | 0.3708 | 91.79 | $0.02250 | 1,746 / 1,428 |

??? note "Paired test comparison against the prompted LLM"

    Accuracy differences are in percentage points. Confidence intervals use 10,000 paired bootstrap resamples;
    p-values are exact McNemar tests adjusted with Holm correction across the available comparisons for each dataset.

    | Dataset | Router | Accuracy difference (95% CI, pp) | Adjusted p |
    |---|---|---:|---:|
    | Banking77 | Embedding classifier | +17.37 [+15.9, +18.9] | 7.37e-113 |
    | Banking77 | Prompted SLM | -6.01 [-7.8, -4.2] | 7.77e-11 |
    | CLINC150 | Embedding classifier | +13.89 [+11.3, +16.6] | 1.37e-24 |
    | CLINC150 | Prompted SLM | -38.22 [-42.1, -34.4] | 1.76e-67 |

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
    - **Prompted LLM:** validation downloaded 9 model files in 4 min 21 s; initialization and few-shot setup were not separately timed. Test model load was 3.34 s and setup was under 10 ms.
    - **Prompted SLM:** model load was not separately timed; few-shot setup was under 10 ms for validation and test.

    **CLINC150**

    - **Embedding:** validation model load 3.51 s and fit 700 ms; test model load 3.01 s with the saved classifier (no fit).
    - **Prompted LLM:** validation model load was 3.02 s and test model load was 2.57 s; setup was under 10 ms for both.
    - **Prompted SLM:** model load was not separately timed; few-shot setup was under 10 ms for validation and test.

    The prompted LLM and SLM use few-shot examples and are not fine-tuned. In these runs the SLM runner did not time model
    loading; every language-model run now records it.

??? note "Timing definitions"

    - **Model load (`model_load_time_s`):** Time to initialize or load the encoder or language model; includes a model download on a cache miss.
    - **Fit/setup (`fit_time_s`):** Embedding training time, or few-shot setup for prompted LLM/SLM; this is not language-model weight training. `null` when reusing a fitted embedding classifier.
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
