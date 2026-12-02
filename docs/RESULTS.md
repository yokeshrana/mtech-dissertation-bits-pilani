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

## Implementation status

| Component | Code | Run on real models |
|---|---|---|
| `01_data_preparation` (Banking77, CLINC150) | done | yes |
| `02_embedding_classifier` | done | 200-example check only; full run pending |
| `04_prompted_slm`, `03_prompted_llm` | done | 200-example check only; full run pending |
| `05_qlora_finetuning` (QLoRA training + inference) | done | not yet |
| `06_distillation` | done | not yet |
| `07_summary_routing` | done | not yet |
| `08_confidence_cascade` | done | not yet |
| `09_router_comparison` | done | not yet |
