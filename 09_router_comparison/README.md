# Router comparison and statistics

The main results table: every router on the test set, with paired significance tests against the prompted LLM.
Answers Objective 2 directly and, with the `gold_N` and `distill_M` rows, Objective 3.

## Files

| File | What it does |
|---|---|
| `compare.py` | builds the table from saved predictions |
| `run.sh` | finds every router with test predictions (in technique order) and runs `compare.py` |

## Data

Saved test predictions from `02_embedding_classifier`, `04_prompted_slm`, `05_qlora_finetuning`, `06_distillation`, `03_prompted_llm`.

## Run

Run every command from the repository root (after `pip install -e .`). No training.

```bash
bash 09_router_comparison/run.sh
python 09_router_comparison/compare.py --dataset banking77 --ref llm_prompted \
  --specs embedding llm_prompted slm_prompted slm_qlora:gold_500 slm_qlora:distill_3000
```

## Output

`results/tables/compare_<dataset>_test_last.md` and `.csv`:

| Column | Meaning |
|---|---|
| `accuracy`, `acc_ci95` | share routed correctly, bootstrap 95% interval |
| `macro_f1` | mean F1 over the four agents |
| `ece` | calibration error (`nan` for the LLM) |
| `mean_ms`, `p95_ms` | latency per query |
| `mean_in_tok`, `cost_per_1k_usd` | tokens and cost per 1,000 queries |
| `model_mem_mb`, `process_rss_mb` | memory: MLX peak, process peak RSS |
| `diff_vs_ref`, `diff_ci95`, `mcnemar_p`, `p_holm` | accuracy difference vs the LLM and its significance |
| `latency_wilcoxon_p` | significance of the latency difference |
