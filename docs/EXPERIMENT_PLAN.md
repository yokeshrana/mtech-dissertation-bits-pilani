# Experiment plan

The outline's phases, broken down into experiments.

## Design & Development (08 Nov – 10 Jan)

| When | Work | Command / output |
|---|---|---|
| This week | Install, run tests, `prepare_data.py`, sanity-check the intent→agent mapping with your supervisor | `data/processed/*/stats.json` |
| Early Dec | Embedding, prompted-LLM, prompted-SLM routers on val + test | `02`, `03`, `04` run scripts → `results/preds/` |
| **Mid-semester report** | Literature review, design (this repo), first benchmark table (3 routers), dataset stats, mapping appendix | `09_router_comparison` |
| Mid Dec | QLoRA: gold-label runs n ∈ {50, 100, 250, 500, 1000}, one fixed config | `05_qlora_finetuning` |
| Late Dec | Distillation: teacher-label train pool, student on teacher labels; compare to gold runs at equal label budgets | `06_distillation` |
| Early Jan | Summarise conversations, run last/full/summary routing | `07_summary_routing` |

## Testing (11 – 25 Jan)

- Final benchmarking of all four routers on both datasets, memory measured per router in its own process.
- Calibration study (`08_confidence_cascade/calibration.py`): ECE before/after temperature scaling; reliability diagrams.
- Cascade (`08_confidence_cascade/run_cascade.py`): thresholds tuned on validation only, evaluated on test; report cost and latency savings, stage fractions, McNemar vs always-LLM, bootstrap CI and non-inferiority at δ = 1 pt.
- Statistics: Holm-corrected pairwise McNemar tests, paired bootstrap CIs (built into every analysis).

## Writing (parallel; 26 Jan – 07 Feb for review and submission)

Chapters: Introduction → Literature review (refs [1]–[12] in the outline) → Method → Experimental setup → Results (4 RQs: router comparison, distillation, summary routing, cascade) → Threats to validity → Conclusion.

## Threats to validity to write up

- Synthetic, templated conversations; intent→agent mapping is a design choice; a single QLoRA configuration and a single seed (add 3 seeds for QLoRA if time allows, and report variance).
- Latency/memory are measured on one MacBook and are not production numbers.
- Cost uses a token-price proxy, not billing data.
