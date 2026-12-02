# Methodology

What is measured, how routers are compared, and how each experiment is designed.

## Research questions and experiments

| # | Outline objective | Question | Experiment |
|---|---|---|---|
| RQ1 | Build and benchmark four routers | How do the embedding classifier (classic ML baseline), prompted LLM, prompted small model and QLoRA small model compare on accuracy, latency, memory and cost per 1,000 queries? | `02`/`03`/`04`/`05` run scripts on test; `09_router_comparison` |
| RQ2 | Distill the LLM into a small model | Can a small model trained on LLM labels match the LLM, especially when gold labels are scarce? | the same N questions labelled by humans (`gold_N`) or by the teacher (`distill_N`), N ∈ {50, 100, 250, 500, 1000, 3000}, plus the embedding classifier at N; `06_distillation/analyze_budget.py` |
| RQ3 | Summary vs full history | Does routing from summary + latest message match full history with fewer tokens and lower latency? | `07_summary_routing` (summarize → route_conversations ×3 → analyze_summary) |
| RQ4 | Confidence cascade | Can an embedding → small model → LLM cascade cut cost/latency with no significant accuracy loss? Are the confidences calibrated? | `08_confidence_cascade` (calibration, run_cascade) |

(Objective 1, the literature review, is written work.)

## Data

Banking77 (train 10,003 → 9,000 train + 1,003 validation split by us, stratified by intent; test 3,080) and
CLINC150 "plus" (banking + credit-card domains; train 3,000, validation 600, test 900). Intents are mapped to four
agents ([INTENT_MAPPING.md](INTENT_MAPPING.md)). Splits are seeded (`seed` in config), so they are reproducible.
`val` is used only for fitting temperature, tuning cascade thresholds and monitoring QLoRA training;
`test` is used only for final reporting.

## Metrics

| Metric | Definition | Notes |
|---|---|---|
| Accuracy | fraction of queries routed to the labelled agent | primary metric |
| Macro-F1 | unweighted mean of per-agent F1 | exposes weak agents; classes are imbalanced (e.g. CLINC150 disputes ≈ 3%) |
| ECE | expected calibration error, 15 equal-width confidence bins on top-label confidence (Guo et al., 2017) | not defined for the JSON-decoded LLM (one-hot outputs); shown as `nan` |
| NLL | mean negative log-likelihood of the true agent | used to fit temperature |
| Latency | seconds per query, one query at a time, around the routing call | excludes model loading and one untimed warm-up query; a single machine; reported as mean, p50, p95, p99 |
| Input / output tokens | tokens the model actually processes/generates | includes few-shot examples for prompted routers |
| Memory | two columns: `model_mem_mb` (MLX peak, language models only) and `process_rss_mb` (process peak RSS, all routers) | compare across router types with `process_rss_mb` only ([troubleshooting](TROUBLESHOOTING.md#the-memory-column-is-not-comparable-across-routers)) |
| Cost per 1,000 queries | mean of `(input_tokens × price_in + output_tokens × price_out)/1e6` × 1000 | **proxy** using per-token prices of comparable hosted models (`cost` in config). Local inference is free, so cite real prices of comparable hosted models |

Implemented in `src/routing/metrics.py`; tables built by `09_router_comparison/compare.py` and the other technique analyses.

## Prompting the language-model routers

- **Agent cards.** The system prompt describes what each agent handles, written per dataset from the intent mapping
  (`AGENT_CARDS` in `src/routing/schema.py`, shown in [INTENT_MAPPING.md](INTENT_MAPPING.md)). A production router
  is given the same information. The first prompt version used four short descriptions shared by both datasets;
  its results are kept with the tag `descv1` (e.g. `llm_prompted:descv1`). Most of its LLM errors fell on the
  arguable intents of the mapping, so the `descv1` → agent-card difference measures how much of the LLM's gap to the
  trained routers came from not knowing the grouping.
- **Letter scoring and contextual calibration.** The small model answers with one letter (A–D) and the four letter
  probabilities are its confidences. A small model prefers some letters whatever the question (the first prompt
  version answered "A" for 76% of CLINC150 test queries). The prompted SLM therefore uses **contextual calibration**
  (Zhao et al., 2021): the letter probabilities for three content-free inputs (`N/A`, `[MASK]`, empty), with the same
  few-shot examples, estimate that prior, and every answer's probabilities are divided by it and renormalised. The
  prior is stored in each run's metadata (`letter_prior`). QLoRA students are not calibrated this way: fine-tuning
  removes the letter prior.
- **Run signatures.** Each run's checkpoint is tied to a hash of the system prompt (`prompt_digest`), so a changed
  prompt never resumes an earlier run.

## Statistical tests

All tests are paired: every router predicts the same test queries.

| Test | Use | Detail |
|---|---|---|
| Exact McNemar | is router A's accuracy different from B's? | two-sided exact binomial test on the queries where exactly one router is right |
| Paired bootstrap CI | size of the accuracy difference | 10,000 resamples of queries, percentile 95% interval; also gives each router's own accuracy CI |
| Holm correction | several comparisons against one reference in one table | reported as `p_holm`; use it, not the raw `mcnemar_p`, when claiming significance |
| Wilcoxon signed-rank | paired latency differences | `latency_wilcoxon_p` column of the compare table |

Interpretation: a result is "significant" if `p_holm` < 0.05. With n = 200 the intervals are wide; use the full
test sets for any claim.

## How to read the `compare` table

| Column | Meaning |
|---|---|
| `router` | spec (`router` or `router:tag`) |
| `n` | queries evaluated |
| `accuracy`, `acc_ci95` | accuracy and its bootstrap 95% interval |
| `macro_f1`, `ece` | defined above |
| `mean_ms`, `p95_ms` | latency |
| `mean_in_tok` | average input tokens per query |
| `cost_per_1k_usd` | cost proxy per 1,000 queries |
| `model_mem_mb`, `process_rss_mb` | memory, two measures (see above) |
| `latency_wilcoxon_p` | Wilcoxon signed-rank p-value for paired per-query latency against the reference |
| `parse_fail` | JSON outputs that could not be parsed (counted as `general_help`) |
| `diff_vs_ref`, `diff_ci95` | accuracy of this router minus the `--ref` router, with bootstrap CI |
| `mcnemar_p`, `p_holm` | raw and Holm-adjusted p-values against the reference |

## RQ2: distillation design

- **Teacher:** `llm_prompted` (7B, agent card, 5 shots per agent, JSON). It labels a pool of the first 3,000
  training questions (`--split train`; training files are shuffled at preparation).
- **Label budgets:** N ∈ {50, 100, 250, 500, 1000, 3000}. For each N the **same N questions** are taken from the pool
  (`routing.sft.budget_subset`: a fixed shuffle, so budgets are nested, N = 100 contains N = 50).
- **Gold student** `gold_N`: QLoRA on those N questions with human labels.
- **Distilled student** `distill_N`: QLoRA on the same N questions with the teacher's labels. Gold and distilled
  students differ only in who labelled the questions.
- **Classic-ML reference** `embedding:budget_N`: the embedding classifier trained on the same N gold labels.
- **Training length:** one QLoRA configuration with a fixed number of **epochs** (3, at least 100 steps), not a fixed
  number of steps, so every budget sees its data equally often (`src/routing/qlora.py`; `training.json` per adapter).
- **Reported** (`analyze_budget.py`, table `distill_<dataset>` and figure `distill_curve_<dataset>`): per N, test
  accuracy of the gold student, distilled student, embedding classifier and teacher; the teacher's agreement with gold
  on those N questions; distilled − gold and distilled − teacher with bootstrap CIs and exact McNemar, Holm-adjusted.
- **Caveat to state:** the teacher's few-shot examples (20 in total) are drawn from the gold training set regardless of N,
  so the teacher is not strictly "label-free". The distilled student itself sees none of the pool's gold labels.

## RQ3: summary-conditioned routing design

- Three inputs per conversation: `last` (latest message only), `full` (all turns), `summary` (LLM summary of earlier turns + latest message).
- Router: `llm_prompted`. The QLoRA student is trained only on single-message prompts, so it is not evaluated on conversations.
- Accuracy is reported overall and by conversation kind. Expected pattern, to be **tested not assumed**:
  `last` fails on `elliptical`; `full` may suffer on `shift`; `summary` should help `elliptical` and reduce tokens.
- Efficiency is reported two ways: router only, and router + summariser (the summariser's tokens, latency and cost are added).
- **Caveat:** each summary is produced once from the full history before the latest message. A deployed system would update the
  summary incrementally each turn, so the "router + summariser" overhead here is an upper bound on per-turn cost.

## RQ4: calibration and cascade design

<figure class="diagram" markdown>
![Confidence cascade](assets/diagrams/cascade.svg)
</figure>

1. **Calibration.** Temperature scaling (Guo et al., 2017) is fitted on **validation** predictions by minimising NLL, then applied to test.
   ECE and NLL are reported before and after. One-hot (JSON) outputs are not calibrated.
2. **Cascade.** Stages: embedding → small model (QLoRA) → LLM. A query stops at the first stage whose calibrated top-label
   confidence is ≥ that stage's threshold; the LLM always answers if reached.
3. **Cost and latency of a query** = sum over every stage it visited (a failed early attempt is still paid for).
4. **Threshold tuning on validation only.** Grid 0.26 to 1.00 in steps of 0.02 (plus "never accept") for both thresholds;
   choose the cheapest combination whose validation accuracy is within δ (default 1 point) of the **reference**: the
   stage that is most accurate on its own on validation. The reference is usually expected to be the LLM, but it is
   whichever stage is best: when a cheap stage beats the LLM, a cascade judged against the LLM would trivially stop at
   stage 1. If no combination qualifies, the most accurate one is used and the output reports `feasible=False`.
5. **Test evaluation** of the tuned cascade: accuracy, cost and latency savings vs. the reference and vs. always-LLM,
   fraction of queries answered at each stage, McNemar and bootstrap CI of the accuracy difference against both, and
   **non-inferiority** to the reference (`non_inferior_to_reference_at_delta` is true when the CI's lower bound is above −δ).
   A threshold sweep (accuracy vs. cost) is saved as CSV and a figure.
- The cascade is **simulated from saved predictions**: all stages' predictions are computed independently for every query, then the stopping rule is applied.
  This is exact for accuracy; latency and cost are exact sums of the separately measured stage values.

## Threats to validity

- **Mapping:** the four-agent grouping is a design choice; arguable intents are listed in [INTENT_MAPPING.md](INTENT_MAPPING.md). Prompted routers know it only through the agent card, trained routers learn it from labels; the `descv1` comparison shows how much this matters.
- **Four-way routing is easier than 77-way intent classification**; absolute accuracies are not comparable with intent-detection papers.
- **Synthetic, templated conversations**: no natural dialogue phenomena. Complement with MultiWOZ or SGD if time allows.
- **Single QLoRA configuration, single seed** (per the outline's scope): no variance estimate over training randomness. The final adapter is used (no early stopping on validation loss).
- **Prompt length confound:** prompted routers carry few-shot examples (450 to 730 tokens), fine-tuned ones do not (~120); some cost and latency differences come from that, not from model size.
- **Hardware:** latency and memory come from one MacBook, one query at a time (no batching, no concurrency); not production numbers.
- **Cost** is a token-price proxy using assumed prices.
- **CLINC150 disputes** has one intent and ≈ 30 test queries.

## Reproducibility checklist

Every reported number meets these conditions:

- [ ] Using the latest `data.py` (version ≥ 0.1.1) and data re-prepared (`prepare_data.py`).
- [ ] All reported runs cover the full validation **and** test sets.
- [ ] One QLoRA configuration (`EPOCHS`, `MIN_ITERS`, `QLORA_ARGS` in `src/routing/qlora.py` unchanged), recorded in each adapter's `training.json`.
- [ ] Token prices in `config.yaml` taken from cited sources.
- [ ] One memory measure chosen and stated.
- [ ] Same machine, plugged in, no heavy background apps during timing runs.
- [ ] `pip freeze > results/environment.txt`; model identifiers, `seed`, code version recorded.
- [ ] Commands used are saved (this repo's [PIPELINE.md](PIPELINE.md) lists them).

## References

The twelve references of the dissertation outline are the starting point; those implemented directly are
Guo et al. 2017 (calibration, temperature scaling), Zhao et al. 2021 (contextual calibration of prompted models), Hinton et al. 2014 and Hsieh et al. 2023 (distillation),
Dettmers et al. 2023 and Hu et al. 2022 (QLoRA, LoRA), Reimers & Gurevych 2019 (sentence embeddings), and the
cascade/routing papers (FrugalGPT, RouteLLM, AutoMix, Hybrid LLM, EcoAssistant) for the cascade design.
