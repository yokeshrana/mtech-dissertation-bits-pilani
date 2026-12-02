# Changelog

## 0.5.0 — 03 Dec 2026

- **Agent cards:** prompted routers see a description of each agent written per dataset from the intent mapping
  (`AGENT_CARDS` in `schema.py`), instead of four short descriptions shared by both datasets. First-version results
  are kept as the `descv1` baseline. Run checkpoints now include a hash of the system prompt.
- **Contextual calibration** of the prompted small model's letter scores (`calibrate: true`), removing its bias towards
  option "A"; the letter prior is saved in each run's metadata. Letters are checked to be distinct single tokens.
- **QLoRA training length** is fixed in epochs (3, at least 100 steps) instead of 600 steps for every budget; each
  adapter records its settings in `training.json`.
- **Label budgets:** N ∈ {50, 100, 250, 500, 1000, 3000}. Gold and distilled students use the same N questions
  (`routing.sft.budget_subset`); distillation runs every budget; the embedding classifier is also trained at each N
  (`--budget`). New `06_distillation/analyze_budget.py`: label-budget table, paired tests and figure.
- **Cascade:** thresholds are tuned against the best single stage on validation (not always the LLM); test results are
  reported against that reference and against the LLM. Threshold grid starts at 0.26.
- **Measurement:** one untimed warm-up query per run; model load time recorded for every language-model run; one shared
  model cache `models/huggingface/` for all techniques.
- **Fixes:** `08_confidence_cascade/run.sh` with no QLoRA stage; stale docstrings; label-budget runs excluded from the
  final comparison table. Tests: 16.

## 0.4.0 — 02 Dec 2026

- **Restructured:** one top-level folder per technique, numbered in run order (`01_data_preparation` … `09_router_comparison`).
  Each folder holds all of that technique's code, a README (data source, training, inference, outputs) and `run.sh`.
  Code used by several techniques is in `src/routing/` (new: `runner.py`, `sft.py`, `qlora.py`, `report.py`, `tech.py`).
  The old `scripts/` folder and `techniques/` folder are gone; `run_all.sh` runs everything.
- **QLoRA training** is now `src/routing/qlora.py` (one fixed configuration, `QLORA_ARGS`), called by
  `05_qlora_finetuning/train.py` and `06_distillation/train.py`.
- **Removed:** offline / fake model backends, the Ollama backend, toy data, the TF-IDF stand-in encoder, sample (`--limit`)
  runs, the toy end-to-end tests and the unused dashboard export. Only real MLX inference and training remain.
- **Tests:** 12 unit tests of mapping, splits, conversations, prompts, metrics, statistics and the cascade rule.
- **Apple silicon:** language models and QLoRA stay on MLX (native 4-bit); the sentence encoder of
  `02_embedding_classifier` now runs on the GPU (MPS) when available.

## 0.3.0 — 02 Dec 2026

- **Added:** `techniques/`, one folder per technique (00 data → 08 comparison). Each has a README (what it is, where the data
  comes from, training and inference commands, outputs, source files) and a `run.sh`. `techniques/run_all.sh` runs them in order.
- **Added:** docs page "Code by technique"; a test that runs every technique script offline (20 tests).

## 0.2.0 — 02 Dec 2026

- **Added:** `--backend offline` (no model) for `run_router.py` and `summarize.py`, and `scripts/smoke_pipeline.sh`, which runs the
  whole pipeline on toy data in about 10 seconds: four routers, gold and distillation SFT data, summaries, last/full/summary
  routing, and the compare, calibration, cascade and summary analyses. This verifies the plumbing of every stage that previously
  ran only on synthetic unit-test inputs. QLoRA training itself still needs MLX on a Mac.
- **Added:** `latency_wilcoxon_p` (paired Wilcoxon signed-rank test on per-query latency vs the reference) in the compare table.
- **Changed:** the compare table reports memory as two separate columns, `model_mem_mb` (MLX peak) and `process_rss_mb`
  (process peak RSS), instead of one mixed `peak_mem_mb` column.
- **Fix:** the default cascade stage `slm_qlora` had no tag, so `analyze.py cascade` could not find any QLoRA predictions
  (runs are always saved with a tag such as `gold_500`). The config now names `slm_qlora:distill_3000`; change it to the adapter
  you choose.
- **Fix:** `--input conv --mode summary` now reads `conv_<split>_summ.jsonl` by default (it used to fail unless `--conv-file` was given).
- **Fix:** prediction files are named with an explicit `.npz`/`.json` suffix, so tags containing dots no longer break loading.
- **Tests:** 19 (offline backend, end-to-end smoke pipeline).

## 0.1.1 — 30 Nov 2026

- **Fix:** `stratified_split` returned Banking77 train and validation sets sorted by intent, so `--limit N` runs covered only
  the alphabetically first intents (this made validation numbers unrepresentative, and would have skewed `--split train --limit`
  for distillation). Both lists are now shuffled; a unit test checks it. **Action:** replace `src/routing/data.py`, re-run
  `prepare_data.py`, delete old Banking77 predictions and re-run.
- **Docs:** full documentation set (getting started, pipeline, CLI reference, architecture, methodology, troubleshooting) and a
  browsable site (`mkdocs serve`).
- **Added:** `scripts/gen_mapping_doc.py` generates `docs/INTENT_MAPPING.md` from the code.

## 0.1.0 — 30 Nov 2026

- Initial code: data pipeline, four routers, QLoRA/distillation tooling, summary-conditioned routing, calibration, cascade,
  statistics, 15 unit tests.
