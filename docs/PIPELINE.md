# Pipeline: running the whole experiment

Run the technique folders in order from the repository root, in your activated environment. Each step below is one folder;
its `README.md` has the details. `bash run_all.sh` runs all of them. Timings are estimates for an Apple-silicon MacBook
(7B model ≈ 600 ms/query, 1.5B ≈ 70 ms/query, embedding ≈ 5 ms/query). QLoRA training time has not been measured yet:
note it on your first run.

Each module's `run.sh` mirrors its output to `logs/` inside that module and retains the ten most recent run logs. Logs
and module-local Hugging Face model caches are gitignored.

<figure class="diagram module-workflow" markdown>
![Inputs, processing, and outputs for techniques 01 through 09](assets/diagrams/pipeline.svg)
</figure>

## Step 1 · Data — `01_data_preparation`

```bash
bash 01_data_preparation/run.sh
```
Writes `data/processed/{banking77,clinc150}/`. Check `stats.json`: Banking77 9,000 / 1,003 / 3,080; CLINC150 3,000 / 600 / 900.
About 1 minute plus the first download. Re-run (and redo every later step) after any change to `mapping.py`.

## Step 2 · Baseline routers on validation and test — `02`, `03`, `04`

Validation predictions are needed later for calibration and cascade thresholds, so every run script does both splits.

```bash
bash 02_embedding_classifier/run.sh     # a few minutes
bash 03_prompted_llm/run.sh             # Banking77 test ≈ 31 min, val ≈ 10; CLINC150 test ≈ 9, val ≈ 6
bash 04_prompted_slm/run.sh             # a few minutes
bash 09_router_comparison/run.sh        # first comparison table (for the mid-semester report)
```
Writes `results/preds/<dataset>__<router>__<split>__last.npz` and `results/tables/compare_<dataset>_test_last.md`.

## Error analysis (do this before trusting any gap between routers)

Shows which dataset intents a router gets wrong. Replace the router name and dataset as needed
(reads one saved prediction file and the matching test data):

```bash
python - <<'EOF'
import numpy as np, collections
from routing.data import load_jsonl
from routing.schema import AGENTS
p = np.load("results/preds/banking77__llm_prompted__test__last.npz")
ex = load_jsonl("data/processed/banking77/test.jsonl")[: len(p["y"])]
pred, y = p["probs"].argmax(1), p["y"]
print("agents in sample:", collections.Counter(AGENTS[l] for l in y))
print("distinct intents:", len({e.intent for e in ex}))
bad = collections.Counter((e.intent, AGENTS[t], AGENTS[a]) for e, a, t in zip(ex, pred, y) if a != t)
for (intent, true, got), n in bad.most_common(15):
    print(n, intent, "true:", true, "-> predicted:", got)
EOF
```
If most errors are on intents flagged as ambiguous in [Intent mapping](INTENT_MAPPING.md),
part of the gap between prompted and trained routers comes from the mapping, not the model.

## Step 3 · QLoRA on gold labels — `05_qlora_finetuning`

```bash
bash 05_qlora_finetuning/run.sh                                        # budgets 50, 100, 250, 500, 1000, 3000
BUDGETS="100 500" DATASETS=banking77 bash 05_qlora_finetuning/run.sh   # a subset
```
For each budget N: build training data from the N questions of that budget → train an adapter for 3 epochs → inference
tagged `gold_N`. The QLoRA settings are fixed in `src/routing/qlora.py`. If `mlx_lm` rejects a flag, run
`python -m mlx_lm lora --help` and update `QLORA_ARGS` once.

## Step 4 · Distillation — `06_distillation`

```bash
bash 06_distillation/run.sh          # teacher labels 3,000 questions (≈ 30 min for Banking77), one student per budget
```
For each budget N the student is trained on the same N questions as `gold_N`, with the teacher's labels. The last step,
`analyze_budget.py`, puts gold students, distilled students, the embedding classifier at N (`embedding:budget_N`, from
`02_embedding_classifier/run.sh`) and the teacher in one table and figure. `teacher_agreement_with_gold` is in
`data/sft/<dataset>/distill_N/info.json`. Requires data prepared with version 0.1.1 or later (shuffled splits).

## Step 5 · Summary-conditioned routing — `07_summary_routing`

```bash
bash 07_summary_routing/run.sh       # summaries, then last / full / summary routing, then the comparison
```
Uses the prompted LLM. The QLoRA students are trained on single messages only, so they are not evaluated on conversations.

## Step 6 · Calibration and cascade — `08_confidence_cascade`

```bash
bash 08_confidence_cascade/run.sh
STAGES="embedding slm_qlora:gold_1000 llm_prompted" bash 08_confidence_cascade/run.sh   # another stage-2 model
```
No model runs: temperatures and thresholds are fitted on validation predictions and evaluated on test.

## Step 7 · Final comparison — `09_router_comparison`

```bash
bash 09_router_comparison/run.sh     # every router with test predictions, prompted LLM as reference
```

## Step 8 · Publish

```bash
python tools/publish_results.py      # fills docs/RESULTS.md from results/tables and results/figures
pip freeze > results/environment.txt
mkdocs build --strict
```
