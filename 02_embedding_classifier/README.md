# Embedding classifier (classic ML baseline)

The traditional intent-classification approach. A **frozen** pretrained sentence encoder (`all-MiniLM-L6-v2`) turns each
message into a vector; a **logistic-regression** classifier maps it to one of the four agents. Cheapest and fastest router,
and stage 1 of `08_confidence_cascade`.

Objective 2 · Paper: Sentence-BERT [11]

## Files

| File | What it does |
|---|---|
| `embedding_router.py` | `SentenceEncoder` (frozen), `EmbeddingRouter` (logistic regression) |
| `run.py` | trains or loads the classifier, routes `--split`, saves the model and predictions |
| `inference.py` | loads a saved classifier and predicts an agent for one utterance |
| `run.sh` | fits once per dataset, runs validation and test, then the label-budget runs |

## Data

| Step | Reads |
|---|---|
| training | `data/processed/<dataset>/train.jsonl` (gold labels) |
| inference | `data/processed/<dataset>/val.jsonl`, `test.jsonl` |

## Training and inference

Run every command from the repository root (after `pip install -e .`). The encoder is never trained. Only the classifier
(C = 10) is fitted on `train.jsonl`. The encoder runs on the Apple-silicon GPU (MPS) when available, otherwise on the CPU.
`run.sh` fits once per dataset, saves the classifier, then reuses it for test inference:

```bash
bash 02_embedding_classifier/run.sh
```

To train and save one model while evaluating validation, then reuse it for test:

```bash
python 02_embedding_classifier/run.py --dataset banking77 --split val
python 02_embedding_classifier/run.py --dataset banking77 --split test --load-model
```

To route a new customer utterance with that saved model:

```bash
python 02_embedding_classifier/inference.py --dataset banking77 --text "My transfer has not arrived"
```

The command prints the selected agent and the probabilities for all four agents. By default, models are saved at
`02_embedding_classifier/models/<dataset>.joblib`; pass `--model-path` to use another location. These files use Joblib
serialization: only load model files created by this project or another trusted source.

Each split run prints model-load, classifier-fit, inference elapsed time, and average latency per utterance. The
prediction JSON sidecar records `model_load_time_s`, `fit_time_s`, `inference_time_s`, and
`avg_inference_time_per_utterance_s`. When `--load-model` is used, `fit_time_s` is `null` because the classifier is
not refitted.

## Label budgets

For the label-budget curve of `06_distillation`, the classifier is also trained on only N gold labels: the same N
questions as the QLoRA students `gold_N` and `distill_N` (`routing.sft.budget_subset`). These classifiers are not saved.

```bash
python 02_embedding_classifier/run.py --dataset banking77 --split test --budget 500     # tag budget_500
```

`run.sh` does this for every N in `BUDGETS` (default `50 100 250 500 1000 3000`).

If a run is interrupted, rerun the same command to resume from its `results/preds/*.checkpoint.jsonl` file.
Remove the matching checkpoint file to force a fresh inference run.

## Output

`02_embedding_classifier/models/<dataset>.joblib`: fitted logistic-regression classifier and metadata identifying its
encoder, dataset and agent-label order. The model files are stored with Git LFS.

`results/preds/<dataset>__embedding__<split>__last.npz` (+ `.json`): probabilities, latency, tokens, memory per query.
`results/preds/<dataset>__embedding__test__last__budget_N.npz`: the label-budget runs.
