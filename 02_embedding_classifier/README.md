# Embedding classifier (classic ML baseline)

The traditional intent-classification approach. A **frozen** pretrained sentence encoder (`all-MiniLM-L6-v2`) turns each
message into a vector; a **logistic-regression** classifier maps it to one of the four agents. Cheapest and fastest router,
and stage 1 of `08_confidence_cascade`.

Objective 2 · Paper: Sentence-BERT [11]

## Files

| File | What it does |
|---|---|
| `embedding_router.py` | `SentenceEncoder` (frozen), `EmbeddingRouter` (logistic regression) |
| `run.py` | trains the classifier on `train.jsonl`, routes `--split`, saves predictions |
| `run.sh` | both datasets, validation + test |

## Data

| Step | Reads |
|---|---|
| training | `data/processed/<dataset>/train.jsonl` (gold labels) |
| inference | `data/processed/<dataset>/val.jsonl`, `test.jsonl` |

## Training and inference

Run every command from the repository root (after `pip install -e .`). The encoder is never trained. Only the classifier (C = 10) is fitted, in seconds, at the start of each run,
so training and inference are one command. The encoder runs on the
Apple-silicon GPU (MPS) when available, otherwise on the CPU:

```bash
python 02_embedding_classifier/run.py --dataset banking77 --split val
python 02_embedding_classifier/run.py --dataset banking77 --split test
bash 02_embedding_classifier/run.sh                    # both datasets, val + test
```

## Output

`results/preds/<dataset>__embedding__<split>__last.npz` (+ `.json`): probabilities, latency, tokens, memory per query.
