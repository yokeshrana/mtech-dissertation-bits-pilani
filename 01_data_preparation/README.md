# Data preparation

Downloads the two public datasets, maps every intent to one of the four agents (payments, disputes, account access,
general help), writes train / validation / test splits, and builds the synthetic conversations used by `07_summary_routing`.
Every other technique reads its output.

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | entry point: download → map → split → conversations → `stats.json` |
| `dataset_prep.py` | dataset loading, stratified split, conversation builder |
| `mapping.py` | the intent → agent mapping (a design decision; see `docs/INTENT_MAPPING.md`) |
| `gen_mapping_doc.py` | regenerates `docs/INTENT_MAPPING.md` from `mapping.py` |
| `run.sh` | runs this technique |

## Where the data comes from

| Dataset | Source | Used part |
|---|---|---|
| Banking77 | Hugging Face `PolyAI/banking77` | all 77 intents; train split into 9,000 train + 1,003 validation (stratified, seed 42); 3,080 test |
| CLINC150 | Hugging Face `clinc/clinc_oos`, config `plus` | `banking` + `credit_cards` domains only (30 intents), no out-of-scope; 3,000 / 600 / 900 |

Downloads are cached in `~/.cache/huggingface`.

## Run

Run every command from the repository root (after `pip install -e .`).

```bash
python 01_data_preparation/prepare_data.py           # both datasets (about 1 minute + first download)
bash 01_data_preparation/run.sh                      # same as the first line
```

No training, no inference.

## Output

```
data/processed/<dataset>/
├── train.jsonl  val.jsonl  test.jsonl      one example per line: text, agent label, intent
├── conv_val.jsonl  conv_test.jsonl         conversations: 35% consistent, 30% shift, 35% elliptical
└── stats.json                              counts per split and agent (check: 9,000/1,003/3,080 and 3,000/600/900)
```

After changing `mapping.py`: run `gen_mapping_doc.py`, then this technique and every later one again.
