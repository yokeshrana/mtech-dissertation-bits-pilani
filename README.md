# Agent Routing in Multi-Agent Conversational Systems for Customer Support

Code for the BITS Pilani WILP M.Tech. AIML dissertation (course AIMLCZG628T). A customer-support assistant has four
specialist agents: payments, disputes, account access and general help. Every customer turn must first be **routed** to the
right one. This project compares ways of routing on accuracy, latency, memory and cost, using public datasets and
open-weight models only (no organization data).

## Project structure

Each technique has its own folder with **all of its code**, a **README** (what it is, where the data comes from, how to
train, how to run inference, what it writes) and a **run.sh** that runs it end to end. Code used by several techniques is
shared in `src/routing/`.

```
agent-routing/
├── 01_data_preparation/       Banking77 + CLINC150 → 4 agents, splits, synthetic conversations
├── 02_embedding_classifier/   frozen sentence encoder + logistic regression (classic ML baseline)
├── 03_prompted_llm/           large model (Qwen2.5-7B) with few-shot prompt: reference and teacher
├── 04_prompted_slm/           small model (Qwen2.5-1.5B) with few-shot prompt
├── 05_qlora_finetuning/       small model QLoRA-trained on N = 50 … 1,000 gold labels
├── 06_distillation/           LLM labels → small model QLoRA-trained on them
├── 07_summary_routing/        last message vs full history vs summary + last message
├── 08_confidence_cascade/     temperature scaling + cascade embedding → small model → LLM
├── 09_router_comparison/      final table with significance tests
│
├── src/routing/            shared library (see below)
├── configs/config.yaml     models, router settings, prices, cascade settings
├── tools/                  run helper, results publishing
├── tests/                  unit tests (maths and data logic)
├── docs/                   documentation website (MkDocs)
├── papers/                 the outline's references (bash papers/fetch_papers.sh)
└── run_all.sh              runs every technique in order
```

| Technique | Trains a model? | Objective |
|---|---|---|
| `01_data_preparation` | no | all |
| `02_embedding_classifier` | classifier only, seconds | 2 |
| `03_prompted_llm` | no | 2 |
| `04_prompted_slm` | no | 2 |
| `05_qlora_finetuning` | **yes**, QLoRA | 2, 3 |
| `06_distillation` | **yes**, QLoRA | 3 |
| `07_summary_routing` | no | 4 |
| `08_confidence_cascade` | fits temperatures and thresholds on validation | 5 |
| `09_router_comparison` | no | 2, 3 |

### Shared library: `src/routing/`

| Module | Contains | Used by |
|---|---|---|
| `schema.py` | the four agents, the `Example` data format | all |
| `data.py` | reading / writing examples (JSON lines) | all |
| `prompts.py` | prompts, few-shot selection, answer parsing, training records | prompted routers, QLoRA, distillation |
| `backends.py` | running models with MLX (Apple silicon) | prompted routers, summaries |
| `routers.py` | `Router` base (timing, tokens) and `PromptedRouter` | every router |
| `runner.py` | shared inference: route a split, time it, save predictions | every router |
| `sft.py`, `qlora.py` | QLoRA training data and the single fixed training configuration | 05, 06 |
| `metrics.py` | accuracy, F1, ECE, temperature scaling, McNemar, bootstrap, Holm, Wilcoxon, cost | all analyses |
| `io.py`, `report.py` | saving / loading predictions, result tables | all analyses |
| `tech.py` | imports a technique's module from the tests | tests |

## Quick start

```bash
cd ~/Desktop/agent-routing
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[ml,dev]"
pytest -q                                   # 12 unit tests (maths and data logic)

bash 01_data_preparation/run.sh                # then one technique at a time…
bash 03_prompted_llm/run.sh
bash run_all.sh                             # …or everything in order (several hours on a MacBook)
```

Every `run.sh` reads the optional variables `DATASETS` (default `banking77 clinc150`) and `CONFIG`, plus `BUDGETS`
(05_qlora_finetuning), `N_POOL` (06_distillation) and `STAGES` (08_confidence_cascade).

All outputs go to `data/` (prepared data and training data), `adapters/` (QLoRA adapters), `results/preds/` (predictions),
`results/tables/` and `results/figures/` (analysis).

## Documentation

`mkdocs serve`, then open http://127.0.0.1:8000. Pages: dissertation outline, methodology, results, references,
code structure, getting started, pipeline, command reference, troubleshooting. Published to GitHub Pages by
`.github/workflows/docs.yml`.

## Status

- **Run on a MacBook:** data preparation and 200-example checks of the embedding, prompted SLM and prompted LLM routers.
- **Next:** full runs of every technique, starting with `02`, `03`, `04` and `09`. **No dissertation results exist yet.**

## Decisions to confirm and justify in the dissertation

1. **Intent → agent mapping** is a judgment call ([details](docs/INTENT_MAPPING.md)).
2. **CLINC150** is restricted to 30 banking/credit-card intents.
3. **Conversations are synthetic and templated**, because only single-turn datasets were chosen.
4. **Cost** is a token-price proxy with *placeholder* prices in `configs/config.yaml`; replace with cited prices.
5. **One QLoRA configuration and one seed** (as in the outline's scope); latency/memory come from one MacBook.
6. **Memory** is reported as two measures, MLX peak and process RSS.
7. **Distillation is hard-label**: the student learns the teacher's chosen agent.
