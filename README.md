<div align="center">

# Agent Routing in Multi-Agent Conversational Systems for Customer Support

**M.Tech. AIML (WILP) Dissertation · BITS Pilani · AIMLCZG628T**

[![Docs](https://img.shields.io/badge/docs-live-2ea44f?logo=materialformkdocs&logoColor=white)](https://yokeshrana.github.io/mtech-dissertation-bits-pilani/)
[![Docs build](https://github.com/yokeshrana/mtech-dissertation-bits-pilani/actions/workflows/docs.yml/badge.svg)](https://github.com/yokeshrana/mtech-dissertation-bits-pilani/actions/workflows/docs.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![MLX](https://img.shields.io/badge/runs%20on-Apple%20silicon%20%C2%B7%20MLX-000000?logo=apple&logoColor=white)
![Status](https://img.shields.io/badge/status-experiments%20running-orange)

[**Documentation**](https://yokeshrana.github.io/mtech-dissertation-bits-pilani/) ·
[Outline](https://yokeshrana.github.io/mtech-dissertation-bits-pilani/DISSERTATION/) ·
[Methodology](https://yokeshrana.github.io/mtech-dissertation-bits-pilani/METHODOLOGY/) ·
[Results](https://yokeshrana.github.io/mtech-dissertation-bits-pilani/RESULTS/) ·
[References](papers/README.md)

</div>

A customer-support assistant has four specialist agents: **payments**, **disputes**, **account access** and
**general help**. Every customer turn must first be *routed* to the right one. Prompting a large LLM on every turn is
accurate but slow and expensive. This project measures cheaper ways to route — a sentence-embedding classifier, a
prompted small model, a QLoRA-fine-tuned small model, an LLM-distilled student and a confidence cascade — on
**accuracy, latency, memory and cost**.

Only public datasets (Banking77, CLINC150) and open-weight models (Qwen2.5, all-MiniLM-L6-v2) are used, all run
locally, so every number is reproducible.

<p align="center">
  <img src="docs/assets/diagrams/pipeline.svg" alt="Inputs, processing, and outputs for techniques 01 through 09" width="1100">
</p>

## Research questions

| # | Question | Code |
|---|---|---|
| **RQ1** | How do an embedding classifier, a prompted LLM, a prompted SLM and a QLoRA SLM compare on accuracy, latency, memory and cost? | `02` `03` `04` `05` `09` |
| **RQ2** | Can a small model distilled from LLM labels match its teacher when gold labels are scarce? | `05` `06` |
| **RQ3** | Does routing from *summary + latest message* keep accuracy while cutting tokens versus the full history? | `07` |
| **RQ4** | How much cost and latency does a calibrated embedding → SLM → LLM cascade save, and at what accuracy loss? | `08` |

## Repository layout

One numbered folder per technique, in run order. Each holds **all** of its code, a `README.md` (data, training,
inference, outputs) and a `run.sh` that runs it end to end. Code shared by several techniques lives in `src/routing/`.

| Folder | What it does | Trains a model? |
|---|---|---|
| [`01_data_preparation`](01_data_preparation) | Banking77 + CLINC150 → 4 agents, splits, synthetic multi-turn conversations | — |
| [`02_embedding_classifier`](02_embedding_classifier) | Frozen sentence encoder + logistic regression (classic ML baseline) | classifier only, seconds |
| [`03_prompted_llm`](03_prompted_llm) | Qwen2.5-7B, few-shot prompt — reference router and distillation teacher | — |
| [`04_prompted_slm`](04_prompted_slm) | Qwen2.5-1.5B, few-shot prompt | — |
| [`05_qlora_finetuning`](05_qlora_finetuning) | Small model QLoRA-trained on N = 50 … 1,000 gold labels | **yes**, 4-bit QLoRA |
| [`06_distillation`](06_distillation) | LLM labels → small model QLoRA-trained on them | **yes**, 4-bit QLoRA |
| [`07_summary_routing`](07_summary_routing) | Last message vs full history vs summary + last message | — |
| [`08_confidence_cascade`](08_confidence_cascade) | Temperature scaling + embedding → SLM → LLM cascade | fits thresholds on validation |
| [`09_router_comparison`](09_router_comparison) | Final comparison table with significance tests | — |

<details>
<summary><b>Shared library and other folders</b></summary>

```
src/routing/        shared library (modules below)
configs/config.yaml models, router settings, token prices, cascade stages
tools/              run helper, results publishing
tests/              unit tests (maths and data logic)
docs/               documentation website (MkDocs Material)
papers/             PDFs of the outline's references and dataset papers
run_all.sh          runs 01 → 09 in order
```

| Module | Contains |
|---|---|
| `schema.py`, `data.py` | the four agents, the `Example` format, JSON-lines I/O |
| `prompts.py` | prompts, few-shot selection, answer parsing, training records |
| `backends.py` | model inference with MLX on Apple silicon |
| `routers.py`, `runner.py` | `Router` base (timing, tokens), `PromptedRouter`, shared split-level inference |
| `sft.py`, `qlora.py` | QLoRA training data and the single fixed training configuration |
| `metrics.py` | accuracy, macro-F1, ECE, temperature scaling, McNemar, bootstrap, Holm, Wilcoxon, cost |
| `io.py`, `report.py` | predictions on disk, result tables |

</details>

## Quick start

**Requirements:** a Mac with Apple silicon (MLX), Python 3.10+, ~16 GB RAM for the default 7B / 1.5B models
(smaller models for 8 GB are listed in `configs/config.yaml`).

```bash
git clone https://github.com/yokeshrana/mtech-dissertation-bits-pilani.git
cd mtech-dissertation-bits-pilani
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[ml,dev]"
pytest -q                                # unit tests: maths and data logic

bash 01_data_preparation/run.sh          # prepare data, then run one technique at a time…
bash 03_prompted_llm/run.sh
bash run_all.sh                          # …or everything in order (several hours on a MacBook)
```

### Try the embedding classifier on an utterance

After preparing the datasets, fit and save the Banking77 classifier, then pass a customer message to the inference CLI:

```bash
python 02_embedding_classifier/run.py --dataset banking77 --split val
python 02_embedding_classifier/inference.py --dataset banking77 --text "My transfer has not arrived"
```

The CLI prints the predicted agent and probabilities for all four agents. Use `--dataset clinc150` to load the CLINC150
classifier instead. See [the embedding classifier guide](02_embedding_classifier/README.md) for model paths and options.

Every `run.sh` reads the optional variables `DATASETS` (default `banking77 clinc150`) and `CONFIG`, plus `BUDGETS`
and `N_POOL` (`02`, `05`, `06`) and `STAGES` (`08`). Outputs go to `data/`, `adapters/` (QLoRA adapters), `results/preds/`,
`results/tables/` and `results/figures/` — all git-ignored and reproducible. The fitted embedding classifiers are stored
in `02_embedding_classifier/models/` and tracked with Git LFS.

Full setup, CLI reference and troubleshooting: [Getting started](https://yokeshrana.github.io/mtech-dissertation-bits-pilani/GETTING_STARTED/).

## Status

| Component | Code | Run on real models |
|---|---|---|
| `01` Data preparation | ✅ | ✅ |
| `02` `03` `04` Embedding, prompted LLM, prompted SLM | ✅ | 200-example check; full run next |
| `05` `06` QLoRA and distillation | ✅ | pending |
| `07` `08` `09` Summary routing, cascade, comparison | ✅ | pending |

Results will be published on the [Results](https://yokeshrana.github.io/mtech-dissertation-bits-pilani/RESULTS/) page
as runs complete. **Plan:** design & development to 10 Jan 2027 · testing 11–25 Jan · review 26–31 Jan · submission 01–07 Feb 2027.

## Design choices and limitations

1. **Intent → agent mapping** is a documented judgment call ([details](docs/INTENT_MAPPING.md)).
2. **CLINC150** is restricted to its 30 banking and credit-card intents.
3. **Multi-turn conversations are synthetic and templated**, built from single-turn intent datasets.
4. **Cost** is a token-price proxy (local inference is free); prices are set in `configs/config.yaml`.
5. **One QLoRA configuration and one seed**, per the outline's scope; latency and memory are measured on one MacBook.
6. **Memory** is reported two ways: MLX peak and process RSS.
7. **Distillation is hard-label**: the student learns the teacher's chosen agent.

More in [threats to validity](https://yokeshrana.github.io/mtech-dissertation-bits-pilani/METHODOLOGY/#threats-to-validity).

## Built on

FrugalGPT, RouteLLM, AutoMix, Hybrid LLM and EcoAssistant (routing and cascades) · Hinton et al. and Distilling
Step-by-Step (distillation) · LoRA and QLoRA (fine-tuning) · Guo et al. (calibration) · Sentence-BERT (embeddings).
Full list with PDFs in [`papers/`](papers/README.md).

---

<sub>Yokesh · M.Tech. AIML (WILP), BITS Pilani · Dissertation course AIMLCZG628T</sub>
