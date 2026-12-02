# Code structure

Each technique of the dissertation is one folder at the top of the repository, numbered in the order you run it. A
folder holds **all of that technique's code**, a `README.md` (what it is, where its data comes from, how to train, how to
run inference, what it writes) and a `run.sh` that runs it end to end. Code used by several techniques lives in
`src/routing/`.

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
├── src/routing/               shared library
├── configs/config.yaml        models, router settings, prices, cascade settings
├── tools/                     run helper, results publishing
├── tests/                     unit tests (maths and data logic)
└── run_all.sh                 runs 01 → 09 in order
```

## The techniques

| Folder | Objective | Training | Inference |
|---|---|---|---|
| `01_data_preparation` | all | none | none: `python 01_data_preparation/prepare_data.py` |
| `02_embedding_classifier` | 2 | classifier fitted once per dataset and saved under `02_embedding_classifier/models/` | `run.py --dataset banking77 --split test --load-model`; `inference.py --dataset banking77 --text "..."` |
| `03_prompted_llm` | 2 | none | `python 03_prompted_llm/run.py --dataset banking77 --split test` |
| `04_prompted_slm` | 2 | none | `python 04_prompted_slm/run.py --dataset banking77 --split test` |
| `05_qlora_finetuning` | 2, 3 | `make_sft_gold.py --n 500` → `train.py` | `run.py --adapter adapters/banking77_gold_500 --tag gold_500` |
| `06_distillation` | 3 | `label_with_teacher.py` → `make_sft_distill.py --n 500` → `train.py` | `run_student.py --adapter adapters/banking77_distill_500 --tag distill_500`, `analyze_budget.py` |
| `07_summary_routing` | 4 | none | `summarize.py` → `route_conversations.py --mode last\|full\|summary` → `analyze_summary.py` |
| `08_confidence_cascade` | 5 | temperatures and thresholds fitted on validation | `calibration.py`, `run_cascade.py` |
| `09_router_comparison` | 2, 3 | none | `compare.py` |

Run all commands from the repository root after `pip install -e .`. Each folder's README gives the full commands, the
data it reads and the files it writes.

## Module workflows

The figure gives each technique's main input, processing steps, and outputs. The numbered strip shows the execution order
used by `run_all.sh`; individual modules consume data, predictions, and adapters produced by earlier stages.

<figure class="diagram module-workflow" markdown>
![Inputs, processing, and outputs for techniques 01 through 09](assets/diagrams/pipeline.svg)
</figure>

## Shared library: `src/routing/`

| Module | Contains | Used by |
|---|---|---|
| `schema.py` | the four agents, the `Example` data format | all |
| `data.py` | reading / writing examples (JSON lines) | all |
| `prompts.py` | prompts, few-shot selection, answer parsing, training records | 03, 04, 05, 06, 07 |
| `backends.py` | running models with MLX (Apple silicon) | 03–07 |
| `routers.py` | `Router` base (timing, tokens) and `PromptedRouter` | 02–07 |
| `runner.py` | shared inference: route a split, time it, save predictions | 02–07 |
| `sft.py`, `qlora.py` | QLoRA training data and the single fixed training configuration | 05, 06 |
| `metrics.py` | metrics and significance tests | 07, 08, 09 |
| `io.py`, `report.py` | saving / loading predictions, result tables | 02–09 |
| `tech.py` | imports a technique module from the tests | tests |

## Running

```bash
bash 03_prompted_llm/run.sh        # one technique, both datasets
bash run_all.sh                    # everything, 01 → 09
```

Options for every `run.sh` (environment variables): `DATASETS` (default `banking77 clinc150`) and `CONFIG`; plus
`BUDGETS` and `N_POOL` (02, 05, 06), `STAGES` (08).
Outputs: `data/` (prepared and training data), `adapters/`, `results/preds/`, `results/tables/`, `results/figures/`.
