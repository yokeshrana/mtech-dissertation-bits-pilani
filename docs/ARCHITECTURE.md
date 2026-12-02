# Architecture

## Data flow

Each card summarizes a technique folder's inputs, processing, and outputs; the numbered strip shows the `run_all.sh`
execution order. Models run only inside the technique folders; analyses read saved predictions, so tables and figures
can be rebuilt without rerunning inference.

<figure class="diagram module-workflow" markdown>
![Inputs, processing, and outputs for techniques 01 through 09](assets/diagrams/pipeline.svg)
</figure>

## Code layout

Technique folders hold all technique-specific code; `src/routing/` holds code shared by several techniques.

| Technique folder | Files |
|---|---|
| `01_data_preparation` | `prepare_data.py`, `dataset_prep.py`, `mapping.py`, `gen_mapping_doc.py` |
| `02_embedding_classifier` | `embedding_router.py`, `run.py`, `inference.py` |
| `03_prompted_llm` | `run.py` |
| `04_prompted_slm` | `run.py` |
| `05_qlora_finetuning` | `make_sft_gold.py`, `train.py`, `run.py` |
| `06_distillation` | `label_with_teacher.py`, `make_sft_distill.py`, `train.py`, `run_student.py`, `analyze_budget.py` |
| `07_summary_routing` | `summarize.py`, `route_conversations.py`, `analyze_summary.py` |
| `08_confidence_cascade` | `cascade.py`, `calibration.py`, `run_cascade.py` |
| `09_router_comparison` | `compare.py` |

Every folder also has `README.md` and `run.sh`.

| Shared module (`src/routing/`) | Responsibility |
|---|---|
| `schema.py` | `AGENTS` (label order), agent cards per dataset (`AGENT_CARDS`), `Turn`, `Example`, JSON (de)serialisation |
| `data.py` | read / write examples as JSON lines |
| `prompts.py` | system prompts, input rendering for `last` / `full` / `summary`, few-shot selection, answer parsing, SFT records. **Shared by inference and fine-tuning so prompts match exactly** |
| `backends.py` | `MLXBackend`: loads a model (and QLoRA adapter) with MLX; generation and next-token letter scores |
| `cache.py` | one local Hugging Face model cache (`models/huggingface/`) for every technique |
| `routers.py` | `Router` base (`route()` times each query, counts tokens) and `PromptedRouter` (with contextual calibration of letter scores) |
| `runner.py` | common command-line options, data loading, `route_and_save()` used by every router script |
| `sft.py` | label-budget subsets shared by gold and distilled students, writing QLoRA training data |
| `qlora.py` | the single fixed QLoRA configuration (`EPOCHS`, `MIN_ITERS`, `QLORA_ARGS`), `python -m routing.qlora` |
| `metrics.py` | accuracy, macro-F1, ECE, NLL, temperature scaling, latency summary, cost, McNemar, bootstrap, Wilcoxon, Holm |
| `io.py` | saving / loading predictions, peak-memory helper, file-name convention |
| `report.py` | loading predictions by spec (`router:tag`), cost per query, writing result tables |
| `tech.py` | importing a technique folder's module from the tests |

Scripts inside a technique folder import their sibling modules directly (for example `run_cascade.py` imports
`cascade.py`) and the shared library as `routing.*`.

## The four routers

| Name | Class | Decoding | Output probabilities |
|---|---|---|---|
| `embedding` | `EmbeddingRouter` | frozen sentence encoder (`all-MiniLM-L6-v2`, on MPS) + logistic regression | real probabilities |
| `llm_prompted` | `PromptedRouter` (7B, 5 shots/agent) | `json`: model writes `{"agent": "..."}` | one-hot (no confidence) |
| `slm_prompted` | `PromptedRouter` (1.5B, 3 shots/agent) | `letter`: next-token scores over A/B/C/D | softmax over four letters |
| `slm_qlora` | `PromptedRouter` (1.5B + adapter, 0 shots) | `letter` | softmax over four letters |

If the JSON output cannot be parsed, the router falls back to `general_help` and counts the failure
(`parse_failures` in the metadata, `parse_fail` in tables).

## Prompt formats

Agent letters are assigned in `AGENTS` order: A = payments, B = disputes, C = account_access, D = general_help.
Input rendering (`prompts.render_input`):

| Mode | User message |
|---|---|
| `last` | `Customer message: <latest>` |
| `full` | `Conversation:\n<all turns as "User: …/Assistant: …">\n\nRoute the latest customer message.` |
| `summary` | `Conversation summary: <summary>\nLatest customer message: <latest>` |

Few-shot examples (when used) are single-turn `last`-mode user/assistant message pairs inserted before the query.

## File formats

**Example JSONL** (`data/processed/<ds>/*.jsonl`, one object per line)

| Field | Meaning |
|---|---|
| `id` | unique id, e.g. `banking77-test-17` or `conv-banking77-test-17-17` |
| `turns` | list of `{role, text}`; the **last turn is the user message to route** |
| `label` | integer index into `AGENTS` |
| `intent` | original dataset intent name |
| `source` | dataset name |
| `kind` | `single`, or for conversations `consistent` / `shift` / `elliptical` |
| `summary` | conversation summary (only in `conv_*_summ.jsonl`) |
| `extra` | summariser tokens/latency (`summary_in_tok`, `summary_out_tok`, `summary_latency_s`) |

For example, this record from `data/processed/clinc150/conv_test.jsonl` is shown formatted for readability; in the file it is one JSON object on one line:

```json
{
  "id": "conv-clinc150-test-38-8",
  "turns": [
    {"role": "user", "text": "can i move some money between my two accounts"},
    {"role": "assistant", "text": "I can help with that payment. Let me look into it for you."},
    {"role": "user", "text": "Yes, that's the one."}
  ],
  "label": 0,
  "intent": "transfer",
  "source": "clinc150",
  "kind": "elliptical",
  "summary": null,
  "extra": {}
}
```

The earlier turns establish a money-transfer topic; the final message is an elliptical follow-up whose meaning depends on that history. `label: 0` is the target agent `payments` (`AGENTS` order: payments, disputes, account access, general help), and `intent` retains the source dataset's finer-grained label. `summary` is `null` and `extra` is empty because this is the unsummarised conversation input.

**Prediction files** (`results/preds/<ds>__<router>__<split>__<mode>[__<tag>]`)

| `.npz` array | Shape | Meaning |
|---|---|---|
| `probs` | (n, 4) | probability per agent (one-hot for JSON decoding) |
| `latency` | (n,) | seconds per query, measured around the routing call; excludes model loading |
| `in_tok`, `out_tok` | (n,) | prompt and generated tokens (the encoder router uses a ≈1.3 × word-count estimate) |
| `y` | (n,) | true labels |
| `ids` | (n,) | example ids, in the same order as the source file |

The `.json` sidecar records `router, dataset, split, mode, input, model, adapter, price_key, n, peak_rss_mb,
peak_model_mem_mb, machine, processor, tag, parse_failures, decoding, shots_per_agent`.

**SFT data** (`data/sft/<ds>/gold_<N>|distill_<M>/`): `train.jsonl` and `valid.jsonl`, each line
`{"messages":[{system},{user},{assistant: "B"}]}` (the format `mlx_lm lora` expects), plus `info.json`.

## Synthetic conversations

`build_conversations` in `01_data_preparation/dataset_prep.py` builds one conversation per example, with 1 to 3 earlier user turns
(assistant replies are canned templates):

| Kind | Earlier turns | Final user turn | Purpose |
|---|---|---|---|
| `consistent` | same agent as the answer | the real message | history is redundant; does a summary suffice? |
| `shift` | other agents | the real message (new topic) | history is a distractor; can full history hurt? |
| `elliptical` | the topic message (agent = label), optionally preceded by an off-topic turn | content-free follow-up ("Yes, please.") | label is determined **only by history** |

Default mix 35% / 30% / 35%. Because these are templated, they are a controlled test, not a model
of real conversations (see the limitations in [METHODOLOGY.md](METHODOLOGY.md#threats-to-validity)).

## Extending

| To change... | Edit |
|---|---|
| intent → agent grouping | `01_data_preparation/mapping.py`, then `python 01_data_preparation/gen_mapping_doc.py`, then re-run everything |
| number or names of agents | `src/routing/schema.py` (`AGENTS`, `AGENT_CARDS`) and `mapping.py` |
| prompts | `src/routing/prompts.py` (re-train any QLoRA adapter afterwards: prompts must match training) |
| models | `configs/config.yaml` |
| QLoRA settings | `src/routing/qlora.py` → `QLORA_ARGS` (one configuration for every run) |
| add a router | a new technique folder with a `run.py` that builds a `Router` subclass and calls `routing.runner.route_and_save` |
| add a dataset | a mapping dict in `mapping.py` and a branch in `dataset_prep.load_raw` |
