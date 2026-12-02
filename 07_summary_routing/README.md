# Summary-conditioned routing

In a chat the router must use earlier turns. Sending the whole history costs more tokens every turn. This technique
compares three inputs for the prompted LLM router:

| Input | What the router sees |
|---|---|
| `last` | only the latest customer message |
| `full` | the whole conversation |
| `summary` | a summary (≤ 40 words) of earlier turns + the latest message |

Objective 4

## Files

| File | Step | What it does |
|---|---|---|
| `summarize.py` | 1 | the LLM summarises each conversation (everything before the latest message) |
| `route_conversations.py` | 2 | routes the conversations with `--mode last`, `full` or `summary` |
| `analyze_summary.py` | 3 | accuracy by conversation kind, tokens, latency, cost, McNemar tests |
| `run.sh` | all | steps 1–3 for both datasets |

## Data

Synthetic conversations from `01_data_preparation` (`data/processed/<dataset>/conv_test.jsonl`), built around each test
message: 35% consistent (same topic), 30% shift (earlier turns on other topics), 35% elliptical (last turn is a follow-up
like "Yes, please.", so only the history tells the topic).

## Training

None. The summariser is the same 7B LLM, prompted.

## Inference

Run every command from the repository root (after `pip install -e .`).

```bash
python 07_summary_routing/summarize.py --dataset banking77 --split test
for m in last full summary; do
  python 07_summary_routing/route_conversations.py --dataset banking77 --mode $m
done
python 07_summary_routing/analyze_summary.py --dataset banking77
```

Or `bash 07_summary_routing/run.sh`.

## Output

| Path | Content |
|---|---|
| `data/processed/<dataset>/conv_test_summ.jsonl` | conversations + summaries + summariser cost |
| `results/preds/<dataset>__llm_prompted__test__conv-<mode>.npz` | predictions per input |
| `results/tables/summary_<dataset>_llm_prompted.md` | accuracy (overall, by kind), tokens, latency, cost |
| `results/tables/summary_<dataset>_llm_prompted_tests.md` | pairwise McNemar + bootstrap, Holm-corrected |
