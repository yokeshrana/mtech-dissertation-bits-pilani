# Calibration and confidence cascade

A "try cheap first" chain: the embedding classifier answers when it is confident; otherwise the QLoRA small model tries;
only the remaining queries reach the LLM. Confidences are first **calibrated** with temperature scaling, so a threshold
means the same on new data.

Objective 5 · Papers: FrugalGPT [1], AutoMix [3], Hybrid LLM [4], Guo et al. [10]

```mermaid
flowchart LR
    Q(["message"]) --> E["1 · Embedding"]
    E -- "confidence ≥ t1" --> A(["agent"])
    E -- unsure --> S["2 · QLoRA SLM"]
    S -- "confidence ≥ t2" --> A
    S -- unsure --> L["3 · Prompted LLM"] --> A
```

## Files

| File | What it does |
|---|---|
| `cascade.py` | the cascade itself: `simulate`, `sweep`, `tune_thresholds` |
| `calibration.py` | step 1: temperature scaling, ECE / NLL before and after, reliability diagrams |
| `run_cascade.py` | step 2: tune thresholds on validation, evaluate on test, statistics, figure |
| `run.sh` | steps 1–2 for both datasets |

## Data

No model runs. It reads saved validation and test predictions:

| Stage | Prediction files | Made by |
|---|---|---|
| 1 | `<dataset>__embedding__{val,test}__last` | `02_embedding_classifier` |
| 2 | `<dataset>__slm_qlora__{val,test}__last__distill_3000` (or a `gold_N` run) | `06_distillation` (or `05_qlora_finetuning`) |
| 3 | `<dataset>__llm_prompted__{val,test}__last` | `03_prompted_llm` |

Choose stage 2 in `configs/config.yaml` → `cascade.stages`, or with `--stages`.

## Training (fitting on validation only)

1. One temperature per router, minimising negative log-likelihood.
2. Thresholds t1, t2 over 0.26–1.00: the cheapest pair within δ = 1 accuracy point of the **reference**, the stage that
   is most accurate on its own on validation. That is the LLM only if the LLM is the best router; when a cheaper stage
   is more accurate, judging the cascade against the LLM would let it stop at stage 1 for every query.

## Evaluation on test

Run every command from the repository root (after `pip install -e .`).

```bash
python 08_confidence_cascade/calibration.py --dataset banking77 --specs embedding slm_prompted slm_qlora:distill_3000
python 08_confidence_cascade/run_cascade.py --dataset banking77
bash 08_confidence_cascade/run.sh
```

A query pays the cost and latency of every stage it visits (simulated from the saved predictions).

## Output

| Path | Content |
|---|---|
| `results/tables/calibration_<dataset>.md` | temperature, ECE and NLL before / after |
| `results/figures/reliability_<dataset>_<router>.png` | reliability diagrams |
| `results/tables/cascade_<dataset>.md` | each stage alone vs the tuned cascade, share of queries per stage |
| `results/tables/cascade_<dataset>_stats.json` | reference stage, thresholds, cost / latency saving, McNemar and CI vs the reference and vs the LLM, non-inferiority to the reference |
| `results/figures/cascade_pareto_<dataset>.png` | accuracy vs cost for every threshold pair |
