# Troubleshooting

## Installation and environment

### `ModuleNotFoundError: No module named 'routing'`
The package is not installed in the active environment. Run `pip install -e ".[ml,dev]"` from the project
root (in the environment you will use), or `export PYTHONPATH=src` in that terminal.

### `ModuleNotFoundError: No module named 'mlx_lm'` (or MLX import crashes)
MLX needs an Apple-silicon Mac and an arm64 Python.
```bash
python -c "import platform; print(platform.machine())"   # must print arm64
pip install mlx-lm
```
If it prints `x86_64`, your Python (often an old conda install) is running under Rosetta; create a new
environment with an arm64 Python.

### Which environment am I in?
```bash
echo $CONDA_DEFAULT_ENV     # "base" = not a dedicated environment
which python
```

### The process is killed or the Mac freezes while loading a model
Out of memory. Use a smaller model in `configs/config.yaml` (`models.llm` and `models.summarizer` →
`mlx-community/Qwen2.5-3B-Instruct-4bit`), and close other heavy apps.

## Network and downloads

### `'[Errno 8] nodename nor servname provided, or not known' … Retrying in 1s`
A brief DNS failure reaching huggingface.co. It retries up to five times and normally succeeds; nothing to fix.
After everything is cached, `export HF_HUB_OFFLINE=1` avoids the retries entirely (unset it for new downloads).

### `You are sending unauthenticated requests to the HF Hub`
A warning only. Optionally `export HF_TOKEN=<token>` for faster, higher-limit downloads.

### Model download is slow
The 7B 4-bit model is about 4.3 GB. The download resumes from the cache if interrupted; just re-run the command.

## Running the pipeline

### `FileNotFoundError` for a `.npz` prediction file
File names follow `results/preds/<dataset>__<router>__<split>__<mode>[__<tag>].npz`. List what exists:
```bash
ls results/preds
```
Common causes: the spec tag (`slm_qlora:gold_500`) is spelled differently from the `--tag` used at inference; validation or
test predictions were not run; for summary routing, not all three `conv-last/full/summary` runs were done.

### The cascade cannot find the `slm_qlora` stage
`cascade.stages` in `config.yaml` names `slm_qlora:distill_3000`. If you trained a different adapter, pass the stages explicitly:
```bash
python 08_confidence_cascade/run_cascade.py --dataset banking77 --stages embedding slm_qlora:gold_500 llm_prompted
```

### `ValueError: example … has no summary; run 07_summary_routing/summarize.py first`
Summary mode reads `conv_test_summ.jsonl`, written by `07_summary_routing/summarize.py`. Run it before
`route_conversations.py --mode summary`.

### `ValueError: Banking77 intents missing from mapping`
The dataset has an intent name that `mapping.py` does not list (the error names it). Add it to the right agent in
`01_data_preparation/mapping.py`, run `gen_mapping_doc.py`, and re-run `01_data_preparation/run.sh`.

### `mlx_lm lora` rejects a flag
Flag names change between `mlx-lm` releases. Run `python -m mlx_lm lora --help` and adjust `QLORA_ARGS` in
`src/routing/qlora.py` once; keep the values identical across all runs.

### Predictions look wrong after changing `mapping.py` or `data.py`
Labels or example order changed. Re-run `01_data_preparation` and **all** later steps, and delete old `results/preds/*`.

## Reading the numbers

### The LLM's ECE is `nan`
Expected. The JSON-decoded LLM outputs a hard choice (one-hot probabilities), so confidence and calibration are undefined.
It is used as the cascade's final stage, where no confidence is needed.

### The prompted LLM scores far below the embedding router
Plausible, and not necessarily a bug: the embedding router learns the dataset's intent → agent grouping from labels, while the
prompted LLM only sees four short agent descriptions. Run the error-analysis snippet in [Pipeline](PIPELINE.md#error-analysis-do-this-before-trusting-any-gap-between-routers)
and look at the intents with the most errors. Do not tune prompts on the test set to close the gap.

### Macro-F1 is higher than accuracy
Possible with imbalanced classes when errors fall in the largest class. Check the agent mix in the sample (error-analysis snippet).

### The memory column is not comparable across routers
The comparison table keeps the two measures in separate columns: `model_mem_mb` (MLX peak memory, language models only)
and `process_rss_mb` (whole-process peak RSS, every router, including Python and library overhead). Only `process_rss_mb` exists for
all four routers, so use it when comparing across router types, and use `model_mem_mb` when comparing language models with each
other. State both definitions in the dissertation.

### Latency differs between runs
Expected: it depends on thermal state, power mode and background load. Run timing experiments plugged in, with other apps closed,
and report the mean and p95 from the full run.

### Parse failures (`parse_fail` > 0)
The LLM produced output that was not valid JSON with a known agent name; these queries are counted as `general_help`.
Check the raw outputs by running a few queries manually; if frequent, review the prompt in `prompts.py` (and re-run all LLM experiments).

## Still stuck?

Collect: the full command, the last 30 lines of output, `python --version`, `pip show mlx-lm`, and `ls results/preds`.
