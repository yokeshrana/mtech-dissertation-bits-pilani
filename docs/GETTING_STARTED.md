# Getting started

## Requirements

| Need | Details |
|---|---|
| Computer | Apple-silicon Mac (M1 or newer) for MLX. Check: `python -c "import platform; print(platform.machine())"` must print `arm64` |
| Python | 3.10 or newer (`python3 --version`) |
| RAM | 16 GB: 7B teacher + 1.5B student. 8 GB: change the `llm` and `summarizer` models in `configs/config.yaml` to `mlx-community/Qwen2.5-3B-Instruct-4bit` |
| Disk | ~6 GB for model downloads (7B-4bit ≈ 4.3 GB, 1.5B-4bit ≈ 0.9 GB, encoder ≈ 0.1 GB) plus datasets |
| Network | needed on first run only (Hugging Face datasets and models) |

## 1. Install

Use **one** of the two options. Always run later commands from the same activated environment.

**Option A: venv**
```bash
cd ~/Desktop/agent-routing
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[ml,dev]"
```

**Option B: conda**
```bash
cd ~/Desktop/agent-routing
conda create -n agent-routing python=3.11 -y
conda activate agent-routing
pip install -U pip
pip install -e ".[ml,dev]"
```

Install with `pip` even in conda, because `mlx-lm` is only distributed through pip. Using a dedicated
environment (not conda `base`) keeps this project's packages out of your other work.

Check the active environment:
```bash
echo $CONDA_DEFAULT_ENV     # conda env name ("base" means you're NOT in a dedicated env)
which python                # should point inside .venv or the conda env
```

The `-e` (editable) install makes `import routing` work from anywhere and picks up edits to
`src/routing/` immediately. All commands are run from the repository root. If you skip it, run `export PYTHONPATH=src` in every new terminal instead.

## 2. Run the unit tests

```bash
pytest -q
```

Expected: `12 passed`. They check the intent mapping, data splitting, conversation building, prompts, metrics,
statistical tests and the cascade rule. They need no models.

## 3. Prepare the data

```bash
bash 01_data_preparation/run.sh
cat data/processed/*/stats.json     # Banking77 9,000 / 1,003 / 3,080 · CLINC150 3,000 / 600 / 900
```

## 4. Run the baseline routers and the first comparison

```bash
bash 02_embedding_classifier/run.sh       # a few minutes
caffeinate -i bash 03_prompted_llm/run.sh # about 1 hour (7B model); caffeinate keeps the Mac awake
bash 04_prompted_slm/run.sh               # a few minutes
bash 09_router_comparison/run.sh          # results/tables/compare_<dataset>_test_last.md
```

Keep the Mac plugged in with heavy apps closed: these runs also measure latency.

Harmless messages you will see:

| Message | Meaning |
|---|---|
| `Retrying in 1s [Retry 1/5]` / `nodename nor servname provided` | brief DNS failure reaching huggingface.co; it retries and then succeeds |
| `You are sending unauthenticated requests to the HF Hub` | optional: `export HF_TOKEN=<your token>` for faster downloads |
| `NOTE: Redirects are currently not supported in MacOs` | a PyTorch notice, ignore |

After everything is downloaded once, `export HF_HUB_OFFLINE=1` stops the network retries
(unset it when you need new downloads).

## Next

Continue with the [Pipeline](PIPELINE.md) (QLoRA, distillation, summary routing, cascade), and keep
[Troubleshooting](TROUBLESHOOTING.md) open for the first runs.
