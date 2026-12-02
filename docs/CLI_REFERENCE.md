# Command reference

Every command-line script, grouped by technique folder, with its `--help` output (generated).
Run from the repository root after `pip install -e .`. Each folder's `run.sh` also reads `DATASETS` and `CONFIG`
(and `BUDGETS`, `N_POOL`, `STAGES` where relevant); see [Code structure](TECHNIQUES.md#running).

## `01_data_preparation`

### `01_data_preparation/gen_mapping_doc.py`

```text
usage: gen_mapping_doc.py [-h]

Regenerate docs/INTENT_MAPPING.md from mapping.py

options:
  -h, --help  show this help message and exit
```

### `01_data_preparation/prepare_data.py`

```text
usage: prepare_data.py [-h] [--config CONFIG] [--out OUT]

01_data_preparation · Prepare the data.

options:
  -h, --help       show this help message and exit
  --config CONFIG
  --out OUT
```

## `02_embedding_classifier`

### `02_embedding_classifier/run.py`

```text
usage: run.py [-h] --dataset DATASET [--split {train,val,test}]
              [--config CONFIG] [--data DATA] [--out OUT] [--tag TAG]
              [--model-path MODEL_PATH] [--load-model] [--budget BUDGET]
              [--n-pool N_POOL]

02_embedding_classifier · Embedding router (classic ML baseline): train the
classifier and run inference.

options:
  -h, --help            show this help message and exit
  --dataset DATASET     banking77 | clinc150
  --split {train,val,test}
  --config CONFIG
  --data DATA           prepared data (01_data_preparation)
  --out OUT             where predictions are saved
  --tag TAG             suffix of the prediction file, e.g. gold_500
  --model-path MODEL_PATH
                        saved classifier path (default:
                        02_embedding_classifier/models/<dataset>.joblib)
  --load-model          reuse the saved classifier instead of fitting a new
                        one
  --budget BUDGET       train on this label budget only (not saved; tag
                        budget_<N>)
  --n-pool N_POOL       labelling pool for --budget
```

### `02_embedding_classifier/inference.py`

```text
usage: inference.py [-h] --dataset {banking77,clinc150} --text TEXT
                    [--model-path MODEL_PATH]

02_embedding_classifier · Run inference on one utterance using a saved
classifier.

options:
  -h, --help            show this help message and exit
  --dataset {banking77,clinc150}
  --text TEXT           customer utterance to route
  --model-path MODEL_PATH
                        saved classifier path (default:
                        02_embedding_classifier/models/<dataset>.joblib)
```

## `03_prompted_llm`

### `03_prompted_llm/run.py`

```text
usage: run.py [-h] --dataset DATASET [--split {train,val,test}]
              [--config CONFIG] [--data DATA] [--out OUT] [--tag TAG]
              [--model MODEL]

03_prompted_llm · Prompted LLM (reference router, distillation teacher):
inference only (no training).

options:
  -h, --help            show this help message and exit
  --dataset DATASET     banking77 | clinc150
  --split {train,val,test}
  --config CONFIG
  --data DATA           prepared data (01_data_preparation)
  --out OUT             where predictions are saved
  --tag TAG             suffix of the prediction file, e.g. gold_500
  --model MODEL         override the model name from the config
```

## `04_prompted_slm`

### `04_prompted_slm/run.py`

```text
usage: run.py [-h] --dataset DATASET [--split {train,val,test}]
              [--config CONFIG] [--data DATA] [--out OUT] [--tag TAG]
              [--model MODEL]

04_prompted_slm · Prompted small language model: inference only (no training).

options:
  -h, --help            show this help message and exit
  --dataset DATASET     banking77 | clinc150
  --split {train,val,test}
  --config CONFIG
  --data DATA           prepared data (01_data_preparation)
  --out OUT             where predictions are saved
  --tag TAG             suffix of the prediction file, e.g. gold_500
  --model MODEL         override the model name from the config
```

## `05_qlora_finetuning`

### `05_qlora_finetuning/make_sft_gold.py`

```text
usage: make_sft_gold.py [-h] --dataset DATASET [--n N] [--n-pool N_POOL]
                        [--n-valid N_VALID] [--data DATA] [--out OUT]
                        [--seed SEED]

05_qlora_finetuning · Step 1: build QLoRA training data from N human (gold)
labels.

options:
  -h, --help         show this help message and exit
  --dataset DATASET
  --n N              number of gold labels (label budget)
  --n-pool N_POOL    labelling pool: the first N_POOL training questions
  --n-valid N_VALID
  --data DATA
  --out OUT
  --seed SEED
```

### `05_qlora_finetuning/run.py`

```text
usage: run.py [-h] --dataset DATASET [--split {train,val,test}]
              [--config CONFIG] [--data DATA] [--out OUT] [--tag TAG]
              [--model MODEL] --adapter ADAPTER

05_qlora_finetuning · Step 3: inference with a QLoRA-trained small model (Step
2, training, is `python -m routing.qlora`).

options:
  -h, --help            show this help message and exit
  --dataset DATASET     banking77 | clinc150
  --split {train,val,test}
  --config CONFIG
  --data DATA           prepared data (01_data_preparation)
  --out OUT             where predictions are saved
  --tag TAG             suffix of the prediction file, e.g. gold_500
  --model MODEL         override the model name from the config
  --adapter ADAPTER     trained adapter folder, e.g.
                        adapters/banking77_gold_500
```

### `05_qlora_finetuning/train.py`

```text
usage: train.py [-h] [--model MODEL] sft_dir adapter_dir

QLoRA training with the single fixed configuration

positional arguments:
  sft_dir        folder with train.jsonl and valid.jsonl (from make_sft_*.py)
  adapter_dir    where the trained adapter is written

options:
  -h, --help     show this help message and exit
  --model MODEL
```

## `06_distillation`

### `06_distillation/label_with_teacher.py`

```text
usage: label_with_teacher.py [-h] --dataset DATASET [--split {train}]
                             [--config CONFIG] [--data DATA] [--out OUT]
                             [--tag TAG] [--model MODEL] [--n-pool N_POOL]

06_distillation · Step 1: the teacher (prompted LLM) labels the training pool.

options:
  -h, --help         show this help message and exit
  --dataset DATASET  banking77 | clinc150
  --split {train}
  --config CONFIG
  --data DATA        prepared data (01_data_preparation)
  --out OUT          where predictions are saved
  --tag TAG          suffix of the prediction file, e.g. gold_500
  --model MODEL      override the model name from the config
  --n-pool N_POOL    number of training questions to label
```

### `06_distillation/make_sft_distill.py`

```text
usage: make_sft_distill.py [-h] --dataset DATASET [--n N] [--n-pool N_POOL]
                           [--n-valid N_VALID] [--data DATA] [--preds PREDS]
                           [--out OUT] [--seed SEED]

06_distillation · Step 2: turn the teacher's answers into QLoRA training data
for the student.

options:
  -h, --help         show this help message and exit
  --dataset DATASET
  --n N              number of teacher-labelled questions (default: the whole
                     pool)
  --n-pool N_POOL    labelling pool: the first N_POOL training questions
  --n-valid N_VALID
  --data DATA
  --preds PREDS
  --out OUT
  --seed SEED
```

### `06_distillation/run_student.py`

```text
usage: run_student.py [-h] --dataset DATASET [--split {train,val,test}]
                      [--config CONFIG] [--data DATA] [--out OUT] [--tag TAG]
                      [--model MODEL] --adapter ADAPTER

06_distillation · Step 4: inference with the distilled student (Step 3,
training, is `python -m routing.qlora`).

options:
  -h, --help            show this help message and exit
  --dataset DATASET     banking77 | clinc150
  --split {train,val,test}
  --config CONFIG
  --data DATA           prepared data (01_data_preparation)
  --out OUT             where predictions are saved
  --tag TAG             suffix of the prediction file, e.g. gold_500
  --model MODEL         override the model name from the config
  --adapter ADAPTER     trained adapter folder, e.g.
                        adapters/banking77_distill_3000
```

### `06_distillation/train.py`

```text
usage: train.py [-h] [--model MODEL] sft_dir adapter_dir

QLoRA training with the single fixed configuration

positional arguments:
  sft_dir        folder with train.jsonl and valid.jsonl (from make_sft_*.py)
  adapter_dir    where the trained adapter is written

options:
  -h, --help     show this help message and exit
  --model MODEL
```

### `06_distillation/analyze_budget.py`

```text
usage: analyze_budget.py [-h] --dataset DATASET
                         [--budgets BUDGETS [BUDGETS ...]] [--split SPLIT]
                         [--preds PREDS] [--sft SFT] [--config CONFIG]

06_distillation · Step 5: label-budget analysis — does a distilled student
match its teacher when labels are scarce?

options:
  -h, --help            show this help message and exit
  --dataset DATASET
  --budgets BUDGETS [BUDGETS ...]
  --split SPLIT
  --preds PREDS
  --sft SFT             where make_sft_distill.py wrote info.json
  --config CONFIG
```

## `07_summary_routing`

### `07_summary_routing/analyze_summary.py`

```text
usage: analyze_summary.py [-h] --dataset DATASET [--router ROUTER]
                          [--split SPLIT] [--tag TAG] [--preds PREDS]
                          [--data DATA] [--config CONFIG]

07_summary_routing · Step 3: compare last / full / summary routing.

options:
  -h, --help         show this help message and exit
  --dataset DATASET
  --router ROUTER
  --split SPLIT
  --tag TAG
  --preds PREDS
  --data DATA
  --config CONFIG
```

### `07_summary_routing/route_conversations.py`

```text
usage: route_conversations.py [-h] --dataset DATASET [--split {val,test}]
                              [--config CONFIG] [--data DATA] [--out OUT]
                              [--tag TAG] [--model MODEL]
                              --mode {last,full,summary}
                              [--conv-file CONV_FILE]

07_summary_routing · Step 2: route the synthetic conversations with the
prompted LLM, using one of three inputs.

options:
  -h, --help            show this help message and exit
  --dataset DATASET     banking77 | clinc150
  --split {val,test}
  --config CONFIG
  --data DATA           prepared data (01_data_preparation)
  --out OUT             where predictions are saved
  --tag TAG             suffix of the prediction file, e.g. gold_500
  --model MODEL         override the model name from the config
  --mode {last,full,summary}
                        what the router sees
  --conv-file CONV_FILE
                        override the conversation file name
```

### `07_summary_routing/summarize.py`

```text
usage: summarize.py [-h] --dataset DATASET [--split {val,test}]
                    [--config CONFIG] [--data DATA]

options:
  -h, --help          show this help message and exit
  --dataset DATASET
  --split {val,test}
  --config CONFIG
  --data DATA
```

## `08_confidence_cascade`

### `08_confidence_cascade/calibration.py`

```text
usage: calibration.py [-h] --dataset DATASET --specs SPECS [SPECS ...]
                      [--split SPLIT] [--mode MODE] [--preds PREDS]
                      [--data DATA] [--config CONFIG]

08_confidence_cascade · Step 1: calibration of router confidences with
temperature scaling.

options:
  -h, --help            show this help message and exit
  --dataset DATASET
  --specs SPECS [SPECS ...]
                        router or router:tag
  --split SPLIT
  --mode MODE
  --preds PREDS
  --data DATA
  --config CONFIG
```

### `08_confidence_cascade/run_cascade.py`

```text
usage: run_cascade.py [-h] --dataset DATASET [--stages STAGES [STAGES ...]]
                      [--delta DELTA] [--mode MODE] [--preds PREDS]
                      [--data DATA] [--config CONFIG]

08_confidence_cascade · Step 2: the confidence cascade embedding -> QLoRA
small model -> prompted LLM.

options:
  -h, --help            show this help message and exit
  --dataset DATASET
  --stages STAGES [STAGES ...]
                        stage specs; default: cascade.stages in the config
  --delta DELTA         max accuracy drop vs the LLM on validation (default:
                        config)
  --mode MODE
  --preds PREDS
  --data DATA
  --config CONFIG
```

## `09_router_comparison`

### `09_router_comparison/compare.py`

```text
usage: compare.py [-h] --dataset DATASET --specs SPECS [SPECS ...] [--ref REF]
                  [--split SPLIT] [--mode MODE] [--n-boot N_BOOT]
                  [--preds PREDS] [--data DATA] [--config CONFIG]

09_router_comparison · Final comparison table of all routers, with paired
significance tests against a reference.

options:
  -h, --help            show this help message and exit
  --dataset DATASET
  --specs SPECS [SPECS ...]
                        router or router:tag, in table order
  --ref REF             reference router for the significance tests, e.g.
                        llm_prompted
  --split SPLIT
  --mode MODE
  --n-boot N_BOOT
  --preds PREDS
  --data DATA
  --config CONFIG
```

## Shared

### `python -m routing.qlora`

```text
usage: qlora.py [-h] [--model MODEL] sft_dir adapter_dir

QLoRA training with the single fixed configuration

positional arguments:
  sft_dir        folder with train.jsonl and valid.jsonl (from make_sft_*.py)
  adapter_dir    where the trained adapter is written

options:
  -h, --help     show this help message and exit
  --model MODEL
```
