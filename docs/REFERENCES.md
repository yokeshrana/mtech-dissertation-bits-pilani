# References and how they are used

Each paper from the dissertation outline is listed with one short quotation from its abstract, what this dissertation takes
from it, and where that idea appears in the project. Quotations are kept short; the full papers are in the `papers/` folder of the repository.

## At a glance

| Ref | Paper | Used for | Objective |
|---|---|---|---|
| [1] | FrugalGPT | cascade idea: cheap model first, escalate when unsure | 5 |
| [2] | RouteLLM | learned routing between a strong and a weak model | 2, 5 |
| [3] | AutoMix | escalate based on the small model's own reliability | 5 |
| [4] | Hybrid LLM | tunable quality–cost threshold; savings reported as fewer large-model calls | 5 |
| [5] | EcoAssistant | hierarchy of assistants, cheaper ones tried first | 5 |
| [6] | Hinton et al. | knowledge distillation: teacher → student | 3 |
| [7] | Distilling step-by-step | small models trained on LLM outputs with little data | 3 |
| [8] | QLoRA | fine-tuning a 4-bit model with adapters on a laptop | 2, 3 |
| [9] | LoRA | low-rank adapters on a frozen model | 2, 3 |
| [10] | Guo et al. | temperature scaling, ECE, reliability diagrams | 5 |
| [11] | Sentence-BERT | frozen sentence encoder for the embedding router | 2 |
| [12] | Rodrigues and Vas | when a prompted LLM should replace a fine-tuned classifier | 2 |
| [13] | Zhao et al. (added) | contextual calibration of a prompted model's answer scores | 2, 5 |

## Routing and cascades

### [1] FrugalGPT

L. Chen, M. Zaharia, J. Zou. *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance.*
[arXiv:2305.05176](https://arxiv.org/abs/2305.05176), 2023.

> "a simple yet flexible instantiation of LLM cascade"

- **What we take:** the LLM cascade. Queries go to cheaper models first and move to a stronger model only when the answer
  is not trusted.
- **Where it is used:** the three-stage cascade (embedding → QLoRA small model → LLM) in `08_confidence_cascade/cascade.py`,
  Objective 5, [Methodology RQ4](METHODOLOGY.md#rq4-calibration-and-cascade-design).
- **How we differ:** FrugalGPT cascades *answer-generating* LLMs with a learned scorer; we cascade the *routing decision*
  and use calibrated confidence as the stopping signal.

### [2] RouteLLM

I. Ong et al. *RouteLLM: Learning to Route LLMs with Preference Data.* [arXiv:2406.18665](https://arxiv.org/abs/2406.18665), 2024.

> "efficient router models that dynamically select between a stronger and a weaker LLM"

- **What we take:** the framing of routing as a cost–quality trade-off between a strong and a weak model, judged by how
  many strong-model calls can be avoided at a given quality.
- **Where it is used:** the four-router comparison (Objective 2) and the cost savings reported for the cascade (Objective 5).

### [3] AutoMix

P. Aggarwal, A. Madaan et al. *AutoMix: Automatically Mixing Language Models.* [arXiv:2310.12963](https://arxiv.org/abs/2310.12963), 2023.

> "strategically routes queries to larger LMs"

- **What we take:** escalating to a larger model based on how reliable the smaller model's output looks.
- **Where it is used:** the cascade's escalation rule. We use temperature-scaled top-label confidence instead of
  AutoMix's self-verification.
- **Citation note:** arXiv lists Pranjal Aggarwal as first author; the outline's "A. Madaan et al." should be corrected.

### [4] Hybrid LLM

D. Ding et al. *Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing.* [arXiv:2404.14618](https://arxiv.org/abs/2404.14618), 2024.

> "up to 40% fewer calls to the large model"

- **What we take:** a router with a threshold that can be tuned to trade quality for cost, and reporting savings as the
  share of queries kept away from the large model.
- **Where it is used:** validation-tuned thresholds t1 and t2 and the "stage fractions" column of the cascade table.

### [5] EcoAssistant

J. Zhang et al. *EcoAssistant: Using LLM Assistant More Affordably and Accurately.* [arXiv:2310.03046](https://arxiv.org/abs/2310.03046), 2023.

> "answer code-driven queries more affordably and accurately"

- **What we take:** a hierarchy of assistants where cheaper ones are tried first.
- **Where it is used:** the ordering of the cascade stages from cheapest to most expensive, and the literature review.

## Distillation

### [6] Distilling the Knowledge in a Neural Network

G. Hinton, O. Vinyals, J. Dean. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531), NIPS Deep Learning Workshop, 2014.

> "compress the knowledge in an ensemble into a single model"

- **What we take:** the teacher–student idea behind Objective 3: a large model's knowledge is transferred to a smaller one.
- **Where it is used:** `06_distillation` (teacher labels → `make_sft_distill.py` → QLoRA), [Methodology RQ2](METHODOLOGY.md#rq2-distillation-design).
- **How we differ:** Hinton et al. train on the teacher's soft probabilities. Our LLM teacher outputs a single JSON answer, so
  we use **hard-label** distillation (the teacher's chosen agent); soft-label distillation is
  future work.

### [7] Distilling Step-by-Step!

C.-Y. Hsieh et al. *Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes.*
[arXiv:2305.02301](https://arxiv.org/abs/2305.02301), Findings of ACL, 2023.

> "extracts LLM rationales as additional supervision for training small models"

- **What we take:** small models can be trained from LLM-generated labels and can need far less data than standard training.
  This motivates comparing the distilled student with gold-label students at small label budgets.
- **Where it is used:** gold and distilled students trained on the same N questions, N ∈ {50, 100, 250, 500, 1000, 3000} (Objective 3).
- **How we differ:** we distil labels only, not rationales.

## Efficient fine-tuning

### [8] QLoRA

T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.*
[arXiv:2305.14314](https://arxiv.org/abs/2305.14314), NeurIPS, 2023.

> "backpropagates gradients through a frozen, 4-bit quantized pretrained language model into Low Rank Adapters"

- **What we take:** the training method for every small-model student: a 4-bit quantized Qwen2.5-1.5B with LoRA adapters.
- **Where it is used:** `src/routing/qlora.py` (one fixed configuration, as the outline's scope requires), the `slm_qlora`
  router, Objectives 2 and 3.

### [9] LoRA

E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* [arXiv:2106.09685](https://arxiv.org/abs/2106.09685), ICLR, 2022.

> "freezes the pre-trained model weights"

- **What we take:** low-rank adapters trained on top of frozen weights, which keeps fine-tuning cheap enough for a MacBook.
- **Where it is used:** the adapter layers trained by `05_qlora_finetuning/train.py` and `06_distillation/train.py` (16 layers, learning rate 1e-4).

## Calibration, embeddings and intent detection

### [10] On Calibration of Modern Neural Networks

C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599), ICML, 2017.

> "surprisingly effective at calibrating predictions"

(said of temperature scaling)

- **What we take:** temperature scaling fitted on validation data, expected calibration error (ECE) with equal-width bins,
  and reliability diagrams.
- **Where it is used:** `metrics.fit_temperature`, `metrics.ece`, `08_confidence_cascade/calibration.py`, and the calibrated confidences
  that drive the cascade (Objective 5).

### [11] Sentence-BERT

N. Reimers, I. Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.*
[arXiv:1908.10084](https://arxiv.org/abs/1908.10084), EMNLP-IJCNLP, 2019.

> "a modification of the pretrained BERT network"

- **What we take:** fixed-size sentence embeddings that a lightweight classifier can use directly.
- **Where it is used:** the embedding router: frozen `all-MiniLM-L6-v2` (a Sentence-Transformers model) with logistic
  regression, `EmbeddingRouter` in `02_embedding_classifier/embedding_router.py`, and stage 1 of the cascade.

### [12] When Do LLMs Replace Fine-Tuned NLU?

C. Rodrigues, O. Vas. *When Do LLMs Replace Fine-Tuned NLU? A Decision Framework for Intent Detection in Production
Conversational Systems.* [arXiv:2608.20371](https://arxiv.org/abs/2608.20371), 2026.

> "the honest answer is: it depends on the intent space"

- **What we take:** the question of when a prompted LLM is worth its cost compared with a fine-tuned classifier. Their
  framework favours fine-tuned models for stable, well-labelled intent sets and LLMs for changing or label-scarce ones.
- **Where it is used:** the motivation and discussion for Objective 2 (embedding and QLoRA routers vs the prompted LLM), and
  the label-scarcity angle of Objective 3.

## Added after the outline

### [13] Calibrate Before Use

Z. Zhao, E. Wallace, S. Feng, D. Klein, S. Singh. *Calibrate Before Use: Improving Few-Shot Performance of Language
Models.* [arXiv:2102.09690](https://arxiv.org/abs/2102.09690), ICML, 2021.

- **What we take:** contextual calibration. A prompted model is biased towards some answers regardless of the input;
  its answer probabilities for content-free inputs ("N/A") estimate that bias, and dividing by them corrects it.
- **Where it is used:** the prompted small model (`04_prompted_slm`, `calibrate: true` in the config), which without it
  answered "A" for most CLINC150 queries; [Methodology](METHODOLOGY.md#prompting-the-language-model-routers).
- **How we differ:** applied to the four agent letters of a routing prompt, with the same few-shot examples as the query.

## Datasets

| Dataset | Paper | Used as |
|---|---|---|
| Banking77 | I. Casanueva et al. *Efficient Intent Detection with Dual Sentence Encoders.* [arXiv:2003.04807](https://arxiv.org/abs/2003.04807), NLP4ConvAI 2020 | 77 intents mapped to 4 agents |
| CLINC150 | S. Larson et al. *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction.* [ACL D19-1131](https://aclanthology.org/D19-1131/), EMNLP-IJCNLP 2019 | banking and credit-card domains, 30 intents mapped to 4 agents |
