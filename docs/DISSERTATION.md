# Dissertation outline

## Identification

| | |
|---|---|
| **Title** | Agent Routing in Multi-Agent Conversational Systems for Customer Support |
| **Course** | AIMLCZG628T, Dissertation |
| **Programme** | M.Tech. in Artificial Intelligence and Machine Learning (WILP), Birla Institute of Technology & Science, Pilani |
| **Research area** | Artificial Intelligence |
| **Candidate** | Yokesh |

## People

| | Role | Name | Designation |
|---|---|---|---|
| **BITS Pilani** | Professor | Eht E Sham | Lead Instructor, WILP |
| **PayPal** | Supervisor / Mentor | Dheeraj Gandhi | Lead Product Manager, Bangalore |
| | Additional examiner | Logan Rangaswamy | Senior Engineering Manager, CSI Platform, Austin |

## Broad area of work

Agent routing for customer support sits at the intersection of natural language processing, machine learning and efficient
language-model deployment:

- **Natural language processing:** understanding customer queries and mapping them to the right specialist agent.
- **Machine learning:** embedding-based and fine-tuned classifiers, and their calibration.
- **Language models:** prompted LLMs compared with small language models, QLoRA fine-tuning, knowledge distillation, and
  inference and serving optimization.
- **Statistical evaluation:** routers compared on accuracy, latency, memory and cost with significance testing.

## Background

Customer-support chatbots increasingly use several specialist agents, such as payments, disputes, account access and general
help, and each customer turn must first be routed to the right one. Many production systems do this by prompting a large
language model (LLM) on every turn. That is accurate and flexible, but it adds latency and token cost to every turn, and both
grow as conversations get longer.

In customer-facing conversational assistants, routing quality, response time and inference cost directly affect customer
experience and operating cost. Smaller routers, knowledge distillation, conversation summaries and confidence-based escalation
are promising ways to lower both. This dissertation studies them under controlled conditions, using **public datasets and
open-weight models only, with no organization data**, so the findings are reproducible and independent of any internal system.

## Objectives

1. Review the state of the art in LLM-based, embedding-based and learned routing, cascades and distillation for
   customer-support systems.
2. Build and benchmark four routers (prompted LLM with few-shot structured output; embedding-based with a frozen sentence
   encoder and a lightweight classifier; small language model; QLoRA-fine-tuned small language model) on public datasets,
   measuring accuracy, latency, memory and cost per 1,000 queries.
3. Distill the LLM router into a small language model and evaluate whether it matches its teacher, particularly when labeled
   data is scarce.
4. Evaluate routing from a conversation summary plus the latest message against routing from the full history, on accuracy,
   input tokens and latency.
5. Design and evaluate a confidence-based cascade (embedding, then small model, then LLM), analyzing calibration and cost
   savings with statistical significance testing.

## Scope

Design, implement and evaluate the four routers (one open-weight small model fine-tuned with a single QLoRA configuration; a
frozen pretrained sentence encoder for the embedding router), the distillation pipeline, the summary-conditioned routing
experiment and the confidence-based cascade.

## How each objective is implemented

| # | Objective | Implemented in | Result |
|---|---|---|---|
| 1 | Literature review | [References](REFERENCES.md) | literature review chapter |
| 2 | Four routers benchmarked | `02_embedding_classifier`, `04_prompted_slm`, `05_qlora_finetuning`, `03_prompted_llm`, `09_router_comparison` | router comparison table |
| 3 | Distillation under label scarcity | `06_distillation`, compared with `05_qlora_finetuning` | student vs teacher, accuracy vs label budget |
| 4 | Summary vs full history | `07_summary_routing` | accuracy by conversation type, tokens, latency |
| 5 | Calibrated confidence cascade | `08_confidence_cascade` | calibration, cost and latency savings, significance |

| Scope item | Implemented as |
|---|---|
| Frozen pretrained sentence encoder | `sentence-transformers/all-MiniLM-L6-v2` + logistic regression |
| Small language model, single QLoRA configuration | Qwen2.5-1.5B-Instruct (4-bit), MLX, one fixed configuration |
| Prompted LLM, few-shot structured output | Qwen2.5-7B-Instruct (4-bit), 5 examples per agent, JSON answer |
| Distillation pipeline | the LLM labels training questions; the small model is QLoRA-trained on those labels |
| Summary-conditioned routing | last message, full history, or summary + last message, on synthetic conversations |
| Confidence-based cascade | embedding → small model → LLM, temperature scaling, thresholds tuned on validation |
| Statistical significance | exact McNemar, paired bootstrap, Holm correction |

Details: [Methodology](METHODOLOGY.md) · [Code structure](TECHNIQUES.md)

## Plan of work

| Phase | Dates | Work |
|---|---|---|
| Dissertation outline | 01 – 07 Nov 2026 | literature review, outline |
| Design and development | 08 Nov 2026 – 10 Jan 2027 | datasets; LLM, embedding and small-model routers; mid-semester report; QLoRA, distillation and summary-based routing |
| Testing | 11 – 25 Jan 2027 | benchmarking, calibration study, cascade, statistical analysis, conclusion |
| Dissertation review | 26 – 31 Jan 2027 | review by supervisor and additional examiner |
| Submission | 01 – 07 Feb 2027 | final review and submission |

## Data and models

- **Data:** Banking77 and CLINC150 (public). No customer, transaction or internal data of any organization is used.
- **Models:** open-weight Qwen2.5 instruct models and all-MiniLM-L6-v2, run locally on an Apple-silicon MacBook.
- **Conversations:** synthetic, built from single-turn utterances ([Architecture](ARCHITECTURE.md#synthetic-conversations)).
