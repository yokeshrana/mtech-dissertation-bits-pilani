# Concepts and theory

The ideas behind each technique, in the order the techniques run.

## The routing problem

A customer message *x* must be assigned to one of four agents *y* ∈ {payments, disputes, account access, general help}.
This is a **4-class text classification** problem. Every router produces a probability for each agent, *p(y | x)*, and
routes to the most likely one. Routers differ in **how** they compute *p(y | x)*, and therefore in accuracy, speed, memory and
cost per query.

| Router | How *p(y \| x)* is obtained | Learns from labels? |
|---|---|---|
| 02 · Embedding classifier | linear classifier on a sentence vector | yes, all training labels |
| 03 · Prompted LLM | the LLM writes the agent name | no, only a few examples in the prompt |
| 04 · Prompted SLM | scores of the letters A–D as the next token | no, only a few examples in the prompt |
| 05 · QLoRA SLM | same scores, after fine-tuning on human labels | yes, N human labels |
| 06 · Distilled SLM | same scores, after fine-tuning on LLM labels | yes, LLM labels instead of human ones |

## 02 · Embedding classifier (classic ML baseline)

**Sentence embeddings.** A sentence encoder maps any text to a fixed-length vector so that sentences with similar
meaning have nearby vectors. Sentence-BERT [11] obtains such vectors by fine-tuning BERT in a siamese set-up. We use
`all-MiniLM-L6-v2`, a small Sentence-Transformers model that gives a 384-dimensional vector *e(x)*. It is **frozen**: never
trained here.

**Logistic regression.** A linear layer turns the vector into four scores, and softmax turns scores into probabilities:

```text
p(y | x) = softmax(W · e(x) + b)
```

*W* and *b* are learned from the labelled training set by minimising cross-entropy with L2 regularisation (C = 10).
This is the standard intent-detection approach used before LLMs: fast (milliseconds), cheap, and accurate when labels
are plentiful [12].

## 03 · Prompted LLM (reference and teacher)

**In-context (few-shot) learning.** A large language model is not trained for the task. Instead the prompt contains the
four agent descriptions and **5 example messages per agent with their correct agent**. The model infers the task from
these examples.

**Structured output.** The model is asked to answer only with JSON, `{"agent": "disputes"}`, which is parsed into a label.
The answer is a single choice, so the probabilities are one-hot (1 for the chosen agent): this router has **no confidence
score**.

**Why it is the reference.** It needs no training data and adapts to new agents by editing the prompt, but every query
pays for a long prompt on a 7B-parameter model, so it is the slowest and most expensive router. It is also the **teacher**
for distillation (06) and the last stage of the cascade (08).

## 04 · Prompted SLM

The same few-shot idea with a small language model (1.5B parameters, 3 examples per agent). Instead of generating text, the
model is asked to answer with one letter (A = payments, B = disputes, C = account access, D = general help), and we read
the model's **next-token probabilities** for the four letters:

```text
p(agent k | x) = exp(z_k) / Σ_j exp(z_j)      z_k = logit of letter k as the next token
```

This gives a real confidence score from a single forward pass, without generating any text.

## 05 · QLoRA fine-tuning

Fine-tuning adapts the small model to the task by training it on labelled examples. Updating all 1.5 billion weights is
expensive, so two ideas make it fit on a laptop.

**LoRA (Low-Rank Adaptation) [9].** The pretrained weight matrix *W₀* (size *d × k*) is frozen. A small trainable update
of low rank *r* is added:

```text
W = W₀ + B · A        B: d × r,  A: r × k,  r ≪ min(d, k)
```

Only *A* and *B* are trained: a tiny fraction of the parameters, saved as a small "adapter".

**QLoRA [8].** The frozen base weights *W₀* are additionally stored in **4-bit** precision, which cuts the model's memory
roughly fourfold. Gradients flow through the frozen 4-bit model into the LoRA adapters, which are trained in higher
precision. (The QLoRA paper uses the NF4 4-bit format on NVIDIA GPUs; here MLX's 4-bit quantization is used on Apple
silicon.)

**Training objective.** Each training example is a prompt (system message + customer message) and the correct letter.
The loss is the cross-entropy of that letter; the prompt itself is masked out of the loss. One fixed configuration is used
for every run (16 adapted layers, learning rate 1e-4, batch size 4, 3 epochs with at least 100 steps, seed 42), so that
differences between runs come only from the training data. Training length is fixed in passes over the data rather than
in steps, so small and large label budgets see their examples equally often.

**Label budgets.** Training is repeated with **N = 50, 100, 250, 500, 1,000 and 3,000 human labels** to show how accuracy
depends on the amount of labelled data. These are the baselines for distillation, which uses the same N questions.

## 06 · Distillation

**Knowledge distillation [6].** A large **teacher** model transfers what it knows to a small **student** model by letting the
student learn from the teacher's outputs instead of (or in addition to) human labels. Hinton et al. train the student on
the teacher's *soft* probability distribution.

**What is done here: hard-label distillation.** The prompted LLM (03) labels 3,000 training questions; its chosen agent
becomes the training label; the small model is then trained with exactly the same QLoRA set-up as 05. No human labels of
those questions are used. (The LLM answers in JSON, so only its hard choice is available, not soft probabilities.)
Distilling step-by-step [7] showed that small models trained on LLM outputs can match or beat few-shot LLMs with far less
data, which motivates the comparison below.

### 05 vs 06: the same training, different labels

| | 05 · QLoRA fine-tuning | 06 · Distillation |
|---|---|---|
| Model and training | Qwen2.5-1.5B, same QLoRA configuration | identical |
| Labels come from | **humans** (gold labels) | **the LLM** (teacher labels) |
| Number of labels | 50 – 1,000 | 3,000 |
| Human labelling needed | N labels | none for the training questions |
| Question | how good is the small model with few human labels? | can the student match its teacher without human labels? |

Because everything except the label source is held constant, any accuracy difference comes from the labels. Two things are
measured: how close the student gets to its teacher, and how many human labels (05) would be needed to match it. The
teacher's agreement with the human labels on those 3,000 questions is also reported, since a student cannot be expected to
beat the labels it learns from.

## 07 · Summary-conditioned routing

In a conversation, the latest message may not say what it is about ("Yes, please."). The router then needs earlier turns.
Three inputs are compared:

| Input | Router sees | Cost per turn |
|---|---|---|
| last | latest message only | lowest, but fails on follow-ups |
| full | the whole conversation | grows with every turn |
| summary | a summary of ≤ 40 words + the latest message | roughly constant |

The test conversations are built in three kinds: **consistent** (history on the same topic), **shift** (history on other
topics, which may distract a full-history router) and **elliptical** (the last message is a content-free follow-up, so only
the history tells the topic). Accuracy is reported per kind, together with input tokens and latency.

## 08 · Calibration and the confidence cascade

**Calibration.** A router is *calibrated* if, among answers given with confidence 0.8, about 80% are correct. Modern neural
networks are often over-confident [10]. Calibration is measured by the **expected calibration error**:

```text
ECE = Σ_b (n_b / n) · | accuracy(b) − confidence(b) |      over 15 equal-width confidence bins b
```

**Temperature scaling [10].** One parameter *T* rescales a router's scores before softmax:

```text
p_T(y | x) = softmax(z / T)        T > 1 softens over-confident outputs, T < 1 sharpens them
```

*T* is fitted on validation data by minimising negative log-likelihood, then applied unchanged to the test data. It does
not change which agent is chosen, only how confident the router is.

**Cascade [1], [3], [4].** Routers are tried from cheapest to most expensive, and a query stops at the first one that is
confident enough:

```text
stage 1  embedding classifier   accept if max p ≥ t1, else go on
stage 2  QLoRA small model      accept if max p ≥ t2, else go on
stage 3  prompted LLM           always answers
cost(query) = sum of the costs of every stage the query visited
```

The thresholds t1, t2 are chosen on **validation** data: the cheapest pair whose accuracy stays within δ = 1 point of the
best single stage alone (the reference: normally the LLM, but whichever stage is most accurate on its own). They are then evaluated once on the test data. Calibration matters because a threshold is only meaningful
if the confidence behind it is honest.

## Statistical testing

Every router answers the **same** test questions, so all comparisons are **paired**.

| Test | Question | How |
|---|---|---|
| Exact McNemar | Do two routers differ in accuracy? | only questions where exactly one router is right count; with *b* = A right / B wrong and *c* = the reverse, under "no difference" *b* follows Binomial(*b + c*, 0.5) |
| Paired bootstrap | How large is the difference? | resample the test questions with replacement 10,000 times; the middle 95% of the accuracy differences is the confidence interval |
| Holm correction | Is it still significant after several comparisons? | sort the *m* p-values; multiply the *i*-th smallest by (*m − i + 1*), keeping the order; significant if below 0.05 |
| Wilcoxon signed-rank | Is one router faster? | paired test on per-query latencies |
| Non-inferiority | Is the cascade no worse than the LLM? | the lower end of the accuracy-difference interval must be above −δ (−1 point) |

## Cost per 1,000 queries

All models run locally, so there is no bill. Cost is estimated from the tokens each router processes, priced at the
per-token rates of comparable hosted models:

```text
cost per 1,000 queries = 1,000 × mean over queries of (input tokens × input price + output tokens × output price)
```

References in brackets are listed on the [References](REFERENCES.md) page.
