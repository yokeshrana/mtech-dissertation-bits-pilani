---
hide:
  - toc
  - navigation
---

<div class="hero" markdown>

<p class="kicker">M.Tech. AIML (WILP) Dissertation · BITS Pilani · AIMLCZG628T</p>

# Agent Routing in Multi-Agent Conversational Systems for Customer Support

<p class="lead">A support chatbot has four specialist agents: payments, disputes, account access and general help. Every customer message must first be routed to the right one. Prompting a large LLM on every turn is accurate but slow and costly. This dissertation tests cheaper ways to route, using public datasets and open-weight models only.</p>

[Read the outline](DISSERTATION.md){ .md-button .md-button--primary }
[Concepts and theory](THEORY.md){ .md-button }
[Methodology](METHODOLOGY.md){ .md-button }
[Code structure](TECHNIQUES.md){ .md-button }

</div>

<div class="people">
<span><b>Candidate</b> Yokesh</span>
<span><b>BITS Pilani</b> Eht E Sham (Professor)</span>
<span><b>PayPal</b> Dheeraj Gandhi (Supervisor / Mentor) · Logan Rangaswamy (Additional examiner)</span>
</div>

## Objectives

<div class="objectives">
<div class="obj"><span class="num">1</span><div class="txt"><b>Literature review</b><span>State of the art in LLM, embedding and learned routing, cascades and distillation</span></div><div class="tags"><a href="REFERENCES/">References</a></div></div>
<div class="obj"><span class="num">2</span><div class="txt"><b>Benchmark four routers</b><span>Embedding classifier, prompted LLM, prompted SLM and QLoRA SLM on accuracy, latency, memory and cost</span></div><div class="tags"><code>02</code><code>03</code><code>04</code><code>05</code><code>09</code></div></div>
<div class="obj"><span class="num">3</span><div class="txt"><b>Distillation</b><span>The LLM teaches a small model: does the student match its teacher when labels are scarce?</span></div><div class="tags"><code>05</code><code>06</code></div></div>
<div class="obj"><span class="num">4</span><div class="txt"><b>Summary vs full history</b><span>Route from a short summary + the latest message instead of the whole conversation</span></div><div class="tags"><code>07</code></div></div>
<div class="obj"><span class="num">5</span><div class="txt"><b>Confidence cascade</b><span>Embedding → small model → LLM, escalating only when unsure; calibration and cost savings</span></div><div class="tags"><code>08</code></div></div>
</div>

Numbers on the right are the code folders that implement each objective ([code structure](TECHNIQUES.md)).

## How the work fits together

<figure class="diagram module-workflow" markdown>
![Inputs, processing, and outputs for techniques 01 through 09](assets/diagrams/pipeline.svg)
</figure>

## Plan of work

<div class="phases">
<div class="done"><span class="d">01 – 07 Nov 2026</span><span class="n">Outline</span><span class="w">Literature review, outline approved</span></div>
<div class="now"><span class="d">08 Nov 2026 – 10 Jan 2027</span><span class="n">Design &amp; development</span><span class="w">Datasets, routers, mid-semester report, QLoRA, distillation, summary routing</span></div>
<div><span class="d">11 – 25 Jan 2027</span><span class="n">Testing</span><span class="w">Benchmarking, calibration, cascade, statistics, conclusion</span></div>
<div><span class="d">26 – 31 Jan 2027</span><span class="n">Review</span><span class="w">Supervisor and additional examiner feedback</span></div>
<div><span class="d">01 – 07 Feb 2027</span><span class="n">Submission</span><span class="w">Final review and submission</span></div>
</div>

## Status

<div class="status" markdown>
<div class="ok"><span class="k">Code (Objectives 2–5)</span><span class="v">Done, v0.4.0</span></div>
<div class="ok"><span class="k">Unit tests</span><span class="v">12 passing</span></div>
<div class="wait"><span class="k">Full runs on real models</span><span class="v">Starting</span></div>
<div class="wait"><span class="k">Results</span><span class="v">Pending</span></div>
</div>

!!! note "Scope and data"
    Only public datasets (Banking77, CLINC150) and open-weight models (Qwen2.5 instruct, all-MiniLM-L6-v2) are used,
    run locally. No organization data is used, so every result is reproducible.
