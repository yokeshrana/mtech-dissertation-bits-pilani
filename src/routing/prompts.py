"""Prompt construction shared by inference AND fine-tuning data generation.

Training and inference prompts must be byte-identical, so both import from here.
Two decoding formats:
  json   -> assistant replies {"agent": "payments"}   (structured output, LLM router)
  letter -> assistant replies "B"                      (single-token answer; its
            next-token log-probs give a probability per agent, used by SLMs)
The agent descriptions in the system prompt are the dataset's agent card (schema.AGENT_CARDS), chosen from the
example's `source`, so few-shot examples, the query and fine-tuning records always share one system prompt.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from typing import Sequence

from .schema import AGENTS, Example, agent_card

LETTERS: list[str] = [chr(ord("A") + i) for i in range(len(AGENTS))]

_INTRO = (
    "You are the routing component of a customer-support assistant. Read the customer's "
    "latest message (and any conversation context provided) and select the single "
    "specialist agent best suited to handle it.\n\nAgents:\n"
)


def system_prompt(decoding: str, dataset: str = "") -> str:
    card = agent_card(dataset)
    if decoding == "json":
        lines = "\n".join(f"- {a}: {card[a]}" for a in AGENTS)
        return _INTRO + lines + '\n\nRespond with only a JSON object: {"agent": "<agent name>"}.'
    if decoding == "letter":
        lines = "\n".join(f"{LETTERS[i]}) {a}: {card[a]}" for i, a in enumerate(AGENTS))
        return _INTRO + lines + "\n\nRespond with only the letter of the chosen agent."
    raise ValueError(f"unknown decoding {decoding!r}")


def prompt_digest(decoding: str, dataset: str) -> str:
    """Short hash of the system prompt, stored in run signatures so a prompt change never resumes an old run."""
    return hashlib.sha256(system_prompt(decoding, dataset).encode()).hexdigest()[:16]


def render_input(ex: Example, mode: str) -> str:
    """mode: last (latest message only) | full (whole history) | summary (summary + latest)."""
    if mode == "last":
        return f"Customer message: {ex.latest}"
    if mode == "full":
        return f"Conversation:\n{ex.history_text()}\n\nRoute the latest customer message."
    if mode == "summary":
        if ex.summary is None:
            raise ValueError(f"example {ex.id} has no summary; run 07_summary_routing/summarize.py first")
        return f"Conversation summary: {ex.summary}\nLatest customer message: {ex.latest}"
    raise ValueError(f"unknown mode {mode!r}")


def target(label: int, decoding: str) -> str:
    return json.dumps({"agent": AGENTS[label]}) if decoding == "json" else LETTERS[label]


def build_messages(ex: Example, mode: str, decoding: str, shots: Sequence[Example] = ()) -> list[dict]:
    msgs = [{"role": "system", "content": system_prompt(decoding, ex.source)}]
    for s in shots:
        msgs.append({"role": "user", "content": render_input(s, "last")})
        msgs.append({"role": "assistant", "content": target(s.label, decoding)})
    msgs.append({"role": "user", "content": render_input(ex, mode)})
    return msgs


def sft_record(ex: Example, label: int, mode: str = "last", decoding: str = "letter") -> dict:
    """One chat-format training record (compatible with mlx_lm.lora `messages` data)."""
    msgs = build_messages(ex, mode, decoding)
    msgs.append({"role": "assistant", "content": target(label, decoding)})
    return {"messages": msgs}


def select_shots(train: Sequence[Example], k_per_agent: int, seed: int = 0) -> list[Example]:
    """k examples per agent, spreading across distinct intents, shuffled."""
    rng = random.Random(seed)
    shots: list[Example] = []
    for lab in range(len(AGENTS)):
        by_intent: dict[str, list[Example]] = defaultdict(list)
        for ex in train:
            if ex.label == lab:
                by_intent[ex.intent].append(ex)
        intents = sorted(by_intent)
        rng.shuffle(intents)
        for j in range(min(k_per_agent, sum(len(v) for v in by_intent.values()))):
            pool = by_intent[intents[j % len(intents)]]
            shots.append(rng.choice(pool))
    rng.shuffle(shots)
    return shots


def parse_agent(text: str) -> int | None:
    """Extract an agent index from model output (JSON first, then bare agent name)."""
    m = re.search(r"\{.*?\}", text, flags=re.S)
    if m:
        try:
            name = json.loads(m.group(0)).get("agent")
            if name in AGENTS:
                return AGENTS.index(name)
        except (json.JSONDecodeError, AttributeError):
            pass
    best, best_pos = None, len(text) + 1
    for i, a in enumerate(AGENTS):
        pos = text.find(a)
        if 0 <= pos < best_pos:
            best, best_pos = i, pos
    return best
