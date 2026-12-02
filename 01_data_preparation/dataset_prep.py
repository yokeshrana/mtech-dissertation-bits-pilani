"""01_data_preparation: dataset loading, intent -> agent mapping, stratified splits, synthetic conversations."""
from __future__ import annotations

import random
from collections import defaultdict

from mapping import intent_to_label  # sibling module in 01_data_preparation
from routing.schema import AGENTS, Example, Turn, single_turn

# ------------------------------------------------------------------ raw loading


def _hf_split(ds, split: str):
    return ds[split] if split in ds else None


def load_raw(name: str) -> dict[str, list[tuple[str, str]]]:
    """Return {split: [(text, intent_name)]} for 'banking77' or 'clinc150'.

    Needs the `datasets` package and network access on first use.
    """
    from datasets import load_dataset  # lazy: heavy import

    if name == "banking77":
        ds = load_dataset("PolyAI/banking77")
        names = ds["train"].features["label"].names
        text_key, label_key = "text", "label"
    elif name == "clinc150":
        ds = load_dataset("clinc/clinc_oos", "plus")
        names = ds["train"].features["intent"].names
        text_key, label_key = "text", "intent"
    else:
        raise ValueError(f"unknown dataset {name!r}")
    out: dict[str, list[tuple[str, str]]] = {}
    for split in ("train", "validation", "test"):
        part = _hf_split(ds, split)
        if part is None:
            continue
        out["val" if split == "validation" else split] = [
            (r[text_key], names[r[label_key]]) for r in part
        ]
    return out


def to_examples(raw: list[tuple[str, str]], source: str, split: str) -> list[Example]:
    """Map raw intents to agents. Unmapped intents (CLINC out-of-domain, oos) are dropped;
    for Banking77 an unmapped intent is an error because the whole dataset is in scope."""
    table = intent_to_label(source, AGENTS)
    out, unknown = [], set()
    for i, (text, intent) in enumerate(raw):
        key = intent.strip().lower().replace(" ", "_")
        if key not in table:
            unknown.add(intent)
            continue
        out.append(single_turn(f"{source}-{split}-{i}", text, table[key], intent=intent, source=source))
    if source == "banking77" and unknown:
        raise ValueError(f"Banking77 intents missing from mapping: {sorted(unknown)}")
    return out


def stratified_split(examples: list[Example], frac: float, seed: int) -> tuple[list[Example], list[Example]]:
    """Split off `frac` of each intent (rest kept as first element)."""
    rng = random.Random(seed)
    by_intent: dict[str, list[Example]] = defaultdict(list)
    for ex in examples:
        by_intent[ex.intent].append(ex)
    keep, held = [], []
    for intent in sorted(by_intent):
        items = by_intent[intent][:]
        rng.shuffle(items)
        n_held = max(1, round(len(items) * frac))
        held += items[:n_held]
        keep += items[n_held:]
    # Shuffle: otherwise files are sorted by intent, and the first N training questions
    # (distillation teacher pool) would cover only the alphabetically first intents.
    rng.shuffle(keep)
    rng.shuffle(held)
    return keep, held


def load_splits(name: str, val_frac: float = 0.1, seed: int = 42) -> dict[str, list[Example]]:
    raw = load_raw(name)
    train = to_examples(raw["train"], name, "train")
    test = to_examples(raw["test"], name, "test")
    if "val" in raw:
        val = to_examples(raw["val"], name, "val")
    else:
        train, val = stratified_split(train, val_frac, seed)
    return {"train": train, "val": val, "test": test}


# --------------------------------------------------- synthetic conversation builder

ASSISTANT_REPLIES = {
    "payments": [
        "I can help with that payment. Let me look into it for you.",
        "Thanks for the details. I'm checking the status of that transaction.",
    ],
    "disputes": [
        "I'm sorry about that. Let's look at the charge together.",
        "Thanks, I'll review that transaction so we can sort this out.",
    ],
    "account_access": [
        "I can help you get access sorted. One moment while I check your account.",
        "Thanks, let's get this fixed so you can use your account again.",
    ],
    "general_help": [
        "Happy to help with that. Here is what I can tell you.",
        "Good question. Let me find the right information for you.",
    ],
}

# Short follow-ups that carry no routing signal on their own: the correct agent is
# the one handling the topic earlier in the conversation.
ELLIPTICAL = [
    "Yes, please.", "Can you do that now?", "That didn't work.", "How long will it take?",
    "Ok, what's next?", "Is there anything else I need to do?", "Can you check again?",
    "Still nothing, what now?", "Thanks, and can you help with that?", "Yes, that's the one.",
    "No, it's still the same.", "Can you fix it?", "What should I do about it?",
    "Go ahead.", "Why is that happening?",
]

DEFAULT_MIX = {"consistent": 0.35, "shift": 0.30, "elliptical": 0.35}


def _choose_kind(rng: random.Random, mix: dict[str, float]) -> str:
    kinds, weights = zip(*mix.items())
    return rng.choices(kinds, weights=weights, k=1)[0]


def build_conversations(
    examples: list[Example],
    mix: dict[str, float] | None = None,
    min_hist: int = 1,
    max_hist: int = 3,
    seed: int = 0,
) -> list[Example]:
    """Create one synthetic multi-turn conversation per example.

    kind=consistent: earlier user turns are on the same agent as the final turn
        (history is redundant; tests whether a summary is enough).
    kind=shift: earlier user turns belong to OTHER agents; the final message is a
        new topic (history is a distractor; full history may hurt).
    kind=elliptical: the final user turn is a content-free follow-up ("Yes, please.");
        the label is the agent of the most recent substantive topic (history is
        required).

    LIMITATION: conversations are templated, not natural. State this in the
    dissertation, or add MultiWOZ / SGD as a complementary natural benchmark.
    """
    mix = mix or DEFAULT_MIX
    rng = random.Random(seed)
    by_label: dict[int, list[Example]] = defaultdict(list)
    for ex in examples:
        by_label[ex.label].append(ex)
    labels = sorted(by_label)
    out: list[Example] = []

    def reply(label: int) -> str:
        return rng.choice(ASSISTANT_REPLIES[AGENTS[label]])

    def pick(label: int, avoid_id: str) -> Example:
        cands = [e for e in by_label[label] if e.id != avoid_id] or by_label[label]
        return rng.choice(cands)

    for i, ex in enumerate(examples):
        kind = _choose_kind(rng, mix)
        n_hist = rng.randint(min_hist, max_hist)
        turns: list[Turn] = []
        if kind == "consistent":
            for _ in range(n_hist):
                h = pick(ex.label, ex.id)
                turns += [Turn("user", h.latest), Turn("assistant", reply(ex.label))]
            turns.append(Turn("user", ex.latest))
        elif kind == "shift":
            others = [lab for lab in labels if lab != ex.label] or labels
            for _ in range(n_hist):
                lab = rng.choice(others)
                h = pick(lab, ex.id)
                turns += [Turn("user", h.latest), Turn("assistant", reply(lab))]
            turns.append(Turn("user", ex.latest))
        else:  # elliptical
            if n_hist > 1 and len(labels) > 1 and rng.random() < 0.5:
                lab = rng.choice([lab for lab in labels if lab != ex.label])
                h = pick(lab, ex.id)
                turns += [Turn("user", h.latest), Turn("assistant", reply(lab))]
            turns += [Turn("user", ex.latest), Turn("assistant", reply(ex.label))]
            turns.append(Turn("user", rng.choice(ELLIPTICAL)))
        out.append(
            Example(
                id=f"conv-{ex.id}-{i}", turns=turns, label=ex.label, intent=ex.intent,
                source=ex.source, kind=kind,
            )
        )
    return out
