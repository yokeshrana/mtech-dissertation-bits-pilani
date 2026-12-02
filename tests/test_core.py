import numpy as np
import pytest

from routing import metrics as M
from routing import tech
from routing.prompts import LETTERS, build_messages, parse_agent, render_input, select_shots, sft_record
from routing.schema import AGENTS, K, single_turn

# technique-specific code lives in <name>/
cas = tech.load("08_confidence_cascade", "cascade")
_prep = tech.load("01_data_preparation", "dataset_prep")
build_conversations, stratified_split = _prep.build_conversations, _prep.stratified_split
_mapping = tech.load("01_data_preparation", "mapping")
BANKING77, CLINC150, intent_to_label = _mapping.BANKING77, _mapping.CLINC150, _mapping.intent_to_label


def toy_examples(n_per_agent: int = 10, seed: int = 0, split: str = "train"):
    """Small fixed set of labelled messages (3 intents per agent) for testing data-handling functions."""
    import random

    rng = random.Random(seed)
    out = []
    for lab, agent in enumerate(AGENTS):
        for i in range(n_per_agent):
            out.append(single_turn(f"t-{split}-{agent}-{i}", f"{agent} question {i}", lab, intent=f"{agent}_{i % 3}", source="test"))
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------- mapping
def test_mapping_sizes_and_no_duplicates():
    assert sum(len(v) for v in BANKING77.values()) == 77
    assert sum(len(v) for v in CLINC150.values()) == 30
    assert set(BANKING77) == set(AGENTS) == set(CLINC150)
    for src in ("banking77", "clinc150"):
        intent_to_label(src, AGENTS)  # raises on duplicates


# ------------------------------------------------------------------- data
def test_conversations_structure():
    ex = toy_examples(30)
    convs = build_conversations(ex, seed=1)
    assert len(convs) == len(ex)
    for c in convs:
        assert c.turns[-1].role == "user" and c.turns[0].role == "user"
        assert [t.role for t in c.turns] == ["user", "assistant"] * (len(c.turns) // 2) + ["user"]
        assert c.kind in {"consistent", "shift", "elliptical"}
    kinds = {c.kind for c in convs}
    assert kinds == {"consistent", "shift", "elliptical"}


def test_elliptical_final_turn_has_no_signal_but_history_has_topic():
    ex = toy_examples(30)
    ell = [c for c in build_conversations(ex, {"elliptical": 1.0}, seed=2)]
    # The topic turn directly before the follow-up equals an original example text of the label.
    texts_by_label = {}
    for e in ex:
        texts_by_label.setdefault(e.label, set()).add(e.latest)
    for c in ell:
        assert c.turns[-3].text in texts_by_label[c.label]


def test_stratified_split_keeps_intents():
    ex = toy_examples(40)
    keep, held = stratified_split(ex, 0.2, seed=0)
    assert len(keep) + len(held) == len(ex)
    assert {e.id for e in keep}.isdisjoint({e.id for e in held})
    # not sorted by intent: a prefix (--limit N) must be representative
    assert [e.intent for e in held] != sorted(e.intent for e in held)
    assert len({e.label for e in held[:20]}) > 1


# ----------------------------------------------------------------- prompts
def test_prompt_roundtrip_and_parse():
    ex = toy_examples(10)[0]
    for dec in ("json", "letter"):
        msgs = build_messages(ex, "last", dec)
        assert msgs[0]["role"] == "system" and msgs[-1]["content"].endswith(ex.latest)
    rec = sft_record(ex, 2)
    assert rec["messages"][-1] == {"role": "assistant", "content": LETTERS[2]}
    assert parse_agent('{"agent": "disputes"}') == 1
    assert parse_agent("I think account_access is right") == 2
    assert parse_agent("no idea") is None


def test_summary_mode_requires_summary():
    ex = build_conversations(toy_examples(5), seed=0)[0]
    with pytest.raises(ValueError):
        render_input(ex, "summary")
    ex.summary = "customer asks about a transfer"
    assert "customer asks about a transfer" in render_input(ex, "summary")


def test_select_shots_balanced():
    shots = select_shots(toy_examples(40), 3, seed=0)
    assert len(shots) == 3 * K
    assert {s.label for s in shots} == set(range(K))


# ----------------------------------------------------------------- routers
def test_ece_perfect_and_overconfident():
    y = np.array([0, 1, 0, 1])
    perfect = np.array([[1.0, 0], [0, 1.0], [1.0, 0], [0, 1.0]])
    assert M.ece(perfect, y) == pytest.approx(0)
    over = np.array([[0.99, 0.01]] * 4)  # right half the time but 99% confident
    assert M.ece(over, y) == pytest.approx(0.49, abs=1e-6)


def test_temperature_scaling_reduces_ece_on_overconfident_model():
    rng = np.random.default_rng(0)
    n, k = 4000, 4
    y = rng.integers(0, k, n)
    logits = rng.normal(size=(n, k))
    logits[np.arange(n), y] += 1.0
    probs = np.exp(logits * 4) / np.exp(logits * 4).sum(1, keepdims=True)  # overconfident
    T = M.fit_temperature(probs, y)
    assert T > 1.5
    assert M.ece(M.apply_temperature(probs, T), y) < M.ece(probs, y)


def test_mcnemar_and_bootstrap():
    a = np.array([1] * 90 + [0] * 10, dtype=bool)
    b = np.array([1] * 60 + [0] * 40, dtype=bool)
    mc = M.mcnemar_exact(a, b)
    assert mc["p"] < 1e-4
    d = M.paired_bootstrap_diff(a, b, n_boot=2000, seed=0)
    assert d["diff"] == pytest.approx(0.3) and d["lo"] > 0
    same = M.mcnemar_exact(a, a)
    assert same["p"] == 1.0


def test_holm_monotone_and_bounded():
    adj = M.holm([0.01, 0.04, 0.03])
    assert adj[0] == pytest.approx(0.03) and all(0 <= x <= 1 for x in adj)


# ----------------------------------------------------------------- cascade
def _stage(name, acc, conf_correct, conf_wrong, cost, y, k=4, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    correct = rng.random(n) < acc
    probs = np.full((n, k), 0.0)
    for i in range(n):
        pred = y[i] if correct[i] else (y[i] + 1) % k
        c = conf_correct if correct[i] else conf_wrong
        probs[i] = (1 - c) / (k - 1)
        probs[i, pred] = c
    return cas.Stage(name, probs, np.full(n, cost * 1000), np.full(n, cost))


def test_cascade_costs_and_monotonicity():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 4, 3000)
    stages = [_stage("emb", 0.85, 0.95, 0.5, 0.001, y, seed=1),
              _stage("slm", 0.92, 0.97, 0.5, 0.01, y, seed=2),
              _stage("llm", 0.96, 1.0, 1.0, 0.1, y, seed=3)]
    never = cas.simulate(stages, [1.01, 1.01])
    assert never["cost"].mean() == pytest.approx(0.111)  # pays for every stage
    always_first = cas.simulate(stages, [0.0, 0.0])
    assert always_first["cost"].mean() == pytest.approx(0.001)
    assert (always_first["stage"] == 0).all()
    th, info = cas.tune_thresholds(stages, y, delta=0.02)
    sim = cas.simulate(stages, th)
    assert (sim["pred"] == y).mean() >= info["reference_accuracy"] - 0.02 - 1e-9
    assert sim["cost"].mean() < never["cost"].mean()


# ----------------------------------------------------------- offline backend + pipeline




def test_cascade_reference_is_best_single_stage_not_last():
    """When a cheap stage beats the LLM, the cascade is judged against that stage, not the weaker LLM."""
    rng = np.random.default_rng(2)
    y = rng.integers(0, 4, 3000)
    stages = [_stage("emb", 0.95, 0.95, 0.5, 0.001, y, seed=1),
              _stage("slm", 0.80, 0.9, 0.5, 0.01, y, seed=2),
              _stage("llm", 0.78, 1.0, 1.0, 0.1, y, seed=3)]
    th, info = cas.tune_thresholds(stages, y, delta=0.01)
    assert info["reference_stage"] == "emb"
    assert info["reference_accuracy"] == pytest.approx((stages[0].probs.argmax(1) == y).mean())
    assert (cas.simulate(stages, th)["pred"] == y).mean() >= info["reference_accuracy"] - 0.01 - 1e-9


# ------------------------------------------------------------ label budgets and QLoRA schedule


def test_budget_subsets_are_nested_and_shared():
    from routing.sft import budget_subset

    train = toy_examples(n_per_agent=50)
    small, large = budget_subset(train, 20, 100, seed=42), budget_subset(train, 60, 100, seed=42)
    assert [e.id for e in large[:20]] == [e.id for e in small]          # nested
    assert {e.id for e in large} <= {e.id for e in train[:100]}         # drawn from the labelling pool only
    assert [e.id for e in budget_subset(train, 20, 100, seed=42)] == [e.id for e in small]  # deterministic
    with pytest.raises(ValueError):
        budget_subset(train, 101, 100)


def test_qlora_schedule_is_epoch_based():
    from routing import qlora

    batch = qlora.QLORA_ARGS["batch-size"]
    assert qlora.schedule(10)["iters"] == qlora.MIN_ITERS                       # floor for tiny budgets
    big = qlora.schedule(3000)
    assert big["iters"] == int(np.ceil(qlora.EPOCHS * 3000 / batch))            # same epochs for every budget
    assert big["save-every"] == big["iters"]


# ------------------------------------------------------------------ agent cards


def test_agent_cards_cover_every_agent_and_are_used_per_dataset():
    from routing.prompts import prompt_digest, system_prompt
    from routing.schema import AGENT_CARDS, AGENT_DESCRIPTIONS

    for dataset, card in AGENT_CARDS.items():
        assert set(card) == set(AGENTS) and dataset in ("banking77", "clinc150")
    assert system_prompt("letter", "banking77") != system_prompt("letter", "clinc150")
    assert AGENT_DESCRIPTIONS["payments"] in system_prompt("json", "unknown")    # fallback
    ex = single_turn("x", "my card was declined", 0, source="clinc150")
    assert build_messages(ex, "last", "letter")[0]["content"] == system_prompt("letter", "clinc150")
    assert prompt_digest("json", "banking77") != prompt_digest("json", "clinc150")
