"""Core data structures: the specialist agents, conversation turns and examples."""
from __future__ import annotations

from dataclasses import dataclass, field

# Specialist agents named in the dissertation outline (payments, disputes,
# account access, general help). Order defines label indices everywhere.
AGENTS: list[str] = ["payments", "disputes", "account_access", "general_help"]
K = len(AGENTS)

# Agent cards: what each specialist agent handles, written per dataset from the intent mapping in
# 01_data_preparation/mapping.py. A production router has the same information (each agent's remit), and a
# prompted model cannot otherwise know how the study groups arguable intents. Keep these in sync with mapping.py.
AGENT_CARDS: dict[str, dict[str, str]] = {
    "banking77": {
        "payments": (
            "sending, receiving or cancelling transfers and when they arrive; topping up (by card, bank transfer, "
            "cash or cheque, automatic top-up), top-up limits, verifying a top-up and failed or reverted top-ups; card payments, "
            "transfers and cash withdrawals that are pending, declined or failed; fees charged on transfers, "
            "top-ups, card payments or cash withdrawals; balance not updated after a transfer or deposit; "
            "beneficiaries that are not allowed"
        ),
        "disputes": (
            "card payments, cash withdrawals or direct debits the customer does not recognise; a payment charged "
            "twice or an extra charge on the statement; wrong amount of cash received; wrong exchange rate applied "
            "to a payment or withdrawal; requesting a refund or a refund not showing up; a reverted card payment; "
            "a compromised card"
        ),
        "account_access": (
            "activating or linking a card; a card, contactless or virtual card that does not work; a card "
            "swallowed by an ATM; a lost or stolen card or phone; changing the PIN, a blocked PIN or a forgotten "
            "passcode; verifying identity or source of funds and why it is needed; editing personal details; "
            "closing the account"
        ),
        "general_help": (
            "getting a physical, virtual, disposable or spare card and when it will arrive; a card about to "
            "expire; where the card is accepted, Apple Pay or Google Pay, ATM support, supported countries and "
            "currencies, Visa or Mastercard; exchanging currency in the app, exchange rates and exchange fees in "
            "general; age limits; "
            "disposable card limits"
        ),
    },
    "clinc150": {
        "payments": (
            "making a transfer; paying a bill, the bill balance, when a bill is due and the minimum payment; "
            "ordering checks; a card that was declined"
        ),
        "disputes": "reporting fraud or suspicious activity on an account or card",
        "account_access": (
            "a blocked account or freezing an account; changing the PIN; reporting a lost card; a damaged card "
            "or getting a new card; the status of a card or account application"
        ),
        "general_help": (
            "account balance and recent transactions; spending history; interest rates, APR and international "
            "fees; routing numbers; credit score and how to improve it; credit limit and changing it; rewards "
            "balance and redeeming rewards; card expiration date; how long a replacement card takes"
        ),
    },
}
# Short, dataset-independent descriptions (first prompt version, kept as the "descv1" baseline results).
AGENT_DESCRIPTIONS: dict[str, str] = {
    "payments": "payments, transfers, top-ups, fees, and pending or failed transactions",
    "disputes": "unrecognised or duplicate charges, refunds, fraud, and wrong amounts",
    "account_access": "PIN or passcode, card activation or blocking, identity verification, and account changes",
    "general_help": "general product information, card ordering and delivery, rates, limits, and how-to questions",
}


def agent_card(dataset: str) -> dict[str, str]:
    """Agent descriptions shown to prompted routers for `dataset` (falls back to the short descriptions)."""
    return AGENT_CARDS.get(dataset, AGENT_DESCRIPTIONS)


@dataclass
class Turn:
    role: str  # "user" or "assistant"
    text: str


@dataclass
class Example:
    """One routing decision. The last turn is the user message to be routed."""

    id: str
    turns: list[Turn]
    label: int
    intent: str = ""
    source: str = ""
    kind: str = "single"  # single | consistent | shift | elliptical
    summary: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def latest(self) -> str:
        return self.turns[-1].text

    @property
    def history(self) -> list[Turn]:
        return self.turns[:-1]

    def history_text(self) -> str:
        """Full conversation including the latest message."""
        return "\n".join(f"{t.role.capitalize()}: {t.text}" for t in self.turns)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "turns": [{"role": t.role, "text": t.text} for t in self.turns],
            "label": self.label,
            "intent": self.intent,
            "source": self.source,
            "kind": self.kind,
            "summary": self.summary,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Example":
        return cls(
            id=d["id"],
            turns=[Turn(**t) for t in d["turns"]],
            label=int(d["label"]),
            intent=d.get("intent", ""),
            source=d.get("source", ""),
            kind=d.get("kind", "single"),
            summary=d.get("summary"),
            extra=d.get("extra", {}) or {},
        )


def single_turn(id: str, text: str, label: int, intent: str = "", source: str = "") -> Example:
    return Example(id=id, turns=[Turn("user", text)], label=label, intent=intent, source=source)
