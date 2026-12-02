"""Core data structures: the specialist agents, conversation turns and examples."""
from __future__ import annotations

from dataclasses import dataclass, field

# Specialist agents named in the dissertation outline (payments, disputes,
# account access, general help). Order defines label indices everywhere.
AGENTS: list[str] = ["payments", "disputes", "account_access", "general_help"]
AGENT_DESCRIPTIONS: dict[str, str] = {
    "payments": "payments, transfers, top-ups, fees, and pending or failed transactions",
    "disputes": "unrecognised or duplicate charges, refunds, fraud, and wrong amounts",
    "account_access": "PIN or passcode, card activation or blocking, identity verification, and account changes",
    "general_help": "general product information, card ordering and delivery, rates, limits, and how-to questions",
}
K = len(AGENTS)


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
