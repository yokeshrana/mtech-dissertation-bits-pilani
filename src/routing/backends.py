"""Running open-weight language models with MLX on Apple silicon (the only backend used in this project).

`MLXBackend` loads a model (optionally with a trained QLoRA adapter) and offers two ways to route:
  generate()         free-form generation, used for JSON answers (prompted LLM) and summaries
  choice_logprobs()  next-token log-probabilities of the agent letters A-D (small models)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class GenResult:
    text: str
    prompt_tokens: int
    completion_tokens: int


class MLXBackend:
    def __init__(self, model: str, adapter_path: str | None = None):
        from mlx_lm import load  # imported lazily: only available on macOS

        self.name = f"mlx:{model}" + (f"+{adapter_path}" if adapter_path else "")
        self.model, self.tokenizer = load(model, adapter_path=adapter_path)

    def _ids(self, messages: list[dict]) -> list[int]:
        text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def generate(self, messages: list[dict], max_tokens: int = 32) -> GenResult:
        """Greedy generation; returns the text and the prompt / completion token counts."""
        from mlx_lm import generate

        ids = self._ids(messages)
        text = generate(self.model, self.tokenizer, prompt=ids, max_tokens=max_tokens, verbose=False)
        n_out = len(self.tokenizer.encode(text, add_special_tokens=False))
        return GenResult(text=text, prompt_tokens=len(ids), completion_tokens=n_out)

    def choice_logprobs(self, messages: list[dict], choices: Sequence[str]) -> tuple[np.ndarray, int]:
        """Log-probability of each single-token choice as the next token; returns (log-probs, prompt tokens)."""
        import mlx.core as mx

        ids = self._ids(messages)
        logits = self.model(mx.array([ids]))[:, -1, :].astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        cids = [self.tokenizer.encode(c, add_special_tokens=False)[0] for c in choices]
        return np.array(logp[0][mx.array(cids)]).astype(np.float64), len(ids)

    def peak_memory_mb(self) -> float | None:
        import mlx.core as mx

        fn = getattr(mx, "get_peak_memory", None) or getattr(mx.metal, "get_peak_memory", None)
        return float(fn()) / 1e6 if fn else None
