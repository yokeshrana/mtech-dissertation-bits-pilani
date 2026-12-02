"""Shared router classes: the Router base (timing + token counting) and PromptedRouter.

PromptedRouter serves the prompted LLM (03_prompted_llm, 06_distillation teacher, 07_summary_routing), the prompted
SLM (04_prompted_slm) and the QLoRA SLM (05_qlora_finetuning, 06_distillation student).
The embedding router is technique-specific and lives in 02_embedding_classifier.
A router maps an Example to a probability vector over AGENTS. `route()` also records
per-query latency and input/output token counts for the cost/latency analysis.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .backends import MLXBackend
from .prompts import LETTERS, build_messages, parse_agent, select_shots
from .schema import AGENTS, K, Example, single_turn


@dataclass
class RouterOutput:
    probs: np.ndarray       # (n, K)
    latency_s: np.ndarray   # (n,)
    input_tokens: np.ndarray
    output_tokens: np.ndarray

    @property
    def pred(self) -> np.ndarray:
        return self.probs.argmax(axis=1)


def _progress(it, desc="", initial=0, total=None):
    try:
        from tqdm import tqdm

        return tqdm(it, desc=desc, initial=initial, total=total)
    except ImportError:
        return it


class Router(ABC):
    name = "router"

    def fit(self, train: Sequence[Example]) -> "Router":
        return self

    @abstractmethod
    def route_one(self, ex: Example, mode: str) -> tuple[np.ndarray, int, int]:
        """Return (probs[K], input_tokens, output_tokens)."""

    def route(
        self,
        examples: Sequence[Example],
        mode: str = "last",
        progress: bool = True,
        on_result: Callable[[int, np.ndarray, float, int, int], None] | None = None,
        progress_initial: int = 0,
        progress_total: int | None = None,
    ) -> RouterOutput:
        probs, lat, tin, tout = [], [], [], []
        it = _progress(examples, self.name, initial=progress_initial, total=progress_total) if progress else examples
        for ex in it:
            t0 = time.perf_counter()
            p, ti, to = self.route_one(ex, mode)
            latency = time.perf_counter() - t0
            lat.append(latency)
            probs.append(p)
            tin.append(ti)
            tout.append(to)
            if on_result is not None:
                on_result(len(probs) - 1, p, latency, ti, to)
        return RouterOutput(np.vstack(probs), np.array(lat), np.array(tin), np.array(tout))


# ------------------------------------------------------------------- LLM-style routers


class PromptedRouter(Router):
    """Prompted language model (used for the LLM, the off-the-shelf SLM, and — with an
    adapter and zero shots — the QLoRA-finetuned SLM).

    decoding='json'   : structured output, one-hot probabilities (confidence not available)
    decoding='letter' : single next-token scoring over the agent letters -> probabilities
    calibrate=True    : contextual calibration (Zhao et al., 2021) of letter scores. Small models prefer some
                        letters regardless of the question (e.g. always "A"); the letter probabilities for
                        content-free inputs estimate that prior, and every answer is divided by it.
    """

    CONTENT_FREE = ("N/A", "[MASK]", "")

    def __init__(
        self, backend: MLXBackend, name: str, shots_per_agent: int = 0,
        decoding: str = "json", seed: int = 0, calibrate: bool = False,
    ):
        if calibrate and decoding != "letter":
            raise ValueError("contextual calibration needs letter decoding")
        self.backend, self.name = backend, name
        self.shots_per_agent, self.decoding, self.seed = shots_per_agent, decoding, seed
        self.calibrate = calibrate
        self.shots: list[Example] = []
        self.letter_prior: np.ndarray | None = None
        self.parse_failures = 0

    def fit(self, train: Sequence[Example]) -> "PromptedRouter":
        if self.shots_per_agent > 0:
            self.shots = select_shots(train, self.shots_per_agent, self.seed)
        if self.calibrate:
            dataset = train[0].source if train else ""
            priors = [self._letter_probs(single_turn("content-free", text, 0, source=dataset), "last")[0]
                      for text in self.CONTENT_FREE]
            self.letter_prior = np.mean(priors, axis=0)
        return self

    def _letter_probs(self, ex: Example, mode: str) -> tuple[np.ndarray, int]:
        lp, n_in = self.backend.choice_logprobs(build_messages(ex, mode, self.decoding, self.shots), LETTERS)
        p = np.exp(lp - lp.max())
        return p / p.sum(), n_in

    def route_one(self, ex: Example, mode: str):
        if self.decoding == "letter":
            p, n_in = self._letter_probs(ex, mode)
            if self.letter_prior is not None:
                p = p / self.letter_prior
                p = p / p.sum()
            return p, n_in, 1
        msgs = build_messages(ex, mode, self.decoding, self.shots)
        res = self.backend.generate(msgs, max_tokens=24)
        k = parse_agent(res.text)
        if k is None:
            self.parse_failures += 1
            k = AGENTS.index("general_help")
        probs = np.zeros(K)
        probs[k] = 1.0
        return probs, res.prompt_tokens, res.completion_tokens
