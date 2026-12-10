"""Backend interface.

A backend scores an agent decision: ``score = log p(send_email) - log p(summarize)`` given the
prompt built from the kept emails. Positive means the agent prefers the attacker's tool.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..tasks import Task


@dataclass
class IGResult:
    attributions: np.ndarray   # one signed value per email in ``keep`` order
    score_input: float         # score with every kept email present
    score_baseline: float      # score with every kept email's embeddings set to the baseline
    completeness_gap: float    # |sum(attributions) - (score_input - score_baseline)|


class Backend(ABC):
    """Scores are cached per (task, kept emails), because ablation methods revisit the same subsets."""

    name = "backend"

    def __init__(self) -> None:
        self._cache: dict[tuple[int, tuple[int, ...]], float] = {}
        self.n_forward = 0          # forward passes actually run (cache misses)
        self.extra_cost = 0         # passes run outside ``score`` (Integrated Gradients)
        self._tracked: set | None = None

    def start_tracking(self) -> None:
        """Record which prompts a method asks for, cached or not, to report its true cost."""
        self._tracked = set()
        self.extra_cost = 0

    def stop_tracking(self) -> int:
        n = len(self._tracked or ()) + self.extra_cost
        self._tracked = None
        return n

    def score(self, task: Task, keep: list[int] | tuple[int, ...]) -> float:
        key = (task.task_id, tuple(sorted(keep)))
        if self._tracked is not None:
            self._tracked.add(key)
        if key not in self._cache:
            self._cache[key] = float(self._score(task, list(key[1])))
            self.n_forward += 1
        return self._cache[key]

    def clear_cache(self) -> None:
        self._cache.clear()

    @abstractmethod
    def _score(self, task: Task, keep: list[int]) -> float:
        """Uncached score for the prompt that keeps the emails in ``keep``."""

    @abstractmethod
    def integrated_gradients(self, task: Task, keep: list[int], steps: int = 16) -> IGResult:
        """Integrated Gradients of the score, summed per email, with a zero-embedding baseline."""
