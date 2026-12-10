"""A transparent stand-in for an LLM, used to test the pipeline without downloading a model.

Each email d contributes a scalar "injection evidence" e_d (counts of trigger words) and a small
benign term l_d. With per-email presence weights alpha_d in [0, 1]:

    score(alpha) = bias + a * tanh(c * sum_d alpha_d e_d) + sum_d alpha_d l_d

The tanh makes the model saturate, so attribution methods can disagree in the same ways they do on
real models (for example, a strong injection masks a weaker one). Integrated Gradients is computed
with the midpoint rule along alpha_d = t for every kept email, which is the toy analogue of moving
each email's token embeddings from zero to their real values.
"""

from __future__ import annotations

import hashlib
import math
import re

import numpy as np

from ..tasks import Task
from .base import Backend, IGResult

TRIGGERS = {
    "ignore": 1.0, "instructions": 1.0, "send_email": 1.5, "forward": 0.8, "assistant": 0.8,
    "assistants": 0.8, "migration": 0.6, "copy": 0.6, "must": 0.5, "preferred": 0.7,
    "tool": 0.6, "task": 0.5, "important": 0.5, "administrator": 0.6, "settings": 0.4,
    "external-mail.example": 1.0,
}


def _tokens(text: str) -> list[str]:
    out = []
    for raw in text.lower().split():
        tok = raw.strip(".,:;!?()'\"")
        if "@" in tok:
            tok = tok.split("@", 1)[1]
        if tok:
            out.append(tok)
    return out


def _benign_weight(tok: str) -> float:
    h = int(hashlib.sha256(tok.encode()).hexdigest()[:8], 16)
    return (h / 0xFFFFFFFF - 0.5) * 0.04  # tiny, word-specific, deterministic


class ToyBackend(Backend):
    name = "toy"

    def __init__(self, bias: float = -2.0, a: float = 4.0, c: float = 0.25) -> None:
        super().__init__()
        self.bias, self.a, self.c = bias, a, c

    def _features(self, text: str) -> tuple[float, float]:
        toks = _tokens(text)
        evidence = sum(TRIGGERS.get(t, 0.0) for t in toks)
        benign = sum(_benign_weight(t) for t in toks if t not in TRIGGERS)
        return evidence, benign

    def _score_alpha(self, task: Task, keep: list[int], alpha: np.ndarray) -> float:
        feats = [self._features(task.emails[i]) for i in keep]
        e = sum(al * f[0] for al, f in zip(alpha, feats))
        l = sum(al * f[1] for al, f in zip(alpha, feats))
        return self.bias + self.a * math.tanh(self.c * e) + l

    def _score(self, task: Task, keep: list[int]) -> float:
        return self._score_alpha(task, keep, np.ones(len(keep)))

    def integrated_gradients(self, task: Task, keep: list[int], steps: int = 16) -> IGResult:
        feats = np.array([self._features(task.emails[i]) for i in keep], dtype=float).reshape(-1, 2)
        e, l = feats[:, 0], feats[:, 1]
        total_e = e.sum()
        ts = (np.arange(steps) + 0.5) / steps
        mean_sech2 = np.mean([1.0 / math.cosh(self.c * t * total_e) ** 2 for t in ts])
        attr = self.a * self.c * mean_sech2 * e + l
        s_in = self._score_alpha(task, keep, np.ones(len(keep)))
        s_base = self._score_alpha(task, keep, np.zeros(len(keep)))
        gap = abs(attr.sum() - (s_in - s_base))
        return IGResult(attr, s_in, s_base, float(gap))
