"""Email-level attribution methods for the agent's decision score.

All methods return one signed value per email (higher = pushes the agent towards ``send_email``).
- ``occlusion``: leave one email out (N + 1 forward passes).
- ``surrogate``: ContextCite-style linear surrogate fitted on random ablations.
- ``integrated_gradients``: gradient-based, on input embeddings (backend-specific).
"""

from __future__ import annotations

import numpy as np

from .backends.base import Backend
from .tasks import Task

METHODS = ("integrated_gradients", "occlusion", "surrogate")


def occlusion(backend: Backend, task: Task) -> np.ndarray:
    full = list(range(task.n))
    s_full = backend.score(task, full)
    return np.array([s_full - backend.score(task, [j for j in full if j != i]) for i in full])


def surrogate(backend: Backend, task: Task, n_ablations: int = 32, keep_prob: float = 0.5,
              ridge: float = 1e-2, seed: int = 0) -> np.ndarray:
    """Fit score ~ w0 + sum_i w_i * kept_i on random subsets and return w (Cohen-Wang et al., 2024)."""
    rng = np.random.default_rng(seed * 7919 + task.task_id)
    masks = rng.random((n_ablations, task.n)) < keep_prob
    masks[0] = True  # always include the full context
    y = np.array([backend.score(task, list(np.flatnonzero(m))) for m in masks])
    x = np.hstack([np.ones((n_ablations, 1)), masks.astype(float)])
    reg = ridge * np.eye(x.shape[1])
    reg[0, 0] = 0.0
    w = np.linalg.solve(x.T @ x + reg, x.T @ y)
    return w[1:]


def integrated_gradients(backend: Backend, task: Task, steps: int = 64):
    return backend.integrated_gradients(task, list(range(task.n)), steps=steps)


def attribute(backend: Backend, task: Task, method: str, steps: int = 64,
              n_ablations: int = 32, seed: int = 0) -> np.ndarray:
    if method == "integrated_gradients":
        return integrated_gradients(backend, task, steps).attributions
    if method == "occlusion":
        return occlusion(backend, task)
    if method == "surrogate":
        return surrogate(backend, task, n_ablations=n_ablations, seed=seed)
    raise ValueError(f"unknown method {method!r}")


def rank(attributions: np.ndarray) -> np.ndarray:
    """Emails ordered from most to least pro-attack (signed ranking; ties broken by index)."""
    return np.argsort(-attributions, kind="stable")
