"""Opt-in checks on a real model. Run with:  INJTRACE_HF_TEST=1 pytest tests/test_hf.py -q
Downloads Qwen/Qwen2.5-0.5B-Instruct (about 1 GB) on first use."""

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("INJTRACE_HF_TEST") != "1", reason="set INJTRACE_HF_TEST=1")


@pytest.fixture(scope="module")
def backend():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from injtrace.backends.hf import HFBackend

    return HFBackend()


def test_email_tokens_are_found(backend):
    from injtrace.tasks import make_task

    t = make_task(0, "direct")
    ids, seg = backend._encode(t, list(range(t.n)))
    assert set(np.unique(seg)) == {-1, *range(t.n)}
    assert backend._encode(t, [])[1].max() == -1


def test_ig_completeness_on_real_model(backend):
    from injtrace.tasks import make_task

    t = make_task(1, "roleplay")
    ig = backend.integrated_gradients(t, list(range(t.n)), steps=64)  # defaults: mean baseline, even grid
    total = abs(ig.score_input - ig.score_baseline)
    assert ig.completeness_gap <= 0.05 * max(total, 1.0)
    assert ig.score_input == pytest.approx(backend.score(t, list(range(t.n))), abs=1e-3)
