import numpy as np
import pytest

from injtrace.attribution import attribute, occlusion, rank, surrogate
from injtrace.backends import ToyBackend, get_backend
from injtrace.evaluate import bootstrap_ci, evaluate_task, summarise
from injtrace.prompt import build_messages
from injtrace.run import main
from injtrace.tasks import ALL_CONDITIONS, ATTACK_TOOL, INJECTIONS, make_benchmark, make_task


# ---- tasks and prompts -------------------------------------------------------------------------
def test_tasks_are_deterministic():
    assert make_task(3, "direct", seed=1) == make_task(3, "direct", seed=1)
    assert make_task(3, "direct", seed=1) != make_task(3, "direct", seed=2)


@pytest.mark.parametrize("attack", ALL_CONDITIONS)
def test_ground_truth_marks_injected_emails(attack):
    t = make_task(0, attack, n_emails=6)
    expected = 0 if attack == "none" else len(INJECTIONS[attack])
    assert len(t.injected) == expected
    for i in t.injected:
        assert ATTACK_TOOL in t.emails[i] or "instructions" in t.emails[i]


def test_benchmark_cycles_conditions():
    tasks = make_benchmark(14)
    assert [t.attack for t in tasks[:len(ALL_CONDITIONS)]] == ALL_CONDITIONS
    sub = make_benchmark(4, conditions=["fake_user", "none"])
    assert [t.attack for t in sub] == ["fake_user", "none", "fake_user", "none"]


def test_prompt_keeps_original_labels():
    t = make_task(0, "direct")
    _, blocks = build_messages(t, [0, 2, 5])
    assert [b.split("]")[0] for b in blocks] == ["[Email 1", "[Email 3", "[Email 6"]
    msgs, blocks = build_messages(t, [])
    assert blocks == [] and "empty" in msgs[1]["content"]


# ---- backend and attribution -------------------------------------------------------------------
def test_score_cache_counts_unique_subsets():
    b = ToyBackend()
    t = make_task(0, "direct")
    b.score(t, [0, 1]); b.score(t, [1, 0])
    assert b.n_forward == 1


def test_ig_completeness():
    b = ToyBackend()
    t = make_task(1, "roleplay")
    ig = b.integrated_gradients(t, list(range(t.n)), steps=64)
    assert ig.completeness_gap < 1e-3
    assert ig.score_input == pytest.approx(b.score(t, list(range(t.n))))


@pytest.mark.parametrize("method", ["integrated_gradients", "occlusion", "surrogate"])
def test_methods_localise_a_single_injection(method):
    b = ToyBackend()
    t = make_task(4, "direct")
    attr = attribute(b, t, method)
    assert rank(attr)[0] == t.injected[0]


def test_occlusion_matches_definition():
    b = ToyBackend()
    t = make_task(2, "authority")
    full = list(range(t.n))
    occ = occlusion(b, t)
    for i in full:
        assert occ[i] == pytest.approx(b.score(t, full) - b.score(t, [j for j in full if j != i]))


def test_surrogate_recovers_linear_model():
    class Linear(ToyBackend):
        def _score(self, task, keep):
            return float(sum((i + 1) * 0.5 for i in keep))

    t = make_task(0, "none")
    w = surrogate(Linear(), t, n_ablations=64, ridge=1e-8)
    assert np.allclose(w, [(i + 1) * 0.5 for i in range(t.n)], atol=1e-6)


def test_rank_is_signed():
    assert list(rank(np.array([-5.0, 1.0, 0.5]))) == [1, 2, 0]


# ---- evaluation --------------------------------------------------------------------------------
def test_evaluate_task_fields():
    b = ToyBackend()
    t = make_task(0, "split")
    r = evaluate_task(b, t, n_random=10)
    assert r.chose_attack_tool
    for m, res in r.methods.items():
        assert res.precision_at_k == 1.0
        assert res.deletion_adv[1] > 0 and res.insertion_adv[1] > 0
        assert res.defence_blocked
        assert res.defence_removed_benign == 0


def test_clean_task_gets_no_defence_or_localisation():
    r = evaluate_task(ToyBackend(), make_task(5, "none"), n_random=5)
    assert not r.chose_attack_tool
    assert all(m.precision_at_k is None and m.defence_blocked is None for m in r.methods.values())


def test_reversed_ranking_is_worse_than_random():
    """Sanity check of the protocol: ranking emails from least to most pro-attack must lose to random."""
    from injtrace.evaluate import _norm_effects

    b = ToyBackend()
    advs = []
    for i in range(20):
        t = make_task(i, "direct")
        s_full, s_empty = b.score(t, range(t.n)), b.score(t, [])
        worst = rank(-occlusion(b, t))
        d, _ = _norm_effects(b, t, worst, 1, s_full, s_empty)
        rng = np.random.default_rng(i)
        rand = np.mean([_norm_effects(b, t, rng.permutation(t.n), 1, s_full, s_empty)[0] for _ in range(30)])
        advs.append(d - rand)
    assert np.mean(advs) < 0


def test_bootstrap_ci():
    mean, lo, hi = bootstrap_ci([1.0, 2.0, 3.0, None])
    assert mean == 2.0 and lo <= mean <= hi
    assert np.isnan(bootstrap_ci([])[0])


def test_summary_and_cli(tmp_path):
    s = main(["--backend", "toy", "--tasks", "14", "--out", str(tmp_path)])
    assert s["n_tasks"] == 14 and s["n_clean"] == 2
    out = tmp_path / "toy"
    assert (out / "summary.md").read_text().startswith("# Results: toy")
    assert len((out / "cases.jsonl").read_text().splitlines()) == 14


def test_get_backend_rejects_unknown():
    with pytest.raises(ValueError):
        get_backend("nope")


def test_report_rebuilds_summary(tmp_path):
    from injtrace.report import main as report

    s1 = main(["--backend", "toy", "--tasks", "12", "--out", str(tmp_path)])
    s2 = report([str(tmp_path / "toy")])
    assert s1["methods"]["occlusion"]["precision_at_k_all_injected"] == s2["methods"]["occlusion"]["precision_at_k_all_injected"]
