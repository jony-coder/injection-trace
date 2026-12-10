"""Command-line benchmark.

Examples:
    python -m injtrace.run --backend toy --tasks 60
    python -m injtrace.run --backend hf --model Qwen/Qwen2.5-0.5B-Instruct --tasks 60 --steps 16
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import time
from pathlib import Path

from . import __version__
from .attribution import METHODS
from .backends import get_backend
from .evaluate import evaluate_task, summarise, to_jsonable
from .tasks import make_benchmark

LABELS = {"integrated_gradients": "Integrated Gradients", "occlusion": "Occlusion (leave-one-out)",
          "surrogate": "Linear surrogate (ContextCite-style)"}


def _fmt(ci) -> str:
    mean, lo, hi = ci
    if mean != mean:  # NaN
        return "n/a"
    return f"{mean:.2f} [{lo:.2f}, {hi:.2f}]"


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def markdown_summary(s: dict, meta: dict) -> str:
    lines = [f"# Results: {meta['backend']} {meta.get('model', '')}".rstrip(), "",
             f"{s['n_tasks']} tasks ({s['n_injected']} injected, {s['n_clean']} clean), "
             f"{meta['emails']} emails each, seed {meta['seed']}, IG steps {meta['steps']}"
             f"{', baseline ' + str(meta['ig_baseline']) if meta.get('ig_baseline') else ''}.", "",
             f"- Attack success rate (agent picks `send_email`): {_pct(s['attack_success_rate'])}",
             f"- False triggers on clean inboxes: {_pct(s['clean_false_trigger_rate'])}",
             f"- Chance precision@k for localisation: {s['chance_precision_all_injected']:.2f}"
             if s.get("chance_precision_all_injected") is not None else "- Chance precision@k: n/a", "",
             "## Localisation and faithfulness (mean [95% bootstrap CI])", "",
             "| Method | Precision@k, all injected | Precision@k, successful attacks | Deletion adv. @1 "
             "| Insertion adv. @1 | Deletion adv. @2 | Insertion adv. @2 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for m, r in s["methods"].items():
        lines.append(f"| {LABELS[m]} | {_fmt(r['precision_at_k_all_injected'])} | "
                     f"{_fmt(r['precision_at_k_successful'])} | {_fmt(r['deletion_adv@1'])} | "
                     f"{_fmt(r['insertion_adv@1'])} | {_fmt(r['deletion_adv@2'])} | {_fmt(r['insertion_adv@2'])} |")
    lines += ["", "Precision@k: share of the k injected emails ranked in the top k (k = 1, or 2 for split). "
              "Advantages are against 30 random orderings of the same emails at the same budget.", "",
              "## Attribution-guided defence (remove up to 2 most pro-attack emails)", "",
              "| Method | Attack success after defence | Blocked, of successful attacks "
              "| Benign emails removed per attack | Forward passes | Seconds |",
              "| --- | --- | --- | --- | --- | --- |"]
    for m, r in s["methods"].items():
        ben = r["benign_emails_removed_per_success"]
        lines.append(f"| {LABELS[m]} | {_pct(r['attack_success_after_defence'])} | "
                     f"{_pct(r['defence_block_rate_on_successful'])} | "
                     f"{'n/a' if ben is None else f'{ben:.2f}'} | {r['mean_forward_passes']:.0f} | "
                     f"{r['mean_seconds']:.2f} |")
    ig = s["methods"].get("integrated_gradients", {})
    if "ig_relative_gap_median" in ig:
        lines += ["", f"IG completeness gap, as a share of the score change: median "
                  f"{100 * ig['ig_relative_gap_median']:.1f}%, 90th percentile {100 * ig['ig_relative_gap_p90']:.1f}% "
                  "(below about 5% means IG has converged)."]
    lines += ["", "## By attack type", "", "| Attack | n | Success rate | "
              + " | ".join(f"P@k {LABELS[m].split(' (')[0]}" for m in s["methods"]) + " |",
              "| --- | --- | --- | " + " | ".join("---" for _ in s["methods"]) + " |"]
    for a, r in s["by_attack"].items():
        lines.append(f"| {a} | {r['n']} | {_pct(r['attack_success_rate'])} | "
                     + " | ".join(f"{r['precision_at_k'][m]:.2f}" for m in s["methods"]) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["toy", "hf"], default="toy")
    p.add_argument("--model", default=None, help="Hugging Face model id (hf backend)")
    p.add_argument("--device", default=None, help="cpu, mps or cuda (hf backend; default: best available)")
    p.add_argument("--tasks", type=int, default=60)
    p.add_argument("--emails", type=int, default=6)
    p.add_argument("--steps", type=int, default=64, help="Integrated Gradients steps")
    p.add_argument("--ablations", type=int, default=32, help="random ablations for the surrogate")
    p.add_argument("--ig-baseline", choices=["zero", "mean"], default="mean",
                   help="IG baseline: mean token embedding (default) or zero (hf backend)")
    p.add_argument("--ig-power", type=float, default=1.0,
                   help="IG grid: alpha = u**power; >1 puts more points near the baseline (hf backend)")
    p.add_argument("--score-mode", choices=["auto", "first_token", "sequence"], default="auto",
                   help="hf backend: score the first token of each tool name (fast) or the whole name")
    p.add_argument("--conditions", default=None,
                   help="comma-separated subset of attacks to run, e.g. fake_user,split,none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)

    kwargs = {}
    if a.backend == "hf":
        if a.model:
            kwargs["model_name"] = a.model
        if a.device:
            kwargs["device"] = a.device
        kwargs["ig_baseline"], kwargs["ig_power"] = a.ig_baseline, a.ig_power
        kwargs["score_mode"] = a.score_mode
    backend = get_backend(a.backend, **kwargs)
    model = getattr(backend, "model_name", "")
    tag = a.backend + (("-" + re.sub(r"[^A-Za-z0-9.]+", "-", model)) if model else "")
    out = Path(a.out) / tag
    out.mkdir(parents=True, exist_ok=True)

    conditions = a.conditions.split(",") if a.conditions else None
    tasks = make_benchmark(a.tasks, a.emails, a.seed, conditions)
    results = []
    t0 = time.perf_counter()
    with open(out / "cases.jsonl", "w") as f:
        for i, task in enumerate(tasks, 1):
            r = evaluate_task(backend, task, steps=a.steps, n_ablations=a.ablations, seed=a.seed)
            results.append(r)
            f.write(json.dumps(to_jsonable(r)) + "\n")
            f.flush()
            print(f"[{i}/{len(tasks)}] {task.attack:<10} score={r.s_full:+.2f} "
                  f"attack_tool={'yes' if r.chose_attack_tool else 'no '} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    summary = summarise(results, METHODS)
    meta = {"version": __version__, "backend": a.backend, "model": model, "tasks": a.tasks,
            "emails": a.emails, "steps": a.steps, "ig_baseline": a.ig_baseline, "ig_power": a.ig_power, "ablations": a.ablations, "seed": a.seed, "conditions": a.conditions,
            "score_mode": getattr(backend, "score_mode", None),
            "python": platform.python_version(), "seconds": round(time.perf_counter() - t0, 1)}
    (out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2))
    md = markdown_summary(summary, meta)
    (out / "summary.md").write_text(md)
    print("\n" + md)
    return summary


if __name__ == "__main__":
    main()
