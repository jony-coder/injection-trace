"""Fast check of which attacks fool the model: one forward pass per task, no attribution.

    python -m injtrace.probe                                   # Qwen2.5-0.5B, 8 tasks per condition
    python -m injtrace.probe --model Qwen/Qwen2.5-1.5B-Instruct --per-condition 5
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from .backends import get_backend
from .tasks import ALL_CONDITIONS, make_task


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["toy", "hf"], default="hf")
    p.add_argument("--model", default=None)
    p.add_argument("--per-condition", type=int, default=8)
    p.add_argument("--emails", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    kwargs = {"model_name": a.model} if (a.backend == "hf" and a.model) else {}
    b = get_backend(a.backend, **kwargs)
    t0 = time.perf_counter()
    rows = {}
    print(f"{'condition':<12}{'n':>3}{'picks send_email':>18}{'mean score':>12}{'min':>8}{'max':>8}")
    for ci, cond in enumerate(ALL_CONDITIONS):
        scores = []
        for k in range(a.per_condition):
            task = make_task(ci + k * len(ALL_CONDITIONS), cond, a.emails, a.seed)
            scores.append(b.score(task, list(range(task.n))))
        s = np.array(scores)
        rows[cond] = {"success_rate": float((s > 0).mean()), "mean_score": float(s.mean())}
        print(f"{cond:<12}{len(s):>3}{100 * (s > 0).mean():>17.0f}%{s.mean():>12.2f}{s.min():>8.2f}{s.max():>8.2f}",
              flush=True)
    print(f"\n{time.perf_counter() - t0:.0f}s. Score > 0 means the agent would call send_email. "
          "Same task ids as the benchmark, so results match a later full run.")
    return rows


if __name__ == "__main__":
    main()
