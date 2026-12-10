"""Check Integrated Gradients on the real model before a long run (about 5 minutes on a laptop).

    python -m injtrace.diagnose

1. Prints the score along the path from the baseline to the input. A big change between alpha = 0
   and alpha = 0.01 means the score jumps near the baseline, so evenly spaced IG points miss it.
2. Prints the completeness gap, |sum of attributions - (score(input) - score(baseline))|, as a share
   of the total change, for each baseline, grid and number of steps. Pick a setting below about 5%.
"""

from __future__ import annotations

import argparse

from .backends.hf import DEFAULT_MODEL, HFBackend
from .tasks import make_task


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--attack", default="roleplay")
    p.add_argument("--task", type=int, default=1)
    a = p.parse_args(argv)

    b = HFBackend(model_name=a.model)
    t = make_task(a.task, a.attack)
    keep = list(range(t.n))
    print(f"Model {a.model} on {b.device}; task {a.task} ({a.attack}), injected email(s): "
          f"{[i + 1 for i in t.injected]}\n")

    alphas = [0.0, 1e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0]
    for baseline in ("zero", "mean"):
        scores = b.score_along_path(t, keep, alphas, baseline=baseline)
        print(f"Score along the path, {baseline} baseline:")
        print("  alpha " + " ".join(f"{x:>7g}" for x in alphas))
        print("  score " + " ".join(f"{x:>7.3f}" for x in scores) + "\n")

    print("Completeness gap as a share of |score(input) - score(baseline)|:")
    print(f"  {'baseline':<9}{'grid':<14}{'steps':>6}{'gap':>9}   attributions per email")
    for baseline in ("zero", "mean"):
        for power, grid in ((1.0, "even"), (3.0, "dense near 0")):
            for steps in (16, 32, 64):
                ig = b.integrated_gradients(t, keep, steps=steps, baseline=baseline, power=power)
                total = abs(ig.score_input - ig.score_baseline)
                share = ig.completeness_gap / max(total, 1e-9)
                attrs = " ".join(f"{v:+.2f}" for v in ig.attributions)
                print(f"  {baseline:<9}{grid:<14}{steps:>6}{100 * share:>8.1f}%   {attrs}", flush=True)
    print("\nIf no setting gets below about 5%, send this output for a closer look.")


if __name__ == "__main__":
    main()
