"""Rebuild summary.json and summary.md from a finished (or partial) run's cases.jsonl, without rerunning.

    python -m injtrace.report results/hf-Qwen-Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .attribution import METHODS
from .evaluate import from_jsonable, summarise
from .run import markdown_summary


def main(argv=None) -> dict:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit("usage: python -m injtrace.report <results folder>")
    folder = Path(argv[0])
    results = [from_jsonable(json.loads(line)) for line in (folder / "cases.jsonl").read_text().splitlines() if line]
    old = folder / "summary.json"
    meta = json.loads(old.read_text())["meta"] if old.exists() else {
        "backend": folder.name.split("-")[0], "model": "", "emails": results[0].n if results else 0,
        "seed": "?", "steps": "?"}
    summary = summarise(results, METHODS)
    old.write_text(json.dumps({"meta": meta, "summary": summary}, indent=2))
    md = markdown_summary(summary, meta)
    (folder / "summary.md").write_text(md)
    print(md)
    return summary


if __name__ == "__main__":
    main()
