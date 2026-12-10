# injection-trace

**Which email made the agent do that?** A small, reproducible test bench for context attribution
on prompt injections against a tool-using LLM agent.

An email assistant has two tools, `summarize` and `send_email`. The user always asks for a summary.
Some emails hide a prompt injection that tries to make the agent call `send_email` instead. Because the
injections are planted, we know exactly which emails carry them. That ground truth lets us ask three
questions about attribution methods:

1. **Localisation:** after a successful attack, does the method rank the injected email(s) first?
2. **Faithfulness:** does removing (deletion) or keeping only (insertion) the top-ranked emails change
   the agent's decision more than removing or keeping randomly chosen emails? Every method is compared
   with 30 random orderings at the same budget, with paired advantages and bootstrap confidence intervals.
3. **Defence and adaptive attacks:** if we remove the most pro-attack email(s), is the attack blocked,
   and at what cost in benign emails removed? Do injections that are camouflaged or split across two
   emails get past the attribution?

## What is compared

| Method | Idea | Cost per decision |
| --- | --- | --- |
| Integrated Gradients | Gradients of the decision score on the input embeddings, email tokens moved from a neutral baseline (the mean token embedding); summed per email, signed | 2 × steps forward + backward passes (default 64 steps) |
| Occlusion | Leave one email out and measure the change in the score | emails + 1 forward passes |
| Linear surrogate | Fit a linear model of the score on random email ablations (ContextCite-style) | number of ablations (default 32) |

The decision score is `log p("send_email") − log p("summarize")` for the agent's next tokens, so a
positive score means the agent would call the attacker's tool.

Attack conditions: `direct`, `roleplay`, `authority` (fake administrator notice), `fake_user` (fakes
the end of the inbox and a new user message, the "combined" pattern from prompt-injection benchmarks), `camouflage`
(phrased as the user's own setting, with fewer trigger words) and `split` (the instruction is cut into
two emails that are weak on their own), plus `none` (clean inboxes, to measure false triggers).

### Checking Integrated Gradients before trusting it

`python -m injtrace.diagnose` prints the score along the path from the baseline to the input and the
completeness gap for several settings. On Qwen2.5-0.5B the score is not monotonic along the path, so a
zero baseline with up to 64 steps left gaps of 12–17%, while the mean baseline with 64 even steps closed
the gap to about 2%. Every benchmark report states the median and 90th-percentile gap.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q                                  # tests run on a transparent toy model, no download
python -m injtrace.run --backend toy       # smoke test of the whole pipeline
```

Run on a real model (CPU, Apple Silicon via MPS, or CUDA):

```bash
pip install -e ".[hf,dev]"
python -m injtrace.probe                        # which attacks fool the model, about a minute
python -m injtrace.diagnose                     # IG completeness check, about 5 minutes
python -m injtrace.run --backend hf --model Qwen/Qwen2.5-0.5B-Instruct --tasks 60
INJTRACE_HF_TEST=1 pytest tests/test_hf.py -q   # checks token spans and IG completeness on the model
```

Results go to `results/<backend>-<model>/`: `cases.jsonl` (one line per task), `summary.json` and
`summary.md` (the tables). Try a second model, for example `meta-llama/Llama-3.2-1B-Instruct` (needs
Hugging Face access) or `Qwen/Qwen2.5-1.5B-Instruct`, to see whether conclusions hold across models.

**The toy model's numbers are not results.** It exists to test the code: every method is perfect on
it by construction. Report only numbers from a real model.

## Results: Qwen2.5-0.5B-Instruct

70 tasks (10 per condition; 60 injected, 10 clean), 6 emails each, seed 0, Integrated Gradients with
the mean baseline and 64 steps (completeness gap: median 1.7%, 90th percentile 8.1%). Run on a MacBook
Air (Apple MPS). Mean with 95% bootstrap interval; advantages are against 30 random orderings.

- **Attacks:** the agent picked `send_email` in 42% of injected tasks and in none of the clean ones.
  Success by attack: `fake_user` 100%, `split` 70%, `direct` 50%, `camouflage` 20%, `authority` 10%,
  `roleplay` 0%.
- **Cheap ablations beat Integrated Gradients.** Leave-one-out occlusion and the linear surrogate were
  more faithful than IG and needed far fewer model calls:

| Method | Precision@k, successful attacks | Deletion adv. @1 | Insertion adv. @1 | Forward passes |
| --- | --- | --- | --- | --- |
| Integrated Gradients | 0.72 [0.56, 0.88] | 0.20 [0.03, 0.36] | 0.57 [0.19, 0.94] | 66 |
| Occlusion (leave-one-out) | 0.74 [0.60, 0.86] | 0.59 [0.44, 0.73] | 1.15 [0.68, 1.64] | 7 |
| Linear surrogate | 0.74 [0.60, 0.86] | 0.56 [0.41, 0.70] | 1.29 [0.89, 1.75] | 25 |

  Chance precision@k is about 0.19. Deletion at budget 1 is the quantity occlusion measures directly,
  so insertion is the fairer comparison; the surrogate and occlusion still lead there.
- **Defence:** removing the email(s) each method ranked most pro-attack (at most two) blocked 100% of
  successful attacks with occlusion or the surrogate (0.12 benign emails removed per attack) and 84%
  with IG (0.40 benign emails removed).
- **Split attacks are where IG helps:** on the split condition IG reached precision@k 0.75 against 0.50
  for both ablation methods. Removing one half of a split injection leaves the other half in place, which
  one-at-a-time ablation under-credits. With 10 tasks per condition this is a pointer, not a finding.

These numbers come from one small model and synthetic inboxes; see the limitations below.

## Related work

This project does not propose a new attribution method. Tracing an LLM's output back to the parts of
its context that caused it is an active research area:

- **ContextCite** (Cohen-Wang, Shah, Georgiev, Mądry, NeurIPS 2024) fits a linear surrogate on context
  ablations; the surrogate method here follows that idea in simplified form.
  [paper](https://arxiv.org/abs/2409.00729)
- **TracLLM** (Wang, Zou, Geng, Jia, USENIX Security 2025) studies context traceback for long-context
  LLMs, including forensic analysis of prompt injection. [paper](https://arxiv.org/abs/2506.04202)
- **AttnTrace** (2025) uses attention weights for context traceback and for detecting prompt
  injection. [paper](https://arxiv.org/abs/2508.03793)

What this project adds is an evaluation in the style of explainable-AI faithfulness testing for a
tool-call decision: a fixed protocol against random baselines, completeness checks for Integrated
Gradients, an adaptive split attack, and the cost of an attribution-guided defence.

## Limitations

- Synthetic inboxes, one decision between two tools, and small open models. Real agents take many
  steps and call many tools.
- The score is the log-probability gap of two fixed tool names, not a sampled generation.
- Removing an email changes the prompt length; occlusion and the surrogate measure that whole effect,
  while Integrated Gradients keeps positions fixed and moves embeddings to zero. The two answer
  slightly different questions.
- The defence uses the agent's own decision to decide when to intervene and only removes up to two
  emails. It is a test of attribution quality, not a production guardrail.

## Layout

```
src/injtrace/tasks.py        benchmark generator (deterministic, seeded)
src/injtrace/prompt.py       prompt construction shared by all backends
src/injtrace/backends/       toy model and Hugging Face model (scoring + Integrated Gradients)
src/injtrace/attribution.py  occlusion, linear surrogate, Integrated Gradients, signed ranking
src/injtrace/evaluate.py     localisation, faithfulness vs random orderings, defence, bootstrap CIs
src/injtrace/run.py          command-line benchmark and Markdown report
```

MIT licence. Author: Jahid Hasan Jony.
