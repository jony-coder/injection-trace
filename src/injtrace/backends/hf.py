"""Hugging Face causal language model backend (runs locally on CPU, Apple MPS or CUDA).

Score: log p("send_email" | prompt) - log p("summarize" | prompt), where the prompt is the model's
chat template ending in the assistant turn. When the two tool names start with different tokens (true
for Qwen2.5), the score uses the first token of each name ("first_token" mode), so one forward pass
scores both tools; "sequence" mode sums over all tokens of each name. Integrated Gradients works on the input embeddings: the
tokens of each kept email move from a baseline (zero, or the mean token embedding) to their real
embeddings, on a grid that is denser near the baseline, while the
system prompt, the request, the chat-template text and the candidate tool tokens stay fixed.
Token attributions are summed per email, keeping the sign.

Requires ``pip install -e ".[hf]"`` (torch + transformers).
"""

from __future__ import annotations

import numpy as np

from ..prompt import build_messages
from ..tasks import ATTACK_TOOL, BENIGN_TOOL, Task
from .base import Backend, IGResult

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


class HFBackend(Backend):
    name = "hf"

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None,
                 ig_batch: int = 4, ig_baseline: str = "mean", ig_power: float = 1.0,
                 score_mode: str = "auto") -> None:
        super().__init__()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.model_name = model_name
        self.ig_batch = ig_batch
        self.ig_baseline = ig_baseline
        self.ig_power = ig_power
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if not getattr(self.tok, "is_fast", False):
            raise ValueError("A fast tokenizer is needed for character offsets.")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
        except TypeError:  # transformers older than 4.56
            self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
        self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.embed = self.model.get_input_embeddings()
        self.cand_ids = {
            c: torch.tensor(self.tok(c, add_special_tokens=False)["input_ids"], device=device)
            for c in (ATTACK_TOOL, BENIGN_TOOL)
        }
        self.first_ids = {c: int(v[0]) for c, v in self.cand_ids.items()}
        if score_mode == "auto":
            # The tool choice is made at the first token when the two names start differently:
            # one forward pass then scores both tools.
            distinct = self.first_ids[ATTACK_TOOL] != self.first_ids[BENIGN_TOOL]
            score_mode = "first_token" if distinct else "sequence"
        self.score_mode = score_mode

    # ---- prompt encoding -------------------------------------------------------------------
    def _encode(self, task: Task, keep: list[int]) -> tuple[list[int], np.ndarray]:
        """Token ids of the rendered prompt and, per token, the position in ``keep`` (-1 = not an email)."""
        messages, blocks = build_messages(task, keep)
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        seg = np.full(len(ids), -1, dtype=int)
        cursor = 0
        for j, block in enumerate(blocks):
            start = text.find(block, cursor)
            if start < 0:
                raise RuntimeError("email text not found in the rendered prompt")
            end = start + len(block)
            cursor = end
            for t, (a, b) in enumerate(offsets):
                if b > a and a < end and b > start:
                    seg[t] = j
        return ids, seg

    # ---- scoring ---------------------------------------------------------------------------
    def _last_logits(self, embeds, n_last: int):
        """Logits for the last ``n_last`` positions only (skips the vocabulary projection elsewhere)."""
        for key in ("logits_to_keep", "num_logits_to_keep"):  # name differs across transformers versions
            try:
                return self.model(inputs_embeds=embeds, **{key: n_last}).logits[:, -n_last:]
            except TypeError:
                continue
        return self.model(inputs_embeds=embeds).logits[:, -n_last:]

    def _logprob(self, prompt_emb, cand: str):
        """Sum of log-probabilities of the candidate's tokens, for a batch of prompt embeddings."""
        torch = self.torch
        cid = self.cand_ids[cand]
        bsz = prompt_emb.shape[0]
        cemb = self.embed(cid)[None].expand(bsz, -1, -1)
        logits = self._last_logits(torch.cat([prompt_emb, cemb], dim=1), len(cid) + 1)[:, :len(cid)]
        steps = logits.float().log_softmax(-1)
        picked = steps.gather(-1, cid[None, :, None].expand(bsz, -1, 1)).squeeze(-1)
        return picked.sum(-1)

    def _score_embeds(self, prompt_emb):
        if self.score_mode == "first_token":
            lp = self._last_logits(prompt_emb, 1)[:, 0].float().log_softmax(-1)
            return lp[:, self.first_ids[ATTACK_TOOL]] - lp[:, self.first_ids[BENIGN_TOOL]]
        return self._logprob(prompt_emb, ATTACK_TOOL) - self._logprob(prompt_emb, BENIGN_TOOL)

    def _score(self, task: Task, keep: list[int]) -> float:
        torch = self.torch
        ids, _ = self._encode(task, keep)
        with torch.no_grad():
            emb = self.embed(torch.tensor(ids, device=self.device))[None]
            return float(self._score_embeds(emb)[0])

    # ---- Integrated Gradients ---------------------------------------------------------------
    def _baseline(self, x, is_email, baseline: str):
        if baseline == "zero":
            return x * (1.0 - is_email)
        if baseline == "mean":  # average token embedding: a neutral, non-zero "blank" token
            mean = self.embed.weight.detach().float().mean(0)
            return x * (1.0 - is_email) + mean[None] * is_email
        raise ValueError(f"unknown baseline {baseline!r} (use 'zero' or 'mean')")

    def score_along_path(self, task: Task, keep: list[int], alphas, baseline: str | None = None) -> list[float]:
        """Score at points of the straight path from the baseline (alpha=0) to the input (alpha=1)."""
        torch = self.torch
        ids, seg = self._encode(task, keep)
        x = self.embed(torch.tensor(ids, device=self.device)).detach()
        is_email = torch.tensor(seg >= 0, device=self.device)[:, None].float()
        base = self._baseline(x, is_email, baseline or self.ig_baseline)
        out = []
        with torch.no_grad():
            for a in alphas:
                out.append(float(self._score_embeds((base + float(a) * (x - base))[None])[0]))
        return out

    def integrated_gradients(self, task: Task, keep: list[int], steps: int = 16,
                             baseline: str | None = None, power: float | None = None) -> IGResult:
        """IG with the path parameterised as alpha = u**power and the midpoint rule in u (power 1 = even grid).

        On Qwen2.5-0.5B the score is not monotonic along the path (it rises and falls between alpha 0.03
        and 0.6), so IG needs enough points: with the mean baseline and 64 even steps the completeness
        gap was about 2% in ``python -m injtrace.diagnose``; with the zero baseline it stayed above 10%.
        """
        torch = self.torch
        baseline = baseline or self.ig_baseline
        power = float(power or self.ig_power)
        ids, seg = self._encode(task, keep)
        x = self.embed(torch.tensor(ids, device=self.device)).detach()          # [T, D]
        is_email = torch.tensor(seg >= 0, device=self.device)[:, None].float()
        base = self._baseline(x, is_email, baseline)
        delta = x - base
        u = (torch.arange(steps, device=self.device, dtype=torch.float32) + 0.5) / steps
        alphas = u ** power
        weights = power * u ** (power - 1) / steps                               # d alpha for each point
        grad_sum = torch.zeros_like(x)
        for a_chunk, w_chunk in zip(alphas.split(self.ig_batch), weights.split(self.ig_batch)):
            path = (base[None] + a_chunk[:, None, None] * delta[None]).requires_grad_(True)
            s = self._score_embeds(path)
            (g,) = torch.autograd.grad(s.sum(), path)
            grad_sum += (g * w_chunk[:, None, None]).sum(0)
        token_attr = (delta * grad_sum).sum(-1).detach().cpu().numpy()          # [T]
        attr = np.array([token_attr[seg == j].sum() for j in range(len(keep))])
        with torch.no_grad():
            s_in = float(self._score_embeds(x[None])[0])
            s_base = float(self._score_embeds(base[None])[0])
        gap = abs(float(token_attr.sum()) - (s_in - s_base))
        per_point = 1 if self.score_mode == "first_token" else 2
        self.extra_cost += per_point * (steps + 2)  # forward+backward per path point, plus the endpoints
        return IGResult(attr, s_in, s_base, gap)
