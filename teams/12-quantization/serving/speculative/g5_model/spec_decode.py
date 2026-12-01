"""Speculative decoding for G5's LanguageModel, with a small draft model or a draft head.

One loop serves plain decoding (no proposer), a draft model (`DraftModel`, its own KV cache, k tokens per round)
and a draft head on the target's own hidden state (`DraftHead`, one token per round: Team 5's `mtp_head` design or
the DeepSeek-style head in `draft_heads.py`).

Bookkeeping. `committed` holds the prompt and every generated token; the target's cache holds all of them but the
last ("pending") one. A round:

1. the proposer drafts d_1..d_k after `committed` (a draft head reads the target's hidden state at the position
   before the pending token, which is what predicts the pending token, and for t+2 the token after it);
2. the target runs [pending, d_1..d_k] in one call, giving the distributions p_0..p_k;
3. greedy (temperature 0): accept d_i while it is the argmax of p_{i-1}, then add argmax p_m. Sampling: accept d_i
   with probability min(1, p(d_i) / q(d_i)), on a rejection draw from max(0, p - q) renormalised, and after k
   acceptances draw from p_k (Leviathan et al. 2023; the output has the target's distribution);
4. both caches are cropped to the committed tokens they hold.

Greedy speculative output equals plain greedy output token for token, up to ties that batched verification can
flip in low precision (`test_g5_spec.py` checks equality in fp32 with always-right, always-wrong and random drafts).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import torch


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@dataclass
class Stats:
    prompt_tokens: int = 0
    new_tokens: int = 0
    rounds: int = 0
    target_calls: int = 0
    draft_calls: int = 0
    proposed: int = 0
    accepted: int = 0
    first_token_s: float = 0.0
    decode_s: float = 0.0
    accepted_per_round: list = field(default_factory=list)

    @property
    def acceptance(self):
        return self.accepted / self.proposed if self.proposed else None

    @property
    def tokens_per_round(self):
        """Tokens each target verification call adds (1 for plain decoding)."""
        return 1 + self.accepted / self.rounds if self.rounds else None

    def as_dict(self):
        out = asdict(self)
        out.update(acceptance=self.acceptance, tokens_per_round=self.tokens_per_round)
        return out


def pick(logits, temperature, generator):
    """(token, q) from one row of logits: argmax and None at temperature 0, else a draw and its distribution."""
    if temperature == 0:
        return int(logits.argmax()), None
    probs = torch.softmax(logits.double().cpu() / temperature, -1)
    return int(torch.multinomial(probs, 1, generator=generator)), probs


def verify(logits, drafts, q_probs, temperature, generator):
    """(number of drafts accepted, next token) from the target's k + 1 rows of logits."""
    k = len(drafts)
    if temperature == 0:
        best = logits.argmax(-1).tolist()
        m = 0
        while m < k and drafts[m] == best[m]:
            m += 1
        return m, best[m]
    p = torch.softmax(logits.double().cpu() / temperature, -1)
    for i, d in enumerate(drafts):
        q = q_probs[i] if q_probs[i] is not None else torch.nn.functional.one_hot(torch.tensor(d), p.shape[-1]).double()
        ratio = float(p[i, d] / q[d]) if q[d] > 0 else 0.0
        if float(torch.rand((), generator=generator, dtype=torch.float64)) >= min(1.0, ratio):
            residual = (p[i] - q).clamp_min(0)
            residual = residual / residual.sum() if residual.sum() > 0 else p[i]
            return i, int(torch.multinomial(residual, 1, generator=generator))
    return k, int(torch.multinomial(p[k], 1, generator=generator))


class DraftModel:
    """A smaller G5 model with the same tokenizer, as a `CachedLM`; drafts `k` tokens per round."""

    def __init__(self, lm, k):
        self.lm, self.k = lm, k

    def reset(self, max_len):
        self.cache = self.lm.new_cache(max_len)

    def propose(self, committed, hidden, temperature, generator, stats):
        device = self.lm.device
        missing = torch.tensor([committed[self.cache.length :]], device=device)
        logits, _ = self.lm.forward(missing, self.cache, logits="last")
        stats.draft_calls += 1
        tokens, qs = [], []
        for j in range(self.k):
            token, q = pick(logits[0, -1], temperature, generator)
            tokens.append(token)
            qs.append(q)
            if j < self.k - 1:
                logits, _ = self.lm.forward(torch.tensor([[token]], device=device), self.cache, logits="last")
                stats.draft_calls += 1
        return tokens, qs

    def commit(self, n_valid):
        self.cache.crop(min(self.cache.length, n_valid))


class DraftHead:
    """A head on the target's last hidden state that drafts the token after the pending one (t+2)."""

    k = 1

    def __init__(self, head):
        self.head = head

    def reset(self, max_len):
        pass

    def propose(self, committed, hidden, temperature, generator, stats):
        device = hidden.device
        logits = self.head(hidden.view(1, 1, -1), torch.tensor([[committed[-1]]], device=device))
        stats.draft_calls += 1
        token, q = pick(logits[0, -1], temperature, generator)
        return [token], [q]

    def commit(self, n_valid):
        pass


class Oracle:
    """Test proposer: drafts from a fixed token list, right with probability `p_right` (else a wrong token)."""

    def __init__(self, reference, k, p_right=1.0, vocab=None, seed=0):
        self.reference, self.k, self.p_right, self.vocab = reference, k, p_right, vocab
        self.gen = torch.Generator().manual_seed(seed)

    def reset(self, max_len):
        pass

    def propose(self, committed, hidden, temperature, generator, stats):
        n = len(committed)
        out = []
        for j in range(self.k):
            right = self.reference[n + j] if n + j < len(self.reference) else 0
            if float(torch.rand((), generator=self.gen)) >= self.p_right:
                right = (right + 1 + int(torch.randint(0, self.vocab - 1, (), generator=self.gen))) % self.vocab
            out.append(right)
        return out, [None] * self.k

    def commit(self, n_valid):
        pass


@torch.no_grad()
def generate(target, prompt, max_new, proposer=None, temperature=0.0, seed=0, eos=None, prefill_chunk=512):
    """Generate up to `max_new` tokens after `prompt` (list of ids). Returns (new tokens, Stats)."""
    device = target.device
    generator = torch.Generator().manual_seed(seed)
    stats = Stats(prompt_tokens=len(prompt))
    max_len = len(prompt) + max_new + (proposer.k if proposer else 0) + 1
    cache = target.new_cache(max_len)
    if proposer:
        proposer.reset(max_len)
    sync(device)
    t0 = time.perf_counter()
    logits, hidden = target.prefill(torch.tensor([prompt], device=device), cache, prefill_chunk, "last", True)
    token, _ = pick(logits[0, -1], temperature, generator)
    hidden = hidden[0, -1]
    committed = list(prompt) + [token]
    sync(device)
    t1 = time.perf_counter()
    stats.first_token_s = t1 - t0
    while len(committed) - len(prompt) < max_new and (eos is None or committed[-1] != eos):
        drafts, qs = proposer.propose(committed, hidden, temperature, generator, stats) if proposer else ([], [])
        ids = torch.tensor([[committed[-1]] + drafts], device=device)
        logits, h = target.forward(ids, cache, logits="all", hidden=proposer is not None)
        stats.target_calls += 1
        m, token = verify(logits[0], drafts, qs, temperature, generator)
        if eos is not None and eos in drafts[:m]:
            m = drafts.index(eos) + 1
            token = None
        committed += drafts[:m] + ([token] if token is not None else [])
        cache.crop(len(committed) - 1)
        if h is not None:
            hidden = h[0, m]
        if proposer:
            proposer.commit(len(committed) - 1)
            stats.proposed += len(drafts)
            stats.accepted += m
            stats.accepted_per_round.append(m)
        stats.rounds += 1
    sync(device)
    stats.decode_s = time.perf_counter() - t1
    new = committed[len(prompt) :][:max_new]
    if eos is not None and eos in new:
        new = new[: new.index(eos) + 1]
    stats.new_tokens = len(new)
    return new, stats
