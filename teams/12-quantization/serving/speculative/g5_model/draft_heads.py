"""Draft heads for self-speculative decoding on a G5 LanguageModel (the t+2 token from the hidden state at t).

- A: Team 5's design (`model.py`, `mtp_head`): one `Linear(n_embd, vocab)` on h_t. A checkpoint trained with
  `mtp: true` already has it (`HeadA.from_model`); otherwise it starts from the linear part of the model's own
  output head (for KAS V2, the dense matrix the head is equivalent to, without its unigram bias).
- B: DeepSeek-style, simplified as in #1076: RMSNorm(h_t) and RMSNorm(embedding of token t+1), concatenated and
  projected to n_embd, one SwiGLU block with a residual, a final RMSNorm and the model's own output head (KAS V2 or
  dense). The projection starts as "copy h_t", so the untrained head drafts the model's own next-token guess.
- Bh: B without the next token (ablation).

Each head is trained after the fact on a frozen target (`train.py heads`), so no `mtp: true` run is needed. A head
adds no KV cache: it reads the hidden state the verification call already computed.
"""

from __future__ import annotations

import torch
from torch import nn

from cached_lm import g5


@torch.no_grad()
def dense_head_matrix(model):
    """[vocab, n_embd] matrix of the linear part of the model's output head (dense or KAS V2: both are affine in
    h), as head(I) - head(0)."""
    w = model.spec["n_embd"]
    device = next(model.parameters()).device
    training = model.head.training
    model.head.eval()
    try:
        basis = model.head(torch.eye(w, device=device)) - model.head(torch.zeros(1, w, device=device))
    finally:
        model.head.train(training)
    return basis.t().contiguous()


class HeadA(nn.Module):
    kind = "A"

    def __init__(self, model, init="head"):
        super().__init__()
        m = model.spec
        self.proj = nn.Linear(m["n_embd"], m["vocab_size"], bias=False)
        if init == "head":  # start from the model's own output matrix, as #1076 and Medusa do
            self.proj.weight.data.copy_(dense_head_matrix(model).to(self.proj.weight.device))
        elif init == "zero":
            nn.init.zeros_(self.proj.weight)
        else:
            raise ValueError("init must be head or zero")

    @classmethod
    def from_model(cls, model):
        if model.mtp_head is None:
            raise ValueError("the model has no mtp_head (trained with mtp: false)")
        head = cls(model, init="zero")
        head.proj.weight.data.copy_(model.mtp_head.weight.data)
        return head

    def forward(self, hidden, next_ids):
        return self.proj(hidden)


class HeadB(nn.Module):
    def __init__(self, model, use_next=True, ffn_hidden=None):
        super().__init__()
        G = g5()
        m = model.spec
        w = m["n_embd"]
        self.use_next = use_next
        self.kind = "B" if use_next else "Bh"
        self.norm_h = G.RMSNorm(w, m["norm_eps"])
        self.norm_e = G.RMSNorm(w, m["norm_eps"]) if use_next else None
        self.proj = nn.Linear(2 * w if use_next else w, w, bias=False)
        self.norm_mlp = G.RMSNorm(w, m["norm_eps"])
        self.mlp = G.SwiGLU(w, ffn_hidden or m["moe"]["ffn_hidden"])
        nn.init.zeros_(self.mlp.down.weight)
        self.norm = G.RMSNorm(w, m["norm_eps"])
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.weight[:, :w].copy_(torch.eye(w))
        # The frozen target's embedding and head are used, not owned: they are not in this module's state.
        object.__setattr__(self, "target", model)

    def forward(self, hidden, next_ids):
        z = self.norm_h(hidden)
        if self.use_next:
            z = torch.cat((z, self.norm_e(self.target.embedding(next_ids).to(z.dtype))), -1)
        x = self.proj(z)
        x = x + self.mlp(self.norm_mlp(x))
        return self.target.head(self.norm(x))


def make_head(kind, model):
    if kind == "A":
        return HeadA(model)
    if kind in ("B", "Bh"):
        return HeadB(model, use_next=kind == "B")
    raise ValueError(f"unknown head {kind}")


def load_head(path, model, map_location="cpu"):
    blob = torch.load(path, map_location=map_location, weights_only=False)
    head = make_head(blob["kind"], model)
    head.load_state_dict(blob["state_dict"])
    return head.eval(), blob
