"""KV-cache inference for G5's LanguageModel (teams/05-architecture/harness/week2/model.py).

G5's `LanguageModel.forward` runs a whole window per call: no cache, RoPE from position 0, and an eager T x T score
matrix. Generation therefore costs one full forward per new token, and speculative decoding needs a cache it can
crop. `CachedLM` runs the same modules (same weights, same RoPE, same MoE, same head) one chunk at a time against a
preallocated per-layer K/V cache:

- RoPE at absolute positions `start .. start + t - 1` (G5's interleaved-pair layout and rotary fraction);
- grouped-query attention without repeating K/V, eager in fp32 like G5 (or SDPA on global layers);
- local window and sink layers (`attn_pattern` "L"), and the attention gate;
- MoE as G5 runs it (`dense`: every expert on every token) or `sparse` (only the chosen experts, same value),
  which also counts the distinct routed experts each call touches;
- logits for all positions, the last one only, or none (prefill), and the final hidden states for draft heads.

`test_g5_spec.py` checks it against `LanguageModel.forward` in fp32: every position, KE2 and KAS heads, GQA,
local + sink + gate layers, chunked prefill, crop and refeed, and dense against sparse MoE.
"""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TEAMS = Path(__file__).resolve().parents[4]
HARNESS = TEAMS / "05-architecture" / "harness"
DRYRUN2 = TEAMS / "05-architecture" / "configs" / "arms" / "dryrun2.yaml"
TOKENIZER = TEAMS / "03-tokenizer" / "release" / "tokenizer.json"


def g5():
    """Team 5's harness package (`week2`), imported from the lab tree."""
    if str(HARNESS) not in sys.path:
        sys.path.insert(0, str(HARNESS))
    import week2.model

    return week2.model


def arm_spec(arm=DRYRUN2, **overrides):
    """The resolved `model` mapping of a G5 arm, with optional overrides (`moe` is merged key by key)."""
    g5()
    from week2.config import load_runtime

    spec = load_runtime(Path(arm))["model"]
    moe = overrides.pop("moe", None)
    spec.update(overrides)
    if moe:
        spec["moe"] = {**spec["moe"], **moe}
    return spec


def token_table(tokenizer=TOKENIZER, vocab_size=131072, positions=32):
    """Team 4's raw byte table (rows uint8 [V, P], lengths int16 [V]) built from a tokenizer.json."""
    g5()
    from week2.raw_vocab import raw_token_bytes

    raw = raw_token_bytes(json.loads(Path(tokenizer).read_text("utf8")), vocab_size, positions)
    rows = np.zeros((vocab_size, positions), np.uint8)
    lengths = np.zeros(vocab_size, np.int16)
    for i, piece in enumerate(raw):
        rows[i, : len(piece)] = np.frombuffer(piece, np.uint8)
        lengths[i] = len(piece)
    return rows, lengths


def build_model(spec, rows, lengths, seed=1234):
    torch.manual_seed(seed)
    return g5().LanguageModel(spec, rows, lengths).eval()


def to_device(model, device):
    """`model.to(device)`, except that on MPS (no float64) the float64 buffers become float32 first.

    The KAS codec (G, Phi) and the head's byte scales are float64 and KASCodec._apply forces them back to float64.
    Every forward path casts them to the compute dtype before use (`.to(weight.dtype)`, `.to(h.dtype)`), so an
    fp32 copy gives the same fp32 forward; only the float64 export helpers (`codes`, `positions`) need the original.
    """
    device = torch.device(device)
    if device.type == "mps":
        for module in model.modules():
            for name, buf in module._buffers.items():
                if buf is not None and buf.dtype == torch.float64:
                    module._buffers[name] = buf.float()
            if type(module).__name__ == "KASCodec":
                module._apply = types.MethodType(nn.Module._apply, module)
    return model.to(device)


def canonical_codec(state):
    """A state dict with the exact float64 KAS codec (G, Phi) put back where it holds an fp32 copy (a model that was
    on MPS, see `to_device`). The copy must be exactly the fp32 rounding of the public fixture, or this stops."""
    if "codec.G" not in state or all(state[f"codec.{k}"].dtype == torch.float64 for k in ("G", "Phi")):
        return state
    g5()
    from week2.kas_v2 import KASCodec

    codec = KASCodec()
    state = dict(state)
    for k in ("G", "Phi"):
        want = getattr(codec, k)
        if not torch.equal(state[f"codec.{k}"].float(), want.float()):
            raise ValueError(f"codec.{k} is not the public KAS V2 fixture (not even after fp32 rounding)")
        state[f"codec.{k}"] = want.clone()
    return state


def load_checkpoint(path, rows=None, lengths=None, map_location="cpu"):
    """A checkpoint written by `train.py` here ({"spec", "state_dict"}), or a G5 run folder (checkpoint.pt +
    manifest.json, `config.model`). The byte table comes from the state dict when it holds one."""
    path = Path(path)
    if path.is_dir():
        path = path / "checkpoint.pt"
    blob = torch.load(path, map_location=map_location, weights_only=False)
    if "spec" in blob:
        spec, state = blob["spec"], blob["state_dict"]
    else:
        manifest = json.loads((path.parent / "manifest.json").read_text("utf8"))
        spec = manifest["config"]["model"]
        state = blob.get("model", blob.get("state_dict", blob))
    state = canonical_codec(state)
    spec = dict(spec, mtp="mtp_head.weight" in state)
    if "embedding.rows" in state:
        rows, lengths = state["embedding.rows"].numpy(), state["embedding.lengths"].numpy()
    elif rows is None:
        rows, lengths = token_table(vocab_size=spec["vocab_size"], positions=spec.get("ke_max_pos", 32))
    model = g5().LanguageModel(spec, rows, lengths)
    model.load_state_dict(state)
    return model.eval(), blob


def rope(x, positions, theta, rotary_dim):
    """G5's `GQA.rotary` at absolute positions: adjacent pairs, first `rotary_dim` channels, fp32 angles."""
    inv = theta ** (-torch.arange(0, rotary_dim, 2, device=x.device).float() / rotary_dim)
    angle = positions.float()[:, None] * inv[None, :]
    a, b = x.float()[..., :rotary_dim:2], x.float()[..., 1:rotary_dim:2]
    cos, sin = angle.cos(), angle.sin()
    rotated = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(x.dtype)
    return rotated if rotary_dim == x.shape[-1] else torch.cat((rotated, x[..., rotary_dim:]), dim=-1)


class KVCache:
    """Preallocated K/V per layer, [batch, kv heads, max_len, head dim]; `crop` only moves the length."""

    def __init__(self, n_layer, batch, n_kv, head_dim, max_len, dtype, device):
        shape = (batch, n_kv, max_len, head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layer)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layer)]
        self.length = 0
        self.max_len = max_len

    def crop(self, length):
        if not 0 <= length <= self.length:
            raise ValueError(f"cannot crop a cache of {self.length} tokens to {length}")
        self.length = length

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

    def bytes_per_token(self):
        return self.nbytes() // self.max_len


def kv_bytes_per_token(spec, bytes_per_element, context=None):
    """K and V bytes one token adds: layers x KV heads x head dim x 2. A local layer holds at most its window."""
    head_dim = spec["n_embd"] // spec["n_head"]
    pattern = spec.get("attn_pattern") or ["G"] * spec["n_layer"]
    total = 0.0
    for kind in pattern:
        share = 1.0
        if kind == "L" and context:
            share = min(1.0, spec["attn_window"] / context)
        total += 2 * spec["n_kv_head"] * head_dim * bytes_per_element * share
    return total


class CachedLM:
    """Incremental forward of a G5 `LanguageModel`. `attn`: eager | sdpa. `moe`: dense | sparse."""

    def __init__(self, model, attn="eager", moe="dense"):
        if attn not in ("eager", "sdpa") or moe not in ("dense", "sparse"):
            raise ValueError("attn must be eager or sdpa, moe dense or sparse")
        self.model = model
        self.spec = model.spec
        self.attn = attn
        self.moe = moe
        self.expert_counts = None
        first = model.blocks[0].attn
        self.n_kv, self.head_dim = first.nkv, first.d

    @property
    def device(self):
        return next(self.model.parameters()).device

    def new_cache(self, max_len, batch=1, dtype=None):
        dtype = dtype or next(self.model.parameters()).dtype
        return KVCache(len(self.model.blocks), batch, self.n_kv, self.head_dim, max_len, dtype, self.device)

    def count_experts(self, on=True):
        """Record, per call and layer, how many distinct routed experts the call's tokens chose (sparse or dense)."""
        self.expert_counts = [] if on else None

    @torch.no_grad()
    def forward(self, ids, cache, logits="all", hidden=False):
        """Run `ids` [B, t] after the `cache.length` cached tokens. Returns (logits or None, hidden or None)."""
        if ids.ndim == 1:
            ids = ids[None]
        b, t = ids.shape
        start = cache.length
        if start + t > cache.max_len:
            raise ValueError(f"cache holds {cache.max_len} tokens; {start} + {t} do not fit")
        m = self.model
        x = m.embedding(ids)
        valid = torch.ones(b, t, dtype=torch.bool, device=ids.device)
        positions = torch.arange(start, start + t, device=ids.device)
        counts = [] if self.expert_counts is not None else None
        for i, block in enumerate(m.blocks):
            x = x + self._attention(block.attn, block.n1(x), x, cache, i, positions)
            x = x + self._moe(block.moe, block.n2(x), valid, counts)
        cache.length = start + t
        if counts is not None:
            self.expert_counts.append(counts)
        h = m.norm(x)
        out = None
        if logits == "all":
            out = m.head(h)
        elif logits == "last":
            out = m.head(h[:, -1:])
        elif logits is not None:
            raise ValueError("logits must be all, last or None")
        return out, (h if hidden else None)

    def prefill(self, ids, cache, chunk=512, logits="last", hidden=False):
        """Feed a long prompt in chunks of `chunk` tokens (bounds the eager score matrix to chunk x context)."""
        if ids.ndim == 1:
            ids = ids[None]
        out = h = None
        for s in range(0, ids.shape[1], chunk):
            last = s + chunk >= ids.shape[1]
            out, h = self.forward(ids[:, s : s + chunk], cache, logits if last else None, hidden and last)
        return out, h

    def _attention(self, a, x, residual, cache, layer, positions):
        b, t, w = x.shape
        start, end = int(positions[0]), int(positions[-1]) + 1
        q = rope(a.q(x).view(b, t, a.nh, a.d).transpose(1, 2), positions, a.theta, a.rotary_dim)
        k = rope(a.k(x).view(b, t, a.nkv, a.d).transpose(1, 2), positions, a.theta, a.rotary_dim)
        v = a.v(x).view(b, t, a.nkv, a.d).transpose(1, 2)
        cache.k[layer][:, :, start:end] = k
        cache.v[layer][:, :, start:end] = v
        keys = cache.k[layer][:, :, :end].to(q.dtype)
        values = cache.v[layer][:, :, :end].to(v.dtype)
        if self.attn == "sdpa" and not a.local:
            mask = None
            if t > 1:
                mask = torch.arange(end, device=x.device)[None, :] <= positions[:, None]
            heads = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask, enable_gqa=a.nh != a.nkv)
        else:
            heads = self._eager(a, q, keys, values, positions)
        out = heads.transpose(1, 2).reshape(b, t, w)
        if a.gate is not None:
            out = out * torch.sigmoid(a.gate(x if a.gate_input == "normalized" else residual))
        return a.o(out)

    @staticmethod
    def _eager(a, q, keys, values, positions):
        """G5's eager attention on the cache; query head h reads KV head h // group, as `repeat_interleave` does."""
        b, nh, t, d = q.shape
        group = nh // a.nkv
        length = keys.shape[2]
        qg = q.float().reshape(b, a.nkv, group * t, d)
        logits = (qg @ keys.float().transpose(-2, -1) / math.sqrt(d)).view(b, nh, t, length)
        kpos = torch.arange(length, device=q.device)
        mask = kpos[None, :] <= positions[:, None]
        if a.local:
            mask = mask & ((positions[:, None] - kpos[None, :]) < a.window)
        logits = logits.masked_fill(~mask, float("-inf"))
        if a.sink is not None and not bool(torch.isneginf(a.sink).all()):
            sink = a.sink.float().view(1, nh, 1, 1).expand(b, -1, t, -1)
            probs = torch.cat((logits, sink), dim=-1).softmax(-1)[..., :length].to(values.dtype)
        else:
            probs = logits.softmax(-1).to(values.dtype)
        probs = probs.reshape(b, a.nkv, group * t, length)
        return (probs @ values).view(b, nh, t, d)

    def _route(self, moe, flat):
        scores = F.linear(flat.float(), moe.router.weight.float()).softmax(-1)
        if moe.balance_gamma != 0.0:
            choice = (scores + moe.router_bias.to(scores.dtype)).topk(moe.topk, dim=-1).indices
            gates = scores.gather(-1, choice)
        else:
            gates, choice = scores.topk(moe.topk, dim=-1)
        return gates / gates.sum(-1, keepdim=True), choice

    def _moe(self, moe, x, valid, counts):
        if self.moe == "dense" and counts is None:
            return moe(x, valid)
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        gates, choice = self._route(moe, flat)
        chosen = torch.unique(choice)
        if counts is not None:
            counts.append(int(chosen.numel()))
        if self.moe == "dense":
            return moe(x, valid)
        output = torch.zeros(flat.shape, dtype=torch.float32, device=flat.device)
        for e in chosen.tolist():
            rows, slot = (choice == e).nonzero(as_tuple=True)
            output.index_add_(0, rows, gates[rows, slot, None].float() * moe.experts[e](flat[rows]).float())
        output = output.to(flat.dtype)
        for expert in moe.shared:
            output = output + expert(flat)
        return output.reshape(shape)
