"""Laptop-scale training for the speculative decoding test: data, a G5 target, a G5 draft model, draft heads.

No checkpoint of our model has an MTP head, and dry run 2's weights are not on a laptop, so acceptance is measured
on G5 models trained here for minutes. They are G5's own `LanguageModel` (KAS V2 head, GQA, RoPE, MoE with a shared
expert, frozen p1536 tokenizer), smaller and far less trained than dry run 2: acceptance from them is a proxy.

    python train.py data  --out DIR [--train-tokens 4000000 --val-tokens 200000]
    python train.py init  --out random.pt [--layers 8 --width 512 ... --seq 4096]
    python train.py lm    --data DIR --out target.pt [--layers 8 --width 512 ...] [--distill-from target.pt]
    python train.py heads --data DIR --target target.pt --kinds A,Bh,B --out-dir DIR

`data` streams FineWeb sample-10BT (English web text, ODC-By) and tokenizes it with the frozen tokenizer; the
first documents go to validation. Only token ids stay on the machine; nothing from it is committed.
`lm` trains with dry run 2's optimizer (Team 5's `build_optimizer` on `dryrun2.yaml`: Muon 0.006 on the block
matrices, AdamW 0.001 on the rest, WSD schedule); it is not a recipe test at this scale. `--distill-from` adds the KL divergence
from a teacher's next-token distribution (the usual way to train a draft model for a given target).
`heads` trains draft heads on the frozen target, teacher-forced: h_t and token t+1 in, token t+2 out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cached_lm import DRYRUN2, TOKENIZER, arm_spec, build_model, canonical_codec, load_checkpoint, to_device, token_table  # noqa: E402
from draft_heads import make_head  # noqa: E402

EOS = 130822  # <|endoftext|>, the end-of-document role (teams/03-tokenizer/release/SPECIAL_TOKENS.md); not id 36


def device_default():
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cmd_data(a):
    from datasets import load_dataset
    from tokenizers import Tokenizer

    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOKENIZER))
    stream = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
    wanted = {"val": a.val_tokens, "train": a.train_tokens}
    buffers = {"val": [], "train": []}
    docs = {"val": 0, "train": 0}
    split = "val"
    batch = []

    def flush(texts):
        nonlocal split
        for enc in tok.encode_batch(texts, add_special_tokens=False):
            if split is None:
                return
            buffers[split].extend(enc.ids + [EOS])
            docs[split] += 1
            if len(buffers[split]) >= wanted[split]:
                buffers[split] = buffers[split][: wanted[split]]
                split = "train" if split == "val" else None

    for doc in stream:
        batch.append(doc["text"])
        if len(batch) == 256:
            flush(batch)
            batch = []
            if split is None:
                break
            print(f"val {len(buffers['val']):,} train {len(buffers['train']):,}", flush=True)
    meta = {"source": "HuggingFaceFW/fineweb sample-10BT (streamed, first documents)", "tokenizer_sha256":
            sha256(TOKENIZER), "eos": EOS, "files": {}}
    for name, ids in buffers.items():
        path = out / f"{name}.bin"
        np.asarray(ids, dtype=np.uint32).tofile(path)
        meta["files"][name] = {"tokens": len(ids), "documents": docs[name], "sha256": sha256(path)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    sys.stdout.flush()
    os._exit(0)  # datasets' streaming thread pool can hang interpreter exit


def tokens(data, split):
    return torch.from_numpy(np.fromfile(Path(data).expanduser() / f"{split}.bin", dtype=np.uint32).astype(np.int64))


def batches(ids, batch, seq, generator):
    while True:
        starts = torch.randint(0, len(ids) - seq - 1, (batch,), generator=generator)
        yield torch.stack([ids[s : s + seq + 1] for s in starts])


def lr_at(step, steps, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


@torch.no_grad()
def val_loss(model, val, seq, device, n_windows=64, head=None):
    """Mean next-token (or, with a head, t+2) cross-entropy over fixed validation windows."""
    model.eval()
    total, count = 0.0, 0
    starts = torch.linspace(0, len(val) - seq - 2, n_windows).long()
    for i in range(0, n_windows, 8):
        x = torch.stack([val[s : s + seq + 2] for s in starts[i : i + 8]]).to(device)
        valid = torch.ones_like(x[:, :seq], dtype=torch.bool)
        if head is None:
            logits = model(x[:, :seq], valid)
            loss = F.cross_entropy(logits.flatten(0, 1).float(), x[:, 1 : seq + 1].flatten(), reduction="sum")
            count += x[:, 1 : seq + 1].numel()
        else:
            h = model.hidden(x[:, :seq], valid)
            logits = head(h[:, :-1], x[:, 1:seq])
            loss = F.cross_entropy(logits.flatten(0, 1).float(), x[:, 2 : seq + 1].flatten(), reduction="sum")
            count += x[:, 2 : seq + 1].numel()
        total += float(loss)
    return total / count


def lm_spec(a):
    return arm_spec(n_layer=a.layers, n_embd=a.width, n_head=a.heads, n_kv_head=a.kv_heads, block_size=a.seq,
                    moe=dict(num_experts=a.experts, top_k=a.top_k, num_shared=a.shared, ffn_hidden=a.ffn))


def cmd_lm(a):
    device = torch.device(a.device)
    rows, lengths = token_table()
    spec = lm_spec(a)
    model = to_device(build_model(spec, rows, lengths, seed=a.seed), device).train()
    teacher = None
    if a.distill_from:
        teacher, _ = load_checkpoint(a.distill_from, rows, lengths)
        teacher = to_device(teacher, device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    if a.optim == "dryrun2":
        from week2.config import load_runtime
        from week2.optim import build_optimizer, lr_scale, set_lr_scale

        recipe = load_runtime(DRYRUN2)["optim"]
        opt = build_optimizer(model, recipe)
        schedule = lambda step: set_lr_scale(opt, lr_scale(step + 1, a.steps, recipe))  # noqa: E731
    else:
        recipe = {"name": "adamw", "lr": a.lr, "betas": [0.9, 0.95], "weight_decay": 0.1, "schedule": "cosine"}
        opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)

        def schedule(step):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, a.steps, a.lr, a.warmup)
    train, val = tokens(a.data, "train"), tokens(a.data, "val")
    gen = torch.Generator().manual_seed(a.seed)
    stream = batches(train, a.batch, a.seq, gen)
    history = []
    t0 = time.perf_counter()
    for step in range(a.steps):
        schedule(step)
        x = next(stream).to(device)
        inp, tgt = x[:, :-1], x[:, 1:]
        valid = torch.ones_like(inp, dtype=torch.bool)
        logits = model(inp, valid)
        ce = F.cross_entropy(logits.flatten(0, 1).float(), tgt.flatten())
        loss = ce
        kl = None
        if teacher is not None:
            with torch.no_grad():
                t_logp = F.log_softmax(teacher(inp, valid).float(), -1)
            kl = F.kl_div(F.log_softmax(logits.float(), -1), t_logp, log_target=True, reduction="batchmean") / a.seq
            loss = a.distill_weight * kl + (1 - a.distill_weight) * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        model.update_router_bias()
        if step % a.log_every == 0 or step == a.steps - 1:
            row = {"step": step, "ce": round(ce.item(), 4), "s": round(time.perf_counter() - t0, 1)}
            if kl is not None:
                row["kl"] = round(kl.item(), 4)
            history.append(row)
            print(json.dumps(row), flush=True)
    vl = val_loss(model, val, a.seq, device)
    print(json.dumps({"val_ce": vl}), flush=True)
    meta = {"args": vars(a), "optimizer": recipe, "val_ce": vl, "train_seconds": time.perf_counter() - t0,
            "history": history,
            "parameters": sum(p.numel() for p in model.parameters()), "data": json.loads(
                (Path(a.data).expanduser() / "meta.json").read_text())}
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"spec": spec, "state_dict": canonical_codec(model.cpu().state_dict()), "meta": meta}, out)


def cmd_init(a):
    rows, lengths = token_table()
    spec = lm_spec(a)
    model = build_model(spec, rows, lengths, seed=a.seed)
    meta = {"args": vars(a), "trained": False, "parameters": sum(p.numel() for p in model.parameters())}
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"spec": spec, "state_dict": canonical_codec(model.state_dict()), "meta": meta}, out)
    print(out, meta["parameters"])


def cmd_heads(a):
    device = torch.device(a.device)
    target, _ = load_checkpoint(a.target)
    target = to_device(target, device).eval()
    for p in target.parameters():
        p.requires_grad_(False)
    train, val = tokens(a.data, "train"), tokens(a.data, "val")
    out_dir = Path(a.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    for kind in a.kinds.split(","):
        head = make_head(kind, target).to(device).train()
        params = [p for p in head.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
        gen = torch.Generator().manual_seed(a.seed)
        stream = batches(train, a.batch, a.seq + 1, gen)
        before = val_loss(target, val, a.seq, device, head=head.eval())
        head.train()
        history = []
        t0 = time.perf_counter()
        for step in range(a.steps):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, a.steps, a.lr, a.warmup)
            x = next(stream).to(device)
            with torch.no_grad():
                h = target.hidden(x[:, : a.seq], torch.ones_like(x[:, : a.seq], dtype=torch.bool))
            logits = head(h[:, :-1], x[:, 1 : a.seq])
            loss = F.cross_entropy(logits.flatten(0, 1).float(), x[:, 2 : a.seq + 1].flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step % a.log_every == 0 or step == a.steps - 1:
                row = {"head": kind, "step": step, "ce": round(loss.item(), 4), "s": round(time.perf_counter() - t0, 1)}
                history.append(row)
                print(json.dumps(row), flush=True)
        after = val_loss(target, val, a.seq, device, head=head.eval())
        print(json.dumps({"head": kind, "val_ce_t2_before": before, "val_ce_t2_after": after}), flush=True)
        meta = {"args": vars(a), "kind": kind, "val_ce_t2_before": before, "val_ce_t2_after": after,
                "train_seconds": time.perf_counter() - t0, "history": history,
                "parameters": sum(p.numel() for p in params), "target_sha256": sha256(a.target)}
        torch.save({"kind": kind, "state_dict": head.cpu().state_dict(), "meta": meta}, out_dir / f"head_{kind}.pt")
        head.to(device)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--out", default="~/.cache/era-g12-spec/data")
    d.add_argument("--train-tokens", type=int, default=4_000_000)
    d.add_argument("--val-tokens", type=int, default=200_000)
    for name in ("lm", "heads"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="~/.cache/era-g12-spec/data")
        p.add_argument("--device", default=device_default())
        p.add_argument("--seed", type=int, default=1234)
        p.add_argument("--steps", type=int, default=1000)
        p.add_argument("--batch", type=int, default=16)
        p.add_argument("--seq", type=int, default=256)
        p.add_argument("--warmup", type=int, default=50)
        p.add_argument("--log-every", type=int, default=25)
    init = sub.add_parser("init", help="save an untrained model (random weights), for costs, export and memory")
    init.add_argument("--seed", type=int, default=1234)
    init.add_argument("--seq", type=int, default=4096, help="block_size; llama.cpp caps its context at this")
    lm = sub.choices["lm"]
    for p in (lm, init):
        p.add_argument("--out", required=True)
        p.add_argument("--layers", type=int, default=8)
        p.add_argument("--width", type=int, default=512)
        p.add_argument("--heads", type=int, default=8)
        p.add_argument("--kv-heads", type=int, default=2)
        p.add_argument("--experts", type=int, default=16)
        p.add_argument("--top-k", type=int, default=2)
        p.add_argument("--shared", type=int, default=1)
        p.add_argument("--ffn", type=int, default=768)
    lm.add_argument("--optim", choices=["dryrun2", "adamw"], default="dryrun2",
                    help="dryrun2: Team 5's build_optimizer with dryrun2.yaml's optim (Muon + AdamW, WSD)")
    lm.add_argument("--lr", type=float, default=2e-3, help="--optim adamw only")
    lm.add_argument("--distill-from")
    lm.add_argument("--distill-weight", type=float, default=0.5)
    hd = sub.choices["heads"]
    hd.add_argument("--target", required=True)
    hd.add_argument("--kinds", default="A,Bh,B")
    hd.add_argument("--out-dir", required=True)
    hd.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args(argv)
    {"data": cmd_data, "init": cmd_init, "lm": cmd_lm, "heads": cmd_heads}[a.cmd](a)


if __name__ == "__main__":
    main()
