"""Measure speculative decoding on G5 models: step costs, acceptance, end-to-end speed, experts per verify step.

    python bench.py costs  --device mps [--checkpoint target.pt] [--draft draft.pt] --out results/costs_<tag>.json
    python bench.py accept --target target.pt --draft draft.pt --heads DIR --device mps --out results/accept_<tag>.json
    python bench.py report [results/*.json]

`costs` times one call of the target on w = 1..9 new tokens at a given context (a verification of w - 1 drafted
tokens), one draft-model token and one draft-head call, as medians over repeats. Without --checkpoint the target is
dry run 2's shape (`dryrun2.yaml`: 8 layers, width 512, 2 KV heads, 16 + 1 experts of 768, KAS V2 head) with random
weights, which is enough for time and memory but not for acceptance.

`accept` generates from the first tokens of validation documents with every mode (plain, the draft model at several
k, heads A / Bh / B), greedy and sampled, and records per-prompt counts, times and whether the greedy text equals
plain greedy (sha256 of the token ids only). It also counts the distinct routed experts the target's MoE layers
touch when verifying w tokens on real text.

`report` prints the README tables from the committed JSON (numbers only: no text or token ids are stored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cached_lm import CachedLM, arm_spec, build_model, load_checkpoint, to_device, token_table  # noqa: E402
from draft_heads import load_head, make_head  # noqa: E402
from spec_decode import DraftHead, DraftModel, generate, sync  # noqa: E402

DRAFT_SHAPE = dict(n_layer=2, n_embd=256, n_head=4, n_kv_head=2, moe=dict(num_experts=4, ffn_hidden=512))


def environment(device):
    return {"python": platform.python_version(), "torch": torch.__version__, "machine": platform.machine(),
            "processor": platform.processor(), "platform": platform.platform(), "device": str(device),
            "cpu_threads": torch.get_num_threads()}


def median_ms(fn, reps, warmup, device):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        sync(device)
        t = time.perf_counter()
        fn()
        sync(device)
        times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times)


def models_for_costs(a, device):
    rows, lengths = token_table()
    if a.checkpoint:
        target, _ = load_checkpoint(a.checkpoint, rows, lengths)
    else:
        target = build_model(arm_spec(), rows, lengths)
    if a.draft:
        draft, _ = load_checkpoint(a.draft, rows, lengths)
    else:
        draft = build_model(arm_spec(**DRAFT_SHAPE), rows, lengths, seed=4321)
    return to_device(target, device), to_device(draft, device)


@torch.no_grad()
def cmd_costs(a):
    device = torch.device(a.device)
    target, draft = models_for_costs(a, device)
    vocab = target.spec["vocab_size"]
    g = torch.Generator().manual_seed(0)
    out = {"env": environment(device), "target_spec": target.spec, "draft_spec": draft.spec,
           "target_parameters": sum(p.numel() for p in target.parameters()),
           "draft_parameters": sum(p.numel() for p in draft.parameters()),
           "weights": "checkpoint" if a.checkpoint else "random (dry run 2 shape)", "reps": a.reps, "rows": []}
    heads = {kind: make_head(kind, target).to(device).eval() for kind in ("A", "B")}
    for moe in a.moe.split(","):
        lm, dlm = CachedLM(target, a.attn, moe), CachedLM(draft, a.attn, moe)
        for context in a.contexts:
            ids = torch.randint(0, vocab, (1, context + 16), generator=g).to(device)
            cache = lm.new_cache(context + 16)
            lm.prefill(ids[:, :context], cache, chunk=a.chunk, logits=None)
            dcache = dlm.new_cache(context + 16)
            dlm.prefill(ids[:, :context], dcache, chunk=a.chunk, logits=None)

            def call(w):
                lm.forward(ids[:, context : context + w], cache, logits="all", hidden=True)
                cache.crop(context)

            def dcall():
                dlm.forward(ids[:, context : context + 1], dcache, logits="last")
                dcache.crop(context)

            row = {"moe": moe, "context": context, "verify_ms": {}}
            for w in range(1, a.max_width + 1):
                row["verify_ms"][w] = median_ms(lambda: call(w), a.reps, a.warmup, device)
            row["draft_token_ms"] = median_ms(dcall, a.reps, a.warmup, device)
            h = torch.randn(1, 1, target.spec["n_embd"], device=device)
            nxt = ids[:, :1]
            for kind, head in heads.items():
                row[f"head_{kind}_ms"] = median_ms(lambda: head(h, nxt), a.reps, a.warmup, device)
            out["rows"].append(row)
            print(json.dumps(row), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


def prompts_from_val(data, n, length):
    data = Path(data).expanduser()
    ids = np.fromfile(data / "val.bin", dtype=np.uint32).astype(np.int64)
    eos = json.loads((data / "meta.json").read_text())["eos"]
    docs, start = [], 0
    for end in np.flatnonzero(ids == eos):
        if end - start >= length + 64:
            docs.append(ids[start : start + length].tolist())
        start = end + 1
        if len(docs) == n:
            break
    return docs


def digest(tokens):
    return hashlib.sha256(np.asarray(tokens, dtype=np.int64).tobytes()).hexdigest()[:16]


@torch.no_grad()
def experts_per_verify(lm, prompts, widths):
    """Mean distinct routed experts per MoE layer when the target runs w real-text tokens after a prompt."""
    lm.count_experts()
    out = {}
    device = lm.device
    for w in widths:
        counts = []
        for p in prompts:
            cache = lm.new_cache(len(p))
            lm.expert_counts = None
            lm.prefill(torch.tensor([p[:-w]], device=device), cache, logits=None)
            lm.count_experts()
            lm.forward(torch.tensor([p[-w:]], device=device), cache, logits=None)
            counts.extend(lm.expert_counts[0])
        out[w] = statistics.mean(counts)
    lm.count_experts(False)
    return out


@torch.no_grad()
def cmd_accept(a):
    device = torch.device(a.device)
    rows, lengths = token_table()
    target, tblob = load_checkpoint(a.target, rows, lengths)
    target = to_device(target, device)
    draft, dblob = load_checkpoint(a.draft, rows, lengths)
    draft = to_device(draft, device)
    lm = CachedLM(target, a.attn, a.moe)
    dlm = CachedLM(draft, a.attn, a.moe)
    heads = {}
    for kind in a.head_kinds.split(","):
        path = Path(a.heads).expanduser() / f"head_{kind}.pt"
        head, hblob = load_head(path, target)
        heads[kind] = (head.to(device), hblob["meta"])
    prompts = prompts_from_val(a.data, a.prompts, a.prompt_len)
    modes = [("plain", None, 0.0)]
    modes += [(f"draft k={k}", DraftModel(dlm, k), 0.0) for k in a.ks]
    modes += [(f"head {kind}", DraftHead(h), 0.0) for kind, (h, _) in heads.items()]
    for t in a.temperatures:
        modes += [(f"plain T={t:g}", None, t), (f"draft k={a.sample_k} T={t:g}", DraftModel(dlm, a.sample_k), t)]
        modes += [(f"head {kind} T={t:g}", DraftHead(h), t) for kind, (h, _) in heads.items() if kind == "B"]
    generate(lm, prompts[0], 8)  # warm-up
    results = {"env": environment(device), "attn": a.attn, "moe": a.moe, "max_new": a.max_new,
               "prompt_len": a.prompt_len, "prompts": len(prompts), "rounds": a.rounds,
               "target": {"val_ce": tblob["meta"]["val_ce"], "parameters": tblob["meta"]["parameters"],
                          "train_tokens": tblob["meta"]["args"]["steps"] * tblob["meta"]["args"]["batch"]
                          * tblob["meta"]["args"]["seq"], "spec": tblob["spec"]},
               "draft": {"val_ce": dblob["meta"]["val_ce"], "parameters": dblob["meta"]["parameters"],
                         "train_tokens": dblob["meta"]["args"]["steps"] * dblob["meta"]["args"]["batch"]
                         * dblob["meta"]["args"]["seq"], "spec": dblob["spec"],
                         "distilled": bool(dblob["meta"]["args"].get("distill_from"))},
               "heads": {k: {"val_ce_t2": m["val_ce_t2_after"], "val_ce_t2_untrained": m["val_ce_t2_before"],
                             "parameters": m["parameters"]} for k, (_, m) in heads.items()},
               "modes": {}}
    plain_digest = {}
    for r in range(a.rounds):
        order = modes if r % 2 == 0 else modes[::-1]
        for name, proposer, temp in order:
            rows_out = results["modes"].setdefault(name, {"temperature": temp, "per_prompt": []})["per_prompt"]
            for i, p in enumerate(prompts):
                new, st = generate(lm, p, a.max_new, proposer, temperature=temp, seed=1000 * r + i)
                d = st.as_dict()
                d.pop("accepted_per_round")
                d.update(round=r, prompt=i, digest=digest(new))
                if name == "plain":
                    plain_digest[(r, i)] = d["digest"]
                rows_out.append(d)
            print(name, r, flush=True)
    for name, block in results["modes"].items():
        if block["temperature"] == 0:
            for d in block["per_prompt"]:
                d["same_as_plain"] = d["digest"] == plain_digest.get((d["round"], d["prompt"]))
    results["experts_per_verify"] = experts_per_verify(CachedLM(target, a.attn, "sparse"), prompts,
                                                       list(range(1, 10)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=1))


# ---------------------------------------------------------------- report


def speedup_model(costs_row, k, alpha, head=None):
    """Expected speed-up over plain decoding with per-token acceptance alpha (independent tokens)."""
    v = costs_row["verify_ms"]
    t1 = v["1"] if "1" in v else v[1]
    get = lambda w: v[str(w)] if str(w) in v else v[w]  # noqa: E731
    if head:
        tokens = 1 + alpha
        cost = get(2) + costs_row[f"head_{head}_ms"]
    else:
        tokens = (1 - alpha ** (k + 1)) / (1 - alpha) if alpha < 1 else k + 1
        cost = k * costs_row["draft_token_ms"] + get(k + 1)
    return tokens / (cost / t1)


def break_even(costs_row, k, head=None):
    lo, hi = 0.0, 1.0
    if speedup_model(costs_row, k, 0.999999, head) < 1:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if speedup_model(costs_row, k, mid, head) < 1 else (lo, mid)
    return hi


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(":--" if i == 0 else "--:" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def report_costs(path, data):
    print(f"\n### Step costs: {path.name} ({data['env']['device']}, {data['weights']}, "
          f"target {data['target_parameters'] / 1e6:.0f}M parameters, draft {data['draft_parameters'] / 1e6:.1f}M)\n")
    widths = sorted({int(w) for r in data["rows"] for w in r["verify_ms"]})
    rows = []
    for r in data["rows"]:
        t1 = r["verify_ms"]["1"]
        rows.append([r["moe"], r["context"], f"{t1:.1f}"] + [f"{r['verify_ms'][str(w)] / t1:.2f}" for w in widths[1:]]
                    + [f"{r['draft_token_ms']:.1f} ({r['draft_token_ms'] / t1:.2f})", f"{r['head_A_ms']:.2f}",
                       f"{r['head_B_ms']:.2f}"])
    print(table(["MoE path", "context", "1 token, ms"] + [f"{w} tokens" for w in widths[1:]]
                + ["draft token, ms (x target)", "head A, ms", "head B, ms"], rows))
    print("\nBreak-even acceptance (per drafted token) and the speed-up at 50% / 70% / 90% acceptance, from these costs:\n")
    rows = []
    for r in data["rows"]:
        for k in (1, 2, 3, 4, 6, 8):
            if str(k + 1) not in r["verify_ms"]:
                continue
            be = break_even(r, k)
            rows.append([r["moe"], r["context"], f"draft model, k={k}", "none" if be is None else f"{be:.0%}"]
                        + [f"{speedup_model(r, k, x):.2f}x" for x in (0.5, 0.7, 0.9)])
        for head in ("A", "B"):
            be = break_even(r, 1, head)
            rows.append([r["moe"], r["context"], f"head {head}, 1 token", "none" if be is None else f"{be:.0%}"]
                        + [f"{speedup_model(r, 1, x, head):.2f}x" for x in (0.5, 0.7, 0.9)])
    print(table(["MoE path", "context", "draft", "break-even", "at 50%", "at 70%", "at 90%"], rows))


def summarize_mode(block):
    rows = block["per_prompt"]
    tokens = sum(d["new_tokens"] for d in rows)
    decode = sum(d["decode_s"] for d in rows)
    first = sum(d["first_token_s"] for d in rows)
    proposed = sum(d["proposed"] for d in rows)
    accepted = sum(d["accepted"] for d in rows)
    rounds = sum(d["rounds"] for d in rows)
    return {"tok_s": (tokens - len(rows)) / decode, "tok_s_wall": tokens / (decode + first),
            "acceptance": accepted / proposed if proposed else None,
            "tokens_per_round": 1 + accepted / rounds if rounds else None,
            "same": sum(d.get("same_as_plain", False) for d in rows), "n": len(rows)}


def bootstrap_ratio(mode_rows, base_rows, n=2000, seed=0):
    """95% interval of (tokens/s mode) / (tokens/s plain), resampling prompts (paired by round and prompt)."""
    rng = np.random.default_rng(seed)
    key = lambda d: (d["round"], d["prompt"])  # noqa: E731
    base = {key(d): d for d in base_rows}
    pairs = [(d, base[key(d)]) for d in mode_rows if key(d) in base]
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(pairs), len(pairs))
        mt = sum(pairs[i][0]["new_tokens"] - 1 for i in pick) / sum(pairs[i][0]["decode_s"] for i in pick)
        bt = sum(pairs[i][1]["new_tokens"] - 1 for i in pick) / sum(pairs[i][1]["decode_s"] for i in pick)
        out.append(mt / bt)
    return np.percentile(out, [2.5, 97.5])


def report_accept(path, data):
    t, d = data["target"], data["draft"]
    print(f"\n### Acceptance and speed: {path.name} ({data['env']['device']}, attention {data['attn']}, MoE "
          f"{data['moe']}, {data['prompts']} prompts x {data['rounds']} rounds, {data['prompt_len']}-token prompts, "
          f"up to {data['max_new']} new tokens)\n")
    print(f"Target {t['parameters'] / 1e6:.0f}M parameters, {t['train_tokens'] / 1e6:.1f}M training tokens, "
          f"validation loss {t['val_ce']:.2f}; draft {d['parameters'] / 1e6:.1f}M, {d['train_tokens'] / 1e6:.1f}M tokens"
          f"{' (distilled from the target)' if d['distilled'] else ''}, validation loss {d['val_ce']:.2f}. "
          + "; ".join(f"head {k}: {v['parameters'] / 1e6:.2f}M trained parameters, t+2 loss {v['val_ce_t2_untrained']:.2f}"
                      f" untrained, {v['val_ce_t2']:.2f} trained" for k, v in data["heads"].items()) + ".\n")
    modes = data["modes"]
    rows = []
    for name, block in modes.items():
        s = summarize_mode(block)
        base_name = "plain" if block["temperature"] == 0 else f"plain T={block['temperature']:g}"
        base = summarize_mode(modes[base_name])
        ratio = s["tok_s"] / base["tok_s"]
        ci = bootstrap_ratio(block["per_prompt"], modes[base_name]["per_prompt"]) if name != base_name else None
        rows.append([name, f"{s['tok_s']:.1f}", f"{ratio:.2f}x" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci is not None else ""),
                     f"{s['tok_s_wall'] / base['tok_s_wall']:.2f}x",
                     "" if s["acceptance"] is None else f"{s['acceptance']:.1%}",
                     f"{s['tokens_per_round']:.2f}",
                     f"{s['same']}/{s['n']}" if block["temperature"] == 0 else "sampled"])
    print(table(["mode", "tokens/s", "speed-up [95% bootstrap]", "with first token", "acceptance",
                 "tokens per target call", "same text as plain"], rows))
    e = data["experts_per_verify"]
    n_exp = t["spec"]["moe"]["num_experts"]
    print(f"\nDistinct routed experts per MoE layer (of {n_exp}, top-{t['spec']['moe']['top_k']}) when the target "
          "verifies w real-text tokens: " + ", ".join(f"w={w}: {v:.1f}" for w, v in e.items()) + ".")


def cmd_report(a):
    paths = [Path(p) for p in a.paths] or sorted((HERE / "results").glob("*.json"))
    for path in paths:
        data = json.loads(path.read_text())
        if path.name.startswith("costs"):
            report_costs(path, data)
        elif path.name.startswith("accept"):
            report_accept(path, data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("costs")
    c.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    c.add_argument("--checkpoint")
    c.add_argument("--draft")
    c.add_argument("--contexts", type=int, nargs="+", default=[256, 2048])
    c.add_argument("--max-width", type=int, default=9)
    c.add_argument("--moe", default="dense,sparse")
    c.add_argument("--attn", default="eager")
    c.add_argument("--chunk", type=int, default=512)
    c.add_argument("--reps", type=int, default=15)
    c.add_argument("--warmup", type=int, default=3)
    c.add_argument("--out", required=True)
    s = sub.add_parser("accept")
    s.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    s.add_argument("--data", default="~/.cache/era-g12-spec/data")
    s.add_argument("--target", required=True)
    s.add_argument("--draft", required=True)
    s.add_argument("--heads", required=True)
    s.add_argument("--head-kinds", default="A,Bh,B")
    s.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4, 6])
    s.add_argument("--sample-k", type=int, default=3)
    s.add_argument("--temperatures", type=float, nargs="*", default=[1.0])
    s.add_argument("--prompts", type=int, default=20)
    s.add_argument("--prompt-len", type=int, default=64)
    s.add_argument("--max-new", type=int, default=128)
    s.add_argument("--rounds", type=int, default=2)
    s.add_argument("--attn", default="eager")
    s.add_argument("--moe", default="dense")
    s.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("paths", nargs="*")
    a = ap.parse_args(argv)
    {"costs": cmd_costs, "accept": cmd_accept, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
