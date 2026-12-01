"""Long context on a laptop for G5's model: memory per 1k tokens at 8k, 32k and 128k, measured in PyTorch.

    python long_context.py formula                                   # every G5 arm, no run needed
    python long_context.py measure --context 32768 --device mps --cache-dtype float16 --out results/<file>.json
    python long_context.py sweep --device mps --out results/memory_mps.json   # one process per setting
    python long_context.py reference --context 8192 --device cpu --out results/reference_cpu.json
    python long_context.py report

`formula`: K and V bytes per token = layers x KV heads x head dim x 2 x bytes per element (a local layer holds at
most its window), per 1k tokens and in total at 8k / 32k / 128k, for each G5 arm and cache type (the llama.cpp
q8_0 and q4_0 block formats are 8.5 and 4.5 bits per element), and the T x T score matrix that G5's own forward
(`LanguageModel.forward`, eager, no cache) allocates per layer.

`measure`: dry run 2's shape with random weights (or `--checkpoint`; memory and speed do not depend on the
weights) run through `CachedLM` (the speculative folder's KV-cache adapter): a chunked prefill of `--context`
tokens, then decode steps at that context. It records the cache's bytes, the device memory before and after
(live tensors or RSS, and the peak), the prefill speed, the time per decoded
token and the time of a 4-token verification call (one round of a 3-token draft). `sweep` runs each setting in a
fresh process so that peaks do not carry over.

`reference`: G5's own forward on one window of `--context` tokens, which is what generating one token costs
without a cache; its peak memory and time.

Dry run 2 was trained at 2,048 tokens (`block_size`). Nothing here says how well it predicts beyond that: that is
Team 5's context extension work. This is the memory and speed side only.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SPEC_DIR = HERE.parents[1] / "speculative" / "g5_model"
sys.path.insert(0, str(SPEC_DIR))
from cached_lm import TEAMS, CachedLM, arm_spec, build_model, kv_bytes_per_token, load_checkpoint, to_device, token_table  # noqa: E402
from spec_decode import sync  # noqa: E402

ARMS = TEAMS / "05-architecture" / "configs" / "arms"
CONTEXTS = (8192, 32768, 131072)
DRAFT_SHAPE = dict(n_layer=2, n_embd=256, n_head=4, n_kv_head=2, moe=dict(num_experts=4, ffn_hidden=512))
CACHE_BITS = {"float32": 32, "bf16 / f16": 16, "q8_0": 8.5, "q4_0": 4.5}
MiB = 2**20


def maxrss_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def live_bytes(device):
    """Bytes in use now: MPS / CUDA tensors, or the CPU process's resident set."""
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    if device.type == "cuda":
        return torch.cuda.memory_allocated()
    import psutil

    return psutil.Process().memory_info().rss


def reserved_bytes(device):
    """High-water side: MPS driver memory (includes the allocator's cached blocks), CUDA peak, CPU peak RSS."""
    if device.type == "mps":
        return torch.mps.driver_allocated_memory()
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated()
    return maxrss_bytes()


MEMORY_SOURCE = {"mps": "live: torch.mps.current_allocated_memory; peak: torch.mps.driver_allocated_memory",
                 "cpu": "live: process RSS (psutil); peak: ru_maxrss",
                 "cuda": "live: torch.cuda.memory_allocated; peak: torch.cuda.max_memory_allocated"}


def arm_specs():
    out = {"dryrun2 (T2 shape)": arm_spec()}
    for name in ("t1", "t3", "attn1_mqa", "attn2_swa128_sink"):
        try:
            out[name] = arm_spec(ARMS / f"{name}.yaml")
        except Exception as error:  # an arm the resolver rejects is listed, not guessed
            out[name] = {"error": str(error)[:120]}
    out["draft (this folder)"] = arm_spec(**DRAFT_SHAPE)
    return out


def cmd_formula(a):
    rows = []
    for name, spec in arm_specs().items():
        if "error" in spec:
            rows.append({"arm": name, "error": spec["error"]})
            continue
        row = {"arm": name, "layers": spec["n_layer"], "kv_heads": spec["n_kv_head"],
               "head_dim": spec["n_embd"] // spec["n_head"], "pattern": "".join(spec.get("attn_pattern") or []) or "G" * spec["n_layer"],
               "window": spec.get("attn_window"), "n_head": spec["n_head"], "per_1k_mib": {}, "total_mib": {}}
        for cache, bits in CACHE_BITS.items():
            row["per_1k_mib"][cache] = {c: kv_bytes_per_token(spec, bits / 8, c) * 1024 / MiB for c in CONTEXTS}
            row["total_mib"][cache] = {c: kv_bytes_per_token(spec, bits / 8, c) * c / MiB for c in CONTEXTS}
        row["reference_scores_mib_per_layer"] = {c: spec["n_head"] * c * c * 4 / MiB for c in CONTEXTS}
        rows.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"contexts": CONTEXTS, "rows": rows}, indent=1))
    print(Path(a.out).read_text()[:400])


def load_model(a, device):
    rows, lengths = token_table()
    if a.checkpoint:
        model, _ = load_checkpoint(a.checkpoint, rows, lengths)
    else:
        model = build_model(arm_spec(**(DRAFT_SHAPE if a.model == "draft" else {})), rows, lengths)
    return to_device(model, device)


@torch.no_grad()
def cmd_measure(a):
    device = torch.device(a.device)
    torch.set_grad_enabled(False)
    dtype = getattr(torch, a.cache_dtype)
    before_load = live_bytes(device)
    model = load_model(a, device)
    lm = CachedLM(model, attn=a.attn)
    vocab = model.spec["vocab_size"]
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, vocab, (1, a.context + a.decode + 8), generator=g)
    sync(device)
    base = live_bytes(device)
    cache = lm.new_cache(a.context + a.decode + 8, dtype=dtype)
    sync(device)
    with_cache = live_bytes(device)
    peak = reserved_bytes(device)
    t0 = time.perf_counter()
    dev_ids = ids.to(device)
    for s in range(0, a.context, a.chunk):
        lm.forward(dev_ids[:, s : min(s + a.chunk, a.context)], cache, logits=None)
        sync(device)
        peak = max(peak, reserved_bytes(device))
    prefill_s = time.perf_counter() - t0
    after_prefill = live_bytes(device)
    times = []
    for i in range(a.decode):
        sync(device)
        t = time.perf_counter()
        lm.forward(dev_ids[:, a.context + i : a.context + i + 1], cache, logits="last")
        sync(device)
        times.append((time.perf_counter() - t) * 1000)
    peak = max(peak, reserved_bytes(device))
    cache.crop(a.context)
    verify = []
    for _ in range(max(3, a.decode // 4)):
        sync(device)
        t = time.perf_counter()
        lm.forward(dev_ids[:, a.context : a.context + 4], cache, logits="all", hidden=True)
        sync(device)
        verify.append((time.perf_counter() - t) * 1000)
        cache.crop(a.context)
    row = {"model": "checkpoint" if a.checkpoint else a.model, "device": str(device), "attn": a.attn,
           "cache_dtype": a.cache_dtype, "context": a.context, "chunk": a.chunk,
           "parameters": sum(p.numel() for p in model.parameters()),
           "kv_bytes": cache.nbytes(), "kv_bytes_per_token": cache.bytes_per_token(),
           "kv_formula_bytes_per_token": kv_bytes_per_token(model.spec, torch.tensor([], dtype=dtype).element_size()),
           "memory_source": MEMORY_SOURCE[device.type],
           "bytes_before_model": before_load, "bytes_model_loaded": base, "bytes_cache_allocated": with_cache,
           "bytes_after_prefill": after_prefill, "bytes_peak": peak,
           "prefill_s": prefill_s, "prefill_tok_s": a.context / prefill_s,
           "decode_ms": statistics.median(times[2:] or times), "verify4_ms": statistics.median(verify),
           "env": {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
                   "cpu_threads": torch.get_num_threads()}}
    print(json.dumps(row), flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(out.read_text()) if out.exists() else []
    key = lambda r: (r["model"], r["device"], r["attn"], r["cache_dtype"], r["context"])  # noqa: E731
    old = [r for r in old if key(r) != key(row)] + [row]
    out.write_text(json.dumps(old, indent=1))


def cmd_sweep(a):
    for model in a.models:
        for dtype in a.cache_dtypes:
            for context in a.contexts:
                chunk = a.chunk or max(64, min(2048, (256 * MiB) // (32 * context)))
                cmd = [sys.executable, __file__, "measure", "--model", model, "--device", a.device, "--cache-dtype",
                       dtype, "--context", str(context), "--chunk", str(chunk), "--attn", a.attn, "--decode",
                       str(a.decode), "--out", a.out]
                print(" ".join(cmd[2:]), flush=True)
                subprocess.run(cmd, check=True)


@torch.no_grad()
def cmd_reference(a):
    device = torch.device(a.device)
    model = load_model(a, device)
    ids = torch.randint(0, model.spec["vocab_size"], (1, a.context)).to(device)
    valid = torch.ones_like(ids, dtype=torch.bool)
    sync(device)
    base = live_bytes(device)
    times = []
    for _ in range(a.reps):
        sync(device)
        t = time.perf_counter()
        model(ids, valid)
        sync(device)
        times.append(time.perf_counter() - t)
    row = {"model": a.model, "device": str(device), "context": a.context, "forward_s": statistics.median(times),
           "bytes_model_loaded": base, "bytes_peak": reserved_bytes(device),
           "memory_source": MEMORY_SOURCE[device.type],
           "scores_bytes_per_layer": model.spec["n_head"] * a.context**2 * 4}
    print(json.dumps(row), flush=True)
    out = Path(a.out)
    old = json.loads(out.read_text()) if out.exists() else []
    old = [r for r in old if (r["device"], r["context"]) != (row["device"], row["context"])] + [row]
    out.write_text(json.dumps(old, indent=1))


# ---------------------------------------------------------------- report


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(":--" if i == 0 else "--:" for i in range(len(header))) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def gib(b):
    return f"{b / 2**30:.2f}"


def cmd_report(a):
    res = HERE / "results"
    f = json.loads((res / "formula.json").read_text())
    print("\n### KV cache per 1k tokens, by arm and cache type (formula; MiB per 1,024 tokens, and GiB in total at 8k / 32k / 128k)\n")
    rows = []
    for r in f["rows"]:
        if "error" in r:
            rows.append([r["arm"], "not resolved: " + r["error"][:60]] + [""] * 6)
            continue
        for cache in ("bf16 / f16", "q8_0", "float32"):
            per = r["per_1k_mib"][cache]
            tot = r["total_mib"][cache]
            per_cell = (f"{per['8192']:.3f}" if len({round(v, 6) for v in per.values()}) == 1
                        else " / ".join(f"{per[str(c)]:.3f}" for c in f["contexts"]))
            rows.append([r["arm"], f"{r['layers']} x {r['kv_heads']} x {r['head_dim']} ({r['pattern']})", cache, per_cell]
                        + [f"{tot[str(c)] / 1024:.3f}" for c in f["contexts"]])
    print(table(["arm", "layers x KV heads x head dim (pattern)", "cache", "MiB per 1k tokens", "8k, GiB", "32k, GiB",
                 "128k, GiB"], rows))
    r0 = f["rows"][0]
    print("\nG5's own forward (no cache) allocates an fp32 score matrix of n_head x T x T per layer: "
          + ", ".join(f"{gib(r0['reference_scores_mib_per_layer'][str(c)] * MiB)} GiB at {c // 1024}k" for c in f["contexts"])
          + " for the dry run 2 shape.")
    for path in sorted(res.glob("memory_*.json")):
        data = json.loads(path.read_text())
        print(f"\n### Measured: {path.name}\n")
        rows = []
        for r in sorted(data, key=lambda r: (r["model"], r["attn"], r["cache_dtype"], r["context"])):
            added = r["bytes_after_prefill"] - r["bytes_model_loaded"]
            rows.append([r["model"], r["attn"], r["cache_dtype"], f"{r['context'] / 1024:g}k",
                         f"{r['kv_bytes_per_token'] * 1024 / MiB:.3f}",
                         "yes" if r["kv_bytes_per_token"] == r["kv_formula_bytes_per_token"] else "NO",
                         gib(r["kv_bytes"]), f"{added / MiB / (r['context'] / 1024):.2f}",
                         gib(r["bytes_peak"]), f"{r['prefill_tok_s']:.0f}", f"{r['decode_ms']:.1f}",
                         f"{r['verify4_ms']:.1f} ({r['verify4_ms'] / r['decode_ms']:.2f})"])
        print(table(["model", "attention", "cache", "context", "KV MiB per 1k (measured)", "= formula",
                     "KV total, GiB", "device memory added per 1k, MiB", "peak, GiB", "prefill tok/s",
                     "decode ms/token", "4-token verify, ms (x decode)"], rows))
    for path in sorted(res.glob("reference_*.json")):
        data = json.loads(path.read_text())
        print(f"\n### G5's own forward without a cache: {path.name}\n")
        print(table(["context", "device", "one forward (= one generated token), s", "score matrix per layer, GiB",
                     "peak, GiB"], [[r["context"], r["device"], f"{r['forward_s']:.2f}",
                                     gib(r["scores_bytes_per_layer"]), gib(r["bytes_peak"])]
                                    for r in sorted(data, key=lambda r: (r["device"], r["context"]))]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    fo = sub.add_parser("formula")
    fo.add_argument("--out", default=str(HERE / "results" / "formula.json"))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    for name in ("measure", "sweep", "reference"):
        p = sub.add_parser(name)
        p.add_argument("--device", default=dev)
        p.add_argument("--checkpoint")
        p.add_argument("--attn", default="eager")
        p.add_argument("--decode", type=int, default=24)
        p.add_argument("--out", required=True)
    m = sub.choices["measure"]
    m.add_argument("--model", default="dryrun2", choices=["dryrun2", "draft"])
    m.add_argument("--context", type=int, required=True)
    m.add_argument("--chunk", type=int, default=256)
    m.add_argument("--cache-dtype", default="float16")
    s = sub.choices["sweep"]
    s.add_argument("--models", nargs="+", default=["dryrun2", "draft"])
    s.add_argument("--cache-dtypes", nargs="+", default=["float16"])
    s.add_argument("--contexts", type=int, nargs="+", default=list(CONTEXTS))
    s.add_argument("--chunk", type=int, default=0)
    r = sub.choices["reference"]
    r.add_argument("--model", default="dryrun2", choices=["dryrun2", "draft"])
    r.add_argument("--context", type=int, required=True)
    r.add_argument("--reps", type=int, default=2)
    sub.add_parser("report")
    a = ap.parse_args(argv)
    {"formula": cmd_formula, "measure": cmd_measure, "sweep": cmd_sweep, "reference": cmd_reference,
     "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
