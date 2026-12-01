"""The same G5 target and draft as GGUF files in llama.cpp: speculative decoding in the runtime we release with.

    python gguf_spec.py export --checkpoint target.pt --name target --work DIR --llama-src SRC --convert-python PY
    python gguf_spec.py run --bin SRC/build/bin --target T.gguf --draft D.gguf --ks 1 2 3 4 6 --out results/gguf_<tag>.json
    python gguf_spec.py report results/gguf_<tag>.json

`export`: a checkpoint from `train.py` -> G12's `scripts/export_hf.py --keep-biases` (the KAS V2 head's unigram
bias and the router selection bias kept, test A1 on 8 prompts) -> llama.cpp's converter with the pre-tokenizer
forced to `granite-embed-multi-97m` (as `quantize_eval.py` does) -> one GGUF per `--outtype`. The biases need
llama.cpp b11669 with `llama_cpp_bias/granite-bias.patch`: stock llama.cpp, Ollama and vLLM cannot load the files.

`run`: one `llama-server` per mode (target alone, then the draft model at each k: `-md --spec-type draft-simple
--spec-draft-n-max k`), greedy, one request at a time, prompts sent as token ids (the first tokens of validation
documents, the prompts `bench.py accept` uses), a fixed number of new tokens (`ignore_eos`). It records the
server's own timings per prompt (`predicted_per_second`, draft tokens proposed and accepted) and the sha256 of the
returned token ids, so each mode is compared with the target alone token for token. Modes are run in a rotated
order over rounds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cached_lm import TEAMS, TOKENIZER, canonical_codec  # noqa: E402

G12 = TEAMS / "12-quantization"
PRE_TOKENIZER = "granite-embed-multi-97m"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cmd_export(a):
    import torch

    work = Path(a.work).expanduser()
    blob = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    run = work / f"{a.name}_run"
    hf = work / f"{a.name}_hf"
    run.mkdir(parents=True, exist_ok=True)
    torch.save({"model": canonical_codec(blob["state_dict"])}, run / "checkpoint.pt")
    (run / "manifest.json").write_text(json.dumps({"config": {"model": blob["spec"]}}, indent=1))
    subprocess.run([a.convert_python, str(G12 / "scripts" / "export_hf.py"), "--checkpoint", str(run), "--out", str(hf),
                    "--tokenizer", str(TOKENIZER), "--keep-biases", "--dtype", "fp32", "--verify", "8"], check=True)
    sys.path.insert(0, str(G12 / "tokenizer"))
    import gguf_roundtrip

    out = {}
    for outtype in a.outtypes:
        gguf = work / f"{a.name}-{outtype}.gguf"
        gguf_roundtrip.convert(Path(a.llama_src), hf, PRE_TOKENIZER, gguf, outtype, a.convert_python)
        out[outtype] = {"file": gguf.name, "bytes": gguf.stat().st_size, "sha256": sha256(gguf)}
        print(gguf, out[outtype]["bytes"], flush=True)
    report = json.loads((hf / "export_report.json").read_text())
    (work / f"{a.name}-export.json").write_text(json.dumps({"checkpoint_sha256": sha256(a.checkpoint), "gguf": out,
                                                             "export_report": report}, indent=1))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port, path, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{path}: HTTP {error.code}: {error.read().decode()[:500]}") from None


def wait_ready(port, proc, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited during load")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("llama-server did not become ready")


def prompts_from_val(data, n, length):
    sys.path.insert(0, str(HERE))
    from bench import prompts_from_val as pv

    return pv(data, n, length)


def cmd_run(a):
    prompts = prompts_from_val(a.data, a.prompts, a.prompt_len)
    modes = {"alone": (0, None)}
    for k in a.ks:
        modes[f"draft k={k}"] = (k, None)
        modes.update({f"draft k={k} synthetic {alpha:g}": (k, alpha) for alpha in a.synth_alphas})
    modes = list(modes.items())
    version = subprocess.run([str(Path(a.bin) / "llama-server"), "--version"], capture_output=True, text=True).stderr
    res = {"llama_cpp": version.strip().splitlines()[0] if version.strip() else "", "patch": "llama_cpp_bias/granite-bias.patch",
           "ngl": a.ngl, "ctx": a.ctx, "n_predict": a.n_predict, "prompt_len": a.prompt_len, "prompts": len(prompts),
           "rounds": a.rounds, "files": {"target": {"file": Path(a.target).name, "bytes": Path(a.target).stat().st_size,
                                                     "sha256": sha256(a.target)},
                                          "draft": {"file": Path(a.draft).name, "bytes": Path(a.draft).stat().st_size,
                                                    "sha256": sha256(a.draft)}},
           "runs": []}
    logs = Path(tempfile.mkdtemp(prefix="gguf_spec_"))
    for r in range(a.rounds):
        order = modes[r % len(modes):] + modes[: r % len(modes)]
        for mode, (k, alpha) in order:
            port = free_port()
            cmd = [str(Path(a.bin) / "llama-server"), "-m", a.target, "--port", str(port), "-ngl", str(a.ngl),
                   "-c", str(a.ctx), "-np", "1", "--no-webui", "--temp", "0", "--seed", "0", "-fa", "on",
                   "--no-warmup", "-t", str(a.threads)]
            if k:
                cmd += ["-md", a.draft, "-ngld", str(a.ngl), "--spec-type", "draft-simple", "--spec-draft-n-max", str(k),
                        "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"]
            if alpha is not None:
                cmd += ["--spec-synth-rates", ",".join(f"{alpha ** (i + 1):.6f}" for i in range(k))]
            log = open(logs / f"{mode.replace(' ', '_')}_{r}.log", "w")
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                wait_ready(port, proc)
                post(port, "/completion", {"prompt": prompts[0], "n_predict": 8, "temperature": 0,
                                           "cache_prompt": False, "ignore_eos": True})
                for i, p in enumerate(prompts):
                    t0 = time.time()
                    out = post(port, "/completion", {"prompt": p, "n_predict": a.n_predict, "temperature": 0,
                                                     "seed": 1000 * r + i + 1,  # synthetic accept/reject draws
                                                     "cache_prompt": False, "ignore_eos": True,
                                                     "return_tokens": True})
                    wall = time.time() - t0
                    tm = out.get("timings", {})
                    tokens = out.get("tokens") or []
                    res["runs"].append({"mode": mode, "k": k, "synthetic": alpha, "round": r, "prompt": i, "wall_s": wall,
                                        "predicted_n": tm.get("predicted_n"), "predicted_per_second": tm.get("predicted_per_second"),
                                        "prompt_per_second": tm.get("prompt_per_second"),
                                        "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
                                        "n_tokens": len(tokens),
                                        "digest": hashlib.sha256(np.asarray(tokens, dtype=np.int64).tobytes()).hexdigest()[:16]})
                print(mode, r, flush=True)
            finally:
                proc.terminate()
                proc.wait(timeout=30)
                log.close()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("server logs in", logs)


def summarize(rows):
    secs = sum(r["predicted_n"] / r["predicted_per_second"] for r in rows)
    toks = sum(r["predicted_n"] for r in rows)
    dn = sum(r["draft_n"] or 0 for r in rows)
    da = sum(r["draft_n_accepted"] or 0 for r in rows)
    rounds = toks - da  # each target step commits its accepted drafts plus one token of its own
    return {"tok_s": toks / secs, "acceptance": da / dn if dn else None,
            "wall_tok_s": sum(r["n_tokens"] for r in rows) / sum(r["wall_s"] for r in rows),
            "tokens_per_round": toks / rounds, "round_ms": 1000 * secs / rounds}


def expected_tokens(alpha, k):
    return float(k + 1) if alpha >= 1 else (1 - alpha ** (k + 1)) / (1 - alpha)


def break_even(cost, k):
    """Per-token acceptance at which k drafts per round, costing `cost` plain steps, match plain decoding."""
    if cost <= 1:
        return 0.0
    if cost >= k + 1:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expected_tokens(mid, k) < cost else (lo, mid)
    return (lo + hi) / 2


def cmd_report(a):
    for path in a.paths:
        res = json.loads(Path(path).read_text())
        f = res["files"]
        print(f"\n### llama.cpp: {Path(path).name} ({res['llama_cpp']}, with {res['patch']}; -ngl {res['ngl']}, "
              f"{res['prompts']} prompts x {res['rounds']} rounds, {res['prompt_len']}-token prompts, "
              f"{res['n_predict']} new tokens)\n")
        print(f"Target `{f['target']['file']}` ({f['target']['bytes'] / 2**20:.0f} MiB), draft `{f['draft']['file']}` "
              f"({f['draft']['bytes'] / 2**20:.0f} MiB).\n")
        base = {(r["round"], r["prompt"]): r["digest"] for r in res["runs"] if r["mode"] == "alone"}
        alone = summarize([r for r in res["runs"] if r["mode"] == "alone"])
        print("| mode | tokens/s (server) | speed-up | with prompt time | acceptance | tokens per target step "
              "| one round, ms (x one plain token) | break-even acceptance | same tokens as alone |")
        print("|:--|--:|--:|--:|--:|--:|--:|--:|--:|")
        for mode in dict.fromkeys(r["mode"] for r in res["runs"]):
            rows = [r for r in res["runs"] if r["mode"] == mode]
            s = summarize(rows)
            k = rows[0].get("k", 0)
            cost = s["round_ms"] * alone["tok_s"] / 1000
            even = break_even(cost, k) if k else None
            same = ("n/a (synthetic)" if rows[0].get("synthetic") is not None
                    else f"{sum(base.get((r['round'], r['prompt'])) == r['digest'] for r in rows)}/{len(rows)}")
            print(f"| {mode} | {s['tok_s']:.1f} | {s['tok_s'] / alone['tok_s']:.2f}x | "
                  f"{s['wall_tok_s'] / alone['wall_tok_s']:.2f}x | "
                  + ("" if s["acceptance"] is None else f"{s['acceptance']:.1%}")
                  + f" | {s['tokens_per_round']:.2f} | {s['round_ms']:.2f} ({cost:.2f}) | "
                  + ("" if not k else "never" if even is None else f"{even:.0%}") + f" | {same} |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--name", required=True)
    e.add_argument("--work", default="~/.cache/era-g12-spec/gguf")
    e.add_argument("--llama-src", required=True, help="llama.cpp b11669 checkout with granite-bias.patch applied")
    e.add_argument("--convert-python", default=sys.executable,
                   help="python with torch, transformers 4.x and llama.cpp's convert requirements (quantize_eval's venv)")
    e.add_argument("--outtypes", nargs="+", default=["f16", "q8_0"])
    r = sub.add_parser("run")
    r.add_argument("--bin", required=True)
    r.add_argument("--target", required=True)
    r.add_argument("--draft", required=True)
    r.add_argument("--data", default="~/.cache/era-g12-spec/data")
    r.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4, 6])
    r.add_argument("--synth-alphas", type=float, nargs="*", default=[],
                   help="also run each k with llama.cpp's synthetic acceptance (--spec-synth-rates a, a^2, ...): "
                        "real draft and verify compute, drafts accepted at random with per-token probability a")
    r.add_argument("--prompts", type=int, default=20)
    r.add_argument("--prompt-len", type=int, default=64)
    r.add_argument("--n-predict", type=int, default=128)
    r.add_argument("--rounds", type=int, default=2)
    r.add_argument("--ctx", type=int, default=2048)
    r.add_argument("--ngl", type=int, default=99)
    r.add_argument("--threads", type=int, default=6)
    r.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("paths", nargs="+")
    a = ap.parse_args(argv)
    {"export": cmd_export, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
