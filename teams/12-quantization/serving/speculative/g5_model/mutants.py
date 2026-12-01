"""Plant one bug at a time in a copy of this folder and check that `test_g5_spec.py` fails on each.

    python mutants.py
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAMS = HERE.parents[3]

MUTANTS = [
    ("cached_lm.py", "positions = torch.arange(start, start + t, device=ids.device)",
     "positions = torch.arange(0, t, device=ids.device)", "RoPE from 0 on every call"),
    ("cached_lm.py", "mask = kpos[None, :] <= positions[:, None]", "mask = kpos[None, :] <= positions[:, None] + 1",
     "causal mask one key too far"),
    ("cached_lm.py", "mask = mask & ((positions[:, None] - kpos[None, :]) < a.window)",
     "mask = mask & ((positions[:, None] - kpos[None, :]) <= a.window)", "local window one key too wide"),
    ("cached_lm.py", "output = output + expert(flat)\n", "output = output\n", "sparse MoE drops the shared expert"),
    ("cached_lm.py", "choice = (scores + moe.router_bias.to(scores.dtype))", "choice = (scores",
     "sparse MoE ignores the router selection bias"),
    ("cached_lm.py", "return total\n", "return total * 2\n", "KV formula off by 2x"),
    ("spec_decode.py", "cache.crop(len(committed) - 1)", "cache.crop(min(cache.length, len(committed)))",
     "rejected drafts stay in the target cache"),
    ("spec_decode.py", "while m < k and drafts[m] == best[m]:", "while m < k and drafts[m] == best[min(m + 1, k)]:",
     "greedy check against the wrong position"),
    ("spec_decode.py", "residual = (p[i] - q).clamp_min(0)", "residual = p[i].clone()",
     "rejection resamples from p instead of max(0, p - q)"),
    ("spec_decode.py", "hidden = h[0, m]", "hidden = h[0, -1]", "head reads the hidden state of a rejected draft"),
    ("spec_decode.py", "self.cache.crop(min(self.cache.length, n_valid))", "pass",
     "draft model keeps rejected tokens in its cache"),
    ("draft_heads.py", "self.proj.weight[:, :w].copy_(torch.eye(w))", "pass", "head B does not start from h_t"),
]


def main():
    caught = 0
    for name, old, new, what in MUTANTS:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "g5_model"
            shutil.copytree(HERE, copy, ignore=shutil.ignore_patterns("results", "__pycache__", "figures"))
            source = (copy / name).read_text()
            if old not in source:
                sys.exit(f"mutant no longer applies: {name}: {old!r}")
            if name == "cached_lm.py" and "+ moe.router_bias" in old:
                new = new + ")"
            (copy / name).write_text(source.replace(old, new, 1))
            lm = copy / "cached_lm.py"
            lm.write_text(lm.read_text().replace("TEAMS = Path(__file__).resolve().parents[4]", f"TEAMS = Path({str(TEAMS)!r})"))
            r = subprocess.run([sys.executable, "-m", "pytest", str(copy / "test_g5_spec.py"), "-q", "-x",
                                "-p", "no:cacheprovider"], capture_output=True, text=True)
            failed = r.returncode == 1
            caught += failed
            print(f"{'caught' if failed else 'MISSED'}: {what} ({name})", flush=True)
    print(f"{caught} of {len(MUTANTS)} caught")
    sys.exit(0 if caught == len(MUTANTS) else 1)


if __name__ == "__main__":
    main()
