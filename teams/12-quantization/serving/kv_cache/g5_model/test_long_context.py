"""CPU tests for long_context.py: the formula, one small measurement, and that report reads both.

    python -m pytest teams/12-quantization/serving/kv_cache/g5_model/test_long_context.py -q
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import long_context as lc  # noqa: E402


def test_formula_rows(tmp_path):
    out = tmp_path / "formula.json"
    lc.main(["formula", "--out", str(out)])
    rows = {r["arm"]: r for r in json.loads(out.read_text())["rows"]}
    d2 = rows["dryrun2 (T2 shape)"]
    # #910 (llama.cpp b11669 on the same shape): 4.000 MiB per 1k at f16, 2.125 at q8_0, 1.125 at q4_0.
    assert d2["per_1k_mib"]["bf16 / f16"]["8192"] == 4.0
    assert d2["per_1k_mib"]["q8_0"]["32768"] == 2.125
    assert d2["per_1k_mib"]["q4_0"]["131072"] == 1.125
    assert d2["total_mib"]["bf16 / f16"]["131072"] == 512.0
    assert d2["reference_scores_mib_per_layer"]["131072"] == 8 * 131072**2 * 4 / 2**20
    mqa = rows["attn1_mqa"]
    assert mqa["per_1k_mib"]["bf16 / f16"]["8192"] == 2.0
    swa = rows["attn2_swa128_sink"]
    assert swa["per_1k_mib"]["bf16 / f16"]["131072"] < swa["per_1k_mib"]["bf16 / f16"]["8192"] < 4.0 / 3


def test_measure_matches_formula_and_report_reads_it(tmp_path, monkeypatch, capsys):
    res = tmp_path / "results"
    res.mkdir()
    lc.main(["formula", "--out", str(res / "formula.json")])
    lc.main(["measure", "--model", "draft", "--device", "cpu", "--context", "256", "--chunk", "64", "--decode", "4",
             "--out", str(res / "memory_test.json")])
    lc.main(["reference", "--model", "draft", "--device", "cpu", "--context", "128", "--reps", "1",
             "--out", str(res / "reference_test.json")])
    (row,) = json.loads((res / "memory_test.json").read_text())
    assert row["kv_bytes_per_token"] == row["kv_formula_bytes_per_token"] == 2 * 2 * 64 * 2 * 2
    assert row["kv_bytes"] == row["kv_bytes_per_token"] * (256 + 4 + 8)
    monkeypatch.setattr(lc, "HERE", tmp_path)
    capsys.readouterr()
    lc.main(["report"])
    text = capsys.readouterr().out
    assert "memory_test.json" in text and "| draft | eager | float16 | 0.25k | 1.000 | yes |" in text
    assert "reference_test.json" in text
