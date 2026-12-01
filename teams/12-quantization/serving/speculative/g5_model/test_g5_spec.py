"""CPU tests: the KV-cache adapter against G5's own forward, speculative decoding against plain decoding.

    python -m pytest teams/12-quantization/serving/speculative/g5_model/test_g5_spec.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import break_even, speedup_model  # noqa: E402
from cached_lm import (CachedLM, arm_spec, build_model, canonical_codec, kv_bytes_per_token, load_checkpoint,  # noqa: E402
                       to_device, token_table)
from draft_heads import HeadA, HeadB, load_head, make_head  # noqa: E402
from gguf_spec import break_even as gguf_break_even, summarize as gguf_summarize  # noqa: E402
from spec_decode import DraftHead, DraftModel, Oracle, generate, verify  # noqa: E402

V = 61


def small_table(vocab=V, seed=7):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (vocab, 4), dtype=np.uint8), rng.integers(1, 5, vocab).astype(np.int16)


def dense_spec(**extra):
    spec = arm_spec(vocab_size=V, n_layer=2, n_embd=32, n_head=4, n_kv_head=2, head_mode=None, block_size=64,
                    moe=dict(num_experts=4, ffn_hidden=48, bias_gamma=0.001))
    spec.update(extra)
    return spec


def with_router_bias(model, seed=3):
    g = torch.Generator().manual_seed(seed)
    for block in model.blocks:
        block.moe.router_bias.copy_(torch.randn(block.moe.router_bias.shape, generator=g) * 0.3)
    return model


@pytest.fixture(scope="module")
def dense():
    return with_router_bias(build_model(dense_spec(), *small_table()))


@pytest.fixture(scope="module")
def fancy():
    """Local window + sink on layer 0, attention gate on both layers."""
    spec = dense_spec(attn_pattern=["L", "G"], attn_window=5, attn_sink=True, attn_gate=True,
                      attn_gate_input="residual", attn_gate_bias=True, attn_gate_init="linear_default")
    model = with_router_bias(build_model(spec, *small_table(), seed=5))
    with torch.no_grad():
        model.blocks[0].attn.sink.copy_(torch.linspace(-1, 1, 4))
    return model


@pytest.fixture(scope="module")
def kas():
    rows, lengths = token_table()
    spec = arm_spec(n_layer=2, n_embd=64, n_head=4, n_kv_head=2, moe=dict(num_experts=4, ffn_hidden=96))
    return with_router_bias(build_model(spec, rows, lengths))


def reference(model, ids):
    return model(ids, torch.ones_like(ids, dtype=torch.bool))


def pieces(lm, ids, sizes):
    cache = lm.new_cache(ids.shape[1] + 4)
    out, s = [], 0
    for n in sizes:
        out.append(lm.forward(ids[:, s : s + n], cache)[0])
        s += n
    return torch.cat(out, 1), cache


@pytest.mark.parametrize("name", ["dense", "fancy", "kas"])
@pytest.mark.parametrize("attn", ["eager", "sdpa"])
@pytest.mark.parametrize("moe", ["dense", "sparse"])
def test_cached_matches_g5_forward(name, attn, moe, request):
    model = request.getfixturevalue(name)
    vocab = model.spec["vocab_size"]
    ids = torch.randint(0, vocab, (1, 23), generator=torch.Generator().manual_seed(1))
    got, cache = pieces(CachedLM(model, attn, moe), ids, [7, 1, 9, 6])
    assert cache.length == 23
    torch.testing.assert_close(got, reference(model, ids), rtol=1e-4, atol=2e-5)


def test_chunked_prefill_and_hidden(dense):
    ids = torch.randint(0, V, (1, 30), generator=torch.Generator().manual_seed(2))
    lm = CachedLM(dense)
    logits, h = lm.prefill(ids, lm.new_cache(32), chunk=4, logits="last", hidden=True)
    torch.testing.assert_close(logits[:, -1], reference(dense, ids)[:, -1], rtol=1e-4, atol=2e-5)
    torch.testing.assert_close(h[:, -1], dense.hidden(ids, torch.ones_like(ids, dtype=torch.bool))[:, -1],
                               rtol=1e-4, atol=2e-5)


def test_crop_then_feed_other_tokens(fancy):
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(0, V, (1, 16), generator=g)
    other = ids.clone()
    other[:, 10:] = torch.randint(0, V, (1, 6), generator=g)
    lm = CachedLM(fancy)
    cache = lm.new_cache(20)
    lm.forward(ids, cache, logits=None)
    cache.crop(10)
    got, _ = lm.forward(other[:, 10:], cache)
    torch.testing.assert_close(got, reference(fancy, other)[:, 10:], rtol=1e-4, atol=2e-5)
    with pytest.raises(ValueError):
        cache.crop(17)


def test_cache_overflow_is_an_error(dense):
    lm = CachedLM(dense)
    with pytest.raises(ValueError):
        lm.forward(torch.zeros(1, 5, dtype=torch.long), lm.new_cache(4))


def test_expert_counts(dense):
    lm = CachedLM(dense, moe="sparse")
    lm.count_experts()
    cache = lm.new_cache(40)
    lm.forward(torch.randint(0, V, (1, 1)), cache)
    lm.forward(torch.randint(0, V, (1, 20)), cache)
    one, many = lm.expert_counts
    assert one == [2, 2]
    assert all(2 <= c <= 4 for c in many)


def test_kv_bytes_formula(dense, fancy):
    lm = CachedLM(dense)
    assert lm.new_cache(100).bytes_per_token() == kv_bytes_per_token(dense.spec, 4)
    assert lm.new_cache(100, dtype=torch.float16).bytes_per_token() == kv_bytes_per_token(dense.spec, 2)
    per_layer = 2 * 2 * 8 * 2
    assert kv_bytes_per_token(fancy.spec, 2, context=50) == per_layer * (1 + 5 / 50)
    dryrun2 = arm_spec()
    assert kv_bytes_per_token(dryrun2, 2) * 1024 == 4 * 2**20  # #910: 4.000 MiB per 1k tokens at f16


def plain(model, prompt, n):
    return generate(CachedLM(model), prompt, n)


@pytest.mark.parametrize("k", [1, 4])
@pytest.mark.parametrize("p_right", [1.0, 0.0, 0.5])
def test_greedy_speculative_equals_plain(dense, k, p_right):
    prompt = [5, 9, 1, 33]
    long, _ = plain(dense, prompt, 40)
    want = long[:30]
    got, stats = generate(CachedLM(dense), prompt, 30, Oracle(prompt + long, k, p_right, V, seed=k))
    assert got == want
    if p_right == 1.0:
        assert stats.acceptance == 1.0 and stats.tokens_per_round == k + 1
    if p_right == 0.0:
        assert stats.accepted == 0 and stats.rounds == 29


def test_draft_model_and_heads_equal_plain(dense, fancy):
    prompt = [3, 4, 5, 6, 7, 8]
    want, base = plain(dense, prompt, 25)
    assert base.rounds == 24 and base.tokens_per_round == 1
    got, stats = generate(CachedLM(dense), prompt, 25, DraftModel(CachedLM(fancy), k=3))
    assert got == want and stats.proposed > 0
    for kind in ("A", "Bh", "B"):
        head = make_head(kind, dense)
        torch.manual_seed(0)
        for p in head.parameters():
            p.data.normal_(0, 0.2)
        got, stats = generate(CachedLM(dense), prompt, 25, DraftHead(head.eval()))
        assert got == want, kind


def test_head_reads_the_hidden_state_before_the_pending_token(dense):
    """A wrong hidden state keeps the output right (verification) but lowers acceptance; check it directly."""
    seen = []

    class Spy(DraftHead):
        def propose(self, committed, hidden, temperature, generator, stats):
            seen.append((list(committed), hidden.clone()))
            return super().propose(committed, hidden, temperature, generator, stats)

    head = make_head("B", dense)
    for p in head.parameters():
        p.data.normal_(0, 0.2, generator=torch.Generator().manual_seed(0))
    generate(CachedLM(dense), [3, 4, 5, 6], 20, Spy(head.eval()))
    assert len(seen) > 5
    for committed, hidden in seen:
        ids = torch.tensor([committed[:-1]])
        want = dense.hidden(ids, torch.ones_like(ids, dtype=torch.bool))[0, -1]
        torch.testing.assert_close(hidden, want, rtol=1e-4, atol=2e-5)


def test_identical_draft_is_always_accepted(dense):
    prompt = [1, 2, 3]
    got, stats = generate(CachedLM(dense), prompt, 20, DraftModel(CachedLM(dense), k=4))
    assert stats.acceptance == 1.0
    _, sampled = generate(CachedLM(dense), prompt, 20, DraftModel(CachedLM(dense), k=4), temperature=1.0, seed=3)
    assert sampled.acceptance > 0.95


def test_eos_stops_generation(dense):
    prompt = [5, 9, 1, 33]
    long, _ = plain(dense, prompt, 30)
    eos = long[6]
    got, _ = generate(CachedLM(dense), prompt, 30, Oracle(prompt + long, 4, 1.0, V), eos=eos)
    assert got == long[: long.index(eos) + 1]


@pytest.mark.parametrize("greedy_draft", [False, True])
def test_speculative_sampling_keeps_target_distribution(greedy_draft):
    g = torch.Generator().manual_seed(11)
    logits = torch.randn(2, 6, generator=g) * 1.5
    q = torch.softmax(torch.randn(6, generator=g, dtype=torch.float64), -1)
    want = torch.softmax(logits[0].double(), -1)
    counts = torch.zeros(6, dtype=torch.float64)
    n = 40000
    for _ in range(n):
        d = int(q.argmax()) if greedy_draft else int(torch.multinomial(q, 1, generator=g))
        m, token = verify(logits, [d], [None if greedy_draft else q], 1.0, g)
        counts[d if m == 1 else token] += 1
    assert 0.5 * (counts / n - want).abs().sum() < 0.015


def test_head_b_starts_as_the_models_next_token_guess():
    model = build_model(dense_spec(), *small_table(), seed=9)
    ids = torch.randint(0, V, (1, 12), generator=torch.Generator().manual_seed(4))
    h = model.hidden(ids, torch.ones_like(ids, dtype=torch.bool))
    head = HeadB(model).eval()
    torch.testing.assert_close(head(h, ids).argmax(-1), model.head(h).argmax(-1))


@pytest.mark.parametrize("name", ["dense", "kas"])
def test_head_a_starts_from_the_models_head_matrix(name, request):
    model = request.getfixturevalue(name)
    h = torch.randn(1, 5, model.spec["n_embd"], generator=torch.Generator().manual_seed(6))
    bias = model.head(torch.zeros(1, model.spec["n_embd"]))
    torch.testing.assert_close(HeadA(model)(h, None) + bias, model.head(h), rtol=1e-4, atol=1e-4)


def test_head_a_from_mtp_checkpoint():
    model = build_model(dense_spec(mtp=True, mtp_weight=1.0), *small_table(), seed=2)
    h = torch.randn(1, 3, 32)
    torch.testing.assert_close(HeadA.from_model(model)(h, None), model.mtp_head(h))
    with pytest.raises(ValueError):
        HeadA.from_model(build_model(dense_spec(), *small_table()))


def test_checkpoints_round_trip(tmp_path, dense):
    torch.save({"spec": dense.spec, "state_dict": dense.state_dict()}, tmp_path / "m.pt")
    loaded, _ = load_checkpoint(tmp_path / "m.pt", *small_table())
    ids = torch.randint(0, V, (1, 9))
    torch.testing.assert_close(reference(loaded, ids), reference(dense, ids))
    head = make_head("B", dense)
    torch.save({"kind": "B", "state_dict": head.state_dict()}, tmp_path / "h.pt")
    again, _ = load_head(tmp_path / "h.pt", dense)
    assert again.kind == "B" and set(again.state_dict()) == set(head.state_dict())


def test_canonical_codec_restores_float64_and_refuses_another_codec(kas):
    state = {k: (v.float() if k.startswith("codec.") else v) for k, v in kas.state_dict().items()}
    fixed = canonical_codec(state)
    assert fixed["codec.Phi"].dtype == torch.float64
    assert torch.equal(fixed["codec.Phi"], kas.state_dict()["codec.Phi"])
    state["codec.G"] = state["codec.G"] * 1.001
    with pytest.raises(ValueError):
        canonical_codec(state)


def test_speedup_model_and_break_even():
    row = {"verify_ms": {"1": 10.0, "2": 12.0, "4": 15.0}, "draft_token_ms": 2.0, "head_A_ms": 1.0, "head_B_ms": 3.0}
    # draft k=3, alpha 0.5: (1 - 0.5^4) / 0.5 = 1.875 tokens per round; round = 3 * 2 + 15 = 21 ms = 2.1 steps
    assert speedup_model(row, 3, 0.5) == pytest.approx(1.875 / 2.1)
    # head B: (1 + alpha) / ((12 + 3) / 10); break-even at alpha = 0.5
    assert speedup_model(row, 1, 0.5, "B") == pytest.approx(1.0)
    assert break_even(row, 1, "B") == pytest.approx(0.5, abs=1e-9)
    assert break_even({**row, "head_B_ms": 9.0}, 1, "B") is None  # (1 + 1) / 2.1 < 1 even if always right


def test_gguf_summary_counts_server_time():
    rows = [{"predicted_n": 100, "predicted_per_second": 50.0, "draft_n": 40, "draft_n_accepted": 30, "n_tokens": 100,
             "wall_s": 2.5},
            {"predicted_n": 100, "predicted_per_second": 25.0, "draft_n": 60, "draft_n_accepted": 30, "n_tokens": 100,
             "wall_s": 4.5}]
    s = gguf_summarize(rows)
    assert s["tok_s"] == pytest.approx(200 / 6) and s["acceptance"] == pytest.approx(0.6)
    assert s["wall_tok_s"] == pytest.approx(200 / 7)
    assert s["tokens_per_round"] == pytest.approx(200 / 140) and s["round_ms"] == pytest.approx(6000 / 140)
    # k=3 at a round cost of 1.875 plain steps breaks even at alpha = 0.5: 1 + 0.5 + 0.25 + 0.125 = 1.875
    assert gguf_break_even(1.875, 3) == pytest.approx(0.5, abs=1e-9)
    assert gguf_break_even(4.0, 3) is None and gguf_break_even(0.9, 3) == 0.0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_copy_gives_the_cpu_logits(kas):
    import copy

    ids = torch.randint(0, 131072, (1, 9), generator=torch.Generator().manual_seed(5))
    want = reference(kas, ids)
    moved = to_device(copy.deepcopy(kas), "mps")
    got, _ = CachedLM(moved).forward(ids.to("mps"), CachedLM(moved).new_cache(9))
    torch.testing.assert_close(got.cpu(), want, rtol=1e-3, atol=1e-3)
