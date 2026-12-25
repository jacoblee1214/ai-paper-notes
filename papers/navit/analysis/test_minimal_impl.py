"""minimal_impl.py의 결정적 성질 테스트(순전파만, float64, 학습 없음).
실행: python3 -m pytest test_minimal_impl.py -q  (torch, pytest 필요)
"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from minimal_impl import (  # noqa: E402
    DTYPE, PAD_ID, Block, Example, PosEmb, TinyNaViT, beta_params, build_packed, drop_tokens,
    first_fit_decreasing, greedy_pack, implied_keep_fraction, kept_count, layer_flops, make_example,
    mean_tokens_uniform_side, native_grid, packing_attention_overhead, padding_fraction, patchify,
    resolution_dependent_mean, schedule_rate, unpack_pooled, vit_forward_plain,
)

P = 4
SIZES = [(8, 12), (16, 8), (12, 12), (4, 20), (8, 8), (20, 4)]  # 해상도와 종횡비가 모두 다름
ATOL = 1e-10


def images(sizes=SIZES, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(3, h, w, generator=g, dtype=DTYPE) for h, w in sizes]


def examples(sizes=SIZES, seed=0):
    return [make_example(im, P) for im in images(sizes, seed)]


def model(seed=1, **kw):
    torch.manual_seed(seed)
    return TinyNaViT(din=3 * P * P, **kw)


CONFIGS = [
    dict(pos="abs_fact", pool="map", qk_norm=True),
    dict(pos="abs_fact", pool="mean", qk_norm=False),
    dict(pos="frac_fact", pool="map", qk_norm=True, frac_mode="corner"),
    dict(pos="frac_fact", pool="map", qk_norm=True, frac_mode="center"),
    dict(pos="learned2d", pool="mean", qk_norm=True),
]
CFG_IDS = ["abs-map", "abs-mean-noqk", "frac-corner", "frac-center", "learned2d-mean"]


def pack_all(exs, seq_len, num_seqs, e_max=None):
    assign, left = greedy_pack([e.n for e in exs], seq_len, num_seqs, e_max)
    return assign, left, build_packed(exs, assign, seq_len)


# ---------------------------------------------------------------------------
# 패치화, 격자
# ---------------------------------------------------------------------------

def test_patchify_roundtrip_and_order():
    img = images([(8, 12)])[0]
    pt, ys, xs, (gh, gw) = patchify(img, P)
    assert (gh, gw) == (2, 3) and pt.shape == (6, 3 * P * P)
    assert ys.tolist() == [0, 0, 0, 1, 1, 1] and xs.tolist() == [0, 1, 2, 0, 1, 2]
    back = torch.zeros_like(img)
    for t in range(pt.shape[0]):
        back[:, ys[t] * P:(ys[t] + 1) * P, xs[t] * P:(xs[t] + 1) * P] = pt[t].view(3, P, P)
    assert torch.equal(back, img)


@pytest.mark.parametrize("h,w", [(100, 100), (60, 240), (300, 90), (37, 211)])
def test_native_grid_rounds_each_side_to_nearest_patch(h, w):
    side, p = 128, 16
    gh, gw = native_grid(h, w, side, p)
    s = side / math.sqrt(h * w)  # 넓이 side^2, 종횡비 유지 배율
    assert abs(gh * p - h * s) <= p / 2 and abs(gw * p - w * s) <= p / 2
    assert gh >= 1 and gw >= 1


def test_native_grid_examples():
    assert native_grid(224, 224, 224, 16) == (14, 14)
    assert native_grid(448, 224, 224, 16) == (20, 10)  # 224*sqrt(2)/16 = 19.8 -> 20, 224/sqrt(2)/16 = 9.9 -> 10
    assert native_grid(10, 1000, 64, 16) == (1, 40)  # 높이 0.4패치는 최소 1로 올림


# ---------------------------------------------------------------------------
# 패킹
# ---------------------------------------------------------------------------

def test_greedy_pack_is_first_fit_and_respects_capacity():
    lengths = [30, 50, 40, 20, 60, 10, 90, 25]
    assign, left = greedy_pack(lengths, 100, 3)
    free = [100, 100, 100]
    expected = [[], [], []]
    exp_left = []
    for i, n in enumerate(lengths):  # 독립 구현: 남은 공간이 처음으로 충분한 시퀀스
        s = next((s for s in range(3) if free[s] >= n), None)
        if s is None:
            exp_left.append(i)
        else:
            expected[s].append(i)
            free[s] -= n
    assert assign == expected and left == exp_left
    assert all(sum(lengths[i] for i in s) <= 100 for s in assign)
    assert sorted(i for s in assign for i in s) + left != [] and \
        sorted([i for s in assign for i in s] + left) == list(range(len(lengths)))


def test_greedy_pack_leftover_only_when_nothing_fits():
    lengths = [60, 60, 60, 50]
    assign, left = greedy_pack(lengths, 100, 2)
    assert left == [2, 3]  # 시퀀스 둘이 각각 60으로 차서 40 남고 60, 50이 안 들어감
    assert all(100 - sum(lengths[i] for i in s) < 50 for s in assign)


def test_e_max_cap_moves_examples_to_leftover():
    assign, left = greedy_pack([10, 10, 10, 10], 100, 1, e_max=3)
    assert assign == [[0, 1, 2]] and left == [3]


def test_padding_fraction_arithmetic():
    lengths = [100, 100, 56]
    assign, left = greedy_pack(lengths, 256, 1)
    assert left == [] and padding_fraction(assign, lengths, 256) == 0.0
    assign, _ = greedy_pack([100, 100], 256, 1)
    assert padding_fraction(assign, [100, 100], 256) == pytest.approx(56 / 256)


def test_first_fit_decreasing_never_pads_more_on_fixed_list():
    # 결정적 목록: 한 변 8..16 패치의 정사각 이미지 토큰 수를 섞은 순서로 둔다
    lengths = [((8 + (i * 7) % 9) ** 2) for i in range(40)]
    seq_len, nseq = 256, 40
    a1, l1 = greedy_pack(lengths, seq_len, nseq)
    a2, l2 = first_fit_decreasing(lengths, seq_len, nseq)
    assert l1 == [] and l2 == []
    assert padding_fraction(a2, lengths, seq_len) <= padding_fraction(a1, lengths, seq_len)


def test_build_packed_layout_and_roundtrip():
    exs = examples()
    assign, left, pk = pack_all(exs, 120, 3)
    assert left == []
    for s, idxs in enumerate(assign):
        pos = 0
        for slot, i in enumerate(idxs):
            n = exs[i].n
            assert (pk.example_id[s, pos:pos + n] == slot).all()
            assert torch.equal(pk.patches[s, pos:pos + n], exs[i].patches)
            assert torch.equal(pk.y[s, pos:pos + n], exs[i].y) and torch.equal(pk.x[s, pos:pos + n], exs[i].x)
            pos += n
        assert (pk.example_id[s, pos:] == PAD_ID).all()
    assert pk.num_examples == [len(a) for a in assign]


def test_block_diagonal_mask_structure():
    exs = examples()
    _, _, pk = pack_all(exs, 120, 3)
    m = TinyNaViT.block_diag_mask(pk.example_id)
    assert m.shape == (3, 120, 120) and (m == m.transpose(1, 2)).all()
    eid = pk.example_id
    for s in range(3):
        real = eid[s] != PAD_ID
        assert not m[s][real][:, ~real].any()  # 실제 토큰은 패딩을 보지 못함
        for slot in range(pk.num_examples[s]):
            idx = (eid[s] == slot).nonzero().flatten()
            sub = m[s][idx][:, idx]
            assert sub.all()  # 같은 예제끼리는 전부 허용
            others = m[s][idx][:, (eid[s] != slot)]
            assert not others.any()
    assert m.diagonal(dim1=1, dim2=2).all()  # 모든 행이 자기 자신을 봄: softmax 행이 비지 않음


# ---------------------------------------------------------------------------
# 핵심 항등식: 묶은 순전파 = 이미지별 개별 순전파
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cfg", CONFIGS, ids=CFG_IDS)
@pytest.mark.parametrize("layout", [(120, 3), (400, 1), (60, 6)], ids=["3seq-pad", "1seq-long", "6seq-short"])
def test_packed_equals_per_image(cfg, layout):
    seq_len, nseq = layout
    exs = examples()
    m = model(**cfg)
    assign, left, pk = pack_all(exs, seq_len, nseq)
    assert left == []
    pooled, valid = m.forward_packed(pk)
    got = unpack_pooled(pooled, valid, assign, len(exs))
    ref = torch.stack([vit_forward_plain(m, e) for e in exs])
    assert torch.allclose(got, ref, atol=ATOL, rtol=0), (got - ref).abs().max()


def test_negative_control_without_mask_differs():
    exs = examples()
    m = model()
    assign, _, pk = pack_all(exs, 400, 1)
    ref = torch.stack([vit_forward_plain(m, e) for e in exs])
    pooled, valid = m.forward_packed(pk, use_mask=False)
    got = unpack_pooled(pooled, valid, assign, len(exs))
    assert (got - ref).abs().max() > 1e-3  # 마스크가 없으면 서로 섞인다(그래서 위 항등식이 자명하지 않다)


def test_negative_control_unmasked_pooling_only():
    exs = examples()
    m = model()
    assign, _, pk = pack_all(exs, 400, 1)
    ref = torch.stack([vit_forward_plain(m, e) for e in exs])
    h = m.tokens(pk.patches, pk.y, pk.x, pk.gh, pk.gw)
    allowed = m.block_diag_mask(pk.example_id)
    for blk in m.blocks:
        h = blk(h, allowed)
    h = m.ln_f(h)
    pooled, valid = m.pool_packed(h, pk.example_id, 6, use_mask=False)
    got = unpack_pooled(pooled, valid, assign, len(exs))
    assert (got - ref).abs().max() > 1e-3
    pooled, valid = m.pool_packed(h, pk.example_id, 6, use_mask=True)
    got = unpack_pooled(pooled, valid, assign, len(exs))
    assert torch.allclose(got, ref, atol=ATOL, rtol=0)


def test_batch_independence_across_sequences():
    exs = examples()
    m = model()
    assign, _, pk = pack_all(exs, 120, 3)
    pooled, valid = m.forward_packed(pk)
    for s in range(3):  # 시퀀스 하나만 따로 돌려도 같은 값
        one = build_packed(exs, [assign[s]], 120)
        p1, _ = m.forward_packed(one, e_max=pooled.shape[1])
        assert torch.allclose(p1[0], pooled[s], atol=ATOL, rtol=0)


# ---------------------------------------------------------------------------
# 격리: 다른 예제와 패딩이 결과에 영향을 주지 않는다
# ---------------------------------------------------------------------------

def test_gradient_isolation_between_examples_and_padding():
    exs = examples()
    m = model()
    assign, _, pk = pack_all(exs, 120, 3)
    pk.patches.requires_grad_(True)
    pooled, valid = m.forward_packed(pk)
    s, slot = 0, 0
    pooled[s, slot].sum().backward()  # 한 예제의 풀링 출력에 대한 입력 기울기 값 하나(가중치 갱신 없음)
    g = pk.patches.grad
    eid = pk.example_id
    own = (torch.arange(pk.patches.shape[0]).view(-1, 1) == s) & (eid == slot)
    assert g[own].abs().sum() > 0
    assert g[~own].abs().max() == 0.0  # 다른 예제, 다른 시퀀스, 패딩 토큰으로는 정확히 0


def test_padding_content_is_irrelevant():
    exs = examples()
    m = model()
    _, _, pk = pack_all(exs, 120, 3)
    base, _ = m.forward_packed(pk)
    pad = pk.example_id == PAD_ID
    assert pad.any()
    g = torch.Generator().manual_seed(7)
    pk.patches[pad] = 100 * torch.randn(int(pad.sum()), pk.patches.shape[-1], generator=g, dtype=DTYPE)
    pk.y[pad] = 3
    pk.x[pad] = 5
    again, _ = m.forward_packed(pk)
    assert torch.equal(base, again)


def test_example_order_in_sequence_is_irrelevant():
    exs = examples()
    m = model()
    perm = [4, 2, 5, 0, 3, 1]
    a1, _, pk1 = pack_all(exs, 400, 1)
    p1, v1 = m.forward_packed(pk1)
    exs2 = [exs[i] for i in perm]
    a2, _, pk2 = pack_all(exs2, 400, 1)
    p2, v2 = m.forward_packed(pk2)
    out1 = unpack_pooled(p1, v1, a1, 6)
    out2 = unpack_pooled(p2, v2, a2, 6)
    assert torch.allclose(out1[perm], out2, atol=ATOL, rtol=0)


@pytest.mark.parametrize("cfg", CONFIGS[:3], ids=CFG_IDS[:3])
def test_token_order_within_image_is_irrelevant(cfg):
    """위치 정보가 토큰 순서가 아니라 좌표에 있으므로 이미지 안 토큰을 섞어도 풀링 출력이 같다."""
    exs = examples()
    m = model(**cfg)
    ref = torch.stack([vit_forward_plain(m, e) for e in exs])
    g = torch.Generator().manual_seed(3)
    shuf = []
    for e in exs:
        pi = torch.randperm(e.n, generator=g)
        shuf.append(Example(e.patches[pi], e.y[pi], e.x[pi], e.gh, e.gw))
    got = torch.stack([vit_forward_plain(m, e) for e in shuf])
    assert torch.allclose(got, ref, atol=ATOL, rtol=0)


# ---------------------------------------------------------------------------
# 예제별 풀링
# ---------------------------------------------------------------------------

def test_pooling_attention_has_zero_mass_outside_own_example():
    exs = examples()
    m = model(pool="map")
    _, _, pk = pack_all(exs, 400, 1)
    _, valid, probs = m.forward_packed(pk, return_probs=True)  # (B, h, E, L)
    eid = pk.example_id[0]
    for slot in range(6):
        outside = probs[0, :, slot][:, eid != slot]
        inside = probs[0, :, slot][:, eid == slot]
        assert outside.max() == 0.0
        assert torch.allclose(inside.sum(-1), torch.ones(m.pool_attn.h, dtype=DTYPE), atol=1e-12)


def test_mean_pooling_is_per_example_mean_and_empty_slot_is_zero():
    exs = examples()
    m = model(pool="mean")
    assign, _, pk = pack_all(exs, 120, 3)
    h = torch.randn(3, 120, 32, generator=torch.Generator().manual_seed(2), dtype=DTYPE)
    pooled, valid = m.pool_packed(h, pk.example_id, e_max=4)
    for s, idxs in enumerate(assign):
        for slot in range(4):
            sel = pk.example_id[s] == slot
            if slot < len(idxs):
                assert valid[s, slot]
                assert torch.allclose(pooled[s, slot], h[s][sel].mean(0), atol=1e-12)
            else:
                assert not valid[s, slot] and (pooled[s, slot] == 0).all()


def test_padding_examples_slots_are_flagged_invalid():
    exs = examples()[:2]
    m = model()
    _, _, pk = pack_all(exs, 100, 1)
    pooled, valid = m.forward_packed(pk, e_max=5)  # E_max 5, 실제 2
    assert valid[0].tolist() == [True, True, False, False, False]
    assert (pooled[0, 2:] == 0).all()
    assert torch.isfinite(pooled).all()


# ---------------------------------------------------------------------------
# 위치 임베딩
# ---------------------------------------------------------------------------

def coords(gh, gw):
    ys = torch.arange(gh).repeat_interleave(gw)
    xs = torch.arange(gw).repeat(gh)
    return ys, xs, torch.full((gh * gw,), gh), torch.full((gh * gw,), gw)


def test_absolute_embedding_depends_only_on_coordinate_not_image_size():
    torch.manual_seed(0)
    pe = PosEmb(8, "abs_fact", max_len=16)
    a = pe(*coords(3, 4))
    b = pe(*coords(6, 9))
    # (y, x) = (2, 3)은 두 이미지에서 같은 임베딩
    assert torch.equal(a[2 * 4 + 3], b[2 * 9 + 3])


def test_fractional_corner_embedding_is_resolution_invariant_at_corners():
    torch.manual_seed(0)
    pe = PosEmb(8, "frac_fact", knots=8, frac_mode="corner")
    a = pe(*coords(3, 4))
    b = pe(*coords(9, 13))
    assert torch.allclose(a[0], b[0], atol=1e-14)                 # 좌상단 (r = 0, 0)
    assert torch.allclose(a[-1], b[-1], atol=1e-14)               # 우하단 (r = 1, 1)
    assert torch.allclose(a[3], b[12], atol=1e-14)                # 우상단 (0, 1)
    # 같은 분수 위치는 같은 값: 격자 5와 격자 9의 중앙(r = 0.5)
    c, d = pe(*coords(5, 5)), pe(*coords(9, 9))
    assert torch.allclose(c[2 * 5 + 2], d[4 * 9 + 4], atol=1e-14)


def test_fractional_center_embedding_is_one_function_of_r():
    torch.manual_seed(0)
    pe = PosEmb(8, "frac_fact", knots=8, frac_mode="center")
    for n in (3, 5, 7, 9):  # 홀수 격자의 가운데 패치는 모두 r = 0.5
        e = pe(*coords(n, n))
        mid = (n // 2) * n + n // 2
        if n == 3:
            ref = e[mid]
        assert torch.allclose(e[mid], ref, atol=1e-14)


def test_fractional_embedding_is_piecewise_linear_through_knots():
    torch.manual_seed(0)
    pe = PosEmb(4, "frac_fact", knots=5, frac_mode="corner")
    r = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=DTYPE)
    assert torch.allclose(pe.curve(pe.phi_y, r), pe.phi_y, atol=1e-14)  # 매듭에서 표 값
    mid = pe.curve(pe.phi_y, torch.tensor([0.125], dtype=DTYPE))[0]
    assert torch.allclose(mid, 0.5 * (pe.phi_y[0] + pe.phi_y[1]), atol=1e-14)


@pytest.mark.parametrize("kind", ["abs_fact", "frac_fact"])
def test_factorized_embedding_is_additively_separable_but_learned2d_is_not(kind):
    torch.manual_seed(0)
    pe = PosEmb(6, kind, max_len=16, knots=8)
    e = pe(*coords(4, 5)).view(4, 5, -1)
    sep = (e[1, 2] - e[0, 2]) - (e[1, 4] - e[0, 4])  # 열에 상관없이 행 차이가 같아야 함
    assert sep.abs().max() < 1e-12
    pl = PosEmb(6, "learned2d", max_len=16)
    t = pl(*coords(4, 5)).view(4, 5, -1)
    assert ((t[1, 2] - t[0, 2]) - (t[1, 4] - t[0, 4])).abs().max() > 1e-3


def test_position_parameter_counts():
    d, L, K = 16, 32, 8
    assert PosEmb(d, "abs_fact", max_len=L).num_params() == 2 * L * d
    assert PosEmb(d, "learned2d", max_len=L).num_params() == L * L * d
    assert PosEmb(d, "frac_fact", knots=K).num_params() == 2 * K * d  # 이미지 크기와 무관


def test_extrapolation_absolute_fails_fractional_works():
    torch.manual_seed(0)
    for kind in ("abs_fact", "learned2d"):
        pe = PosEmb(4, kind, max_len=16)
        with pytest.raises(IndexError):
            pe(*coords(17, 3))
    pe = PosEmb(4, "frac_fact", knots=8)
    assert torch.isfinite(pe(*coords(200, 3))).all()


def test_fractional_embedding_hides_aspect_ratio_only_via_token_count():
    """분수 좌표는 격자 크기를 지운다: 같은 패치와 같은 상대 위치면 해상도가 달라도 같은 토큰 표현.
    (논문 §2.1: 종횡비는 패치 수에만 암묵적으로 남는다.)"""
    torch.manual_seed(0)
    pe = PosEmb(4, "frac_fact", knots=8, frac_mode="corner")
    a = pe(*coords(2, 4))     # 2x4 격자의 네 모서리
    b = pe(*coords(4, 8))     # 4x8 격자의 네 모서리
    corners_a = a[[0, 3, 4, 7]]
    corners_b = b[[0, 7, 24, 31]]
    assert torch.allclose(corners_a, corners_b, atol=1e-14)


# ---------------------------------------------------------------------------
# 토큰 버리기
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rate", [0.0, 0.25, 0.5, 0.9])
def test_drop_tokens_count_subset_and_coordinates(rate):
    ex = examples()[0]
    g = torch.Generator().manual_seed(5)
    out = drop_tokens(ex, rate, g)
    assert out.n == kept_count(ex.n, rate) == max(1, int(ex.n * (1 - rate)))
    flat_orig = ex.y * ex.gw + ex.x
    flat_new = out.y * ex.gw + out.x
    assert set(flat_new.tolist()) <= set(flat_orig.tolist())
    assert len(set(flat_new.tolist())) == out.n  # 중복 없음
    # 좌표와 패치 내용이 짝을 유지
    for t in range(out.n):
        j = int((flat_orig == flat_new[t]).nonzero())
        assert torch.equal(ex.patches[j], out.patches[t])
    assert (out.gh, out.gw) == (ex.gh, ex.gw)
    if rate == 0.0:
        assert torch.equal(out.patches, ex.patches)


def test_packed_forward_with_continuous_token_dropping_equals_single_on_kept_tokens():
    exs = examples()
    rates = [0.0, 0.3, 0.5, 0.7, 0.2, 0.6]  # 이미지마다 다른 비율(continuous token dropping)
    g = torch.Generator().manual_seed(11)
    kept = [drop_tokens(e, r, g) for e, r in zip(exs, rates)]
    assert [k.n for k in kept] == [kept_count(e.n, r) for e, r in zip(exs, rates)]
    for cfg in CONFIGS:
        m = model(**cfg)
        assign, left, pk = pack_all(kept, 90, 3)
        assert left == []
        pooled, valid = m.forward_packed(pk)
        got = unpack_pooled(pooled, valid, assign, len(kept))
        ref = torch.stack([vit_forward_plain(m, k) for k in kept])
        assert torch.allclose(got, ref, atol=ATOL, rtol=0)


def test_dropped_positions_are_original_coordinates_not_reindexed():
    """토큰을 버린 뒤 남은 토큰의 좌표를 0..k-1로 다시 매기면 결과가 달라진다(원래 좌표를 써야 함)."""
    ex = examples([(12, 16)])[0]  # 3x4 격자
    keep = torch.tensor([0, 2, 5, 7, 8, 11])
    kept = drop_tokens(ex, 0.0, keep_idx=keep)
    m = model(pos="frac_fact")
    a = vit_forward_plain(m, kept)
    re = Example(kept.patches, torch.arange(kept.n) // 3, torch.arange(kept.n) % 3, 2, 3)
    b = vit_forward_plain(m, re)
    assert (a - b).abs().max() > 1e-3


def test_beta_parameters_give_exact_mean_and_variance():
    for d_mu, d_max in [(0.25, 0.5), (0.5, 0.7), (0.1, 0.4)]:
        a, b = beta_params(d_mu, d_max)
        dist = torch.distributions.Beta(torch.tensor(a, dtype=DTYPE), torch.tensor(b, dtype=DTYPE))
        mean_d = float(dist.mean) * d_max
        m = d_mu / d_max
        assert mean_d == pytest.approx(d_mu, abs=1e-12)
        assert float(dist.variance) == pytest.approx(0.3 * m * (1 - m), abs=1e-12)
        assert a > 0 and b > 0


def test_resolution_dependent_mean_rate_is_linear_with_endpoints():
    f = lambda s: resolution_dependent_mean(s, 16, 576, 0.4, 0.6)  # noqa: E731
    assert f(16) == pytest.approx(0.4) and f(576) == pytest.approx(0.6)
    assert f(296) == pytest.approx(0.5)
    assert f(100) < f(300) < f(500)  # 긴 시퀀스(큰 이미지)일수록 많이 버림


def test_schedule_equation_1_shape():
    kw = dict(r_min=0.2, r_max=0.8, mu=1.0, tau=0.3)
    assert schedule_rate(1.0, **kw) == pytest.approx(0.5)               # sigmoid(0) = 1/2
    assert schedule_rate(-1e3, **kw) == pytest.approx(0.2, abs=1e-12)  # tau > 0: 시작은 r_min
    assert schedule_rate(1e3, **kw) == pytest.approx(0.8, abs=1e-12)
    xs = [i * 0.1 for i in range(-20, 40)]
    inc = [schedule_rate(x, **kw) for x in xs]
    assert all(b >= a for a, b in zip(inc, inc[1:]))
    dec = [schedule_rate(x, 0.2, 0.8, 1.0, -0.3) for x in xs]  # tau < 0: 감소
    assert all(b <= a for a, b in zip(dec, dec[1:]))
    assert all(0.2 <= v <= 0.8 for v in inc + dec)
    # 대칭: tau를 뒤집으면 rho가 r_min + r_max - rho로 뒤집힌다
    assert all(a + b == pytest.approx(1.0) for a, b in zip(inc, dec))


def test_schedule_changes_images_seen_at_equal_token_budget():
    """토큰 예산이 같을 때 시간에 따라 다르게 버리면 본 이미지 수가 달라진다(식 (1)의 용도)."""
    def images_for_budget(rho, budget, step=0.01):
        n, spent = 0.0, 0.0
        while spent < budget:
            spent += (1.0 - rho(n)) * step
            n += step
        return n
    const = images_for_budget(lambda n: 0.5, 1.0)
    inc = images_for_budget(lambda n: schedule_rate(n, 0.2, 0.8, 1.0, 0.3), 1.0)
    dec = images_for_budget(lambda n: schedule_rate(n, 0.2, 0.8, 1.0, -0.3), 1.0)
    assert const == pytest.approx(2.0, abs=0.02)
    # 이 대칭 일정에서는 두 일정의 평균 비용이 같아 본 이미지 수가 거의 같다: 차이는 "무엇을" 보느냐에 있다
    assert inc == pytest.approx(dec, rel=0.05)


# ---------------------------------------------------------------------------
# 연산량 산술
# ---------------------------------------------------------------------------

def test_layer_flops_matches_flop_counter():
    from torch.utils.flop_counter import FlopCounterMode
    d, n, heads = 32, 24, 4
    torch.manual_seed(0)
    blk = Block(d, heads, 4 * d, qk_norm=True)
    x = torch.randn(1, n, d, dtype=DTYPE)
    with FlopCounterMode(display=False) as fc:
        blk(x, None)
    assert fc.get_total_flops() == layer_flops(n, d)["total"]


@pytest.mark.parametrize("d", [512, 1024, 2048, 4096, 6144])
@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_packing_overhead_closed_form(d, k):
    n1 = 256
    closed = n1 * (k - 1) / (6 * d + n1)
    assert packing_attention_overhead(n1, k, d) == pytest.approx(closed, rel=1e-12)
    assert packing_attention_overhead(n1, k, d, block_sparse=True) == 0.0


def test_packing_overhead_monotone_and_paper_figure4_points():
    # 그림 4(256 토큰/이미지)에서 읽은 대략의 값(±1.5%p): 8장 d=1024 약 28%, d=2048 약 14%, d=4096 약 7%
    assert packing_attention_overhead(256, 8, 1024) == pytest.approx(0.28, abs=0.015)
    assert packing_attention_overhead(256, 8, 2048) == pytest.approx(0.143, abs=0.015)
    assert packing_attention_overhead(256, 8, 4096) == pytest.approx(0.072, abs=0.015)
    for k in (2, 4, 8):
        v = [packing_attention_overhead(256, k, d) for d in (512, 1024, 2048, 4096, 6144)]
        assert all(b < a for a, b in zip(v, v[1:]))
    for d in (1024, 4096):
        v = [packing_attention_overhead(256, k, d) for k in (1, 2, 4, 8)]
        assert v[0] == 0 and all(b > a for a, b in zip(v, v[1:]))


def test_dense_masked_cost_equals_sum_of_square_of_full_length_not_blocks():
    """밀집 마스크는 마스크된 칸도 계산하므로 어텐션 FLOPs가 (sum n_i)^2에 비례, 블록 대각은 sum n_i^2."""
    ns = [64, 100, 36]
    d = 32
    dense = layer_flops(sum(ns), d)["attention"]
    block = sum(layer_flops(n, d)["attention"] for n in ns)
    assert dense == 4 * sum(ns) ** 2 * d and block == 4 * sum(n * n for n in ns) * d
    assert dense > block


def test_tokens_per_image_and_table2_style_arithmetic():
    # r ~ U(64, 256), P = 16: 이미지당 평균 28672 / 256 = 112 패치(반올림 없는 닫힌 식)
    assert mean_tokens_uniform_side(64, 256, 16) == pytest.approx(112.0)
    # 닫힌 식은 정수 r 격자 평균에 가깝다(상대 오차 < 0.5%)
    grid = sum((r / 16) ** 2 for r in range(64, 257)) / 193
    assert abs(grid - 112.0) / 112.0 < 0.005
    # 표 2 NaViT-B/16: 시퀀스 256, 시퀀스당 이미지 4.88 -> 토큰 유지 비율 역산 약 0.47
    assert implied_keep_fraction(256, 4.88, 112.0) == pytest.approx(0.468, abs=0.005)
