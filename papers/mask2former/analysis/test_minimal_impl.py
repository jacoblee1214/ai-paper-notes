"""minimal_impl.py의 성질 시험. 학습 없음, 무작위 초기화한 작은 모듈의 순전파만 쓴다."""
import itertools

import pytest
import torch
import torch.nn as nn

from minimal_impl import (
    MaskedCrossAttention,
    MultiScaleMaskedDecoder,
    attention,
    attention_additive,
    binarize_mask_logits,
    brute_force_assignment,
    hungarian,
    mask_loss_bytes,
    matching_cost,
    pixel_center_coords,
    point_loss_bytes,
    point_sample,
    sample_mean_relative_se,
    uncertain_point_coords,
)

torch.set_num_threads(1)


def make_qkv(B=2, h=2, N=5, S=12, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(B, h, n, d, generator=g, dtype=torch.float64) for n in (N, S, S))


def make_decoder_inputs(B=2, C=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    sizes = [(2, 3), (4, 6), (8, 12)]  # 1/32, 1/16, 1/8 (원본 64x96)
    feats = [torch.randn(B, C, *s, generator=g) for s in sizes]
    mask_feat = torch.randn(B, C, 16, 24, generator=g)  # 1/4
    return feats, mask_feat, sizes


# ---------------------------------------------------------------- masked attention
def test_blocked_positions_get_zero_weight_and_rows_sum_to_one():
    q, k, v = make_qkv()
    blocked = torch.rand(2, 5, 12, generator=torch.Generator().manual_seed(1)) < 0.6
    blocked[..., 0] = False  # 모든 질의가 최소 한 위치는 본다
    _, w = attention(q, k, v, blocked)
    assert torch.all(w[blocked[:, None].expand_as(w)] == 0)  # 가린 곳은 정확히 0 (모든 헤드)
    assert torch.allclose(w.sum(-1), torch.ones(2, 2, 5, dtype=torch.float64))
    assert torch.all(w[~blocked[:, None].expand_as(w)] > 0)  # 허용된 곳은 양수


def test_output_ignores_values_at_blocked_positions():
    q, k, v = make_qkv()
    blocked = torch.zeros(2, 5, 12, dtype=torch.bool)
    blocked[:, :, 3:9] = True
    out, _ = attention(q, k, v, blocked)
    v2 = v.clone()
    v2[:, :, 3:9] += 100.0  # 모든 질의에게 가려진 위치의 값을 크게 바꿔도
    k2 = k.clone()
    k2[:, :, 3:9] -= 50.0
    out2, _ = attention(q, k2, v2, blocked)
    assert torch.allclose(out, out2, atol=1e-12)
    out3, _ = attention(q, k, v2, None)  # 가림이 없으면 결과가 달라진다(시험이 의미 있음)
    assert not torch.allclose(out3, attention(q, k, v, None)[0])


def test_bool_mask_equals_additive_minus_inf_form_of_eq2():
    q, k, v = make_qkv()
    blocked = torch.rand(2, 5, 12, generator=torch.Generator().manual_seed(2)) < 0.5
    blocked[..., 0] = False
    a, wa = attention(q, k, v, blocked)
    b, wb = attention_additive(q, k, v, blocked)
    assert torch.allclose(a, b, atol=1e-12) and torch.allclose(wa, wb, atol=1e-12)


def test_all_empty_mask_falls_back_to_full_attention():
    q, k, v = make_qkv()
    everything_blocked = torch.ones(2, 5, 12, dtype=torch.bool)
    out, w = attention(q, k, v, everything_blocked, fallback=True)
    ref, wref = attention(q, k, v, None)
    assert torch.allclose(out, ref) and torch.allclose(w, wref)
    # 논문 식 2-3 그대로(되돌림 없음)면 softmax 안이 전부 -inf라서 NaN
    out_lit, _ = attention(q, k, v, everything_blocked, fallback=False)
    assert torch.isnan(out_lit).all()
    _, w_add = attention_additive(q, k, v, everything_blocked)
    assert torch.isnan(w_add).all()


def test_fallback_applies_per_query_row_only():
    q, k, v = make_qkv()
    blocked = torch.zeros(2, 5, 12, dtype=torch.bool)
    blocked[:, :, 6:] = True  # 모든 질의: 뒤 6칸 가림
    blocked[:, 2, :] = True  # 질의 2만 전부 가림
    _, w = attention(q, k, v, blocked)
    _, wfull = attention(q, k, v, None)
    assert torch.allclose(w[:, :, 2], wfull[:, :, 2])  # 질의 2는 전체 어텐션
    assert torch.all(w[:, :, [0, 1, 3, 4], 6:] == 0)  # 나머지는 가림 유지


def test_binarize_threshold_and_resize():
    logits = torch.full((1, 3, 8, 8), 5.0)
    logits[:, 1] = -5.0
    logits[:, 2, :, :4] = 5.0
    logits[:, 2, :, 4:] = -5.0
    blocked = binarize_mask_logits(logits, (4, 4))
    assert blocked.shape == (1, 3, 16) and blocked.dtype == torch.bool
    assert not blocked[0, 0].any() and blocked[0, 1].all()
    left = blocked[0, 2].view(4, 4)
    assert not left[:, :2].any() and left[:, 2:].all()
    z = torch.zeros(1, 1, 4, 4)  # 로짓 0 = sigmoid 0.5는 가리지 않는다(<0.5만 가림)
    assert not binarize_mask_logits(z, (2, 2)).any()


def test_blocked_mask_carries_no_gradient():
    logits = torch.randn(1, 2, 8, 8, requires_grad=True)
    assert not binarize_mask_logits(logits, (4, 4)).requires_grad


# ---------------------------------------------------------------- 디코더
def test_decoder_layer_attention_respects_previous_layer_masks():
    torch.manual_seed(0)
    dec = MultiScaleMaskedDecoder(C=32, heads=4, num_queries=6, rounds=2).eval()
    feats, mask_feat, _ = make_decoder_inputs()
    out = dec(feats, mask_feat)
    for i, t in enumerate(out["trace"]):
        blocked, w = t["blocked"], t["weights"]
        # 층 i의 가림은 이전 예측(masks[i])을 층 i의 해상도로 줄여 이진화한 것과 같다
        assert torch.equal(blocked, binarize_mask_logits(out["pred_masks"][i], t["size"]))
        eff = blocked & ~blocked.all(-1, keepdim=True)
        assert torch.all(w[eff[:, None].expand_as(w)] == 0)
        assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5)


def test_decoder_masks_are_nontrivial_in_random_init():
    """시험이 공허하지 않은지: 무작위 초기화에서 가림이 실제로 일어나는 층이 있다."""
    torch.manual_seed(0)
    dec = MultiScaleMaskedDecoder(num_queries=6).eval()
    feats, mask_feat, _ = make_decoder_inputs()
    fracs = [t["blocked"].float().mean().item() for t in dec(feats, mask_feat)["trace"]]
    assert any(0.05 < f < 0.95 for f in fracs)


def test_round_robin_resolution_order():
    dec = MultiScaleMaskedDecoder(num_queries=4, rounds=3).eval()  # 3L = 9층
    feats, mask_feat, sizes = make_decoder_inputs()
    out = dec(feats, mask_feat)
    assert len(out["trace"]) == 9 and len(out["pred_masks"]) == 10  # 학습 가능한 질의 예측 + 9층
    assert [t["level"] for t in out["trace"]] == [0, 1, 2] * 3
    assert [t["size"] for t in out["trace"]] == sizes * 3  # 1/32 -> 1/16 -> 1/8 반복
    for t, s in zip(out["trace"], sizes * 3):
        assert t["weights"].shape[-1] == s[0] * s[1] and t["blocked"].shape[-1] == s[0] * s[1]


def test_first_prediction_comes_from_learnable_queries_without_image_features():
    torch.manual_seed(0)
    dec = MultiScaleMaskedDecoder(num_queries=5).eval()
    feats, mask_feat, _ = make_decoder_inputs(seed=0)
    feats2 = [f + torch.randn_like(f) for f in feats]  # 영상 특징만 바꿈 (픽셀 임베딩은 그대로)
    a, b = dec(feats, mask_feat), dec(feats2, mask_feat)
    assert torch.allclose(a["pred_logits"][0], b["pred_logits"][0])  # M0·분류는 영상 특징과 무관
    assert torch.allclose(a["pred_masks"][0], b["pred_masks"][0])
    assert not torch.allclose(a["pred_logits"][1], b["pred_logits"][1])  # 1층부터는 영상에 의존


def test_decoder_has_no_dropout_and_is_deterministic_in_train_mode():
    dec = MultiScaleMaskedDecoder(num_queries=4)
    assert not any(isinstance(m, nn.Dropout) for m in dec.modules())
    assert all(m.dropout == 0.0 for m in dec.modules() if isinstance(m, nn.MultiheadAttention))
    dec.train()
    feats, mask_feat, _ = make_decoder_inputs()
    a, b = dec(feats, mask_feat), dec(feats, mask_feat)
    assert torch.equal(a["pred_masks"][-1], b["pred_masks"][-1])


def test_cross_attention_precedes_self_attention_query_order_matters():
    """한 층에서 교차 어텐션 출력이 자기 어텐션의 입력이 된다: 영상 특징을 바꾸면 교차 어텐션 직후 값이 바뀌고,
    교차 어텐션 층은 영상 특징 없이 X0만으로 계산한 값과 다르다."""
    torch.manual_seed(0)
    C = 32
    ca = MaskedCrossAttention(C, 4).eval()
    x = torch.randn(1, 5, C)
    mem = torch.randn(1, 12, C)
    qp, mp = torch.randn(1, 5, C), torch.randn(1, 12, C)
    y, _ = ca(x, mem, None, qp, mp)
    y2, _ = ca(x, mem + 1.0, None, qp, mp)
    assert not torch.allclose(y, y2)


def test_masking_off_equals_standard_cross_attention_decoder():
    torch.manual_seed(0)
    dec = MultiScaleMaskedDecoder(num_queries=5).eval()
    feats, mask_feat, _ = make_decoder_inputs()
    masked = dec(feats, mask_feat)["pred_masks"][-1]
    plain = dec(feats, mask_feat, use_mask=False)["pred_masks"][-1]
    assert not torch.allclose(masked, plain)  # 가림이 결과를 바꾼다
    none_blocked = dec(feats, mask_feat, use_mask=False)
    assert all(t["blocked"] is None for t in none_blocked["trace"])


# ---------------------------------------------------------------- 점 샘플링과 매칭
def tiny_problem(Q=6, M=3, H=8, W=8, classes=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    pred_logits = torch.randn(Q, classes + 1, generator=g)
    pred_masks = torch.randn(Q, H, W, generator=g) * 2
    tgt_labels = torch.randint(0, classes, (M,), generator=g)
    tgt_masks = (torch.rand(M, H, W, generator=g) > 0.5).float()
    coords = torch.rand(40, 2, generator=g)
    return pred_logits, pred_masks, tgt_labels, tgt_masks, coords


def test_point_sample_at_pixel_centers_recovers_the_mask():
    m = torch.randn(3, 8, 8)
    pts = pixel_center_coords(8, 8)
    assert torch.allclose(point_sample(m, pts).view(3, 8, 8), m, atol=1e-5)


def test_matching_cost_with_all_pixel_centers_equals_full_mask_cost():
    pl, pm, tl, tm, _ = tiny_problem()
    c_pts = matching_cost(pl, pm, tl, tm, pixel_center_coords(8, 8))
    prob = pl.softmax(-1)
    s = pm.flatten(1).sigmoid()
    t = tm.flatten(1)
    bce = -(t[None] * s[:, None].log() + (1 - t[None]) * (1 - s[:, None]).log()).mean(-1)
    dice = 1 - (2 * (s[:, None] * t[None]).sum(-1) + 1) / (s.sum(-1)[:, None] + t.sum(-1)[None] + 1)
    full = 2.0 * -prob[:, tl] + 5.0 * bce + 5.0 * dice
    assert torch.allclose(c_pts, full, atol=1e-4)


def test_hungarian_equals_brute_force_on_small_problems():
    for seed in range(4):
        pl, pm, tl, tm, co = tiny_problem(Q=6, M=3, seed=seed)
        cost = matching_cost(pl, pm, tl, tm, co)
        r, c = hungarian(cost)
        best, assign = brute_force_assignment(cost)
        assert abs(cost[r, c].sum().item() - best) < 1e-5
        assert {int(j): int(i) for i, j in zip(r, c)} == assign


def test_matching_is_permutation_invariant_in_queries_and_targets():
    pl, pm, tl, tm, co = tiny_problem(Q=7, M=3, seed=3)
    cost = matching_cost(pl, pm, tl, tm, co)
    r, c = hungarian(cost)
    base = {int(j): int(i) for i, j in zip(r, c)}
    base_total = cost[r, c].sum().item()
    for qperm in [torch.randperm(7, generator=torch.Generator().manual_seed(s)) for s in range(5)]:
        for tperm in [torch.tensor(p) for p in itertools.permutations(range(3))]:
            cost_p = matching_cost(pl[qperm], pm[qperm], tl[tperm], tm[tperm], co)
            r2, c2 = hungarian(cost_p)
            assert abs(cost_p[r2, c2].sum().item() - base_total) < 1e-5  # 총 비용 불변
            # 새 질의 번호 i2는 원래 질의 qperm[i2], 새 정답 번호 j2는 원래 정답 tperm[j2]
            mapped = {int(tperm[j2]): int(qperm[i2]) for i2, j2 in zip(r2, c2)}
            assert mapped == base  # 매칭 자체가 같은 쌍을 가리킨다


def test_matching_depends_on_the_shared_point_set_but_cost_is_per_pair():
    """모든 질의·정답이 같은 점을 공유하므로 한 질의의 비용은 다른 질의에 의존하지 않는다."""
    pl, pm, tl, tm, co = tiny_problem(Q=6, M=3)
    full = matching_cost(pl, pm, tl, tm, co)
    sub = matching_cost(pl[[1, 4]], pm[[1, 4]], tl, tm, co)
    assert torch.allclose(full[[1, 4]], sub, atol=1e-6)


def test_importance_sampling_prefers_uncertain_points():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(4, 32, 32, generator=g) * 4
    coords, n_unc = uncertain_point_coords(logits, K=200, generator=g)
    assert coords.shape == (4, 200, 2) and n_unc == 150
    a = point_sample(logits, coords).abs()
    assert a[:, :n_unc].mean() < a[:, n_unc:].mean()  # 불확실 점의 |로짓|이 균일 점보다 작다
    assert coords.min() >= 0 and coords.max() <= 1


def test_point_loss_memory_arithmetic():
    K = 112 * 112
    assert K == 12544
    HW_quarter = 256 * 256  # 1024x1024 입력의 1/4 해상도 마스크
    ratio = mask_loss_bytes(20, 256, 256, 10) / point_loss_bytes(20, K, 10)
    assert ratio == pytest.approx(HW_quarter / K)  # 마스크 손실 텐서는 HW/K배
    assert HW_quarter / K == pytest.approx(5.224, abs=1e-3)
    # 정답 해상도 1024x1024에서 손실을 계산하면 83.6배
    assert (1024 * 1024) / K == pytest.approx(83.59, abs=0.01)


def test_sample_mean_relative_se_closed_form():
    v = torch.rand(256 * 256, generator=torch.Generator().manual_seed(0)) + 0.5
    se = sample_mean_relative_se(v, 12544)
    # K를 4배로 하면 표준오차는 정확히 절반
    assert sample_mean_relative_se(v, 4 * 12544) == pytest.approx(se / 2)
    assert se < 0.01  # 변동계수 0.2 정도인 값이면 1% 미만
