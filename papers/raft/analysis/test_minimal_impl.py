"""minimal_impl.py의 성질 테스트. 학습 없음, 가중치는 고정 시드 무작위 초기화, 특징은 8x8 이하의 작은 격자.

실행: python -m pytest test_minimal_impl.py -q -p no:cacheprovider
"""
import math

import pytest
import torch
import torch.nn.functional as F

import minimal_impl as m

torch.set_num_threads(1)


def rand(seed, *shape):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g)


def feats(seed=0, b=1, d=8, h=8, w=10):
    return rand(seed, b, d, h, w), rand(seed + 1, b, d, h, w)


# ------------------------------------------------------------ 식 1: 전 화소 쌍 상관

def test_corr_shape_and_entries():
    f1, f2 = feats(b=2, d=6, h=4, w=5)
    c = m.all_pairs_corr(f1, f2)
    assert c.shape == (2, 4, 5, 4, 5)
    for (b, i, j, k, l) in [(0, 0, 0, 0, 0), (1, 3, 4, 2, 1), (0, 2, 3, 3, 4)]:
        ref = (f1[b, :, i, j] * f2[b, :, k, l]).sum() / math.sqrt(6)
        assert torch.allclose(c[b, i, j, k, l], ref, atol=1e-5)


def test_normalization_is_inverse_sqrt_d_and_absent_in_eq1():
    f1, f2 = feats(d=16)
    assert torch.allclose(m.all_pairs_corr(f1, f2, normalize=False) / 4.0, m.all_pairs_corr(f1, f2), atol=1e-6)


def test_swap_symmetry_of_level0_volume():
    """두 영상을 맞바꾸면 4D 볼륨은 (i,j)와 (k,l) 축을 맞바꾼 것과 같다."""
    f1, f2 = feats(h=5, w=6)
    c12 = m.all_pairs_corr(f1, f2)
    c21 = m.all_pairs_corr(f2, f1)
    assert torch.allclose(c12, c21.permute(0, 3, 4, 1, 2), atol=1e-6)


def test_self_correlation_matrix_is_symmetric_psd():
    f, _ = feats(h=4, w=5, d=8)
    g = m.all_pairs_corr(f, f).reshape(20, 20)
    assert torch.allclose(g, g.T, atol=1e-6)
    assert torch.linalg.eigvalsh(g).min() > -1e-4


def test_corr_is_bilinear_in_features():
    f1, f2 = feats()
    assert torch.allclose(m.all_pairs_corr(2 * f1, -3 * f2), -6 * m.all_pairs_corr(f1, f2), atol=1e-5)


def test_corr_rank_at_most_d():
    """HW x HW 볼륨의 rank는 특징 차원 D 이하다: 볼륨은 정보가 D차원 특징에 모두 들어 있다."""
    f1, f2 = feats(d=3, h=5, w=6)
    c = m.all_pairs_corr(f1, f2).reshape(30, 30)
    assert torch.linalg.matrix_rank(c, atol=1e-4).item() <= 3


# ------------------------------------------------------------ 상관 피라미드

def test_pyramid_shapes():
    f1, f2 = feats(h=8, w=16)
    pyr = m.corr_pyramid(m.all_pairs_corr(f1, f2), 4)
    assert [tuple(p.shape[-2:]) for p in pyr] == [(8, 16), (4, 8), (2, 4), (1, 2)]
    assert all(p.shape[0] == 8 * 16 for p in pyr)


@pytest.mark.parametrize("h,w", [(8, 16), (10, 14)])
def test_iterated_2x2_pooling_equals_direct_kernel_2k(h, w):
    """공식 코드(2x2 풀링 반복)와 논문 서술(커널·보폭 1, 2, 4, 8)이 같다. 나누어떨어지지 않아도(내림) 같다."""
    f1, f2 = feats(h=h, w=w)
    c = m.all_pairs_corr(f1, f2)
    pyr = m.corr_pyramid(c, 4)
    for k in range(4):
        direct = m.pool_direct(c, k)
        assert direct.shape == pyr[k].shape
        assert torch.allclose(direct, pyr[k], atol=1e-6)


def test_pooled_volume_equals_corr_with_pooled_f2():
    """선형성: C^k = <f1, pool_{2^k}(f2)> / sqrt(D). §3.2의 O(NM) 구현의 근거."""
    f1, f2 = feats(h=8, w=8, d=6)
    pyr = m.corr_pyramid(m.all_pairs_corr(f1, f2), 4)
    for k in range(4):
        f2k = F.avg_pool2d(f2, 2 ** k, stride=2 ** k)
        ref = m.all_pairs_corr(f1, f2k)  # (1, 8, 8, h_k, w_k)
        assert torch.allclose(pyr[k].reshape(ref.shape), ref, atol=1e-5)


def test_pooling_acts_only_on_i2_axes_so_swap_symmetry_breaks():
    """풀링은 I2 축에만 걸리므로, 맞바꾼 볼륨의 피라미드는 원래 피라미드의 전치가 아니다(레벨 1부터)."""
    f1, f2 = feats(h=4, w=4)
    p12 = m.corr_pyramid(m.all_pairs_corr(f1, f2), 2)[1]  # (16, 1, 2, 2)
    p21 = m.corr_pyramid(m.all_pairs_corr(f2, f1), 2)[1]
    assert p12.numel() == p21.numel()
    full12 = m.all_pairs_corr(f1, f2)
    pooled_over_i1 = F.avg_pool2d(full12.permute(0, 3, 4, 1, 2).reshape(16, 1, 4, 4), 2, stride=2)
    assert not torch.allclose(p12.reshape(-1), pooled_over_i1.reshape(-1), atol=1e-3)
    # I1 축을 풀면 f1을 푼 것과 같다(같은 선형성의 반대편)
    ref = m.all_pairs_corr(F.avg_pool2d(f1, 2, stride=2), f2)
    got = pooled_over_i1.reshape(4, 4, 2, 2).permute(2, 3, 0, 1)[None]
    assert torch.allclose(got, ref, atol=1e-5)


def test_pyramid_storage_factor_and_dropped_border():
    assert m.volume_elems(8, 8)[1] / m.volume_elems(8, 8)[0] == pytest.approx(1 + 1 / 4 + 1 / 16 + 1 / 64)
    base, total = m.volume_elems(5, 9)  # 나누어떨어지지 않으면 내림으로 가장자리가 잘린다
    assert m.level_sizes(5, 9) == [(5, 9), (2, 4), (1, 2), (0, 1)]
    assert total / base < 1.328


def test_odd_width_loses_last_column_from_level1_on():
    """폭 9: 레벨 1은 4칸이 열 0-7만 덮고 열 8은 어느 풀링 칸에도 들어가지 않는다."""
    f1, f2 = feats(h=2, w=9, d=4)
    f2b = f2.clone()
    f2b[..., 8] += 5.0  # 마지막 열만 바꾼다
    p = m.corr_pyramid(m.all_pairs_corr(f1, f2), 2)[1]
    pb = m.corr_pyramid(m.all_pairs_corr(f1, f2b), 2)[1]
    assert torch.allclose(p, pb)


# ------------------------------------------------------------ 쌍선형 샘플링과 색인

def test_own_bilinear_matches_grid_sample_including_outside():
    img = rand(0, 3, 2, 6, 7)
    g = torch.Generator().manual_seed(1)
    coords = (torch.rand(3, 5, 4, 2, generator=g) * torch.tensor([11.0, 10.0])) - torch.tensor([2.0, 2.0])
    assert torch.allclose(m.bilinear_sample(img, coords), m.bilinear_sampler_reference(img, coords), atol=1e-5)


def test_integer_coords_are_exact_gather_and_far_outside_is_zero():
    img = rand(2, 1, 3, 5, 6)
    coords = torch.tensor([[[[2.0, 4.0], [5.0, 0.0], [-3.0, 1.0], [2.0, 9.0]]]])
    out = m.bilinear_sample(img, coords)
    assert torch.equal(out[0, :, 0, 0], img[0, :, 4, 2])
    assert torch.equal(out[0, :, 0, 1], img[0, :, 0, 5])
    assert torch.count_nonzero(out[0, :, 0, 2:]) == 0


def test_boundary_blend_is_half_of_edge_value():
    """경계에서 한 칸 밖 반 칸은 가장자리 값의 절반(zeros 패딩). 범위 표시(mask)가 없어 '값 0'과 구분되지 않는다."""
    img = torch.full((1, 1, 4, 4), 6.0)
    out = m.bilinear_sample(img, torch.tensor([[[[3.5, 1.0]]]]))
    assert out.item() == pytest.approx(3.0)


def test_window_channel_counts():
    assert m.window_channels(4, 4) == 324  # (2r+1)^2 = 81, 4레벨
    assert m.window_channels(4, 3) == 196  # RAFT-S의 r = 3
    assert m.l1_ball_size(4) == 41  # 논문 식 2의 L1 이웃은 41칸, 공식 코드는 정사각 81칸
    assert 4 ** 2 == 16  # WAFT가 쓴 r^2는 어느 쪽도 아님


def test_lookup_output_shape_and_channel_order_convention():
    """공식 코드의 창: 채널 c의 x 오프셋 = c // (2r+1) - r, y 오프셋 = c % (2r+1) - r (x가 느리게 변함)."""
    r = 2
    f1, f2 = feats(h=6, w=7, d=4)
    c = m.all_pairs_corr(f1, f2)
    pyr = m.corr_pyramid(c, 1)
    coords = m.coords_grid(1, 6, 7)
    out = m.lookup(pyr, coords, r)
    assert out.shape == (1, 25, 6, 7)
    i, j = 3, 3  # 화소 (x=3, y=3)
    for ch in range(25):
        ox, oy = ch // 5 - r, ch % 5 - r
        xx, yy = j + ox, i + oy
        expect = c[0, i, j, yy, xx] if (0 <= xx < 7 and 0 <= yy < 6) else 0.0
        assert out[0, ch, i, j].item() == pytest.approx(float(expect), abs=1e-5)


def test_center_channel_is_volume_value_at_displaced_point_level0():
    f1, f2 = feats(h=6, w=7, d=4)
    c = m.all_pairs_corr(f1, f2)
    pyr = m.corr_pyramid(c, 1)
    flow = torch.zeros(1, 2, 6, 7)
    flow[:, 0], flow[:, 1] = 2.0, -1.0
    out = m.lookup(pyr, m.coords_grid(1, 6, 7) + flow, 1)
    center = out[0, 4]  # (2r+1)^2 = 9칸의 가운데
    for (i, j) in [(2, 1), (3, 4), (5, 2)]:
        xx, yy = j + 2, i - 1
        expect = c[0, i, j, yy, xx] if (0 <= xx < 7 and 0 <= yy < 6) else 0.0
        assert center[i, j].item() == pytest.approx(float(expect), abs=1e-5)


def test_lookup_is_bilinear_interpolation_of_volume_at_fractional_flow():
    f1, f2 = feats(h=6, w=7, d=4)
    c = m.all_pairs_corr(f1, f2)
    pyr = m.corr_pyramid(c, 1)
    coords = m.coords_grid(1, 6, 7) + torch.tensor([0.3, 0.6]).view(1, 2, 1, 1)
    out = m.lookup(pyr, coords, 0)[0, 0]
    i, j = 2, 3
    x, y = j + 0.3, i + 0.6
    ref = sum(
        (1 - abs(x - xi)) * (1 - abs(y - yi)) * c[0, i, j, yi, xi]
        for xi in (3, 4) for yi in (2, 3)
    )
    assert out[i, j].item() == pytest.approx(float(ref), abs=1e-5)


def test_level_k_uses_coords_divided_by_2k():
    """레벨 k의 중심 칸은 풀링된 볼륨의 (x/2^k, y/2^k) 칸이다. 흐름이 2^k의 배수일 때 정수 칸."""
    f1, f2 = feats(h=8, w=8, d=4)
    pyr = m.corr_pyramid(m.all_pairs_corr(f1, f2), 3)
    coords = m.coords_grid(1, 8, 8)
    out = m.lookup(pyr, coords, 0)  # 레벨마다 한 채널
    assert out.shape[1] == 3
    # 화소 (x=4, y=2): 레벨 2는 풀링 볼륨의 (x=1, y=0.5) 보간
    vol2 = pyr[2].reshape(8, 8, 2, 2)
    ref = 0.5 * vol2[2, 4, 0, 1] + 0.5 * vol2[2, 4, 1, 1]
    assert out[0, 2, 2, 4].item() == pytest.approx(float(ref), abs=1e-5)


@pytest.mark.parametrize("shift", [(0.0, 0.0), (1.7, -2.2), (-9.0, 4.0), (30.0, 30.0)])
def test_lookup_from_volume_equals_on_the_fly(shift):
    """§3.2: 볼륨을 만들지 않는 O(NM) 구현이 같은 값을 낸다(경계 밖 포함, 레벨 4)."""
    f1, f2 = feats(h=8, w=8, d=6)
    coords = m.coords_grid(1, 8, 8) + torch.tensor(shift).view(1, 2, 1, 1)
    a = m.lookup(m.corr_pyramid(m.all_pairs_corr(f1, f2), 4), coords, 2)
    b = m.lookup_on_the_fly(f1, f2, coords, 2, 4)
    assert torch.allclose(a, b, atol=1e-4)


def test_radius_zero_gives_one_channel_per_level_and_is_the_center_cell():
    """Table 2의 '반지름 0'은 레벨마다 상관값 하나만 읽는다(채널 4). WAFT의 워핑은 이 한 칸을 d차원 특징으로 넘기는 것."""
    f1, f2 = feats(h=8, w=8, d=6)
    coords = m.coords_grid(1, 8, 8) + torch.tensor([1.3, -0.4]).view(1, 2, 1, 1)
    a = m.lookup(m.corr_pyramid(m.all_pairs_corr(f1, f2), 4), coords, 0)
    assert a.shape[1] == 4
    warped = m.bilinear_sample(f2, coords.permute(0, 2, 3, 1))  # 특징 워핑
    center_level0 = (f1 * warped).sum(1) / math.sqrt(6)
    assert torch.allclose(a[:, 0], center_level0, atol=1e-4)


def test_lookup_reach_in_original_pixels():
    assert [m.lookup_reach_px(k, 4) for k in range(4)] == [32, 64, 128, 256]  # 논문 §3.2의 '256 화소'


def test_lookup_gradient_wrt_coords_matches_slope_of_ramp_volume():
    """autograd 한 번: 상관값이 x의 1차식이면 중심 칸의 ∂/∂x는 기울기와 같다."""
    h = w = 6
    ramp = torch.arange(w).float().view(1, 1, 1, 1, w).expand(1, h, w, h, w).contiguous() * 0.5
    pyr = m.corr_pyramid(ramp, 1)
    coords = (m.coords_grid(1, h, w) + 0.25).requires_grad_(True)
    out = m.lookup(pyr, coords, 0)[0, 0, 2, 2]
    out.backward()
    assert coords.grad[0, 0, 2, 2].item() == pytest.approx(0.5, abs=1e-5)
    assert coords.grad[0, 1, 2, 2].item() == pytest.approx(0.0, abs=1e-5)


# ------------------------------------------------------------ GRU와 갱신 블록

def test_convgru_matches_eq3_to_6_and_stays_bounded():
    torch.manual_seed(0)
    gru = m.ConvGRU(hidden_dim=6, input_dim=5)
    h = torch.tanh(rand(1, 2, 6, 4, 4))
    x = rand(2, 2, 5, 4, 4) * 3
    z = torch.sigmoid(gru.convz(torch.cat([h, x], 1)))
    r = torch.sigmoid(gru.convr(torch.cat([h, x], 1)))
    q = torch.tanh(gru.convq(torch.cat([r * h, x], 1)))
    assert torch.allclose(gru(h, x), (1 - z) * h + z * q, atol=1e-6)
    cur = h
    for _ in range(50):  # 볼록 결합이라 |h| <= 1이 유지된다(§3.3의 '유계 활성화')
        cur = gru(cur, x * 10)
    assert cur.abs().max() <= 1.0 + 1e-6


def test_gate_extremes_keep_or_replace_state():
    gru = m.ConvGRU(hidden_dim=3, input_dim=2)
    with torch.no_grad():
        for p in gru.parameters():
            p.zero_()
        gru.convz.bias.fill_(-50.0)  # z = 0: 상태 유지
    h, x = torch.tanh(rand(0, 1, 3, 3, 3)), rand(1, 1, 2, 3, 3)
    assert torch.allclose(gru(h, x), h, atol=1e-6)
    with torch.no_grad():
        gru.convz.bias.fill_(50.0)  # z = 1: 후보로 교체(가중치 0이므로 tanh(0) = 0)
    assert torch.allclose(gru(h, x), torch.zeros_like(h), atol=1e-6)


def _support(gru, hd, idim, h_nonzero):
    """한 화소의 입력만 바꿨을 때 출력이 변하는 영역의 크기(높이, 너비)."""
    g = torch.Generator().manual_seed(3)
    h = torch.tanh(torch.randn(1, hd, 17, 17, generator=g)) if h_nonzero else torch.zeros(1, hd, 17, 17)
    x = torch.zeros(1, idim, 17, 17)
    base = gru(h, x)
    x2 = x.clone()
    x2[0, :, 8, 8] = 1.0
    diff = (gru(h, x2) - base).abs().amax(1)[0] > 1e-9
    ys, xs = torch.nonzero(diff, as_tuple=True)
    return (ys.max() - ys.min() + 1).item(), (xs.max() - xs.min() + 1).item()


def test_receptive_fields_of_one_gru_step():
    """재설정 게이트 경로(r * h를 다시 합성곱) 때문에 상태가 0이 아니면 영향 범위가 커널의 2배 - 1이다.
    3x3 -> 5x5, (1x5 다음 5x1) -> 9x9. 상태가 0이면 각각 3x3, 9x5."""
    torch.manual_seed(0)
    assert _support(m.ConvGRU(4, 3), 4, 3, False) == (3, 3)
    assert _support(m.ConvGRU(4, 3), 4, 3, True) == (5, 5)
    assert _support(m.SepConvGRU(4, 3), 4, 3, False) == (9, 5)
    assert _support(m.SepConvGRU(4, 3), 4, 3, True) == (9, 9)


def test_gru_parameter_counts_sep_vs_3x3_vs_5x5():
    hd, idim = 128, 256
    p3 = m.count_params(m.ConvGRU(hd, idim))
    ps = m.count_params(m.SepConvGRU(hd, idim))
    assert p3 == 3 * ((hd + idim) * hd * 9 + hd)
    assert ps == 6 * ((hd + idim) * hd * 5 + hd)
    p5 = 3 * ((hd + idim) * hd * 25 + hd)
    assert p3 < ps < p5 / 2  # 5x5 전체 합성곱의 절반 이하 비용으로 5x5를 덮는다


def test_update_block_shapes_and_zero_flow_input_channels():
    torch.manual_seed(0)
    ub = m.UpdateBlock(4, 4, 128, "sep", True).eval()
    net, inp = torch.tanh(rand(0, 1, 128, 6, 8)), torch.relu(rand(1, 1, 128, 6, 8))
    corr = rand(2, 1, 324, 6, 8)
    net2, mask, delta = ub(net, inp, corr, torch.zeros(1, 2, 6, 8))
    assert net2.shape == net.shape and mask.shape == (1, 576, 6, 8) and delta.shape == (1, 2, 6, 8)


# ------------------------------------------------------------ 볼록 업샘플

def test_convex_upsample_constant_flow_is_scaled_by_8():
    flow = torch.zeros(1, 2, 4, 5)
    flow[:, 0], flow[:, 1] = 1.5, -2.0
    up = m.convex_upsample(flow, rand(0, 1, 576, 4, 5))
    inner = up[:, :, 8:-8, 8:-8]  # 가장자리는 zeros 패딩 이웃이 섞인다
    assert up.shape == (1, 2, 32, 40)
    assert torch.allclose(inner[:, 0], torch.full_like(inner[:, 0], 12.0), atol=1e-4)
    assert torch.allclose(inner[:, 1], torch.full_like(inner[:, 1], -16.0), atol=1e-4)


def test_convex_upsample_is_convex_combination_and_uniform_mask_is_box_mean():
    flow = rand(3, 1, 2, 5, 5)
    up = m.convex_upsample(flow, rand(4, 1, 576, 5, 5) * 5)
    lo = F.max_pool2d(-(8 * flow), 3, stride=1, padding=1)
    hi = F.max_pool2d(8 * flow, 3, stride=1, padding=1)
    # 가장자리의 0 패딩 때문에 구간에 0이 포함된다: 볼록 결합은 [min(0, ·), max(0, ·)] 안에 든다
    lo_b, hi_b = torch.minimum(-lo, torch.zeros(())), torch.maximum(hi, torch.zeros(()))
    lo_u = F.interpolate(lo_b, scale_factor=8, mode="nearest")
    hi_u = F.interpolate(hi_b, scale_factor=8, mode="nearest")
    assert (up >= lo_u - 1e-4).all() and (up <= hi_u + 1e-4).all()
    uni = m.convex_upsample(flow, torch.zeros(1, 576, 5, 5))
    box = F.avg_pool2d(F.pad(8 * flow, (1, 1, 1, 1)), 3, stride=1)  # 3x3 상자 평균(0 패딩)
    assert torch.allclose(uni[:, :, ::8, ::8], box, atol=1e-4)
    assert torch.allclose(uni[:, :, 3::8, 5::8], box, atol=1e-4)  # 하위 위치와 무관


# ------------------------------------------------------------ 반복 루프

def _toy_run(detach=True, iters=3, flow_init=None, seed=0):
    torch.manual_seed(seed)
    ub = m.UpdateBlock(4, 4, 128, "sep", True).eval()
    f1, f2 = feats(seed, d=16, h=8, w=8)
    net, inp = torch.tanh(rand(5, 1, 128, 8, 8)), torch.relu(rand(6, 1, 128, 8, 8))
    return m.raft_iterations(f1, f2, net, inp, ub, iters=iters, flow_init=flow_init, detach=detach), (f1, f2, net, inp, ub)


def test_iteration_outputs_shapes_and_flow_is_sum_of_deltas():
    (lows, ups, corrs), _ = _toy_run(iters=3)
    assert len(lows) == 3 and ups[-1].shape == (1, 2, 64, 64) and corrs[0].shape == (1, 324, 8, 8)
    assert not torch.allclose(lows[0], lows[1])


def test_first_iteration_lookup_at_zero_flow_is_centered_on_the_same_pixel():
    (lows, ups, corrs), (f1, f2, *_ ) = _toy_run(iters=1)
    c = m.all_pairs_corr(f1, f2)
    center = corrs[0][0, 40]  # 레벨 0의 가운데 칸
    assert center[2, 3].item() == pytest.approx(float(c[0, 2, 3, 2, 3]), abs=1e-5)


def test_flow_init_is_added_to_coordinates():
    (a, _, ca), _ = _toy_run(iters=1)
    init = torch.zeros(1, 2, 8, 8)
    init[:, 0] = 1.0
    (_, _, cb), _ = _toy_run(iters=1, flow_init=init)
    # 초기 흐름 x = +1이면 첫 색인 가운데 칸은 (x+1) 위치의 상관값이다
    f1, f2 = feats(0, d=16, h=8, w=8)
    c = m.all_pairs_corr(f1, f2)
    assert cb[0][0, 40, 2, 3].item() == pytest.approx(float(c[0, 2, 3, 2, 4]), abs=1e-5)


def test_detach_makes_flow_init_gradient_zero_and_attach_does_not():
    init = torch.zeros(1, 2, 8, 8, requires_grad=True)
    (lows, _, _), _ = _toy_run(detach=True, iters=3, flow_init=init)
    g, = torch.autograd.grad(lows[-1].sum(), init, allow_unused=True)
    assert g is None or g.abs().max() == 0  # coords1.detach()가 모든 경로를 끊는다
    init2 = torch.zeros(1, 2, 8, 8, requires_grad=True)
    (lows2, _, _), _ = _toy_run(detach=False, iters=3, flow_init=init2)
    g2, = torch.autograd.grad(lows2[-1].sum(), init2)
    assert g2.abs().max() > 0


def test_detach_still_passes_gradient_to_features_through_corr_values():
    (lows, _, _), (f1, f2, net, inp, ub) = _toy_run(detach=True, iters=2)
    f2g = f2.clone().requires_grad_(True)
    lows2 = m.raft_iterations(f1, f2g, net, inp, ub, iters=2)[0]
    g, = torch.autograd.grad(lows2[-1].sum(), f2g)
    assert g.abs().max() > 0


def test_weight_tying_parameter_count_independent_of_iterations():
    ub = m.UpdateBlock(4, 4, 128, "sep", True)
    n = m.count_params(ub)
    _toy_run(iters=2)
    _toy_run(iters=5)
    assert m.count_params(ub) == n


# ------------------------------------------------------------ 손실(식 7)

def test_gamma_weights_and_sum():
    w = m.gamma_weights(12, 0.8)
    assert w[-1] == 1.0 and w[0] == pytest.approx(0.8 ** 11)
    assert sum(w) == pytest.approx((1 - 0.8 ** 12) / 0.2)  # 4.656
    assert w[-1] / sum(w) == pytest.approx(0.2148, abs=1e-3)


def test_sequence_loss_paper_equals_manual_sum():
    gt = rand(0, 1, 2, 4, 4)
    preds = [gt + 1.0, gt + 0.5, gt - 0.25]
    expect = 0.8 ** 2 * 32 * 1.0 + 0.8 * 32 * 0.5 + 32 * 0.25
    assert m.sequence_loss_paper(preds, gt).item() == pytest.approx(expect, rel=1e-5)


def test_code_loss_divides_by_all_pixels_not_valid_pixels():
    """공식 코드의 마스크 평균은 유효 화소가 절반이면 '유효 화소 평균'의 절반이 된다(KITTI처럼 정답이 성긴 데이터)."""
    gt = torch.zeros(1, 2, 4, 4)
    pred = [torch.ones_like(gt)]
    valid = torch.zeros(1, 4, 4)
    valid[:, :2] = 1.0
    assert m.sequence_loss_code(pred, gt, valid).item() == pytest.approx(0.5)
    assert m.sequence_loss_code(pred, gt, torch.ones(1, 4, 4)).item() == pytest.approx(1.0)


def test_code_loss_excludes_flow_magnitudes_over_400():
    gt = torch.zeros(1, 2, 2, 2)
    gt[:, 0, 0, 0] = 500.0
    pred = [gt + 1.0]
    assert m.sequence_loss_code(pred, gt, torch.ones(1, 2, 2)).item() == pytest.approx(0.75)


# ------------------------------------------------------------ 파라미터 수

def test_param_counts_match_paper_with_code_widths_not_fig7_widths():
    code, enc_code, upd = m.raft_param_count((64, 96, 128), "sep", with_mask=False)
    fig7, _, _ = m.raft_param_count((64, 128, 192), "sep", with_mask=False)
    assert code / 1e6 == pytest.approx(4.81, abs=0.01)  # 논문: 4.8M
    assert fig7 / 1e6 == pytest.approx(6.63, abs=0.01)  # 그림 7의 폭이면 4.8M이 아님
    assert upd / 1e6 == pytest.approx(2.68, abs=0.01)  # 본문 '2.7M 갱신 연산자'
    with_mask, _, _ = m.raft_param_count((64, 96, 128), "sep", with_mask=True)
    assert with_mask / 1e6 == pytest.approx(5.26, abs=0.01)  # 논문: 5.3M(볼록 업샘플 포함)


def test_table2_tying_row_matches_3x3_gru_not_sep_gru():
    tied3, enc, upd3 = m.raft_param_count((64, 96, 128), "conv", False)
    untied3 = enc + 12 * upd3
    untied_sep = m.raft_param_count((64, 96, 128), "sep", False, copies=12)[0]
    assert untied3 / 1e6 == pytest.approx(32.5, abs=0.1)  # 표 2: 32.5M
    assert untied_sep / 1e6 == pytest.approx(34.3, abs=0.1)
    assert tied3 / 1e6 == pytest.approx(4.67, abs=0.01)  # 같은 표의 '4.8M'은 sep 쪽 값


def test_table2_radius_rows_param_counts():
    got = [m.raft_param_count(radius=r, with_mask=False)[0] / 1e6 for r in (0, 1, 2, 4)]
    assert [round(x, 1) for x in got] == [4.7, 4.7, 4.8, 4.8]  # 표 2


def test_encoder_output_is_one_eighth_resolution():
    enc = m.BasicEncoder(256, "instance").eval()
    assert enc(torch.zeros(1, 3, 64, 80)).shape == (1, 256, 8, 10)


# ------------------------------------------------------------ 메모리·연산량 산술

def test_all_pairs_memory_is_quadratic_in_pixels():
    h, w = m.feature_grid(436, 1024)
    assert (h, w) == (55, 128)  # 436을 8의 배수 440으로 채움
    b1 = m.volume_elems(h, w)[0]
    b2 = m.volume_elems(2 * h, 2 * w)[0]
    assert b2 == 16 * b1  # 해상도 두 배 -> 화소 4배 -> 볼륨 16배


def test_1080p_volume_fits_a_1080ti():
    assert m.feature_grid(1080, 1920) == (135, 240)  # InputPadder는 8의 배수로만 채움
    h, w = m.feature_grid(1088, 1920)  # 논문이 쓴 1088x1920
    assert (h, w) == (136, 240) and h * w == 32640
    base, total = m.volume_elems(h, w)
    assert base * 4 / 1e9 == pytest.approx(4.26, abs=0.01)  # GB, fp32
    assert total * 4 / 2 ** 30 == pytest.approx(5.27, abs=0.01)  # GiB, 피라미드 포함
    assert total * 4 / 1e9 < 11.0  # 1080Ti 11 GB 안


def test_same_pixel_count_as_waft_quarter_resolution():
    """WAFT 03의 1/4 해상도 행(544x960의 1/4 = 136x240)과 RAFT 1080p의 1/8 격자는 같은 화소 수다."""
    assert m.feature_grid(1088, 1920) == (544 // 4, 960 // 4)


def test_corr_time_fraction_and_macs():
    assert 95 / 550 == pytest.approx(0.173, abs=1e-3)  # §4.5의 '95 ms / 550 ms', §3.2의 17%
    macs = m.corr_macs(136, 240, 256)
    assert macs == 32640 ** 2 * 256 and macs / 1e12 == pytest.approx(0.273, abs=1e-3)


def test_on_the_fly_has_fewer_macs_than_all_pairs_at_realistic_sizes():
    n_ap = m.corr_macs(136, 240, 256)
    n_otf = m.on_the_fly_macs(136, 240, 256, iters=12)
    assert n_otf < n_ap / 5
    # 손익분기 화소 수 N* = iters * levels * (2r+1)^2: 이보다 큰 격자에서는 O(NM)이 연산이 적다
    assert 12 * 4 * 81 == 3888


# ------------------------------------------------------------ 토이: 레벨별 argmax 읽기(학습 없음)

@pytest.mark.parametrize("dx", [-4, -2, 0, 1, 3, 4])
def test_level0_argmax_is_exact_inside_radius(dx):
    f1, f2 = m.shifted_pair(0, 16, 48, 2.0, dx)
    est = m.level_argmax_dx(f1, f2)[0]
    x0 = max(dx, 0) + 8
    x1 = 48 - 8 + min(dx, 0)
    assert (est[8:40, x0:x1] == dx).float().mean().item() == 1.0


@pytest.mark.parametrize("dx", [5, 6, 8])
def test_level0_fails_outside_radius_and_level1_reaches_with_one_cell_error(dx):
    f1, f2 = m.shifted_pair(0, 16, 48, 2.0, dx)
    est = m.level_argmax_dx(f1, f2)
    sl = (slice(8, 40), slice(dx + 4, 40))
    assert (est[0][sl] == dx).float().mean().item() == 0.0  # 창 밖이라 정답을 낼 수 없다
    assert ((est[1][sl] - dx).abs() <= 2).float().mean().item() >= 0.99  # 레벨 1은 2칸 단위라 오차 한 칸(2)
