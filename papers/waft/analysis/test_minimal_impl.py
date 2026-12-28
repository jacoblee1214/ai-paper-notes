"""minimal_impl.py 성질 검사. 학습 없음, 작은 텐서, CPU."""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as M  # noqa: E402


def rand_feat(seed=0, b=1, c=5, h=12, w=16):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, c, h, w, generator=g)


def rand_flow(seed=1, b=1, h=12, w=16, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(b, 2, h, w, generator=g) - 0.5) * 2 * scale


# ---------------------------------------------------------------- 워핑: 항등·이동
@pytest.mark.parametrize("impl", [M.warp_gather, M.warp_grid_sample])
def test_identity_flow_restores_feature(impl):
    f = rand_feat()
    out = impl(f, torch.zeros(1, 2, 12, 16))
    assert torch.allclose(out, f, atol=1e-6)


def test_identity_gather_is_bitwise_exact():
    f = rand_feat()
    assert torch.equal(M.warp_gather(f, torch.zeros(1, 2, 12, 16)), f)


def test_gather_matches_grid_sample_zeros_with_outside_points():
    f, flow = rand_feat(), rand_flow(scale=20.0)  # 많은 점이 밖으로 나감
    a, b = M.warp_gather(f, flow), M.warp_grid_sample(f, flow)
    assert torch.allclose(a, b, atol=1e-5)
    assert (M.inside_fraction(flow) == 0).any()


def test_gather_matches_grid_sample_border():
    f, flow = rand_feat(), rand_flow(scale=20.0)
    a = M.warp_gather(f, flow, padding="border")
    b = M.warp_grid_sample(f, flow, padding_mode="border")
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("dx,dy", [(1, 0), (0, 2), (-3, 1), (4, -2)])
def test_integer_flow_is_shift_with_zero_fill(dx, dy):
    f = rand_feat()
    flow = torch.zeros(1, 2, 12, 16)
    flow[:, 0], flow[:, 1] = dx, dy
    out = M.warp_gather(f, flow)
    h, w = 12, 16
    for y in range(h):
        for x in range(w):
            sx, sy = x + dx, y + dy
            ref = f[0, :, sy, sx] if 0 <= sx < w and 0 <= sy < h else torch.zeros(5)
            assert torch.allclose(out[0, :, y, x], ref, atol=1e-6)


def test_affine_feature_is_reproduced_exactly_inside():
    """bilinear 보간은 x, y 에 대해 1차 함수를 정확히 복원한다."""
    h, w = 12, 16
    c = M.coords_grid(h, w)
    f = torch.stack([2.0 * c[0] - 0.5 * c[1] + 3.0, -c[0] + 4.0 * c[1]])[None]
    flow = rand_flow(scale=2.5)
    out = M.warp_gather(f, flow)
    p = c[None] + flow
    ref = torch.stack([2.0 * p[:, 0] - 0.5 * p[:, 1] + 3.0, -p[:, 0] + 4.0 * p[:, 1]], 1)
    inside = M.inside_fraction(flow).bool()[:, None].expand_as(out)
    assert inside.sum() > 0
    assert torch.allclose(out[inside], ref[inside], atol=1e-4)


def test_warp_is_linear_in_features():
    f, g = rand_feat(0), rand_feat(1)
    flow = rand_flow()
    lhs = M.warp_gather(2.0 * f - 3.0 * g, flow)
    rhs = 2.0 * M.warp_gather(f, flow) - 3.0 * M.warp_gather(g, flow)
    assert torch.allclose(lhs, rhs, atol=1e-5)


def test_flow_gradient_equals_feature_gradient():
    """autograd 한 번: affine 특징에서 d Warp / d flow_x = a 이다(WAFT 코드는 좌표를 detach하므로 이 경로는 학습에 쓰이지 않는다)."""
    h, w = 12, 16
    c = M.coords_grid(h, w)
    f = (2.0 * c[0] - 0.5 * c[1])[None, None]
    flow = torch.full((1, 2, h, w), 0.3, requires_grad=True)
    out = M.warp_grid_sample(f, flow)
    out[..., 3:9, 3:12].sum().backward()
    assert torch.allclose(flow.grad[0, 0, 3:9, 3:12], torch.full((6, 9), 2.0), atol=1e-4)
    assert torch.allclose(flow.grad[0, 1, 3:9, 3:12], torch.full((6, 9), -0.5), atol=1e-4)


# ---------------------------------------------------------------- 워핑: 경계
def test_boundary_zeros_blends_with_zero_and_border_clamps():
    f = torch.full((1, 1, 6, 8), 5.0)
    flow = torch.zeros(1, 2, 6, 8)
    flow[:, 0] = 0.5  # 마지막 열은 x = W-0.5 에서 뽑음: 절반이 밖
    z = M.warp_gather(f, flow, "zeros")
    b = M.warp_gather(f, flow, "border")
    assert torch.allclose(z[0, 0, :, -1], torch.full((6,), 2.5))
    assert torch.allclose(z[0, 0, :, :-1], torch.full((6, 7), 5.0))
    assert torch.allclose(b[0, 0], torch.full((6, 8), 5.0))


def test_far_outside_is_exactly_zero_for_zeros_padding_only():
    f = rand_feat() + 10.0
    flow = torch.zeros(1, 2, 12, 16)
    flow[:, 0] = 40.0
    assert M.warp_gather(f, flow, "zeros").abs().max() == 0
    assert M.warp_gather(f, flow, "border").abs().min() > 5.0


def test_integer_round_trip_loses_exactly_the_strip_that_left_the_image():
    """+d 로 워핑한 뒤 -d 로 워핑하면 d 폭의 띠(f[0:3])는 0 으로 사라진다. 워핑은 가역이 아니다."""
    f = rand_feat()
    dx = 3
    fwd = torch.zeros(1, 2, 12, 16)
    fwd[:, 0] = dx
    once = M.warp_gather(f, fwd)       # once[x] = f[x+3], x+3<16 만 유효
    back = M.warp_gather(once, -fwd)   # back[x] = once[x-3] = f[x]  (x>=3). 원래 f[0:3] 은 첫 워핑에서 사라졌다
    assert torch.allclose(back[..., 3:], f[..., 3:], atol=1e-6)
    assert back[..., :3].abs().max() == 0 and f[..., :3].abs().max() > 0


def test_many_to_one_flow_collapses_features():
    """모든 화소가 같은 점을 가리키면 워핑 결과가 상수가 된다(정보는 대응점 하나뿐)."""
    f = rand_feat()
    c = M.coords_grid(12, 16)
    flow = (torch.tensor([7.0, 4.0]).view(2, 1, 1) - c)[None]
    out = M.warp_gather(f, flow)
    assert torch.allclose(out, f[:, :, 4:5, 7:8].expand_as(out), atol=1e-5)


# ---------------------------------------------------------------- 상관 볼륨
def test_full_volume_shape_and_values():
    f1, f2 = rand_feat(0), rand_feat(1)
    v = M.full_cost_volume(f1, f2)
    assert v.shape == (1, 12, 16, 12, 16)
    assert torch.allclose(v[0, 3, 5, 7, 2], (f1[0, :, 3, 5] * f2[0, :, 7, 2]).sum(), atol=1e-5)


def test_normalized_volume_scales_by_sqrt_d():
    f1, f2 = rand_feat(0), rand_feat(1)
    assert torch.allclose(M.full_cost_volume(f1, f2, True) * math.sqrt(5), M.full_cost_volume(f1, f2), atol=1e-5)


def test_lookup_from_full_volume_equals_on_the_fly():
    """내적과 선형 보간(경계 밖 0)은 교환되므로 RAFT식 룩업 = 볼륨 없는 룩업이다."""
    f1, f2 = rand_feat(0), rand_feat(1)
    flow = rand_flow(scale=6.0)
    vol = M.full_cost_volume(f1, f2)
    a = M.partial_lookup_from_volume(vol, flow, 2)
    b = M.partial_lookup_on_the_fly(f1, f2, flow, 2)
    assert a.shape == (1, 25, 12, 16)
    assert torch.allclose(a, b, atol=1e-4)


def test_center_tap_of_partial_volume_is_dot_with_warped_feature():
    """워핑은 부분 상관 볼륨의 중심 한 칸을 채널 내적하기 전의 값이다: V_par[center] = <F1, Warp(f)>."""
    f1, f2 = rand_feat(0), rand_feat(1)
    flow = rand_flow()
    v = M.partial_lookup_on_the_fly(f1, f2, flow, 3)
    center = (f1 * M.warp_gather(f2, flow)).sum(1)
    assert torch.allclose(v[:, 24], center, atol=1e-5)  # (2*3+1)^2 = 49, 중심 인덱스 24


def test_partial_volume_loses_channel_information_that_warp_keeps():
    """부분 룩업은 d 채널을 스칼라로 합친다. 서로 다른 두 특징이 같은 상관을 낼 수 있다(직교 방향 회전)."""
    f1 = torch.zeros(1, 2, 4, 4)
    f1[:, 0] = 1.0
    f2a, f2b = torch.zeros_like(f1), torch.zeros_like(f1)
    f2a[:, 0], f2a[:, 1] = 1.0, 0.0
    f2b[:, 0], f2b[:, 1] = 1.0, 3.0   # 두 번째 채널만 다름
    flow = torch.zeros(1, 2, 4, 4)
    va = M.partial_lookup_on_the_fly(f1, f2a, flow, 0)
    vb = M.partial_lookup_on_the_fly(f1, f2b, flow, 0)
    assert torch.allclose(va, vb)
    assert not torch.allclose(M.warp_gather(f2a, flow), M.warp_gather(f2b, flow))


# ---------------------------------------------------------------- 산술
def test_partial_channels_is_2r_plus_1_squared_not_r_squared():
    assert M.partial_channels(4) == 81 and M.partial_channels(4) != 4 ** 2
    assert M.partial_channels(0) == 1


def test_pyramid_factor_four_levels():
    assert M.pyramid_factor(4) == pytest.approx(1 + 1 / 4 + 1 / 16 + 1 / 64)


def test_pixel_counts_for_544x960():
    s8, s4, s2 = (M.resolution_stats(544, 960, s, 64) for s in (8, 4, 2))
    assert (s8["n_pixels"], s4["n_pixels"], s2["n_pixels"]) == (68 * 120, 136 * 240, 272 * 480)


def test_full_volume_grows_16x_per_halved_stride():
    a, b = M.resolution_stats(544, 960, 8, 64), M.resolution_stats(544, 960, 4, 64)
    assert b["full_elems"] == 16 * a["full_elems"]
    assert b["lookup_out_bytes"] == 4 * a["lookup_out_bytes"]
    assert b["warp_out_bytes"] == 4 * a["warp_out_bytes"]


def test_full_volume_fp32_gib_values():
    gib = 2 ** 30
    s = {k: M.resolution_stats(544, 960, k, 64) for k in (8, 4, 2)}
    assert s[8]["full_bytes"] / gib == pytest.approx(0.248, abs=0.002)
    assert s[4]["full_bytes"] / gib == pytest.approx(3.97, abs=0.01)
    assert s[2]["full_bytes"] / gib == pytest.approx(63.5, abs=0.2)


def test_unfold_storage_is_81_windows_of_features():
    s = M.resolution_stats(544, 960, 8, 256)
    assert s["unfold_bytes"] == 8160 * 81 * 256 * 4
    assert s["unfold_bytes"] / 2 ** 30 == pytest.approx(0.63, abs=0.01)


def test_warp_vs_lookup_macs_ratio_is_independent_of_resolution():
    for stride in (8, 4, 2):
        s = M.resolution_stats(544, 960, stride, 64)
        assert s["lookup_macs"] / s["warp_macs"] == pytest.approx(4 * 81 / 4)


def test_warp_at_half_resolution_output_vs_lookup_at_eighth():
    """워핑(1/2, d=64)의 반복당 출력 원소는 부분 룩업(1/8, 324채널)의  약 3.2배다."""
    w2 = M.resolution_stats(544, 960, 2, 64)["warp_out_bytes"]
    l8 = M.resolution_stats(544, 960, 8, 64)["lookup_out_bytes"]
    assert w2 / l8 == pytest.approx(16 * 64 / 324)


def test_vit_tokens_patch8_on_half_resolution_features():
    n, stride = M.vit_tokens(544, 960, 2, 8)
    assert (n, stride) == (34 * 60, 16)


# ---------------------------------------------------------------- 포착 범위 토이
def test_smooth_field_is_unit_variance_and_deterministic():
    a, b = M.smooth_field(0, 4, 40, 2.0), M.smooth_field(0, 4, 40, 2.0)
    assert torch.equal(a, b)
    assert a.std((1, 2)).sub(1).abs().max() < 1e-4


def test_shifted_pair_matches_true_shift():
    f1, f2 = M.shifted_pair(0, 4, 40, 2.0, 3, -2)
    # F2(p + D) = F1(p)
    assert torch.allclose(f2[0, :, 10 - 2, 10 + 3], f1[0, :, 10, 10])


def test_gauss_newton_converges_for_small_displacement_smooth_features():
    f1, f2 = M.shifted_pair(0, 8, 48, 3.0, 1, 1)
    flow = M.iterate_warp_flow(f1, f2, iters=5)
    ok = M.interior_mask(48, 1, 1, 8)
    err = (flow[0] - torch.tensor([1.0, 1.0]).view(2, 1, 1)).norm(dim=0)[ok]
    assert err.median() < 0.05


def test_gauss_newton_fails_beyond_correlation_length_but_cost_volume_does_not():
    """특징 상관 길이(sigma 1.5)에 비해 큰 변위 5: 워핑 단독 선형 읽기는 중앙 오차 1 이상, 반지름 6 부분 볼륨 argmax는 정확하다."""
    f1, f2 = M.shifted_pair(0, 8, 48, 1.5, 5, 0)
    ok = M.interior_mask(48, 5, 0, 8)
    flow = M.iterate_warp_flow(f1, f2, iters=5)
    err = (flow[0] - torch.tensor([5.0, 0.0]).view(2, 1, 1)).norm(dim=0)[ok]
    assert err.median() > 1.0
    am = M.cost_volume_argmax_flow(f1, f2, 6)
    exact = ((am[0] - torch.tensor([5.0, 0.0]).view(2, 1, 1)).abs().sum(0) == 0)[ok].float().mean()
    assert exact > 0.95


def test_cost_volume_argmax_cannot_represent_displacement_outside_radius():
    f1, f2 = M.shifted_pair(0, 8, 48, 1.5, 6, 0)
    ok = M.interior_mask(48, 6, 0, 8)
    am = M.cost_volume_argmax_flow(f1, f2, 4)
    exact = ((am[0] - torch.tensor([6.0, 0.0]).view(2, 1, 1)).abs().sum(0) == 0)[ok].float().mean()
    assert exact == 0.0
