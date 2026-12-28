"""minimal_impl.py의 성질 테스트. 학습 없음, CPU, float64.

실행: python3 -m pytest analysis/test_minimal_impl.py -q
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as m  # noqa: E402

torch.set_default_dtype(torch.float64)


def rand_unit_quat(n, gen):
    q = torch.randn(n, 4, generator=gen)
    return q / q.norm(dim=-1, keepdim=True)


def make_cam(W, H, fx=60.0, yaw=0.15):
    c, s = math.cos(yaw), math.sin(yaw)
    Wrot = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return dict(Wrot=Wrot, tcam=torch.tensor([0.1, -0.05, 0.0]), fx=fx, fy=fx, cx=W / 2, cy=H / 2)


def make_scene(n, gen, spread=0.8, depth=(3.0, 6.0), scale=(0.08, 0.25)):
    means = torch.stack(
        [
            (torch.rand(n, generator=gen) - 0.5) * 2 * spread,
            (torch.rand(n, generator=gen) - 0.5) * 2 * spread,
            depth[0] + (depth[1] - depth[0]) * torch.rand(n, generator=gen),
        ],
        dim=-1,
    )
    scales = scale[0] + (scale[1] - scale[0]) * torch.rand(n, 3, generator=gen)
    quats = rand_unit_quat(n, gen)
    opacity = 0.3 + 0.6 * torch.rand(n, generator=gen)
    colors = torch.rand(n, 3, generator=gen)
    return means, scales, quats, opacity, colors


# ------------------------------------------------------------------ 공분산 (식 6)


def test_covariance_is_symmetric_psd_with_expected_spectrum():
    g = torch.Generator().manual_seed(0)
    s = 0.05 + torch.rand(40, 3, generator=g)
    q = rand_unit_quat(40, g)
    S = m.covariance_3d(s, q)
    assert torch.allclose(S, S.transpose(-1, -2), atol=1e-14)
    ev = torch.linalg.eigvalsh(S)
    assert ev.min() > 0
    assert torch.allclose(ev, torch.sort(s**2, dim=-1).values, atol=1e-12)  # 고유값 = s^2
    assert torch.allclose(torch.linalg.det(S), (s**2).prod(-1), rtol=1e-10)
    R = m.quat_to_rotmat(q)
    assert torch.allclose(R @ R.transpose(-1, -2), torch.eye(3).expand(40, 3, 3), atol=1e-12)
    assert torch.allclose(torch.linalg.det(R), torch.ones(40), atol=1e-12)
    # 열 k가 s_k^2에 대응하는 고유벡터: Sigma r_k = s_k^2 r_k
    for k in range(3):
        rk = R[:, :, k]
        assert torch.allclose((S @ rk[..., None]).squeeze(-1), (s[:, k] ** 2)[:, None] * rk, atol=1e-12)


def test_quaternion_normalization_matters_for_shape_not_for_psd():
    g = torch.Generator().manual_seed(1)
    s = 0.1 + torch.rand(10, 3, generator=g)
    q = rand_unit_quat(10, g)
    S = m.covariance_3d(s, q)
    assert torch.allclose(m.covariance_3d(s, 3.7 * q), S, atol=1e-12)  # 크기 불변
    assert torch.allclose(m.covariance_3d(s, -q), S, atol=1e-12)  # 부호 불변
    # CUDA computeCov3D처럼 정규화를 건너뛰면: 여전히 PSD(M M^T 형태)이지만 R이 직교가 아니라 모양이 틀린다
    S_bad = m.covariance_3d(s, 3.7 * q, normalize=False)
    assert torch.linalg.eigvalsh(S_bad).min() > -1e-12
    assert not torch.allclose(S_bad, S, atol=1e-3)
    ev_bad = torch.linalg.eigvalsh(S_bad)
    assert not torch.allclose(ev_bad, torch.sort(s**2, dim=-1).values, rtol=1e-2)


def test_free_sigma_update_can_break_psd_but_factored_parameters_cannot():
    """4절의 동기: Sigma를 직접 갱신하면 양의 준정부호가 깨질 수 있고 (s, q)는 어떤 갱신에도 안 깨진다.
    (갱신 규칙 없이 고정 시드의 무작위 섭동으로만 확인한다.)"""
    g = torch.Generator().manual_seed(2)
    s = 0.1 + torch.rand(200, 3, generator=g) * 0.4
    q = rand_unit_quat(200, g)
    S = m.covariance_3d(s, q)
    N = torch.randn(200, 3, 3, generator=g)
    N = 0.5 * (N + N.transpose(-1, -2)) * 0.15
    broken = (torch.linalg.eigvalsh(S + N).min(dim=-1).values < 0).float().mean().item()
    assert broken > 0.2  # 이 크기의 섭동에서는 상당수가 음의 고유값을 갖는다
    s2 = s + 0.3 * torch.randn(200, 3, generator=g)  # 스케일이 음수가 되어도 S S^T는 PSD이다
    q2 = q + 0.5 * torch.randn(200, 4, generator=g)
    S2 = m.covariance_3d(s2, q2)
    assert torch.linalg.eigvalsh(S2).min() > -1e-12


def test_dSigma_ds_matches_closed_form_2_s_k_r_k_r_kT():
    g = torch.Generator().manual_seed(3)
    s = (0.1 + torch.rand(3, generator=g)).requires_grad_(True)
    q = rand_unit_quat(1, g)[0]
    R = m.quat_to_rotmat(q)
    for k in range(3):
        grads = []
        for a in range(3):
            for b in range(3):
                (gk,) = torch.autograd.grad(m.covariance_3d(s, q)[a, b], s, retain_graph=True)
                grads.append(gk[k])
        auto = torch.stack(grads).reshape(3, 3)
        closed = 2 * s[k].detach() * torch.outer(R[:, k], R[:, k])
        assert torch.allclose(auto, closed, atol=1e-12)


def paper_dM_dq(q, s):
    """부록 A 식 (11)을 옮긴 것. (r, i, j, k) = q[0..3], (sx, sy, sz) = s."""
    r, i, j, k = q.tolist()
    sx, sy, sz = s.tolist()
    t = torch.tensor
    dr = 2 * t([[0, -sy * k, sz * j], [sx * k, 0, -sz * i], [-sx * j, sy * i, 0]])
    di = 2 * t([[0, sy * j, sz * k], [sx * j, -2 * sy * i, -sz * r], [sx * k, sy * r, -2 * sz * i]])
    dj = 2 * t([[-2 * sx * j, sy * i, sz * r], [sx * i, 0, sz * k], [-sx * r, sy * k, -2 * sz * j]])
    dk = 2 * t([[-2 * sx * k, -sy * r, sz * i], [sx * r, -2 * sy * k, sz * j], [sx * i, sy * j, 0]])
    return torch.stack([dr, di, dj, dk])


def test_paper_appendix_eq11_dM_dq_matches_autograd_of_unnormalized_rotation():
    g = torch.Generator().manual_seed(4)
    q = (rand_unit_quat(1, g)[0] * 0.9).requires_grad_(True)  # 일부러 단위가 아닌 q: 식 (10)의 R(q)는 정규화를 안 한다
    s = 0.1 + torch.rand(3, generator=g)
    jac = torch.autograd.functional.jacobian(lambda qq: m.scaled_rotation(s, qq, normalize=False), q)
    auto = jac.permute(2, 0, 1)  # (4, 3, 3): dM/dq_c
    assert torch.allclose(auto, paper_dM_dq(q.detach(), s), atol=1e-12)


def test_paper_dSigmaPrime_dSigma_is_U_a_i_U_b_j():
    g = torch.Generator().manual_seed(5)
    U = torch.randn(2, 3, generator=g)
    Sig = torch.randn(3, 3, generator=g)
    jac = torch.autograd.functional.jacobian(lambda X: U @ X @ U.T, Sig)  # (2,2,3,3)
    expect = torch.einsum("ai,bj->abij", U, U)
    assert torch.allclose(jac, expect, atol=1e-12)


# ------------------------------------------------------------------ 투영 (식 5)


def test_projection_of_isotropic_gaussian_matches_closed_form():
    # 광축 위, 단위 카메라: Sigma' = (f s / z)^2 I
    s, z, f = 0.2, 5.0, 100.0
    cov3d = s * s * torch.eye(3)
    c2, t = m.project_covariance(cov3d, torch.tensor([0.0, 0.0, z]), torch.eye(3), torch.zeros(3), f, f)
    assert torch.allclose(c2, (f * s / z) ** 2 * torch.eye(2), atol=1e-12)
    # 일반 회전 W와 축을 벗어난 점: 등방이면 Sigma' = s^2 J J^T (W 직교)
    g = torch.Generator().manual_seed(6)
    Wr = m.quat_to_rotmat(rand_unit_quat(1, g)[0])
    mean = torch.tensor([0.5, -0.4, 0.0])
    tc = torch.tensor([0.0, 0.0, 6.0]) - mean @ Wr.T
    c2, t = m.project_covariance(cov3d, mean, Wr, tc, f, f)
    J = m.jacobian_perspective(t, f, f)
    assert torch.allclose(c2, s * s * J @ J.T, atol=1e-12)


def test_projected_covariance_is_symmetric_psd():
    g = torch.Generator().manual_seed(7)
    means, scales, quats, _, _ = make_scene(30, g)
    cam = make_cam(64, 64)
    c2, t = m.project_covariance(m.covariance_3d(scales, quats), means, cam["Wrot"], cam["tcam"], 60.0, 60.0)
    assert torch.allclose(c2, c2.transpose(-1, -2), atol=1e-14)
    assert torch.linalg.eigvalsh(c2).min() > 0


def test_orthographic_projection_is_exactly_the_upper_left_block():
    """J = [I 0]이면 z를 적분한 한계분포가 정확히 Sigma의 왼쪽 위 2x2를 공분산으로 갖는 2D Gaussian이다.
    z 적분을 격자로 수치 계산해 비율 exp(-1/2 d^T Sigma'^-1 d)와 비교한다."""
    g = torch.Generator().manual_seed(8)
    s = torch.tensor([0.9, 0.5, 0.3])
    Sig = m.covariance_3d(s, rand_unit_quat(1, g)[0])
    Sp = Sig[:2, :2]
    inv = torch.linalg.inv(Sig)
    zs = torch.linspace(-12, 12, 40001)

    def line_integral(d):
        x = torch.stack([torch.full_like(zs, d[0]), torch.full_like(zs, d[1]), zs], dim=-1)
        return torch.exp(-0.5 * torch.einsum("ni,ij,nj->n", x, inv, x)).sum() * (zs[1] - zs[0])

    I0 = line_integral(torch.zeros(2))
    for d in [torch.tensor([0.4, 0.1]), torch.tensor([-0.8, 0.5]), torch.tensor([1.1, -0.9])]:
        ratio = line_integral(d) / I0
        expect = torch.exp(-0.5 * d @ torch.linalg.inv(Sp) @ d)
        assert abs(ratio - expect) < 1e-6


def test_affine_approximation_error_shrinks_with_scale():
    """원근 투영의 1차 근사(식 5)는 Gaussian이 작아질수록 정확해진다. 결정적 Gauss-Hermite 구적으로 비교."""
    q = torch.tensor([0.8, 0.3, -0.4, 0.3])
    q = q / q.norm()
    mean, f = torch.tensor([0.4, -0.3, 4.0]), 100.0
    nodes, w1 = np.polynomial.hermite_e.hermegauss(9)
    nodes, w1 = torch.tensor(nodes), torch.tensor(w1) / math.sqrt(2 * math.pi)
    grid = torch.stack(torch.meshgrid(nodes, nodes, nodes, indexing="ij"), -1).reshape(-1, 3)
    w = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).reshape(-1)
    errs = []
    for sc in [0.4, 0.2, 0.1, 0.05]:
        cov = m.covariance_3d(torch.tensor([1.0, 0.5, 0.3]) * sc, q)
        c2, _ = m.project_covariance(cov, mean, torch.eye(3), torch.zeros(3), f, f)
        pts = mean + grid @ torch.linalg.cholesky(cov).T
        u = torch.stack([f * pts[:, 0] / pts[:, 2], f * pts[:, 1] / pts[:, 2]], -1)
        mu = (w[:, None] * u).sum(0)
        ex = ((u - mu).T * w) @ (u - mu)
        errs.append(((ex - c2).norm() / ex.norm()).item())
    assert errs[0] > errs[1] > errs[2] > errs[3]
    assert errs[3] < 2e-3 and errs[0] > 1e-2


# ------------------------------------------------------------------ 알파 합성 = NeRF 구적


def test_alpha_compositing_equals_nerf_quadrature():
    g = torch.Generator().manual_seed(10)
    P, N = 6, 25
    sigma = 3 * torch.rand(P, N, generator=g)
    delta = 0.02 + 0.1 * torch.rand(P, N, generator=g)
    color = torch.rand(P, N, 3, generator=g)
    bg = torch.rand(3, generator=g)
    alpha = 1 - torch.exp(-sigma * delta)
    C_a, T_a = m.composite(alpha, color, bg)
    C_n = m.nerf_quadrature(sigma, delta, color, bg)
    assert torch.allclose(C_a, C_n, atol=1e-12)
    assert torch.allclose(T_a, torch.exp(-(sigma * delta).sum(1)), atol=1e-12)  # prod(1 - alpha) = exp(-sum sigma delta)


def test_weights_sum_and_monotone_transmittance():
    g = torch.Generator().manual_seed(11)
    alpha = torch.rand(8, 30, generator=g) * 0.6
    one = torch.ones(8, 30, 1)
    C, T_final = m.composite(alpha, one)  # 색 1이면 C는 가중치 합
    assert torch.allclose(C[:, 0], 1 - T_final, atol=1e-12)
    assert (C[:, 0] <= 1 + 1e-12).all()
    T = torch.cumprod(1 - alpha, dim=1)
    assert (T[:, 1:] <= T[:, :-1] + 1e-15).all()
    # 가중치 합 1 - prod(1 - alpha)는 순서와 무관하다
    perm = torch.randperm(30, generator=g)
    C2, T2 = m.composite(alpha[:, perm], one)
    assert torch.allclose(C2, C, atol=1e-12) and torch.allclose(T2, T_final, atol=1e-12)


def test_constant_density_has_closed_form_independent_of_sample_count():
    sigma0, L, c = 1.7, 2.0, torch.tensor([0.2, 0.5, 0.9])
    for N in [1, 4, 64]:
        sigma = torch.full((1, N), sigma0)
        delta = torch.full((1, N), L / N)
        C, T = m.composite(1 - torch.exp(-sigma * delta), c.expand(1, N, 3))
        assert torch.allclose(C[0], c * (1 - math.exp(-sigma0 * L)), atol=1e-12)
        assert abs(T[0] - math.exp(-sigma0 * L)) < 1e-12


def test_front_to_back_equals_back_to_front():
    g = torch.Generator().manual_seed(12)
    alpha = torch.rand(5, 20, generator=g) * 0.7
    color = torch.rand(20, 3, generator=g)
    bg = torch.rand(3, generator=g)
    C1, _ = m.composite(alpha, color, bg)
    C2 = m.composite_back_to_front(alpha, color, bg)
    assert torch.allclose(C1, C2, atol=1e-12)


def test_two_layer_order_difference_closed_form():
    """C_AB - C_BA = alpha_a alpha_b (c_a - c_b). 총 불투명도는 같고 색만 순서에 따라 달라진다."""
    a, b = 0.6, 0.45
    ca, cb = torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 0.0, 1.0])
    al = torch.tensor([[a, b]])
    C_ab, T_ab = m.composite(al, torch.stack([ca, cb]))
    C_ba, T_ba = m.composite(al.flip(1), torch.stack([cb, ca]))
    assert torch.allclose(C_ab[0] - C_ba[0], a * b * (ca - cb), atol=1e-12)
    assert abs(T_ab[0] - T_ba[0]) < 1e-15


def test_render_sorts_by_depth_and_reversed_order_differs():
    g = torch.Generator().manual_seed(13)
    H = W = 32
    cam = make_cam(W, H)
    means, scales, quats, op, col = make_scene(6, g, spread=0.3, scale=(0.3, 0.5))
    img, T, idx = m.render(means, scales, quats, op, col, cam, H, W)
    assert (m.to_camera(means, cam["Wrot"], cam["tcam"])[idx, 2].diff() >= 0).all()  # 깊이 오름차순
    img_rev, _, _ = m.render(means, scales, quats, op, col, cam, H, W, order=idx.flip(0))
    assert (img - img_rev).abs().max() > 1e-2  # 순서가 바뀌면 결과가 달라진다
    # 순서를 뒤집은 렌더는 같은 alpha를 뒤집어 합성한 것과 같다
    sp = m.prepare_splats(means, scales, quats, op, cam)
    alpha = m.gaussian_alpha(m.make_pixels(H, W), sp["mean2d"][idx], sp["cov2d"][idx], op[idx])
    C_rev, _ = m.composite(alpha.flip(1), col[idx].flip(0))
    assert torch.allclose(C_rev.reshape(H, W, 3), img_rev, atol=1e-12)


def test_code_rules_clamp_skip_and_early_stop():
    # alpha 상한 0.99: 불투명도 1인 단일 Gaussian의 중심 화소에서 T는 0.01
    C, T = m.composite(torch.tensor([[1.0]]), torch.tensor([[1.0, 1.0, 1.0]]), code_rules=True)
    assert abs(T[0] - 0.01) < 1e-12 and abs(C[0, 0] - 0.99) < 1e-12
    # alpha < 1/255는 건너뛴다(T와 C 불변)
    C, T = m.composite(torch.tensor([[0.003]]), torch.tensor([[1.0, 1.0, 1.0]]), code_rules=True)
    assert T[0] == 1.0 and C[0, 0] == 0.0
    # 겹겹이 쌓이면 T는 1e-4 아래로 내려가기 전에 멈춘다(누적 alpha <= 0.9999)
    al = torch.full((1, 40), 0.5)
    C, T = m.composite(al, torch.ones(40, 1), code_rules=True)
    assert T[0] >= 1e-4 and 1 - T[0] <= 0.9999
    assert abs(T[0] - 0.5**13) < 1e-15  # 0.5^13 = 1.22e-4 >= 1e-4, 0.5^14 = 6.1e-5 < 1e-4


def test_gradient_wrt_color_is_the_blending_weight():
    """dC/dc_i = T_i alpha_i (식 2). 렌더 감독이 약한 Gaussian은 T_i alpha_i가 작은 것이다."""
    g = torch.Generator().manual_seed(14)
    alpha = torch.rand(1, 12, generator=g) * 0.7
    c = torch.rand(12, 1, generator=g).requires_grad_(True)
    C, _ = m.composite(alpha, c)
    (grad,) = torch.autograd.grad(C.sum(), c)
    w = torch.cumprod(torch.cat([torch.ones(1, 1), 1 - alpha[:, :-1]], 1), 1) * alpha
    assert torch.allclose(grad[:, 0], w[0], atol=1e-14)


# ------------------------------------------------------------------ 3DGS의 알파는 부피 적분과 다르다


def exact_alpha_profile(tau0, q):
    """Gaussian 밀도 sigma = kappa G의 정사영 광학 깊이는 tau(d) = tau0 exp(-q/2) (q = d^T Sigma'^-1 d).
    정확한 불투명도는 1 - exp(-tau)."""
    return 1 - torch.exp(-tau0 * torch.exp(-0.5 * q))


def test_splat_alpha_profile_is_narrower_than_exact_volume_alpha():
    q = torch.linspace(0, 20, 400)
    for tau0 in [0.05, 0.5, 2.0, 5.0]:
        o = 1 - math.exp(-tau0)  # 중심에서 맞춘다
        splat = o * torch.exp(-0.5 * q)
        exact = exact_alpha_profile(torch.tensor(tau0), q)
        assert (exact >= splat - 1e-15).all()  # 1 - exp(-t x)가 x에 대해 오목하므로 항상 정확한 쪽이 크다
        gap = (exact - splat).max().item()
        if tau0 <= 0.05:
            assert gap < 1e-3  # 얇은 매질에서는 둘이 거의 같다
        if tau0 >= 2.0:
            assert gap > 0.05  # 두꺼운 매질에서는 정확한 알파가 훨씬 넓고 평평하다


def ray_volume_render(kappa, mu, var, colors, zs):
    """한 광선 위 1차원 Gaussian 밀도들의 합과 밀도 가중 평균 색으로 부피 렌더링 적분을 구적한다."""
    dens = kappa[:, None] * torch.exp(-0.5 * (zs[None] - mu[:, None]) ** 2 / var[:, None])
    sig = dens.sum(0)
    col = (dens[..., None] * colors[:, None]).sum(0) / sig.clamp(min=1e-300)[:, None]
    dz = zs[1] - zs[0]
    T = torch.exp(-(torch.cumsum(sig, 0) - sig) * dz)
    return (T[:, None] * (1 - torch.exp(-sig * dz))[:, None] * col).sum(0)


def sequential_alpha_render(kappa, mu, var, colors):
    tau = kappa * torch.sqrt(2 * math.pi * var)  # 정확한 선적분
    order = torch.argsort(mu)
    C, _ = m.composite((1 - torch.exp(-tau[order]))[None], colors[order])
    return C[0]


def test_sorted_alpha_blending_is_exact_when_separated_and_approximate_when_overlapping():
    """6절: 정렬은 Gaussian 평균 깊이 하나로 하므로 깊이 방향으로 겹치면 근사이다."""
    zs = torch.linspace(-30, 40, 280001)
    colors = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    kappa = torch.tensor([1.5, 4.0])
    # 겹치지 않음: 평균 12 떨어지고 표준편차 0.5
    mu, var = torch.tensor([0.0, 12.0]), torch.tensor([0.25, 0.25])
    sep = (ray_volume_render(kappa, mu, var, colors, zs) - sequential_alpha_render(kappa, mu, var, colors)).abs().max()
    assert sep < 1e-6
    # 겹침 1: 큰 Gaussian 안쪽에 작고 진한 Gaussian (오차는 작지만 0이 아니다)
    mu, var = torch.tensor([0.0, 1.0]), torch.tensor([2.25, 0.04])
    nested = (ray_volume_render(kappa, mu, var, colors, zs) - sequential_alpha_render(kappa, mu, var, colors)).abs().max()
    assert 5e-3 < nested < 0.1
    # 겹침 2: 같은 폭의 두 Gaussian이 평균 0.5만 떨어짐(큰 오차)
    mu, var = torch.tensor([0.0, 0.5]), torch.tensor([0.25, 0.25])
    close = (ray_volume_render(kappa, mu, var, colors, zs) - sequential_alpha_render(kappa, mu, var, colors)).abs().max()
    assert close > 0.1


# ------------------------------------------------------------------ 타일 래스터화


def test_binning_keys_ranges_and_instance_count():
    g = torch.Generator().manual_seed(20)
    H = W = 48
    cam = make_cam(W, H)
    means, scales, quats, op, col = make_scene(40, g)
    sp = m.prepare_splats(means, scales, quats, op, cam)
    b = m.bin_gaussians(sp["mean2d"], sp["cov2d"], sp["depth"], sp["keep"], H, W)
    keys, L = b["keys"], b["num_rendered"]
    assert L == int(b["tiles_touched"].sum()) and L == len(keys)  # 접두합이 센 복제 수
    tile = keys >> 32
    depth_bits = keys & 0xFFFFFFFF
    assert (tile.diff() >= 0).all()  # 타일 ID 오름차순
    for t in tile.unique().tolist():  # 타일 안에서는 깊이 오름차순
        d = depth_bits[tile == t]
        assert (d.diff() >= 0).all()
    total = (b["ranges"][:, 1] - b["ranges"][:, 0]).sum()
    assert int(total) == L
    for t in range(b["ranges"].shape[0]):
        s, e = b["ranges"][t].tolist()
        assert ((tile[s:e]) == t).all()


def test_tiled_render_equals_dense_when_every_gaussian_is_in_every_tile():
    g = torch.Generator().manual_seed(21)
    H = W = 32
    cam = make_cam(W, H)
    means, scales, quats, op, col = make_scene(12, g)
    bg = torch.tensor([0.1, 0.2, 0.3])
    dense, Td, _ = m.render(means, scales, quats, op, col, cam, H, W, bg=bg, code_rules=False)
    sp = m.prepare_splats(means, scales, quats, op, cam)
    big = torch.full((12,), 10_000, dtype=torch.int64)
    tiled, Tt, b = m.render_tiled(means, scales, quats, op, col, cam, H, W, bg=bg, code_rules=False, radius_override=big)
    assert b["num_rendered"] == 12 * 4  # 2x2 타일 모두
    assert torch.allclose(dense, tiled, atol=1e-12) and torch.allclose(Td, Tt, atol=1e-12)


def test_tiled_render_with_3sigma_radius_obeys_omitted_alpha_bound():
    """3 sigma 밖은 alpha <= exp(-4.5) o < 0.0112. 빠진 (화소, Gaussian) 쌍의 alpha 합이
    조밀 렌더러와의 최대 차이의 상한이다(색과 배경이 [0,1]일 때)."""
    g = torch.Generator().manual_seed(22)
    H = W = 48
    cam = make_cam(W, H)
    means, scales, quats, op, col = make_scene(30, g, scale=(0.05, 0.2))
    bg = torch.tensor([0.2, 0.2, 0.2])
    dense, _, idx = m.render(means, scales, quats, op, col, cam, H, W, bg=bg, code_rules=False)
    tiled, _, b = m.render_tiled(means, scales, quats, op, col, cam, H, W, bg=bg, code_rules=False)
    sp = m.prepare_splats(means, scales, quats, op, cam)
    alpha = m.gaussian_alpha(m.make_pixels(H, W), sp["mean2d"], sp["cov2d"], op)  # (HW, N)
    omitted = torch.zeros_like(alpha, dtype=torch.bool)
    gx = b["grid"][0]
    for t in range(b["ranges"].shape[0]):
        s, e = b["ranges"][t].tolist()
        members = torch.zeros(len(means), dtype=torch.bool)
        members[b["point_list"][s:e]] = True
        ty, tx = divmod(t, gx)
        for y in range(ty * 16, min(ty * 16 + 16, H)):
            for x in range(tx * 16, min(tx * 16 + 16, W)):
                omitted[y * W + x] = ~members
    bound = (alpha * omitted).sum(1).reshape(H, W)
    diff = (dense - tiled).abs().max(-1).values
    assert (diff <= bound + 1e-12).all()
    assert bound.max() < 0.0112 * 30
    assert (alpha[omitted] <= 0.0112).all()


def test_screen_radius_of_tiny_round_splat_is_inflated_by_max_0p1():
    """공식 코드의 sqrt(max(0.1, mid^2 - det)) 때문에 Sigma' = 0.3 I(저역 필터만 있는 점)의 반지름은
    3 sqrt(0.3) -> 2가 아니라 3이 된다."""
    cov = 0.3 * torch.eye(2)
    assert int(m.screen_radius(cov)) == 3
    assert math.ceil(3 * math.sqrt(0.3)) == 2
    # 큰 비등방 Gaussian에서는 max(0.1, .)가 영향이 없다
    cov = torch.tensor([[400.0, 0.0], [0.0, 25.0]])
    assert int(m.screen_radius(cov)) == 60


def test_expected_tiles_touched_formula():
    """한 축에서 getRect가 복제하는 타일 수의 기댓값은 (2r + 15)/16이다."""
    n = 1600
    pos = 160.0 + (torch.arange(n) + 0.5) * (16.0 / n)  # 한 타일 주기를 고르게 덮는 위치
    for r in [3, 8, 16, 40]:
        mean2d = torch.stack([pos, torch.full_like(pos, 160.0 + 0.123)], -1)
        rad = torch.full((n,), r, dtype=torch.int64)
        rmin, rmax = m.tile_rect(mean2d, rad, 1000, 1000)
        per_axis = (rmax[:, 0] - rmin[:, 0]).to(torch.float64).mean().item()
        assert abs(per_axis - (2 * r + 15) / 16) < 2e-3
    assert abs(m.tiles_touched_expected(16) - (47 / 16) ** 2) < 1e-12


# ------------------------------------------------------------------ 메모리 산술


def test_rasterizer_and_parameter_memory_arithmetic():
    assert sum(m.GEOMETRY_FIELDS.values()) == 79
    assert sum(m.BINNING_FIELDS.values()) == 24
    assert m.PARAMS_PER_GAUSSIAN == 59 and 4 * m.PARAMS_PER_GAUSSIAN == 236
    P, H, W = 3_000_000, 1080, 1920
    k = 5
    r = m.rasterizer_bytes(P, P * k, H, W)
    assert r["geometry"] == P * 79
    assert r["binning"] == P * k * 36
    assert r["image"] == H * W * 16
    # Table 1의 Mip-NeRF360 Ours-30K 저장 크기 734 MB -> Gaussian 수 (1-5백만 범위)
    n_30k = 734e6 / 236
    assert 3.0e6 < n_30k < 3.2e6
    # 학습 상태: 매개변수 + 기울기 + Adam 2 = 4 x 236 B + 통계 12 B
    assert m.training_state_bytes(1) == 4 * 236 + 12
    # 20 GB를 학습 상태만으로 채우려면 약 2천만 개가 필요하다
    assert 2.0e7 < 20e9 / m.training_state_bytes(1) < 2.2e7


def test_recover_transmittance_division_by_one_minus_alpha():
    g = torch.Generator().manual_seed(30)
    alpha = 0.05 + 0.5 * torch.rand(60, generator=g)  # 앞에서 뒤
    T_final = torch.prod(1 - alpha)
    rec = m.recover_transmittance(T_final, alpha.flip(0).tolist())
    fwd = torch.cumprod(1 - alpha, 0)  # 각 Gaussian 직후의 T
    # 뒤에서 앞으로 나누면 j번째 복원값은 그 Gaussian 직전의 T = fwd[N-1-j-1]
    expected = torch.cat([torch.ones(1), fwd[:-1]]).flip(0)
    assert torch.allclose(torch.stack(rec), expected, rtol=1e-10)
    # float32에서도 상대 오차가 작다(alpha <= 0.99 이므로 1 - alpha >= 0.01, 0으로 나누지 않는다)
    a32 = alpha.to(torch.float32)
    rec32 = m.recover_transmittance(torch.prod(1 - a32), a32.flip(0).tolist())
    rel = (torch.stack(rec32).to(torch.float64) - expected).abs() / expected
    assert rel.max() < 1e-4
    # alpha = 1이면 나눗셈이 깨진다: 부록 C가 alpha를 0.99로 자르는 이유
    assert not math.isfinite(float(torch.tensor(0.3) / (1 - torch.tensor(1.0))))


# ------------------------------------------------------------------ autograd와 유한 차분


def finite_difference(f, x, h=1e-6):
    g = torch.zeros_like(x)
    flat = x.reshape(-1)
    for i in range(flat.numel()):
        xp, xm = flat.clone(), flat.clone()
        xp[i] += h
        xm[i] -= h
        g.reshape(-1)[i] = (f(xp.reshape(x.shape)) - f(xm.reshape(x.shape))) / (2 * h)
    return g


def test_autograd_gradients_of_rendered_image_match_finite_differences():
    g = torch.Generator().manual_seed(40)
    H = W = 12
    cam = make_cam(W, H, fx=40.0)
    means, scales, quats, op, col = make_scene(4, g, spread=0.3, depth=(3.0, 5.0), scale=(0.1, 0.25))
    wts = torch.randn(H, W, 3, generator=g)
    params = dict(means=means, log_s=scales.log(), quat=quats * 1.3, op_logit=torch.logit(op), col=col)

    # 깊이 순서는 한 번 정해 고정한다(정렬은 미분 불가). 유한 차분이 순서를 바꾸지 않도록 간격이 충분히 벌어진 장면이다.
    order = torch.argsort(m.prepare_splats(means, scales, quats, op, cam)["depth"])

    def loss_fn(p):
        img, _, _ = m.render(p["means"], p["log_s"].exp(), p["quat"], torch.sigmoid(p["op_logit"]), p["col"], cam, H, W,
                             bg=torch.zeros(3), order=order)
        return (img * wts).sum()

    leaves = {k: v.clone().requires_grad_(True) for k, v in params.items()}
    loss_fn(leaves).backward()
    for name in params:
        def f(x, name=name):
            p = {k: v.detach() for k, v in params.items()}
            p[name] = x
            return loss_fn(p).item()

        fd = finite_difference(f, params[name].detach())
        auto = leaves[name].grad
        denom = fd.abs().max().clamp(min=1e-3)
        assert (auto - fd).abs().max() / denom < 1e-5, name


def test_quaternion_gradient_is_orthogonal_to_q_because_of_normalization():
    g = torch.Generator().manual_seed(41)
    s = 0.1 + torch.rand(3, generator=g)
    q = torch.randn(4, generator=g).requires_grad_(True)
    w = torch.randn(3, 3, generator=g)
    (m.covariance_3d(s, q) * w).sum().backward()
    assert abs(float(q.grad @ q.detach())) < 1e-12  # d/dq는 q 방향 성분이 없다(정규화의 스케일 불변성)
