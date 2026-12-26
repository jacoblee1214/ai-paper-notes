"""minimal_impl.py의 결정적 성질 확인. 학습, 표본 평균 없음. 고정 시드의 무작위 초기화 교사만 쓴다.
실행: python -m pytest progressive_distillation/analysis -q
"""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import minimal_impl as m  # noqa: E402

D = 16
MEAN_TYPES = ["x", "eps", "v", "both"]


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


# ------------------------------------------------------------ 스케줄
def test_schedule_endpoints_and_monotone():
    u = torch.linspace(0, 1, 101)
    l = m.logsnr_cosine(u)
    assert abs(float(l[0]) - 20.0) < 1e-9 and abs(float(l[-1]) + 20.0) < 1e-9
    assert bool((l[1:] < l[:-1]).all())


def test_schedule_is_cosine_alpha_without_clipping():
    u = torch.linspace(0.1, 0.9, 9)
    a, s = m.alpha_sigma(m.logsnr_cosine(u, -80.0, 80.0))
    assert torch.allclose(a, torch.cos(0.5 * math.pi * u), atol=1e-12)
    assert torch.allclose(s, torch.sin(0.5 * math.pi * u), atol=1e-12)
    a2, _ = m.alpha_sigma(m.logsnr_ideal(u))
    assert torch.allclose(a2, torch.cos(0.5 * math.pi * u), atol=1e-12)


def test_phi_is_linear_in_time():
    u = torch.linspace(0, 1, 33)
    a, s = m.alpha_sigma(m.logsnr_cosine(u))
    phi = torch.atan2(s, a)
    d = phi[1:] - phi[:-1]
    assert torch.allclose(d, d[0].expand_as(d), atol=1e-12)


def test_variance_preserving():
    a, s = m.alpha_sigma(torch.linspace(-20, 20, 41))
    assert torch.allclose(a**2 + s**2, torch.ones(41), atol=1e-15)


def test_official_schedule_does_not_reach_zero_snr():
    """논문 §3은 alpha_1 = 0(SNR 0)이라 하지만 공식 코드의 ±20 절단에서는 alpha_1^2 = sigmoid(-20) 약 2e-9."""
    a, s = m.alpha_sigma(m.logsnr_cosine(torch.tensor(1.0)))
    assert 1e-10 < float(a) ** 2 < 1e-8
    assert float(s) < 1.0 and 1 - float(s) < 1e-8


# ------------------------------------------------------------ 매개화 변환
@pytest.mark.parametrize("lam", [-12.0, -3.0, 0.0, 2.5, 9.0])
def test_parameterization_identities(lam):
    x, e = rand(4, D, seed=1), rand(4, D, seed=2)
    l = torch.full((4,), lam)
    a, s = m.alpha_sigma(l)
    z = a[:, None] * x + s[:, None] * e
    v = m.v_from_x_eps(x, e, l)
    assert torch.allclose(m.x_from_eps(z, e, l), x, atol=1e-8)
    assert torch.allclose(m.eps_from_x(z, x, l), e, atol=1e-8)
    assert torch.allclose(m.x_from_v(z, v, l), x, atol=1e-9)
    assert torch.allclose(m.eps_from_v(z, v, l), e, atol=1e-9)
    assert torch.allclose(m.v_from_x(z, x, l), v, atol=1e-8)
    # 부록 D: x = cos(phi) z - sin(phi) v, eps = sin(phi) z + cos(phi) v
    assert torch.allclose(a[:, None] * z - s[:, None] * v, x, atol=1e-9)


def test_velocity_is_derivative_in_phi_by_autograd():
    """부록 D 식 26: v = dz/dphi, z = cos(phi) x + sin(phi) eps. autograd(전방 모드) 한 번."""
    x, e = rand(D, seed=3), rand(D, seed=4)
    phi = torch.tensor(0.7)
    jac = torch.func.jacfwd(lambda p: torch.cos(p) * x + torch.sin(p) * e)(phi)
    v = math.cos(0.7) * e - math.sin(0.7) * x
    assert torch.allclose(jac, v, atol=1e-14)


def test_ddim_is_rotation_in_phi_with_v():
    """부록 D 식 37: z_s = cos(phi_s - phi_t) z_t + sin(phi_s - phi_t) v̂ (v̂는 임의의 값이어도 성립)."""
    z, vh = rand(4, D, seed=5), rand(4, D, seed=6)
    lt, ls = torch.full((4,), -1.0), torch.full((4,), 1.5)
    at, st = m.alpha_sigma(lt)
    as_, ss = m.alpha_sigma(ls)
    xh = m.x_from_v(z, vh, lt)
    eh = m.eps_from_v(z, vh, lt)
    z_s = m.ddim_from_x_eps(xh, eh, ls)
    dphi = (torch.atan2(ss, as_) - torch.atan2(st, at))[:, None]
    assert torch.allclose(z_s, torch.cos(dphi) * z + torch.sin(dphi) * vh, atol=1e-12)


def test_both_is_convex_combination_with_sigma_squared_weight():
    z, xo, eo = rand(4, D, seed=7), rand(4, D, seed=8), rand(4, D, seed=9)
    for lam in [-15.0, 0.0, 15.0]:
        l = torch.full((4,), lam)
        a, s = m.alpha_sigma(l)
        merged = m.merge_x_eps(z, xo, eo, l)
        combo = (s**2)[:, None] * xo + (a**2)[:, None] * m.x_from_eps(z, eo, l)
        assert torch.allclose(merged, combo, atol=1e-7 * (1 + abs(lam)) ** 2 * 1e3)
    # 저 SNR에서는 x 머리가 지배하고(eps 머리의 1/alpha 증폭을 alpha^2가 지움), 고 SNR에서는 eps 머리가 지배
    a, s = m.alpha_sigma(torch.tensor([-15.0, 15.0]))
    assert float(s[0] ** 2) > 0.999999 and float(a[1] ** 2) > 0.999999


@pytest.mark.parametrize("mean_type", MEAN_TYPES)
def test_run_model_outputs_are_consistent(mean_type):
    T = m.TinyDenoiser(D, 64, mean_type, seed=11)
    z = rand(4, D, seed=12)
    l = torch.tensor([-8.0, -1.0, 2.0, 7.0])
    out = T.run(z, l)
    a, s = m.alpha_sigma(l)
    assert torch.allclose(a[:, None] * out["model_x"] + s[:, None] * out["model_eps"], z, atol=1e-8)
    assert torch.allclose(out["model_v"], m.v_from_x_eps(out["model_x"], out["model_eps"], l), atol=1e-10)
    clipped = T.run(z * 5, l, clip_x=True)
    assert float(clipped["model_x"].abs().max()) <= 1.0
    a, s = m.alpha_sigma(l)
    assert torch.allclose(a[:, None] * clipped["model_x"] + s[:, None] * clipped["model_eps"], z * 5, atol=1e-8)


def test_prediction_error_amplification_by_parameterization():
    """§4: SNR -> 0에서 eps 예측의 작은 오차가 x 예측으로 sigma/alpha 배 증폭. v는 sigma 배(<= 1), x는 1배."""
    z = rand(4, D, seed=13)
    delta = 1e-3 * rand(4, D, seed=14)
    for lam, in [(-10.0,), (0.0,), (10.0,)]:
        l = torch.full((4,), lam)
        a, s = m.alpha_sigma(l)
        base_e = rand(4, D, seed=15)
        dx_eps = m.x_from_eps(z, base_e + delta, l) - m.x_from_eps(z, base_e, l)
        dx_v = m.x_from_v(z, base_e + delta, l) - m.x_from_v(z, base_e, l)
        ratio_e = float(dx_eps.norm() / delta.norm())
        ratio_v = float(dx_v.norm() / delta.norm())
        assert ratio_e == pytest.approx(math.exp(-lam / 2), rel=1e-6)
        assert ratio_v == pytest.approx(float(s[0]), rel=1e-6) and ratio_v <= 1.0
    # lam = -20(공식 일정의 t = 1): eps 매개화의 증폭은 e^10 = 22026
    assert math.exp(10) == pytest.approx(22026.47, rel=1e-6)


# ------------------------------------------------------------ DDIM
def test_ddim_three_forms_agree():
    z, xh = rand(4, D, seed=16), rand(4, D, seed=17)
    lt, ls = torch.full((4,), -2.0), torch.full((4,), 3.0)
    eh = m.eps_from_x(z, xh, lt)
    a = m.ddim_from_x_eps(xh, eh, ls)
    assert torch.allclose(a, m.ddim_eq7(z, xh, lt, ls), atol=1e-12)
    assert torch.allclose(a, m.ddim_eq8(z, xh, lt, ls), atol=1e-12)


def test_ddim_final_step_returns_x_hat_up_to_clip_scale():
    """공식 코드는 i == 0에서 x̂를 그대로 돌려준다. 절단 일정에서 sigma_0 = sqrt(sigmoid(-20)) = 4.5e-5라
    alpha_0 x̂ + sigma_0 ε̂ 와의 차이는 sigma_0 |ε̂|(1e-4 이하)이고 alpha_0 = 1 - 1e-9는 무시된다."""
    T = m.TinyDenoiser(D, 64, "x", seed=21)
    z = rand(4, D, seed=22)
    l_t = m.logsnr_cosine(torch.full((4,), 1.0 / 8))
    l_s = m.logsnr_cosine(torch.zeros(4))
    full = m.ddim_step(T, z, l_t, l_s, final=False)
    fin = m.ddim_step(T, z, l_t, l_s, final=True)
    out = T.run(z, l_t)
    a0, s0 = [v[:, None] for v in m.alpha_sigma(l_s)]
    # 차이는 정확히 (alpha_0 - 1) x̂ + sigma_0 ε̂ 이고 sigma_0 = 4.5e-5 때문에 0이 아니다
    assert torch.allclose(full - fin, (a0 - 1) * out["model_x"] + s0 * out["model_eps"], atol=1e-12)
    assert 0.0 < float((full - fin).abs().max()) < 2e-3


def test_point_mass_data_ddim_is_exact_and_target_is_the_point():
    """데이터가 점 x0이면 x̂ = x0이고 DDIM은 잡음 eps를 보존한다. 목표 x̃도 x0이고 N스텝 = 1스텝이다."""
    x0 = rand(1, D, seed=23).expand(4, D)

    class Point:
        def run(self, z, logsnr, clip_x=False):
            e = m.eps_from_x(z, x0, logsnr)
            return {"model_x": x0, "model_eps": e, "model_v": m.v_from_x_eps(x0, e, logsnr)}

    z_t = rand(4, D, seed=24)
    for N, i in [(2, 1), (16, 9), (1024, 600)]:
        xt, zs, lt, ls = m.distill_target(Point(), z_t, i, N, special_last=False)
        assert torch.allclose(xt, x0, atol=1e-7)
    # 잡음 보존: 두 스텝 결과의 eps 성분 = 시작 eps
    xt, zs, lt, ls = m.distill_target(Point(), z_t, 7, 16, special_last=False)
    assert torch.allclose(m.eps_from_x(zs, x0, ls), m.eps_from_x(z_t, x0, lt), atol=1e-6)


# ------------------------------------------------------------ 증류 목표 x̃
@pytest.mark.parametrize("mean_type", MEAN_TYPES)
@pytest.mark.parametrize("N", [1, 2, 4, 16, 128, 1024])
def test_student_one_step_equals_teacher_two_steps(mean_type, N):
    """논문 부록 G: 목표 x̃(식 43)로 한 스텝 DDIM을 가면 교사 두 스텝 결과와 같다. 교사의 매개화와 무관."""
    T = m.TinyDenoiser(D, 64, mean_type, seed=31)
    z_t = rand(4, D, seed=32)
    for i in sorted({N - 1, N // 2, 1 if N > 1 else 0}):
        x_t, z_s, l_t, l_s = m.distill_target(T, z_t, i, N, special_last=False)
        assert torch.allclose(m.student_one_step(x_t, z_t, l_t, l_s), z_s, atol=1e-8), (mean_type, N, i)


@pytest.mark.parametrize("N", [1, 2, 8, 256])
def test_last_step_special_case_matches_closed_form(N):
    """공식 코드의 i == 0 분기(x̃ = 교사 두 번째 스텝의 x̂)는 식 43의 s -> 0 극한과 같다.
    절단 일정(sigma_0 = 4.5e-5)이라 차이는 O(sigma_0)이고 1e-3 아래(8비트 한 단계 4e-3의 1/4)."""
    T = m.TinyDenoiser(D, 64, "both", seed=33)
    z_t = rand(4, D, seed=34)
    x_sp, z_s, l_t, l_s = m.distill_target(T, z_t, 0, N, special_last=True)
    x_cf, _, _, _ = m.distill_target(T, z_t, 0, N, special_last=False)
    assert torch.allclose(x_sp, x_cf, atol=1e-3)
    assert torch.allclose(m.student_one_step(x_sp, z_t, l_t, l_s), z_s, atol=1e-3)


def test_three_forms_of_the_target_agree():
    T = m.TinyDenoiser(D, 64, "v", seed=35)
    z_t = rand(4, D, seed=36)
    for N, i in [(4, 2), (64, 40), (8192, 4000)]:
        u = (i + 1.0) / N
        z_s, _, (lt, _, ls) = m.teacher_two_steps(T, z_t, torch.as_tensor(u), N)
        a = m.target_eq43(z_t, z_s, lt, ls)
        b = m.target_repo(z_t, z_s, lt, ls)
        c = m.target_sin_form(z_t, z_s, lt, ls)
        assert torch.allclose(a, b, atol=1e-9) and torch.allclose(a, c, atol=1e-8)


def test_target_depends_only_on_z_and_teacher_and_rows_are_independent():
    T = m.TinyDenoiser(D, 64, "x", seed=37)
    z = rand(4, D, seed=38)
    x_all, *_ = m.distill_target(T, z, 5, 16)
    x_sub, *_ = m.distill_target(T, z[1:3], 5, 16)
    assert torch.allclose(x_all[1:3], x_sub, atol=1e-12, rtol=0)
    x_again, *_ = m.distill_target(T, z, 5, 16)
    assert torch.equal(x_all, x_again)


def test_target_approaches_teacher_x_hat_linearly_in_step_size():
    """N이 커지면 x̃ -> x̂_teacher(z_t). 차이는 스텝 각도 delta에 거의 비례(두 배 증가마다 약 1/2)."""
    T = m.TinyDenoiser(D, 64, "x", seed=3)
    z = rand(4, D, seed=7)
    gaps = []
    for N in [64, 128, 256, 512]:
        x_t, _, l_t, _ = m.distill_target(T, z, N // 2, N, special_last=False)
        gaps.append(float((x_t - T.run(z, l_t)["model_x"]).abs().mean()))
    ratios = [gaps[k] / gaps[k + 1] for k in range(3)]
    assert all(1.6 < r < 2.4 for r in ratios), ratios


def test_clipped_teacher_sampler_is_not_what_the_target_distills():
    """공식 코드: 목표는 clip_x=False 교사 두 스텝, 평가는 clip_x=True. 클리핑이 걸리면 두 표집기가 다르다."""
    T = m.TinyDenoiser(D, 64, "x", seed=41, scale=6.0)
    z = rand(4, D, seed=42)
    N, i = 4, 2
    x_t, z_s, l_t, l_s = m.distill_target(T, z, i, N, special_last=False)
    l_m = m.logsnr_cosine(torch.as_tensor((i + 1.0) / N - 0.5 / N).expand(4))
    o1 = T.run(z, l_t, clip_x=True)
    z_m = m.ddim_from_x_eps(o1["model_x"], o1["model_eps"], l_m)
    o2 = T.run(z_m, l_m, clip_x=True)
    z_s_clip = m.ddim_from_x_eps(o2["model_x"], o2["model_eps"], l_s)
    assert float((z_s_clip - z_s).abs().max()) > 1e-3
    assert float(o1["model_x"].abs().max()) <= 1.0


# ------------------------------------------------------------ 손실 가중
@pytest.mark.parametrize("lam", [-18.0, -4.0, 0.0, 3.0, 12.0])
def test_loss_weights_are_snr_multiples_of_x_mse(lam):
    z = rand(4, D, seed=51)
    x_t, x_h = rand(4, D, seed=52), rand(4, D, seed=53)
    l = torch.full((4,), lam)
    terms = m.loss_terms(x_h, x_t, z, l)
    snr = math.exp(lam)
    rel = 1e-9
    assert torch.allclose(terms["eps"], snr * terms["x"], rtol=rel)
    assert torch.allclose(terms["v"], (1 + snr) * terms["x"], rtol=rel)
    assert torch.allclose(m.weighted_loss(terms, "snr_trunc"), max(snr, 1.0) * terms["x"], rtol=rel)
    for wt in ["constant", "snr", "snr_trunc", "v_mse"]:
        assert torch.allclose(m.weighted_loss(terms, wt), float(m.weight_fn(wt, lam)) * terms["x"], rtol=rel)


def test_eps_loss_gives_zero_weight_at_zero_snr_but_others_do_not():
    """§4: eps 예측의 MSE는 SNR = 0에서 x 오차에 가중치 0. 절단 SNR과 SNR+1은 1."""
    lam = -20.0
    assert float(m.weight_fn("snr", lam)) < 3e-9
    assert float(m.weight_fn("snr_trunc", lam)) == 1.0
    assert float(m.weight_fn("v_mse", lam)) == pytest.approx(1.0, abs=3e-9)


def test_v_loss_gradient_wrt_x_hat_by_autograd():
    """autograd 한 번: d/dx̂ [v-mse] = 2 (1 + SNR) (x̂ - x̃) / dim (식에서 직접)."""
    z = rand(4, D, seed=54)
    x_t = rand(4, D, seed=55)
    x_h = rand(4, D, seed=56).requires_grad_(True)
    l = torch.tensor([-6.0, -1.0, 1.0, 6.0])
    loss = m.weighted_loss(m.loss_terms(x_h, x_t, z, l), "v_mse").sum()
    (g,) = torch.autograd.grad(loss, x_h)
    expect = 2 * (1 + torch.exp(l))[:, None] * (x_h.detach() - x_t) / D
    assert torch.allclose(g, expect, rtol=1e-9)


def test_lambda_density_of_cosine_schedule():
    lam = torch.linspace(-60, 60, 240001)
    p = m.lambda_density_cosine(lam)
    area = torch.trapezoid(p, lam)
    assert float(area) == pytest.approx(1.0, abs=1e-9)
    # p(λ) = |du/dλ|: 유한 차분(이상형 일정의 u를 λ에서 역으로 구함)
    u = torch.tensor(0.3)
    h = 1e-6
    dl = (m.logsnr_ideal(u + h) - m.logsnr_ideal(u - h)) / (2 * h)
    assert float(m.lambda_density_cosine(m.logsnr_ideal(u))) == pytest.approx(float(1 / dl.abs()), rel=1e-8)


def test_effective_weights_closed_forms():
    lam = torch.linspace(-30, 30, 61)
    assert torch.allclose(m.effective_weight("v_mse", lam), torch.exp(lam / 2) / math.pi, rtol=1e-12)
    r = m.effective_weight("snr_trunc", lam) / m.effective_weight("v_mse", lam)
    assert torch.allclose(r, torch.clamp(torch.exp(lam), min=1.0) / (1 + torch.exp(lam)), rtol=1e-12)
    assert float(r[30]) == pytest.approx(0.5)  # λ = 0
    # SNR 가중(식 9)은 저 SNR에서 e^{3λ/2}/pi로 더 빨리 사라진다
    low = m.effective_weight("snr", torch.tensor(-10.0)) / m.effective_weight("v_mse", torch.tensor(-10.0))
    assert float(low) == pytest.approx(math.exp(-10.0) / (1 + math.exp(-10.0)), rel=1e-9)


# ------------------------------------------------------------ 격자와 비용 산술
def test_time_grids_nest_under_halving():
    for N in [2, 8, 64]:
        fine = set(round(t * 2 * N) for t in m.student_times(2 * N))
        coarse = set(round(t * 2 * N) for t in m.student_times(N))
        assert coarse <= fine
        assert m.student_times(N)[-1] == 1.0 and len(m.student_times(N)) == N
        # 교사의 중간점 t - 0.5/N은 2N 격자 위에 있다
        for t in m.student_times(N):
            assert abs((t - 0.5 / N) * 2 * N - round((t - 0.5 / N) * 2 * N)) < 1e-9


def test_halving_schedule():
    assert m.halving_schedule(8192) == [8192 // 2**k for k in range(14)]
    assert len(m.halving_schedule(1024)) == 11 and m.halving_schedule(16, 4) == [16, 8, 4]


def test_update_and_teacher_forward_counts():
    c = m.distillation_cost(8192, 1, 128)
    assert c["students"] == 13 and c["updates"] == 11 * 50_000 + 2 * 100_000 == 750_000
    assert c["teacher_forwards"] == 2 * 750_000 * 128
    assert m.distillation_cost(8192, 4, 128)["updates"] == 550_000
    assert m.distillation_cost(1024, 1, 2048)["updates"] == 600_000
    assert m.distillation_cost(1024, 4, 2048)["updates"] == 400_000
    # 갱신당 교사 평가 수는 N0와 무관(2개): 총 교사 평가 수는 학생 수(= log2 N0)에 선형
    per = [m.distillation_cost(N0, 1, 1)["teacher_forwards"] / m.distillation_cost(N0, 1, 1)["updates"] for N0 in [8, 1024, 8192]]
    assert per == [2.0, 2.0, 2.0]


def test_update_units_ratio_against_base_training():
    c4 = m.distillation_cost(8192, 4)
    assert m.update_units(c4) / 800_000 == pytest.approx(550_000 * 5 / 3 / 800_000)
    assert m.update_units(c4, fwd_frac=0.0) == 550_000


# ------------------------------------------------------------ 가우스 닫힌 식
def test_exact_denoiser_one_step_ddim_collapses_to_the_mean():
    """정확한 x̂로 1스텝 DDIM은 x̂(noise) = 0 근처 -> 출력 분산이 0. 2스텝은 s2의 16%(s2 = 0.25)."""
    r1 = float(m.gauss_output_variance(1, 0.25) / 0.25)
    r2 = float(m.gauss_output_variance(2, 0.25) / 0.25)
    assert r1 < 1e-8
    assert 0.15 < r2 < 0.17


def test_exact_denoiser_ddim_variance_rises_toward_data_variance():
    rs = [float(m.gauss_output_variance(N, 0.25) / 0.25) for N in [1, 2, 4, 8, 16, 64, 256, 1024, 8192]]
    assert all(rs[k] < rs[k + 1] for k in range(len(rs) - 1))
    assert 0.9995 < rs[-1] < 1.0
    # 분산 부족 1 - r 은 N에 반비례에 가깝다: N을 4배로 올리면 약 1/4
    gap = lambda N: 1 - float(m.gauss_output_variance(N, 0.25) / 0.25)
    assert 3.0 < gap(256) / gap(1024) < 5.0


@pytest.mark.parametrize("N0", [8, 64, 1024, 8192])
@pytest.mark.parametrize("s2", [0.04, 0.25, 1.0])
def test_gauss_distillation_ladder_is_exact(N0, s2):
    """선형 학생이면 식 43의 목표로 매 반복 학생 한 스텝 = 교사 두 스텝. 끝의 1스텝 총 계수 = N0스텝 총 계수."""
    r = m.gauss_distill_ladder(N0, s2)
    assert r["max_rel_err"] < 1e-12
    assert r["one_step_coeff"] == pytest.approx(r["N0_total_coeff"], rel=1e-10)


def test_generic_pipeline_agrees_with_gauss_closed_form_target():
    """GaussTeacher + 일반 목표 계산 x̃가 닫힌 식 k z와 일치(k는 식 43을 스칼라 선형으로)."""
    s2, N, i = 0.25, 16, 9
    T = m.GaussTeacher(s2)
    z = rand(4, D, seed=61)
    x_t, z_s, l_t, l_s = m.distill_target(T, z, i, N, special_last=False)
    l_m = m.logsnr_cosine(torch.tensor((i + 1.0) / N - 0.5 / N))
    c1 = m.gauss_step_coeff(s2, l_t[0], l_m)
    c2 = m.gauss_step_coeff(s2, l_m, l_s[0], final=(i == 0))
    a_t, s_t = m.alpha_sigma(l_t[0])
    a_s, s_s = m.alpha_sigma(l_s[0])
    r = s_s / s_t
    k = (c1 * c2 - r) / (a_s - r * a_t)
    assert torch.allclose(x_t, k * z, atol=1e-12)


# ------------------------------------------------------------ 구현 확인
def test_teacher_is_deterministic_and_seeded():
    z = rand(4, D, seed=71)
    l = torch.full((4,), -1.0)
    a = m.TinyDenoiser(D, 64, "x", seed=5).raw(z, l)
    b = m.TinyDenoiser(D, 64, "x", seed=5).raw(z, l)
    c = m.TinyDenoiser(D, 64, "x", seed=6).raw(z, l)
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert D <= 256
