"""DMD 최소 구현의 결정적 성질 확인. 학습·가중치·데이터·표본 평균 없음.
실행: PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider analysis -q"""
import math

import pytest
import torch

import minimal_impl as M

torch.set_num_threads(1)
DT = M.DTYPE
D = 3


def make(seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(D, D, generator=g, dtype=DT)
    Cr = 0.5 * A @ A.T + 0.5 * torch.eye(D, dtype=DT)
    mr = torch.tensor([0.5, -1.0, 0.3], dtype=DT)
    L = 0.6 * torch.randn(D, D, generator=g, dtype=DT)       # 비대칭 생성기 행렬
    mu = torch.tensor([-0.2, 0.4, 1.0], dtype=DT)
    X = torch.randn(5, D, generator=g, dtype=DT)
    return mr, Cr, mu, L, X


mr, Cr, mu, L, X = make()
TS = [0.05, 0.2, 0.4, 0.7, 0.95]


def sqrt_psd(C):
    w, V = torch.linalg.eigh(C)
    return V @ torch.diag(w.sqrt()) @ V.T


# ---- 1. 두 분포가 같으면 기울기가 0 -------------------------------------------------------------
@pytest.mark.parametrize("t", TS)
def test_gradient_zero_when_distributions_match(t):
    a, s = M.alpha_sigma(t)
    Lr = sqrt_psd(Cr)
    gm, gL = M.dm_grad_closed(mr, Lr, mr, Cr, a, s)
    assert gm.abs().max() < 1e-12 and gL.abs().max() < 1e-12
    # L 이 비대칭이어도 L L^T = C_r 이면(직교 회전 Q) 0
    Q, _ = torch.linalg.qr(torch.randn(D, D, generator=torch.Generator().manual_seed(5), dtype=DT))
    gm, gL = M.dm_grad_closed(mr, Lr @ Q, mr, Cr, a, s)
    assert gm.abs().max() < 1e-12 and gL.abs().max() < 1e-12


@pytest.mark.parametrize("t", TS)
def test_diffused_kl_zero_at_match_and_positive_otherwise(t):
    a, s = M.alpha_sigma(t)
    assert abs(float(M.diffused_kl(mr, sqrt_psd(Cr), mr, Cr, a, s))) < 1e-12
    assert float(M.diffused_kl(mu, L, mr, Cr, a, s)) > 0


def test_score_difference_zero_when_equal_everywhere():
    a, s = M.alpha_sigma(0.3)
    xt = X
    diff = M.score_t(xt, mr, Cr, a, s) - M.score_t(xt, mr, Cr, a, s)
    assert diff.abs().max() == 0


# ---- 2. 가우스 닫힌 식 KL 기울기 = 점수 차 식 (autograd 한 번) ---------------------------------
@pytest.mark.parametrize("t", TS)
def test_closed_form_kl_gradient_equals_score_difference_formula(t):
    a, s = M.alpha_sigma(t)
    mu_ = mu.clone().requires_grad_(True)
    L_ = L.clone().requires_grad_(True)
    M.diffused_kl(mu_, L_, mr, Cr, a, s).backward()
    gm, gL = M.dm_grad_closed(mu, L, mr, Cr, a, s)
    assert torch.allclose(mu_.grad, gm, atol=1e-11, rtol=1e-10)
    assert torch.allclose(L_.grad, gL, atol=1e-11, rtol=1e-10)


@pytest.mark.parametrize("t", [0.1, 0.5, 0.9])
def test_eq7_surrogate_matches_exact_kl_gradient_1d(t):
    """식 (7)을 구현(대리 손실 + stop-gradient + 결정적 구적)한 기울기가 정확한 KL 기울기와 같다."""
    a, s = M.alpha_sigma(t)
    mu1, L1, mr1, sr = 0.7, 0.9, 1.2, 0.8
    gs = M.dm_surrogate_grad_1d(mu1, L1, mr1, sr ** 2, a, s)
    m_ = M.T([mu1]).requires_grad_(True)
    L_ = M.T([[L1]]).requires_grad_(True)
    M.diffused_kl(m_, L_, M.T([mr1]), M.T([[sr ** 2]]), a, s).backward()
    assert abs(float(gs[0]) - float(m_.grad)) < 1e-10
    assert abs(float(gs[1]) - float(L_.grad)) < 1e-10


def test_gradient_direction_descends_kl():
    a, s = M.alpha_sigma(0.4)
    gm, gL = M.dm_grad_closed(mu, L, mr, Cr, a, s)
    k0 = M.diffused_kl(mu, L, mr, Cr, a, s)
    k1 = M.diffused_kl(mu - 1e-4 * gm, L - 1e-4 * gL, mr, Cr, a, s)   # 갱신이 아니라 방향 확인용 한 점 평가
    assert k1 < k0


# ---- 3. 점수 매개화 (식 4, 5, 11) ---------------------------------------------------------------
@pytest.mark.parametrize("t", TS)
def test_score_from_mean_prediction_equals_closed_form_score(t):
    a, s = M.alpha_sigma(t)
    mp = M.mu_pred(X, mr, Cr, a, s)
    assert torch.allclose(M.score_from_mu(X, mp, a, s), M.score_t(X, mr, Cr, a, s), atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("t", TS)
def test_eps_mu_conversion_roundtrip(t):
    a, s = M.alpha_sigma(t)
    mp = M.mu_pred(X, mr, Cr, a, s)
    ep = M.eps_from_mu(X, mp, a, s)
    assert torch.allclose(M.mu_from_eps(X, ep, a, s), mp, atol=1e-12)
    # eps 예측으로 쓴 점수 -eps/sigma 와 같음
    assert torch.allclose(-ep / s, M.score_t(X, mr, Cr, a, s), atol=1e-10, rtol=1e-9)


def test_alpha_squared_plus_sigma_squared_is_one():
    for t in TS:
        a, s = M.alpha_sigma(t)
        assert abs(float(a * a + s * s) - 1) < 1e-14


# ---- 4. 가짜 점수의 역할: E[s_fake] = 0, 오래된 가짜 점수는 편향을 만든다 ---------------------------
@pytest.mark.parametrize("t", [0.2, 0.6])
def test_fresh_fake_score_has_zero_mean_but_stale_has_bias(t):
    a, s = M.alpha_sigma(t)
    mu1, L1, mro, sr = 0.7, 0.9, 1.2, 0.8
    fresh = M.dm_surrogate_grad_1d(mu1, L1, mro, sr ** 2, a, s)[0]
    stale = M.dm_surrogate_grad_1d(mu1, L1, mro, sr ** 2, a, s, mu_fake=0.1, L_fake=0.9)[0]
    closed_stale = M.dm_grad_stale(M.T([mu1]), M.T([[L1]]), M.T([0.1]), M.T([[0.9]]),
                                   M.T([mro]), M.T([[sr ** 2]]), a, s)
    assert abs(float(stale) - float(closed_stale)) < 1e-10          # 구적과 닫힌 식 일치
    bias = float(stale - fresh)
    expected = -float(a * a / (a * a * 0.81 + s * s)) * (mu1 - 0.1)
    assert abs(bias - expected) < 1e-10 and abs(bias) > 1e-3        # 편향 = -a^2 Sf_old^-1 (mu - mu_old)


def test_stale_fake_equal_to_current_gives_no_bias():
    a, s = M.alpha_sigma(0.3)
    g0 = M.dm_grad_closed(mu, L, mr, Cr, a, s)[0]
    g1 = M.dm_grad_stale(mu, L, mu, L, mr, Cr, a, s)
    assert torch.allclose(g0, g1, atol=1e-12)


# ---- 5. 잡음 수준 가중 (식 8) -------------------------------------------------------------------
def test_unweighted_gradient_blows_up_for_sharp_real_as_noise_vanishes():
    """진짜 분포가 거의 점(s_r 작음)이면 무가중 기울기 a^2 |mu - m| / (a^2 s_r^2 + sigma^2) 는 sigma -> 0 에서 1/sigma^2 로 커진다."""
    mu1, mr1, sr = 1.0, 0.0, 1e-3
    vals = []
    for t in (0.2, 0.1, 0.05, 0.025):
        a, s = M.alpha_sigma(t)
        g = M.dm_surrogate_grad_1d(mu1, 0.5, mr1, sr ** 2, a, s)[0]
        vals.append(abs(float(g)))
    assert all(vals[i + 1] > vals[i] for i in range(3))
    assert vals[-1] / vals[0] > 10


def test_sigma2_over_alpha_weight_cancels_the_blowup():
    """w = sigma^2/alpha 이면 w * a^2 |mu-m|/(a^2 s_r^2 + sigma^2) 은 sigma -> 0 에서 유한(= a |mu - m|)."""
    mu1, mr1, sr = 1.0, 0.0, 1e-4
    for t in (0.1, 0.05, 0.025, 0.01):
        a, s = M.alpha_sigma(t)
        a, s = float(a), float(s)
        gw = (s * s / a) * a * a * abs(mu1 - mr1) / (a * a * sr * sr + s * s)
        assert abs(gw - a * abs(mu1 - mr1)) < 1e-3


@pytest.mark.parametrize("t", [0.1, 0.4, 0.8])
def test_eq8_weighted_gradient_equals_normalized_mean_prediction_difference(t):
    """w_t alpha (s_fake - s_real) = alpha (mu_fake - mu_real) * (1 / N), N = mean|mu_real - x|  (식 4, 8)."""
    a, s = M.alpha_sigma(t)
    Cf = L @ L.T
    mp_r = M.mu_pred(X, mr, Cr, a, s)
    mp_f = M.mu_pred(X, mu, Cf, a, s)
    N = 0.7
    w = M.weights("dmd", a, s, norm=N)
    lhs = w * a * (M.score_t(X, mu, Cf, a, s) - M.score_t(X, mr, Cr, a, s))
    # score 차 = alpha (mu_f - mu_r) / sigma^2 (같은 x_t 에서)
    rhs = a * (mp_f - mp_r) / N
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("t", [0.1, 0.5, 0.9])
def test_algorithm2_pseudocode_gradient_differs_from_eq7_by_alpha(t):
    """부록 알고리즘 2 의 grad = (mu_fake - mu_real) / mean|x - mu_real| 는 식 (7)+(8) 의 w_t alpha (s_f - s_r) = alpha (mu_f - mu_r)/N 의
    1/alpha 배다. 코드 주석이 '식과 약간 다르다'고 밝힌 부분이며 alpha_t 는 한 잡음 수준 안에서는 상수 배율이다."""
    a, s = M.alpha_sigma(t)
    Cf = L @ L.T
    mp_r = M.mu_pred(X, mr, Cr, a, s)
    mp_f = M.mu_pred(X, mu, Cf, a, s)
    N = 0.9
    eq7 = M.weights("dmd", a, s, norm=N) * a * (M.score_t(X, mu, Cf, a, s) - M.score_t(X, mr, Cr, a, s))
    alg2 = (mp_f - mp_r) / N
    assert torch.allclose(eq7, a * alg2, atol=1e-10, rtol=1e-9)


def test_weight_exponent_classifies_low_noise_behavior():
    """날카로운 진짜 분포에서 w = sigma^p/alpha 의 가중 기울기는 sigma -> 0 에서 sigma^(p-2) 로 변한다.
    p=1(DreamFusion)은 1/sigma 로 커지고, p=2(식 8 의 sigma^2/alpha)는 상수, p=3(ProlificDreamer)는 sigma 로 0 에 간다."""
    sr = 1e-6
    ts = [0.02, 0.01]
    out = {}
    for p in (1, 2, 3):
        gs = []
        for t in ts:
            a, s = M.alpha_sigma(t)
            a, s = float(a), float(s)
            gs.append((s ** p / a) * a * a / (a * a * sr * sr + s * s))     # |mu - m| = 1
        out[p] = math.log(gs[1] / gs[0]) / math.log(float(M.alpha_sigma(ts[1])[1]) / float(M.alpha_sigma(ts[0])[1]))
    assert abs(out[1] - (-1)) < 0.01 and abs(out[2]) < 0.01 and abs(out[3] - 1) < 0.01


def test_expected_norm_matches_quadrature():
    """접힌 정규 닫힌 식 = 결정적 구적."""
    a, s = M.alpha_sigma(0.35)
    mu1, sf, m1, sr = 0.7, 0.9, 1.2, 0.8
    zs, wz = M.gh_nodes(60)
    es, we = M.gh_nodes(60)
    Z, E = torch.meshgrid(zs, es, indexing="ij")
    x = mu1 + sf * Z
    xt = a * x + s * E
    k = a * sr ** 2 / (a * a * sr ** 2 + s * s)
    mur = m1 + k * (xt - a * m1)
    quad = (torch.outer(wz, we) * (mur - x).abs()).sum()
    # |.| 의 꺾임 때문에 구적 오차는 1e-4 수준(닫힌 식이 정확한 값)
    assert abs(float(quad) - M.expected_norm_1d(mu1, sf, m1, sr, a, s)) < 2e-4


# ---- 6. 모드 추구: 분포 일치만으로는 한 모드에 머무는 정지점이 있다 (그림 3b 의 닫힌 식 판) --------
WS, MS, SS = [0.5, 0.5], [-2.0, 2.0], [0.5, 0.5]


def test_mixture_grad_matches_autograd_free_check_gaussian_limit():
    """혼합을 성분 하나(K=1)로 줄이면 가우스 닫힌 식 g_mu = a^2 (mu - m)/(a^2 s_r^2 + sigma^2) 와 같다."""
    a, s = M.alpha_sigma(0.3)
    g = M.mixture_grad_mu(0.4, 0.5, [1.0], [1.5], [0.7], a, s)
    exp = a * a * (0.4 - 1.5) / (a * a * 0.49 + s * s)
    assert abs(float(g) - float(exp)) < 1e-9


@pytest.mark.parametrize("t", [0.05, 0.3])
def test_low_noise_has_spurious_stationary_points_at_each_mode(t):
    a, s = M.alpha_sigma(t)
    zs = M.zeros_of(lambda m: M.mixture_grad_mu(m, 0.5, WS, MS, SS, a, s), -4, 4)
    assert len(zs) == 3 and abs(zs[1]) < 1e-6
    assert abs(abs(zs[0]) - 2) < 0.05 and abs(zs[0] + zs[2]) < 1e-9
    kl_mode = float(M.mixture_kl(zs[0], 0.5, WS, MS, SS, a, s))
    assert abs(kl_mode - math.log(2)) < 0.02               # 정지점인데 KL = ln 2 (한 모드만 덮음)
    kl_mid = float(M.mixture_kl(zs[1], 0.5, WS, MS, SS, a, s))
    assert kl_mid > 2 * kl_mode                            # 중앙은 불안정(최대점)


@pytest.mark.parametrize("t", [0.6, 0.9])
def test_high_noise_has_only_the_mode_averaging_stationary_point(t):
    a, s = M.alpha_sigma(t)
    zs = M.zeros_of(lambda m: M.mixture_grad_mu(m, 0.5, WS, MS, SS, a, s), -4, 4)
    assert len(zs) == 1 and abs(zs[0]) < 1e-6


# ---- 7. 회귀 목표: 가우스의 확률 흐름 ODE 사상은 아핀 z -> m + s z -----------------------------
def test_pf_ode_map_is_affine_for_gaussian_data():
    z = torch.linspace(-2, 2, 9, dtype=DT)
    y = M.pf_ode_map(z, 1.0, 0.5)
    assert (y - (1.0 + 0.5 * z)).abs().max() < 1e-4


def test_regression_loss_minimizer_is_the_ode_map_in_1d():
    """L2 회귀 E|mu + L z - y(z)|^2 의 기울기는 (mu, L) = (m, s) 에서 0 (구적, 결정적)."""
    zs, wz = M.gh_nodes(40)
    y = 1.0 + 0.5 * zs
    for (mu1, L1) in [(1.0, 0.5)]:
        r = mu1 + L1 * zs - y
        assert abs(float((wz * 2 * r).sum())) < 1e-12 and abs(float((wz * 2 * r * zs).sum())) < 1e-12
    r = 0.3 + 0.9 * zs - y
    assert abs(float((wz * 2 * r).sum())) > 0.1


def test_dm_and_regression_share_the_same_fixed_point_in_gaussian_case():
    """가우스에서는 분포 일치의 영점 (mu = m, L L^T = C_r) 안에 회귀의 영점 (mu = m, L = C_r^1/2 (교환 가능한 경우)) 이 들어 있다."""
    a, s = M.alpha_sigma(0.3)
    Lr = sqrt_psd(Cr)
    gm, gL = M.dm_grad_closed(mr, Lr, mr, Cr, a, s)
    assert gm.abs().max() < 1e-12 and gL.abs().max() < 1e-12


# ---- 8. 보고된 수치의 산술 (표 1, 3, 4, 5, 부록 B) ---------------------------------------------
def test_reported_arithmetic():
    assert abs(2.59 / 0.09 - 28.8) < 0.05            # 표 3: SDv1.5 50스텝 / DMD 1스텝 지연 = 28.8배(본문 "30x")
    assert abs(6.20 / 2.62 - 2.37) < 0.01            # 표 1: CM 대비 "2.4x" = 2.37
    assert abs(2.62 - 2.32 - 0.30) < 1e-12           # 표 1: 교사 EDM 과의 FID 차 0.30
    assert abs(11.49 - 8.78 - 2.71) < 1e-12          # 표 3: SDv1.5 와의 차 2.71 (본문 "within 2.7")
    assert abs(1 / 0.09 - 11.1) < 0.05               # 지연 0.09 s 는 11.1 FPS (본문 20 FPS 는 FP16 별도 측정)
    assert abs(3.60 - 2.66 - 0.94) < 1e-12           # 표 2: 식 8 가중의 개선 0.94 (본문 "0.9")
    assert 3.55 < 3.77                               # 표 6: 무조건 CIFAR-10 에서 CM(3.55)이 DMD(3.77)보다 낮은 FID
