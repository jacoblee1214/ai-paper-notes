"""minimal_impl.py의 결정적 성질 시험. 모든 입력은 고정 시드 또는 손으로 구성한 값이다.

실행: python3 -m pytest analysis/test_minimal_impl.py -q
"""
import functools
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from minimal_impl import (  # noqa: E402
    DT, LN_RATE, F, cluster_setup, consensus_rates, delta_all, discrete_layers, field_general,
    field_hom, first_token_equilibria, first_token_field, fit_rate, fit_rate_band, gen, hom_a,
    hom_coeffs, integrate, mamba_coeffs, mixed_init, pair_vars, pd_matrix, phi_rate_2d,
    phi_rate_2d_paper, positive_angle_init, project, randn, s6_closed_form, s6_recurrence,
    sink_importance, sorted_real_eigs, tangent_jacobian, unit,
)


# ----------------------------------------------------------------------------
# 공유 재료(적분은 한 번만)
# ----------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def cfg():
    return cluster_setup()


@functools.lru_cache(maxsize=None)
def pos_traj(variant):
    c = cfg()
    X0, _ = positive_angle_init(c)
    f = lambda X, t: field_hom(X, c["S"], c["alpha"], c["a"], variant)
    return integrate(f, X0, 40.0, 0.025)


@functools.lru_cache(maxsize=None)
def mixed_traj(variant):
    c = cfg()
    X0, _ = mixed_init(c)
    f = lambda X, t: field_hom(X, c["S"], c["alpha"], c["a"], variant)
    return integrate(f, X0, 60.0, 0.025)


def first_token_setup():
    D = 6
    S = pd_matrix(D, 11, 0.5)
    y0 = torch.tensor([0.9, 0.5, 0.7, 0.2, 0.4, 0.3], dtype=DT)
    return D, S, y0 / y0.norm()


# ----------------------------------------------------------------------------
# 식 (1)-(8): S6 층과 흐름
# ----------------------------------------------------------------------------
def test_s6_recurrence_equals_closed_form():
    """식 (1)-(3) 재귀 = 식 (4)-(5) 닫힌 꼴 (Delta는 입력 토큰 x_j 쪽)."""
    g = gen(1)
    D, N, L = 6, 4, 10
    X = unit(randn(g, L, D))
    SB, SC = randn(g, N, D), randn(g, N, D)
    Sd = 0.7 * randn(g, D, D)
    a = torch.rand(D, generator=g, dtype=DT) + 0.3
    y1 = s6_recurrence(X, SB, SC, Sd, a)
    y2 = s6_closed_form(X, SC.T @ SB, Sd, a)
    assert (y1 - y2).abs().max() < 1e-12


def test_coeffs_lower_triangular_and_diagonal_term():
    g = gen(2)
    D, L = 5, 7
    X = unit(randn(g, L, D))
    SBC = randn(g, D, D)
    Sd = 0.5 * randn(g, D, D)
    a = torch.full((D,), 0.4, dtype=DT)
    A = mamba_coeffs(X, SBC, Sd, a)
    assert (torch.triu(A.permute(2, 0, 1), 1) == 0).all()
    dl = delta_all(X, Sd)
    for l in range(L):
        expect = (X[l] @ SBC @ X[l]) * dl[l]
        assert (A[l, l] - expect).abs().max() < 1e-13


def test_homogeneous_equals_general_for_delta_from_x_j_only():
    """S_Delta,d = alpha, a_d = a이면 식 (6)은 동질 식 (10)과 같다. 단 계수의 Delta는 x_j 쪽(variant j)이고,
    식 (11), (27)에 인쇄된 x_l 쪽(variant l)과는 다르다."""
    g = gen(1)
    D, L = 6, 8
    X = unit(randn(g, L, D))
    alpha = 0.5 * randn(g, D)
    S = (lambda M: (M + M.T) / 2)(randn(g, D, D))
    Sd = alpha[:, None].repeat(1, D)
    a = torch.full((D,), 0.6, dtype=DT)
    fg = field_general(X, S, Sd, a)
    assert (field_hom(X, S, alpha, 0.6, "j") - fg).abs().max() < 1e-13
    assert (field_hom(X, S, alpha, 0.6, "l") - fg).abs().max() > 1e-3


def test_field_is_tangent_and_flow_stays_on_sphere():
    c = cfg()
    X = unit(randn(gen(3), c["L"], c["D"]))
    for v in ("j", "l"):
        V = field_hom(X, c["S"], c["alpha"], c["a"], v)
        assert (V * X).sum(-1).abs().max() < 1e-14
    _, _, drift = pos_traj("j")
    assert drift < 1e-8


def test_first_token_frozen_in_homogeneous_flow():
    c = cfg()
    _, tr, _ = pos_traj("j")
    assert (tr[:, 0] - c["x1"]).abs().max() == 0.0
    ts, trm, _ = mixed_traj("j")
    assert (trm[:, 0] - c["x1"]).abs().max() == 0.0


def test_discrete_layers_converge_to_ode_first_order():
    """식 (6)의 이산판 x <- normalize(x + h y)가 h -> 0에서 흐름에 1차로 수렴(층 32-256)."""
    g = gen(4)
    D, N, L = 8, 4, 6
    X0 = unit(randn(g, L, D))
    SB, SC = 0.7 * randn(g, N, D), 0.7 * randn(g, N, D)
    Sd = 0.5 * randn(g, D, D)
    a = torch.rand(D, generator=g, dtype=DT) + 0.3
    SBC = SC.T @ SB
    _, tr, _ = integrate(lambda X, t: field_general(X, SBC, Sd, a), X0, 2.0, 0.01)
    ref = tr[-1]
    errs = [(discrete_layers(X0, 2.0 / n, n, SBC, Sd, a) - ref).abs().max().item() for n in (32, 64, 128, 256)]
    ratios = [errs[i] / errs[i + 1] for i in range(3)]
    assert all(1.9 < r < 2.1 for r in ratios), ratios


# ----------------------------------------------------------------------------
# 3.1절: 첫 토큰
# ----------------------------------------------------------------------------
def test_first_token_field_is_L1_general_field():
    D, S, y0 = first_token_setup()
    Sd = randn(gen(8), D, D) * 0.6
    a = torch.rand(D, generator=gen(9), dtype=DT) + 0.2
    # 식 (9): 첫 토큰은 자기 자신과만 상호작용
    g1 = field_general(y0[None], S, Sd, a)[0]
    # 식 (18)은 a_d와 무관해야 한다(l = j 항에는 지수 인자가 없음)
    assert (g1 - first_token_field(y0, S, Sd)).abs().max() < 1e-13


def test_equilibria_are_more_than_two_points():
    """명제 3.2 / 정리 B.1: S_Delta의 열이 독립이고 S가 정부호여도 평형은 +-xi 두 점이 아니라
    지지 집합마다 한 쌍이다(일반적으로 2(2^D - 1)개, D = 3이면 14개)."""
    D = 3
    Sd = randn(gen(5), D, D)
    assert torch.linalg.matrix_rank(Sd) == D
    S = pd_matrix(D, 1)
    eq = first_token_equilibria(Sd)
    assert len(eq) == 2 * (2 ** D - 1)
    assert max(first_token_field(e, S, Sd).abs().max().item() for e in eq) < 1e-12
    # 좌표 단위벡터 +-e_d는 S_Delta와 무관하게 항상 평형
    coords = [e for e in eq if (e != 0).sum() == 1]
    assert len(coords) == 2 * D


def test_theorem_3_5_limit_rate_and_lemmas():
    """S_Delta = I이고 y(0) > 0: 최대 좌표 쪽 +e_d0로 수렴(정리 3.5/B.5). 보조정리 B.2-B.4의 불변량과
    선형화 수축률 S_{d0 d0} * ln((1+e)/2)(논문에는 없는 명시적 지수)."""
    D, S, y0 = first_token_setup()
    Sd = torch.eye(D, dtype=DT)
    ts, tr, drift = integrate(lambda y, t: first_token_field(y, S, Sd), y0, 40.0, 0.025)
    d0 = int(y0.argmax())
    assert (tr[-1] - torch.eye(D, dtype=DT)[d0]).abs().max() < 1e-12
    assert (tr > 0).all()                                            # 보조정리 B.2 부호 보존
    order = y0.argsort(descending=True)
    for p, q in zip(order[:-1], order[1:]):                           # 보조정리 B.3 순서 보존
        assert (tr[:, p].abs() > tr[:, q].abs()).all()
        c = tr[:, p].abs() / tr[:, q].abs()
        assert (c[1:] >= c[:-1] - 1e-12).all()                        # 식 (23) c(t) 단조 증가
    other = (d0 + 1) % D
    rate = fit_rate_band(ts, tr[:, other].abs(), hi=1e-2, lo=1e-9)
    assert abs(rate / (float(S[d0, d0]) * LN_RATE) - 1) < 5e-3


def test_theorem_3_5_hypothesis_sign_condition_is_needed():
    """정리 3.5의 S_Delta,m = sign(y_m(0)) e_m 가정을 어기면(음의 사분체에서 S_Delta = I)
    좌표 벡터가 아니라 모든 좌표가 같은 -1/sqrt(D) 점으로 간다. S_Delta = -I이면 -e_d0."""
    D, S, y0 = first_token_setup()
    I = torch.eye(D, dtype=DT)
    _, tr, _ = integrate(lambda y, t: first_token_field(y, S, I), -y0, 80.0, 0.025)
    assert (tr[-1] + torch.ones(D, dtype=DT) / math.sqrt(D)).abs().max() < 1e-3
    _, tr2, _ = integrate(lambda y, t: first_token_field(y, S, -I), -y0, 40.0, 0.025)
    assert (tr2[-1] + I[int(y0.argmax())]).abs().max() < 1e-12


def test_theorem_3_5_strict_maximum_is_needed():
    """|y_i(0)| = |y_j(0)|이면 비율이 1로 유지되어(식 (21)) 좌표 벡터가 아니라 (e_i + e_j)/sqrt(2)로 간다."""
    D, S, _ = first_token_setup()
    y0 = torch.tensor([1, 1, 0.3, 0.2, 0.1, 0.05], dtype=DT)
    y0 = y0 / y0.norm()
    _, tr, _ = integrate(lambda y, t: first_token_field(y, S, torch.eye(D, dtype=DT)), y0, 40.0, 0.025)
    assert (tr[-1, :2] - 1 / math.sqrt(2)).abs().max() < 1e-6
    assert tr[-1, 2:].abs().max() < 1e-6


# ----------------------------------------------------------------------------
# 정리 3.3 (D = 2)
# ----------------------------------------------------------------------------
LAM2 = torch.tensor([1.0, 2.0], dtype=DT)
SD2 = torch.tensor([[0.8, 0.1], [-0.3, 0.9]], dtype=DT)


def test_phi_equation_printed_form_has_missing_brackets():
    phi = torch.linspace(0.05, 6.2, 40, dtype=DT)
    ref = phi_rate_2d(phi, LAM2, SD2)
    printed, bracketed = phi_rate_2d_paper(phi, LAM2, SD2)
    assert (bracketed - ref).abs().max() < 1e-13
    assert (printed - ref).abs().max() > 1e-1
    # 식 (18)에서 직접: phi' = <f(y), y_perp>
    y = torch.stack([torch.cos(phi), torch.sin(phi)], -1)
    S = torch.diag(LAM2)
    f = torch.stack([first_token_field(yy, S, SD2) for yy in y])
    perp = torch.stack([-y[:, 1], y[:, 0]], -1)
    assert ((f * perp).sum(-1) - ref).abs().max() < 1e-13


def test_2d_xi_can_be_an_attractor_with_quarter_circle_basin():
    """D = 2의 이 예에서 영점은 6개(+-e1, +-e2, +-xi)이고 안정/불안정이 번갈아 나온다.
    -xi가 안정이며 끌림 영역이 원의 1/4. (정리 3.3은 +-xi를 극한점 집합에 포함하나 주석 3.4는 이들을
    '무작위 매개변수 시뮬레이션에서 찾기 어렵다'고 쓴다.)"""
    n = 400000
    phi = (torch.arange(n, dtype=DT) + 0.5) * (2 * math.pi / n)
    Fv = phi_rate_2d(phi, LAM2, SD2)
    s = torch.sign(Fv)
    idx = (s != torch.roll(s, -1)).nonzero().flatten()
    assert len(idx) == 6
    stable = [bool(Fv[i] > 0) and bool(Fv[(i + 1) % n] < 0) for i in idx.tolist()]
    assert sum(stable) == 3
    assert all(stable[k] != stable[(k + 1) % 6] for k in range(6))   # 번갈아
    zeros = phi[idx] + (math.pi / n)
    xi = torch.tensor([1.2, 0.7], dtype=DT)                           # (S_D2 - S_D1) = (-0.7, 1.2)의 직교
    ang_xi = math.atan2(xi[1], xi[0])
    kinds = {}
    for z, st in zip(zeros.tolist(), stable):
        for name, ang in (("xi", ang_xi), ("-xi", ang_xi + math.pi)):
            if abs(((z - ang + math.pi) % (2 * math.pi)) - math.pi) < 1e-3:
                kinds[name] = st
    assert kinds == {"xi": False, "-xi": True}
    k = [i for i, z in enumerate(zeros.tolist()) if abs(((z - ang_xi - math.pi + math.pi) % (2 * math.pi)) - math.pi) < 1e-3][0]
    left, right = zeros[(k - 1) % 6], zeros[(k + 1) % 6]
    arc = ((right - left) % (2 * math.pi)) / (2 * math.pi)
    assert abs(float(arc) - 0.25) < 1e-3


# ----------------------------------------------------------------------------
# 3.2절: 다른 토큰은 첫 토큰으로
# ----------------------------------------------------------------------------
def test_lemma_B10_pair_equations():
    """보조정리 B.10: X_ij, U_ij의 진화식을 임의 상태에서 흐름과 직접 대조(S 대칭)."""
    c = cfg()
    D, L = c["D"], 6
    X = unit(randn(gen(12), L, D))
    S, alpha, a = c["S"], c["alpha"], c["a"]
    for v in ("j", "l"):
        Fv = field_hom(X, S, alpha, a, v)
        Xdot = Fv @ X.T + X @ Fv.T
        Udot = Fv @ S @ X.T + X @ S @ Fv.T
        XX, U = pair_vars(X, S)
        aij = hom_a(X, alpha, a, v)
        for i in range(L):
            for j in range(i + 1):
                rx = sum(aij[i, k] * U[i, k] * (XX[k, j] - XX[i, k] * XX[i, j]) for k in range(i))
                ru = sum(aij[i, k] * U[i, k] * (U[k, j] - XX[i, k] * U[i, j]) for k in range(i))
                rx += sum(aij[j, k] * U[j, k] * (XX[k, i] - XX[j, k] * XX[j, i]) for k in range(j))
                ru += sum(aij[j, k] * U[j, k] * (U[k, i] - XX[j, k] * U[j, i]) for k in range(j))
                assert abs(Xdot[i, j] - rx) < 1e-12 and abs(Udot[i, j] - ru) < 1e-12


@pytest.mark.parametrize("variant", ["j", "l"])
def test_prop_3_7_positive_box_and_exponential_rate(variant):
    """모든 <x_i(0), S x_j(0)> > 0이면 U_ij(t) > 0이 유지되고(양의 상자), X_21이 단조 증가하며,
    모든 토큰이 x1로 수렴한다. 지수는 선형화에서 나온 lambda_2 = gamma a_21*와 같다(두 변형 모두)."""
    c = cfg()
    ts, tr, _ = pos_traj(variant)
    U = tr @ c["S"] @ tr.transpose(1, 2)
    assert (U[0] > 0).all() and (U > 0).all()
    assert (U <= torch.linalg.matrix_norm(c["S"], 2) + 1e-12).all()   # |U_ij| <= ||S||
    x21 = tr[:, 1] @ c["x1"]
    live = x21[:-1] < 1 - 1e-9                                         # 반올림 바닥 전까지
    assert (x21[1:][live] > x21[:-1][live]).all()
    d2 = (tr[:, 1] - c["x1"]).norm(dim=-1)
    assert (tr[-1] - c["x1"]).norm(dim=-1).max() < 1e-8
    lam = consensus_rates(c["S"], c["alpha"], c["x1"], c["a"], [1] * c["L"], variant)
    assert abs(fit_rate_band(ts, d2) / float(lam.min()) - 1) < 1e-4
    assert float(lam.min()) == float(lam[0])                           # 가장 느린 토큰은 두 번째


def test_unit_interval_box_requires_operator_norm_at_most_one():
    """주 텍스트의 양의 상자 [0,1]^{L x L}은 ||S||_op <= 1일 때만 성립한다. 이 설정의 S는 ||S|| = 1.64이고
    U_ij의 최대는 1을 넘는다. S를 ||S||로 나누어 0 < U <= 1이 되는지 본다(시간만 재척도)."""
    c = cfg()
    _, tr, _ = pos_traj("j")
    U = tr @ c["S"] @ tr.transpose(1, 2)
    nrm = float(torch.linalg.matrix_norm(c["S"], 2))
    assert nrm > 1 and float(U.max()) > 1
    X0, _ = positive_angle_init(c)
    Sn = c["S"] / nrm
    _, trn, _ = integrate(lambda X, t: field_hom(X, Sn, c["alpha"], c["a"], "j"), X0, 20.0, 0.025)
    Un = trn @ Sn @ trn.transpose(1, 2)
    assert float(Un.min()) > 0 and float(Un.max()) <= 1.0 + 1e-12


@pytest.mark.parametrize("variant", ["j", "l"])
@pytest.mark.parametrize("signs", [[1, 1, 1, 1, 1], [1, -1, 1, 1, -1], [1, -1, -1, -1, -1]])
def test_consensus_linearization_spectrum(variant, signs):
    """x_i = s_i x1 인 모든 부호 조합이 평형이고, 접공간 야코비안의 고유값이 정확히 -lambda_i
    (lambda_i = gamma sum_{j<i} a_ij*, 각 D-1중, i = 2..L)이다."""
    c = cfg()
    L, D = c["L"], c["D"]
    Xs = torch.stack([s * c["x1"] for s in signs])
    f = lambda X: field_hom(X, c["S"], c["alpha"], c["a"], variant)
    assert f(Xs).abs().max() < 1e-14
    ev = sorted_real_eigs(tangent_jacobian(f, Xs, list(range(1, L))))
    lam = consensus_rates(c["S"], c["alpha"], c["x1"], c["a"], signs, variant)
    pred = torch.sort(-lam.repeat_interleave(D - 1)).values
    assert (ev - pred).abs().max() < 1e-12
    assert (ev < 0).all()


def test_printed_variant_changes_rate_not_stability():
    """식 (11)/(27)의 Delta(x_l)과 식 (5)/(8)의 Delta(x_j)는 x_2 = -x1인 정합 상태에서 지수가 다르다
    (0.794 대 0.431). 안정성(모든 고유값 < 0)은 둘 다 같다."""
    c = cfg()
    sg = [1, -1, 1, 1, -1]
    lj = consensus_rates(c["S"], c["alpha"], c["x1"], c["a"], sg, "j")
    ll = consensus_rates(c["S"], c["alpha"], c["x1"], c["a"], sg, "l")
    assert abs(float(lj[0]) - float(ll[0])) > 0.3
    assert (lj > 0).all() and (ll > 0).all()


@pytest.mark.parametrize("variant", ["j", "l"])
def test_theorem_3_6_mixed_signs_converge_to_pm_x1(variant):
    """U_21(0) < 0인 초기값: 모든 토큰이 +-x1로 수렴하고(정리 3.6), 부호 조합의 lambda 최소값이 지수와 일치."""
    c = cfg()
    ts, tr, _ = mixed_traj(variant)
    x1 = c["x1"]
    s_final = torch.sign(tr[-1] @ x1)
    assert s_final[1] == -1                                            # sign(U_21(0))
    dist = (tr - s_final[None, :, None] * x1).norm(dim=-1)
    assert dist[-1].max() < 1e-9
    lam = consensus_rates(c["S"], c["alpha"], x1, c["a"], s_final.tolist(), variant)
    # 토큰 2는 x1만으로 움직이므로 지수가 lambda_2와 정확히 같다
    assert abs(fit_rate_band(ts, dist[:, 1]) / float(lam[0]) - 1) < 1e-4
    # 전체 합의 기울기는 가장 느린 모드(lambda_i의 최소)와 근접 모드가 섞여 완만히 접근한다
    ratio = fit_rate_band(ts, dist.sum(-1), hi=1e-3, lo=1e-9) / float(lam.min())
    assert 0.9 < ratio < 1.1


def test_exceptional_set_orthogonal_equilibrium_and_departure_rate():
    """L = 2: <x_2, S x_1> = 0이면 x_2는 정지(평형). 이 초평면 밖으로 1e-3만 벗어나면 +-x1로 수렴하고,
    U_21의 초기 성장률은 gamma a_21(xi)이다(식 (28)의 선형화)."""
    c = cfg()
    S, alpha, a, x1 = c["S"], c["alpha"], c["a"], c["x1"]
    u = unit(S @ x1)
    w = randn(gen(9), c["D"])
    xi = unit(w - (w @ u) * u)
    f = lambda X, t: field_hom(X, S, alpha, a, "j")
    _, tr, _ = integrate(f, torch.stack([x1, xi]), 10.0, 0.025)
    assert (tr[-1, 1] - xi).norm() < 1e-13
    ts, tr2, _ = integrate(f, torch.stack([x1, unit(xi + 1e-3 * u)]), 60.0, 0.025)
    assert min((tr2[-1, 1] - x1).norm(), (tr2[-1, 1] + x1).norm()) < 1e-9
    Uv = (tr2[:, 1] @ S @ x1).abs()
    grow = -fit_rate(ts, Uv, 0.0, 4.0)
    dl = F.softplus(torch.stack([x1, xi]) @ alpha)
    pred = float(x1 @ S @ x1) * float(dl[0] * torch.exp(-a * dl[1]))
    assert abs(grow / pred - 1) < 1e-3


@pytest.mark.parametrize("variant", ["j", "l"])
@pytest.mark.parametrize("L", [3, 5])
def test_saddle_eigenvalue_is_gamma_times_sum_not_a_L1(variant, L):
    """x* = (x1, ..., x1, xi), xi perp S x1: 양의 고유값은 부록의 gamma sum_{j<L} a_Lj(x*)이고(1개), 0이 D-2개,
    나머지는 -lambda_i. 주 텍스트 증명 개요의 'lambda_+ = a_L1(x*)'과는 값이 다르다."""
    c = cfg()
    S, alpha, a, x1, D = c["S"], c["alpha"], c["a"], c["x1"], c["D"]
    u = unit(S @ x1)
    w = randn(gen(7), D)
    xi = unit(w - (w @ u) * u)
    Xs = torch.stack([x1] * (L - 1) + [xi])
    f = lambda X: field_hom(X, S, alpha, a, variant)
    assert f(Xs).abs().max() < 1e-14
    ev = sorted_real_eigs(tangent_jacobian(f, Xs, list(range(1, L))))
    gamma = float(x1 @ S @ x1)
    aL = hom_a(Xs, alpha, a, variant)[L - 1, : L - 1]
    lam_plus = gamma * float(aL.sum())
    assert abs(float(ev[-1]) - lam_plus) < 1e-12
    assert int((ev.abs() < 1e-9).sum()) == D - 2
    assert int((ev > 1e-9).sum()) == 1
    assert abs(lam_plus - float(aL[0])) > 0.05                         # 'a_L1'과 다름
    stable = consensus_rates(S, alpha, x1, a, [1] * (L - 1), variant)
    expected_neg = torch.sort(-stable.repeat_interleave(D - 1)).values
    assert (ev[: len(expected_neg)] - expected_neg).abs().max() < 1e-12


def test_positivity_hypothesis_matters_sign_flip_of_u31():
    """양의 각 조건이 없으면 U_31이 부호를 바꾼다(S = I, 평면 위 세 토큰): U_31(0) = +0.052 -> -1이고
    x_3은 -x1로 간다. 즉 i >= 3 토큰의 극한 부호는 U_i1(0)의 부호로 정해지지 않는다."""
    D = 3
    S = torch.eye(D, dtype=DT)
    alpha = torch.tensor([0.5, 0.2, 0.0], dtype=DT)

    def pt(deg):
        r = math.radians(deg)
        return torch.tensor([math.cos(r), math.sin(r), 0.0], dtype=DT)

    X0 = torch.stack([pt(0), pt(25.8), pt(-87)])
    ts, tr, _ = integrate(lambda X, t: field_hom(X, S, alpha, 0.5, "j"), X0, 30.0, 0.025)
    U = tr @ S @ tr.transpose(1, 2)
    assert U[0, 2, 0] > 0 and U[0, 2, 1] < 0
    sg = torch.sign(U[:, 2, 0])
    assert int((sg[1:] != sg[:-1]).sum()) == 1
    assert (tr[-1, 1] - tr[0, 0]).norm() < 1e-6 and (tr[-1, 2] + tr[0, 0]).norm() < 1e-6


def test_theorem_3_9_time_dependent_parameters():
    """S(t), alpha(t), a(t)가 e^{-t}로 극한에 수렴(S_inf 양정부호). x1은 정지, 모두 x1로 수렴하고
    수축률은 극한 매개변수의 lambda_2와 같다(0.509)."""
    c = cfg()
    D, L, x1 = c["D"], c["L"], c["x1"]
    Sinf = pd_matrix(D, 21, 0.6)
    ainf_vec = 0.6 * unit(randn(gen(31), D))
    a0, ainf = c["a"], 0.4
    Sf = lambda t: Sinf + (c["S"] - Sinf) * math.exp(-t)
    alf = lambda t: ainf_vec + (c["alpha"] - ainf_vec) * math.exp(-t)
    af = lambda t: ainf + (a0 - ainf) * math.exp(-t)
    X0, _ = positive_angle_init(c)
    ts, tr, _ = integrate(lambda X, t: field_hom(X, Sf(t), alf(t), af(t), "j"), X0, 50.0, 0.025)
    assert (tr[:, 0] - x1).abs().max() == 0.0
    d2 = (tr[:, 1] - x1).norm(dim=-1)
    assert (tr[-1] - x1).norm(dim=-1).max() < 1e-9
    lam = consensus_rates(Sinf, ainf_vec, x1, ainf, [1] * L, "j")
    assert abs(fit_rate_band(ts, d2) / float(lam[0]) - 1) < 1e-4


# ----------------------------------------------------------------------------
# 5절: sink 지표와의 연결
# ----------------------------------------------------------------------------
def test_consensus_hidden_attention_gives_first_token_the_smallest_importance():
    """모든 토큰이 x1에 합의한 상태에서 은닉 어텐션 A_ij = gamma a_ij* 는 i - j에만 의존(토플리츠)하고,
    부록 식 (37)의 alpha_k = (1/(T-k+1)) sum_{i>=k} A_ik는 k에 대해 엄격히 증가한다. 즉 이 모형의 합의
    상태에서는 첫 토큰이 가장 작은 중요도를 갖는다."""
    c = cfg()
    T = 16
    Xc = c["x1"][None].repeat(T, 1)
    A = hom_coeffs(Xc, c["S"], c["alpha"], c["a"], "j")
    gamma = float(c["x1"] @ c["S"] @ c["x1"])
    dl = float(F.softplus(c["alpha"] @ c["x1"]))
    A = A + torch.eye(T, dtype=DT) * gamma * dl                       # l = j 항
    for k in range(1, T):
        assert torch.allclose(torch.diagonal(A, -k), torch.full((T - k,), float(A[k, 0]), dtype=DT))
    al = sink_importance(A)
    assert (al[1:] > al[:-1]).all()


# ----------------------------------------------------------------------------
# 규모 상한: D = 64, 토큰 32
# ----------------------------------------------------------------------------
def test_large_case_d64_l32_rate():
    cl = cluster_setup(D=64, L=32, seed=5, a=0.3, shift=1.0)
    X0, _ = positive_angle_init(cl, spread=0.06)
    f = lambda X, t: field_hom(X, cl["S"], cl["alpha"], cl["a"], "j")
    ts, tr, drift = integrate(f, X0, 60.0, 0.05)
    lam = consensus_rates(cl["S"], cl["alpha"], cl["x1"], cl["a"], [1] * 32, "j")
    d2 = (tr[:, 1] - cl["x1"]).norm(dim=-1)
    assert (tr[-1] - cl["x1"]).norm(dim=-1).sum() < 1e-10
    assert abs(fit_rate_band(ts, d2) / float(lam[0]) - 1) < 1e-4
    assert drift < 1e-4
