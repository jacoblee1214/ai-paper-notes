"""Adam 최소 구현의 성질 확인(pytest). 학습 없음. 갱신은 많아야 10스텝, 나머지는 순수 산술이다."""
import itertools
import math
import os
import sys

import pytest
import sympy as sp
import torch

sys.path.insert(0, os.path.dirname(__file__))
from minimal_impl import (  # noqa: E402
    AdaMaxState, AdamState, adamax_step, adamax_worst_ratio, adam_step, adam_step_efficient,
    adam_step_nobias, amsgrad_step, inf_norm_explicit, lp_norm_second_moment, one_spike_ratio,
    reddi_run, run_scalar_adam, worst_case_limit, worst_case_ratio,
)

DT = torch.float64


def rand_grads(n=5, d=7, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(d, generator=gen, dtype=DT) for _ in range(n)]


# ------------------------------------------------------------ torch.optim과의 일치

@pytest.mark.parametrize("eps", [1e-8, 1e-3, 0.5])
@pytest.mark.parametrize("beta2", [0.999, 0.95])
def test_matches_torch_adam_up_to_10_steps(eps, beta2):
    gs = rand_grads(10)
    th0 = torch.randn(7, dtype=DT, generator=torch.Generator().manual_seed(1))
    p = torch.nn.Parameter(th0.clone())
    opt = torch.optim.Adam([p], lr=1e-2, betas=(0.9, beta2), eps=eps)
    th, st = th0.clone(), AdamState.zeros_like(th0)
    for g in gs:
        p.grad = g.clone()
        opt.step()
        th = adam_step(th, g, st, alpha=1e-2, beta1=0.9, beta2=beta2, eps=eps)
        assert torch.allclose(th, p.detach(), atol=1e-14, rtol=1e-12)


def test_eps_position_is_outside_sqrt():
    """PyTorch와 논문 모두 sqrt(v_hat) + eps. sqrt(v_hat + eps)는 큰 eps에서 눈에 띄게 다르다."""
    g = rand_grads(1)[0]
    eps = 0.1
    th0 = torch.zeros(7, dtype=DT)
    ours = adam_step(th0, g, AdamState.zeros_like(th0), alpha=1.0, eps=eps)
    p = torch.nn.Parameter(th0.clone())
    opt = torch.optim.Adam([p], lr=1.0, eps=eps)
    p.grad = g.clone()
    opt.step()
    assert torch.allclose(ours, p.detach(), atol=1e-14)
    inside = th0 - g / torch.sqrt(g * g + eps)
    assert not torch.allclose(inside, p.detach(), atol=1e-3)


def test_efficient_form_needs_eps_hat():
    """2절 끝의 효율적 순서는 eps_hat = eps*sqrt(1-b2^t)일 때만 알고리즘 1과 같다."""
    gs = rand_grads(10, seed=3)
    th = th2 = torch.zeros(7, dtype=DT)
    s1, s2 = AdamState.zeros_like(th), AdamState.zeros_like(th)
    for g in gs:
        th = adam_step(th, g, s1, alpha=0.1, eps=1e-3)
        th2 = adam_step_efficient(th2, g, s2, alpha=0.1, eps=1e-3)
    assert torch.allclose(th, th2, atol=1e-13)
    # 같은 eps를 eps_hat 자리에 그대로 쓰면 첫 스텝부터 어긋난다
    g = gs[0]
    a = adam_step(torch.zeros(7, dtype=DT), g, AdamState.zeros_like(g), alpha=0.1, eps=1e-1)
    st = AdamState.zeros_like(g)
    st.t = 1
    st.m = 0.1 * g
    st.v = 0.001 * g * g
    alpha_t = 0.1 * math.sqrt(1 - 0.999) / (1 - 0.9)
    naive = -alpha_t * st.m / (st.v.sqrt() + 1e-1)
    assert not torch.allclose(a, naive, rtol=1e-2)


def test_adamax_matches_torch_adamax():
    """torch.optim.Adamax는 |g|에 eps를 더한다. eps=0이면 알고리즘 2와 정확히 같다."""
    gs = rand_grads(10, seed=5)
    th0 = torch.zeros(7, dtype=DT)
    p = torch.nn.Parameter(th0.clone())
    opt = torch.optim.Adamax([p], lr=2e-3, betas=(0.9, 0.999), eps=0.0)
    th, st = th0.clone(), AdaMaxState.zeros_like(th0)
    for g in gs:
        p.grad = g.clone()
        opt.step()
        th = adamax_step(th, g, st)
        assert torch.allclose(th, p.detach(), atol=1e-15, rtol=1e-12)


# ------------------------------------------------------------ 3절: 편향 보정

def test_bias_correction_derivation_sympy():
    """식 (1)-(4): v_t = (1-b2) sum b2^{t-i} g_i^2 이고 정상 분포면 E[v_t] = E[g^2](1-b2^t)."""
    b, t, i, s = sp.symbols("beta t i s", positive=True)
    weight_sum = sp.summation(b ** (t - i), (i, 1, t))
    assert sp.simplify((1 - b) * weight_sum - (1 - b ** t)) == 0
    # 1차 모멘트도 같은 꼴: E[m_t] = E[g](1-b1^t)
    for T in range(1, 8):
        expr = sum((1 - b) * b ** (T - k) for k in range(1, T + 1))
        assert sp.simplify(expr - (1 - b ** T)) == 0


def exact_expectations(values, probs, beta, T, power):
    """iid g_i가 유한 분포를 따를 때 E[EMA_T of g^power]를 전수 열거로 정확히 계산한다(Fraction)."""
    from fractions import Fraction as F
    beta = F(beta)
    tot = F(0)
    for combo in itertools.product(range(len(values)), repeat=T):
        pr = F(1)
        ema = F(0)
        for idx in combo:
            pr *= probs[idx]
            ema = beta * ema + (1 - beta) * F(values[idx]) ** power
        tot += pr * ema
    return tot


def test_unbiased_after_correction_exact_enumeration():
    """3점 분포(정상), t = 1..7 전수 열거: E[v_t] = E[g^2](1-b2^t), E[m_t] = E[g](1-b1^t).
    보정한 v_hat, m_hat의 기댓값은 E[g^2], E[g]와 정확히 같다(유리수 산술)."""
    from fractions import Fraction as F
    vals = [F(-1), F(1, 2), F(3)]
    probs = [F(1, 5), F(2, 5), F(2, 5)]
    Eg = sum(p * v for p, v in zip(probs, vals))
    Eg2 = sum(p * v * v for p, v in zip(probs, vals))
    b1, b2 = F(9, 10), F(999, 1000)
    for T in range(1, 8):
        Ev = exact_expectations(vals, probs, b2, T, 2)
        Em = exact_expectations(vals, probs, b1, T, 1)
        assert Ev == Eg2 * (1 - b2 ** T)
        assert Em == Eg * (1 - b1 ** T)
        assert Ev / (1 - b2 ** T) == Eg2 and Em / (1 - b1 ** T) == Eg


def test_nonstationary_zeta_term_is_nonzero():
    """식 (3)의 zeta: E[g_i^2]가 시간에 따라 변하면 보정 후에도 편향이 남는다. 분산이 1에서 4로 커지는 수열."""
    b2, T = 0.9, 6
    second = [1.0] * 3 + [4.0] * 3
    ev = 0.0
    for s in second:
        ev = b2 * ev + (1 - b2) * s
    vhat_mean = ev / (1 - b2 ** T)
    assert abs(vhat_mean - second[-1]) > 0.5  # 최근 값 4와 달라진다
    assert 1.0 < vhat_mean < 4.0


def test_first_step_without_bias_correction_is_inflated():
    """첫 스텝: 보정하면 |Delta| = alpha, 보정 없으면 alpha*(1-b1)/sqrt(1-b2) (b2=0.999에서 3.16배, 0.9999에서 10배)."""
    g = torch.tensor([0.37, -2.0, 5e-3], dtype=DT)
    th = torch.zeros(3, dtype=DT)
    for b2, factor in [(0.999, 0.1 / math.sqrt(0.001)), (0.9999, 0.1 / math.sqrt(0.0001))]:
        with_bc = adam_step(th, g, AdamState.zeros_like(th), alpha=1.0, beta2=b2, eps=0.0)
        no_bc = adam_step_nobias(th, g, AdamState.zeros_like(th), alpha=1.0, beta2=b2, eps=0.0)
        assert torch.allclose(with_bc.abs(), torch.ones(3, dtype=DT), atol=1e-12)
        assert torch.allclose(no_bc.abs(), torch.full((3,), factor, dtype=DT), rtol=1e-9)


# ------------------------------------------------------------ 2.1절: 스텝 크기 상한

@pytest.mark.parametrize("beta1,beta2", [(0.9, 0.999), (0.5, 0.999), (0.9, 0.99), (0.9, 0.9), (0.0, 0.999)])
def test_one_spike_matches_paper_bound(beta1, beta2):
    """기울기가 0이다가 한 번 튀는 수열: 상한 min-case 식과 일치하고 단조 증가해 극한 (1-b1)/sqrt(1-b2)에 접근."""
    vals = [one_spike_ratio(beta1, beta2, t) for t in range(1, 400)]
    # 알고리즘 1을 실제로 돌린 값과 닫힌 식이 같다
    for t in (1, 2, 10, 50):
        d = run_scalar_adam([0.0] * (t - 1) + [3.7], alpha=1.0, beta1=beta1, beta2=beta2)[-1]
        assert d == pytest.approx(one_spike_ratio(beta1, beta2, t), rel=1e-12)
    limit = (1 - beta1) / math.sqrt(1 - beta2)
    assert max(vals) <= max(limit, 1.0) * (1 + 1e-12)
    # 논문 문장: (1-b1) > sqrt(1-b2)이면 상한이 alpha보다 크다
    if (1 - beta1) > math.sqrt(1 - beta2):
        assert limit > 1.0 and vals[-1] > 1.0


def test_paper_bound_is_not_a_bound_for_all_sequences():
    """우리 검산: 2.1절의 상한은 '한 번 튀는' 수열에서만 맞다. 모든 수열에 대한 sup은
    sqrt(sum a_i^2/b_i)이고, 극한은 (1-b1)/sqrt(1-b2)/sqrt(1-b1^2/b2)로 더 크다(기본값에서 7.27 대 3.16)."""
    b1, b2 = 0.9, 0.999
    sup, g = worst_case_ratio(b1, b2, 500)
    d = run_scalar_adam(g, alpha=1.0, beta1=b1, beta2=b2)[-1]
    assert d == pytest.approx(sup, rel=1e-10)          # 알고리즘 1을 직접 돌려도 닫힌 식과 같다
    assert sup > (1 - b1) / math.sqrt(1 - b2)           # t = 500에서 이미 한 번 튀는 수열의 극한 3.16을 넘는다
    assert worst_case_limit(b1, b2) == pytest.approx(7.2703, abs=1e-3)


def test_paper_alpha_bound_fails_when_equal_case():
    """(1-b1) = sqrt(1-b2)이면 논문은 |Delta| < alpha라고 하지만, b1=0.9, b2=0.99에서 sup는 2.35 alpha이다."""
    b1, b2 = 0.9, 0.99
    assert (1 - b1) == pytest.approx(math.sqrt(1 - b2))
    assert worst_case_limit(b1, b2) == pytest.approx(2.3452, abs=1e-3)
    sup, g = worst_case_ratio(b1, b2, 300)
    assert run_scalar_adam(g, 1.0, b1, b2)[-1] > 2.2  # t = 300의 유한 시점 값 2.29 (극한 2.35)


def test_random_sequences_stay_below_sup():
    """무작위 수열은 모두 닫힌 식 sup 아래(Cauchy-Schwarz)."""
    gen = torch.Generator().manual_seed(7)
    sup, _ = worst_case_ratio(0.9, 0.999, 30)
    for _ in range(50):
        g = torch.randn(30, generator=gen, dtype=DT).tolist()
        assert abs(run_scalar_adam(g, 1.0, 0.9, 0.999)[-1]) <= sup + 1e-12


def test_typical_snr_below_one_for_iid_noise():
    """정상 잡음 기울기(평균 0, 분산 1)에서는 |m_hat/sqrt(v_hat)|가 1보다 한참 작다: 논문의 'SNR이 0에 가까워진다'.
    닫힌 식: 평균 0이면 E[m_hat^2] = (1-b1)/(1+b1) 근방이고 sqrt(v_hat) ~ 1이다."""
    gen = torch.Generator().manual_seed(11)
    g = torch.randn(2000, generator=gen, dtype=DT).tolist()
    d = [abs(x) for x in run_scalar_adam(g, 1.0, 0.9, 0.999)[500:]]
    rms = math.sqrt(sum(x * x for x in d) / len(d))
    assert rms == pytest.approx(math.sqrt(0.1 / 1.9), abs=0.05)  # 약 0.23


# ------------------------------------------------------------ 2.1절: 기울기 상수 배 불변

@pytest.mark.parametrize("c", [1e-3, 7.0, 1e4, -3.0])
def test_scale_invariance_when_eps_zero(c):
    gs = rand_grads(10, seed=9)
    th = th2 = torch.zeros(7, dtype=DT)
    s1, s2 = AdamState.zeros_like(th), AdamState.zeros_like(th)
    for g in gs:
        th = adam_step(th, g, s1, alpha=0.01, eps=0.0)
        th2 = adam_step(th2, c * g, s2, alpha=0.01, eps=0.0)
    if c > 0:
        assert torch.allclose(th2, th, rtol=1e-10, atol=1e-14)
    else:  # 음수 배는 갱신 방향이 뒤집힌다 (m_hat은 부호를 따르고 sqrt(v_hat)는 |c|배)
        assert torch.allclose(th2, -th, rtol=1e-10, atol=1e-14)


def test_eps_breaks_invariance_at_scale_eps():
    """eps > 0이면 상대 오차 = eps/(c*sqrt(v_hat)+eps) (m_hat이 c배이므로). |g| ~ eps에서 50%."""
    g = torch.tensor([1.0, -1.0], dtype=DT)
    eps = 1e-8
    base = adam_step(torch.zeros(2, dtype=DT), g, AdamState.zeros_like(g), alpha=1.0, eps=0.0)
    for c, expect in [(1.0, 1e-8 / (1 + 1e-8)), (1e-8, 0.5), (1e-10, 1e-8 / (1e-10 + 1e-8)), (1e-4, 1e-4 * 1.0)]:
        out = adam_step(torch.zeros(2, dtype=DT), c * g, AdamState.zeros_like(g), alpha=1.0, eps=eps)
        rel = ((out - base).abs() / base.abs()).max().item()
        assert rel == pytest.approx(eps / (c + eps), rel=1e-6)
        if c in (1e-8, 1e-10):
            assert rel == pytest.approx(expect, rel=1e-6)


# ------------------------------------------------------------ 7.1절: AdaMax

def test_adamax_limit_from_lp_norms():
    """식 (8)-(11): p -> infinity에서 (v_t)^{1/p}가 max(b2^{t-i}|g_i|)로 수렴. 오차는 O(1/p) (최대 t^{1/p} - 1)."""
    gen = torch.Generator().manual_seed(2)
    g = (torch.randn(40, generator=gen, dtype=DT) * 3).tolist()
    target = inf_norm_explicit(g, 0.999)
    errs = [abs(lp_norm_second_moment(g, 0.999, p) - target) / target for p in (2, 8, 32, 128, 512, 2048)]
    assert all(a > b for a, b in zip(errs, errs[1:]))
    assert errs[-1] < 1e-3
    # 상한: 합의 항 수 t개이므로 (v)^{1/p} <= t^{1/p} * target
    assert lp_norm_second_moment(g, 0.999, 8) <= len(g) ** (1 / 8) * target * (1 + 1e-12)


def test_recursion_equals_explicit_max():
    """식 (12) u_t = max(b2 u_{t-1}, |g_t|)는 식 (11)과 같은 값."""
    gen = torch.Generator().manual_seed(4)
    g = torch.randn(60, generator=gen, dtype=DT).tolist()
    u = 0.0
    for t in range(1, len(g) + 1):
        u = max(0.999 * u, abs(g[t - 1]))
        assert u == pytest.approx(inf_norm_explicit(g[:t], 0.999), rel=1e-14)


def test_p2_is_adam_with_squared_beta2():
    """식 (6)에서 p = 2이면 v_t = b2^2 v + (1-b2^2) g^2 이므로 b2' = b2^2인 Adam의 2차 모멘트와 같다."""
    gen = torch.Generator().manual_seed(6)
    g = torch.randn(25, generator=gen, dtype=DT).tolist()
    v = 0.0
    for x in g:
        v = 0.95 ** 2 * v + (1 - 0.95 ** 2) * x * x
    assert math.sqrt(v) == pytest.approx(lp_norm_second_moment(g, 0.95, 2.0), rel=1e-12)


def test_adamax_step_bound_slightly_above_alpha():
    """논문은 |Delta| <= alpha라고 쓰지만, |g_i| <= u_t / b2^{t-i}라서 엄밀한 sup는 sum w_i b2^{-(t-i)} > 1이다.
    기본값에서 극한 (1-b1)/(1-b1/b2) = 1.00909. g_i = b2^{-(t-i)} (지수로 커지는 수열)에서 달성된다."""
    b1, b2, t = 0.9, 0.999, 3000
    sup = adamax_worst_ratio(b1, b2, t)
    assert sup == pytest.approx((1 - b1) / (1 - b1 / b2), rel=1e-9)
    g = [b2 ** (-(t - i)) for i in range(1, t + 1)]
    m = u = 0.0
    for k, x in enumerate(g, start=1):
        m = b1 * m + (1 - b1) * x
        u = max(b2 * u, abs(x))
    assert (m / (1 - b1 ** t)) / u == pytest.approx(sup, rel=1e-9)
    assert sup > 1.0
    # 기울기가 상수이면 상한 alpha 안
    m = u = 0.0
    for k in range(1, 200):
        m = b1 * m + (1 - b1) * 1.0
        u = max(b2 * u, 1.0)
        assert abs(m / (1 - b1 ** k)) / u <= 1.0 + 1e-12


# ------------------------------------------------------------ Reddi 외 반례 (순수 산술)

@pytest.mark.parametrize("C", [3.0, 10.0])
def test_reddi_counterexample_adam_ends_at_wrong_corner(C):
    """C > 2, b1 = 0, b2 = 1/(1+C^2), alpha < sqrt(1-b2): Adam은 x = +1(최악)로 간다. 3스텝마다 regret >= 2C-4."""
    T = 3000
    for method in ("adam", "adam_debias"):
        xs, reg = reddi_run(C=C, T=T, alpha=0.9, method=method)
        assert xs[-1] == 1.0 and xs[-4] == 1.0 and xs[-7] == 1.0  # t mod 3 == 1에서 x = 1 (증명의 x_{3t+4} = 1)
        assert reg[-1] / T > 0.9 * (2 * C - 4) / 3
        assert reg[-1] / T > reg[T // 2 - 1] / (T // 2) * 0.95  # 평균 regret이 줄지 않는다


@pytest.mark.parametrize("C", [3.0, 10.0])
def test_reddi_amsgrad_goes_to_optimum(C):
    T = 3000
    xs, reg = reddi_run(C=C, T=T, alpha=0.9, method="amsgrad")
    assert xs[-1] < -0.9
    assert reg[-1] / T < 0.05
    assert reg[-1] / T < reg[T // 10 - 1] / (T // 10)  # 평균 regret이 줄어든다


def test_reddi_failure_requires_tuned_beta2():
    """같은 수열이라도 b2를 키우면(0.999) Adam도 -1로 간다. 반례는 문제를 정한 뒤 b2 = 1/(1+C^2)을 맞춘 것이다."""
    xs, reg = reddi_run(C=3.0, T=3000, alpha=0.9, beta2=0.999, method="adam_debias")
    assert xs[-1] < -0.9
    assert reg[-1] / 3000 < 0.05


def test_reddi_threshold_arithmetic():
    """증명의 식 (6) 마지막 줄: b2 = 1/(1+C^2)이면 b2*C^2 + (1-b2) = 2(1-b2)."""
    for C in (2.5, 3.0, 10.0, 100.0):
        b2 = 1 / (1 + C * C)
        assert b2 * C * C + (1 - b2) == pytest.approx(2 * (1 - b2), rel=1e-12)
        # 따라서 sqrt(2)*alpha/sqrt(n (b2 C^2 + 1 - b2)) = alpha/sqrt(n (1-b2)): T2 >= T1이 정확히 성립하는 경계
        n = 301
        lhs = math.sqrt(2) / math.sqrt(n * (b2 * C * C + 1 - b2))
        assert lhs == pytest.approx(1 / math.sqrt(n * (1 - b2)), rel=1e-12)


# ------------------------------------------------------------ 메모리 산술

def test_state_memory_is_two_copies():
    """Adam 상태는 파라미터와 같은 크기의 m, v 두 벌. 7B 파라미터, fp32 상태면 56 GB."""
    n = 7_000_000_000
    assert 2 * n * 4 / 1e9 == pytest.approx(56.0)
    th = torch.zeros(10, dtype=DT)
    st = AdamState.zeros_like(th)
    assert st.m.numel() + st.v.numel() == 2 * th.numel()
    # AMSGrad는 한 벌 더
    st2 = AdamState.zeros_like(th)
    amsgrad_step(th, torch.ones(10, dtype=DT), st2)
    assert st2.vmax is not None


# ------------------------------------------------------------ 5절: AdaGrad와의 대응, L2 대 분리된 weight decay

def test_adagrad_limit_needs_bias_correction():
    """5절: beta1 = 0, beta2 -> 1이면 v_hat_t -> (1/t) sum g_i^2 이고 alpha_t = alpha/sqrt(t)와 합쳐 AdaGrad가 된다.
    편향 보정이 없으면 같은 극한에서 v_t -> 0이라 갱신이 폭발한다(5절 마지막 문장)."""
    gen = torch.Generator().manual_seed(8)
    g = torch.randn(30, generator=gen, dtype=torch.float64).tolist()
    b2 = 1 - 1e-12
    v = 0.0
    for t, x in enumerate(g, start=1):
        v = b2 * v + (1 - b2) * x * x
        v_hat = v / (1 - b2 ** t)
        assert v_hat == pytest.approx(sum(y * y for y in g[:t]) / t, rel=1e-3)
    # 편향 보정 없는 v_t는 0으로 간다
    assert v < 1e-9
    ada = [-0.5 / math.sqrt(t) * g[t - 1] / math.sqrt(sum(y * y for y in g[:t]) / t) for t in range(1, 31)]
    ada2 = [-0.5 * g[t - 1] / math.sqrt(sum(y * y for y in g[:t])) for t in range(1, 31)]
    assert ada == pytest.approx(ada2, rel=1e-12)  # t^{-1/2} * 1/sqrt(mean) = 1/sqrt(sum)


def _run_torch_adam(wd, decoupled, lam_grad, steps=10, alpha=1e-3, lam=0.1):
    th0 = torch.tensor([1.0, 1.0], dtype=DT)
    p = torch.nn.Parameter(th0.clone())
    o = torch.optim.Adam([p], lr=alpha, weight_decay=wd if wd else 0.0, decoupled_weight_decay=decoupled)
    for _ in range(steps):
        p.grad = lam_grad.clone()
        o.step()
    return p.detach() - th0


def test_l2_vs_decoupled_decay_per_coordinate():
    """L2 항 lambda*theta는 기울기에 섞여 sqrt(v_hat)로 나뉘므로, 손실 기울기가 큰 좌표일수록 weight decay가 약해진다.
    분리된 weight decay(AdamW 방식)는 좌표와 무관. 손실 기울기 (1, 100) 일정, theta = (1, 1), 10스텝.
    decay 효과 = (weight decay를 켠 결과) - (끈 결과). L2 쪽 비는 약 100, 분리 쪽 비는 1."""
    lg = torch.tensor([1.0, 100.0], dtype=DT)
    base = _run_torch_adam(0.0, False, lg)
    l2 = _run_torch_adam(0.1, False, lg) - base
    dec = _run_torch_adam(0.1, True, lg) - base
    assert (l2[0] / l2[1]).abs().item() > 50      # 기울기가 1인 좌표가 100인 좌표보다 약 100배 더 줄어든다
    assert (dec[0] / dec[1]).item() == pytest.approx(1.0, abs=1e-3)


def test_l2_only_gradient_gives_alpha_sized_step_regardless_of_lambda():
    """손실 기울기가 0이면 L2 쪽 기울기는 lambda*theta뿐이고 Adam은 그것을 sqrt(v_hat)로 정규화해 크기 alpha의 스텝을 낸다.
    lambda를 100배 줄여도 첫 스텝의 수축량이 같다(분리 쪽은 alpha*lambda)."""
    alpha = 0.1
    zero = torch.zeros(2, dtype=DT)
    for lam in (0.1, 0.001):
        p = torch.nn.Parameter(torch.ones(2, dtype=DT))
        o = torch.optim.Adam([p], lr=alpha, weight_decay=lam, eps=1e-12)
        p.grad = zero.clone(); o.step()
        assert (1 - p.detach()).tolist() == pytest.approx([alpha, alpha], abs=1e-6)
        q = torch.nn.Parameter(torch.ones(2, dtype=DT))
        o = torch.optim.Adam([q], lr=alpha, weight_decay=lam, decoupled_weight_decay=True)
        q.grad = zero.clone(); o.step()
        assert (1 - q.detach()).tolist() == pytest.approx([alpha * lam, alpha * lam], abs=1e-9)
