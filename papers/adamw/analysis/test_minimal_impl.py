"""AdamW(arXiv:1711.05101) 최소 구현의 성질 시험. 학습 없음, float64, 무작위 텐서와 닫힌 식 수열.
실행: python -m pytest analysis -q
"""
import math

import pytest
import torch

import minimal_impl as mi

D = torch.float64


def _quad(d=6, seed=0):
    """f(theta) = 0.5 theta^T A theta - b^T theta 의 기울기 함수 (대칭 양정부호 A). 손실이 아니라 기울기 수열을 만들기 위한 닫힌 식."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(d, d, generator=g, dtype=D)
    A = X @ X.T / d + 0.5 * torch.eye(d, dtype=D)
    b = torch.randn(d, generator=g, dtype=D)
    return (lambda th: A @ th - b), torch.randn(d, generator=g, dtype=D)


# ------------------------------------------------------------ 명제 1

@pytest.mark.parametrize("etas", [[1.0] * 10, [1.0, 0.9, 0.8, 0.5, 0.5, 0.3, 0.2, 0.1, 0.05, 0.0]])
def test_prop1_sgd_l2_equals_weight_decay_with_lambda_over_alpha(etas):
    grad_fn, th0 = _quad()
    alpha, lam = 0.05, 0.02
    lam_p = mi.l2_coefficient_for_sgd_wd(lam, alpha)
    a = b = th0.clone()
    ma = mb = torch.zeros_like(th0)
    for eta in etas:
        a, ma = mi.sgd_step(a, grad_fn(a), ma, alpha, 0.0, lam_p, eta, decoupled=False)
        b, mb = mi.sgd_step(b, grad_fn(b), mb, alpha, 0.0, lam, eta, decoupled=True)
    assert (a - b).abs().max() < 1e-14


def test_prop1_needs_lambda_prime_equal_lambda_over_alpha_not_lambda():
    grad_fn, th0 = _quad()
    alpha, lam = 0.05, 0.02
    a, _ = mi.sgd_step(th0, grad_fn(th0), torch.zeros_like(th0), alpha, 0.0, lam, 1.0, decoupled=False)  # lam' = lam (틀린 계수)
    b, _ = mi.sgd_step(th0, grad_fn(th0), torch.zeros_like(th0), alpha, 0.0, lam, 1.0, decoupled=True)
    # 차이는 (1 - alpha)*lam*theta
    assert torch.allclose(a - b, (1 - alpha) * lam * th0, atol=1e-14)


def test_prop1_is_exact_only_without_momentum():
    """명제 1은 모멘텀 없는 SGD의 말이다. 알고리즘 1의 L2는 감쇠 항이 모멘텀 버퍼에 들어가 약 1/(1-beta1)배로 누적된다."""
    grad_fn, th0 = _quad()
    alpha, lam, beta = 0.05, 0.02, 0.9
    def run(lam_p, decoupled, lam_use):
        th, m = th0.clone(), torch.zeros_like(th0)
        for _ in range(10):
            th, m = mi.sgd_step(th, grad_fn(th), m, alpha, beta, lam_use, 1.0, decoupled)
        return th
    wd = run(None, True, lam)
    l2_naive = run(None, False, mi.l2_coefficient_for_sgd_wd(lam, alpha))
    l2_scaled = run(None, False, mi.l2_coefficient_for_sgd_wd(lam, alpha) * (1 - beta))
    assert (wd - l2_naive).abs().max() > 1e-3            # lambda' = lambda/alpha는 모멘텀에서 맞지 않는다
    assert (wd - l2_scaled).abs().max() < (wd - l2_naive).abs().max()   # (1-beta)로 줄이면 가까워진다
    assert (wd - l2_scaled).abs().max() > 1e-6           # 그래도 정확히 같지는 않다


def test_algorithm1_l2_matches_torch_sgd_weight_decay_constant_eta():
    grad_fn, th0 = _quad()
    alpha, lam, beta = 0.05, 0.02, 0.9
    p = th0.clone().requires_grad_(True)
    opt = torch.optim.SGD([p], lr=alpha, momentum=beta, weight_decay=lam)
    th, m = th0.clone(), torch.zeros_like(th0)
    for _ in range(10):
        p.grad = grad_fn(p.detach()).clone()
        opt.step()
        th, m = mi.sgd_step(th, grad_fn(th), m, alpha, beta, lam, 1.0, decoupled=False)
    assert (p.detach() - th).abs().max() < 1e-12


def test_paper_momentum_scales_eta_inside_buffer_unlike_torch_when_eta_varies():
    """논문 8행은 eta_t를 새 기울기에만 곱한다(m = beta*m + eta*alpha*g). torch SGD는 lr을 버퍼 전체에 곱한다. eta가 변하면 다르다."""
    grad_fn, th0 = _quad()
    alpha, beta = 0.05, 0.9
    etas = [1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.1, 0.05, 0.01]
    p = th0.clone().requires_grad_(True)
    th, m = th0.clone(), torch.zeros_like(th0)
    opt = torch.optim.SGD([p], lr=alpha, momentum=beta)
    for eta in etas:
        opt.param_groups[0]["lr"] = alpha * eta
        p.grad = grad_fn(p.detach()).clone()
        opt.step()
        th, m = mi.sgd_step(th, grad_fn(th), m, alpha, beta, 0.0, eta)
    assert (p.detach() - th).abs().max() > 1e-4
    # eta 일정이면 같다
    p2 = th0.clone().requires_grad_(True)
    opt2 = torch.optim.SGD([p2], lr=alpha, momentum=beta)
    th, m = th0.clone(), torch.zeros_like(th0)
    for _ in range(10):
        p2.grad = grad_fn(p2.detach()).clone()
        opt2.step()
        th, m = mi.sgd_step(th, grad_fn(th), m, alpha, beta, 0.0, 1.0)
    assert (p2.detach() - th).abs().max() < 1e-12


# ------------------------------------------------------------ 알고리즘 2와 torch

def _run_adam(grad_fn, th0, decoupled, lam, etas, alpha):
    th, st = th0.clone(), mi.AdamState.zeros_like(th0)
    for eta in etas:
        th, st = mi.adam_step(th, grad_fn(th), st, alpha=alpha, lam=lam, eta=eta, decoupled=decoupled)
    return th


def _run_torch(opt_cls, grad_fn, th0, etas, alpha, weight_decay):
    p = th0.clone().requires_grad_(True)
    opt = opt_cls([p], lr=alpha, weight_decay=weight_decay)
    for eta in etas:
        opt.param_groups[0]["lr"] = alpha * eta
        p.grad = grad_fn(p.detach()).clone()
        opt.step()
    return p.detach()


ETAS_FIXED = [1.0] * 10
ETAS_SCHED = [1.0, 0.95, 0.9, 0.8, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1]


@pytest.mark.parametrize("etas", [ETAS_FIXED, ETAS_SCHED])
def test_adamw_matches_torch_adamw_with_lam_equals_lr_times_weight_decay(etas):
    grad_fn, th0 = _quad()
    alpha, lam = 1e-2, 0.2
    wd = mi.paper_lam_to_torch_wd(alpha, lam)
    mine = _run_adam(grad_fn, th0, True, lam, etas, alpha)
    ref = _run_torch(torch.optim.AdamW, grad_fn, th0, etas, alpha, wd)
    assert (mine - ref).abs().max() < 1e-12


def test_paper_lambda_passed_as_torch_weight_decay_is_alpha_times_weaker():
    grad_fn, th0 = _quad()
    alpha, lam = 1e-2, 0.2
    mine = _run_adam(grad_fn, th0, True, lam, ETAS_FIXED, alpha)
    ref = _run_torch(torch.optim.AdamW, grad_fn, th0, ETAS_FIXED, alpha, lam)  # weight_decay = lam (변환 안 함)
    assert (mine - ref).abs().max() > 1e-2
    assert mi.torch_wd_to_paper_lam(alpha, lam) == pytest.approx(alpha * lam)


@pytest.mark.parametrize("etas", [ETAS_FIXED, ETAS_SCHED])
def test_adam_l2_matches_torch_adam_weight_decay(etas):
    grad_fn, th0 = _quad()
    alpha, lam = 1e-2, 0.2
    mine = _run_adam(grad_fn, th0, False, lam, etas, alpha)
    ref = _run_torch(torch.optim.Adam, grad_fn, th0, etas, alpha, lam)
    assert (mine - ref).abs().max() < 1e-12


def test_adam_l2_and_adamw_differ_and_torch_adam_weight_decay_is_l2():
    grad_fn, th0 = _quad()
    a = _run_adam(grad_fn, th0, False, 0.2, ETAS_FIXED, 1e-2)
    b = _run_adam(grad_fn, th0, True, 0.2, ETAS_FIXED, 1e-2)
    assert (a - b).abs().max() > 1e-3


# ------------------------------------------------------------ 명제 2

def test_prop2_first_adam_l2_step_is_alpha_sign_of_g_so_lambda_is_invisible_unless_sign_flips():
    alpha, eps, lam_p = 1e-3, 1e-8, 0.1
    theta = torch.ones(2, dtype=D)
    grad = torch.tensor([10.0, 0.001], dtype=D)     # 두 번째 좌표는 |grad| < lam'*|theta|여도 부호가 같다
    st = mi.AdamState.zeros_like(theta)
    a, _ = mi.adam_step(theta, grad, st, alpha=alpha, lam=lam_p, decoupled=False)
    st0 = mi.AdamState.zeros_like(theta)
    n, _ = mi.adam_step(theta, grad, st0, alpha=alpha, lam=0.0, decoupled=False)
    assert torch.allclose(a, n, atol=1e-9)           # L2를 넣어도 첫 스텝은 사실상 같다(alpha*sign)
    stw = mi.AdamState.zeros_like(theta)
    w, _ = mi.adam_step(theta, grad, stw, alpha=alpha, lam=lam_p * alpha, decoupled=True)
    assert torch.allclose(n - w, lam_p * alpha * theta, atol=1e-12)   # AdamW는 eta*lam*theta만큼 더 줄인다


def test_prop2_no_l2_coefficient_for_nonscalar_preconditioner():
    g = torch.Generator().manual_seed(1)
    thetas = torch.randn(200, 8, generator=g, dtype=D)
    s = torch.exp(torch.randn(8, generator=g, dtype=D))
    lam_p, resid = mi.best_l2_residual(1.0 / s, alpha=0.1, lam=0.01, thetas=thetas)
    assert resid > 0.3                                # 비균일 s: 어떤 lam'도 맞지 않는다
    lam_p, resid = mi.best_l2_residual(torch.full((8,), 0.25, dtype=D), alpha=0.1, lam=0.01, thetas=thetas)
    assert resid < 1e-14                              # M = kI: lam' = lam/(alpha*k)
    assert lam_p == pytest.approx(0.01 / (0.1 * 0.25))


def test_adam_l2_effective_decay_scales_as_inverse_gradient_noise_but_adamw_does_not():
    """잡음이 지배하는 기울기(g = sigma*xi)에서 L2의 감쇠 기여는 alpha*lam'*theta/sigma(좌표별), AdamW는 lam*theta로 sigma와 무관."""
    g = torch.Generator().manual_seed(3)
    T = 20000
    sigma = torch.tensor([0.3, 3.0, 30.0], dtype=D)
    xi = torch.randn(T, 3, generator=g, dtype=D) * sigma
    theta = torch.ones(3, dtype=D)
    alpha, lam_p = 1e-3, 0.01
    def mean_step(reg):
        st, tot = mi.AdamState.zeros_like(theta), torch.zeros(3, dtype=D)
        for t in range(T):
            gt = xi[t] + reg * theta
            st.t += 1
            st.m = 0.9 * st.m + 0.1 * gt
            st.v = 0.999 * st.v + 0.001 * gt * gt
            if t >= 5000:
                tot += alpha * (st.m / (1 - 0.9 ** st.t)) / (torch.sqrt(st.v / (1 - 0.999 ** st.t)) + 1e-8)
        return tot / (T - 5000)
    eff = mean_step(lam_p) - mean_step(0.0)           # L2가 만든 평균 변위(공통 난수)
    expected = alpha * lam_p * theta / sigma
    assert torch.allclose(eff, expected, rtol=0.1)
    assert eff[0] / eff[2] == pytest.approx(100.0, rel=0.1)   # sigma가 100배 크면 감쇠가 100분의 1
    # AdamW의 감쇠는 어느 좌표에서나 eta*lam*theta
    st = mi.AdamState.zeros_like(theta)
    w, _ = mi.adam_step(theta, torch.zeros(3, dtype=D), st, alpha=alpha, lam=1e-4, decoupled=True)
    assert torch.allclose(theta - w, 1e-4 * theta, atol=1e-12)


def test_adamw_update_is_invariant_to_loss_scale_but_adam_l2_is_not():
    g = torch.Generator().manual_seed(4)
    th0 = torch.randn(5, generator=g, dtype=D)
    grads = torch.randn(10, 5, generator=g, dtype=D)
    def run(scale, decoupled):
        th, st = th0.clone(), mi.AdamState.zeros_like(th0)
        for t in range(10):
            th, st = mi.adam_step(th, scale * grads[t], st, alpha=1e-2, lam=0.1 if decoupled else 10.0, decoupled=decoupled)
        return th
    assert (run(1.0, True) - run(1e3, True)).abs().max() < 1e-6      # AdamW: 불변(eps 영향만)
    assert (run(1.0, False) - run(1e3, False)).abs().max() > 1e-3    # Adam+L2: 정규화 강도가 상대적으로 바뀐다


# ------------------------------------------------------------ 명제 3

def test_prop3_fixed_preconditioner_wd_equals_scale_adjusted_l2_in_proof_form():
    g = torch.Generator().manual_seed(5)
    d, alpha, lam = 7, 0.05, 0.02
    s = torch.exp(torch.randn(d, generator=g, dtype=D))
    th = torch.randn(d, generator=g, dtype=D)
    grad = torch.randn(d, generator=g, dtype=D)
    # f_sreg = f + (lam'/2)||theta*sqrt(s)||^2 의 기울기를 autograd로 확인(한 번)
    lam_p = lam / alpha
    t = th.clone().requires_grad_(True)
    reg = 0.5 * lam_p * ((t * torch.sqrt(s)) ** 2).sum()
    reg.backward()
    assert torch.allclose(t.grad, lam_p * s * th, atol=1e-14)
    a = mi.fixed_precond_step(th, grad, s, alpha, lam, "wd")
    b = mi.fixed_precond_step(th, grad, s, alpha, lam, "sreg_proof")
    assert (a - b).abs().max() < 1e-14


def test_prop3_main_text_eq2_has_extra_factor_of_alpha():
    """본문 식 (2)의 계수 lam'/(2*alpha) (lam' = lam/alpha)로는 한 스텝이 weight decay와 같지 않다. 어긋남은 (lam/alpha - lam)*theta."""
    g = torch.Generator().manual_seed(6)
    d, alpha, lam = 7, 0.05, 0.02
    s = torch.exp(torch.randn(d, generator=g, dtype=D))
    th = torch.randn(d, generator=g, dtype=D)
    grad = torch.randn(d, generator=g, dtype=D)
    a = mi.fixed_precond_step(th, grad, s, alpha, lam, "wd")
    c = mi.fixed_precond_step(th, grad, s, alpha, lam, "sreg_eq2")
    assert torch.allclose(a - c, (lam / alpha - lam) * th, atol=1e-14)
    # 식 (2)가 맞으려면 lam' = lam (즉 계수 lam/(2*alpha))이어야 한다
    assert torch.allclose(a, th - alpha * (grad + (lam / alpha) * s * th) / s, atol=1e-14)


def test_prop3_plain_l2_with_prop1_coefficient_is_not_equal_for_nonuniform_s():
    g = torch.Generator().manual_seed(7)
    d, alpha, lam = 7, 0.05, 0.02
    s = torch.exp(torch.randn(d, generator=g, dtype=D))
    th = torch.randn(d, generator=g, dtype=D)
    grad = torch.randn(d, generator=g, dtype=D)
    a = mi.fixed_precond_step(th, grad, s, alpha, lam, "wd")
    l2 = mi.fixed_precond_step(th, grad, s, alpha, lam, "l2")
    assert (a - l2).abs().max() > 1e-4
    # 어긋남은 a - l2 = lam*theta*(1/s - 1). L2의 감쇠는 lam*theta/s라 s_i가 클수록 약하다
    assert torch.allclose(a - l2, lam * th * (1 / s - 1), atol=1e-14)


def test_prop3_l2_decay_per_coordinate_is_lam_over_s():
    s = torch.tensor([0.1, 1.0, 10.0], dtype=D)
    th = torch.ones(3, dtype=D)
    zero = torch.zeros(3, dtype=D)
    alpha, lam = 0.05, 0.02
    l2 = mi.fixed_precond_step(th, zero, s, alpha, lam, "l2")
    wd = mi.fixed_precond_step(th, zero, s, alpha, lam, "wd")
    assert torch.allclose(th - wd, torch.full((3,), lam, dtype=D), atol=1e-14)   # 모든 좌표에서 lam
    assert torch.allclose(th - l2, lam / s, atol=1e-14)                          # L2는 1/s (s가 클수록 약함)


# ------------------------------------------------------------ 정규화된 weight decay

def test_normalized_weight_decay_cifar10_and_imagenet32():
    lam_c = mi.normalized_wd(0.025, b=128, B=50_000, T=100)
    assert lam_c == pytest.approx(1.2649e-4, rel=1e-4)
    lam_i = mi.normalized_wd(0.025, b=128, B=1_200_000, T=100)
    assert lam_c / lam_i == pytest.approx(math.sqrt(24), rel=1e-12)    # "roughly 5 times too large" (sqrt(24) = 4.90)
    N = mi.num_batch_passes(128, 50_000, 100)
    assert N == pytest.approx(39062.5)
    assert lam_c * math.sqrt(N) == pytest.approx(0.025, rel=1e-12)     # lam_norm = lam * sqrt(N)


def test_normalized_weight_decay_scaling_rules():
    base = mi.normalized_wd(0.05, 128, 50_000, 100)
    assert mi.normalized_wd(0.05, 128, 50_000, 400) == pytest.approx(base / 2)       # 4배 오래 -> 절반
    assert mi.normalized_wd(0.05, 512, 50_000, 100) == pytest.approx(base * 2)       # 배치 4배 -> 2배


def test_torch_equivalent_weight_decay_of_the_papers_cifar_setting():
    lam = mi.normalized_wd(0.025, 128, 50_000, 100)
    wd = mi.paper_lam_to_torch_wd(1e-3, lam)
    assert wd == pytest.approx(0.1265, rel=1e-3)       # lr=1e-3일 때 torch weight_decay 약 0.126 (torch 기본 0.01의 12.6배)


# ------------------------------------------------------------ 학습률 일정

def test_cosine_multiplier_eq14_eq15():
    assert mi.cosine_multiplier(0, 100) == pytest.approx(1.0)
    assert mi.cosine_multiplier(50, 100) == pytest.approx(0.5)
    assert mi.cosine_multiplier(100, 100) == pytest.approx(0.0, abs=1e-15)
    assert mi.cosine_multiplier(0, 100, 0.1, 0.8) == pytest.approx(0.8)
    assert mi.cosine_multiplier(100, 100, 0.1, 0.8) == pytest.approx(0.1)
    assert mi.cosine_multiplier(30, 100) == pytest.approx(0.5 + 0.5 * math.cos(math.pi * 0.3))


def test_warm_restart_schedule_matches_suppfigure1_restart_epochs():
    # T0 = 100, Tmult = 2: 식 (15) 일정이 0에 닿는 시점(restart 직전)이 100, 300, 700, 1500
    ends = []
    e = 0
    for i in range(4):
        e += 100 * 2 ** i
        ends.append(e)
    assert ends == [100, 300, 700, 1500]
    for end in ends:
        assert mi.warm_restart_multiplier(end - 1e-9, 100, 2) == pytest.approx(0.0, abs=1e-12)
        assert mi.warm_restart_multiplier(end, 100, 2) == pytest.approx(1.0)       # T_cur를 0으로 되돌리면 eta = 1
    assert mi.warm_restart_state(100, 100, 2) == (1, 0.0, 200)
    assert mi.warm_restart_state(299.5, 100, 2) == (1, 199.5, 200)
    assert mi.warm_restart_state(1500, 100, 2)[0] == 4


def test_warm_restart_normalized_wd_uses_current_restart_length():
    """AdamWR: 각주 2에 따라 T는 현재 restart의 에폭 수. restart마다 길이가 2배가 되면 lam은 1/sqrt(2)배."""
    lam0 = mi.normalized_wd(0.025, 128, 50_000, 100)
    lam1 = mi.normalized_wd(0.025, 128, 50_000, 200)
    assert lam1 / lam0 == pytest.approx(1 / math.sqrt(2))


# ------------------------------------------------------------ EMA 해석

def test_adamw_weights_are_ema_of_past_updates():
    g = torch.Generator().manual_seed(8)
    T, d_dim = 500, 4
    th0 = torch.randn(d_dim, generator=g, dtype=D)
    grads = torch.randn(T, d_dim, generator=g, dtype=D)
    alpha, lam = 1e-3, 5e-3
    th, st = th0.clone(), mi.AdamState.zeros_like(th0)
    for t in range(T):
        th, st = mi.adam_step(th, grads[t], st, alpha=alpha, lam=lam, decoupled=True)
    # 같은 기울기 수열에서 감쇠 없는 갱신량 u_t를 모은다. 기울기가 theta에 의존하지 않으므로 u_t는 감쇠와 무관하다.
    st2, ups = mi.AdamState.zeros_like(th0), []
    for t in range(T):
        ups.append(mi.adam_update_only(th0, grads[t], st2, alpha=alpha))
    assert (th - mi.ema_form(th0, torch.stack(ups), lam)).abs().max() < 1e-13


def test_ema_time_constant_and_weights_of_known_settings():
    d = 1e-4                                            # 예: 독립 1e-4, 또는 lr 1e-3에서 결합 0.1
    assert (1 - d) ** (1 / d) == pytest.approx(math.exp(-1), rel=1e-4)
    # torch 기본(lr 1e-3, weight_decay 1e-2): 스텝당 1e-5, 시간 상수 1e5 스텝
    lam = mi.torch_wd_to_paper_lam(1e-3, 1e-2)
    assert 1 / lam == pytest.approx(1e5)
    # 논문 CIFAR 설정: lam = 1.265e-4 -> 약 7,905 스텝 = 약 20.2 에폭(391 스텝/에폭)
    lam_c = mi.normalized_wd(0.025, 128, 50_000, 100)
    assert 1 / lam_c == pytest.approx(7905, rel=1e-3)
    assert (1 / lam_c) / math.ceil(50_000 / 128) == pytest.approx(20.2, rel=0.01)


# ------------------------------------------------------------ 공식 코드(Lua)의 계산 순서 (정적으로 읽은 것을 옮긴 것)

def test_code_style_sgd_equals_algorithm1_for_constant_eta_but_not_when_eta_varies():
    grad_fn, th0 = _quad()
    alpha, lam, beta = 0.05, 0.02, 0.9
    def run(etas, code_style):
        th, m = th0.clone(), torch.zeros_like(th0)
        for eta in etas:
            if code_style:   # 분리 감쇠 SGDW: wd_cur = eta*lam
                th, m = mi.sgd_step_buffer_style(th, grad_fn(th), m, alpha * eta, beta, 0.0, eta * lam)
            else:
                th, m = mi.sgd_step(th, grad_fn(th), m, alpha, beta, lam, eta, decoupled=True)
        return th
    assert (run([1.0] * 10, True) - run([1.0] * 10, False)).abs().max() < 1e-13
    assert (run(ETAS_SCHED, True) - run(ETAS_SCHED, False)).abs().max() > 1e-4


def test_code_style_adam_eps_is_eps_over_sqrt_of_bias_correction2():
    """공식 코드의 Adam은 알고리즘 2와 eps의 효과만 다르다: eps_eff = eps / sqrt(1 - beta2^t). eps가 기울기 크기에 가까울 때만 보인다."""
    g = torch.Generator().manual_seed(9)
    th0 = torch.randn(5, generator=g, dtype=D)
    grad = torch.randn(5, generator=g, dtype=D) * 1e-8        # 기울기가 eps와 같은 크기
    # 첫 스텝: eps_eff = eps/sqrt(1-0.999) = 31.6*eps
    a, _ = mi.adam_step_lua_eps(th0, grad, mi.AdamState.zeros_like(th0), lr_t=1e-3)
    b, _ = mi.adam_step(th0, grad, mi.AdamState.zeros_like(th0), alpha=1e-3, eps=1e-8 / math.sqrt(1 - 0.999))
    assert (a - b).abs().max() < 1e-15
    c, _ = mi.adam_step(th0, grad, mi.AdamState.zeros_like(th0), alpha=1e-3, eps=1e-8)
    assert (a - c).abs().max() > 1e-5 * 0.1                    # 알고리즘 2와는 다르다
    # 정상 크기의 기울기에서는 사실상 같다
    big = torch.randn(5, generator=g, dtype=D)
    a2, _ = mi.adam_step_lua_eps(th0, big, mi.AdamState.zeros_like(th0), lr_t=1e-3)
    c2, _ = mi.adam_step(th0, big, mi.AdamState.zeros_like(th0), alpha=1e-3)
    assert (a2 - c2).abs().max() < 1e-7                      # 첫 스텝 eps_eff = 31.6*eps, 갱신 크기 1e-3 대비 1e-5 이하


def test_code_style_adamw_decay_uses_old_theta_and_eta_times_lam_only():
    th0 = torch.ones(3, dtype=D)
    zero = torch.zeros(3, dtype=D)
    out, _ = mi.adam_step_lua_eps(th0, zero, mi.AdamState.zeros_like(th0), lr_t=1e-3, wd_cur=0.5 * 1.26e-4)
    assert torch.allclose(th0 - out, torch.full((3,), 0.5 * 1.26e-4, dtype=D), atol=1e-15)   # eta=0.5, lam=1.26e-4, alpha 무관
