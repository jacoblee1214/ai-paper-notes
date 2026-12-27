"""GAE 최소 구현 확인 (pytest). 학습·표본 추출 없음. 실행: pytest analysis/test_minimal_impl.py -q"""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from minimal_impl import (DT, TreeMDP, discounted_return, gae, gae_explicit_sum, gae_kstep_mixture,  # noqa: E402
                          lambda_return, mean_kl_gaussian, shaped_rewards, td_residuals)


def rollout(T=12, seed=0, p_done=0.25, n_env=None):
    g = torch.Generator().manual_seed(seed)
    shp = (T,) if n_env is None else (T, n_env)
    r = torch.randn(shp, generator=g, dtype=DT)
    v = torch.randn(shp, generator=g, dtype=DT)
    last = torch.randn(shp[1:], generator=g, dtype=DT)
    term = (torch.rand(shp, generator=g, dtype=DT) < p_done).to(DT)
    return r, v, last, term


GL = [(0.99, 0.95), (0.9, 0.5), (1.0, 0.96), (0.95, 0.0), (0.97, 1.0)]


@pytest.mark.parametrize("gamma,lam", GL)
def test_recursion_equals_explicit_sum(gamma, lam):
    """식 (16): 역방향 재귀 = 할인된 TD 잔차 합 sum (gamma*lambda)^l delta_{t+l} (에피소드 안에서)"""
    for seed in range(5):
        r, v, last, term = rollout(seed=seed)
        a = gae(r, v, last, term, gamma, lam)
        b = gae_explicit_sum(r, v, last, term, gamma, lam)
        assert torch.allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("gamma,lam", GL)
def test_recursion_equals_kstep_mixture(gamma, lam):
    """식 (11)-(16): (1-lambda) sum lambda^(k-1) A^(k) 정의와 같다 (유한 구간 꼬리 규칙 포함)"""
    for seed in range(5):
        r, v, last, term = rollout(seed=seed)
        assert torch.allclose(gae(r, v, last, term, gamma, lam),
                              gae_kstep_mixture(r, v, last, term, gamma, lam), atol=1e-12)


def test_lambda0_is_td_residual():
    """식 (17): GAE(gamma, 0) = delta_t"""
    r, v, last, term = rollout(n_env=4)
    for gamma in (0.9, 0.99, 1.0):
        assert torch.allclose(gae(r, v, last, term, gamma, 0.0), td_residuals(r, v, last, term, gamma), atol=1e-14)


def test_lambda0_closed_form_without_done():
    r, v, last, _ = rollout(T=6)
    term = torch.zeros(6, dtype=DT)
    A = gae(r, v, last, term, 0.9, 0.0)
    nxt = torch.cat([v[1:], last.unsqueeze(0)])
    assert torch.allclose(A, r + 0.9 * nxt - v, atol=1e-14)


def test_lambda1_is_mc_return_minus_V():
    """식 (18): GAE(gamma, 1) = sum gamma^l r_{t+l} - V(s_t) (롤아웃 끝은 last_value로 부트스트랩)"""
    for gamma in (0.9, 0.99, 1.0):
        for seed in range(5):
            r, v, last, term = rollout(n_env=3, seed=seed)
            lhs = gae(r, v, last, term, gamma, 1.0)
            rhs = discounted_return(r, last, term, gamma) - v
            assert torch.allclose(lhs, rhs, atol=1e-12)


def test_lambda1_pure_monte_carlo_when_episode_ends():
    """마지막 스텝이 종단이면 lambda=1은 가치 수열을 V(s_t) 빼기 말고는 전혀 쓰지 않는다"""
    r, v1, _, _ = rollout(T=8)
    term = torch.zeros(8, dtype=DT)
    term[-1] = 1.0
    v2 = v1.clone()
    v2[1:] = torch.randn(7, dtype=DT)  # 첫 상태를 뺀 가치를 바꿔도
    a1 = gae(r, v1, 0.0, term, 0.95, 1.0) + v1
    a2 = gae(r, v2, 0.0, term, 0.95, 1.0) + v2
    assert torch.allclose(a1, a2, atol=1e-12)  # A + V = 몬테카를로 반환은 같다


@pytest.mark.parametrize("gamma,lam", GL)
def test_gae_equals_lambda_return_minus_V(gamma, lam):
    """GAE_t = G^lambda_t - V(s_t) (TD(lambda) 반환과의 관계), 종단·시간제한이 섞인 배치에서도"""
    for seed in range(5):
        r, v, last, term = rollout(n_env=4, seed=seed)
        g = torch.Generator().manual_seed(100 + seed)
        trunc = ((torch.rand(term.shape, generator=g, dtype=DT) < 0.1) & (term == 0)).to(DT)
        fv = torch.randn(term.shape, generator=g, dtype=DT)
        for kw in ({}, {"truncated": trunc, "final_values": fv}):
            A = gae(r, v, last, term, gamma, lam, **kw)
            G = lambda_return(r, v, last, term, gamma, lam, **kw)
            assert torch.allclose(A, G - v, atol=1e-12)


def test_lambda_return_endpoints():
    """G^0 = r + gamma V(s'), G^1 = 몬테카를로 반환"""
    r, v, last, term = rollout(n_env=2)
    assert torch.allclose(lambda_return(r, v, last, term, 0.97, 0.0),
                          td_residuals(r, v, last, term, 0.97) + v, atol=1e-12)
    assert torch.allclose(lambda_return(r, v, last, term, 0.97, 1.0),
                          discounted_return(r, last, term, 0.97), atol=1e-12)


def test_k_step_telescoping():
    """식 (11)-(14): sum_{l<k} gamma^l delta_{t+l} = -V(s_t) + sum_{l<k} gamma^l r_{t+l} + gamma^k V(s_{t+k})"""
    r, v, last, _ = rollout(T=10)
    term = torch.zeros(10, dtype=DT)
    gamma = 0.93
    vv = torch.cat([v, last.unsqueeze(0)])
    delta = td_residuals(r, v, last, term, gamma)
    for t in range(10):
        for k in range(1, 10 - t + 1):
            lhs = sum(gamma ** l * delta[t + l] for l in range(k))
            rhs = -vv[t] + sum(gamma ** l * r[t + l] for l in range(k)) + gamma ** k * vv[t + k]
            assert abs(lhs - rhs) < 1e-12


def test_episode_boundary_isolation():
    """done 뒤의 보상·가치는 앞 에피소드의 이점에 영향을 주지 않는다. done이 없으면 영향을 준다."""
    r, v, last, _ = rollout(T=10)
    term = torch.zeros(10, dtype=DT)
    term[4] = 1.0  # 스텝 4에서 첫 에피소드 종료
    base = gae(r, v, last, term, 0.99, 0.95)
    r2, v2 = r.clone(), v.clone()
    r2[5:] += 100.0
    v2[5:] -= 50.0
    pert = gae(r2, v2, last, term, 0.99, 0.95)
    assert torch.allclose(base[:5], pert[:5], atol=1e-12)
    assert not torch.allclose(base[5:], pert[5:])
    leak = gae(r, v, last, torch.zeros(10, dtype=DT), 0.99, 0.95)
    leak2 = gae(r2, v2, last, torch.zeros(10, dtype=DT), 0.99, 0.95)
    assert not torch.allclose(leak[:5], leak2[:5])  # done을 빼먹으면 새지는 오류를 재현


def test_terminal_state_value_is_ignored():
    """종단 직후에 들어 있는 값(다음 에피소드 첫 상태의 V)은 쓰이지 않는다 (V(terminal)=0)"""
    r, v, last, _ = rollout(T=6)
    term = torch.zeros(6, dtype=DT)
    term[2] = 1.0
    a = gae(r, v, last, term, 0.9, 0.9)
    v2 = v.clone()
    v2[3] += 1e3  # 스텝 3은 새 에피소드의 첫 상태. 스텝 2의 이점은 이 값과 무관해야 한다
    b = gae(r, v2, last, term, 0.9, 0.9)
    assert torch.allclose(a[:3], b[:3], atol=1e-12)
    assert abs(a[2] - (r[2] - v[2])) < 1e-12  # 종단 스텝: A = r - V(s)


def test_termination_vs_truncation():
    """시간 제한으로 잘린 스텝은 final_values로 부트스트랩하고, 종단으로 취급하면 gamma*V(s_final) 만큼 어긋난다."""
    gamma, lam = 0.99, 0.95
    r, v, last, _ = rollout(T=5)
    fv = torch.tensor(3.7, dtype=DT)
    trunc = torch.zeros(5, dtype=DT)
    trunc[2] = 1.0
    final_values = torch.zeros(5, dtype=DT)
    final_values[2] = fv
    zero = torch.zeros(5, dtype=DT)
    A_trunc = gae(r, v, last, zero, gamma, lam, truncated=trunc, final_values=final_values)
    # 앞 세 스텝을 따로 떼어 last_value = V(s_final)로 돌린 것과 같다
    A_alone = gae(r[:3], v[:3], fv, zero[:3], gamma, lam)
    assert torch.allclose(A_trunc[:3], A_alone, atol=1e-12)
    # 잘림을 종단(done)으로 오인하면 마지막 스텝에서 gamma * V(s_final) 만큼 작아진다
    done_as_term = zero.clone()
    done_as_term[2] = 1.0
    A_wrong = gae(r, v, last, done_as_term, gamma, lam)
    assert abs((A_trunc[2] - A_wrong[2]) - gamma * fv) < 1e-12
    # 진짜 종단은 이 값을 쓰지 않는다
    A_term = gae(r, v, last, done_as_term, gamma, lam, truncated=trunc, final_values=final_values)
    assert torch.allclose(A_term, A_wrong, atol=1e-12)


def test_batched_equals_per_env():
    r, v, last, term = rollout(T=15, n_env=5, seed=3)
    A = gae(r, v, last, term, 0.98, 0.9)
    for n in range(5):
        assert torch.allclose(A[:, n], gae(r[:, n], v[:, n], last[n], term[:, n], 0.98, 0.9), atol=1e-13)


def test_constant_V_error_closed_form():
    """결정적 수열에서 V = V* + eps이면 GAE_t = -eps_t + gamma(1-lambda) sum_{l>=1} (gamma lambda)^(l-1) eps_{t+l}.
    lambda = 1이면 -eps_t 뿐(상태만의 기준선이라 gamma-just), lambda = 0이면 gamma eps_{t+1} - eps_t."""
    n, gamma = 9, 0.9
    g = torch.Generator().manual_seed(5)
    r = torch.randn(n, generator=g, dtype=DT)
    Vstar = torch.zeros(n + 1, dtype=DT)
    for t in reversed(range(n)):
        Vstar[t] = r[t] + gamma * Vstar[t + 1]
    eps = torch.randn(n + 1, generator=g, dtype=DT)
    eps[n] = 0.0  # 종단 가치는 0으로 고정
    V = Vstar + eps
    term = torch.zeros(n, dtype=DT)
    for lam in (0.0, 0.4, 0.95, 1.0):
        A = gae(r, V[:n], V[n], term, gamma, lam)
        for t in range(n):
            ref = -eps[t] + gamma * (1 - lam) * sum((gamma * lam) ** (l - 1) * eps[t + l] for l in range(1, n - t + 1))
            # A* = 0 (결정적이므로 Q* = V*), 그래서 A 자체가 편향 항이다
            assert abs(A[t] - ref) < 1e-12
    c = 0.5  # 상수 오차 eps = c 이면 (끝 가치 제외) 먼 지평선에서 -c(1-gamma)/(1-gamma*lambda)에 수렴
    eps2 = torch.full((n + 1,), c, dtype=DT)
    eps2[n] = 0.0
    A = gae(r, (Vstar + eps2)[:n], (Vstar + eps2)[n], term, gamma, 0.5)
    long_run = -c * (1 - gamma) / (1 - gamma * 0.5)
    assert abs(A[0] - long_run) < 0.05


def test_reward_shaping_eq21_eq25():
    """식 (21): sum gamma^l r~ = sum gamma^l r - Phi(s_t) (여기서는 유한 구간이라 + gamma^n Phi(s_{t+n}))
       식 (25): (gamma lambda)-할인 합 of r~ (Phi=V) = GAE"""
    gamma, lam, n = 0.95, 0.9, 8
    r, v, last, _ = rollout(T=n, seed=7)
    term = torch.zeros(n, dtype=DT)
    rt = shaped_rewards(r, v, last, term, gamma)
    vv = torch.cat([v, last.unsqueeze(0)])
    for t in range(n):
        m = n - t
        lhs = sum(gamma ** l * rt[t + l] for l in range(m))
        rhs = sum(gamma ** l * r[t + l] for l in range(m)) + gamma ** m * vv[n] - vv[t]
        assert abs(lhs - rhs) < 1e-12
    A = gae(r, v, last, term, gamma, lam)
    for t in range(n):
        assert abs(A[t] - sum((gamma * lam) ** l * rt[t + l] for l in range(n - t))) < 1e-12


# ---------------------------------------------------------------- 정확한 열거 (표본 없음)
@pytest.fixture(scope="module")
def tree():
    return TreeMDP(depth=3, seed=1)


def noisy_V(tree, gamma, scale, seed=11):
    V, _ = tree.exact_values(gamma)
    g = torch.Generator().manual_seed(seed)
    n = torch.randn_like(V, generator=g) * scale
    n[tree.n_int:] = 0.0  # 종단 가치는 0
    return V + n


def test_tree_policy_gradient_theorem(tree):
    """식 (1): gamma=1에서 열거한 E[sum_t A^pi grad log pi]가 기대 보상의 autograd 기울기와 같다(가중치 갱신 없음)"""
    g_enum = tree.true_discounted_gradient(1.0)
    g_auto = tree.autograd_gradient(1.0)
    assert torch.allclose(g_enum, g_auto, atol=1e-12)
    # Psi = 이후 보상 합(식 1의 2번)도 같은 기울기
    def fn(nodes, acts, rs):
        return [sum(rs[t:]) for t in range(tree.D)]
    mean, _, _ = tree.estimator_moments(fn)
    assert torch.allclose(mean, g_auto, atol=1e-12)


def test_gae_lambda1_is_gamma_just_for_any_V(tree):
    """식 (18)과 그 아래 문장: GAE(gamma,1)은 V가 얼마나 틀려도 g^gamma를 편향 없이 추정한다"""
    gamma = 0.9
    g_true = tree.true_discounted_gradient(gamma)
    for scale in (0.0, 0.5, 5.0):
        V = noisy_V(tree, gamma, scale)
        mean, _, _ = tree.estimator_moments(tree.gae_adv_fn(V, gamma, 1.0))
        assert torch.allclose(mean, g_true, atol=1e-11)


def test_exact_V_every_lambda_unbiased(tree):
    """식 (10): V = V^{pi,gamma}이면 delta_t가 이미 A^{pi,gamma}의 불편추정이라 모든 lambda에서 편향이 없다"""
    gamma = 0.9
    g_true = tree.true_discounted_gradient(gamma)
    V, _ = tree.exact_values(gamma)
    for lam in (0.0, 0.3, 0.7, 1.0):
        mean, _, _ = tree.estimator_moments(tree.gae_adv_fn(V, gamma, lam))
        assert torch.allclose(mean, g_true, atol=1e-11)


def test_inexact_V_lambda_below_one_is_biased(tree):
    gamma = 0.9
    g_true = tree.true_discounted_gradient(gamma)
    V = noisy_V(tree, gamma, 1.0)
    biases = []
    for lam in (0.0, 0.5, 0.9, 1.0):
        mean, _, _ = tree.estimator_moments(tree.gae_adv_fn(V, gamma, lam))
        biases.append(float((mean - g_true).norm()))
    assert biases[0] > 1e-2 and biases[-1] < 1e-11
    assert biases[0] > biases[1] > biases[2] > biases[3]  # 이 인스턴스에서는 lambda가 클수록 편향이 작다(일반 정리는 아님)


def test_gamma_below_one_biases_regardless_of_V(tree):
    """gamma < 1이면 V가 정확해도 undiscounted 기울기(식 1)에서 벗어난다. 반면 gamma = 1, lambda = 1이면 일치"""
    g_undisc = tree.autograd_gradient(1.0)
    V1, _ = tree.exact_values(1.0)
    m1, _, _ = tree.estimator_moments(tree.gae_adv_fn(V1, 1.0, 1.0))
    assert torch.allclose(m1, g_undisc, atol=1e-11)
    gamma = 0.8
    Vg, _ = tree.exact_values(gamma)
    mg, _, _ = tree.estimator_moments(tree.gae_adv_fn(Vg, gamma, 1.0))
    assert float((mg - g_undisc).norm()) > 1e-2


def test_eq6_is_not_gradient_of_discounted_objective(tree):
    """식 (6)은 바깥 gamma^t 가중이 없다. 그래서 할인 목적 E[sum gamma^t r]의 기울기(autograd)와 다르다
    (Nota & Thomas 2019, arXiv:1906.07073와 같은 방향). gamma = 1에서만 같다."""
    assert torch.allclose(tree.true_discounted_gradient(1.0), tree.autograd_gradient(1.0), atol=1e-12)
    for gamma in (0.99, 0.9):
        d = (tree.true_discounted_gradient(gamma) - tree.autograd_gradient(gamma)).norm()
        assert d > 1e-3


def test_variance_lambda0_below_lambda1_with_exact_V(tree):
    """정확한 V에서 delta_t는 a_t에만 의존해 모든 미래 행동에 의존하는 lambda=1보다 총분산이 작다 (이 인스턴스)"""
    gamma = 0.95
    V, _ = tree.exact_values(gamma)
    v0 = float(tree.estimator_moments(tree.gae_adv_fn(V, gamma, 0.0))[1])
    v1 = float(tree.estimator_moments(tree.gae_adv_fn(V, gamma, 1.0))[1])
    assert v0 < v1


def test_proposition1_baseline(tree):
    """명제 1: Q - b(과거만의 함수)는 편향이 없고, b가 a_t에 의존하면 편향이 생긴다"""
    gamma = 0.9
    V, Q = tree.exact_values(gamma)
    g_true = tree.true_discounted_gradient(gamma)
    g = torch.Generator().manual_seed(2)
    bq = torch.randn(len(V), generator=g, dtype=DT)
    def past_baseline(nodes, acts, rs):
        return [float(Q[nodes[t], acts[t]]) - float(bq[nodes[t]]) for t in range(tree.D)]
    mean, _, _ = tree.estimator_moments(past_baseline)
    assert torch.allclose(mean, g_true, atol=1e-11)
    def action_baseline(nodes, acts, rs):
        return [float(Q[nodes[t], acts[t]]) - float(bq[tree.child(nodes[t], acts[t])]) for t in range(tree.D)]
    mean2, _, _ = tree.estimator_moments(action_baseline)
    assert float((mean2 - g_true).norm()) > 1e-2


def test_shaping_leaves_discounted_advantage_unchanged(tree):
    """식 (20)-(24): r~ = r + gamma Phi(s') - Phi(s) (Phi(종단)=0)는 A^{pi,gamma}를 바꾸지 않는다"""
    gamma = 0.9
    g = torch.Generator().manual_seed(8)
    Phi = torch.randn(2 ** (tree.D + 1) - 1, generator=g, dtype=DT)
    Phi[tree.n_int:] = 0.0
    R2 = tree.R.clone()
    for i in range(tree.n_int):
        for a in range(2):
            R2[i, a] = tree.R[i, a] + gamma * Phi[tree.child(i, a)] - Phi[i]
    V, Q = tree.exact_values(gamma)
    V2, Q2 = tree.exact_values(gamma, R=R2)
    A = Q - V[: tree.n_int, None]
    A2 = Q2 - V2[: tree.n_int, None]
    assert torch.allclose(A, A2, atol=1e-12)
    assert torch.allclose(Q2, Q - Phi[: tree.n_int, None], atol=1e-12)  # 식 (22)
    assert torch.allclose(V2[: tree.n_int], V[: tree.n_int] - Phi[: tree.n_int], atol=1e-12)  # 식 (23)


def test_value_trust_region_kl_and_eq30_factor():
    """식 (29)는 평균 KL = mean (dV)^2/(2 sigma^2) <= eps. V가 phi의 선형 함수이면 이는 (1/2sigma^2) dphi^T H dphi <= eps,
    즉 dphi^T H dphi <= 2 sigma^2 eps 이다. 식 (30)에 적힌 dphi^T H dphi <= eps 와는 2 sigma^2 배 다르다."""
    g = torch.Generator().manual_seed(4)
    J = torch.randn(50, 6, generator=g, dtype=DT)  # j_n = grad V_phi(s_n)
    H = J.T @ J / 50
    dphi = torch.randn(6, generator=g, dtype=DT)
    sigma2 = 0.37
    kl = mean_kl_gaussian(J @ dphi, sigma2)
    assert abs(kl - 0.5 * dphi @ H @ dphi / sigma2) < 1e-12
    # 본문 문장 "rescale s so that 1/2 (alpha s)^T H (alpha s) = eps": 이때 식 (29)의 KL은 eps / sigma^2
    eps = 0.01
    alpha = math.sqrt(2 * eps / float(dphi @ H @ dphi))
    kl_scaled = mean_kl_gaussian(J @ (alpha * dphi), sigma2)
    assert abs(kl_scaled - eps / sigma2) < 1e-12


def test_paper_real_time_arithmetic():
    """6.3.2의 5.8일, 6.3.3 설정으로 같은 식을 적용한 값 (논문은 후자를 적지 않음)"""
    days = lambda dt, steps, iters: dt * steps * iters / (3600 * 24)
    assert abs(days(0.01, 50000, 1000) - 5.787) < 1e-3
    assert abs(days(0.01, 200000, 500) - 11.574) < 1e-3  # 서기(standing up) 500 반복
    assert abs(days(0.01, 200000, 1000) - 23.148) < 1e-3  # 네발 보행 1000 반복
