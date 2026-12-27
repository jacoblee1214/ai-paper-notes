"""PPO 목적 함수의 성질 테스트. 학습 없음. float64, 고정 시드, CPU.

실행: PYTHONDONTWRITEBYTECODE=1 python -m pytest ppo/analysis -q -p no:cacheprovider
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimal_impl import (  # noqa: E402
    ActorCritic, adapt_beta, adaptive_beta_cycle, adam_steps, dclip_dr, exact_kl_old_new, exact_objective,
    gaussian_kl_old_new, l_clip, l_clip_second_term, l_cpi, make_batch, nstep_advantage, ppo_loss,
    ratio_from_logp, sgd_steps, td_residuals, truncated_gae,
)

torch.set_default_dtype(torch.float64)
EPS = 0.2


def _grid():
    r = torch.linspace(0.0, 3.0, 301)
    r = r[((r - (1 - EPS)).abs() > 1e-6) & ((r - (1 + EPS)).abs() > 1e-6)]  # 경계점 제외
    return r


# ---------------------------------------------------------------- 식 (7) 원소별 성질


def test_clip_value_is_min_of_two_terms():
    r = _grid()
    for a in (1.3, -0.7):
        adv = torch.full_like(r, a)
        want = torch.minimum(r * a, torch.clamp(r, 1 - EPS, 1 + EPS) * a)
        assert torch.equal(l_clip(r, adv, EPS), want)


def test_clip_is_pessimistic_bound_of_cpi_and_equal_in_known_region():
    r = _grid()
    for a in (1.3, -0.7):
        adv = torch.full_like(r, a)
        lc, lp = l_clip(r, adv, EPS), l_cpi(r, adv)
        assert (lc <= lp + 1e-15).all()  # 하한
        equal = (lc - lp).abs() < 1e-12
        # 같아지는 구간: A>0 이면 r<=1+ε, A<0 이면 r>=1−ε
        want = (r <= 1 + EPS) if a > 0 else (r >= 1 - EPS)
        assert torch.equal(equal, want)


def test_second_term_alone_is_not_a_lower_bound():
    # A>0, r<1−ε: clip 항 (1−ε)A 가 r·A 보다 크다 → min 이 없으면 하한이 아니다
    r = torch.tensor([0.5])
    adv = torch.tensor([1.0])
    assert l_clip_second_term(r, adv, EPS) > l_cpi(r, adv)
    assert l_clip(r, adv, EPS) == l_cpi(r, adv)


def test_gradient_wrt_ratio_zero_only_in_two_regions():
    r = _grid().clone().requires_grad_(True)
    for a in (1.3, -0.7):
        adv = torch.full_like(r, a)
        (g,) = torch.autograd.grad(l_clip(r, adv, EPS).sum(), r)
        dead = (r > 1 + EPS) if a > 0 else (r < 1 - EPS)
        assert torch.all(g[dead] == 0)
        assert torch.allclose(g[~dead], torch.full_like(g[~dead], a))  # 그 밖은 기울기 A (비관적 쪽 포함)
        assert torch.equal(g, dclip_dr(r.detach(), adv, EPS))  # 닫힌 식과 일치


def test_wrong_sign_outside_region_keeps_gradient():
    # A>0, r<1−ε 와 A<0, r>1+ε 는 "클립 밖"이지만 기울기가 0이 아니다. 이 쪽이 비관적 보정이다.
    for r0, a in ((0.5, 1.0), (1.7, -1.0)):
        r = torch.tensor([r0], requires_grad=True)
        (g,) = torch.autograd.grad(l_clip(r, torch.tensor([a]), EPS).sum(), r)
        assert g.item() == a


# ---------------------------------------------------------------- r=1 에서 정책 기울기와 같음


def _problem(shared=False, n=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    model = ActorCritic(8, 3, 64, shared=shared)
    obs = torch.randn(n, 8, generator=g)
    act = torch.randn(n, 3, generator=g)
    adv = torch.randn(n, generator=g)
    vt = torch.randn(n, generator=g)
    return model, make_batch(model, obs, act, adv, vt)


def _policy_params(model):
    return [p for nme, p in model.named_parameters() if nme.startswith("pi_net") or nme == "log_std"]


def _grad(loss, params):
    gs = torch.autograd.grad(loss, params, allow_unused=True)  # 그래프에 안 쓰인 파라미터는 기울기 0
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for g, p in zip(gs, params)])


def test_gradient_at_theta_old_equals_policy_gradient_eq1():
    torch.manual_seed(0)
    model, b = _problem()
    params = _policy_params(model)
    # 식 (2): L^PG = mean(log π · A)
    logp, _, _ = model.logp_entropy_value(b.obs, b.act)
    g_pg = _grad((logp * b.adv).mean(), params)
    for variant in ("clip", "cpi", "klpen"):
        _, parts = ppo_loss(model, b, EPS, c1=0.0, variant=variant, beta=5.0)
        g = _grad(parts["policy"], params)
        assert torch.allclose(g, g_pg, atol=1e-12, rtol=1e-10), variant
    # θ_old 에서 r 은 정확히 1
    assert torch.allclose(parts["ratio"], torch.ones_like(parts["ratio"]), atol=1e-12)


def test_kl_penalty_has_zero_gradient_at_theta_old_for_any_beta():
    model, b = _problem(seed=1)
    params = _policy_params(model)
    mean_n, std_n = model.dist_params(b.obs)
    kl = gaussian_kl_old_new(b.mean_old, b.std_old, mean_n, std_n).mean()
    assert kl.abs() < 1e-14
    g = _grad(kl, params)
    assert g.abs().max() < 1e-12


def test_clip_and_cpi_gradients_diverge_after_a_step():
    # 1차까지 같고 θ 가 움직이면 갈라진다: 한 스텝(큰 학습률) 뒤 클립 밖 표본에서 기울기가 달라진다
    torch.manual_seed(2)
    model, b = _problem(seed=2)
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    loss, _ = ppo_loss(model, b, EPS, c1=0.0, variant="cpi")
    opt.zero_grad()
    loss.backward()
    opt.step()
    params = _policy_params(model)
    _, pc = ppo_loss(model, b, EPS, c1=0.0, variant="clip")
    _, pp = ppo_loss(model, b, EPS, c1=0.0, variant="cpi")
    r = pc["ratio"].detach()
    assert ((r - 1).abs() > EPS).any()
    assert not torch.allclose(_grad(pc["policy"], params), _grad(pp["policy"], params), atol=1e-8)
    assert (pc["policy"] <= pp["policy"] + 1e-14)  # 평균에서도 하한


# ---------------------------------------------------------------- 정확한 기댓값 (범주형)


def _cat_setup(seed=3, k=5, scale=0.9):
    g = torch.Generator().manual_seed(seed)
    z_old = torch.randn(k, generator=g)
    z_new = z_old + scale * torch.randn(k, generator=g)
    adv = torch.randn(k, generator=g)
    return z_old, z_new, adv


def test_expected_ratio_under_old_policy_is_one():
    z_old, z_new, _ = _cat_setup()
    p_old = torch.softmax(z_old, -1)
    r = torch.softmax(z_new, -1) / p_old
    assert abs((p_old * r).sum().item() - 1.0) < 1e-14


def test_cpi_gradient_is_baseline_shift_invariant_but_clip_is_not():
    z_old, z_new, adv = _cat_setup()
    b = 0.7

    def grad(kind, shift, z):
        z = z.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(exact_objective(z, z_old, adv + shift, EPS, kind), z)
        return g

    r = torch.softmax(z_new, -1) / torch.softmax(z_old, -1)
    assert ((r - 1).abs() > EPS).any(), "클립이 활성이어야 한다"
    # 비클립: E_old[r]=1 이라 상수 b 의 기울기는 0
    assert torch.allclose(grad("cpi", b, z_new), grad("cpi", 0.0, z_new), atol=1e-13)
    # 클립: θ_old 에서 떨어지면 이점 이동에 따라 기울기가 바뀐다
    assert (grad("clip", b, z_new) - grad("clip", 0.0, z_new)).abs().max() > 1e-3
    # θ_old 자체에서는 같다
    assert torch.allclose(grad("clip", b, z_old), grad("clip", 0.0, z_old), atol=1e-13)


def test_clipping_does_not_bound_the_ratio_of_a_clipped_sample():
    # 행동 0: A>0, 행동 2: A<0 이고 확률이 큼. 행동 2의 기울기가 정규화를 통해 행동 0 의 확률을 올린다.
    z0 = torch.log(torch.tensor([0.1, 0.1, 0.8]))
    adv = torch.tensor([1.0, 0.0, -1.0])
    path = sgd_steps(z0, adv, lr=0.5, steps=10, eps=EPS)
    r0, r2 = path[:, 0], path[:, 2]
    k = int((r0 > 1 + EPS).nonzero()[0])  # 행동 0 이 처음 클립 밖으로 나가는 스텝
    # 이미 클립 밖(A>0, r>1+ε)인 행동 0 의 자기 항 기울기는 0 이지만, 그 뒤에도 r0 는 계속 올라간다
    assert r0[k + 1] > r0[k] + 1e-3
    assert r0.max() > 1.5  # ε=0.2 인데 최종 비율은 약 1.97
    # 멈추는 이유는 다른 표본(행동 2)이 r<1−ε 로 클립되어 기울기가 사라지기 때문
    assert r2[-1] < 1 - EPS
    assert torch.allclose(path[-1], path[-2])  # 수렴 지점에서 기울기 0


# ---------------------------------------------------------------- KL: Fisher, TRPO 관계, 적응 β


def _mlp_logits(w, obs):
    W1, b1 = w[:18].reshape(6, 3), w[18:24]
    W2, b2 = w[24:48].reshape(4, 6), w[48:52]
    return torch.tanh(obs @ W1.T + b1) @ W2.T + b2


def test_kl_hessian_at_theta_old_equals_fisher():
    g = torch.Generator().manual_seed(4)
    obs = torch.randn(5, 3, generator=g)
    w0 = 0.5 * torch.randn(52, generator=g)
    p_old = torch.softmax(_mlp_logits(w0, obs), -1)

    def mean_kl(w):
        q = torch.log_softmax(_mlp_logits(w, obs), -1)
        return (p_old * (torch.log(p_old) - q)).sum(-1).mean()

    H = torch.autograd.functional.hessian(mean_kl, w0)
    logp = lambda w: torch.log_softmax(_mlp_logits(w, obs), -1)
    J = torch.autograd.functional.jacobian(logp, w0)  # (5, 4, 52)
    F = torch.einsum("sa,sai,saj->ij", p_old, J, J) / obs.shape[0]
    assert torch.allclose(H, F, atol=1e-10, rtol=1e-8)


def test_kl_penalty_step_matches_trpo_quadratic_relation():
    # 선형화한 목적 gᵀδ − (β/2)δᵀFδ 의 최대점 δ=F⁺g/β 에서 KL ≈ gᵀF⁺g/(2β²)  (2차 근사)
    g = torch.Generator().manual_seed(5)
    S, K = 3, 4
    Z0 = torch.randn(S, K, generator=g)
    A = torch.randn(S, K, generator=g)

    def obj(Z):
        p_old = torch.softmax(Z0, -1)
        r = torch.softmax(Z, -1) / p_old
        return (p_old * r * A).sum(-1).mean()

    def mkl(Z):
        return exact_kl_old_new(Z0, Z).mean()

    z0 = Z0.clone().requires_grad_(True)
    (gr,) = torch.autograd.grad(obj(z0), z0)
    gv = gr.reshape(-1)
    F = torch.autograd.functional.hessian(lambda z: mkl(z.reshape(S, K)), Z0.reshape(-1))
    Fp = torch.linalg.pinv(F, rcond=1e-10)
    q = (gv @ Fp @ gv).item()
    d_targ = 1e-6
    beta = (q / (2 * d_targ)) ** 0.5
    delta = (Fp @ gv / beta).reshape(S, K)
    kl = mkl(Z0 + delta).item()
    assert abs(kl - d_targ) / d_targ < 0.02
    # 같은 δ 로 선형화한 목적의 증가량은 q/β (식에서 gᵀδ)
    assert abs((obj(Z0 + delta) - obj(Z0)).item() - q / beta) / (q / beta) < 0.02


def test_adapt_beta_rule_thresholds():
    dt = 0.01
    assert adapt_beta(1.0, 0.0066, dt) == 0.5  # < dt/1.5
    assert adapt_beta(1.0, 0.0151, dt) == 2.0  # > 1.5 dt
    assert adapt_beta(1.0, 0.01, dt) == 1.0
    assert adapt_beta(1.0, dt / 1.5, dt) == 1.0 and adapt_beta(1.0, 1.5 * dt, dt) == 1.0  # 엄격한 부등호


def test_adaptive_beta_can_limit_cycle_when_kl_scales_as_beta_inverse_square():
    # d ∝ β^-2 이면 β 를 2배 하는 한 번에 d 가 4배 바뀌는데 불감대 [1/1.5, 1.5] 의 폭은 2.25배.
    hist, settled = adaptive_beta_cycle(1.8)
    assert not settled and hist[-1] != hist[-2]
    _, settled2 = adaptive_beta_cycle(4.0)  # 4/4 = 1 에 정착
    assert settled2


# ---------------------------------------------------------------- 식 (9): 가치·엔트로피 항


def test_c1_irrelevant_without_sharing_but_matters_with_sharing():
    torch.manual_seed(6)
    model, b = _problem(shared=False, seed=6)
    pp = _policy_params(model)
    g0 = _grad(ppo_loss(model, b, EPS, c1=0.0)[0], pp)
    g1 = _grad(ppo_loss(model, b, EPS, c1=1.0)[0], pp)
    assert torch.equal(g0, g1)  # 6.1절 설정: c1 무관

    model_s, bs = _problem(shared=True, seed=6)
    trunk = list(model_s.trunk.parameters())
    gs0 = _grad(ppo_loss(model_s, bs, EPS, c1=0.0)[0], trunk)
    gs1 = _grad(ppo_loss(model_s, bs, EPS, c1=1.0)[0], trunk)
    assert not torch.allclose(gs0, gs1)


def test_total_loss_gradient_is_linear_combination_of_parts():
    model, b = _problem(shared=True, seed=7)
    params = list(model.parameters())
    c1, c2 = 0.5, 0.01
    loss, parts = ppo_loss(model, b, EPS, c1=c1, c2=c2)
    g_total = torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, params, retain_graph=True)])
    gp = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for g, p in zip(torch.autograd.grad(parts["policy"], params, retain_graph=True, allow_unused=True), params)])
    gv = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for g, p in zip(torch.autograd.grad(parts["vf"], params, retain_graph=True, allow_unused=True), params)])
    ge = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for g, p in zip(torch.autograd.grad(parts["entropy"], params, retain_graph=True, allow_unused=True), params)])
    assert torch.allclose(g_total, -(gp - c1 * gv + c2 * ge), atol=1e-12)


def test_entropy_bonus_gradients():
    model, b = _problem(seed=8)
    _, ent, _ = model.logp_entropy_value(b.obs, b.act)
    (g,) = torch.autograd.grad(ent.mean(), model.log_std)
    assert torch.allclose(g, torch.ones(3))  # ∂H/∂log σ_i = 1
    want = (model.log_std + 0.5 * torch.log(torch.tensor(2 * torch.pi * torch.e))).sum()
    assert torch.allclose(ent, want.expand_as(ent))
    # 범주형: 균등 분포가 최대이고 그 점의 기울기는 0
    z = torch.zeros(6, requires_grad=True)
    H = -(torch.softmax(z, -1) * torch.log_softmax(z, -1)).sum()
    (gz,) = torch.autograd.grad(H, z)
    assert abs(H.item() - torch.log(torch.tensor(6.0)).item()) < 1e-14 and gz.abs().max() < 1e-14


# ---------------------------------------------------------------- 식 (10)–(12)


def _traj(T=7, seed=9):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(T, generator=g), torch.randn(T + 1, generator=g)


def test_gae_lambda_one_equals_nstep_estimator_eq10():
    rew, val = _traj()
    gamma = 0.99
    assert torch.allclose(truncated_gae(rew, val, gamma, 1.0), nstep_advantage(rew, val, gamma), atol=1e-12)


def test_gae_lambda_zero_equals_td_residual():
    rew, val = _traj()
    assert torch.allclose(truncated_gae(rew, val, 0.99, 0.0), td_residuals(rew, val, 0.99), atol=1e-14)


def test_gae_matches_direct_sum_eq11_with_corrected_last_exponent():
    rew, val = _traj()
    gamma, lam = 0.99, 0.95
    d = td_residuals(rew, val, gamma)
    T = len(rew)
    direct = torch.stack([sum((gamma * lam) ** l * d[t + l] for l in range(T - t)) for t in range(T)])
    assert torch.allclose(truncated_gae(rew, val, gamma, lam), direct, atol=1e-13)
    # 마지막 항 δ_{T−1} 의 지수는 T−t−1 이다(항 수 T−t). 논문 인쇄본의 (γλ)^{T−t+1} 은 항 패턴과 어긋난다.
    t = 2
    assert torch.allclose(truncated_gae(rew, val, gamma, lam)[t], sum((gamma * lam) ** l * d[t + l] for l in range(T - t)))


def test_gae_done_none_and_all_zero_ended_are_identical():
    rew, val = _traj()
    assert torch.equal(truncated_gae(rew, val, 0.99, 0.95), truncated_gae(rew, val, 0.99, 0.95, torch.zeros_like(rew)))


def test_gae_done_cuts_sum_at_episode_boundary():
    """ended[t]=1 이면 그 뒤 스텝의 값·보상이 A_t에 들어가지 않고 V(s_{t+1})도 0으로 둔다(구간별 계산과 같음)."""
    rew, val = _traj(T=12)
    gamma, lam = 0.99, 0.95
    ended = torch.zeros_like(rew)
    ended[3] = 1.0
    ended[7] = 1.0
    got = truncated_gae(rew, val, gamma, lam, ended)
    # 구간 [0..3], [4..7], [8..T-1]을 따로 계산: 끝난 구간은 마지막 부트스트랩 값을 0으로 둔다
    for lo, hi, terminal in ((0, 3, True), (4, 7, True), (8, len(rew) - 1, False)):
        v = val[lo:hi + 2].clone()
        if terminal:
            v[-1] = 0.0
        want = truncated_gae(rew[lo:hi + 1], v, gamma, lam)
        assert torch.allclose(got[lo:hi + 1], want, atol=1e-13)


def test_gae_done_matches_runner_rule_transcribed_with_dones_convention():
    """runner.py의 규칙을 mb_dones(스텝 t의 관측이 새 에피소드의 첫 관측이면 1) 규칙으로 따로 옮긴 것과 대조."""
    rew, val = _traj(T=12)
    gamma, lam = 0.99, 0.95
    T = len(rew)
    mb_dones = torch.zeros(T, dtype=rew.dtype)
    mb_dones[4] = 1.0  # 스텝 3 뒤에 끝남
    mb_dones[8] = 1.0  # 스텝 7 뒤에 끝남
    last_done = torch.tensor(1.0, dtype=rew.dtype)  # 롤아웃 끝에서 에피소드가 끝남
    adv = torch.zeros(T, dtype=rew.dtype)
    last = 0.0
    for t in reversed(range(T)):
        if t == T - 1:
            nextnonterminal, nextvalues = 1.0 - last_done, val[T]
        else:
            nextnonterminal, nextvalues = 1.0 - mb_dones[t + 1], val[t + 1]
        delta = rew[t] + gamma * nextvalues * nextnonterminal - val[t]
        adv[t] = last = delta + gamma * lam * nextnonterminal * last
    ended = torch.cat([mb_dones[1:], last_done.reshape(1)])
    assert torch.allclose(truncated_gae(rew, val, gamma, lam, ended), adv, atol=1e-13)


def test_ratio_from_logp_is_exp_difference():
    a, b = torch.tensor([-1.0, -2.0]), torch.tensor([-1.5, -1.0])
    assert torch.allclose(ratio_from_logp(a, b), torch.exp(a - b))


# ---------------------------------------------------------------- 한 배치 ≤10 스텝 토이 (학습 아님)


def test_adam_steps_record_is_consistent_and_bounded():
    model, b = _problem(n=64, seed=10)
    log = adam_steps(model, b, lr=1e-2, steps=10, eps=EPS)
    assert len(log) == 11
    assert abs(log[0]["mean_ratio"] - 1) < 1e-12 and log[0]["frac_zero_grad"] == 0.0
    assert log[-1]["kl_old_new"] > log[0]["kl_old_new"]
    with pytest.raises(AssertionError):
        adam_steps(model, b, lr=1e-2, steps=11)
