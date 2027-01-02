"""DPO 최소 구현의 성질 테스트. 학습 없음: 표 형태 정책의 전수 열거, 닫힌 식, 한 스텝(많아야 10스텝) 갱신만 쓴다."""
import math

import pytest
import torch
from torch.nn import functional as F

import minimal_impl as m

V, T = 3, 3
BETAS = [0.02, 0.1, 0.5, 5.0]


@pytest.fixture(scope="module")
def world():
    """InstructGPT 분석과 같은 토이: 시드 0에서 참조 표 theta_ref와 보상 R(27개 시퀀스)을 뽑는다."""
    g = torch.Generator().manual_seed(0)
    ref_theta = torch.randn(V + 1, V, generator=g)
    seqs = m.all_sequences(V, T)
    R = torch.randn(seqs.shape[0], generator=g)
    ref_logp = m.seq_logprobs(ref_theta, seqs)
    return ref_theta, seqs, R, ref_logp


@pytest.fixture(scope="module")
def two_prompts():
    """프롬프트 2개: 프롬프트마다 다른 참조 표와 보상. 분배 함수 Z(x)가 프롬프트마다 다르게 나오게 한다."""
    seqs = m.all_sequences(V, T)
    refs, Rs = [], []
    for s in (1, 2):
        g = torch.Generator().manual_seed(s)
        refs.append(m.seq_logprobs(torch.randn(V + 1, V, generator=g), seqs))
        Rs.append(2.0 * torch.randn(seqs.shape[0], generator=g))
    return torch.stack(refs), torch.stack(Rs)


# ---- 0. 토이의 기본 성질 ----
def test_reference_is_distribution(world):
    _, _, _, ref_logp = world
    assert ref_logp.exp().sum().item() == pytest.approx(1.0, abs=1e-12)
    assert ref_logp.shape == (27,)


# ---- 1. 식 (4), (5): 최적해와 재매개화 ----
@pytest.mark.parametrize("beta", BETAS)
def test_optimal_policy_is_normalized_and_maximizes_J(world, beta):
    _, _, R, ref = world
    opt = m.optimal_logp(ref, R, beta)
    assert opt.exp().sum().item() == pytest.approx(1.0, abs=1e-12)
    J = lambda z: m.rlhf_objective(z, ref, R, beta)
    # 최댓값 = beta log Z
    assert J(opt).item() == pytest.approx(beta * m.log_partition(ref, R, beta).item(), abs=1e-11)
    # 기울기 0, 무작위 로짓은 더 낮다(식 3은 로짓에 대해 오목하지 않아도 유일 최대점)
    z = opt.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(m.rlhf_objective(z, ref, R, beta), z)
    assert g.abs().max().item() < 1e-11
    gen = torch.Generator().manual_seed(7)
    for _ in range(5):
        assert J(opt + 0.5 * torch.randn(27, generator=gen)).item() < J(opt).item()


@pytest.mark.parametrize("beta", BETAS)
def test_reparameterization_eq5(world, beta):
    """r = beta log(pi_r/pi_ref) + beta log Z (식 5)."""
    _, _, R, ref = world
    opt = m.optimal_logp(ref, R, beta)
    lhs = R
    rhs = m.implicit_reward(opt, ref, beta) + beta * m.log_partition(ref, R, beta)
    assert torch.allclose(lhs, rhs, atol=1e-11)


def test_partition_cancels_in_bt(two_prompts):
    """식 (6): 최적 정책 아래의 선호 확률이 BT 확률 sigma(r1 - r2)와 같다. Z(x)는 프롬프트마다 다르다."""
    ref, R = two_prompts
    beta = 0.3
    opt = m.optimal_logp(ref, R, beta)
    logZ = m.log_partition(ref, R, beta)
    assert (logZ[0] - logZ[1]).abs().item() > 1e-3  # Z가 실제로 다름
    assert torch.allclose(m.pref_prob_from_policy(opt, ref, beta), m.bt_prob(R), atol=1e-12)


# ---- 2. 보조정리 1, 2, 정리 1, 명제 1 ----
def test_lemma1_and_lemma2_prompt_shift(two_prompts):
    """같은 동치류(r + f(x))는 선호 분포(보조정리 1)와 최적 정책(보조정리 2)이 같다."""
    ref, R = two_prompts
    beta = 0.5
    f = torch.tensor([[3.7], [-12.0]])
    assert torch.allclose(m.bt_prob(R + f), m.bt_prob(R), atol=1e-12)
    assert torch.allclose(m.optimal_logp(ref, R + f, beta), m.optimal_logp(ref, R, beta), atol=1e-11)


def test_lemma1_plackett_luce_shift():
    r = torch.tensor([0.3, -1.2, 2.0, 0.7])
    for perm in [(0, 1, 2, 3), (2, 0, 3, 1)]:
        a = m.pl_logprob(r[list(perm)])
        b = m.pl_logprob((r + 9.1)[list(perm)])
        assert a.item() == pytest.approx(b.item(), abs=1e-12)


@pytest.mark.parametrize("K", [2, 3, 4])
def test_plackett_luce_probabilities_sum_to_one(K):
    g = torch.Generator().manual_seed(K)
    r = torch.randn(K, generator=g)
    assert m.pl_all_permutation_probs(r).sum().item() == pytest.approx(1.0, abs=1e-12)


def test_pl_reduces_to_bt_for_K2(world):
    """식 (20)에서 K=2이면 식 (7)."""
    _, _, _, ref = world
    z = ref + 0.3 * torch.randn(27, generator=torch.Generator().manual_seed(3))
    logp = F.log_softmax(z, -1)
    beta = 0.4
    pl = m.dpo_pl_loss(logp, ref, [5, 11], beta)
    bt, _ = m.dpo_loss(logp, ref, torch.tensor([5]), torch.tensor([11]), beta)
    assert pl.item() == pytest.approx(bt.item(), abs=1e-12)


def test_theorem1_projection_is_unique_representative(two_prompts):
    """정리 1, 명제 1: f(r)은 식 (9)를 만족하는 동치류의 유일한 대표이고, 그 보상의 정책은 최적 정책이다."""
    ref, R = two_prompts
    beta = 0.5
    rp = m.project_reward(R, ref, beta)
    # 식 (9): sum_y pi_ref exp(r'/beta) = 1
    assert torch.allclose((ref + rp / beta).exp().sum(-1), torch.ones(2), atol=1e-12)
    # 같은 동치류의 다른 원소를 투영하면 같은 대표
    f = torch.tensor([[1.5], [-4.0]])
    assert torch.allclose(m.project_reward(R + f, ref, beta), rp, atol=1e-11)
    # r' = beta log(pi_r / pi_ref)
    assert torch.allclose(rp, m.implicit_reward(m.optimal_logp(ref, R, beta), ref, beta), atol=1e-11)
    # 식 (9)를 만족하는 다른 대표는 없다: 상수 c를 더하면 (9)의 합이 exp(c/beta) 배가 된다
    c = 0.7
    assert ((ref + (rp + c) / beta).exp().sum(-1) - math.exp(c / beta)).abs().max().item() < 1e-11


# ---- 3. 식 (7): DPO 손실과 기울기 ----
def test_dpo_loss_matches_appendix_b_code_and_formula(world):
    """부록 B 코드와 식 (7)을 같은 입력에서 비교한다. 같은 값이어야 한다."""
    _, _, _, ref = world
    z = ref + 0.4 * torch.randn(27, generator=torch.Generator().manual_seed(1))
    logp = F.log_softmax(z.requires_grad_(True), -1)
    w = torch.tensor([3, 8, 20])
    l = torch.tensor([10, 0, 26])
    beta = 0.1
    losses, rewards = m.dpo_loss(logp, ref, w, l, beta)
    by_hand = -torch.log(torch.sigmoid(beta * ((logp[w] - ref[w]) - (logp[l] - ref[l]))))
    assert torch.allclose(losses, by_hand, atol=1e-12)
    assert torch.allclose(rewards, beta * (logp - ref))
    assert losses.requires_grad is True and rewards.requires_grad is False  # 보상은 detach


def test_dpo_loss_at_reference_is_log2(world):
    _, _, _, ref = world
    losses, rewards = m.dpo_loss(ref, ref, torch.tensor([1, 2]), torch.tensor([5, 6]), 0.1)
    assert torch.allclose(losses, torch.full((2,), math.log(2)), atol=1e-12)
    assert rewards.abs().max().item() == 0.0


def test_dpo_loss_invariant_to_shared_logits_shift(world):
    """시퀀스 로짓 전체에 상수를 더해도(정규화 전) 손실이 같다: 분배 함수에 해당하는 자유도."""
    _, _, _, ref = world
    z = torch.randn(27, generator=torch.Generator().manual_seed(4))
    a, _ = m.dpo_loss(F.log_softmax(z, -1), ref, torch.tensor([2]), torch.tensor([9]), 0.2)
    b, _ = m.dpo_loss(F.log_softmax(z + 123.0, -1), ref, torch.tensor([2]), torch.tensor([9]), 0.2)
    assert torch.allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("beta", [0.05, 0.5, 2.0])
def test_dpo_gradient_closed_form_markov(world, beta):
    """4절의 기울기 식(-beta sigma(r_l - r_w)(grad log pi_w - grad log pi_l))이 autograd와 같다(마르코프 표)."""
    ref_theta, seqs, _, _ = world
    theta = ref_theta + 0.5 * torch.randn(ref_theta.shape, generator=torch.Generator().manual_seed(5))
    w, l = 4, 17
    th = theta.clone().requires_grad_(True)
    lp = m.seq_logprobs(th, seqs)
    ref = m.seq_logprobs(ref_theta, seqs)
    loss = -F.logsigmoid(m.dpo_margin(lp[w], lp[l], ref[w], ref[l], beta))
    (auto,) = torch.autograd.grad(loss, th)
    hand = m.dpo_grad_closed_form(theta, ref_theta, seqs, w, l, beta)
    assert torch.allclose(auto, hand, atol=1e-12)


def test_dpo_gradient_closed_form_logits(world):
    _, _, _, ref = world
    z = (ref + 0.6 * torch.randn(27, generator=torch.Generator().manual_seed(6))).requires_grad_(True)
    w, l, beta = 7, 19, 0.3
    logp = F.log_softmax(z, -1)
    loss = -F.logsigmoid(m.dpo_margin(logp[w], logp[l], ref[w], ref[l], beta))
    (auto,) = torch.autograd.grad(loss, z)
    hand = m.dpo_grad_logits_closed_form(z.detach(), ref, w, l, beta)
    assert torch.allclose(auto, hand, atol=1e-12)
    assert hand.sum().abs().item() < 1e-12  # 로짓 이동 불변성에 대응


def test_gradient_weight_decays_as_margin_grows(world):
    """기울기 가중 sigma(r_l - r_w)는 암묵 보상이 쌍을 맞게 정렬할수록 작아진다(4절의 '동적 가중')."""
    _, _, _, ref = world
    beta, w, l = 0.5, 6, 12
    ws, z = [], ref.clone()
    for _ in range(4):
        logp = F.log_softmax(z, -1)
        mg = m.dpo_margin(logp[w], logp[l], ref[w], ref[l], beta)
        ws.append(torch.sigmoid(-mg).item())
        z = m.gradient_steps(z, lambda t: -F.logsigmoid(m.dpo_margin(F.log_softmax(t, -1)[w], F.log_softmax(t, -1)[l], ref[w], ref[l], beta)), lr=2.0)
    assert ws[0] == pytest.approx(0.5, abs=1e-12)
    assert all(a > b for a, b in zip(ws, ws[1:]))


# ---- 4. 한 스텝 갱신의 방향 ----
def test_one_step_on_logits_raises_chosen_and_lowers_rejected(world):
    """시퀀스 수준 표에서는 어느 쌍이든 한 스텝이 log pi(y_w)를 올리고 log pi(y_l)을 내린다(전수: 27*26쌍)."""
    _, _, _, ref = world
    beta, lr = 0.1, 0.5
    for w in range(27):
        for l in range(27):
            if w == l:
                continue
            def L(t):
                lp = F.log_softmax(t, -1)
                return -F.logsigmoid(m.dpo_margin(lp[w], lp[l], ref[w], ref[l], beta))
            z1 = m.gradient_steps(ref, L, lr, steps=1)
            d = F.log_softmax(z1, -1) - ref
            assert d[w] > 0 and d[l] < 0


def test_markov_step_can_lower_chosen_logprob(world):
    """마르코프 표에서는 y_w와 y_l이 파라미터를 공유하므로 log pi(y_w)가 내려가는 쌍이 있다(우도 감소의 토이).

    1차 근사의 부호 양(|g_w|^2 - g_w . g_l)이 음인 쌍을 찾고, 그 쌍에서 실제 작은 스텝이 log pi(y_w)를 내림을 확인한다.
    """
    ref_theta, seqs, _, _ = world
    neg = [(w, l) for w in range(27) for l in range(27) if w != l and m.first_order_logp_change(ref_theta, seqs, w, l).item() < 0]
    assert len(neg) > 0
    w, l = neg[0]
    beta, lr = 0.1, 1e-3
    ref = m.seq_logprobs(ref_theta, seqs)

    def L(th):
        lp = m.seq_logprobs(th, seqs)
        return -F.logsigmoid(m.dpo_margin(lp[w], lp[l], ref[w], ref[l], beta))

    th1 = m.gradient_steps(ref_theta, L, lr, steps=1)
    lp1 = m.seq_logprobs(th1, seqs)
    assert lp1[w] < ref[w]  # 선호 응답의 로그 확률이 내려감
    assert lp1[l] < ref[l]
    # 상대 마진은 그래도 오른다 (손실은 내려감)
    assert L(th1) < L(ref_theta)


# ---- 5. 모집단 손실: DPO의 고정점 = RLHF 최적해 ----
@pytest.mark.parametrize("beta", [0.1, 1.0])
def test_population_dpo_minimum_is_rlhf_optimum(two_prompts, beta):
    """BT 라벨에서 모집단 DPO 손실은 pi*에서 하한(엔트로피)에 닿고 기울기가 0이다."""
    ref, R = two_prompts
    mu = torch.stack([m.pair_weights(ref[p].exp()) for p in range(2)])  # 프롬프트마다 다른 쌍 분포
    # 이 테스트는 프롬프트별 mu를 쓰므로 프롬프트 하나씩 계산해 평균
    tot, floor = 0.0, 0.0
    opt = m.optimal_logp(ref, R, beta)
    for p in range(2):
        tot = tot + m.population_dpo_loss(opt[p : p + 1], ref[p : p + 1], R[p : p + 1], beta, mu[p]).item() / 2
        floor = floor + m.population_entropy_floor(R[p : p + 1], mu[p]).item() / 2
        z = opt[p : p + 1].clone().requires_grad_(True)
        (g,) = torch.autograd.grad(m.population_dpo_loss(z, ref[p : p + 1], R[p : p + 1], beta, mu[p]), z)
        assert g.abs().max().item() < 1e-12
    assert tot == pytest.approx(floor, abs=1e-12)


def test_population_dpo_is_convex_in_logits(world):
    """D가 z에 대해 아핀이라서 모집단 DPO 손실은 로짓에 대해 볼록이다(중점 부등식, 무작위 점 여러 쌍)."""
    _, _, R, ref = world
    beta = 0.5
    mu = m.pair_weights(ref.exp())
    gen = torch.Generator().manual_seed(11)
    L = lambda z: m.population_dpo_loss(z[None], ref[None], R[None], beta, mu)
    for _ in range(20):
        a, b = 2 * torch.randn(27, generator=gen), 2 * torch.randn(27, generator=gen)
        assert L((a + b) / 2).item() <= 0.5 * (L(a).item() + L(b).item()) + 1e-12


def test_population_grad_closed_form(world):
    _, _, R, ref = world
    beta = 0.7
    mu = m.pair_weights(ref.exp())
    z = (ref + torch.randn(27, generator=torch.Generator().manual_seed(12))).requires_grad_(True)
    (auto,) = torch.autograd.grad(m.population_dpo_loss(z[None], ref[None], R[None], beta, mu), z)
    hand = m.population_dpo_grad_logits(z.detach()[None], ref[None], R[None], beta, mu)[0]
    assert torch.allclose(auto, hand, atol=1e-12)


def test_ten_steps_from_reference_move_toward_optimum(world):
    """참조에서 10스텝: KL(pi* || pi_theta)가 단조 감소한다. 유일 최적점이 pi*이므로 방향이 맞다."""
    _, _, R, ref = world
    beta = 0.5
    mu = m.pair_weights(ref.exp())
    opt = m.optimal_logp(ref, R, beta)
    z, kls = ref.clone(), []
    L = lambda t: m.population_dpo_loss(t[None], ref[None], R[None], beta, mu)
    for _ in range(10):
        kls.append(m.kl(opt, F.log_softmax(z, -1)).item())
        z = m.gradient_steps(z, L, lr=5.0, steps=1)
    kls.append(m.kl(opt, F.log_softmax(z, -1)).item())
    assert all(a > b for a, b in zip(kls, kls[1:]))
    assert kls[-1] < 0.9 * kls[0]


def test_dpo_and_rlhf_directions_agree_to_first_order(world):
    """참조에서 두 방향의 코사인: DPO(모집단, 참조에서 뽑은 쌍)와 RLHF 기울기는 보상이 작으면 같은 방향이다.

    sigma(x) - 1/2 = x/4 + O(x^3)이므로 보상 규모 s -> 0에서 코사인 -> 1이다(식으로도 정확히 성립).
    """
    _, _, R, ref = world
    beta = 0.5
    mu = m.pair_weights(ref.exp())
    cos = {}
    for s in (1e-3, 1.0, 10.0):
        Rs = s * R
        gd = -m.population_dpo_grad_logits(ref[None], ref[None], Rs[None], beta, mu)[0]
        gr = m.rlhf_grad_logits(ref, ref, Rs, beta)
        cos[s] = F.cosine_similarity(gd, gr, dim=0).item()
    assert cos[1e-3] > 1 - 1e-8
    assert cos[1e-3] > cos[1.0] > cos[10.0] > 0


def test_rlhf_grad_logits_closed_form(world):
    _, _, R, ref = world
    beta = 0.3
    z = (ref + torch.randn(27, generator=torch.Generator().manual_seed(13))).requires_grad_(True)
    (auto,) = torch.autograd.grad(m.rlhf_objective(z, ref, R, beta), z)
    assert torch.allclose(auto, m.rlhf_grad_logits(z.detach(), ref, R, beta), atol=1e-12)


# ---- 6. 5.2절: 정규화 항과 분산 ----
@pytest.mark.parametrize("beta", [0.1, 1.0])
def test_eq10_value_is_minus_beta_kl_to_optimum(world, beta):
    """식 (10)의 값 = J - beta log Z = -beta KL(pi || pi*) <= 0, 최적해에서 0."""
    _, _, R, ref = world
    z = ref + torch.randn(27, generator=torch.Generator().manual_seed(14))
    lhs = m.actor_critic_objective(z, ref, R, beta)
    rhs = -beta * m.kl(F.log_softmax(z, -1), m.optimal_logp(ref, R, beta))
    assert lhs.item() == pytest.approx(rhs.item(), abs=1e-11)
    assert m.actor_critic_objective(m.optimal_logp(ref, R, beta), ref, R, beta).abs().item() < 1e-11


def test_reinforce_mean_independent_of_baseline_variance_zero_at_optimum(world):
    """기준값 c는 기울기의 평균을 바꾸지 않고(정확한 합), 최적해에서 c = beta log Z이면 분산이 정확히 0이다."""
    _, _, R, ref = world
    beta = 0.5
    opt = m.optimal_logp(ref, R, beta)
    logZ = m.log_partition(ref, R, beta).item()
    mean0, var0 = m.reinforce_moments(opt, ref, R, beta, 0.0)
    meanZ, varZ = m.reinforce_moments(opt, ref, R, beta, beta * logZ)
    assert torch.allclose(mean0, meanZ, atol=1e-12)
    assert varZ.item() == pytest.approx(0.0, abs=1e-20)
    assert var0.item() > 1e-3  # 정규화 항이 없으면 0이 아니다(beta log Z != 0)
    # 참조 근처에서 평균은 J의 기울기와 같다
    z = ref + 0.3 * torch.randn(27, generator=torch.Generator().manual_seed(15))
    mean, _ = m.reinforce_moments(z, ref, R, beta, 0.37)
    assert torch.allclose(mean, m.rlhf_grad_logits(z, ref, R, beta), atol=1e-12)


def test_optimal_baseline_is_expected_return_not_logZ_away_from_optimum(world):
    """분산 최소 기준값 c는 정확한 2차식의 꼭짓점이다. 최적해에서는 beta log Z이고 참조에서는 아니다(5.2절 주장의 범위)."""
    _, _, R, ref = world
    beta = 0.5
    logZ_term = beta * m.log_partition(ref, R, beta).item()

    def c_star(z):
        v = [m.reinforce_moments(z, ref, R, beta, c)[1].item() for c in (0.0, 1.0, 2.0)]
        a = (v[0] - 2 * v[1] + v[2]) / 2  # Var(c) = a c^2 + b c + d
        b = v[1] - v[0] - a
        return -b / (2 * a)

    assert c_star(m.optimal_logp(ref, R, beta)) == pytest.approx(logZ_term, abs=1e-9)
    assert abs(c_star(ref.clone()) - logZ_term) > 0.05


# ---- 7. 한계: 유한 표본과 결정적 라벨, 표현력 ----
def test_deterministic_single_pair_has_no_finite_minimizer(world):
    """라벨이 결정적인 쌍 하나만 보면 기울기 가중 sigma(-margin)는 모든 유한 margin에서 양수라 최솟값에 도달하지 않는다."""
    _, _, _, ref = world
    beta, w, l = 0.1, 2, 13
    z = ref.clone()
    margins, grads = [], []
    for _ in range(10):
        lp = F.log_softmax(z, -1)
        margins.append(m.dpo_margin(lp[w], lp[l], ref[w], ref[l], beta).item())
        grads.append(m.dpo_grad_logits_closed_form(z, ref, w, l, beta).abs().max().item())
        z = m.gradient_steps(z, lambda t: -F.logsigmoid(m.dpo_margin(F.log_softmax(t, -1)[w], F.log_softmax(t, -1)[l], ref[w], ref[l], beta)), lr=50.0)
    assert all(a < b for a, b in zip(margins, margins[1:]))
    assert all(g > 0 for g in grads)
    d = [b - a for a, b in zip(margins, margins[1:])]
    assert all(x > 0 for x in d) and d[-1] < d[0]  # 마진은 계속 커지지만 증가폭은 줄어듦(가중 sigma(-m)가 줄어서)


@pytest.mark.parametrize("eps", [0.05, 0.2, 0.4])
def test_label_smoothing_has_finite_minimizer(eps):
    """cDPO(label_smoothing = eps): 마진 m에 대해 최소점이 sigma(m) = 1 - eps, 즉 m = logit(1 - eps) (유한)."""
    ms = torch.linspace(-6, 6, 120001)
    L = m.dpo_loss_label_smoothing(ms, eps)
    assert ms[L.argmin()].item() == pytest.approx(m.logit(1 - eps), abs=1e-3)


def test_ipo_loss_minimum_is_at_finite_margin():
    """공개 코드의 IPO 분기: (h - 1/(2 beta))^2 는 h = 1/(2 beta)에서 0."""
    beta = 0.1
    h = torch.linspace(-5, 20, 25001)
    assert h[m.ipo_loss(h, beta).argmin()].item() == pytest.approx(1 / (2 * beta), abs=1e-3)


def test_markov_table_cannot_represent_optimum(world):
    """pi*는 보상이 시퀀스 전체에 걸려 있어 1차 마르코프가 아니다: I(y1; y3 | y2) > 0 (참조는 정확히 0)."""
    _, _, R, ref = world
    assert m.cond_mutual_info_13_given_2(ref, V).abs().item() < 1e-12
    opt = m.optimal_logp(ref, R, 0.5)
    assert m.cond_mutual_info_13_given_2(opt, V).item() > 1e-3


# ---- 8. InstructGPT 분석과의 연결: 같은 토이, 같은 최적해 ----
@pytest.mark.parametrize("beta,Jstar", [(0.02, 1.0765), (0.5, 0.2282), (5.0, -0.0970)])
def test_same_toy_same_optimum_as_instructgpt_table(world, beta, Jstar):
    """InstructGPT 분석 03 3절 표의 J(pi*) = beta log Z 값(소수 넷째 자리)과 이 토이의 값이 일치한다."""
    _, _, R, ref = world
    assert beta * m.log_partition(ref, R, beta).item() == pytest.approx(Jstar, abs=6e-5)


@pytest.mark.parametrize("beta", [0.02, 0.5, 5.0])
def test_dpo_implicit_reward_of_rlhf_optimum_is_R_up_to_constant(world, beta):
    """RLHF 최적해의 DPO 암묵 보상은 R - beta log Z이고, 그 차이는 시퀀스에 무관한 상수다."""
    _, _, R, ref = world
    rh = m.implicit_reward(m.optimal_logp(ref, R, beta), ref, beta)
    diff = R - rh
    assert diff.max().item() - diff.min().item() < 1e-9
    assert diff[0].item() == pytest.approx(beta * m.log_partition(ref, R, beta).item(), abs=1e-9)


def test_direction_depends_on_pair_distribution_but_fixed_point_does_not(world):
    """쌍을 참조에서 뽑지 않고 균등하게 뽑으면 참조에서의 DPO 방향은 RLHF 방향과 크게 어긋나지만(코사인 약 0.55),
    고정점은 같다(기울기 0)."""
    _, _, R, ref = world
    beta = 0.5
    mu_u = m.pair_weights(torch.ones(27) / 27)
    gd = -m.population_dpo_grad_logits(ref[None], ref[None], 1e-3 * R[None], beta, mu_u)[0]
    gr = m.rlhf_grad_logits(ref, ref, 1e-3 * R, beta)
    assert F.cosine_similarity(gd, gr, dim=0).item() < 0.7
    opt = m.optimal_logp(ref, R, beta)
    g_opt = m.population_dpo_grad_logits(opt[None], ref[None], R[None], beta, mu_u)[0]
    assert g_opt.abs().max().item() < 1e-12


def test_appendix_a4_printed_gradient_has_wrong_weight(world):
    """v3 부록 A.4의 마지막 식(가중 sigma(r_w - r_l))은 식 (7)의 기울기(가중 sigma(r_l - r_w))와 마진 != 0에서 다르고, 마진 0에서만 같다."""
    ref_theta, seqs, _, _ = world
    w, l, beta = 4, 17, 0.5
    at_ref = m.dpo_grad_as_printed_in_appendix_a4(ref_theta, ref_theta, seqs, w, l, beta)
    assert torch.allclose(at_ref, m.dpo_grad_closed_form(ref_theta, ref_theta, seqs, w, l, beta), atol=1e-14)
    theta = ref_theta + 0.5 * torch.randn(ref_theta.shape, generator=torch.Generator().manual_seed(5))
    printed = m.dpo_grad_as_printed_in_appendix_a4(theta, ref_theta, seqs, w, l, beta)
    right = m.dpo_grad_closed_form(theta, ref_theta, seqs, w, l, beta)
    assert (printed - right).abs().max().item() > 1e-3
