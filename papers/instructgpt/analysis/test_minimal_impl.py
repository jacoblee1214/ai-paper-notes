"""InstructGPT 최소 구현의 성질 테스트. 학습 없음, 표 형태 정책의 전수 열거와 한 스텝 갱신만 쓴다."""
import math

import pytest
import torch
from torch.nn import functional as F

import minimal_impl as m

V, T = 3, 3


@pytest.fixture
def world():
    g = torch.Generator().manual_seed(0)
    ref = torch.randn(V + 1, V, generator=g)
    theta = ref + 0.0
    seqs = m.all_sequences(V, T)
    R = torch.randn(seqs.shape[0], generator=g)
    return ref, theta, seqs, R


# ---- 보상 모델 ----
@pytest.mark.parametrize("K", [4, 6, 9])
def test_rm_loss_shift_invariant(K):
    g = torch.Generator().manual_seed(K)
    r = torch.randn(K, generator=g)
    rank = list(torch.randperm(K, generator=g).tolist())
    base = m.rm_loss_one_prompt(r, rank)
    for c in (-7.0, 0.3, 100.0):
        assert torch.allclose(m.rm_loss_one_prompt(r + c, rank), base, atol=1e-10)


@pytest.mark.parametrize("K", [2, 4, 9])
def test_rm_loss_zero_reward_is_log2_times_pair_fraction(K):
    loss = m.rm_loss_one_prompt(torch.zeros(K), list(range(K)))
    assert loss.item() == pytest.approx(math.log(2), abs=1e-12)  # 정규화 1/C(K,2)라 K와 무관


def test_rm_ties_dropped_and_gradient_matches():
    r = torch.tensor([0.3, -0.2, 1.1, 0.0, 0.5])
    rank = [0, 1, 1, 2, 3]  # 1, 2번 동점
    assert len(m.comparison_pairs(rank)) == 9
    rr = r.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(m.rm_loss_one_prompt(rr, rank), rr)
    assert torch.allclose(g, m.rm_grad_closed_form(r, rank), atol=1e-12)


@pytest.mark.parametrize("K", [4, 9])
def test_rm_grad_closed_form_and_sums_to_zero(K):
    g0 = torch.Generator().manual_seed(1)
    r = torch.randn(K, generator=g0)
    rank = list(range(K))
    rr = r.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(m.rm_loss_one_prompt(rr, rank), rr)
    assert torch.allclose(g, m.rm_grad_closed_form(r, rank), atol=1e-12)
    assert g.sum().abs().item() < 1e-12  # 이동 불변성의 기울기 표현


def test_rm_all_ties_zero_loss():
    assert m.rm_loss_one_prompt(torch.randn(5), [1] * 5).item() == 0.0


def test_rm_forward_counts():
    c = m.rm_forward_counts(9)
    assert (c["pairs"], c["per_pair_forwards"], c["batched_forwards"], c["uses_per_completion"]) == (36, 72, 9, 8)
    c4 = m.rm_forward_counts(4)
    assert (c4["pairs"], c4["batched_forwards"]) == (6, 4)


def test_rm_batch_gives_equal_prompt_weight_but_flat_does_not():
    # K=4(6쌍)와 K=9(36쌍) 프롬프트: 묶음 손실에서는 쌍마다 1/C(K,2)이라 프롬프트 가중이 같고,
    # 쌍을 섞으면 K=9 프롬프트의 가중이 6배가 된다.
    g = torch.Generator().manual_seed(3)
    r4, r9 = torch.randn(4, generator=g), torch.randn(9, generator=g)
    k4, k9 = list(range(4)), list(range(9))
    batch = m.rm_loss_batch([r4, r9], [k4, k9])
    assert batch.item() == pytest.approx(0.5 * (m.rm_loss_one_prompt(r4, k4) + m.rm_loss_one_prompt(r9, k9)).item())
    flat = m.rm_loss_flat_pairs([r4, r9], [k4, k9])
    l4 = -F.logsigmoid(torch.stack([r4[w] - r4[l] for w, l in m.comparison_pairs(k4)])).sum()
    l9 = -F.logsigmoid(torch.stack([r9[w] - r9[l] for w, l in m.comparison_pairs(k9)])).sum()
    assert flat.item() == pytest.approx(((l4 + l9) / 42).item())
    assert 36 / 6 == 6.0


def test_rm_one_step_update_direction():
    g = torch.Generator().manual_seed(5)
    feats = torch.randn(6, 8, generator=g)          # 응답 6개의 특징
    w0 = torch.randn(8, generator=g) * 0.1
    rank = list(range(6))
    loss = lambda w: m.rm_loss_one_prompt(feats @ w, rank)
    ww = w0.clone().requires_grad_(True)
    (gr,) = torch.autograd.grad(loss(ww), ww)
    w1 = w0 - 0.05 * gr                              # 한 스텝
    assert loss(w1) < loss(w0)
    r0, r1 = feats @ w0, feats @ w1
    assert (r1[0] - r1[5]) > (r0[0] - r0[5])         # 최선과 최악의 보상 차이가 벌어짐


def test_normalize_bias_demo_mean_zero():
    s = torch.randn(10) + 3.0
    assert (s + m.normalize_bias(s)).mean().abs().item() < 1e-12


def test_bt_agreement_and_ceiling():
    s = m.solve_bt_scale(0.726)
    a, ceil = m.bt_agreement_and_ceiling(s)
    assert a == pytest.approx(0.726, abs=1e-6)
    assert ceil > a                                   # 한 평가자를 맞히는 천장은 두 평가자의 일치율보다 높다
    assert m.bt_agreement_and_ceiling(0.0) == pytest.approx((0.5, 0.5))
    assert m.bt_agreement_and_ceiling(20.0)[1] > 0.95


# ---- KL 벌점 ----
def test_kl_zero_at_reference(world):
    ref, theta, seqs, R = world
    lt, lr = m.token_logprobs(theta, seqs), m.token_logprobs(ref, seqs)
    assert (lt - lr).abs().max().item() == 0.0
    assert m.seq_kl(m.seq_logprobs(theta, seqs), m.seq_logprobs(ref, seqs)).item() == pytest.approx(0.0, abs=1e-15)


def test_distribution_normalized(world):
    ref, _, seqs, _ = world
    assert m.seq_logprobs(ref, seqs).exp().sum().item() == pytest.approx(1.0, abs=1e-12)


def test_token_penalties_sum_to_sequence_log_ratio(world):
    ref, _, seqs, R = world
    theta = ref + torch.randn(V + 1, V, generator=torch.Generator().manual_seed(2)) * 0.5
    lt, lr = m.token_logprobs(theta, seqs), m.token_logprobs(ref, seqs)
    r = m.token_rewards(R, lt, lr, beta=0.02)
    assert torch.allclose(r.sum(-1), R - 0.02 * (lt.sum(-1) - lr.sum(-1)), atol=1e-12)
    # RM 점수는 마지막 토큰에만 들어간다
    r0 = m.token_rewards(torch.zeros_like(R), lt, lr, 0.02)
    assert torch.allclose(r[:, :-1], r0[:, :-1]) and torch.allclose(r[:, -1] - r0[:, -1], R)


def test_expected_token_kl_sums_to_sequence_kl(world):
    ref, _, seqs, _ = world
    theta = ref + torch.randn(V + 1, V, generator=torch.Generator().manual_seed(4))
    lt, lr = m.token_logprobs(theta, seqs), m.token_logprobs(ref, seqs)
    w = lt.sum(-1).exp()
    per_token = (w[:, None] * (lt - lr)).sum(0)       # 각 위치의 기대 로그비
    kl = m.seq_kl(lt.sum(-1), lr.sum(-1))
    assert per_token.sum().item() == pytest.approx(kl.item(), abs=1e-12)
    assert kl.item() > 0


# ---- 정확한 정책 기울기, 최적해 ----
def test_reward_to_go_full_return_and_autograd_agree(world):
    ref, _, seqs, R = world
    theta = ref + torch.randn(V + 1, V, generator=torch.Generator().manual_seed(7)) * 0.6
    beta = 0.3
    th = theta.clone().requires_grad_(True)
    (g_auto,) = torch.autograd.grad(m.exact_objective(th, ref, seqs, R, beta), th)
    g_rtg = m.pg_grad_reward_to_go(theta, ref, seqs, R, beta)
    g_full = m.pg_grad_full_return(theta, ref, seqs, R, beta)
    assert torch.allclose(g_rtg, g_auto, atol=1e-10)
    assert torch.allclose(g_full, g_auto, atol=1e-10)


def test_optimal_policy_has_zero_gradient_and_max_value(world):
    ref, _, seqs, R = world
    beta = 0.5
    ref_lp = m.seq_logprobs(ref, seqs)
    star = m.optimal_policy_logits(ref_lp, R, beta)
    obj = lambda lp: (lp.exp() * (R - beta * (lp - ref_lp))).sum()
    z = star.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(obj(F.log_softmax(z, 0)), z)
    assert g.abs().max().item() < 1e-12
    assert obj(star).item() == pytest.approx(beta * torch.logsumexp(ref_lp + R / beta, 0).item(), abs=1e-12)
    for s in range(5):
        other = F.log_softmax(star + 0.3 * torch.randn(star.shape, generator=torch.Generator().manual_seed(s)), 0)
        assert obj(other) < obj(star)


def test_first_step_gradient_independent_of_beta_at_reference(world):
    ref, theta, seqs, R = world
    gs = []
    for beta in (0.02, 1.0, 50.0):
        th = theta.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(m.exact_objective(th, ref, seqs, R, beta), th)
        gs.append(g)
    assert torch.allclose(gs[0], gs[1], atol=1e-12) and torch.allclose(gs[0], gs[2], atol=1e-12)


def test_one_step_raises_objective_and_kl_scales_quadratically(world):
    ref, theta, seqs, R = world
    beta = 0.02
    obj = lambda th: m.exact_objective(th, ref, seqs, R, beta)
    kls = {}
    for lr in (0.01, 0.02):
        th1 = m.gradient_steps(theta, obj, lr, 1)
        assert obj(th1) > obj(theta)
        kls[lr] = m.seq_kl(m.seq_logprobs(th1, seqs), m.seq_logprobs(ref, seqs)).item()
    assert kls[0.02] / kls[0.01] == pytest.approx(4.0, rel=0.05)


def test_one_step_moves_mass_toward_high_reward(world):
    ref, theta, seqs, R = world
    th1 = m.gradient_steps(theta, lambda th: m.exact_objective(th, ref, seqs, R, 0.02), 0.05, 1)
    p0, p1 = m.seq_logprobs(theta, seqs).exp(), m.seq_logprobs(th1, seqs).exp()
    assert (p1 * R).sum() > (p0 * R).sum()


def test_ten_steps_large_beta_stays_closer_to_reference(world):
    ref, theta, seqs, R = world
    kl = {}
    for beta in (0.02, 5.0):
        th = m.gradient_steps(theta, lambda t: m.exact_objective(t, ref, seqs, R, beta), 0.5, 10)
        kl[beta] = m.seq_kl(m.seq_logprobs(th, seqs), m.seq_logprobs(ref, seqs)).item()
    assert kl[5.0] < kl[0.02]


# ---- PPO-ptx ----
def _pt(world, seed=11):
    ref, theta, seqs, R = world
    g = torch.Generator().manual_seed(seed)
    w = F.softmax(torch.randn(seqs.shape[0], generator=g) * 1.5, 0)   # 사전학습 분포(시퀀스 위의 분포)
    return w


def test_ppo_ptx_gamma_zero_is_ppo_and_gradient_is_additive(world):
    ref, theta, seqs, R = world
    w = _pt(world)
    th = (ref + 0.1 * torch.randn(V + 1, V, generator=torch.Generator().manual_seed(9))).requires_grad_(True)
    f = lambda gamma: m.ppo_ptx_objective(th, theta, ref, seqs, R, 0.02, gamma, seqs, w)
    g0, = torch.autograd.grad(f(0.0), th)
    g1, = torch.autograd.grad(f(27.8), th)
    gp, = torch.autograd.grad((w * m.seq_logprobs(th, seqs)).sum(), th)
    assert torch.allclose(g1 - g0, 27.8 * gp, atol=1e-9)


def test_ppo_clip_gradient_matches_policy_gradient_at_old_policy(world):
    ref, theta, seqs, R = world
    w = _pt(world)
    th = theta.clone().requires_grad_(True)
    g, = torch.autograd.grad(m.ppo_ptx_objective(th, theta, ref, seqs, R, 0.02, 0.0, seqs, w), th)
    # 이점 = G - V(접두)이고 기댓값이 같은 정책 기울기에서 기저선만 다르다
    assert torch.allclose(g, m.pg_grad_reward_to_go(theta, ref, seqs, R, 0.02), atol=1e-10)


def test_prefix_value_advantage_has_zero_mean_per_prefix(world):
    ref, theta, seqs, R = world
    lt = m.token_logprobs(theta, seqs)
    G = m.reward_to_go(m.token_rewards(R, lt, m.token_logprobs(ref, seqs), 0.02))
    w = lt.sum(-1).exp()
    adv = G - m.prefix_value(G, w, seqs)
    assert (w[:, None] * adv).sum(0).abs().max().item() < 1e-12


def test_ptx_step_raises_pretrain_loglik_more_with_larger_gamma(world):
    ref, theta, seqs, R = world
    w = _pt(world)
    pt_ll = lambda th: (w * m.seq_logprobs(th, seqs)).sum()
    res = {}
    for gamma in (0.0, 1.0, 27.8):
        obj = lambda th, gamma=gamma: m.ppo_ptx_objective(th, theta, ref, seqs, R, 0.02, gamma, seqs, w)
        th1 = m.gradient_steps(theta, obj, 0.002, 1)
        res[gamma] = (pt_ll(th1) - pt_ll(theta)).item()
    assert res[0.0] < res[1.0] < res[27.8]
    assert res[27.8] > 0


def test_ppo_clip_zeroes_gradient_when_ratio_exceeds_band(world):
    lt_old = torch.zeros(1, 2)
    lt_new = torch.tensor([[math.log(1.5), math.log(0.5)]], requires_grad=True)
    adv = torch.tensor([[1.0, -1.0]])
    f = m.ppo_clip_term(lt_new, lt_old, adv, torch.ones(1), 0.2)
    g, = torch.autograd.grad(f, lt_new)
    assert g.abs().max().item() == 0.0      # A>0이고 r>1.2, A<0이고 r<0.8: 둘 다 클립


# ---- 표와 산술 ----
def test_table6_and_table9_consistency():
    assert 11295 + 1430 == 12725 and 1550 + 103 == 1653
    assert 6623 + 26584 == 33207 and 3488 + 14399 == 17887
    assert 11295 + 1550 == 12845 and 1430 + 103 == 1533        # 표 11 = 표 6의 train + valid
    assert 12725 + 1653 == 12845 + 1533


def test_table1_shares():
    share = dict(gen=45.6, oqa=12.4, brain=11.2, chat=8.4, rew=6.6, summ=4.2, cls=3.5, other=3.5, cqa=2.6, ext=1.9)
    assert sum(share.values()) == pytest.approx(99.9)
    assert share["oqa"] + share["cqa"] + share["cls"] == pytest.approx(18.5)   # 본문 "about 18%"
    assert share["gen"] + share["brain"] == pytest.approx(56.8)                # 본문 "about 57%"


def test_rm_batch_size_bound():
    assert 64 * math.comb(9, 2) == 2304


def test_gpt3_compute_check_and_ratio():
    gpt3 = m.pfs_days(m.train_flops(175e9, 300e9))
    assert gpt3 == pytest.approx(3640, rel=0.01)                  # 논문의 3,640과 일치
    assert 60 / 3640 == pytest.approx(0.0165, abs=1e-4)


def test_implied_n_and_halfwidth_roundtrip():
    n = m.implied_n(0.85, 0.03)
    assert m.binom_halfwidth(0.85, n) == pytest.approx(0.03, abs=1e-12)
    assert 500 < n < 600
    assert m.binom_halfwidth(0.85, 3196) < 0.0125        # 검정 프롬프트 3,196개가 전부 독립이면 ±1.2%


def test_bt_transitivity_sanity():
    assert m.bt_implied_winrate(0.5, 0.5) == pytest.approx(0.5)
    a = m.bt_implied_winrate(0.66, 0.24)
    assert 0.85 < a < 0.87
