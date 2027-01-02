"""GRPO 최소 구현의 성질 테스트. 학습 없음: 표 형태 정책의 전수 열거, 닫힌 식, 한 스텝(많아야 10스텝) 갱신만 쓴다."""
import math
from itertools import product

import pytest
import torch

import minimal_impl as m

V, T = 3, 3


@pytest.fixture(scope="module")
def world():
    """instructgpt, dpo 분석과 같은 토이: 시드 0의 참조 표와 보상 R(27개). 정답 = R > 0.3."""
    g = torch.Generator().manual_seed(0)
    ref = torch.randn(V + 1, V, generator=g)
    R = torch.randn(27, generator=g)
    seqs, L = m.all_sequences(V, T)
    corr = (R > 0.3).to(torch.get_default_dtype())
    Jtok = m.token_jacobian(ref, seqs, L)
    p = (m.seq_probs(ref, seqs, L) * corr).sum()
    return dict(ref=ref, seqs=seqs, L=L, corr=corr, Jtok=Jtok, p=p)


@pytest.fixture(scope="module")
def leaves():
    """길이가 1-3으로 달라지는 잎 15개(종료 토큰 0)."""
    g = torch.Generator().manual_seed(1)
    ref = torch.randn(V + 1, V, generator=g)
    seqs, L = m.eos_leaves(V, T, 0)
    r = (torch.randn(seqs.shape[0], generator=g) > 0).to(torch.get_default_dtype())
    return dict(ref=ref, seqs=seqs, L=L, corr=r, Jtok=m.token_jacobian(ref, seqs, L))


def perturbed(ref, s, scale=0.5):
    return ref + scale * torch.randn(ref.shape, generator=torch.Generator().manual_seed(s))


# ---- 0. 토이의 기본 성질 ----
def test_fixed_length_table_is_distribution(world):
    assert m.seq_probs(world["ref"], world["seqs"], world["L"]).sum().item() == pytest.approx(1.0, abs=1e-12)
    assert world["seqs"].shape == (27, 3)


def test_eos_leaves_are_distribution_and_lengths(leaves):
    assert leaves["seqs"].shape[0] == 15
    assert sorted(leaves["L"].tolist()) == [1] + [2] * 2 + [3] * 12
    assert m.seq_probs(leaves["ref"], leaves["seqs"], leaves["L"]).sum().item() == pytest.approx(1.0, abs=1e-12)


def test_token_logprobs_zero_outside_length(leaves):
    tl = m.token_logprobs(leaves["ref"], leaves["seqs"], leaves["L"])
    mask = torch.arange(3)[None, :] >= leaves["L"][:, None]
    assert tl[mask].abs().max().item() == 0.0


# ---- 1. 이점 ----
def test_advantage_zero_mean_unit_std():
    r = torch.tensor([[1.0, 0.0, 0.0, 1.0, 1.0], [0.3, 0.9, -0.2, 0.4, 1.1]])
    for ddof in (0, 1):
        A = m.group_advantage(r, ddof=ddof)
        assert A.sum(-1).abs().max().item() < 1e-12
        assert A.std(-1, correction=ddof).tolist() == pytest.approx([1.0, 1.0], abs=1e-12)


def test_advantage_constant_group_is_zero():
    A = m.group_advantage(torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))
    assert A.abs().max().item() == 0.0


def test_advantage_invariant_to_positive_affine_reward_only_with_std():
    r = torch.tensor([[0.2, 0.9, 0.4, 0.4]])
    a = m.group_advantage(r)
    assert torch.allclose(m.group_advantage(3.0 * r + 5.0), a, atol=1e-12)
    b = m.group_advantage(r, std=False)
    assert torch.allclose(m.group_advantage(3.0 * r + 5.0, std=False), 3.0 * b, atol=1e-12)


@pytest.mark.parametrize("G", [2, 4, 8])
@pytest.mark.parametrize("ddof", [0, 1])
def test_binary_advantage_closed_form(G, ddof):
    for K in range(1, G):
        r = torch.tensor([1.0] * K + [0.0] * (G - K))
        A = m.group_advantage(r, ddof=ddof)
        plus, minus = m.binary_advantage_values(K, G, ddof)
        assert A[0].item() == pytest.approx(plus, abs=1e-12)
        assert A[-1].item() == pytest.approx(minus, abs=1e-12)


def test_sample_std_advantage_is_population_times_constant():
    r = torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0]])
    assert (m.group_advantage(r, ddof=1) / m.group_advantage(r, ddof=0)).tolist()[0] == pytest.approx([math.sqrt(4 / 5)] * 5, abs=1e-12)


# ---- 2. 기대 기울기: 참 기울기의 몇 배인가 (결과 감독, 이진 보상) ----
@pytest.mark.parametrize("G", [2, 3])
@pytest.mark.parametrize("std", [False, True])
@pytest.mark.parametrize("ddof", [0, 1])
def test_expected_gradient_is_scalar_times_true_gradient(world, G, std, ddof):
    w = world
    gt = m.true_policy_gradient(w["ref"], w["seqs"], w["L"], w["corr"])
    g, _ = m.expected_group_gradient(w["ref"], w["seqs"], w["L"], G, lambda i: m.outcome_adv_tok(i, w["corr"], 3, ddof, std), length_norm=False, Jtok=w["Jtok"])
    c = m.grpo_scale_factor(w["p"], G, ddof=ddof, std=std).item()
    assert m.cosine(g, gt) == pytest.approx(1.0, abs=1e-12)
    assert (g - c * gt).abs().max().item() < 1e-12


def test_mean_only_factor_is_g_minus_1_over_g_g4(world):
    """평균만 뺀 판은 G = 4에서도 정확히 3/4배 (531,441개 그룹 전수 열거)."""
    w = world
    gt = m.true_policy_gradient(w["ref"], w["seqs"], w["L"], w["corr"])
    g, _ = m.expected_group_gradient(w["ref"], w["seqs"], w["L"], 4, lambda i: m.outcome_adv_tok(i, w["corr"], 3, 0, False), length_norm=False, Jtok=w["Jtok"])
    assert (g - 0.75 * gt).abs().max().item() < 1e-12


@pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.8])
def test_scale_factor_large_group_limit(p):
    c = m.grpo_scale_factor(torch.tensor(p), 512).item()
    assert c == pytest.approx(1 / math.sqrt(p * (1 - p)), rel=0.01)


def test_scale_factor_is_u_shaped_in_p():
    """표준편차 나눔: 정답률이 0이나 1에 가까운 질문의 기울기 배율이 커진다(p = 0.5에서 최소)."""
    ps = torch.tensor([0.05, 0.2, 0.5, 0.8, 0.95])
    c = m.grpo_scale_factor(ps, 8)
    assert c.argmin().item() == 2
    assert c[0] > c[1] > c[2] < c[3] < c[4]
    assert (c / (7 / 8)).max().item() > 1.5  # G = 8에서 평균만 뺀 판 대비 최대 1.5배 이상


def test_std_normalization_reweights_prompts_not_direction_within_prompt(world):
    """질문 두 개: 질문 안 방향은 그대로(코사인 1)이고, 질문 사이 비율이 c(p1)/c(p2)로 바뀐다."""
    G = 16
    p1, p2 = torch.tensor(0.1), torch.tensor(0.5)
    r_std = (m.grpo_scale_factor(p1, G) / m.grpo_scale_factor(p2, G)).item()
    r_mean = (m.grpo_scale_factor(p1, G, std=False) / m.grpo_scale_factor(p2, G, std=False)).item()
    assert r_mean == pytest.approx(1.0)
    assert r_std > 1.3


def test_graded_reward_std_normalization_changes_direction_but_mean_baseline_does_not(world):
    """연속 보상(보상 모델 점수를 흉내 낸 R)에서 평균만 빼면 (G-1)/G배이지만, 표준편차를 나누면 방향이 참 기울기에서 벗어난다."""
    w = world
    g = torch.Generator().manual_seed(0)
    torch.randn(V + 1, V, generator=g)
    R = torch.randn(27, generator=g)
    gt = m.true_policy_gradient(w["ref"], w["seqs"], w["L"], R)
    g0, _ = m.expected_group_gradient(w["ref"], w["seqs"], w["L"], 3, lambda i: m.outcome_adv_tok(i, R, 3, 0, False), length_norm=False, Jtok=w["Jtok"])
    g1, _ = m.expected_group_gradient(w["ref"], w["seqs"], w["L"], 3, lambda i: m.outcome_adv_tok(i, R, 3, 0, True), length_norm=False, Jtok=w["Jtok"])
    assert (g0 - (2 / 3) * gt).abs().max().item() < 1e-12
    assert 0.9 < m.cosine(g1, gt) < 0.99


# ---- 3. 길이 정규화 (1/|o_i|) ----
def test_length_norm_is_exact_factor_for_fixed_length(world):
    w = world
    a = lambda i: m.outcome_adv_tok(i, w["corr"], 3)
    g0, _ = m.expected_group_gradient(w["ref"], w["seqs"], w["L"], 3, a, length_norm=False, Jtok=w["Jtok"])
    g1, _ = m.expected_group_gradient(w["ref"], w["seqs"], w["L"], 3, a, length_norm=True, Jtok=w["Jtok"])
    assert (g1 - g0 / 3).abs().max().item() < 1e-12


def test_length_norm_rotates_expected_gradient_when_lengths_differ(leaves):
    w = leaves
    gt = m.true_policy_gradient(w["ref"], w["seqs"], w["L"], w["corr"])
    a = lambda i: m.outcome_adv_tok(i, w["corr"], 3)
    g0, _ = m.expected_group_gradient(w["ref"], w["seqs"], w["L"], 3, a, length_norm=False, Jtok=w["Jtok"])
    g1, _ = m.expected_group_gradient(w["ref"], w["seqs"], w["L"], 3, a, length_norm=True, Jtok=w["Jtok"])
    assert m.cosine(g0, gt) == pytest.approx(1.0, abs=1e-12)
    assert m.cosine(g1, gt) < 0.999


def _length_drift(w, ref, length_norm, wrong=True):
    """기대 기울기 방향으로 한 걸음 갈 때 (오답 또는 정답) 응답의 평균 길이가 변하는 1차 기울기."""
    g, _ = m.expected_group_gradient(ref, w["seqs"], w["L"], 4, lambda i: m.outcome_adv_tok(i, w["corr"], 3), length_norm=length_norm, Jtok=m.token_jacobian(ref, w["seqs"], w["L"]))
    g = g / g.norm()
    sel = (1 - w["corr"]) if wrong else w["corr"]
    th = ref.clone().requires_grad_(True)
    pp = m.seq_probs(th, w["seqs"], w["L"])
    f = (pp * sel * w["L"]).sum() / (pp * sel).sum()
    (gg,) = torch.autograd.grad(f, th)
    return (gg.reshape(-1) @ g).item()


def test_length_norm_pushes_wrong_answers_longer_than_plain_gradient(leaves):
    """Dr. GRPO가 지적한 편향의 토이 판: 1/|o| 정규화가 있으면 오답 응답의 평균 길이가 더 늘어나는 방향으로 간다(시드 12개 모두)."""
    w = leaves
    for s in range(12):
        g = torch.Generator().manual_seed(100 + s)
        ref = torch.randn(V + 1, V, generator=g)
        ww = dict(w)
        ww["corr"] = (torch.randn(15, generator=g) > 0).to(torch.get_default_dtype())
        if ww["corr"].sum() in (0, 15):
            continue
        assert _length_drift(ww, ref, True, wrong=True) > _length_drift(ww, ref, False, wrong=True)


def test_per_token_penalty_of_wrong_answer_shrinks_with_length():
    A = -0.8
    pens = [A / n for n in (1, 2, 3)]
    assert pens[0] < pens[1] < pens[2] < 0


# ---- 4. 목적 식(3, 19)의 autograd 기울기 = 식 (20)/(21) ----
def _random_group(w, seed, G=3):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, w["seqs"].shape[0], (G,), generator=g)
    r = w["corr"][idx]
    A = m.group_advantage(r.unsqueeze(0)).squeeze(0).unsqueeze(-1).expand(-1, 3).clone()
    return idx, A


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("length_norm", [True, False])
def test_eq19_autograd_equals_eq20_gc_form(world, seed, length_norm):
    """theta = theta_old에서 식 (19)의 기울기 = 식 (20) = (1/G) sum (1/|o|) sum_t [A + beta(ref/pi - 1)] grad log pi."""
    w = world
    ref = w["ref"]
    theta = perturbed(ref, seed)
    idx, A = _random_group(w, seed + 10)
    th = theta.clone().requires_grad_(True)
    J = m.grpo_objective(th, theta, ref, w["seqs"], w["L"], idx, A, eps=0.2, beta=0.04, length_norm=length_norm)
    (g_auto,) = torch.autograd.grad(J, th)
    GC = m.grpo_gc(theta, ref, w["seqs"], w["L"], idx, A, 0.04)
    Jtok = m.token_jacobian(theta, w["seqs"], w["L"])
    g_eq = m.unified_group_grad(theta, w["seqs"], w["L"], idx, GC, Jtok, length_norm=length_norm)
    assert (g_auto.reshape(-1) - g_eq).abs().max().item() < 1e-12


def test_clip_is_inactive_at_theta_old_but_active_after_a_step(world):
    """eps = 0.2: theta_old에서 비율이 1이라 클립 없음(식 3 = 식 19). 토큰 확률비가 1 + eps를 넘은 A > 0 토큰은 기울기 0."""
    w = world
    ref = w["ref"]
    idx, A = _random_group(w, 5, G=1)
    A = torch.ones(1, 3)
    th = ref.clone().requires_grad_(True)
    (g_clip,) = torch.autograd.grad(m.grpo_objective(th, ref, ref, w["seqs"], w["L"], idx, A, eps=0.2, beta=0.0), th)
    (g_noclip,) = torch.autograd.grad(m.grpo_objective(th, ref, ref, w["seqs"], w["L"], idx, A, eps=1e9, beta=0.0), th)
    assert (g_clip - g_noclip).abs().max().item() < 1e-12
    big = ref.clone()
    s = w["seqs"][idx[0]]
    big[3, s[0]] += 3.0  # 시작 상태에서 첫 토큰 확률을 크게 올림 -> 비율 > 1.2
    th2 = big.clone().requires_grad_(True)
    (gc,) = torch.autograd.grad(m.grpo_objective(th2, ref, ref, w["seqs"], w["L"], idx, A, eps=0.2, beta=0.0), th2)
    (gn,) = torch.autograd.grad(m.grpo_objective(th2, ref, ref, w["seqs"], w["L"], idx, A, eps=1e9, beta=0.0), th2)
    assert (gc - gn).abs().max().item() > 1e-3


def test_kl_gradient_vanishes_at_reference(world):
    """식 (21)의 KL 항 beta(ref/pi - 1)는 pi = ref에서 0이라 한 스텝 기울기에 KL 기여가 없다."""
    w = world
    idx, A = _random_group(w, 3)
    GC = m.grpo_gc(w["ref"], w["ref"], w["seqs"], w["L"], idx, A, 5.0)
    assert (GC - A * m._mask(w["L"][idx], 3)).abs().max().item() < 1e-15


def test_eq20_expected_over_all_groups_g2_matches_autograd_sum(world):
    """G = 2의 729개 그룹 각각의 식 (19) autograd 기울기를 확률로 가중해 더한 값 = 코드의 전수 열거 기대 기울기 + KL 항."""
    w = world
    ref = w["ref"]
    theta = perturbed(ref, 7, 0.4)
    seqs, L, corr = w["seqs"], w["L"], w["corr"]
    probs = m.seq_probs(theta, seqs, L)
    tot = torch.zeros(theta.numel())
    beta = 0.1
    for a, b in product(range(27), repeat=2):
        idx = torch.tensor([a, b])
        A = m.group_advantage(corr[idx].unsqueeze(0)).squeeze(0).unsqueeze(-1).expand(-1, 3).clone()
        th = theta.clone().requires_grad_(True)
        J = m.grpo_objective(th, theta, ref, seqs, L, idx, A, eps=0.2, beta=beta, length_norm=True)
        (g,) = torch.autograd.grad(J, th)
        tot += probs[a] * probs[b] * g.reshape(-1)
    Jt = m.token_jacobian(theta, seqs, L)
    g_adv, _ = m.expected_group_gradient(theta, seqs, L, 2, lambda i: m.outcome_adv_tok(i, corr, 3), length_norm=True, Jtok=Jt)
    # KL 항: -beta * E_{o~pi}[(1/|o|) sum_t grad k3_t] (한 표본당 평균이므로 그룹 평균과 같음)
    th = theta.clone().requires_grad_(True)
    tp, tr = m.token_logprobs(th, seqs, L), m.token_logprobs(ref, seqs, L)
    kl_term = (probs * (m.k3(tp, tr) * m._mask(L, 3)).sum(-1) / L).sum()
    (gk,) = torch.autograd.grad(kl_term, th)  # probs는 detach된 표본 분포
    # probs가 theta에 대해 미분되지 않게: 위 probs는 theta에서 계산되어 requires_grad가 없다
    assert (tot - (g_adv - beta * gk.reshape(-1))).abs().max().item() < 1e-11


# ---- 5. KL 추정량 (식 4) ----
def test_k3_nonnegative_and_zero_only_at_equal():
    x = torch.linspace(-4, 4, 401)
    v = m.k3(torch.zeros_like(x), x)  # logref = x, logp = 0
    assert v.min().item() >= 0.0
    assert v[200].item() == 0.0
    assert (v[torch.arange(401) != 200] > 0).all()


def test_k1_can_be_negative():
    assert m.k1(torch.tensor(-1.0), torch.tensor(-0.5)).item() < 0


@pytest.mark.parametrize("scale", [0.2, 1.0])
def test_k1_k3_are_unbiased_for_sequence_kl_exactly(world, scale):
    """표본 없이 전수 합: E_{o~pi}[sum_t k] = KL(pi || ref) (k1, k3). k2는 편향(0.5 (log r)^2의 기댓값은 KL이 아님)."""
    w = world
    th = perturbed(w["ref"], 3, scale)
    kl = m.exact_seq_kl(th, w["ref"], w["seqs"], w["L"]).item()
    assert m.expected_seq_estimator(th, w["ref"], w["seqs"], w["L"], m.k1).item() == pytest.approx(kl, abs=1e-12)
    assert m.expected_seq_estimator(th, w["ref"], w["seqs"], w["L"], m.k3).item() == pytest.approx(kl, abs=1e-12)
    assert abs(m.expected_seq_estimator(th, w["ref"], w["seqs"], w["L"], m.k2).item() - kl) > 1e-4


def test_k3_unbiased_also_with_variable_length_leaves(leaves):
    th = perturbed(leaves["ref"], 4, 0.7)
    kl = m.exact_seq_kl(th, leaves["ref"], leaves["seqs"], leaves["L"]).item()
    assert m.expected_seq_estimator(th, leaves["ref"], leaves["seqs"], leaves["L"], m.k3).item() == pytest.approx(kl, abs=1e-12)


def test_k3_has_smaller_exact_variance_than_k1_near_reference(world):
    w = world
    th = perturbed(w["ref"], 3, 0.1)
    v1 = m.estimator_variance(th, w["ref"], w["seqs"], w["L"], m.k1).item()
    v3 = m.estimator_variance(th, w["ref"], w["seqs"], w["L"], m.k3).item()
    assert v3 < v1


def test_k3_gradient_is_prefix_fixed_reverse_kl_not_forward(world):
    """k3를 손실로 쓸 때(표본은 pi_old에서, theta로 미분)의 기대 기울기 = 토큰별 역방향 KL(ref||pi)의 기울기(접두사 분포 고정).

    논문은 k3를 'KL(pi||ref)의 불편 추정량'이라 부르지만 값에 대해서만 맞고 기울기는 정방향 KL의 기울기가 아니다.
    """
    w = world
    th0 = perturbed(w["ref"], 9, 0.6)
    th = th0.clone().requires_grad_(True)
    tp, tr = m.token_logprobs(th, w["seqs"], w["L"]), m.token_logprobs(w["ref"], w["seqs"], w["L"])
    probs = m.seq_probs(th0, w["seqs"], w["L"])
    est = (probs * (m.k3(tp, tr) * m._mask(w["L"], 3)).sum(-1)).sum()
    (g_k3,) = torch.autograd.grad(est, th)
    t2 = th0.clone().requires_grad_(True)
    (g_rev,) = torch.autograd.grad(m.prefix_fixed_token_kl(th0, t2, w["ref"], w["seqs"], w["L"], forward=False), t2)
    t3 = th0.clone().requires_grad_(True)
    (g_fwd,) = torch.autograd.grad(m.prefix_fixed_token_kl(th0, t3, w["ref"], w["seqs"], w["L"], forward=True), t3)
    assert (g_k3 - g_rev).abs().max().item() < 1e-12
    assert (g_k3 - g_fwd).abs().max().item() > 1e-3


def test_k1_gradient_expectation_is_zero_and_k2_gives_forward_kl(world):
    w = world
    th0 = perturbed(w["ref"], 9, 0.6)
    probs = m.seq_probs(th0, w["seqs"], w["L"])
    mask = m._mask(w["L"], 3)
    for est, expect_zero in ((m.k1, True), (m.k2, False)):
        th = th0.clone().requires_grad_(True)
        e = (probs * (est(m.token_logprobs(th, w["seqs"], w["L"]), m.token_logprobs(w["ref"], w["seqs"], w["L"])) * mask).sum(-1)).sum()
        (g,) = torch.autograd.grad(e, th)
        if expect_zero:
            assert g.abs().max().item() < 1e-12
        else:
            t3 = th0.clone().requires_grad_(True)
            (gf,) = torch.autograd.grad(m.prefix_fixed_token_kl(th0, t3, w["ref"], w["seqs"], w["L"], forward=True), t3)
            assert (g - gf).abs().max().item() < 1e-12


def test_seq_level_kl_gradient_differs_from_token_level_k3(world):
    """시퀀스 수준 KL(pi||ref)의 기울기는 토큰별 추정량의 기대 기울기와 다르다(앞 토큰의 신용 항)."""
    w = world
    th0 = perturbed(w["ref"], 9, 0.6)
    t = th0.clone().requires_grad_(True)
    (g_seq,) = torch.autograd.grad(m.exact_seq_kl(t, w["ref"], w["seqs"], w["L"]), t)
    t2 = th0.clone().requires_grad_(True)
    (g_fwd,) = torch.autograd.grad(m.prefix_fixed_token_kl(th0, t2, w["ref"], w["seqs"], w["L"], forward=True), t2)
    assert (g_seq - g_fwd).abs().max().item() > 1e-4


# ---- 6. 과정 감독 이점 (4.1.3절) ----
def test_process_advantage_is_return_to_go_of_normalized_step_rewards():
    sr = [[0.2, 0.9], [0.5, 0.1], [0.7, 0.7]]
    ends = [[2, 3], [1, 3], [3, 3]]
    lens = torch.tensor([3, 3, 3])
    A = m.process_advantages(sr, ends, lens, 3)
    flat = torch.tensor([x for r in sr for x in r])
    n = lambda x: (x - flat.mean()) / flat.std(correction=0)
    assert A[0, 0].item() == pytest.approx((n(torch.tensor(0.2)) + n(torch.tensor(0.9))).item())
    assert A[0, 1].item() == pytest.approx((n(torch.tensor(0.2)) + n(torch.tensor(0.9))).item())
    assert A[0, 2].item() == pytest.approx(n(torch.tensor(0.9)).item())
    assert A[1, 0].item() == pytest.approx((n(torch.tensor(0.5)) + n(torch.tensor(0.1))).item())
    assert A[1, 1].item() == pytest.approx(n(torch.tensor(0.1)).item())


def test_process_advantage_matches_undiscounted_gae_with_zero_value():
    """식 자체는 gamma = lambda = 1, V = 0인 GAE(= 남은 보상의 합)와 같다: 단계 끝 토큰에만 정규화 보상을 놓고 뒤에서 누적."""
    sr = [[0.2, 0.9, 0.4], [0.5, 0.1, 0.3]]
    ends = [[1, 3, 4], [2, 3, 4]]
    lens = torch.tensor([4, 4])
    A = m.process_advantages(sr, ends, lens, 4)
    flat = torch.tensor([x for r in sr for x in r])
    for i in range(2):
        rew = torch.zeros(4)
        for r, e in zip(sr[i], ends[i]):
            rew[e - 1] += (r - flat.mean()) / flat.std(correction=0)
        ret = torch.flip(torch.cumsum(torch.flip(rew, [0]), 0), [0])
        assert A[i].tolist() == pytest.approx(ret.tolist(), abs=1e-12)


def test_process_reduces_to_outcome_with_single_step():
    r = [1.0, 0.0, 0.0, 1.0]
    A_p = m.process_advantages([[x] for x in r], [[3]] * 4, torch.tensor([3] * 4), 3)
    A_o = m.group_advantage(torch.tensor(r))
    assert torch.allclose(A_p, A_o.unsqueeze(-1).expand(-1, 3), atol=1e-12)


def test_process_constant_rewards_give_zero():
    A = m.process_advantages([[0.5, 0.5], [0.5, 0.5]], [[1, 3], [2, 3]], torch.tensor([3, 3]), 3)
    assert A.abs().max().item() == 0.0


def test_process_supervision_expected_gradient_is_not_exactly_the_true_gradient(world):
    """이상적인 PRM(2토큰 접두사의 정확한 성공확률)을 써도 논문 식의 기대 기울기 방향은 참 기울기와 달라진다(코사인 < 1, > 0.9)."""
    w = world
    seqs, L, corr, ref = w["seqs"], w["L"], w["corr"], w["ref"]
    probs = m.seq_probs(ref, seqs, L).reshape(3, 3, 3)
    cond = probs / probs.sum(-1, keepdim=True)
    V2 = (cond * corr.reshape(3, 3, 3)).sum(-1).reshape(9, 1).expand(9, 3).reshape(27)

    def adv(idx):
        r1, r2 = V2[idx], corr[idx]
        allr = torch.cat([r1, r2], -1)
        mean, std = allr.mean(-1, keepdim=True), allr.std(-1, correction=0, keepdim=True)
        n1 = torch.where(std > 0, (r1 - mean) / std.clamp_min(1e-300), torch.zeros_like(r1))
        n2 = torch.where(std > 0, (r2 - mean) / std.clamp_min(1e-300), torch.zeros_like(r2))
        A = torch.zeros(idx.shape[0], idx.shape[1], 3)
        A[:, :, 0], A[:, :, 1], A[:, :, 2] = n1 + n2, n1 + n2, n2
        return A

    gt = m.true_policy_gradient(ref, seqs, L, corr)
    g, _ = m.expected_group_gradient(ref, seqs, L, 2, adv, length_norm=False, Jtok=w["Jtok"])
    assert 0.9 < m.cosine(g, gt) < 0.999


# ---- 7. 통합 패러다임 (식 5-21): 방법별 목적의 기울기 = 자료원 x 기울기 계수 ----
def _pdata(seed, N=27):
    return torch.softmax(torch.randn(N, generator=torch.Generator().manual_seed(seed)), 0)


def test_sft_gradient_coefficient_is_one(world):
    w = world
    th0 = perturbed(w["ref"], 2)
    pd = _pdata(5)
    t = th0.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(m.objective_sft(t, w["seqs"], w["L"], pd), t)
    Jt = m.token_jacobian(th0, w["seqs"], w["L"])
    gu = m.unified_expected_grad(th0, w["seqs"], w["L"], pd, torch.ones(27, 3), Jt)
    assert (g.reshape(-1) - gu).abs().max().item() < 1e-12


def test_rft_gradient_coefficient_is_indicator_eq10(world):
    w = world
    th0 = perturbed(w["ref"], 2)
    psft = m.seq_probs(w["ref"], w["seqs"], w["L"])
    t = th0.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(m.objective_rft(t, w["seqs"], w["L"], psft, w["corr"]), t)
    Jt = m.token_jacobian(th0, w["seqs"], w["L"])
    gu = m.unified_expected_grad(th0, w["seqs"], w["L"], psft, w["corr"][:, None].expand(27, 3), Jt)
    assert (g.reshape(-1) - gu).abs().max().item() < 1e-12


def test_online_rft_equals_rft_at_sft_start_and_expected_gradient_is_grad_p(world):
    """Online RFT의 기댓값 기울기는 참 정책 기울기 grad p와 같다(I(o)가 보상). theta = theta_sft에서는 RFT와 같다."""
    w = world
    ref = w["ref"]
    p_on = m.seq_probs(ref, w["seqs"], w["L"])
    Jt = w["Jtok"]
    g_rft = m.unified_expected_grad(ref, w["seqs"], w["L"], p_on, w["corr"][:, None].expand(27, 3), Jt)
    # 고정 길이 3이면 1/|o| = 1/3이 곱해진다
    gt = m.true_policy_gradient(ref, w["seqs"], w["L"], w["corr"])
    assert (g_rft - gt / 3).abs().max().item() < 1e-12


def test_rft_and_online_rft_diverge_after_steps(world):
    """오프라인 RFT는 자료원이 pi_sft로 고정, Online RFT는 현재 정책에서 새로 뽑는다: 5스텝 뒤 갱신이 달라진다."""
    w = world
    ref, seqs, L, corr = w["ref"], w["seqs"], w["L"], w["corr"]
    p_sft = m.seq_probs(ref, seqs, L)
    GC = corr[:, None].expand(27, 3)

    def g_off(th):
        return m.unified_expected_grad(th, seqs, L, p_sft, GC, m.token_jacobian(th, seqs, L))

    def g_on(th):
        return m.unified_expected_grad(th, seqs, L, m.seq_probs(th, seqs, L), GC, m.token_jacobian(th, seqs, L))

    assert (g_off(ref) - g_on(ref)).abs().max().item() < 1e-12
    th_off = m.ascent_steps(ref, g_off, 3.0, 5)
    th_on = m.ascent_steps(ref, g_on, 3.0, 5)
    assert (th_off - th_on).abs().max().item() > 1e-3


def _dpo_pairs(w):
    """o+ 정답, o- 오답, 둘 다 pi_sft에서 독립으로 뽑는 쌍 분포."""
    p = m.seq_probs(w["ref"], w["seqs"], w["L"])
    pw = (p * w["corr"]).unsqueeze(1) * (p * (1 - w["corr"])).unsqueeze(0)
    return pw / pw.sum()


@pytest.mark.parametrize("beta", [0.1, 0.5, 2.0])
def test_dpo_gradient_eq13_with_sequence_level_gc(world, beta):
    w = world
    th0 = perturbed(w["ref"], 6, 0.3)
    pair = _dpo_pairs(w)
    t = th0.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(m.objective_dpo(t, w["ref"], w["seqs"], w["L"], pair, beta), t)
    Jt = m.token_jacobian(th0, w["seqs"], w["L"])
    GC = m.gc_dpo_sequence_level(th0, w["ref"], w["seqs"], w["L"], beta)
    gu = m.dpo_grad_unified(th0, w["ref"], w["seqs"], w["L"], pair, GC, Jt)
    # 논문의 식 (13)은 beta 계수를 적지 않았다: 목적 식 (12)의 진짜 기울기는 beta x (식 13의 꼴)
    assert (g.reshape(-1) / beta - gu).abs().max().item() < 1e-12
    assert (g.reshape(-1) - gu).abs().max().item() > 1e-4


def test_dpo_gc_read_per_token_as_printed_is_not_the_gradient(world):
    """식 (14)를 위치 t의 토큰 하나의 로그 비율로 읽으면 식 (12)의 기울기가 아니다(길이 정규화한 시퀀스 수준 양이어야 함)."""
    w = world
    th0 = perturbed(w["ref"], 6, 0.6)
    pair = _dpo_pairs(w)
    Jt = m.token_jacobian(th0, w["seqs"], w["L"])
    t = th0.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(m.objective_dpo(t, w["ref"], w["seqs"], w["L"], pair, 1.0), t)
    errs = []
    for tt in range(3):
        GC = m.gc_dpo_tokenwise_as_printed(th0, w["ref"], w["seqs"], w["L"], 1.0, tt)
        errs.append((g.reshape(-1) - m.dpo_grad_unified(th0, w["ref"], w["seqs"], w["L"], pair, GC, Jt)).abs().max().item())
    assert min(errs) > 1e-3


def test_dpo_gc_both_readings_agree_as_beta_goes_to_zero(world):
    w = world
    th0 = perturbed(w["ref"], 6, 0.6)
    a = m.gc_dpo_sequence_level(th0, w["ref"], w["seqs"], w["L"], 1e-8)
    b = m.gc_dpo_tokenwise_as_printed(th0, w["ref"], w["seqs"], w["L"], 1e-8, 0)
    assert (a - 0.5).abs().max().item() < 1e-7
    assert (a - b).abs().max().item() < 1e-7


def test_ppo_gradient_eq17_and_clip_eq15_equal_at_theta_old(world):
    w = world
    th0 = perturbed(w["ref"], 2)
    p_old = m.seq_probs(th0, w["seqs"], w["L"])
    A = torch.randn(27, 3, generator=torch.Generator().manual_seed(8))  # 임의의 이점 표 A_t (GAE 결과를 흉내)
    t = th0.clone().requires_grad_(True)
    (g16,) = torch.autograd.grad(m.objective_ppo(t, th0, w["seqs"], w["L"], p_old, A, None), t)
    t = th0.clone().requires_grad_(True)
    (g15,) = torch.autograd.grad(m.objective_ppo(t, th0, w["seqs"], w["L"], p_old, A, 0.2), t)
    Jt = m.token_jacobian(th0, w["seqs"], w["L"])
    g17 = m.unified_expected_grad(th0, w["seqs"], w["L"], p_old, A, Jt)
    assert (g16.reshape(-1) - g17).abs().max().item() < 1e-12
    assert (g15.reshape(-1) - g17).abs().max().item() < 1e-12


def test_grpo_gc_differs_from_online_rft_only_by_baseline_in_expectation(world):
    """이진 보상에서 GRPO(길이 정규화 없음)와 Online RFT의 기대 기울기는 같은 방향(코사인 1): 오답에 준 음의 계수는 기댓값에서 기준선일 뿐이다."""
    w = world
    a = lambda i: m.outcome_adv_tok(i, w["corr"], 3)
    g, _ = m.expected_group_gradient(w["ref"], w["seqs"], w["L"], 3, a, length_norm=False, Jtok=w["Jtok"])
    g_on = m.unified_expected_grad(w["ref"], w["seqs"], w["L"], m.seq_probs(w["ref"], w["seqs"], w["L"]), w["corr"][:, None].expand(27, 3), w["Jtok"]) * 3
    assert m.cosine(g, g_on) == pytest.approx(1.0, abs=1e-12)


def test_baseline_cuts_variance_but_also_shrinks_signal_at_small_group(world):
    """G = 2, 3 전수 열거: 평균 기준선 판의 표본 기울기 분산은 Online RFT보다 작지만(절댓값), 신호도 (G-1)/G배로 줄어
    G = 2에서는 잡음/신호(총분산 / |평균|^2)가 오히려 커진다. 표준편차 나눔은 이진 보상에서 잡음/신호를 바꾸지 못한다(같은 방향의 배율)."""
    w = world
    res = {}
    for G in (2, 3):
        for name, fn in (
            ("rft", lambda i: w["corr"][i].unsqueeze(-1).expand(-1, -1, 3)),
            ("mean", lambda i: m.outcome_adv_tok(i, w["corr"], 3, 0, False)),
            ("std", lambda i: m.outcome_adv_tok(i, w["corr"], 3, 0, True)),
        ):
            mean, var = m.group_gradient_moments(w["ref"], w["seqs"], w["L"], G, fn, length_norm=False, Jtok=w["Jtok"])
            res[(G, name)] = (var.item(), (var / (mean**2).sum()).item())
        assert res[(G, "mean")][0] < res[(G, "rft")][0]
        assert res[(G, "std")][1] == pytest.approx(res[(G, "mean")][1], rel=1e-10)
    assert res[(2, "mean")][1] > res[(2, "rft")][1]


# ---- 8. 한 스텝 갱신 ----
def test_one_step_increases_success_and_kl_is_second_order(world):
    w = world
    ref, seqs, L, corr = w["ref"], w["seqs"], w["L"], w["corr"]
    g, _ = m.expected_group_gradient(ref, seqs, L, 4, lambda i: m.outcome_adv_tok(i, corr, 3), length_norm=True, Jtok=w["Jtok"])
    p0 = (m.seq_probs(ref, seqs, L) * corr).sum().item()
    kls = []
    for lr in (0.05, 0.025):
        th = m.ascent_steps(ref, lambda _: g, lr, 1)
        assert (m.seq_probs(th, seqs, L) * corr).sum().item() > p0
        kls.append(m.exact_seq_kl(th, ref, seqs, L).item())
    assert kls[0] / kls[1] == pytest.approx(4.0, rel=0.1)  # lr 절반이면 KL은 1/4


def test_ascent_steps_limit():
    with pytest.raises(AssertionError):
        m.ascent_steps(torch.zeros(2, 2), lambda t: t, 0.1, 11)


# ---- 9. Maj@K와 Pass@K ----
def test_pass_at_k_closed_form_and_monotone():
    p = torch.tensor(0.3)
    assert m.pass_at_k(p, 1).item() == pytest.approx(0.3)
    assert m.pass_at_k(p, 64).item() == pytest.approx(1 - 0.7**64)
    assert m.pass_at_k(p, 8) > m.pass_at_k(p, 4)


def test_maj_at_1_equals_pass_at_1():
    probs = torch.tensor([0.35, 0.3, 0.2, 0.15])
    assert m.maj_at_k(probs, 1).item() == pytest.approx(0.35, abs=1e-12)


def test_maj_two_classes_matches_binomial_majority():
    p = 0.6
    probs = torch.tensor([p, 1 - p])
    K = 5
    exact = sum(math.comb(K, j) * p**j * (1 - p) ** (K - j) for j in range(3, K + 1))
    assert m.maj_at_k(probs, K).item() == pytest.approx(exact, abs=1e-12)
    K = 4  # 동률이 있는 짝수 K: 2대2는 절반
    exact = sum(math.comb(K, j) * p**j * (1 - p) ** (K - j) for j in range(3, K + 1)) + 0.5 * math.comb(4, 2) * p**2 * (1 - p) ** 2
    assert m.maj_at_k(probs, K).item() == pytest.approx(exact, abs=1e-12)


def test_majority_shares_sum_to_one_over_classes():
    probs = torch.tensor([0.4, 0.3, 0.2, 0.1])
    for K in (1, 2, 5, 16):
        tot = sum(m.maj_at_k(probs, K, correct=c).item() for c in range(4))
        assert tot == pytest.approx(1.0, abs=1e-10)


def test_maj_goes_to_plurality_indicator_and_pass_to_support_indicator():
    """K -> 큰 값: Maj@K는 최빈 클래스가 정답이면 1, 아니면 0. Pass@K는 정답 확률이 0보다 크면 1."""
    good = torch.tensor([0.55, 0.2, 0.15, 0.1])
    bad = torch.tensor([0.2, 0.55, 0.15, 0.1])
    assert m.maj_at_k(good, 64).item() > 0.99
    assert m.maj_at_k(bad, 64).item() < 0.01
    assert m.pass_at_k(bad[0], 64).item() > 0.999


def test_class_grpo_step_matches_enumeration_of_groups():
    """클래스 표(C = 3, G = 3)에서 식 (20)의 기대 기울기를 모든 그룹(27개)으로 더한 값이 c(p, G) p (e0 - pi)와 같다."""
    z = torch.tensor([0.2, 0.7, -0.3])
    pi = torch.softmax(z, 0)
    G = 3
    tot = torch.zeros(3)
    for grp in product(range(3), repeat=G):
        w = torch.prod(pi[list(grp)])
        r = torch.tensor([1.0 if c == 0 else 0.0 for c in grp])
        A = m.group_advantage(r)
        for i, c in enumerate(grp):
            score = torch.eye(3)[c] - pi  # grad_z log pi(c)
            tot += w * A[i] * score / G
    z1 = m.class_grpo_step(z, G, 1.0)
    assert (z1 - z - tot).abs().max().item() < 1e-12


def test_ten_steps_of_class_grpo_raise_maj_more_than_pass_at_large_k():
    """토이(표집 없음): 10스텝 뒤 Pass@1과 Maj@K가 오르고, 이미 1에 가까운 Pass@64는 거의 그대로다."""
    g = torch.Generator().manual_seed(3)
    z = 1.2 * torch.randn(16, 4, generator=g)
    z[:, 0] += 1.2
    z0 = z.clone()
    for _ in range(10):
        z = m.class_grpo_step(z, 64, 0.045)
    d_pass1 = (torch.softmax(z, -1)[:, 0] - torch.softmax(z0, -1)[:, 0]).mean().item()
    d_pass64 = (m.pass_at_k(torch.softmax(z, -1)[:, 0], 64) - m.pass_at_k(torch.softmax(z0, -1)[:, 0], 64)).mean().item()
    d_maj8 = (m.maj_at_k(torch.softmax(z, -1), 8) - m.maj_at_k(torch.softmax(z0, -1), 8)).mean().item()
    assert d_pass1 > 0.05 and d_maj8 > 0.05
    assert d_pass64 < d_pass1 / 10


# ---- 10. 평가 통계 보조 ----
def test_wilson_known_value():
    lo, hi = m.wilson(50, 100)
    assert (lo, hi) == pytest.approx((0.40383, 0.59617), abs=1e-4)


def test_exact_binomial_two_sided_known():
    assert m.exact_binom_two_sided(10, 0) == pytest.approx(2 / 1024)
    assert m.exact_binom_two_sided(5, 5) == 1.0


def test_paired_worst_case_is_at_least_best_case():
    pw, b, c = m.paired_worst_case_p(1093, 1164, 1319)
    assert b - c == 71
    assert pw > m.exact_binom_two_sided(71, 0)
    assert pw < 0.001
