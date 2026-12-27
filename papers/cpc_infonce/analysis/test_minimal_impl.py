"""minimal_impl.py 성질 시험. 실행: python -m pytest analysis/test_minimal_impl.py -q  (CPU, 수 초)
표본 추출은 쓰지 않는다. 하한 성질은 작은 이산 결합분포에서 모든 경우를 열거한 정확한 기댓값으로 확인한다."""
import math

import pytest
import torch
import torch.nn.functional as F

import minimal_impl as mi

torch.set_num_threads(1)
DT = mi.DT


def rand_joint(nC, nX, seed):
    """고정 시드로 만든 고정 표(기댓값 추정이 아니라 입력 데이터)."""
    g = torch.Generator().manual_seed(seed)
    return mi.make_joint(torch.rand(nC, nX, generator=g, dtype=DT) + 0.05)


def rand_critic(nC, nX, seed, scale=1.5):
    g = torch.Generator().manual_seed(seed)
    return scale * torch.randn(nC, nX, generator=g, dtype=DT)


# ---- (A) 정확한 기댓값 -------------------------------------------------------------------------


@pytest.mark.parametrize("nC,nX,N,seed", [(2, 3, 2, 0), (3, 3, 4, 1), (3, 4, 5, 2), (4, 2, 7, 3)])
def test_type_counting_equals_full_enumeration(nC, nX, N, seed):
    P = rand_joint(nC, nX, seed)
    Fc = rand_critic(nC, nX, seed + 10)
    a = mi.exact_infonce_loss(P, Fc, N).item()
    b = mi.exact_infonce_loss_types(P, Fc, N).item()
    assert abs(a - b) < 1e-12


def test_constant_critic_gives_log_N_and_zero_bound():
    """f가 상수면 후보가 구별되지 않아 L = log N, 하한 log N - L = 0."""
    P = rand_joint(3, 4, 5)
    for N in (2, 3, 5):
        L = mi.exact_infonce_loss(P, torch.zeros(3, 4, dtype=DT), N).item()
        assert abs(L - math.log(N)) < 1e-12


def test_independent_variables_have_zero_mi_and_bound():
    pc = torch.tensor([0.2, 0.5, 0.3], dtype=DT)
    px = torch.tensor([0.1, 0.6, 0.3], dtype=DT)
    P = pc[:, None] * px[None, :]
    assert abs(mi.mutual_information(P)) < 1e-12
    Fopt = mi.optimal_critic(P)
    assert Fopt.abs().max() < 1e-12
    for N in (2, 4):
        assert abs(mi.infonce_bound(P, Fopt, N)) < 1e-12


def test_posterior_of_positive_is_ratio_softmax_eq5():
    """식 (5): p(d=i | X, c) = [p(x_i|c)/p(x_i)] / sum_j [p(x_j|c)/p(x_j)]. 모든 (c, X, i) 열거."""
    for N, seed in [(2, 0), (3, 1), (4, 2)]:
        assert mi.posterior_positive_exact(rand_joint(3, 3, seed), N) < 1e-14


@pytest.mark.parametrize("seed", range(8))
def test_lower_bound_holds_for_any_critic_and_optimal_critic(seed):
    """I >= log N - L_N: 최적 비판자와 임의 비판자 모두, 또 log N - L_N <= log N (L_N >= 0)."""
    nC, nX = 3 + seed % 2, 3 + (seed // 2) % 2
    P = rand_joint(nC, nX, seed)
    I = mi.mutual_information(P)
    for N in (2, 3, 4):
        critics = [mi.optimal_critic(P)] + [rand_critic(nC, nX, 100 * seed + s) for s in range(3)]
        for Fc in critics:
            L = mi.exact_infonce_loss(P, Fc, N).item()
            assert L >= -1e-12
            assert math.log(N) - L <= I + 1e-12
            assert math.log(N) - L <= math.log(N) + 1e-12


def test_optimal_critic_minimizes_loss_for_every_N_and_is_independent_of_N():
    """식 (5) 다음 문장: 최적 f는 p(x|c)/p(x)에 비례하고 N과 무관. 같은 f*가 N = 2..5 모두에서 섭동보다 낫다."""
    P = rand_joint(3, 3, 7)
    Fopt = mi.optimal_critic(P)
    for N in (2, 3, 4, 5):
        Lopt = mi.exact_infonce_loss(P, Fopt, N).item()
        for s in range(10):
            pert = Fopt + 0.3 * rand_critic(3, 3, 1000 + s, scale=1.0)
            assert mi.exact_infonce_loss(P, pert, N).item() >= Lopt - 1e-12


def test_loss_invariant_to_per_context_shift_but_not_per_candidate_shift():
    """"비례 상수까지" 정의: F[c,x] + g(c)는 손실이 같다(분자·분모에서 소거). F[c,x] + h(x)는 다르다."""
    P = rand_joint(3, 3, 11)
    Fc = rand_critic(3, 3, 12)
    N = 3
    base = mi.exact_infonce_loss(P, Fc, N).item()
    g = torch.tensor([0.7, -1.3, 2.0], dtype=DT)[:, None]
    h = torch.tensor([0.5, -0.4, 1.1], dtype=DT)[None, :]
    assert abs(mi.exact_infonce_loss(P, Fc + g, N).item() - base) < 1e-12
    assert abs(mi.exact_infonce_loss(P, Fc + h, N).item() - base) > 1e-3


def test_optimal_bound_is_nondecreasing_in_N():
    """log N - L_N^opt는 N에 대해 줄지 않는다(논문 "N이 클수록 tighter")."""
    for seed in range(4):
        P = rand_joint(3, 3, seed)
        Fopt = mi.optimal_critic(P)
        vals = [mi.infonce_bound(P, Fopt, N, mi.exact_infonce_loss_types) for N in range(1, 12)]
        assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))
        assert vals[-1] <= mi.mutual_information(P) + 1e-12


def test_bound_converges_to_mi_from_below_for_large_N():
    """작은 알파벳에서는 N을 키우면 I에 붙는다(N = 128에서 격차 < 0.005 nat이지만 0은 아님)."""
    P = mi.noisy_channel_joint(3, 0.2)
    I = mi.mutual_information(P)
    Fopt = mi.optimal_critic(P)
    b = mi.infonce_bound(P, Fopt, 128, mi.exact_infonce_loss_types)
    assert 0 < I - b < 0.005


def test_bound_saturates_at_log_N_when_mi_exceeds_log_N():
    """x = c, K개 기호(I = log K). K가 N보다 훨씬 크면 하한은 log N에 붙고 I를 따라가지 못한다.
    닫힌 식(이항분포)이 열거와 같은 값임을 먼저 확인."""
    for K, N in [(4, 5), (3, 6), (5, 4)]:
        P = mi.noisy_channel_joint(K, 0.0)
        enum = mi.exact_infonce_loss(P, mi.optimal_critic(P), N).item()
        assert abs(enum - mi.deterministic_channel_loss(K, N)) < 1e-12
    K, N = 2 ** 20, 64
    I = math.log(K)
    bound = math.log(N) - mi.deterministic_channel_loss(K, N)
    assert I > 13.8
    assert math.log(N) - bound < 1e-3  # L ~ (N-1)/K
    assert bound < math.log(N)
    assert I - bound > 9.0  # 하한은 참 MI의 일부만 본다


def test_bound_below_mi_when_mi_below_log_N():
    """I < log N인 구간에서는 하한이 I 아래에서 I에 가까운 값을 가진다(N = 64, 노이즈 채널 K=4, eps=0.3)."""
    P = mi.noisy_channel_joint(4, 0.3)
    I = mi.mutual_information(P)
    assert I < math.log(64)
    b = mi.infonce_bound(P, mi.optimal_critic(P), 64, mi.exact_infonce_loss_types)
    assert I - 0.02 < b < I


def test_data_processing_coarsening_lowers_mi_and_bound():
    """z = g(x)로 합치면 I(g(x); c) <= I(x; c)이고, InfoNCE 하한도 I(g(x); c) 이하."""
    P = rand_joint(3, 4, 21)
    Q = mi.coarsen(P, [0, 0, 1, 1], 2)
    assert abs(Q.sum().item() - 1) < 1e-12
    IP, IQ = mi.mutual_information(P), mi.mutual_information(Q)
    assert IQ <= IP + 1e-12
    for N in (2, 4):
        assert mi.infonce_bound(Q, mi.optimal_critic(Q), N) <= IQ + 1e-12
        assert mi.infonce_bound(Q, mi.optimal_critic(Q), N) <= mi.infonce_bound(P, mi.optimal_critic(P), N) + 1e-12


# ---- 부록 유도 검산 ---------------------------------------------------------------------------


def test_appendix_eq7_equals_optimal_loss_exactly():
    """식 (6)→(7)은 등식: L_opt = E log(1 + p(x+)/p(x+|c) sum_neg p(x_j|c)/p(x_j))."""
    P = rand_joint(3, 3, 31)
    for N in (2, 3, 4):
        d = mi.appendix_chain(P, N)
        assert abs(d["L_opt"] - d["eq7"]) < 1e-12


def test_appendix_eq8_is_an_upper_bound_by_jensen_not_a_lower_bound():
    """식 (7)→(8)의 "≈"는 음성 합을 기댓값 N-1로 바꾼다. log가 오목이므로 L_opt <= (식 9의 값)이고
    등호가 아니다. 즉 (8)의 근사는 L_opt를 위에서 누르는 방향이라 (10)으로 가는 부등식의 근거가 되지 못한다."""
    P = mi.noisy_channel_joint(4, 0.3)
    for N in (2, 3, 5):
        d = mi.appendix_chain(P, N)
        assert d["L_opt"] < d["eq9"] - 1e-3
        # 올바른 결론은 log N - I <= L_opt (식 11의 결론)이며 이 값은 열거로 확인된다.
        assert d["eq10_log_N_minus_I"] <= d["L_opt"] + 1e-12


def test_appendix_eq10_step_fails_pointwise():
    """식 (9)→(10): log(1 + (N-1)a) >= log(N a)는 a = p(x)/p(x|c) <= 1에서만 성립. 질량 일부가 a > 1이라 점별로 깨진다."""
    P = mi.noisy_channel_joint(4, 0.3)
    d = mi.appendix_chain(P, 3)
    assert d["pointwise_violation_mass"] > 0.1
    # 질량 30%(x != c 칸, 비율 r < 1)에서 위반. 기댓값으로는 (9) >= (10)이 이 토이에서 성립한다.
    assert d["eq9"] >= d["eq10_log_N_minus_I"]


def test_appendix_eq15_sign_error_in_printed_version():
    """식 (14) = A - E log sum_neg e^F 는 (15)에서 + log(N-1)이 아니라 - log(N-1)로 써야 맞다.
    또 (14)는 -L_N 이상이다(식 (13)→(14): 양성 항을 떼면 log가 줄어든다)."""
    P = rand_joint(3, 3, 41)
    Fc = rand_critic(3, 3, 42)
    N = 4
    p = mi.mine_pieces(P, Fc, N)
    assert abs(p["eq14"] - p["eq15_corrected"]) < 1e-12
    assert abs(p["eq15_as_printed"] - p["eq14"] - 2 * math.log(N - 1)) < 1e-12
    assert p["eq14"] >= -mi.exact_infonce_loss(P, Fc, N).item() - 1e-12


# ---- (B) CPC 모듈 -----------------------------------------------------------------------------


def toy_inputs(B=3, T=7, dz=5, dc=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(B, T, dz, generator=g, dtype=DT)
    c = torch.randn(B, T, dc, generator=g, dtype=DT)
    return z, c


@pytest.mark.parametrize("negatives", ["batch", "all"])
def test_module_matches_literal_loop_implementation(negatives):
    z, c = toy_inputs()
    m = mi.LogBilinearCPC(5, 4, steps=3, init_scale=0.3)
    _, losses, _ = m(z, c, negatives)
    for k in (1, 2, 3):
        ref = mi.naive_infonce_step(z, c, m.W[k - 1], k, negatives)
        assert abs(losses[k].item() - ref.item()) < 1e-12


def test_initial_loss_is_log_N_for_small_weights():
    z, c = toy_inputs(B=4, T=9)
    m = mi.LogBilinearCPC(5, 4, steps=2, init_scale=1e-3)
    _, losses, accs = m(z, c, "batch")
    for k in (1, 2):
        assert abs(losses[k].item() - math.log(4)) < 1e-2
        assert 0.0 <= accs[k].item() <= 1.0
    _, losses_all, _ = m(z, c, "all")
    assert abs(losses_all[1].item() - math.log(4 * (9 - 1))) < 1e-2


def test_gradient_wrt_scores_is_softmax_minus_onehot():
    """autograd 한 번(가중치 갱신 없음): dL/ds_ij = (softmax_ij - [j = pos_i]) / n."""
    g = torch.Generator().manual_seed(3)
    s = torch.randn(6, 5, generator=g, dtype=DT, requires_grad=True)
    pos = torch.tensor([0, 2, 4, 1, 3, 0])
    mi.infonce_from_scores(s, pos).backward()
    onehot = F.one_hot(pos, 5).to(DT)
    assert torch.allclose(s.grad, (torch.softmax(s.detach(), 1) - onehot) / 6, atol=1e-14)


def test_weight_gradient_matches_closed_form():
    """steps=1, batch 후보: dL/dW = (1/n) sum_{b,t} sum_j (p_j - [j=b]) z_{j,t+1} c_{b,t}^T."""
    z, c = toy_inputs(B=3, T=5, seed=5)
    m = mi.LogBilinearCPC(5, 4, steps=1, init_scale=0.3)
    loss, _, _ = m(z, c, "batch")
    (gW,) = torch.autograd.grad(loss, m.W)
    s, pos = m.scores(z, c, 1, "batch")  # (B, T-1, B)
    with torch.no_grad():
        p = torch.softmax(s, -1)
        coef = p - F.one_hot(pos, 3).to(DT)  # (B, T-1, B)
        n = 3 * 4
        ref = torch.einsum("btj,jtd,bte->de", coef, z[:, 1:], c[:, :4]) / n
    assert torch.allclose(gW[0], ref, atol=1e-12)


def test_bridge_to_simclr_clip_form_with_identity_W_and_normalization():
    """식 (3)에서 W = I/τ이고 z, c를 L2 정규화하면 코사인/τ 교차 엔트로피(SimCLR 한 방향, CLIP 한 방향)와 같다."""
    g = torch.Generator().manual_seed(9)
    a = torch.randn(6, 8, generator=g, dtype=DT)
    b = torch.randn(6, 8, generator=g, dtype=DT)
    tau = 0.1
    z = F.normalize(b, dim=-1)[:, None, :].repeat(1, 2, 1)  # (B, T=2, d): 목표 z_{b, t+1}
    c = F.normalize(a, dim=-1)[:, None, :].repeat(1, 2, 1)
    m = mi.LogBilinearCPC(8, 8, steps=1)
    with torch.no_grad():
        m.W[0] = torch.eye(8, dtype=DT) / tau
    _, losses, _ = m(z, c, "batch")
    assert abs(losses[1].item() - mi.infonce_from_embeddings(a, b, tau).item()) < 1e-12
