"""Gated DeltaNet 최소 구현의 성질 시험. 학습 없음, 무작위 초기화, float64, CPU, 시드 고정.

실행: python3 -m pytest analysis/test_minimal_impl.py -q
"""
import itertools
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimal_impl import (  # noqa: E402
    GatedDeltaNetLayer, chunk_delta_rule, chunk_flops, chunk_gated_delta, delta_rule_recurrent,
    extended_wy_u, gated_delta_recurrent, gated_linear_attention_parallel,
    gated_linear_attention_recurrent, householder_product, kv_cache_elems_per_token,
    layer_param_count, recurrent_flops_per_token, state_elems, transition_matrix, wy_vectors,
)

DT = torch.float64


def make(B=2, H=2, T=37, dk=8, dv=12, seed=0, alpha=(0.5, 1.0), beta=(0.0, 1.0), unit_keys=True):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=DT)
    q, k, v = r(B, H, T, dk), r(B, H, T, dk), r(B, H, T, dv)
    q = F.normalize(q, dim=-1)
    if unit_keys:
        k = F.normalize(k, dim=-1)
    al = alpha[0] + (alpha[1] - alpha[0]) * torch.rand(B, H, T, generator=g, dtype=DT)
    be = beta[0] + (beta[1] - beta[0]) * torch.rand(B, H, T, generator=g, dtype=DT)
    return q, k, v, al, be


# ---------------------------------------------------------------------------
# 1. 순환형 = 청크형
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("T,C", list(itertools.product([1, 5, 16, 37, 64, 100], [1, 3, 8, 16, 64])))
def test_recurrent_equals_chunk(T, C):
    q, k, v, al, be = make(T=T, seed=T * 10 + C)
    o1, S1 = gated_delta_recurrent(q, k, v, al, be)
    o2, S2 = chunk_gated_delta(q, k, v, al, be, C)
    assert torch.allclose(o1, o2, atol=1e-10) and torch.allclose(S1, S2, atol=1e-10)


@pytest.mark.parametrize("dk,dv", [(4, 4), (8, 16), (16, 8), (64, 64)])
def test_recurrent_equals_chunk_dims(dk, dv):
    q, k, v, al, be = make(T=50, dk=dk, dv=dv, seed=dk + dv)
    o1, _ = gated_delta_recurrent(q, k, v, al, be)
    o2, _ = chunk_gated_delta(q, k, v, al, be, 16)
    assert torch.allclose(o1, o2, atol=1e-10)


def test_equivalence_does_not_need_unit_keys_or_beta_below_one():
    """등가성은 대수적 항등식이라 L2 정규화나 beta in [0,1]이 필요하지 않다 (안정성에만 필요)."""
    q, k, v, al, be = make(T=40, unit_keys=False, beta=(0.0, 2.0), seed=3)
    k = k * 0.7
    o1, _ = gated_delta_recurrent(q, k, v, al, be)
    o2, _ = chunk_gated_delta(q, k, v, al, be, 8)
    assert torch.allclose(o1, o2, atol=1e-9 * (1 + o1.abs().max().item()))


def test_chunk_boundary_state_passing():
    """앞 구간의 마지막 상태를 뒤 구간의 초기 상태로 넘기면 전체와 같다 (청크형, 순환형 모두)."""
    q, k, v, al, be = make(T=48, seed=5)
    o, S = chunk_gated_delta(q, k, v, al, be, 16)
    o_a, S_a = chunk_gated_delta(q[:, :, :20], k[:, :, :20], v[:, :, :20], al[:, :, :20], be[:, :, :20], 16)
    o_b, S_b = chunk_gated_delta(q[:, :, 20:], k[:, :, 20:], v[:, :, 20:], al[:, :, 20:], be[:, :, 20:], 16, S0=S_a)
    assert torch.allclose(torch.cat([o_a, o_b], 2), o, atol=1e-11) and torch.allclose(S_b, S, atol=1e-11)
    o_r, S_r = gated_delta_recurrent(q[:, :, 20:], k[:, :, 20:], v[:, :, 20:], al[:, :, 20:], be[:, :, 20:], S0=S_a)
    assert torch.allclose(o_r, o_b, atol=1e-11)


def test_nonzero_initial_state():
    q, k, v, al, be = make(T=30, seed=6)
    S0 = torch.randn(2, 2, 12, 8, dtype=DT)
    o1, S1 = gated_delta_recurrent(q, k, v, al, be, S0=S0)
    o2, S2 = chunk_gated_delta(q, k, v, al, be, 7, S0=S0)
    assert torch.allclose(o1, o2, atol=1e-10) and torch.allclose(S1, S2, atol=1e-10)


def test_printed_formula_without_gamma_is_wrong_when_alpha_below_one():
    """3.3절에 인쇄된 O = ... + (Q K^T * M)(U - W S^T)는 청크 안 항에서 Gamma가 빠졌다.
    alpha < 1이면 순환형과 크게 다르고 alpha = 1이면 같다."""
    q, k, v, al, be = make(T=32, seed=7)
    o, _ = gated_delta_recurrent(q, k, v, al, be)
    o_print, _ = chunk_gated_delta(q, k, v, al, be, 8, paper_as_printed=True)
    assert (o - o_print).abs().max() > 1e-2
    ones = torch.ones_like(al)
    o1, _ = gated_delta_recurrent(q, k, v, ones, be)
    o1p, _ = chunk_gated_delta(q, k, v, ones, be, 8, paper_as_printed=True)
    assert torch.allclose(o1, o1p, atol=1e-11)


# ---------------------------------------------------------------------------
# 2. alpha = 1 이면 DeltaNet
# ---------------------------------------------------------------------------
def test_alpha_one_is_deltanet():
    q, k, v, al, be = make(T=45, seed=8)
    ones = torch.ones_like(al)
    og, Sg = gated_delta_recurrent(q, k, v, ones, be)
    od, Sd = delta_rule_recurrent(q, k, v, be)  # 경사 꼴로 따로 구현
    oc, Sc = chunk_delta_rule(q, k, v, be, 8)  # 식 (6)-(9)
    ogc, _ = chunk_gated_delta(q, k, v, ones, be, 8)
    for o in (od, oc, ogc):
        assert torch.allclose(og, o, atol=1e-11)
    assert torch.allclose(Sg, Sd, atol=1e-11) and torch.allclose(Sg, Sc, atol=1e-11)


def test_delta_rule_is_one_sgd_step_on_online_regression_loss():
    """식 St+1 = St - beta grad L(St), L = 1/2 ||S k - v||^2 (3.1절). autograd로 기울기를 한 번 계산(가중치 갱신 아님)."""
    g = torch.Generator().manual_seed(1)
    S = torch.randn(5, 4, generator=g, dtype=DT, requires_grad=True)
    k, v = torch.randn(4, generator=g, dtype=DT), torch.randn(5, generator=g, dtype=DT)
    beta = 0.37
    L = 0.5 * ((S @ k - v) ** 2).sum()
    (grad,) = torch.autograd.grad(L, S)
    assert torch.allclose(grad, torch.outer(S @ k - v, k).detach(), atol=1e-12)
    S1 = S.detach() - beta * grad
    ref, _ = delta_rule_recurrent(torch.zeros(1, 1, 1, 4, dtype=DT), k.view(1, 1, 1, 4), v.view(1, 1, 1, 5),
                                  torch.tensor([[[beta]]], dtype=DT), S0=S.detach().view(1, 1, 5, 4))
    _, S_rec = gated_delta_recurrent(torch.zeros(1, 1, 1, 4, dtype=DT), k.view(1, 1, 1, 4), v.view(1, 1, 1, 5),
                                     torch.tensor([[[1.0]]], dtype=DT), torch.tensor([[[beta]]], dtype=DT),
                                     S0=S.detach().view(1, 1, 5, 4))
    assert torch.allclose(S_rec[0, 0], S1, atol=1e-12)


def test_gated_delta_rule_is_decay_then_sgd_and_stationary_point_of_table1_objective():
    """표 1: Gated DeltaNet의 목적 ||S - a S_prev||_F^2 - 2<S k, beta (v - a S_prev k)>의 정류점이 식 (10)의 S_t."""
    g = torch.Generator().manual_seed(2)
    Sp = torch.randn(5, 4, generator=g, dtype=DT)
    k, v = F.normalize(torch.randn(4, generator=g, dtype=DT), dim=0), torch.randn(5, generator=g, dtype=DT)
    a, b = 0.8, 0.45
    _, St = gated_delta_recurrent(torch.zeros(1, 1, 1, 4, dtype=DT), k.view(1, 1, 1, 4), v.view(1, 1, 1, 5),
                                  torch.tensor([[[a]]], dtype=DT), torch.tensor([[[b]]], dtype=DT),
                                  S0=Sp.view(1, 1, 5, 4))
    S = St[0, 0].clone().requires_grad_(True)
    obj = ((S - a * Sp) ** 2).sum() - 2 * ((S @ k) * (b * (v - a * Sp @ k))).sum()
    (grad,) = torch.autograd.grad(obj, S)
    assert grad.abs().max() < 1e-12
    # 감쇠한 상태 a*S_prev에서 한 번의 경사 스텝
    Sd = a * Sp
    assert torch.allclose(St[0, 0], Sd - b * torch.outer(Sd @ k - v, k), atol=1e-12)


# ---------------------------------------------------------------------------
# 3. beta = 0 이면 상태가 alpha배로만 줄어든다
# ---------------------------------------------------------------------------
def test_beta_zero_only_decays_state():
    q, k, v, al, be = make(T=20, seed=9)
    S0 = torch.randn(2, 2, 12, 8, dtype=DT)
    zero = torch.zeros_like(be)
    o, S, states = gated_delta_recurrent(q, k, v, al, zero, S0=S0, return_states=True)
    gamma = torch.cumprod(al, dim=-1)
    assert torch.allclose(states, gamma[..., None, None] * S0[:, :, None], atol=1e-12)
    o_c, S_c = chunk_gated_delta(q, k, v, al, zero, 6, S0=S0)
    assert torch.allclose(o, o_c, atol=1e-11) and torch.allclose(S, S_c, atol=1e-11)


def test_beta_zero_alpha_one_state_frozen():
    q, k, v, al, be = make(T=10, seed=10)
    S0 = torch.randn(2, 2, 12, 8, dtype=DT)
    _, S = gated_delta_recurrent(q, k, v, torch.ones_like(al), torch.zeros_like(be), S0=S0)
    assert torch.equal(S, S0)


# ---------------------------------------------------------------------------
# 4. delta 항을 빼면 Mamba2 꼴 게이트 선형 attention
# ---------------------------------------------------------------------------
def test_orthonormal_keys_remove_the_delta_term():
    """키가 서로 직교이고 S0 = 0이면 S_{t-1} k_t = 0이라 delta 항이 사라지고 S_t = alpha S_{t-1} + beta v k^T (Mamba2 꼴)."""
    B, H, T, dk, dv = 1, 2, 8, 8, 5
    g = torch.Generator().manual_seed(11)
    Qm, _ = torch.linalg.qr(torch.randn(dk, dk, generator=g, dtype=DT))
    k = Qm[:T].expand(B, H, T, dk).contiguous()
    q = F.normalize(torch.randn(B, H, T, dk, generator=g, dtype=DT), dim=-1)
    v = torch.randn(B, H, T, dv, generator=g, dtype=DT)
    al = 0.5 + 0.5 * torch.rand(B, H, T, generator=g, dtype=DT)
    be = torch.rand(B, H, T, generator=g, dtype=DT)
    o1, S1 = gated_delta_recurrent(q, k, v, al, be)
    o2, S2 = gated_linear_attention_recurrent(q, k, be[..., None] * v, al)
    assert torch.allclose(o1, o2, atol=1e-12) and torch.allclose(S1, S2, atol=1e-12)
    # Mamba2의 병렬(2차) 형태 O = ((Q K^T) * Gamma) V와도 같다
    o3 = gated_linear_attention_parallel(q, k, be[..., None] * v, al)
    assert torch.allclose(o1, o3, atol=1e-12)


def test_nonorthogonal_keys_differ_from_mamba2_form():
    q, k, v, al, be = make(T=20, dk=4, seed=12)
    o1, _ = gated_delta_recurrent(q, k, v, al, be)
    o2, _ = gated_linear_attention_recurrent(q, k, be[..., None] * v, al)
    assert (o1 - o2).abs().max() > 1e-2


def test_mamba2_recurrent_equals_parallel_form():
    q, k, v, al, _ = make(T=33, seed=13)
    o1, _ = gated_linear_attention_recurrent(q, k, v, al)
    o2 = gated_linear_attention_parallel(q, k, v, al)
    assert torch.allclose(o1, o2, atol=1e-11)


# ---------------------------------------------------------------------------
# 5. 전이 행렬, 고유값 범위, 안정성
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("alpha,beta", [(0.9, 0.0), (0.9, 0.3), (0.5, 1.0), (1.0, 0.7), (0.3, 0.99)])
def test_transition_spectrum_unit_key_beta_in_01(alpha, beta):
    """||k|| = 1이면 A = alpha (I - beta k k^T)의 고유값은 alpha (d-1개)와 alpha (1 - beta) (1개)."""
    g = torch.Generator().manual_seed(14)
    k = F.normalize(torch.randn(16, generator=g, dtype=DT), dim=0)
    ev = torch.linalg.eigvalsh(transition_matrix(k, alpha, beta)).sort().values
    expect = torch.tensor([alpha * (1 - beta)] + [alpha] * 15, dtype=DT).sort().values
    assert torch.allclose(ev, expect, atol=1e-12)
    assert ev.min() >= -1e-12 and ev.max() <= alpha + 1e-12  # beta in [0, 1] -> [0, alpha]
    assert torch.linalg.matrix_norm(transition_matrix(k, alpha, beta), 2) <= alpha + 1e-12


def test_beta_up_to_two_gives_negative_eigenvalue_within_alpha():
    """각주 2: beta in (0, 2)로 넓히면 음의 고유값 alpha (1 - beta) in (-alpha, 0)이 생기고 ||A|| <= alpha는 유지."""
    g = torch.Generator().manual_seed(15)
    k = F.normalize(torch.randn(8, generator=g, dtype=DT), dim=0)
    for beta in (1.2, 1.6, 1.99):
        A = transition_matrix(k, 0.9, beta)
        ev = torch.linalg.eigvalsh(A)
        assert ev.min() < 0 and ev.min() > -0.9
        assert torch.linalg.matrix_norm(A, 2) <= 0.9 + 1e-12
    # beta = 2는 Householder 반사 (alpha 배): 고유값 -alpha
    ev = torch.linalg.eigvalsh(transition_matrix(k, 0.9, 2.0))
    assert abs(ev.min() + 0.9) < 1e-12


def test_unnormalized_key_can_break_stability():
    """L2 정규화가 필요한 이유: ||k||^2 = n이면 고유값 alpha (1 - beta n)이고 |.|가 1을 넘을 수 있다."""
    k = torch.zeros(6, dtype=DT)
    k[0] = 5 ** 0.5
    A = transition_matrix(k, 0.9, 0.9)
    assert abs(torch.linalg.eigvalsh(A)).max() == pytest.approx(0.9 * abs(1 - 0.9 * 5), rel=1e-12)
    assert abs(torch.linalg.eigvalsh(A)).max() > 1.0
    # 같은 beta, alpha에서 정규화하면 안정
    assert torch.linalg.matrix_norm(transition_matrix(k / k.norm(), 0.9, 0.9), 2) <= 0.9 + 1e-12


def test_product_of_transitions_is_contractive():
    """||A_T ... A_1|| <= prod alpha_t (beta in [0,1], ||k|| = 1)."""
    g = torch.Generator().manual_seed(16)
    P = torch.eye(8, dtype=DT)
    bound = 1.0
    for _ in range(60):
        a, b = 0.6 + 0.4 * torch.rand(1, generator=g).item(), torch.rand(1, generator=g).item()
        k = F.normalize(torch.randn(8, generator=g, dtype=DT), dim=0)
        P = transition_matrix(k, a, b) @ P
        bound *= a
        assert torch.linalg.matrix_norm(P, 2) <= bound + 1e-12


def test_state_norm_stays_bounded():
    """||S_t||_F <= alpha ||S_{t-1}||_F + beta ||v|| (||k|| = 1, beta <= 1) -> 모든 t에서 ||S_t||_F <= max ||v|| / (1 - max alpha)."""
    q, k, v, al, be = make(T=300, H=1, B=1, alpha=(0.8, 0.98), seed=17)
    _, _, states = gated_delta_recurrent(q, k, v, al, be, return_states=True)
    norms = states[0, 0].flatten(1).norm(dim=-1)
    vmax = v.norm(dim=-1).max()
    assert norms.max() <= vmax / (1 - 0.98) + 1e-9
    prev = torch.cat([torch.zeros(1, dtype=DT), norms[:-1]])
    assert (norms <= al[0, 0] * prev + be[0, 0] * v[0, 0].norm(dim=-1) + 1e-12).all()


def test_beta_one_overwrites_value_exactly_and_linear_attention_cannot():
    """beta = 1, ||k|| = 1이면 alpha와 무관하게 S_t k_t = v_t (정확한 덮어쓰기).
    같은 키에 v1, v2를 차례로 쓰면 delta 규칙은 v2, 선형 attention은 v1 + v2를 읽는다."""
    g = torch.Generator().manual_seed(18)
    k = F.normalize(torch.randn(1, 1, 1, 8, generator=g, dtype=DT), dim=-1)
    v1, v2 = torch.randn(1, 1, 1, 5, generator=g, dtype=DT), torch.randn(1, 1, 1, 5, generator=g, dtype=DT)
    kk, vv = torch.cat([k, k], 2), torch.cat([v1, v2], 2)
    one = torch.ones(1, 1, 2, dtype=DT)
    for a in (1.0, 0.7, 0.2):
        _, S = gated_delta_recurrent(kk, kk, vv, a * one, one)
        assert torch.allclose(S[0, 0] @ k[0, 0, 0], v2[0, 0, 0], atol=1e-12)
    _, S_lin = gated_linear_attention_recurrent(kk, kk, vv, one)
    assert torch.allclose(S_lin[0, 0] @ k[0, 0, 0], (v1 + v2)[0, 0, 0], atol=1e-12)
    # beta < 1이면 S_t k_t = alpha (1 - beta) S_{t-1} k_t + beta v_t
    a, b = 0.7, 0.4
    _, S1 = gated_delta_recurrent(kk[:, :, :1], kk[:, :, :1], vv[:, :, :1], a * one[:, :, :1], b * one[:, :, :1])
    _, S2 = gated_delta_recurrent(kk, kk, vv, a * one, b * one)
    assert torch.allclose(S2[0, 0] @ k[0, 0, 0], a * (1 - b) * (S1[0, 0] @ k[0, 0, 0]) + b * v2[0, 0, 0], atol=1e-12)


def test_orthonormal_keys_give_exact_recall_with_beta_one_alpha_one():
    """alpha = beta = 1이고 키가 정규직교이면 d_k개의 (k, v)를 정확히 저장한다."""
    dk, dv = 8, 6
    g = torch.Generator().manual_seed(19)
    Qm, _ = torch.linalg.qr(torch.randn(dk, dk, generator=g, dtype=DT))
    V = torch.randn(dk, dv, generator=g, dtype=DT)
    one = torch.ones(1, 1, dk, dtype=DT)
    _, S = gated_delta_recurrent(Qm[None, None], Qm[None, None], V[None, None], one, one)
    assert torch.allclose(S[0, 0] @ Qm.T, V.T, atol=1e-12)


# ---------------------------------------------------------------------------
# 6. WY 표현, UT 변환
# ---------------------------------------------------------------------------
def test_wy_representation_equals_householder_product():
    """식 (4): P^r = I - sum w^i k^i^T = prod (I - beta k k^T)."""
    g = torch.Generator().manual_seed(20)
    K = F.normalize(torch.randn(9, 8, generator=g, dtype=DT), dim=-1)
    beta = torch.rand(9, generator=g, dtype=DT)
    W = wy_vectors(K, beta)
    for r in range(1, 10):
        P = householder_product(K[:r], beta[:r])
        assert torch.allclose(P, torch.eye(8, dtype=DT) - W[:r].T @ K[:r], atol=1e-12)


def test_ut_transform_matches_recursion():
    """식 (6)-(7): W = T K, T = (I + strictLower(diag(beta) K K^T))^{-1} diag(beta)는 식 (4)의 재귀와 같다."""
    g = torch.Generator().manual_seed(21)
    K = F.normalize(torch.randn(10, 8, generator=g, dtype=DT), dim=-1)
    beta = torch.rand(10, generator=g, dtype=DT)
    A = torch.tril(beta[:, None] * (K @ K.T), -1)
    T = torch.linalg.inv(torch.eye(10, dtype=DT) + A) @ torch.diag(beta)
    assert torch.allclose(T @ K, wy_vectors(K, beta), atol=1e-12)


def test_extended_wy_state_formula():
    """부록 A: S_t = sum_{i<=t} (gamma_t / gamma_i) u_i k_i^T (첫 청크, S0 = 0)."""
    g = torch.Generator().manual_seed(22)
    T = 12
    K = F.normalize(torch.randn(T, 6, generator=g, dtype=DT), dim=-1)
    V = torch.randn(T, 5, generator=g, dtype=DT)
    al, be = 0.6 + 0.4 * torch.rand(T, generator=g, dtype=DT), torch.rand(T, generator=g, dtype=DT)
    U, gamma = extended_wy_u(K, V, al, be)
    _, S, states = gated_delta_recurrent(K[None, None], K[None, None], V[None, None], al[None, None], be[None, None],
                                         return_states=True)
    for t in range(T):
        St = sum((gamma[t] / gamma[i]) * torch.outer(U[i], K[i]) for i in range(t + 1))
        assert torch.allclose(states[0, 0, t], St, atol=1e-12)


# ---------------------------------------------------------------------------
# 7. 블록
# ---------------------------------------------------------------------------
def make_layer(seed=0, **kw):
    torch.manual_seed(seed)
    return GatedDeltaNetLayer(**kw).double()


@pytest.mark.parametrize("chunk", [1, 5, 16, 64])
def test_layer_chunk_equals_recurrent(chunk):
    m = make_layer(chunk_size=chunk)
    x = torch.randn(2, 53, 64, dtype=DT)
    y1, s1 = m(x, mode="chunk")
    y2, s2 = m(x, mode="recurrent")
    assert torch.allclose(y1, y2, atol=1e-10) and torch.allclose(s1["S"], s2["S"], atol=1e-10)


def test_layer_incremental_decoding_equals_full_forward():
    """한 토큰씩 (상태 + 합성곱 캐시 전달)과 통째 순전파가 같다."""
    m = make_layer(seed=1)
    x = torch.randn(2, 30, 64, dtype=DT)
    full, _ = m(x, mode="chunk")
    state, ys = None, []
    for t in range(30):
        y, state = m(x[:, t:t + 1], state=state, mode="recurrent")
        ys.append(y)
    assert torch.allclose(torch.cat(ys, 1), full, atol=1e-10)
    # 앞 20토큰 청크 + 나머지 10토큰 청크
    y_a, st = m(x[:, :20], mode="chunk")
    y_b, _ = m(x[:, 20:], state=st, mode="chunk")
    assert torch.allclose(torch.cat([y_a, y_b], 1), full, atol=1e-10)


def test_layer_is_causal():
    m = make_layer(seed=2)
    x = torch.randn(1, 40, 64, dtype=DT)
    y, _ = m(x)
    x2 = x.clone()
    x2[:, 25:] = torch.randn(1, 15, 64, dtype=DT)
    y2, _ = m(x2)
    assert torch.allclose(y[:, :25], y2[:, :25], atol=1e-12) and not torch.allclose(y[:, 26:], y2[:, 26:])


def test_layer_gate_ranges():
    m = make_layer(seed=3)
    x = 3 * torch.randn(2, 64, 64, dtype=DT)
    alpha, beta = m.gates(x)
    assert alpha.min() > 0 and alpha.max() < 1 and beta.min() > 0 and beta.max() < 1
    # alpha는 데이터 의존(입력이 다르면 값이 다름)
    assert alpha.std() > 0


def test_layer_param_count_closed_form():
    for hidden, H, dk, dv in [(64, 4, 16, 32), (96, 3, 24, 48), (32, 2, 8, 8)]:
        m = GatedDeltaNetLayer(hidden, H, dk, dv)
        assert sum(p.numel() for p in m.parameters()) == layer_param_count(hidden, H, dk, dv)


# ---------------------------------------------------------------------------
# 8. 메모리, FLOPs 산술
# ---------------------------------------------------------------------------
def test_state_does_not_grow_with_context_and_equals_closed_form():
    m = make_layer(seed=4)
    x = torch.randn(1, 200, 64, dtype=DT)
    _, st = m(x)
    n = st["S"].numel() + st["cq"].numel() + st["ck"].numel() + st["cv"].numel()
    assert n == state_elems(m.H, m.dk, m.dv, m.conv_size)
    _, st2 = m(x[:, :20])
    assert sum(t.numel() for t in st2.values()) == n


def test_state_vs_kv_break_even_for_official_configs():
    """공식 저장소 config(정적으로 읽은 값)로 상태 원소 수가 KV 캐시와 같아지는 문맥 길이.
    GatedDeltaNet(hidden_size=n_embd)의 기본값: 9헤드, expand_k 0.75, expand_v 1.5."""
    def info(n_embd):
        kd, vd = int(n_embd * 0.75), int(n_embd * 1.5)
        H = 9
        return H, kd // H, vd // H
    H, dk, dv = info(1536)  # 0.4B
    assert (H, dk, dv) == (9, 128, 256)
    S = H * dk * dv
    assert S == 294_912
    assert S / kv_cache_elems_per_token(12, 128) == pytest.approx(96.0)  # 0.4B: n_head 12 x 128
    H, dk, dv = info(2400)  # 1.3B
    assert (H, dk, dv) == (9, 200, 400)  # 논문 본문의 헤드 차원 128이 아님
    assert H * dk * dv / kv_cache_elems_per_token(16, 150) == pytest.approx(150.0)  # 2 x 2400 = 4800/토큰


def test_flops_ordering_and_chunk_scaling():
    dk, dv = 128, 256
    f = {k: recurrent_flops_per_token(dk, dv, k) for k in ("gated_linear", "delta", "gated_delta")}
    assert f["gated_linear"] < f["delta"] < f["gated_delta"]
    assert f["delta"] - f["gated_linear"] == dk * dv + dv  # S k 읽기(2) - 곱 하나 합침...: 6 vs 5
    # 청크 FLOPs/토큰은 C에 대해 증가(C^2 항). 길이 T에는 (T/C) 청크라 선형
    per_tok = [chunk_flops(C, dk, dv) / C for C in (16, 32, 64, 128)]
    assert all(a < b for a, b in zip(per_tok, per_tok[1:]))


def test_dimension_budget_blocks():
    """청크 알고리즘 FLOPs/토큰이 순환형 7 dk dv보다 큰 C 이상이 존재(행렬곱 이득은 FLOPs가 아니라 처리량에서)."""
    dk, dv = 128, 256
    assert chunk_flops(64, dk, dv) / 64 > recurrent_flops_per_token(dk, dv, "gated_delta")


# ---------------------------------------------------------------------------
# 11. 순환형과 청크형의 autograd 기울기 (05 A1). 가중치 갱신 없음, 입력에 대한 기울기만 본다.
# ---------------------------------------------------------------------------
def _grads(fn, q, k, v, al, be, S0, wo, wS):
    leaves = [x.clone().requires_grad_(True) for x in (q, k, v, al, be, S0)]
    o, S = fn(*leaves[:5], S0=leaves[5])
    loss = (o * wo).sum() + (S * wS).sum()
    loss.backward()
    return [x.grad for x in leaves]


@pytest.mark.parametrize("T,C", [(1, 1), (5, 3), (16, 16), (37, 8), (64, 64), (100, 16), (100, 7)])
def test_autograd_gradients_recurrent_equals_chunk(T, C):
    """q, k, v, alpha, beta, S0에 대한 기울기가 순환형과 청크형에서 같다 (float64)."""
    q, k, v, al, be = make(T=T, seed=T * 10 + C)
    g = torch.Generator().manual_seed(T + C)
    S0 = 0.3 * torch.randn(2, 2, 12, 8, generator=g, dtype=DT)
    wo = torch.randn(2, 2, T, 12, generator=g, dtype=DT)
    wS = torch.randn(2, 2, 12, 8, generator=g, dtype=DT)
    g1 = _grads(gated_delta_recurrent, q, k, v, al, be, S0, wo, wS)
    g2 = _grads(lambda *a, S0: chunk_gated_delta(*a, C, S0=S0), q, k, v, al, be, S0, wo, wS)
    for name, a, b in zip("q k v alpha beta S0".split(), g1, g2):
        err = (a - b).abs().max().item() / max(a.abs().max().item(), 1e-300)
        assert err < 1e-10, (name, err)


def test_autograd_gradients_without_unit_keys_and_beta_up_to_two():
    q, k, v, al, be = make(T=40, unit_keys=False, beta=(0.0, 2.0), seed=11)
    k = k * 0.7
    g = torch.Generator().manual_seed(1)
    S0 = torch.zeros(2, 2, 12, 8, dtype=DT)
    wo = torch.randn(2, 2, 40, 12, generator=g, dtype=DT)
    wS = torch.randn(2, 2, 12, 8, generator=g, dtype=DT)
    g1 = _grads(gated_delta_recurrent, q, k, v, al, be, S0, wo, wS)
    g2 = _grads(lambda *a, S0: chunk_gated_delta(*a, 8, S0=S0), q, k, v, al, be, S0, wo, wS)
    for a, b in zip(g1, g2):
        assert (a - b).abs().max().item() < 1e-8 * (1 + a.abs().max().item())


def test_printed_chunk_formula_without_gamma_also_has_wrong_gradient():
    """3.3절 인쇄본(Gamma 누락)은 순전파뿐 아니라 기울기도 틀린다 (alpha < 1)."""
    q, k, v, al, be = make(T=32, alpha=(0.5, 0.9), seed=12)
    S0 = torch.zeros(2, 2, 12, 8, dtype=DT)
    g = torch.Generator().manual_seed(2)
    wo = torch.randn(2, 2, 32, 12, generator=g, dtype=DT)
    wS = torch.zeros(2, 2, 12, 8, dtype=DT)
    g1 = _grads(gated_delta_recurrent, q, k, v, al, be, S0, wo, wS)
    g2 = _grads(lambda *a, S0: chunk_gated_delta(*a, 8, S0=S0, paper_as_printed=True), q, k, v, al, be, S0, wo, wS)
    assert max((a - b).abs().max().item() for a, b in zip(g1, g2)) > 1e-2


# ---------------------------------------------------------------------------
# 12. 하이브리드 모델 config 산술 (05 A2). config_table.CONFIGS는 HF config.json에서 읽은 값.
# ---------------------------------------------------------------------------
def test_config_table_matches_state_elems_and_downloaded_configs():
    from config_table import CONFIGS, LENGTHS, results, verify
    res = {r["model"]: r for r in results()}
    for name, c in CONFIGS.items():
        r = res[name]
        assert r["n_linear"] + r["n_full"] == c["n_layers"]
        assert r["state_per_layer"] == state_elems(c["Hv"], c["dk"], c["dv"], c["conv_k"], kd=c["Hk"] * c["dk"], vd=c["Hv"] * c["dv"])
        # 총 캐시 = 선형 층 상태(길이와 무관) + 전역 층 KV(길이에 비례), 길이가 크면 전역 층 비율로 수렴
        a, b = r["by_length"][LENGTHS[0]], r["by_length"][LENGTHS[-1]]
        assert r["by_length"][LENGTHS[0]]["total_elems"] - r["state_total"] == c["n_full"] * LENGTHS[0] * r["kv_per_token_per_full_layer"]
        assert b["ratio"] == pytest.approx(c["n_full"] / c["n_layers"], rel=0.05)
        assert a["ratio"] > b["ratio"]
    assert res["Qwen3-Next-80B-A3B"]["break_even_S_only"] == 512
    assert res["Kimi-Linear-48B-A3B"]["kv_per_token_per_full_layer"] == 576
    # 다운로드한 config가 있으면(data/는 gitignore) 표의 값과 같아야 한다
    assert verify(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")) == []
