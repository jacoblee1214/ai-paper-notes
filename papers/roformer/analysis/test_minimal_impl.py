"""RoPE 최소 구현의 성질 시험. 학습 없음. 실행: python -m pytest analysis -q (폴더 안에서)."""
import math
import os
import sys

import pytest
import sympy as sp
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as M  # noqa: E402

D64 = torch.float64


def rnd(*shape, seed=0, dtype=D64):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=dtype)


# ------------------------------------------------------------ 식 (12)-(16): 2D 유도 (sympy)

def test_2d_complex_form_equals_rotation_matrix_sympy():
    """식 (12): Re[q k* e^{i(m-n)t}] = q^T R(n-m) k, 식 (13) 회전 행렬과 같다."""
    q1, q2, k1, k2, m, n, t = sp.symbols("q1 q2 k1 k2 m n t", real=True)
    q = q1 + sp.I * q2
    k = k1 + sp.I * k2
    g = sp.re(sp.expand(q * sp.conjugate(k) * sp.exp(sp.I * (m - n) * t), complex=True))

    def R(a):
        return sp.Matrix([[sp.cos(a), -sp.sin(a)], [sp.sin(a), sp.cos(a)]])

    qv, kv = sp.Matrix([q1, q2]), sp.Matrix([k1, k2])
    lhs = (R(m * t) * qv).dot(R(n * t) * kv)             # (R_m q)^T (R_n k)
    mid = (qv.T * R((n - m) * t) * kv)[0]                 # 식 (16)
    assert sp.simplify(sp.expand_trig(lhs - mid)) == 0
    assert sp.simplify(sp.expand_trig(sp.expand(g, complex=True) - mid)) == 0


def test_phi_arithmetic_progression_solution():
    """식 (29)-(30): phi(m) = m*theta + gamma 이면 phi(m+1)-phi(m) = theta 가 m에 무관하다."""
    m, th, ga = sp.symbols("m th ga")
    phi = lambda x: x * th + ga
    assert sp.simplify(phi(m + 1) - phi(m) - th) == 0


# ------------------------------------------------------------ 식 (15): 행렬의 성질

@pytest.mark.parametrize("d", [2, 8, 64])
def test_rotation_matrix_orthogonal_and_composition(d):
    R3, R5 = M.rotation_matrix(3, d), M.rotation_matrix(5, d)
    I = torch.eye(d, dtype=D64)
    assert torch.allclose(R3.T @ R3, I, atol=1e-12)                       # 직교
    assert torch.allclose(torch.linalg.det(R3), torch.tensor(1.0, dtype=D64), atol=1e-12)
    assert torch.allclose(R3.T @ R5, M.rotation_matrix(2, d), atol=1e-12)  # R_m^T R_n = R_{n-m}
    assert torch.allclose(M.rotation_matrix(-4, d), M.rotation_matrix(4, d).T, atol=1e-12)


def test_theta_convention_matches_eq15_and_sec33():
    """식 (15)의 theta_i = 10000^{-2(i-1)/d} (i=1..d/2)와 3.3절의 10000^{-2i/d} (0 기준)는 같은 수열."""
    d = 16
    eq15 = torch.tensor([10000.0 ** (-2 * (i - 1) / d) for i in range(1, d // 2 + 1)], dtype=D64)
    assert torch.allclose(M.thetas(d), eq15)
    assert M.thetas(d)[0] == 1.0


# ------------------------------------------------------------ 식 (34): 효율적 계산 == 밀집 행렬

def test_elementwise_equals_dense_matmul():
    d, N = 32, 10
    x = rnd(N, d)
    dense = torch.stack([M.rotation_matrix(m, d) @ x[m] for m in range(N)])
    assert torch.allclose(M.rope_interleaved(x, torch.arange(N)), dense, atol=1e-12)


def test_complex_equals_real_interleaved():
    x = rnd(2, 3, 12, 32, seed=1)
    pos = torch.arange(12)
    assert torch.allclose(M.rope_complex(x, pos), M.rope_interleaved(x, pos), atol=1e-12)


def test_roformer_released_layout_equals_interleaved():
    d, N = 32, 9
    x = rnd(N, d, seed=2)
    table = M.sinusoidal_table_roformer(N, d)
    assert torch.allclose(M.rope_roformer_layout(x, table), M.rope_interleaved(x, torch.arange(N)), atol=1e-12)


# ------------------------------------------------------------ interleaved 와 split 은 차원 순열만 다름

def test_split_is_permutation_of_interleaved():
    d, N = 32, 11
    x = rnd(N, d, seed=3)
    pos = torch.arange(N)
    perm = M.interleaved_to_split_perm(d)
    # split(P x) == P interleaved(x)
    assert torch.allclose(M.rope_split(x[:, perm], pos), M.rope_interleaved(x, pos)[:, perm], atol=1e-12)
    # 그래서 attention 점수는 쌍을 맞춰 투영 열만 순열하면 완전히 같다
    q, k = rnd(N, d, seed=4), rnd(N, d, seed=5)
    S_i = M.scores(q, k, M.rope_interleaved)
    S_s = M.scores(q[:, perm], k[:, perm], M.rope_split)
    assert torch.allclose(S_i, S_s, atol=1e-11)


def test_split_without_permutation_is_a_different_function():
    """순열 없이 같은 q, k 를 넣으면 다른 함수다: 사전학습 가중치를 바꿔 쓸 때 순열이 필요하다는 뜻."""
    d, N = 32, 11
    q, k = rnd(N, d, seed=4), rnd(N, d, seed=5)
    assert not torch.allclose(M.scores(q, k, M.rope_interleaved), M.scores(q, k, M.rope_split), atol=1e-3)


def test_perm_is_a_valid_permutation():
    d = 16
    assert sorted(M.interleaved_to_split_perm(d).tolist()) == list(range(d))


# ------------------------------------------------------------ 상대 위치 성질, 노름

def test_score_depends_only_on_relative_position():
    """같은 q, k 벡터를 모든 위치에 두면 S[m, n] 이 n-m 에만 의존한다(식 11, 16)."""
    d, N = 32, 24
    q = rnd(d, seed=6).expand(N, d).contiguous()
    k = rnd(d, seed=7).expand(N, d).contiguous()
    S = M.scores(q, k)
    for off in range(-N + 1, N):
        diag = torch.diagonal(S, offset=off)
        assert torch.allclose(diag, diag[0].expand_as(diag), atol=1e-11), off


def test_vectorized_scores_equal_eq16_dense():
    d, N = 16, 6
    q, k = rnd(N, d, seed=8), rnd(N, d, seed=9)
    assert torch.allclose(M.scores(q, k), M.scores_dense(q, k), atol=1e-11)


def test_absolute_shift_invariance():
    """모든 위치를 같은 값만큼 밀어도 점수가 안 변한다(상대성)."""
    d, N = 32, 10
    q, k = rnd(N, d, seed=10), rnd(N, d, seed=11)
    pos = torch.arange(N)
    a = M.rope_interleaved(q, pos) @ M.rope_interleaved(k, pos).T
    b = M.rope_interleaved(q, pos + 137) @ M.rope_interleaved(k, pos + 137).T
    assert torch.allclose(a, b, atol=1e-9)


def test_norm_preserved():
    x = rnd(4, 40, 64, seed=12)
    for f in (M.rope_interleaved, M.rope_complex, M.rope_split):
        y = f(x, torch.arange(40) * 13)
        assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-11)


def test_position_zero_is_identity():
    x = rnd(5, 16, seed=13)
    for f in (M.rope_interleaved, M.rope_complex, M.rope_split):
        assert torch.allclose(f(x, torch.zeros(5)), x, atol=1e-14)


def test_gradient_matches_closed_form():
    """autograd 한 번: d(q_m . k_n)/dq = R_{n-m} k (가중치 갱신 없음)."""
    d, m, n = 16, 7, 3
    q = rnd(1, d, seed=14).requires_grad_(True)
    k = rnd(1, d, seed=15)
    s = (M.rope_interleaved(q, torch.tensor([m])) * M.rope_interleaved(k, torch.tensor([n]))).sum()
    s.backward()
    expect = M.rotation_matrix(n - m, d) @ k[0]
    assert torch.allclose(q.grad[0], expect, atol=1e-12)


def test_float32_error_small():
    d, N = 64, 128
    x = rnd(N, d, seed=16)
    pos = torch.arange(N)
    err = (M.rope_interleaved(x.float(), pos).double() - M.rope_interleaved(x, pos)).abs().max()
    assert err < 1e-4          # 관측 1.1e-5 (위치 127까지)


# ------------------------------------------------------------ 식 (19): 선형 attention

def test_linear_attention_rope_linear_equals_quadratic():
    N, d, dv = 20, 16, 8
    Q, K, V = rnd(N, d, seed=20), rnd(N, d, seed=21), rnd(N, dv, seed=22)
    a = M.linear_attention_rope_quadratic(Q, K, V)
    b = M.linear_attention_rope_linear(Q, K, V)
    assert torch.allclose(a, b, atol=1e-10)


def test_linear_attention_weights_relative_and_can_be_negative():
    """식 (19): 분자 가중치는 상대 위치만 쓰고(같은 phi(q), phi(k) 를 모든 위치에 둘 때), 음수가 생긴다."""
    N, d = 300, 16
    g = torch.Generator().manual_seed(0)       # 같은 생성기에서 q, k 를 차례로 뽑는다
    pq = torch.nn.functional.elu(torch.randn(d, generator=g, dtype=D64)) + 1
    pk = torch.nn.functional.elu(torch.randn(d, generator=g, dtype=D64)) + 1
    pos = torch.arange(N)
    W = M.rope_interleaved(pq.expand(N, d), pos) @ M.rope_interleaved(pk.expand(N, d), pos).T
    for off in range(-N + 1, N):
        diag = torch.diagonal(W, offset=off)
        assert torch.allclose(diag, diag[0].expand_as(diag), atol=1e-11)
    assert (W < 0).any()                       # 논문: "the summation in the numerator could contain negative terms"
    assert (pq @ pk) > 0                       # 분모는 회전을 안 붙여 양수로 유지된다


# ------------------------------------------------------------ 식 (35)-(37): 장거리 감쇠

def test_abel_identity_and_bounds():
    d = 64
    for seed in range(5):
        q, k = rnd(d, seed=30 + seed), rnd(d, seed=40 + seed)
        for rel in (0, 1, 7, 50, 200):
            lhs, rhs, b1, b2 = M.abel_terms(q, k, rel)
            assert abs(lhs - rhs) < 1e-9                        # 식 (36)
            assert abs(lhs.real) <= abs(lhs) + 1e-12 <= b1 + 1e-9 <= b2 + 1e-9   # 식 (37)
    # 식 (35): 실수 내적과 복소 합의 실수부가 같다
    q, k = rnd(d, seed=50), rnd(d, seed=51)
    m, n = 9, 4
    real = M.rope_interleaved(q[None], torch.tensor([m]))[0] @ M.rope_interleaved(k[None], torch.tensor([n]))[0]
    lhs, _, _, _ = M.abel_terms(q, k, m - n)
    assert abs(real - lhs.real) < 1e-10


def test_decay_bound_endpoints_and_trend():
    d = 128
    rel = torch.arange(0, 256)
    b = M.decay_bound(d, rel)
    assert abs(b[0].item() - (d // 2 + 1) / 2) < 1e-12      # 거리 0: 평균 (d/2+1)/2
    assert b[:16].mean() > b[100:116].mean() > b[240:].mean()   # 평균적으로는 감소
    assert (b[1:] > b[:-1]).any()                             # 그러나 단조 감소는 아님


def test_decay_bound_depends_on_d_and_base():
    rel = torch.arange(0, 256)
    assert not torch.allclose(M.decay_bound(64, rel), M.decay_bound(128, rel))
    assert not torch.allclose(M.decay_bound(128, rel), M.decay_bound(128, rel, base=500000.0))


# ------------------------------------------------------------ 계산량

def test_flops_ratio():
    assert M.flops_elementwise_rotation(128) == 384
    assert M.flops_dense_rotation(128) == 128 * 128 + 128 * 127
    assert M.flops_dense_rotation(128) / M.flops_elementwise_rotation(128) > 80


# ------------------------------------------------------------ 위치 보간·base 조정 (각도만)

def test_pi_maps_extended_range_into_trained_range():
    d, L, s = 64, 512, 4
    th = M.thetas(d)
    pos = torch.arange(0, L * s)
    a = M.pi_angles(pos, th, L, L * s)
    assert torch.allclose(a[::s], M.angles(pos[::s] // s, th), atol=1e-12)    # m = s*j 는 j 의 원래 각도
    assert a.max() <= M.angles(torch.tensor([L]), th).max() + 1e-12           # 훈련 각도 범위 안


def test_ntk_aware_lowest_frequency_stretched_by_s_highest_unchanged():
    d, s = 128, 8.0
    th, th2 = M.thetas(d), M.ntk_aware_theta(d, s)
    assert th2[0] == th[0] == 1.0
    assert abs(th2[-1].item() * s / th[-1].item() - 1.0) < 1e-12              # 마지막 차원은 PI 와 같은 1/s
    ratio = th2 / th
    assert (ratio[1:] <= ratio[:-1] + 1e-15).all()                            # 비율은 저주파로 갈수록 단조 감소


def test_ntk_by_parts_regimes():
    d, s, L = 128, 8.0, 4096
    th = M.thetas(d)
    by = M.ntk_by_parts_theta(d, s, L)
    r = M.full_cycles(th, L)
    assert torch.allclose(by[r > 32], th[r > 32])                              # 고주파: 그대로
    assert torch.allclose(by[r < 1], th[r < 1] / s)                            # 저주파: PI
    assert ((r >= 1) & (r <= 32)).any()


def test_yarn_mscale_values():
    assert abs(M.yarn_mscale(1.0) - 1.0) < 1e-15
    assert abs(M.yarn_mscale(8.0) - (0.1 * math.log(8.0) + 1)) < 1e-15
    assert abs(M.yarn_mscale(8.0) - 1.2079) < 1e-3          # YaRN 부록 식 23의 약 1.208
    assert abs(M.yarn_mscale(math.e) - 1.1) < 1e-12


def test_unseen_phase_dimensions_count():
    """base 10000, d=128, L=4096: 훈련 길이 안에서 한 바퀴를 못 도는 차원 수(외삽 때 처음 보는 위상)."""
    th = M.thetas(128)
    n_incomplete = int((M.full_cycles(th, 4096) < 1).sum())
    assert n_incomplete == 18
    # base 를 키우면 한 바퀴 못 도는 차원이 늘어난다
    th_big = M.thetas(128, 1_000_000.0)
    assert int((M.full_cycles(th_big, 4096) < 1).sum()) == 33


# ------------------------------------------------------------ 점수 = 거리에 대한 삼각 다항식

def test_score_is_trigonometric_polynomial_in_distance():
    """식 (35)를 풀어 쓴 것: score(r) = sum_i |h_i| cos(r theta_i + arg h_i), h_i = q_i conj(k_i), r = m-n."""
    d = 64
    q, k = rnd(d, seed=60), rnd(d, seed=61)
    qc = torch.view_as_complex(q.reshape(d // 2, 2).contiguous())
    kc = torch.view_as_complex(k.reshape(d // 2, 2).contiguous())
    h = qc * kc.conj()
    th = M.thetas(d)
    for r in (0, 3, 40, 500):
        poly = (h.abs() * torch.cos(r * th + h.angle())).sum()
        real = M.rope_interleaved(q[None], torch.tensor([r]))[0] @ k
        assert abs(poly - real) < 1e-9


def test_true_envelope_does_not_decay_with_distance():
    """|score| <= sum|h_i| <= |q||k| 는 거리에 무관하다. 논문의 상한(식 37)은 감소하지만 실제 점수의 포락선은 아니다.
    q = k 이면 거리 0 에서 이 상한에 닿는다."""
    d = 64
    q = rnd(d, seed=62)
    k = rnd(d, seed=63)
    qc = torch.view_as_complex(q.reshape(d // 2, 2).contiguous())
    kc = torch.view_as_complex(k.reshape(d // 2, 2).contiguous())
    env = (qc.abs() * kc.abs()).sum()
    assert env <= q.norm() * k.norm() + 1e-12
    for r in range(0, 3000, 7):
        assert abs(M.rope_interleaved(q[None], torch.tensor([r]))[0] @ k) <= env + 1e-9
    assert abs(M.rope_interleaved(q[None], torch.tensor([0]))[0] @ q - q.norm() ** 2) < 1e-10


def test_radial_factor_family_also_satisfies_eq24_so_derivation_is_not_unique():
    """3.4.1절 식 (24)는 R_q(m) R_k(n) = R_g(n-m) 를 요구한다. 식 (27)은 R_q, R_k 를 위치에 무관하게 골랐지만
    R_q(m) = a e^{c m}, R_k(n) = b e^{-c n} 도 같은 식을 만족한다(곱이 e^{c(m-n)} 로 상대 거리만 의존).
    c = 0 이 RoPE 이고 c != 0 이면 거리에 따라 지수로 변하는 상대 위치 인코딩이 된다."""
    d, N, c = 32, 20, -0.05
    q = rnd(d, seed=70).expand(N, d).contiguous()
    k = rnd(d, seed=71).expand(N, d).contiguous()
    pos = torch.arange(N)
    qm = M.rope_interleaved(q, pos) * torch.exp(c * pos.to(D64))[:, None]
    kn = M.rope_interleaved(k, pos) * torch.exp(-c * pos.to(D64))[:, None]
    S = qm @ kn.T
    for off in range(-N + 1, N):
        diag = torch.diagonal(S, offset=off)
        assert torch.allclose(diag, diag[0].expand_as(diag), atol=1e-9)
    # c = 0 이 아니면 노름이 보존되지 않는다(식 15의 직교성은 RoPE 만의 성질)
    assert not torch.allclose(qm.norm(dim=-1), q.norm(dim=-1))
