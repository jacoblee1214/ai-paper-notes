"""RoFormer (arXiv:2104.09864)의 RoPE 최소 구현. 학습 없음, 무작위 입력의 순전파 성질만 확인한다.

논문 식 번호:
  (15) 블록 대각 회전 행렬 R^d_{Theta,m}, theta_i = 10000^{-2(i-1)/d} (i = 1..d/2)
  (16) q_m^T k_n = q^T R_{n-m} k
  (34) 희소성을 쓴 실수 원소별 계산 (x * cos + rotate(x) * sin)
  (35)-(37) 장거리 감쇠 상한 (Abel 변환)
  (19) 선형 attention에 RoPE 붙이기

구현 세 가지 배치:
  interleaved : 인접 쌍 (x0,x1), (x2,x3), ... 을 회전 (논문 식 34, RoFormer 공식 코드)
  complex     : 같은 쌍을 복소수 x0 + i x1 로 보고 e^{i m theta} 곱 (식 12)
  split       : 앞뒤 절반 쌍 (x_j, x_{j+d/2}) 을 회전 (GPT-NeoX, Llama의 rotate_half)
"""
import math

import torch


# ---------------------------------------------------------------- 각도

def thetas(d, base=10000.0, dtype=torch.float64):
    """theta_i = base^{-2i/d}, i = 0..d/2-1 (논문 식 15의 i-1 과 같은 0-기준 인덱스)."""
    assert d % 2 == 0
    i = torch.arange(d // 2, dtype=dtype)
    return base ** (-2.0 * i / d)


def angles(pos, theta):
    """pos: (...,) 위치, theta: (d/2,) -> (..., d/2) 각도 m*theta_i."""
    return pos.to(theta.dtype)[..., None] * theta


# ---------------------------------------------------------------- 식 (15): 밀집 회전 행렬

def rotation_matrix(m, d, base=10000.0):
    """R^d_{Theta,m} (식 15). (d, d) 블록 대각."""
    th = thetas(d, base) * m
    R = torch.zeros(d, d, dtype=th.dtype)
    for i in range(d // 2):
        c, s = torch.cos(th[i]), torch.sin(th[i])
        R[2 * i, 2 * i], R[2 * i, 2 * i + 1] = c, -s
        R[2 * i + 1, 2 * i], R[2 * i + 1, 2 * i + 1] = s, c
    return R


# ---------------------------------------------------------------- 세 가지 배치

def rope_interleaved(x, pos, theta=None, base=10000.0):
    """식 (34). x: (..., N, d), pos: (N,) 또는 x의 N 축에 브로드캐스트되는 위치."""
    d = x.shape[-1]
    theta = thetas(d, base, x.dtype) if theta is None else theta.to(x.dtype)
    a = angles(pos, theta)                       # (N, d/2)
    cos = a.cos().repeat_interleave(2, dim=-1)   # (N, d): cos m th1, cos m th1, cos m th2, ...
    sin = a.sin().repeat_interleave(2, dim=-1)
    x_rot = torch.stack([-x[..., 1::2], x[..., 0::2]], dim=-1).reshape_as(x)  # (-x2, x1, -x4, x3, ...)
    return x * cos + x_rot * sin


def rope_complex(x, pos, theta=None, base=10000.0):
    """복소수형: 인접 쌍을 z = x_{2j} + i x_{2j+1} 로 보고 e^{i m theta_j} 를 곱한다(식 12, 35)."""
    d = x.shape[-1]
    theta = thetas(d, base, x.dtype) if theta is None else theta.to(x.dtype)
    z = torch.view_as_complex(x.reshape(*x.shape[:-1], d // 2, 2).contiguous())
    rot = torch.polar(torch.ones_like(angles(pos, theta)), angles(pos, theta))  # e^{i m theta}
    return torch.view_as_real(z * rot).reshape_as(x)


def rope_split(x, pos, theta=None, base=10000.0):
    """GPT-NeoX/Llama 방식: 앞 절반 x1, 뒤 절반 x2 로 쌍 (x1_j, x2_j) 를 회전."""
    d = x.shape[-1]
    theta = thetas(d, base, x.dtype) if theta is None else theta.to(x.dtype)
    a = angles(pos, theta)
    cos = torch.cat([a.cos(), a.cos()], dim=-1)
    sin = torch.cat([a.sin(), a.sin()], dim=-1)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    x_rot = torch.cat([-x2, x1], dim=-1)         # rotate_half
    return x * cos + x_rot * sin


def interleaved_to_split_perm(d):
    """interleaved 의 차원 순서를 split 의 순서로 옮기는 순열: split_x = x[..., perm].

    interleaved 쌍 j = (2j, 2j+1) -> split 쌍 j = (j, j + d/2).
    """
    perm = torch.empty(d, dtype=torch.long)
    perm[: d // 2] = torch.arange(0, d, 2)
    perm[d // 2:] = torch.arange(1, d, 2)
    return perm


def sinusoidal_table_roformer(n_pos, d, base=10000.0):
    """RoFormer 공개 코드의 sinusoidal_pos 배치: 앞 d/2 칸이 sin(m theta_j), 뒤 d/2 칸이 cos(m theta_j).

    (정적으로 읽은 배치를 우리가 다시 쓴 것이다. 원본 코드는 import하지 않았다.)
    """
    a = angles(torch.arange(n_pos), thetas(d, base))
    return torch.cat([a.sin(), a.cos()], dim=-1)


def rope_roformer_layout(x, sin_cos_table):
    """위 표를 받아 쌍마다 (sin, sin) (cos, cos) 로 늘려 x*cos + rotate(x)*sin 을 계산한다(식 34와 같은 연산)."""
    d = x.shape[-1]
    sin, cos = sin_cos_table.chunk(2, dim=-1)
    sin_pos = torch.stack([sin, sin], dim=-1).reshape(sin.shape[0], d)
    cos_pos = torch.stack([cos, cos], dim=-1).reshape(cos.shape[0], d)
    x_rot = torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1).reshape_as(x)
    return x * cos_pos + x_rot * sin_pos


# ---------------------------------------------------------------- attention

def scores(q, k, rope=rope_interleaved, base=10000.0):
    """RoPE를 넣은 q^T k (스케일 전). q, k: (..., N, d) -> (..., N, N)."""
    pos = torch.arange(q.shape[-2])
    return rope(q, pos, base=base) @ rope(k, pos, base=base).transpose(-1, -2)


def scores_dense(q, k, base=10000.0):
    """식 (16)을 밀집 행렬로 직접: q_m^T R_{n-m} k_n = (R_m q_m)^T (R_n k_n). (N, d) 한 헤드."""
    N, d = q.shape
    S = torch.empty(N, N, dtype=q.dtype)
    for m in range(N):
        for n in range(N):
            S[m, n] = q[m] @ rotation_matrix(n - m, d, base).to(q.dtype) @ k[n]
    return S


# ---------------------------------------------------------------- 식 (19): 선형 attention

def linear_attention_rope_quadratic(Q, K, V, phi=lambda x: torch.nn.functional.elu(x) + 1, base=10000.0):
    """식 (19)를 정의대로 O(N^2)으로 계산(비인과). 분자는 회전, 분모는 회전 없음."""
    N, d = Q.shape
    pos = torch.arange(N)
    pq, pk = phi(Q), phi(K)
    num_w = rope_interleaved(pq, pos, base=base) @ rope_interleaved(pk, pos, base=base).T   # (R_m phi(q_m))^T (R_n phi(k_n))
    num = num_w @ V
    den = (pq @ pk.T).sum(dim=-1, keepdim=True)
    return num / den


def linear_attention_rope_linear(Q, K, V, phi=lambda x: torch.nn.functional.elu(x) + 1, base=10000.0):
    """같은 식을 O(N) 으로: 결합법칙으로 sum_n (R_n phi(k_n)) v_n^T 를 먼저 만든다."""
    N, d = Q.shape
    pos = torch.arange(N)
    pq, pk = phi(Q), phi(K)
    kv = rope_interleaved(pk, pos, base=base).T @ V          # (d, d_v)
    num = rope_interleaved(pq, pos, base=base) @ kv          # (N, d_v)
    den = pq @ pk.sum(dim=0)[:, None]                         # sum_n phi(q_m)^T phi(k_n)
    return num / den


# ---------------------------------------------------------------- 식 (35)-(37): 장거리 감쇠 상한

def decay_bound(d, rel, base=10000.0):
    """(1/(d/2)) sum_{i=1}^{d/2} |S_i|, S_j = sum_{i<j} e^{i (m-n) theta_i} (논문 Fig. 2의 y축). rel: (R,)"""
    th = thetas(d, base)
    z = torch.exp(1j * rel.to(torch.float64)[:, None] * th)   # (R, d/2)
    S = torch.cumsum(z, dim=-1)                                # S_{i+1}
    return S.abs().mean(dim=-1)


def abel_terms(q, k, rel, base=10000.0):
    """한 쌍 (q, k) 에서 식 (35) 좌변(실수부를 취한 값), 식 (36) 우변, 식 (37) 두 상한을 돌려준다."""
    d = q.shape[0]
    th = thetas(d, base)
    qc = torch.view_as_complex(q.to(torch.float64).reshape(d // 2, 2).contiguous())
    kc = torch.view_as_complex(k.to(torch.float64).reshape(d // 2, 2).contiguous())
    h = qc * kc.conj()
    z = torch.exp(1j * rel * th)
    lhs = (h * z).sum()
    S = torch.cumsum(z, dim=0)                                 # S_{i+1}, i = 0..d/2-1
    h_next = torch.cat([h[1:], torch.zeros(1, dtype=h.dtype)])  # h_{d/2} = 0
    rhs = -(S * (h_next - h)).sum()
    bound1 = (S.abs() * (h_next - h).abs()).sum()
    bound2 = (h_next - h).abs().max() * S.abs().sum()
    return lhs, rhs, bound1, bound2


# ---------------------------------------------------------------- 계산량

def flops_dense_rotation(d):
    """밀집 R x : d^2 곱 + d(d-1) 합."""
    return d * d + d * (d - 1)


def flops_elementwise_rotation(d):
    """식 (34): x*cos (d 곱) + rot(x)*sin (d 곱) + d 합. 부호 반전과 순서 바꿈은 FLOP으로 세지 않는다."""
    return 3 * d


# ---------------------------------------------------------------- 위치 보간 계열(각도만)

def pi_angles(pos, theta, L, L_new):
    """Position Interpolation: g(m) = m * L / L' (YaRN 논문 식 9의 s = L'/L 에서 m/s)."""
    s = L_new / L
    return pos.to(theta.dtype)[..., None] * theta / s


def ntk_aware_theta(d, s, base=10000.0):
    """NTK-aware: base' = base * s^{d/(d-2)} (YaRN 논문 식 19/22)."""
    return thetas(d, base * s ** (d / (d - 2)))


def ntk_by_parts_theta(d, s, L, alpha=1.0, beta=32.0, base=10000.0):
    """NTK-by-parts (YaRN 논문 식 10-13): 파장이 짧은 차원은 그대로, 긴 차원은 theta/s, 중간은 선형 섞기."""
    th = thetas(d, base)
    r = L * th / (2 * math.pi)                                  # r(d) = L / wavelength
    gamma = torch.clamp((r - alpha) / (beta - alpha), 0.0, 1.0)
    return (1 - gamma) * th / s + gamma * th


def yarn_mscale(s):
    """YaRN 온도: sqrt(1/t) = 0.1 ln(s) + 1 (YaRN 논문 식 15). q, k 에 각각 곱하는 값."""
    return 0.1 * math.log(s) + 1.0


def full_cycles(theta, L):
    """길이 L 동안 각 차원이 도는 바퀴 수 L*theta/(2 pi)."""
    return L * theta / (2 * math.pi)
