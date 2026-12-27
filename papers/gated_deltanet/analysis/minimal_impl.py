"""Gated DeltaNet (arXiv:2412.06464)의 최소 구현. 학습하지 않고 순전파 성질만 확인하려는 토이다.

논문 식 번호를 그대로 따른다. 상태 S_t는 (d_v x d_k) 행렬이다(논문 표기).

  식 (10)  S_t = S_{t-1} alpha_t (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,   o_t = S_t q_t
  식 (3)-(9)  DeltaNet의 청크 병렬 형태 (WY 표현, UT 변환)
  3.3절     Gated DeltaNet의 청크 병렬 형태 (감쇠를 얹은 WY 표현)
  Fig. 1    블록: 선형 사영 -> 짧은 합성곱 -> SiLU -> q,k L2 정규화, alpha/beta는 선형 사영만,
            출력은 헤드별 RMSNorm과 SiLU 게이트를 거쳐 출력 사영

세 가지 계산을 모두 짠다.
  1. 순환형 (gated_delta_recurrent): 한 토큰씩 식 (10)을 적용
  2. 청크형 (chunk_gated_delta): 3.3절의 WY 청크 알고리즘
  3. 비교용: DeltaNet (alpha = 1), Mamba2 꼴 게이트 선형 attention (delta 항 없음)

공식 코드(NVlabs/GatedDeltaNet, NVIDIA Source Code License-NC)는 정적으로 읽기만 했고
이 파일에는 그 코드를 옮기지 않았다. 블록 구성은 논문 Fig. 1과 3.4절 설명을 따라 직접 짰다.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 순환형
# ---------------------------------------------------------------------------
def gated_delta_recurrent(q, k, v, alpha, beta, S0=None, return_states=False):
    """식 (10)을 토큰마다 적용한다.

    q, k: (B, H, T, dk), v: (B, H, T, dv), alpha, beta: (B, H, T).
    S_t = alpha_t S_{t-1} (I - beta_t k k^T) + beta_t v k^T,  o_t = S_t q_t.
    반환: o (B, H, T, dv), 마지막 상태 (B, H, dv, dk) [, 모든 상태 (B, H, T, dv, dk)].
    """
    B, H, T, dk = q.shape
    dv = v.shape[-1]
    S = torch.zeros(B, H, dv, dk, dtype=q.dtype) if S0 is None else S0.clone()
    outs, states = [], []
    for t in range(T):
        kt, vt, qt = k[:, :, t], v[:, :, t], q[:, :, t]
        a = alpha[:, :, t, None, None]
        b = beta[:, :, t, None, None]
        # S (I - b k k^T) = S - b (S k) k^T
        Sk = torch.einsum("bhvk,bhk->bhv", S, kt)
        S = a * (S - b * Sk[..., None] * kt[:, :, None, :]) + b * vt[..., None] * kt[:, :, None, :]
        outs.append(torch.einsum("bhvk,bhk->bhv", S, qt))
        if return_states:
            states.append(S.clone())
    o = torch.stack(outs, dim=2)
    if return_states:
        return o, S, torch.stack(states, dim=2)
    return o, S


def delta_rule_recurrent(q, k, v, beta, S0=None):
    """DeltaNet(논문 2.2절): S_t = S_{t-1}(I - beta k k^T) + beta v k^T.

    gated_delta_recurrent를 부르지 않고, 경사 한 스텝 꼴 S - beta (S k - v) k^T로 따로 짠다.
    """
    B, H, T, dk = q.shape
    dv = v.shape[-1]
    S = torch.zeros(B, H, dv, dk, dtype=q.dtype) if S0 is None else S0.clone()
    outs = []
    for t in range(T):
        kt, vt, qt = k[:, :, t], v[:, :, t], q[:, :, t]
        b = beta[:, :, t, None, None]
        err = torch.einsum("bhvk,bhk->bhv", S, kt) - vt  # S k - v
        S = S - b * err[..., None] * kt[:, :, None, :]
        outs.append(torch.einsum("bhvk,bhk->bhv", S, qt))
    return torch.stack(outs, dim=2), S


def gated_linear_attention_recurrent(q, k, v, alpha, S0=None):
    """Mamba2 꼴(논문 2.1절): S_t = alpha_t S_{t-1} + v_t k_t^T, o_t = S_t q_t. delta 항이 없다."""
    B, H, T, dk = q.shape
    dv = v.shape[-1]
    S = torch.zeros(B, H, dv, dk, dtype=q.dtype) if S0 is None else S0.clone()
    outs = []
    for t in range(T):
        S = alpha[:, :, t, None, None] * S + v[:, :, t, :, None] * k[:, :, t, None, :]
        outs.append(torch.einsum("bhvk,bhk->bhv", S, q[:, :, t]))
    return torch.stack(outs, dim=2), S


def gated_linear_attention_parallel(q, k, v, alpha):
    """Mamba2 꼴의 병렬(2차) 형태 O = ((Q K^T) * Gamma) V, Gamma_ij = gamma_i / gamma_j (i >= j). S0 = 0."""
    b = torch.cumsum(torch.log(alpha), dim=-1)  # log gamma
    T = q.shape[2]
    G = torch.exp(b[..., :, None] - b[..., None, :]).tril()
    A = torch.einsum("bhik,bhjk->bhij", q, k) * G
    return torch.einsum("bhij,bhjv->bhiv", A, v)


# ---------------------------------------------------------------------------
# 청크형
# ---------------------------------------------------------------------------
def _solve_unit_lower(A_strict, rhs):
    """(I + A_strict)^{-1} rhs, A_strict는 순하삼각."""
    C = A_strict.shape[-1]
    eye = torch.eye(C, dtype=A_strict.dtype)
    return torch.linalg.solve_triangular(eye + A_strict, rhs, upper=False, unitriangular=True)


def chunk_gated_delta(q, k, v, alpha, beta, chunk_size=64, S0=None, paper_as_printed=False):
    """3.3절의 청크 병렬 Gated DeltaNet. 순환형과 같은 값을 내야 한다.

    청크 안 표기(논문 식 (2), 3.3절). b_r = sum_{i<=r} log alpha_i, gamma_r = exp(b_r)로 청크 안 누적 감쇠.
      T~  = [I + strictLower(diag(beta) (Gamma * K K^T))]^{-1} diag(beta),  U~ = T~ V      (감쇠 있는 WY)
      W   = [I + strictLower(diag(beta) K K^T)]^{-1} diag(beta) K                          (감쇠 없는 WY, 식 (4)-(7))
      <-W = gamma W,  <-Q = gamma Q,  ->K = (gamma_C / gamma) K
      Ubar = U~ - <-W S^T
      O      = <-Q S^T + ((Q K^T) * Gamma * M) Ubar
      S_next = gamma_C S + Ubar^T ->K

    paper_as_printed=True이면 3.3절에 인쇄된 대로 청크 안 항에서 Gamma를 뺀 (Q K^T * M) Ubar를 쓴다
    (alpha = 1이면 맞고 alpha < 1이면 틀린다. 03 §3 참고).
    """
    B, H, T, dk = q.shape
    dv = v.shape[-1]
    S = torch.zeros(B, H, dv, dk, dtype=q.dtype) if S0 is None else S0.clone()
    outs = []
    for s in range(0, T, chunk_size):
        sl = slice(s, min(s + chunk_size, T))
        Qc, Kc, Vc = q[:, :, sl], k[:, :, sl], v[:, :, sl]
        al, be = alpha[:, :, sl], beta[:, :, sl]
        C = Qc.shape[2]
        b = torch.cumsum(torch.log(al), dim=-1)  # (B,H,C)
        Gam = torch.exp(b[..., :, None] - b[..., None, :]).tril()  # Gamma_ij = gamma_i/gamma_j, i >= j
        KK = Kc @ Kc.transpose(-1, -2)
        be_col = be[..., None]
        W = _solve_unit_lower(torch.tril(be_col * KK, -1), be_col * Kc)  # (C, dk)
        Ut = _solve_unit_lower(torch.tril(be_col * (Gam * KK), -1), be_col * Vc)  # (C, dv)
        gam = torch.exp(b)[..., None]
        Wd = gam * W
        Qd = gam * Qc
        Kd = torch.exp(b[..., -1:] - b)[..., None] * Kc
        Ubar = Ut - Wd @ S.transpose(-1, -2)  # (C, dv)
        QK = Qc @ Kc.transpose(-1, -2)
        mask = QK.tril() if paper_as_printed else (QK * Gam).tril()
        O = Qd @ S.transpose(-1, -2) + mask @ Ubar
        S = torch.exp(b[..., -1])[..., None, None] * S + Ubar.transpose(-1, -2) @ Kd
        outs.append(O)
    return torch.cat(outs, dim=2), S


def chunk_delta_rule(q, k, v, beta, chunk_size=64, S0=None):
    """DeltaNet의 청크 병렬 형태, 논문 식 (6)-(9)를 그대로(감쇠 없음)."""
    B, H, T, dk = q.shape
    dv = v.shape[-1]
    S = torch.zeros(B, H, dv, dk, dtype=q.dtype) if S0 is None else S0.clone()
    outs = []
    for s in range(0, T, chunk_size):
        sl = slice(s, min(s + chunk_size, T))
        Qc, Kc, Vc, be = q[:, :, sl], k[:, :, sl], v[:, :, sl], beta[:, :, sl]
        be_col = be[..., None]
        KK = Kc @ Kc.transpose(-1, -2)
        Tm = _solve_unit_lower(torch.tril(be_col * KK, -1), torch.diag_embed(be))  # 식 (6)
        W, U = Tm @ Kc, Tm @ Vc  # 식 (7)
        Ubar = U - W @ S.transpose(-1, -2)
        O = Qc @ S.transpose(-1, -2) + (Qc @ Kc.transpose(-1, -2)).tril() @ Ubar  # 식 (9)
        S = S + Ubar.transpose(-1, -2) @ Kc  # 식 (8)
        outs.append(O)
    return torch.cat(outs, dim=2), S


# ---------------------------------------------------------------------------
# 전이 행렬, WY 표현
# ---------------------------------------------------------------------------
def transition_matrix(k, alpha, beta):
    """한 걸음 전이 A = alpha (I - beta k k^T) (S에 오른쪽으로 곱해진다). k: (dk,)"""
    dk = k.shape[-1]
    return alpha * (torch.eye(dk, dtype=k.dtype) - beta * torch.outer(k, k))


def householder_product(K, beta):
    """P^r = (I - b_1 k_1 k_1^T)(I - b_2 k_2 k_2^T)...(I - b_r k_r k_r^T), K: (r, dk), beta: (r,)"""
    dk = K.shape[-1]
    P = torch.eye(dk, dtype=K.dtype)
    for i in range(K.shape[0]):
        P = P @ (torch.eye(dk, dtype=K.dtype) - beta[i] * torch.outer(K[i], K[i]))
    return P


def wy_vectors(K, beta):
    """식 (4): w^r = beta^r (k^r - sum_{i<r} w^i (k^i . k^r)). 반환 W: (r, dk)"""
    W = []
    for r in range(K.shape[0]):
        w = K[r].clone()
        for i in range(r):
            w = w - W[i] * (K[i] @ K[r])
        W.append(beta[r] * w)
    return torch.stack(W)


def extended_wy_u(K, V, alpha, beta):
    """부록 A: u_t = beta_t (v_t - sum_{i<t} (gamma_t / gamma_i) u_i (k_i . k_t)). 반환 U: (t, dv), gamma: (t,)"""
    gamma = torch.cumprod(alpha, dim=0)
    U = []
    for t in range(K.shape[0]):
        acc = V[t].clone()
        for i in range(t):
            acc = acc - (gamma[t] / gamma[i]) * U[i] * (K[i] @ K[t])
        U.append(beta[t] * acc)
    return torch.stack(U), gamma


# ---------------------------------------------------------------------------
# 블록 (Fig. 1 오른쪽)
# ---------------------------------------------------------------------------
class GatedDeltaNetLayer(nn.Module):
    """Gated DeltaNet 토큰 혼합 층. 입력 (B, T, hidden) -> 출력 (B, T, hidden).

    q, k, v: 선형 사영 -> 깊이별 인과 합성곱 -> SiLU, q와 k는 L2 정규화.
    alpha: Mamba2 매개변수화 alpha = exp(-exp(A_log) softplus(a_proj(x) + dt_bias)) (논문 각주 4)
    beta : sigmoid(b_proj(x))
    출력 : 헤드별 RMSNorm(o) * SiLU(g_proj(x)) -> o_proj (3.4절, Fig. 1)
    """

    def __init__(self, hidden=64, num_heads=4, head_k_dim=16, head_v_dim=32, conv_size=4,
                 chunk_size=16, q_scale=True):
        super().__init__()
        self.hidden, self.H, self.dk, self.dv = hidden, num_heads, head_k_dim, head_v_dim
        self.conv_size, self.chunk_size = conv_size, chunk_size
        self.q_scale = q_scale
        kd, vd = num_heads * head_k_dim, num_heads * head_v_dim
        self.q_proj = nn.Linear(hidden, kd, bias=False)
        self.k_proj = nn.Linear(hidden, kd, bias=False)
        self.v_proj = nn.Linear(hidden, vd, bias=False)
        self.g_proj = nn.Linear(hidden, vd, bias=False)
        self.a_proj = nn.Linear(hidden, num_heads, bias=False)
        self.b_proj = nn.Linear(hidden, num_heads, bias=True)
        self.q_conv = nn.Conv1d(kd, kd, conv_size, groups=kd, bias=False)
        self.k_conv = nn.Conv1d(kd, kd, conv_size, groups=kd, bias=False)
        self.v_conv = nn.Conv1d(vd, vd, conv_size, groups=vd, bias=False)
        A = torch.empty(num_heads).uniform_(1, 16)  # Mamba2 초기화 범위
        self.A_log = nn.Parameter(torch.log(A))
        dt = torch.exp(torch.rand(num_heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.o_norm_weight = nn.Parameter(torch.ones(head_v_dim))
        self.o_proj = nn.Linear(vd, hidden, bias=False)

    def _conv(self, x, conv, cache):
        """x: (B, T, C). cache: (B, conv_size-1, C) 앞 입력들. 반환 (SiLU(conv(x)), 새 cache)."""
        B, T, C = x.shape
        if cache is None:
            cache = x.new_zeros(B, self.conv_size - 1, C)
        xx = torch.cat([cache, x], dim=1)
        y = conv(xx.transpose(1, 2)).transpose(1, 2)  # (B, T, C) 인과
        return F.silu(y), xx[:, -(self.conv_size - 1):]

    def gates(self, x):
        a = self.a_proj(x)
        log_alpha = -torch.exp(self.A_log) * F.softplus(a + self.dt_bias)
        alpha = torch.exp(log_alpha)  # (B, T, H) in (0, 1)
        beta = torch.sigmoid(self.b_proj(x))
        return alpha, beta

    def forward(self, x, state=None, mode="chunk"):
        B, T, _ = x.shape
        state = state or {}
        q, cq = self._conv(self.q_proj(x), self.q_conv, state.get("cq"))
        k, ck = self._conv(self.k_proj(x), self.k_conv, state.get("ck"))
        v, cv = self._conv(self.v_proj(x), self.v_conv, state.get("cv"))
        sp = lambda z, d: z.reshape(B, T, self.H, d).transpose(1, 2)  # (B, H, T, d)
        q, k, v = sp(q, self.dk), sp(k, self.dk), sp(v, self.dv)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        if self.q_scale:
            q = q * self.dk ** -0.5
        alpha, beta = self.gates(x)
        alpha, beta = alpha.transpose(1, 2), beta.transpose(1, 2)  # (B, H, T)
        if mode == "chunk":
            o, S = chunk_gated_delta(q, k, v, alpha, beta, self.chunk_size, S0=state.get("S"))
        elif mode == "recurrent":
            o, S = gated_delta_recurrent(q, k, v, alpha, beta, S0=state.get("S"))
        else:
            raise ValueError(mode)
        o = o.transpose(1, 2)  # (B, T, H, dv)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5) * self.o_norm_weight
        g = F.silu(self.g_proj(x)).reshape(B, T, self.H, self.dv)
        y = self.o_proj((o * g).reshape(B, T, self.H * self.dv))
        return y, {"S": S, "cq": cq, "ck": ck, "cv": cv}


# ---------------------------------------------------------------------------
# 산술: 상태 메모리, 파라미터, FLOPs
# ---------------------------------------------------------------------------
def layer_param_count(hidden, H, dk, dv, conv_size=4):
    """GatedDeltaNetLayer의 파라미터 수 (닫힌 식)."""
    kd, vd = H * dk, H * dv
    return (2 * hidden * kd + 2 * hidden * vd + vd * hidden  # q, k / v, g / o
            + hidden * H + hidden * H + H                     # a_proj, b_proj(+bias)
            + conv_size * (2 * kd + vd)                       # 깊이별 합성곱
            + 2 * H + dv)                                     # A_log, dt_bias, o_norm


def state_elems(H, dk, dv, conv_size=4, kd=None, vd=None):
    """디코딩 중 층 하나가 들고 있는 원소 수: 상태 S = H dk dv + 합성곱 캐시 (conv_size-1)(2 kd + vd). 문맥 길이와 무관."""
    kd = H * dk if kd is None else kd
    vd = H * dv if vd is None else vd
    return H * dk * dv + (conv_size - 1) * (2 * kd + vd)


def kv_cache_elems_per_token(n_head, head_dim):
    """softmax attention 층 하나의 토큰당 KV 원소 수 = 2 n_head head_dim"""
    return 2 * n_head * head_dim


def recurrent_flops_per_token(dk, dv, kind="gated_delta"):
    """헤드 하나, 토큰 하나의 곱셈-덧셈 2회를 2 FLOPs로 센 상태 갱신 + 읽기 비용(사영·합성곱 제외).

    gated_linear: alpha S (dk dv 곱) + v k^T (dk dv 곱) + 덧셈 (dk dv) + 읽기 S q (2 dk dv) = 5 dk dv
    delta       : S k (2 dk dv) + 오차 (dv) + 외적 갱신 (2 dk dv) + 읽기 (2 dk dv) = 6 dk dv + dv
    gated_delta : delta에 alpha 곱 (dk dv) = 7 dk dv + dv
    """
    if kind == "gated_linear":
        return 5 * dk * dv
    if kind == "delta":
        return 6 * dk * dv + dv
    if kind == "gated_delta":
        return 7 * dk * dv + dv
    raise ValueError(kind)


def chunk_flops(C, dk, dv):
    """3.3절 청크 알고리즘의 헤드 하나, 청크 하나 FLOPs 근사(곱셈-덧셈 = 2). 삼각 부분은 절반으로 센다.

    K K^T: 2 C^2 dk (하삼각이라 절반 쓰지만 행렬곱으로 계산하므로 전부 센다)
    Gamma * KK, tril, beta 곱: 2 C^2
    삼각 풀이 W: C^2 dk, 삼각 풀이 U~: C^2 dv           (C x C 단위 하삼각, 우변 열 수 dk, dv; 곱셈-덧셈 C^2/2 x 2)
    <-W S^T: 2 C dk dv,  <-Q S^T: 2 C dk dv
    Q K^T: 2 C^2 dk, 마스크 곱 (QK*Gamma) Ubar: 2 C^2 dv (행렬곱으로 계산)
    상태 갱신 Ubar^T ->K: 2 C dk dv
    """
    return (2 * C * C * dk + 2 * C * C + C * C * dk + C * C * dv
            + 2 * C * dk * dv + 2 * C * dk * dv
            + 2 * C * C * dk + 2 * C * C * dv
            + 2 * C * dk * dv)
