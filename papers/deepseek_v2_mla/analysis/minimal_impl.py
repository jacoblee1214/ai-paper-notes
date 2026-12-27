"""DeepSeek-V2(arXiv:2405.04434) MLA(Multi-head Latent Attention)의 최소 구현. 학습 없음, CPU, PyTorch.

논문 2.1절 식 (9)-(19)와 부록 C 식 (37)-(47)을 보고 직접 짠 것이다(공식 코드를 복사하지 않았다).

  c^KV = W^DKV h                         (9)    캐시되는 잠재 벡터 (d_c)
  k^C  = W^UK c^KV,  v^C = W^UV c^KV     (10, 11)
  c^Q  = W^DQ h,  q^C = W^UQ c^Q         (12, 13)  (d_cq=None이면 질의는 압축하지 않는다: V2-Lite)
  q^R  = RoPE(W^QR c^Q)  (head별),  k^R = RoPE(W^KR h) (head 공유, d_r)   (14, 15)
  q = [q^C; q^R],  k = [k^C; k^R]        (16, 17)
  o_i = sum_j softmax_j(q_i . k_ji / sqrt(d_h + d_r)) v^C_ji     (18)
  u   = W^O [o_1; ...; o_nh]             (19)

두 경로를 모두 가진다.
  forward_naive    : 캐시의 잠재 벡터에서 k^C, v^C를 다시 만들어 계산 (원래형, 식 10-11 그대로)
  forward_absorbed : k^C, v^C를 만들지 않는다. W^UK를 질의 쪽으로, W^UV를 출력 쪽으로 넘긴다(가중치 흡수).
두 경로는 같은 캐시(c^KV와 k^R만)를 쓴다.

수치는 모두 float64로 비교한다. RoPE는 인접 두 성분을 한 쌍으로 도는 interleaved 배치다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------
def rope_theta(dim: int, base: float = 10000.0, dtype=torch.float64) -> torch.Tensor:
    return base ** (-torch.arange(0, dim, 2, dtype=dtype) / dim)


def apply_rope(x: torch.Tensor, pos: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """x: (..., N, dim), pos: (N,). 위치 p의 회전 R(p)를 x에 곱한다(쌍 (x_2i, x_2i+1)을 p*theta_i만큼 회전)."""
    out_dtype = x.dtype
    if out_dtype in (torch.bfloat16, torch.float16):  # 저정밀 모듈에서도 각도는 float32로 계산한다(실제 구현도 그렇다)
        x = x.float()
    ang = pos.to(x.dtype)[:, None] * rope_theta(x.shape[-1], base, x.dtype)[None, :]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2).to(out_dtype)


def rope_matrix(delta: float, dim: int, base: float = 10000.0, dtype=torch.float64) -> torch.Tensor:
    """R(delta): apply_rope와 같은 회전을 dim x dim 행렬로. R(p)^T R(p') = R(p' - p)."""
    ang = delta * rope_theta(dim, base, dtype)
    m = torch.zeros(dim, dim, dtype=dtype)
    for i, a in enumerate(ang):
        c, s = torch.cos(a), torch.sin(a)
        m[2 * i, 2 * i], m[2 * i, 2 * i + 1] = c, -s
        m[2 * i + 1, 2 * i], m[2 * i + 1, 2 * i + 1] = s, c
    return m


def rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gamma


# ---------------------------------------------------------------------------
# MLA
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MLAConfig:
    d_model: int
    n_heads: int
    d_head: int            # d_h: head별 content(RoPE 없는) 차원. q^C, k^C
    d_c: int               # KV 압축 차원
    d_rope: int            # d_h^R: 분리 RoPE 차원 (0이면 RoPE 경로 없음)
    d_cq: Optional[int] = None   # d_c': 질의 압축 차원 (None이면 압축 안 함)
    d_v: Optional[int] = None    # value 차원 (None이면 d_head)

    @property
    def dv(self) -> int:
        return self.d_v if self.d_v is not None else self.d_head

    @property
    def dq_in(self) -> int:
        """질의 투영 W^UQ, W^QR의 입력 차원."""
        return self.d_cq if self.d_cq is not None else self.d_model


class MLA(nn.Module):
    def __init__(self, cfg: MLAConfig, latent_norm: bool = False, rope_base: float = 10000.0,
                 scale_mult: float = 1.0, seed: int = 0, dtype=torch.float64):
        super().__init__()
        self.cfg, self.latent_norm, self.rope_base, self.scale_mult = cfg, latent_norm, rope_base, scale_mult
        g = torch.Generator().manual_seed(seed)
        H, d, dh, dr, dc, dv = cfg.n_heads, cfg.d_model, cfg.d_head, cfg.d_rope, cfg.d_c, cfg.dv

        def w(out, inn):
            return nn.Parameter(torch.randn(out, inn, generator=g, dtype=dtype) / math.sqrt(inn))

        if cfg.d_cq is not None:
            self.w_dq = w(cfg.d_cq, d)
            self.gamma_q = nn.Parameter(1 + 0.1 * torch.randn(cfg.d_cq, generator=g, dtype=dtype))
        self.w_uq = w(H * dh, cfg.dq_in)
        self.w_qr = w(H * dr, cfg.dq_in) if dr > 0 else None
        self.w_dkv = w(dc, d)
        self.gamma_kv = nn.Parameter(1 + 0.1 * torch.randn(dc, generator=g, dtype=dtype))
        self.w_uk = w(H * dh, dc)
        self.w_uv = w(H * dv, dc)
        self.w_kr = w(dr, d) if dr > 0 else None
        self.w_o = w(d, H * dv)

    # --- 투영 -------------------------------------------------------------
    def _project(self, h: torch.Tensor, pos: torch.Tensor):
        cfg = self.cfg
        B, N, _ = h.shape
        H, dh, dr = cfg.n_heads, cfg.d_head, cfg.d_rope
        if cfg.d_cq is not None:
            c_q = h @ self.w_dq.T
            if self.latent_norm:
                c_q = rms_norm(c_q, self.gamma_q)
        else:
            c_q = h
        q_c = (c_q @ self.w_uq.T).view(B, N, H, dh).transpose(1, 2)               # (B,H,N,dh)
        q_r = k_r = None
        if dr > 0:
            q_r = apply_rope((c_q @ self.w_qr.T).view(B, N, H, dr).transpose(1, 2), pos, self.rope_base)
            k_r = apply_rope(h @ self.w_kr.T, pos, self.rope_base)                  # (B,N,dr), head 공유
        c_kv = h @ self.w_dkv.T
        if self.latent_norm:
            c_kv = rms_norm(c_kv, self.gamma_kv)
        return c_q, q_c, q_r, c_kv, k_r

    @staticmethod
    def _extend(cache, c_kv, k_r):
        if cache is None:
            return c_kv, k_r
        c_all = torch.cat([cache["c_kv"], c_kv], dim=1)
        k_all = None if k_r is None else torch.cat([cache["k_r"], k_r], dim=1)
        return c_all, k_all

    @staticmethod
    def _causal(n_q: int, n_k: int, dtype) -> torch.Tensor:
        """질의 i는 캐시 뒤에 붙은 n_q개 중 i번째라 키 j <= n_k - n_q + i만 본다."""
        i = torch.arange(n_q)[:, None] + (n_k - n_q)
        j = torch.arange(n_k)[None, :]
        return torch.where(j > i, torch.tensor(float("-inf"), dtype=dtype), torch.tensor(0.0, dtype=dtype))

    @property
    def scale(self) -> float:
        return self.scale_mult / math.sqrt(self.cfg.d_head + self.cfg.d_rope)

    # --- 원래형 -----------------------------------------------------------
    def forward_naive(self, h, pos, cache=None):
        """식 (10), (11)로 k^C, v^C를 잠재 벡터에서 다시 만든 뒤 식 (18)-(19). 반환: (출력, 새 캐시)."""
        cfg = self.cfg
        B, N, _ = h.shape
        H, dh, dv = cfg.n_heads, cfg.d_head, cfg.dv
        _, q_c, q_r, c_new, kr_new = self._project(h, pos)
        c_kv, k_r = self._extend(cache, c_new, kr_new)
        Nk = c_kv.shape[1]
        k_c = (c_kv @ self.w_uk.T).view(B, Nk, H, dh).transpose(1, 2)
        v_c = (c_kv @ self.w_uv.T).view(B, Nk, H, dv).transpose(1, 2)
        s = q_c @ k_c.transpose(-1, -2)
        if cfg.d_rope > 0:
            s = s + q_r @ k_r[:, None].transpose(-1, -2)
        a = torch.softmax(s * self.scale + self._causal(N, Nk, s.dtype), dim=-1)
        o = (a @ v_c).transpose(1, 2).reshape(B, N, H * dv)
        return o @ self.w_o.T, {"c_kv": c_kv, "k_r": k_r}

    # --- 흡수형 -----------------------------------------------------------
    def absorbed_weights(self):
        """W^UK를 질의 쪽에, W^UV를 W^O 쪽에 곱해 합친 가중치.
        w_qabs[h] = W^UK_h^T W^UQ_h  (d_c x dq_in),  w_oabs[h] = W^O_h W^UV_h  (d_model x d_c)."""
        cfg = self.cfg
        H, dh, dv = cfg.n_heads, cfg.d_head, cfg.dv
        w_uk_h = self.w_uk.view(H, dh, cfg.d_c)
        w_uq_h = self.w_uq.view(H, dh, cfg.dq_in)
        w_uv_h = self.w_uv.view(H, dv, cfg.d_c)
        w_o_h = self.w_o.view(cfg.d_model, H, dv)
        w_qabs = torch.einsum("hdc,hdq->hcq", w_uk_h, w_uq_h)
        w_oabs = torch.einsum("dhv,hvc->hdc", w_o_h, w_uv_h)
        return w_qabs, w_oabs

    def forward_absorbed(self, h, pos, cache=None, merge: bool = False):
        """k^C, v^C를 만들지 않고 잠재 벡터 c^KV 위에서 직접 attention한다.

        점수 q^C_i . k^C_ji = (W^UQ_i c^Q)^T (W^UK_i c_j) = (W^UK_i^T q^C_i) . c_j  이므로
        질의를 d_c 차원으로 올려(q_lat) 캐시의 c_j와 곱한다. 출력은 sum_j a_ij c_j (d_c 차원)에
        W^UV_i와 W^O_i를 나중에 곱한다. merge=True면 두 행렬곱을 미리 합친 가중치(absorbed_weights)를 쓴다.
        """
        cfg = self.cfg
        B, N, _ = h.shape
        H, dv = cfg.n_heads, cfg.dv
        c_q, q_c, q_r, c_new, kr_new = self._project(h, pos)
        c_kv, k_r = self._extend(cache, c_new, kr_new)
        Nk = c_kv.shape[1]
        if merge:
            w_qabs, w_oabs = self.absorbed_weights()
            q_lat = torch.einsum("hcq,bnq->bhnc", w_qabs, c_q)
        else:
            q_lat = torch.einsum("bhnd,hdc->bhnc", q_c, self.w_uk.view(H, cfg.d_head, cfg.d_c))
        s = q_lat @ c_kv[:, None].transpose(-1, -2)
        if cfg.d_rope > 0:
            s = s + q_r @ k_r[:, None].transpose(-1, -2)
        a = torch.softmax(s * self.scale + self._causal(N, Nk, s.dtype), dim=-1)
        o_lat = a @ c_kv[:, None]                                                  # (B,H,N,d_c)
        if merge:
            out = torch.einsum("hdc,bhnc->bnd", w_oabs, o_lat)
        else:
            o = torch.einsum("hvc,bhnc->bhnv", self.w_uv.view(H, dv, cfg.d_c), o_lat)
            out = o.transpose(1, 2).reshape(B, N, H * dv) @ self.w_o.T
        return out, {"c_kv": c_kv, "k_r": k_r}


# ---------------------------------------------------------------------------
# 비교 대상: 표준 MHA, GQA (RoPE 없음, 인과)
# ---------------------------------------------------------------------------
def gqa_forward(h, w_q, w_k, w_v, w_o, n_heads: int, n_groups: int, d_head: int):
    """GQA(n_groups = n_heads면 MHA, 1이면 MQA). w_q: (H*dh, d), w_k, w_v: (G*dh, d), w_o: (d, H*dh)."""
    B, N, _ = h.shape
    H, G = n_heads, n_groups
    q = (h @ w_q.T).view(B, N, H, d_head).transpose(1, 2)
    k = (h @ w_k.T).view(B, N, G, d_head).transpose(1, 2).repeat_interleave(H // G, dim=1)
    v = (h @ w_v.T).view(B, N, G, d_head).transpose(1, 2).repeat_interleave(H // G, dim=1)
    s = q @ k.transpose(-1, -2) / math.sqrt(d_head)
    s = s + MLA._causal(N, N, s.dtype)
    o = (torch.softmax(s, -1) @ v).transpose(1, 2).reshape(B, N, H * d_head)
    return o @ w_o.T


def gqa_as_mla(w_q, w_k, w_v, w_o, n_heads: int, n_groups: int, d_head: int, d_model: int) -> MLA:
    """GQA 층을 d_c = 2 G d_h인 MLA(d_rope = 0, 질의 압축 없음)로 쓴다. 캐시 원소 수는 GQA와 같다(2 G d_h).
    c^KV = [W^K h ; W^V h], W^UK는 그룹의 키 조각을 head 수만큼 복제해 고르고, W^UV는 값 조각을 고른다."""
    H, G = n_heads, n_groups
    d_c = 2 * G * d_head
    cfg = MLAConfig(d_model=d_model, n_heads=H, d_head=d_head, d_c=d_c, d_rope=0)
    m = MLA(cfg, latent_norm=False, dtype=w_q.dtype)
    uk = torch.zeros(H * d_head, d_c, dtype=w_q.dtype)
    uv = torch.zeros(H * d_head, d_c, dtype=w_q.dtype)
    eye = torch.eye(d_head, dtype=w_q.dtype)
    for i in range(H):
        g = i // (H // G)
        uk[i * d_head:(i + 1) * d_head, g * d_head:(g + 1) * d_head] = eye
        uv[i * d_head:(i + 1) * d_head, G * d_head + g * d_head:G * d_head + (g + 1) * d_head] = eye
    with torch.no_grad():
        m.w_uq.copy_(w_q)
        m.w_dkv.copy_(torch.cat([w_k, w_v], dim=0))
        m.w_uk.copy_(uk)
        m.w_uv.copy_(uv)
        m.w_o.copy_(w_o)
    return m


# ---------------------------------------------------------------------------
# RoPE가 흡수를 깨는 이유 (RoPE를 content 경로 k^C에 직접 건 변형)
# ---------------------------------------------------------------------------
def absorbed_matrix(w_uq_h: torch.Tensor, w_uk_h: torch.Tensor, delta: float, base: float = 10000.0):
    """한 head의 W^UQ^T R(delta) W^UK (dq_in x d_c). RoPE가 없으면 R = I라 delta와 무관한 한 행렬이다."""
    return w_uq_h.T @ rope_matrix(delta, w_uq_h.shape[0], base, w_uq_h.dtype) @ w_uk_h


def coupled_rope_scores_direct(c_q, c_kv, w_uq_h, w_uk_h, pos_q, pos_k, base: float = 10000.0):
    """RoPE를 q^C, k^C에 직접 건 점수. q^C = R(t) W^UQ c^Q, k^C = R(j) W^UK c_j. 반환 (Nq, Nk)."""
    q = apply_rope(c_q @ w_uq_h.T, pos_q, base)
    k = apply_rope(c_kv @ w_uk_h.T, pos_k, base)
    return q @ k.T


def coupled_rope_scores_via_matrices(c_q, c_kv, w_uq_h, w_uk_h, pos_q, pos_k, base: float = 10000.0):
    """같은 점수를 잠재 벡터에서 직접 구한다: c_q^T M_{j-t} c_j. 쌍(t, j)마다 다른 행렬 M_{j-t}가 필요하다."""
    out = torch.empty(len(pos_q), len(pos_k), dtype=c_q.dtype)
    for a, t in enumerate(pos_q):
        for b, j in enumerate(pos_k):
            out[a, b] = c_q[a] @ absorbed_matrix(w_uq_h, w_uk_h, float(j - t), base) @ c_kv[b]
    return out


def coupled_rope_scores_single_absorbed(c_q, c_kv, w_uq_h, w_uk_h, base: float = 10000.0):
    """위치와 무관한 흡수 행렬 하나(M_0 = W^UQ^T W^UK)만 쓴 점수. RoPE를 무시한 것과 같아 일반적으로 틀리다."""
    return c_q @ absorbed_matrix(w_uq_h, w_uk_h, 0.0, base) @ c_kv.T


# ---------------------------------------------------------------------------
# KV 캐시 원소 수 (토큰·층당), 논문 Table 1
# ---------------------------------------------------------------------------
def kv_mha(n_h: int, d_h: int) -> int:
    return 2 * n_h * d_h


def kv_gqa(n_g: float, d_h: int) -> float:
    return 2 * n_g * d_h


def kv_mqa(d_h: int) -> int:
    return 2 * d_h


def kv_mla(d_c: int, d_r: int) -> int:
    return d_c + d_r


def kv_mla_expanded(n_h: int, d_h: int, d_r: int, d_v: int) -> int:
    """k, v를 head별로 펼쳐 캐시할 때(공식 HF 참조 구현이 그렇다): k는 (d_h + d_r), v는 d_v를 head마다."""
    return n_h * (d_h + d_r) + n_h * d_v


def gqa_equivalent_groups(d_c: int, d_r: int, d_h: int) -> float:
    """2 n_g d_h = d_c + d_r 을 만족하는 n_g. 캐시 원소 수만 같은 GQA의 그룹 수."""
    return (d_c + d_r) / (2 * d_h)


# ---------------------------------------------------------------------------
# 디코딩 한 토큰의 attention 핵심 연산량과 읽는 양 (층당, 길이 L, 질의 1개)
# ---------------------------------------------------------------------------
def decode_flops_naive(cfg: MLAConfig, L: int, recompute: bool) -> int:
    """원래형. recompute=True면 잠재 캐시에서 k^C, v^C를 매번 다시 만든다(식 10-11, 길이 L 전체)."""
    H, dh, dr, dv, dc = cfg.n_heads, cfg.d_head, cfg.d_rope, cfg.dv, cfg.d_c
    core = 2 * L * H * (dh + dr) + 2 * L * H * dv
    up = 2 * L * dc * H * (dh + dv) if recompute else 0
    return core + up


def decode_flops_absorbed(cfg: MLAConfig, L: int) -> int:
    """흡수형. 점수 2 L H (d_c + d_r), 값 합 2 L H d_c, 질의 상승 2 H d_h d_c, 출력 하강 2 H d_v d_c(길이와 무관한 항)."""
    H, dh, dr, dv, dc = cfg.n_heads, cfg.d_head, cfg.d_rope, cfg.dv, cfg.d_c
    return 2 * L * H * (dc + dr) + 2 * L * H * dc + 2 * H * dh * dc + 2 * H * dv * dc


# ---------------------------------------------------------------------------
# 파라미터 수 (HF config 필드 이름으로, 구성에서 센다)
# ---------------------------------------------------------------------------
DEEPSEEK_V2 = dict(hidden_size=5120, num_hidden_layers=60, num_attention_heads=128, q_lora_rank=1536, kv_lora_rank=512,
                   qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128, intermediate_size=12288,
                   moe_intermediate_size=1536, n_routed_experts=160, n_shared_experts=2, num_experts_per_tok=6,
                   first_k_dense_replace=1, vocab_size=102400)
DEEPSEEK_V2_LITE = dict(hidden_size=2048, num_hidden_layers=27, num_attention_heads=16, q_lora_rank=None, kv_lora_rank=512,
                        qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128, intermediate_size=10944,
                        moe_intermediate_size=1408, n_routed_experts=64, n_shared_experts=2, num_experts_per_tok=6,
                        first_k_dense_replace=1, vocab_size=102400)
# DeepSeek LLM 67B(Llama 구조, GQA 8그룹)
DEEPSEEK_67B = dict(hidden_size=8192, num_hidden_layers=95, num_attention_heads=64, num_key_value_heads=8, head_dim=128,
                    intermediate_size=22016, vocab_size=102400)


def mla_attention_params(c: dict) -> dict:
    d, nh = c["hidden_size"], c["num_attention_heads"]
    rq, rk = c["q_lora_rank"], c["kv_lora_rank"]
    dn, dr, dv = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
    parts = {}
    if rq:
        parts["q_down"] = d * rq
        parts["q_norm"] = rq
        parts["q_up"] = rq * nh * (dn + dr)          # W^UQ와 W^QR를 한 행렬로 쓴다
    else:
        parts["q_proj"] = d * nh * (dn + dr)
    parts["kv_down_and_kr"] = d * (rk + dr)           # W^DKV와 W^KR
    parts["kv_norm"] = rk
    parts["kv_up"] = rk * nh * (dn + dv)              # W^UK와 W^UV
    parts["o_proj"] = nh * dv * d
    parts["total"] = sum(parts.values())
    return parts


def deepseek_moe_params(c: dict) -> dict:
    """총 파라미터와 토큰당 활성 파라미터. 활성은 (a) 임베딩 둘 다 포함 (b) lm_head만 포함(입력 임베딩은 조회라 FLOPs 없음)
    (c) 임베딩 제외 세 가지를 모두 낸다. 라우터 게이트(n_routed x d)는 항상 활성에 든다."""
    d, L = c["hidden_size"], c["num_hidden_layers"]
    att = mla_attention_params(c)["total"]
    mlp = lambda inter: 3 * d * inter
    ne, ns, mi, k = c["n_routed_experts"], c["n_shared_experts"], c["moe_intermediate_size"], c["num_experts_per_tok"]
    nd = c["first_k_dense_replace"]
    dense = mlp(c["intermediate_size"])
    moe_total = ne * mlp(mi) + mlp(mi * ns) + ne * d
    moe_active = k * mlp(mi) + mlp(mi * ns) + ne * d
    emb = c["vocab_size"] * d
    common = d + L * (att + 2 * d) + nd * dense        # 최종 norm, 층별 attention과 두 norm, 밀집 FFN 층
    total = 2 * emb + common + (L - nd) * moe_total
    active = 2 * emb + common + (L - nd) * moe_active
    return {
        "attention_per_layer": att, "moe_layer_total": moe_total, "moe_layer_active": moe_active, "dense_ffn": dense,
        "embedding": emb, "total": total, "active_both_emb": active, "active_lm_head_only": active - emb,
        "active_no_emb": active - 2 * emb,
    }


def gqa_kv_elems_dense_llama(c: dict) -> int:
    """Llama 구조(GQA)의 토큰당 KV 캐시 원소 수(전 층)."""
    return 2 * c["num_key_value_heads"] * c["head_dim"] * c["num_hidden_layers"]


def mla_kv_elems_model(c: dict) -> int:
    return (c["kv_lora_rank"] + c["qk_rope_head_dim"]) * c["num_hidden_layers"]


# ---------------------------------------------------------------------------
# 05 A1, A2: 모델별 디코딩 표와 원래형 대 흡수형 손익분기의 일반식 (닫힌 식 산술)
# ---------------------------------------------------------------------------
# HF config.json에서 읽은 값(2026-12-27). repo는 저장소 이름, file은 data/(gitignore)에 받은 파일 이름이다.
HF_MLA_MODELS = {
    "DeepSeek-V2-Lite": dict(repo="deepseek-ai/DeepSeek-V2-Lite", file="v2_lite.json", n_layers=27, n_heads=16,
                             d_c=512, d_nope=128, d_rope=64, d_v=128, quant=None),
    "DeepSeek-V2": dict(repo="deepseek-ai/DeepSeek-V2", file="v2.json", n_layers=60, n_heads=128,
                        d_c=512, d_nope=128, d_rope=64, d_v=128, quant=None),
    "DeepSeek-V3": dict(repo="deepseek-ai/DeepSeek-V3", file="dsv3.json", n_layers=61, n_heads=128,
                        d_c=512, d_nope=128, d_rope=64, d_v=128, quant="fp8(가중치)"),
    "Kimi-K2": dict(repo="moonshotai/Kimi-K2-Instruct", file="kimi_k2.json", n_layers=61, n_heads=64,
                    d_c=512, d_nope=128, d_rope=64, d_v=128, quant="fp8(가중치)"),
}
HF_GQA_MODELS = {
    "DeepSeek-LLM-67B": dict(repo="deepseek-ai/deepseek-llm-67b-base", file="ds67b.json", n_layers=95, n_heads=64,
                             n_kv=8, d_head=128),
}


def restore_flops_per_key(n_h, d_c, d_h, d_v):
    """잠재 벡터 한 개에서 식 (10), (11)로 k^C, v^C를 복원하는 FLOPs."""
    return 2 * d_c * n_h * (d_h + d_v)


def lift_flops_per_query(n_h, d_c, d_h, d_v):
    """흡수형이 질의마다 한 번 쓰는 길이와 무관한 항: 질의 상승 2 n_h d_h d_c + 출력 하강 2 n_h d_v d_c. 복원 비용과 같다."""
    return 2 * n_h * d_h * d_c + 2 * n_h * d_v * d_c


def absorbed_pair_flops(n_h, d_c, d_r):
    """흡수형이 (질의, 키) 한 쌍에 쓰는 핵심 FLOPs: 점수 2 n_h (d_c + d_r) + 값 합 2 n_h d_c."""
    return 2 * n_h * (d_c + d_r) + 2 * n_h * d_c


def expanded_pair_flops(n_h, d_h, d_r, d_v):
    """펼친 K, V 위의 (질의, 키) 한 쌍 핵심 FLOPs: 점수 2 n_h (d_h + d_r) + 값 합 2 n_h d_v."""
    return 2 * n_h * (d_h + d_r) + 2 * n_h * d_v


def pair_gap(n_h, d_c, d_h, d_r, d_v):
    """흡수형 − 펼친형의 쌍당 FLOPs = 2 n_h (2 d_c - d_h - d_v). d_r는 상쇄된다."""
    return absorbed_pair_flops(n_h, d_c, d_r) - expanded_pair_flops(n_h, d_h, d_r, d_v)


def break_even_limit(d_c, d_h, d_v):
    """K -> inf에서 원래형이 이기는 최소 질의 수 R / gap = d_c (d_h + d_v) / (2 d_c - d_h - d_v). n_h와 d_r에 무관하다."""
    return d_c * (d_h + d_v) / (2 * d_c - d_h - d_v)


def break_even_queries(n_h, d_c, d_h, d_r, d_v, K):
    """길이 K의 잠재 캐시를 Q개의 새 질의가 함께 읽을 때(Q개는 각각 K개 키를 봄) 펼친 쪽이 이기는 최소 Q.
    펼친형 = K R + Q K e, 흡수형 = Q R + Q K a  (R = 복원 = 질의당 상승·하강). Q > K R / (R + K gap)."""
    R = restore_flops_per_key(n_h, d_c, d_h, d_v)
    return K * R / (R + K * pair_gap(n_h, d_c, d_h, d_r, d_v))


def prefill_flops(n_h, d_c, d_h, d_r, d_v, N, mode):
    """캐시 없이 N 토큰을 인과 prefill할 때의 핵심 FLOPs (K, V 사영 이후의 부분). 쌍 수 P = N (N + 1) / 2.
    expanded: N R + P e (키마다 한 번 복원), absorbed: N R + P a (질의마다 상승·하강). 두 R은 같아서 상쇄된다."""
    P = N * (N + 1) // 2
    R = restore_flops_per_key(n_h, d_c, d_h, d_v)
    if mode == "expanded":
        return N * R + P * expanded_pair_flops(n_h, d_h, d_r, d_v)
    if mode == "absorbed":
        return N * lift_flops_per_query(n_h, d_c, d_h, d_v) + P * absorbed_pair_flops(n_h, d_c, d_r)
    raise ValueError(mode)


def decode_table_mla(m: dict, L: int, bytes_per_elem: int = 2) -> dict:
    """MLA 모델 하나, 길이 L 문맥에서 질의 1개를 디코딩할 때의 전 층 합. 읽는 원소·바이트와 핵심 FLOPs."""
    n, H, dc, dn, dr, dv = m["n_layers"], m["n_heads"], m["d_c"], m["d_nope"], m["d_rope"], m["d_v"]
    cfg = MLAConfig(d_model=1, n_heads=H, d_head=dn, d_c=dc, d_rope=dr, d_v=dv)
    lat, exp = kv_mla(dc, dr), kv_mla_expanded(H, dn, dr, dv)
    return dict(
        n_layers=n, L=L, kv_elems_per_token_latent=n * lat, kv_elems_per_token_expanded=n * exp,
        kv_bytes_per_token_latent=n * lat * bytes_per_elem, read_bytes_latent=n * L * lat * bytes_per_elem,
        read_bytes_expanded=n * L * exp * bytes_per_elem,
        flops_absorbed=n * decode_flops_absorbed(cfg, L), flops_expanded_cache=n * decode_flops_naive(cfg, L, False),
        flops_recompute=n * decode_flops_naive(cfg, L, True),
        flops_per_byte_absorbed=n * decode_flops_absorbed(cfg, L) / (n * L * lat * bytes_per_elem),
    )


def decode_table_gqa(m: dict, L: int, bytes_per_elem: int = 2) -> dict:
    n, H, G, dh = m["n_layers"], m["n_heads"], m["n_kv"], m["d_head"]
    kv = 2 * G * dh
    flops = n * (4 * L * H * dh)  # 점수 2 L H d_h + 값 합 2 L H d_h
    return dict(n_layers=n, L=L, kv_elems_per_token=n * kv, kv_bytes_per_token=n * kv * bytes_per_elem,
                read_bytes=n * L * kv * bytes_per_elem, flops=flops, flops_per_byte=flops / (n * L * kv * bytes_per_elem))
