"""Differential Transformer(arXiv:2410.05258) 차분 attention의 최소 구현. 학습 없음, CPU, PyTorch.

논문 식 (1)-(3)과 Fig. 2의 의사코드를 보고 직접 짠 것이다(공식 코드를 복사하지 않았다).

  DiffAttn(X) = (softmax(Q1 K1^T / sqrt(d)) - lambda softmax(Q2 K2^T / sqrt(d))) V      (1)
  lambda      = exp(lq1 . lk1) - exp(lq2 . lk2) + lambda_init                            (2)
  head_i      = (1 - lambda_init) * RMSNorm(DiffAttn_i(X))                               (3)
  lambda_init = 0.8 - 0.6 exp(-0.3 (l - 1)),  l = 1..L

구성: Q, K는 head마다 두 덩이(차원 d), V는 2d. head 수 h = d_model / 2d (Transformer의 절반).
RoPE와 인과 마스크 외의 변형(GQA 등)은 넣지 않았다. 마스크는 인과(causal)이다.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 기본 연산
# ---------------------------------------------------------------------------
def lambda_init_fn(layer: int) -> float:
    """식 (2) 아래의 초기값. layer는 1부터 센다(논문 l in [1, L]). 공식 코드의 depth는 0부터라 depth = l - 1."""
    return 0.8 - 0.6 * math.exp(-0.3 * (layer - 1))


def causal_mask(n: int, dtype=torch.float64) -> torch.Tensor:
    return torch.triu(torch.full((n, n), float("-inf"), dtype=dtype), 1)


def softmax_map(q: torch.Tensor, k: torch.Tensor, causal: bool = True) -> torch.Tensor:
    """softmax(q k^T / sqrt(d)). q, k: (..., N, d). 반환 (..., N, N)."""
    d = q.shape[-1]
    s = (q @ k.transpose(-1, -2)) / math.sqrt(d)
    if causal:
        s = s + causal_mask(q.shape[-2], s.dtype)
    return torch.softmax(s, dim=-1)


def softmax_attention(q, k, v, causal: bool = True):
    """표준 attention. q, k의 차원 d와 v의 차원은 달라도 된다."""
    return softmax_map(q, k, causal) @ v


def diff_maps(q1, k1, q2, k2, lam, causal: bool = True):
    """차분 지도 A1 - lam * A2 (행 합은 1 - lam)."""
    a1 = softmax_map(q1, k1, causal)
    a2 = softmax_map(q2, k2, causal)
    return a1 - lam * a2, a1, a2


def diff_attention(q1, k1, q2, k2, v, lam, causal: bool = True):
    """식 (1): (A1 - lam A2) V. 지도를 먼저 빼고 V를 곱하는 '직접 계산'."""
    a, _, _ = diff_maps(q1, k1, q2, k2, lam, causal)
    return a @ v


def rms_norm(x, weight=None, eps: float = 1e-5):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if weight is None else y * weight


# ---------------------------------------------------------------------------
# FlashAttention 호환 분해 (attention을 softmax(.)V 한 덩어리로만 계산할 수 있을 때)
# ---------------------------------------------------------------------------
def flash_attn_ref(q, k, v, causal: bool = True, block: int = 64):
    """타일별 온라인 softmax(FlashAttention 알고리즘의 순수 PyTorch 참조). N x N 행렬을 만들지 않는다.

    q, k: (..., N, dqk), v: (..., N, dv). 반환 (..., N, dv).
    """
    n = q.shape[-2]
    scale = 1.0 / math.sqrt(q.shape[-1])
    out = torch.zeros(*q.shape[:-1], v.shape[-1], dtype=q.dtype)
    for i0 in range(0, n, block):
        qi = q[..., i0:i0 + block, :]
        m = torch.full(qi.shape[:-1], float("-inf"), dtype=q.dtype)
        l = torch.zeros(qi.shape[:-1], dtype=q.dtype)
        acc = torch.zeros(*qi.shape[:-1], v.shape[-1], dtype=q.dtype)
        for j0 in range(0, n, block):
            if causal and j0 > i0 + qi.shape[-2] - 1:
                break
            kj, vj = k[..., j0:j0 + block, :], v[..., j0:j0 + block, :]
            s = (qi @ kj.transpose(-1, -2)) * scale
            if causal:
                ri = torch.arange(i0, i0 + qi.shape[-2]).unsqueeze(-1)
                cj = torch.arange(j0, j0 + kj.shape[-2]).unsqueeze(0)
                s = s.masked_fill(cj > ri, float("-inf"))
            m_new = torch.maximum(m, s.max(-1).values)
            p = torch.exp(s - m_new.unsqueeze(-1))
            alpha = torch.exp(m - m_new)
            l = l * alpha + p.sum(-1)
            acc = acc * alpha.unsqueeze(-1) + p @ vj
            m = m_new
        out[..., i0:i0 + block, :] = acc / l.unsqueeze(-1)
    return out


def flash_diff_1(q1, k1, q2, k2, v, lam, causal: bool = True):
    """논문 부록 A의 FlashDiffAttn_1: Q/K 차원과 V 차원이 달라도 되는 커널 두 번. A1 V - lam A2 V."""
    return flash_attn_ref(q1, k1, v, causal) - lam * flash_attn_ref(q2, k2, v, causal)


def flash_diff_2(q1, k1, q2, k2, v, lam, causal: bool = True):
    """FlashDiffAttn_2: Q/K와 V의 차원이 같아야 하는 커널. V를 반으로 쪼개 네 번 부르고 이어 붙인다."""
    d = v.shape[-1] // 2
    v1, v2 = v[..., :d], v[..., d:]
    a1 = torch.cat([flash_attn_ref(q1, k1, v1, causal), flash_attn_ref(q1, k1, v2, causal)], -1)
    a2 = torch.cat([flash_attn_ref(q2, k2, v1, causal), flash_attn_ref(q2, k2, v2, causal)], -1)
    return a1 - lam * a2


# ---------------------------------------------------------------------------
# 모듈
# ---------------------------------------------------------------------------
class DiffAttention(nn.Module):
    """다중 head 차분 attention (식 (1)-(3)). head 수 n_heads는 같은 크기 Transformer의 절반이다."""

    def __init__(self, d_model: int, n_heads: int, layer: int = 1, head_norm: bool = True):
        super().__init__()
        assert d_model % (2 * n_heads) == 0
        self.d_model, self.h, self.d = d_model, n_heads, d_model // (2 * n_heads)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.lambda_init = lambda_init_fn(layer)
        self.lq1, self.lk1, self.lq2, self.lk2 = (nn.Parameter(torch.randn(self.d) * 0.1) for _ in range(4))
        self.head_norm = head_norm
        self.norm_weight = nn.Parameter(torch.ones(2 * self.d)) if head_norm else None
        self.eps = 1e-5

    def lambda_full(self) -> torch.Tensor:
        return (torch.exp((self.lq1 * self.lk1).sum()) - torch.exp((self.lq2 * self.lk2).sum()) + self.lambda_init)

    @torch.no_grad()
    def set_lambda(self, value: float):
        """lambda를 원하는 값으로 만든다(시험용). exp(0) - exp(b) + lambda_init = value."""
        b = 1.0 + self.lambda_init - value
        assert b > 0
        self.lq1.zero_(); self.lk1.zero_(); self.lq2.zero_(); self.lk2.zero_()
        self.lq2[0], self.lk2[0] = math.log(b), 1.0

    def split(self, x):
        """x: (B, N, d_model) -> q1, k1, q2, k2: (B, h, N, d), v: (B, h, N, 2d). head i는 q의 2i, 2i+1번 덩이를 쓴다."""
        B, N, _ = x.shape
        q = self.wq(x).view(B, N, self.h, 2, self.d).permute(0, 2, 3, 1, 4)
        k = self.wk(x).view(B, N, self.h, 2, self.d).permute(0, 2, 3, 1, 4)
        v = self.wv(x).view(B, N, self.h, 2 * self.d).transpose(1, 2)
        return q[:, :, 0], k[:, :, 0], q[:, :, 1], k[:, :, 1], v

    def heads_raw(self, x):
        """정규화 전 head 출력 (B, h, N, 2d)."""
        q1, k1, q2, k2, v = self.split(x)
        return diff_attention(q1, k1, q2, k2, v, self.lambda_full())

    def forward(self, x):
        o = self.heads_raw(x)
        if self.head_norm:
            o = rms_norm(o, self.norm_weight, self.eps) * (1.0 - self.lambda_init)
        B, _, N, _ = o.shape
        return self.wo(o.transpose(1, 2).reshape(B, N, self.d_model))


class StdAttention(nn.Module):
    """비교용 표준 다중 head attention. head 수 n_heads, head 차원 d_model / n_heads."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.d_model, self.h, self.d = d_model, n_heads, d_model // n_heads
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d_model, d_model, bias=False) for _ in range(4))

    def forward(self, x):
        B, N, _ = x.shape
        q, k, v = (w(x).view(B, N, self.h, self.d).transpose(1, 2) for w in (self.wq, self.wk, self.wv))
        o = softmax_attention(q, k, v)
        return self.wo(o.transpose(1, 2).reshape(B, N, self.d_model))


# ---------------------------------------------------------------------------
# 산술: 파라미터 수, FLOPs, KV 캐시
# ---------------------------------------------------------------------------
def attn_param_count(d_model: int, kind: str, d: int | None = None) -> int:
    """attention 층 파라미터. kind='std' 또는 'diff'. diff는 lambda 벡터 4d개와 head 정규화 가중치 2d개가 더 붙는다.

    공식 코드의 head 정규화 가중치는 head 사이에 공유되는 2d개이다(진짜 GroupNorm이면 head 수만큼 더 든다).
    """
    base = 4 * d_model * d_model
    if kind == "std":
        return base
    assert kind == "diff" and d is not None
    return base + 4 * d + 2 * d


def model_param_count(d_model: int, n_layers: int, ffn: int, vocab: int, kind: str, d: int, tied_embedding: bool = True) -> int:
    """SwiGLU 3행렬 + pre-RMSNorm 2개 + 최종 RMSNorm. 논문의 구성(RMSNorm, SwiGLU, 편향 없음)."""
    per_layer = attn_param_count(d_model, kind, d) + 3 * d_model * ffn + 2 * d_model
    emb = vocab * d_model * (1 if tied_embedding else 2)
    return n_layers * per_layer + d_model + emb


def attn_core_flops(n: int, d_model: int, impl: str) -> int:
    """QK^T와 (지도 x V) 행렬곱 FLOPs(곱셈-덧셈 = 2). 인과 절반 절감과 softmax, 투영은 뺀 전체 N x N 기준.

    impl: 'std'(표준), 'diff_direct'(지도를 먼저 빼고 V를 한 번 곱함), 'flash1'(FlashDiff_1, 커널 두 번),
          'flash2'(FlashDiff_2, 커널 네 번).
    """
    base = 2 * n * n * d_model  # std의 QK^T. AV도 같다.
    if impl in ("std", "diff_direct"):
        return 2 * base
    if impl == "flash1":
        return base + 2 * base       # QK^T 두 지도(합 base), AV는 지도마다 한 번씩 = 2 base
    if impl == "flash2":
        return 2 * base + 2 * base   # QK^T와 AV 모두 두 배
    raise ValueError(impl)


def kv_cache_elems_per_token(d_model: int, kind: str) -> int:
    """토큰·층당 KV 캐시 원소 수. diff는 K가 2h x d = d_model, V가 h x 2d = d_model이라 표준과 같다."""
    return 2 * d_model


def layer_flops(n: int, d_model: int, ffn: int, impl: str) -> int:
    """한 층, 길이 n 한 시퀀스의 행렬곱 FLOPs: 투영 4개 + 지도 계산 + SwiGLU."""
    return 2 * 4 * n * d_model * d_model + attn_core_flops(n, d_model, impl) + 2 * 3 * n * d_model * ffn


# ---------------------------------------------------------------------------
# 해석용 보조
# ---------------------------------------------------------------------------
def negative_mass(a: torch.Tensor) -> torch.Tensor:
    """행마다 음수 원소들의 합의 절댓값."""
    return (-a).clamp_min(0).sum(-1)


def common_mode_ratio(w: torch.Tensor, s: int, delta: float) -> float:
    """공통 잡음 모형의 닫힌 식. 두 지도의 로짓이 같은 잡음 z를 공유하고 지도 1에만 위치 s에 delta가 더해지면
    s가 아닌 위치 j에서 A1_j / A2_j = Z / (Z + (e^delta - 1) w_s) = r 로 j에 무관하다. 여기서 w = exp(z), Z = sum w.
    lambda = r이면 잡음 위치의 차분 가중치가 정확히 0이다."""
    Z = w.sum()
    return float(Z / (Z + (math.exp(delta) - 1.0) * w[s]))


def diff_v2(q, k, v, lam_logit, causal: bool = True):
    """후속 DIFF V2(unilm 저장소 README의 의사코드)의 핵심 연산을 읽고 짠 것. 논문(V1)에는 없다.

    q: (B, 2h, N, d)이고 인접한 두 head(2i, 2i+1)가 같은 k, v를 쓴다(k, v: (B, h, N, d)). lam_logit: (B, h, N, 1).
    출력 head i = softmax-attention(q_2i) - sigmoid(lam) * softmax-attention(q_2i+1). 정규화는 없다.
    """
    a = softmax_attention(q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), causal)
    return a[:, 0::2] - torch.sigmoid(lam_logit) * a[:, 1::2]


def gqa_key_chunk_index(n_heads: int, n_kv_heads: int, path: str):
    """공식 코드를 정적으로 읽고 옮긴 색인 규칙(실행하지 않음). 차분 head i의 두 지도(which = 0, 1)가 쓰는 K 덩이의
    평탄 번호(K 투영 출력을 d 폭 덩이 2 * n_kv_heads개로 자른 것의 번호)를 돌려준다. 반환: [(Q1의 K 덩이, Q2의 K 덩이)] * n_heads.

    path = 'naive'(multihead_diffattn.py): K 덩이를 repeat_interleave로 n_rep배 늘린 뒤 Q의 평탄 덩이 2i, 2i + 1에 대응.
    path = 'flash'(multihead_flashdiff_1/2.py): K를 (kv head, 2, d)로 보고 q head i는 kv head i // n_rep의 0번, 1번 덩이.
    n_rep = 1(GQA 없음)이면 두 경로가 같다.
    """
    n_rep = n_heads // n_kv_heads
    if path == "naive":
        return [((2 * i) // n_rep, (2 * i + 1) // n_rep) for i in range(n_heads)]
    if path == "flash":
        return [(2 * (i // n_rep), 2 * (i // n_rep) + 1) for i in range(n_heads)]
    raise ValueError(path)
