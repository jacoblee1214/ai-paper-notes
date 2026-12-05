"""Transformer(Vaswani et al., 2017, arXiv:1706.03762)의 최소 구현. 학습 없음, 무작위 초기화한 순전파 성질만 확인한다.

논문 위치:
  식 (1)   Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k)) V            -> scaled_dot_product_attention
  §3.2.2   MultiHead = Concat(head_1..head_h) W^O                      -> MultiHeadAttention
  식 (2)   FFN(x) = max(0, x W1 + b1) W2 + b2                          -> FeedForward
  §3.1     각 하위 층의 출력은 LayerNorm(x + Sublayer(x)) (Post-LN)     -> EncoderLayer, DecoderLayer
  §3.4     임베딩 두 개와 softmax 앞 선형 변환이 가중치 행렬 하나를 공유, 임베딩에는 sqrt(d_model)을 곱함 -> Transformer
  §3.5     PE(pos,2i)=sin(pos/10000^{2i/d}), PE(pos,2i+1)=cos(...)       -> sinusoidal_pe
           PE(pos+k) = M_k PE(pos) 의 M_k                                -> shift_matrix
  Table 3  파라미터 수 (base 65M, big 213M)                              -> count_params

구현하지 않은 것(학습 때만 쓰임): dropout, label smoothing, Adam, 학습률 일정(식 3), 빔 탐색, 체크포인트 평균.
논문이 정하지 않은 것(초기화 등)은 우리 선택이다: 임베딩은 N(0, 1/d_model)로 두어 sqrt(d_model)을 곱하면 분산 1이 된다.
이 파일은 이해용 토이이다. 실행 예: python3 -c "import minimal_impl as m; print(m.count_params(512, 2048, 6, 37000))"
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# §3.5 위치 인코딩
# --------------------------------------------------------------------------------------
def pe_frequencies(d_model: int, dtype=torch.float64) -> torch.Tensor:
    """omega_i = 10000^{-2i/d_model}, i = 0..d_model/2-1 (PE의 sin, cos 인자는 pos * omega_i)."""
    assert d_model % 2 == 0
    i = torch.arange(d_model // 2, dtype=dtype)
    return 10000.0 ** (-2.0 * i / d_model)


def sinusoidal_pe(max_len: int, d_model: int, dtype=torch.float32) -> torch.Tensor:
    """(max_len, d_model). 짝수 열 sin, 홀수 열 cos (§3.5). 학습 파라미터 없음."""
    pos = torch.arange(max_len, dtype=torch.float64)[:, None]
    ang = pos * pe_frequencies(d_model)[None, :]
    pe = torch.zeros(max_len, d_model, dtype=torch.float64)
    pe[:, 0::2] = torch.sin(ang)
    pe[:, 1::2] = torch.cos(ang)
    return pe.to(dtype)


def shift_matrix(k: int, d_model: int, dtype=torch.float64) -> torch.Tensor:
    """M_k with PE(pos + k) = M_k @ PE(pos) (열벡터 규약). 블록 대각, 블록은 (sin, cos) 쌍에 대한 회전:
        [sin w(p+k)]   [ cos wk  sin wk] [sin wp]
        [cos w(p+k)] = [-sin wk  cos wk] [cos wp]
    pos와 무관하다. M_k M_j = M_{k+j}, M_k^T = M_{-k} (직교, det 1)."""
    w = pe_frequencies(d_model, dtype)
    M = torch.zeros(d_model, d_model, dtype=dtype)
    c, s = torch.cos(k * w), torch.sin(k * w)
    idx = torch.arange(d_model // 2)
    M[2 * idx, 2 * idx] = c
    M[2 * idx, 2 * idx + 1] = s
    M[2 * idx + 1, 2 * idx] = -s
    M[2 * idx + 1, 2 * idx + 1] = c
    return M


# --------------------------------------------------------------------------------------
# 식 (1), §3.2.2
# --------------------------------------------------------------------------------------
def scaled_dot_product_attention(q, k, v, mask=None, scale: bool = True):
    """식 (1). q:(...,Lq,dk) k:(...,Lk,dk) v:(...,Lk,dv). mask: bool, True = 볼 수 있음(F.scaled_dot_product_attention과 같은 규약).
    False인 칸은 softmax 입력을 -inf로 둔다(§3.2.3). 반환: (출력, 가중치 P)."""
    s = q @ k.transpose(-2, -1)
    if scale:
        s = s / math.sqrt(q.shape[-1])
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    p = torch.softmax(s, dim=-1)
    return p @ v, p


class MultiHeadAttention(nn.Module):
    """h개 머리를 한 번의 큰 선형 변환으로 투영하고 나눈다. W_i^Q = w_q.weight[i*dk:(i+1)*dk].T 로 읽는다(논문 방향 d_model x d_k).
    W^O (h*dv x d_model) = w_o.weight.T. 논문은 편향을 쓰지 않는다 -> bias=False 기본."""

    def __init__(self, d_model: int, h: int, d_k: int | None = None, d_v: int | None = None, bias: bool = False):
        super().__init__()
        self.d_model, self.h = d_model, h
        self.d_k = d_k if d_k is not None else d_model // h
        self.d_v = d_v if d_v is not None else d_model // h
        self.w_q = nn.Linear(d_model, h * self.d_k, bias=bias)
        self.w_k = nn.Linear(d_model, h * self.d_k, bias=bias)
        self.w_v = nn.Linear(d_model, h * self.d_v, bias=bias)
        self.w_o = nn.Linear(h * self.d_v, d_model, bias=bias)

    def _split(self, x, d):
        B, L, _ = x.shape
        return x.view(B, L, self.h, d).transpose(1, 2)  # (B,h,L,d)

    def forward(self, q, k, v, mask=None, return_weights: bool = False):
        Q, K, V = self._split(self.w_q(q), self.d_k), self._split(self.w_k(k), self.d_k), self._split(self.w_v(v), self.d_v)
        if mask is not None and mask.dim() == 3:  # (B,Lq,Lk) -> 머리 축 추가
            mask = mask[:, None]
        out, p = scaled_dot_product_attention(Q, K, V, mask)
        B, _, Lq, _ = out.shape
        out = out.transpose(1, 2).reshape(B, Lq, self.h * self.d_v)  # Concat(head_1..head_h)
        out = self.w_o(out)
        return (out, p) if return_weights else out

    def head_weights(self, i: int):
        """머리 i의 (W^Q, W^K, W^V, W^O 블록)을 논문 방향으로 돌려준다."""
        dk, dv = self.d_k, self.d_v
        return (self.w_q.weight[i * dk:(i + 1) * dk].T, self.w_k.weight[i * dk:(i + 1) * dk].T,
                self.w_v.weight[i * dv:(i + 1) * dv].T, self.w_o.weight.T[i * dv:(i + 1) * dv])


class FeedForward(nn.Module):
    """식 (2). 편향 있음."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1, self.w2 = nn.Linear(d_model, d_ff), nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.w2(F.relu(self.w1(x)))


# --------------------------------------------------------------------------------------
# §3.1 층
# --------------------------------------------------------------------------------------
class EncoderLayer(nn.Module):
    """norm_first=False(기본): 논문 그대로 x <- LayerNorm(x + Sublayer(x)) (Post-LN).
    norm_first=True: x <- x + Sublayer(LayerNorm(x)) (Pre-LN, 논문이 아니라 대조용)."""

    def __init__(self, d_model, h, d_ff, norm_first: bool = False):
        super().__init__()
        self.attn, self.ffn = MultiHeadAttention(d_model, h), FeedForward(d_model, d_ff)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.norm_first = norm_first

    def forward(self, x, mask=None):
        if self.norm_first:
            y = self.norm1(x)
            x = x + self.attn(y, y, y, mask)
            return x + self.ffn(self.norm2(x))
        x = self.norm1(x + self.attn(x, x, x, mask))
        return self.norm2(x + self.ffn(x))


class DecoderLayer(nn.Module):
    """하위 층 셋: 가려진 self-attention, 인코더 출력에 대한 attention, FFN. 각각 LayerNorm(x + Sublayer(x))."""

    def __init__(self, d_model, h, d_ff, norm_first: bool = False):
        super().__init__()
        self.self_attn, self.cross_attn = MultiHeadAttention(d_model, h), MultiHeadAttention(d_model, h)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.norm_first = norm_first

    def forward(self, x, memory, self_mask=None, memory_mask=None):
        if self.norm_first:
            y = self.norm1(x)
            x = x + self.self_attn(y, y, y, self_mask)
            x = x + self.cross_attn(self.norm2(x), memory, memory, memory_mask)
            return x + self.ffn(self.norm3(x))
        x = self.norm1(x + self.self_attn(x, x, x, self_mask))
        x = self.norm2(x + self.cross_attn(x, memory, memory, memory_mask))
        return self.norm3(x + self.ffn(x))


def causal_mask(L: int) -> torch.Tensor:
    """(L,L) bool, True = 볼 수 있음. 위치 i는 j <= i 만 본다(§3.2.3)."""
    return torch.tril(torch.ones(L, L, dtype=torch.bool))


class Transformer(nn.Module):
    """인코더-디코더 전체. tie=True면 §3.4처럼 임베딩 행렬 하나가 입력 임베딩(원천·목표)과 softmax 앞 선형 변환을 겸한다.
    tie=False면 세 행렬이 따로다(원천 임베딩, 목표 임베딩, 출력 선형)."""

    def __init__(self, vocab: int, d_model=512, h=8, d_ff=2048, n_layers=6, max_len=512, tie: bool = True, norm_first: bool = False):
        super().__init__()
        self.d_model, self.tie = d_model, tie
        self.src_embed = nn.Embedding(vocab, d_model)
        self.tgt_embed = self.src_embed if tie else nn.Embedding(vocab, d_model)
        self.out_proj = None if tie else nn.Linear(d_model, vocab, bias=False)
        for e in {id(self.src_embed): self.src_embed, id(self.tgt_embed): self.tgt_embed}.values():
            nn.init.normal_(e.weight, 0.0, d_model ** -0.5)
        self.register_buffer("pe", sinusoidal_pe(max_len, d_model), persistent=False)  # 파라미터 아님
        self.enc = nn.ModuleList([EncoderLayer(d_model, h, d_ff, norm_first) for _ in range(n_layers)])
        self.dec = nn.ModuleList([DecoderLayer(d_model, h, d_ff, norm_first) for _ in range(n_layers)])

    def embed(self, emb: nn.Embedding, tokens, use_pe: bool = True):
        x = emb(tokens) * math.sqrt(self.d_model)  # §3.4: 임베딩 층에서 sqrt(d_model)을 곱함
        return x + self.pe[: tokens.shape[1]] if use_pe else x

    def encode(self, src, src_mask=None, use_pe: bool = True):
        x = self.embed(self.src_embed, src, use_pe)
        for layer in self.enc:
            x = layer(x, src_mask)
        return x

    def decode(self, tgt_in, memory, memory_mask=None, use_pe: bool = True):
        x = self.embed(self.tgt_embed, tgt_in, use_pe)
        mask = causal_mask(tgt_in.shape[1])
        for layer in self.dec:
            x = layer(x, memory, mask, memory_mask)
        return x

    def logits(self, h):
        """softmax 앞 선형 변환. 공유 시 임베딩 행렬을 그대로 쓰고 sqrt(d_model)은 곱하지 않는다."""
        return h @ self.tgt_embed.weight.T if self.tie else self.out_proj(h)

    def forward(self, src, tgt_in, src_mask=None, memory_mask=None):
        return self.logits(self.decode(tgt_in, self.encode(src, src_mask), memory_mask))


# --------------------------------------------------------------------------------------
# 파라미터 수
# --------------------------------------------------------------------------------------
def attention_params(d_model, h, d_k, d_v, bias=False):
    n = h * d_model * (2 * d_k + d_v) + h * d_v * d_model
    return n + (h * (2 * d_k + d_v) + d_model if bias else 0)


def count_params(d_model, d_ff, n_layers, vocab, h=8, d_k=None, d_v=None, tie=True, attn_bias=False, embeddings=True):
    """논문 §3, Table 3의 구성(인코더 N층, 디코더 N층)의 파라미터 수를 닫힌 식으로 센다.
      attention: h d_model (2 d_k + d_v) + h d_v d_model   (편향 없음 기본)
      FFN:       2 d_model d_ff + d_ff + d_model
      LayerNorm: 2 d_model (이득과 편향)
      인코더 층 = 어텐션 1 + FFN + LN 2, 디코더 층 = 어텐션 2 + FFN + LN 3
      임베딩:    tie면 vocab * d_model 하나, 아니면 3개(원천, 목표, 출력 선형)
    위치 인코딩은 파라미터가 없다(사인 함수)."""
    d_k = d_k if d_k is not None else d_model // h
    d_v = d_v if d_v is not None else d_model // h
    att = attention_params(d_model, h, d_k, d_v, attn_bias)
    ffn = 2 * d_model * d_ff + d_ff + d_model
    ln = 2 * d_model
    enc = att + ffn + 2 * ln
    dec = 2 * att + ffn + 3 * ln
    total = n_layers * (enc + dec)
    if embeddings:
        total += vocab * d_model * (1 if tie else 3)
    return total
