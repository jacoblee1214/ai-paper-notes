"""GQA(Ainslie et al., EMNLP 2023, arXiv:2305.13245) 최소 구현. 학습 없음, 무작위 초기화, CPU 순전파만.

한 함수가 그룹 수 G로 MHA(G=H), GQA(1<G<H), MQA(G=1)를 모두 낸다(§2.2).
  - attention_repeat_kv : K, V를 그룹 안의 head 수만큼 반복해 MHA 식으로 계산(HF의 repeat_kv와 같은 발상)
  - attention_grouped   : 그룹마다 따로 계산(반복 없음). 두 방식은 같은 값을 내야 한다.
  - mha_to_gqa          : MHA 체크포인트의 K, V 투영을 그룹별로 합친다(§2.1). mean / first / random
  - KV 캐시와 디코딩 바이트 산술
head h는 그룹 h // (H // G)에 속한다(연속 head가 한 그룹).
"""
import math
from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------- 핵심 연산
def _causal_mask(Tq: int, Tk: int, device=None) -> torch.Tensor:
    """질의 i가 키 j <= i + (Tk - Tq)만 보게 한다(캐시가 앞에 있을 때도 맞음)."""
    i = torch.arange(Tq, device=device)[:, None] + (Tk - Tq)
    j = torch.arange(Tk, device=device)[None, :]
    return j <= i


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """(B, G, T, dh) -> (B, G * n_rep, T, dh). head h가 그룹 h // n_rep의 값을 보도록 반복."""
    return x.repeat_interleave(n_rep, dim=1)


def attention_repeat_kv(q, k, v, causal=True):
    """q: (B,H,Tq,dh), k,v: (B,G,Tk,dh). K, V를 반복해 일반 MHA 식으로 계산."""
    B, H, Tq, dh = q.shape
    G, Tk = k.shape[1], k.shape[2]
    assert H % G == 0
    k, v = repeat_kv(k, H // G), repeat_kv(v, H // G)
    s = q @ k.transpose(-1, -2) / math.sqrt(dh)
    if causal:
        s = s.masked_fill(~_causal_mask(Tq, Tk, q.device), float("-inf"))
    return torch.softmax(s, dim=-1) @ v


def attention_grouped(q, k, v, causal=True):
    """그룹마다 명시적으로 계산. 그룹 g의 m = H/G개 질의 head가 K_g, V_g 하나를 공유한다."""
    B, H, Tq, dh = q.shape
    G, Tk = k.shape[1], k.shape[2]
    assert H % G == 0
    m = H // G
    mask = _causal_mask(Tq, Tk, q.device) if causal else None
    outs = []
    for g in range(G):
        qg = q[:, g * m:(g + 1) * m]                    # (B, m, Tq, dh)
        s = qg @ k[:, g:g + 1].transpose(-1, -2) / math.sqrt(dh)  # K_g는 m개 head에 방송
        if mask is not None:
            s = s.masked_fill(~mask, float("-inf"))
        outs.append(torch.softmax(s, dim=-1) @ v[:, g:g + 1])
    return torch.cat(outs, dim=1)


# ---------------------------------------------------------------- 모듈
class GQAAttention(nn.Module):
    """decoder self-attention 한 층. H개 질의 head, G개 KV head. 편향 없음. 무작위 초기화."""

    def __init__(self, d_model: int, n_heads: int, n_groups: int, d_head: Optional[int] = None, seed: int = 0):
        super().__init__()
        assert n_heads % n_groups == 0
        self.d_model, self.H, self.G = d_model, n_heads, n_groups
        self.dh = d_head or d_model // n_heads
        g = torch.Generator().manual_seed(seed)
        s = 1.0 / math.sqrt(d_model)
        self.Wq = nn.Parameter(torch.randn(d_model, self.H * self.dh, generator=g) * s)
        self.Wk = nn.Parameter(torch.randn(d_model, self.G * self.dh, generator=g) * s)
        self.Wv = nn.Parameter(torch.randn(d_model, self.G * self.dh, generator=g) * s)
        self.Wo = nn.Parameter(torch.randn(self.H * self.dh, d_model, generator=g) * s)

    def project_kv(self, x):
        B, T, _ = x.shape
        k = (x @ self.Wk).view(B, T, self.G, self.dh).transpose(1, 2)
        v = (x @ self.Wv).view(B, T, self.G, self.dh).transpose(1, 2)
        return k, v

    def project_q(self, x):
        B, T, _ = x.shape
        return (x @ self.Wq).view(B, T, self.H, self.dh).transpose(1, 2)

    def forward(self, x, impl="repeat", causal=True, cache=None):
        """cache가 주어지면 (k, v) 캐시 뒤에 새 토큰의 k, v를 붙이고 갱신된 캐시를 함께 돌려준다."""
        q = self.project_q(x)
        k, v = self.project_kv(x)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        fn = attention_repeat_kv if impl == "repeat" else attention_grouped
        o = fn(q, k, v, causal=causal)
        B, _, T, _ = o.shape
        y = o.transpose(1, 2).reshape(B, T, self.H * self.dh) @ self.Wo
        return (y, (k, v)) if cache is not None else y

    @torch.no_grad()
    def decode(self, x, impl="repeat"):
        """토큰을 한 개씩 넣어 KV 캐시로 디코딩한 출력 (B, T, d). 전체 한 번 계산과 같아야 한다."""
        B, T, _ = x.shape
        cache = (x.new_zeros(B, self.G, 0, self.dh), x.new_zeros(B, self.G, 0, self.dh))
        ys = []
        for t in range(T):
            y, cache = self.forward(x[:, t:t + 1], impl=impl, causal=True, cache=cache)
            ys.append(y)
        self.last_cache = cache
        return torch.cat(ys, dim=1)


# ---------------------------------------------------------------- 체크포인트 변환 (§2.1)
def mha_to_gqa(Wk: torch.Tensor, Wv: torch.Tensor, n_heads: int, n_groups: int, method: str = "mean",
               generator: Optional[torch.Generator] = None):
    """MHA의 K, V 투영 (d, H*dh)를 그룹별 (d, G*dh)로 바꾼다.

    mean   : 그룹 안 head의 투영 행렬을 평균(논문의 방식)
    first  : 그룹의 첫 head를 선택(논문은 MQA의 'selecting a single head'. GQA에서는 그룹마다 첫 head로 해석)
    random : 같은 크기·표준편차의 새 무작위 행렬(논문의 'randomly initializing from scratch')
    """
    d = Wk.shape[0]
    H, G = n_heads, n_groups
    assert H % G == 0
    m, dh = H // G, Wk.shape[1] // H

    def conv(W):
        W4 = W.view(d, G, m, dh)
        if method == "mean":
            return W4.mean(dim=2).reshape(d, G * dh)
        if method == "first":
            return W4[:, :, 0, :].reshape(d, G * dh)
        if method == "random":
            return torch.randn(d, G * dh, generator=generator) * W.std()
        raise ValueError(method)

    return conv(Wk), conv(Wv)


def gqa_to_mha_weights(Wk: torch.Tensor, Wv: torch.Tensor, n_heads: int, n_groups: int):
    """G개 KV head의 투영을 H개로 타일링(그룹 안 head가 같은 가중치). MHA 가중치 모양."""
    d = Wk.shape[0]
    m, dh = n_heads // n_groups, Wk.shape[1] // n_groups

    def tile(W):
        return W.view(d, n_groups, 1, dh).expand(d, n_groups, m, dh).reshape(d, n_heads * dh)

    return tile(Wk), tile(Wv)


def make_gqa_from_mha(mha: GQAAttention, n_groups: int, method="mean", generator=None) -> GQAAttention:
    """MHA 모듈(G=H)에서 G개 그룹의 GQA 모듈을 만든다. Wq, Wo는 그대로."""
    assert mha.G == mha.H
    out = GQAAttention(mha.d_model, mha.H, n_groups, mha.dh)
    Wk, Wv = mha_to_gqa(mha.Wk.data, mha.Wv.data, mha.H, n_groups, method, generator)
    out.Wq.data.copy_(mha.Wq.data)
    out.Wo.data.copy_(mha.Wo.data)
    out.Wk.data = Wk.clone()
    out.Wv.data = Wv.clone()
    return out


# ---------------------------------------------------------------- 산술
def kv_cache_elems_per_token(n_layers: int, n_kv_heads: int, d_head: int) -> int:
    """토큰 하나당 캐시 원소 수 = 2(K, V) * 층 * KV head * head 차원."""
    return 2 * n_layers * n_kv_heads * d_head


def kv_cache_bytes(n_layers, n_kv_heads, d_head, seq_len, batch=1, bytes_per_elem=2) -> int:
    return kv_cache_elems_per_token(n_layers, n_kv_heads, d_head) * seq_len * batch * bytes_per_elem


def llama_style_params(hidden, layers, heads, kv_heads, head_dim, ffn, vocab, qkv_bias=False, tied=False) -> int:
    """Llama·Mistral·Qwen2 계열(SwiGLU, RMSNorm) 파라미터 수. config 값만으로 센다."""
    q = hidden * heads * head_dim
    kv = 2 * hidden * kv_heads * head_dim
    o = heads * head_dim * hidden
    attn = q + kv + o + ((heads + 2 * kv_heads) * head_dim if qkv_bias else 0)
    mlp = 3 * hidden * ffn
    norms = 2 * hidden
    emb = vocab * hidden * (1 if tied else 2)
    return layers * (attn + mlp + norms) + emb + hidden


def decode_step_time_ratio(r_kv_over_w: float, n_heads: int, n_groups: int) -> float:
    """MHA 대비 GQA-G의 디코딩 한 걸음 시간 비 (메모리 대역폭만 고려한 모델).

    한 걸음에 읽는 바이트 = W(가중치) + B*KV_MHA * G/H.  r = B*KV_MHA / W 로 두면
    T(G) / T(H) = (1 + r G/H) / (1 + r).
    """
    return (1 + r_kv_over_w * n_groups / n_heads) / (1 + r_kv_over_w)
