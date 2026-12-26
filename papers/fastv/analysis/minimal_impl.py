"""FastV(arXiv:2403.06764)의 최소 구현. 학습 없음, 무작위 초기화한 작은 디코더의 순전파(float64, CPU)만 쓴다.

구성
  - TinyDecoder: pre-LN 디코더(RoPE, 다중 헤드, 2행렬 FFN). 논문 4.2절의 층 FLOPs 식(4nd^2 + 2n^2 d + 2ndm)과 같은 구조.
  - fastv_forward: K층까지 전체 토큰, K층 앞에서 이미지 토큰을 순위로 R만큼 버림(drop) 또는 마스크만 함(mask).
    점수는 세 가지: last_row(공식 코드: 마지막 토큰이 이미지 토큰에 준 어텐션의 헤드 평균),
    recv_mean(논문 4.1절 글: 다른 토큰들로부터 받은 평균 어텐션), recv_sum, random(K=0).
  - 정적 KV 캐시 디코딩(prefill에서 한 번 버리고 이후 같은 집합을 봄)과 전체 재계산의 등가성.
  - 식 (5) FLOPs 비율, KV 바이트 산술.

공식 코드(pkunlp-icler/FastV, d165972)의 규칙을 따른다: 층 K 앞에서 층 K-1의 어텐션으로 고르고,
남은 토큰은 원래 위치 번호(position id)를 유지하며, 남길 이미지 토큰 수는 round(N * (1 - R)).
실행: pytest fastv/analysis -q  (수 초, 메모리 100 MB 미만)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

DTYPE = torch.float64


# ------------------------------------------------------------------ FLOPs와 KV 산술 (논문 4.2절)
def layer_flops(n, d, m):
    """층 하나: 4 n d^2 (QKVO) + 2 n^2 d (QK^T와 AV) + 2 n d m (FFN, 2행렬)."""
    return 4 * n * d * d + 2 * n * n * d + 2 * n * d * m


def eq5_ratio(n, n_hat, d, m, T, K):
    """식 (5)의 1 - (감소율) = K층은 n, 나머지 T-K층은 n_hat 토큰."""
    return (K * layer_flops(n, d, m) + (T - K) * layer_flops(n_hat, d, m)) / (T * layer_flops(n, d, m))


def n_keep_image(n_img: int, R: float) -> int:
    """남기는 이미지 토큰 수. 공식 HF 구현과 같이 파이썬 round(은행가 반올림)."""
    return round(n_img * (1 - R))


def kv_tokens_per_layer(n, n_hat, T, K):
    """정적 캐시(prefill에서만 버림)일 때 층별 캐시 토큰 수."""
    return [n] * K + [n_hat] * (T - K)


def kv_bytes(tokens_per_layer, d, bytes_per_el=2):
    """층마다 K와 V 두 텐서(각 토큰당 d 원소)."""
    return sum(2 * t * d * bytes_per_el for t in tokens_per_layer)


# ------------------------------------------------------------------ 모델
def rope(x: torch.Tensor, pos: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """x: [B,H,n,dh], pos: [B,n] 정수 위치. 회전 반분할(rotate-half) 방식."""
    dh = x.shape[-1]
    half = dh // 2
    inv = base ** (-torch.arange(half, dtype=DTYPE) / half)
    ang = pos.to(DTYPE)[:, None, :, None] * inv  # [B,1,n,half]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Layer(nn.Module):
    def __init__(self, d, heads, m, qk_scale=1.0):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.w1, self.w2 = nn.Linear(d, m, bias=False), nn.Linear(m, d, bias=False)
        with torch.no_grad():
            self.wq.weight.mul_(qk_scale)
            self.wk.weight.mul_(qk_scale)

    def _split(self, x):
        B, n, _ = x.shape
        return x.view(B, n, self.h, self.dh).transpose(1, 2)

    def forward(self, h, pos, col_drop=None, past=None, need_attn=False):
        """h: [B,n,d], pos: [B,n]. col_drop: [B,n] bool, True인 열(키)은 모든 질의에서 가려진다(자기 자신 제외 안 함).
        past: (k,v,pos_past) 이전 토큰의 키·값(디코딩용). 반환: h_out, attn 또는 None, (k,v) 이번 토큰들의 키·값."""
        x = self.ln1(h)
        q, k, v = self._split(self.wq(x)), self._split(self.wk(x)), self._split(self.wv(x))
        q, k = rope(q, pos), rope(k, pos)
        k_all, v_all, pos_all = k, v, pos
        if past is not None:
            k_all = torch.cat([past[0], k], dim=2)
            v_all = torch.cat([past[1], v], dim=2)
            pos_all = torch.cat([past[2], pos], dim=1)
        logits = q @ k_all.transpose(-1, -2) / math.sqrt(self.dh)  # [B,H,nq,nk]
        allow = pos[:, :, None] >= pos_all[:, None, :]  # 위치 번호 기준 인과 마스크
        if col_drop is not None:
            allow = allow & ~col_drop[:, None, :]
        logits = logits.masked_fill(~allow[:, None], float("-inf"))
        attn = logits.softmax(-1)
        out = (attn @ v_all).transpose(1, 2).reshape(h.shape[0], h.shape[1], -1)
        h = h + self.wo(out)
        h = h + self.w2(torch.nn.functional.gelu(self.w1(self.ln2(h))))
        return h, (attn if need_attn else None), (k, v)


class TinyDecoder(nn.Module):
    def __init__(self, d=64, heads=4, m=128, T=6, seed=0, qk_scale=1.0):
        super().__init__()
        torch.manual_seed(seed)
        self.d, self.m, self.T = d, m, T
        self.layers = nn.ModuleList(Layer(d, heads, m, qk_scale) for _ in range(T))
        self.to(DTYPE)
        self.eval()


# ------------------------------------------------------------------ 점수와 선택
def scores_from_attn(attn: torch.Tensor, s0: int, s1: int, kind: str) -> torch.Tensor:
    """attn: [B,H,n,n] (층 K-1의 어텐션). 이미지 토큰 [s0,s1)의 점수 [B,N]."""
    a = attn.mean(1)  # 헤드 평균 [B,n,n]
    n = a.shape[-1]
    if kind == "last_row":  # 공식 코드: 마지막 토큰 행
        return a[:, -1, s0:s1]
    col_sum = a.sum(1)  # 열 합: 모든 질의가 그 토큰에 준 어텐션 [B,n]
    if kind == "recv_sum":
        return col_sum[:, s0:s1]
    if kind == "recv_mean":  # 그 토큰을 볼 수 있는 질의(위치 j..n-1) 수로 나눔
        cnt = (n - torch.arange(n, dtype=DTYPE)).clamp(min=1)
        return (col_sum / cnt)[:, s0:s1]
    raise ValueError(kind)


def select_topk_stable(score: torch.Tensor, k: int) -> torch.Tensor:
    """점수 내림차순 상위 k개의 인덱스(오름차순 정렬해 반환). 동률은 앞 인덱스를 먼저 남긴다(결정적).
    torch.topk는 동률 처리가 정해져 있지 않아 쓰지 않는다. score: [B,N]."""
    order = torch.argsort(-score, dim=-1, stable=True)[:, :k]
    return order.sort(dim=-1).values


@dataclass
class Result:
    h: torch.Tensor  # 마지막 층 출력 (drop이면 남은 토큰만)
    keep: torch.Tensor | None  # 남은 전체 인덱스 [B,n_keep] (원래 좌표), full이면 None
    tokens_per_layer: list
    flops: int
    cache: list | None = None  # 층별 (k,v,pos) (정적 KV 디코딩용)
    drop_mask: torch.Tensor | None = None  # [B,n] 버려진 토큰 True


def fastv_forward(model: TinyDecoder, x, s0, s1, K, R, score="last_row", mode="drop",
                  pos_mode="orig", seed=0, keep_cache=False, forced_keep=None) -> Result:
    """x: [B,n,d] 입력 임베딩, 이미지 토큰은 [s0,s1). K층을 전부 돌린 뒤 층 K 앞에서 버린다.
    K=0이면 순위 대신 무작위(논문 4.1절)이고 seed로 결정된다.
    mode: 'full'(버리지 않음), 'drop'(물리적으로 제거), 'mask'(제거하지 않고 열만 가림).
    forced_keep: 주어지면 점수 계산 대신 이 이미지 인덱스(원래 좌표)를 쓴다."""
    B, n, d = x.shape
    N = s1 - s0
    assert s0 >= 1, "시스템 토큰이 하나 이상 있어야 버려진 행이 모두 가려지는 일이 없다"
    pos = torch.arange(n).expand(B, n).clone()
    h = x
    col_drop = None
    tokens, cache = [], ([] if keep_cache else None)
    keep_idx = None
    drop_mask = torch.zeros(B, n, dtype=torch.bool)
    attn_prev = None
    for l, layer in enumerate(model.layers):
        if mode != "full" and l == K:
            if forced_keep is not None:
                keep_img = forced_keep
            elif K == 0:
                gen = torch.Generator().manual_seed(seed)
                sc = torch.rand(B, N, generator=gen, dtype=DTYPE)
                keep_img = s0 + select_topk_stable(sc, n_keep_image(N, R))
            else:
                sc = scores_from_attn(attn_prev, s0, s1, score)
                keep_img = s0 + select_topk_stable(sc, n_keep_image(N, R))
            before = torch.arange(s0).expand(B, s0)
            after = torch.arange(s1, n).expand(B, n - s1)
            keep_idx = torch.cat([before, keep_img, after], dim=1).sort(dim=1).values
            drop_mask = torch.ones(B, n, dtype=torch.bool)
            drop_mask.scatter_(1, keep_idx, False)
            if mode == "drop":
                h = h.gather(1, keep_idx[:, :, None].expand(-1, -1, d))
                pos = keep_idx.clone() if pos_mode == "orig" else torch.arange(keep_idx.shape[1]).expand(B, -1).clone()
            else:
                col_drop = drop_mask
        need = (l == K - 1) and mode != "full"
        h, a, (k, v) = layer(h, pos, col_drop=col_drop, need_attn=need)
        if need:
            attn_prev = a
        tokens.append(int(h.shape[1]) - (int(drop_mask[0].sum()) if mode == "mask" else 0))
        if keep_cache:
            cache.append((k, v, pos))
    flops = sum(layer_flops(t, model.d, model.m) for t in tokens)
    return Result(h=h, keep=keep_idx, tokens_per_layer=tokens, flops=flops, cache=cache,
                  drop_mask=drop_mask if mode != "full" else None)


def full_pass(model: TinyDecoder, h, pos, col_drop=None, K=0):
    """참조 계산: 층 K부터 col_drop 열을 가리는 전체 재계산(토큰 제거 없음)."""
    for l, layer in enumerate(model.layers):
        h, _, _ = layer(h, pos, col_drop=col_drop if l >= K else None)
    return h


def decode_step(model: TinyDecoder, h_new, pos_new, cache):
    """정적 KV 캐시 한 스텝. cache[l] = (k,v,pos) 이전 토큰(층 K 이후는 남은 토큰뿐). 캐시를 갱신한다."""
    h = h_new
    for l, layer in enumerate(model.layers):
        h, _, (k, v) = layer(h, pos_new, past=cache[l])
        pk, pv, pp = cache[l]
        cache[l] = (torch.cat([pk, k], 2), torch.cat([pv, v], 2), torch.cat([pp, pos_new], 1))
    return h
