"""H2O(arXiv:2306.14048)의 최소 구현. 학습 없음, 무작위 초기화한 작은 디코더의 순전파(float64, CPU)만 쓴다.

구성
  - TinyDecoder: pre-LN 디코더(RoPE, 다중 헤드, 2행렬 FFN). 입력은 무작위 벡터(어휘 없음).
  - CompactCache: 헤드마다 따로 KV를 버리는 실제 축출판. 예산 k = (heavy hitter 수) + (최근 창 r).
    prefill은 전체 어텐션으로 계산한 뒤 열 합 점수로 한 번에 고르고(논문 부록 A의 select),
    디코딩은 매 스텝 어텐션을 계산한 뒤 점수를 누적하고 한 개를 버린다(알고리즘 1, 2의 축출 규칙).
  - MaskedCache: 같은 규칙을 "전체 길이 버퍼 + 살아 있음 마스크"로 따로 구현한 기준(논문 정의 2.2: 버려진 항은 0으로 두고
    정규화에서 뺀다). CompactCache와 출력·남은 위치가 같아야 한다.
  - 점수 정의 세 가지: accum(누적 어텐션, 공식 코드와 본문), instant(알고리즘 1 줄 10을 글자 그대로: 이번 스텝 행만),
    mean(누적을 관찰 횟수로 나눈 평균, 부록 B.2의 "averaged attention score").
  - KV 바이트 산술, 부분 모듈러 성질 확인 도구, 어텐션 희소성 정의의 최악 꼬리 질량, 버려진 질량과 출력 오차의 항등식.

공식 코드(FMInference/H2O, ac75c2a)의 utils_real_drop/H2OKVCache_LayerWise와 같은 규칙이다:
  어텐션은 (캐시 + 새 토큰)에 대해 계산하고(새 토큰 자기 자신 포함), 점수를 누적한 뒤 예산 초과분을 버린다.
  최근 r개는 항상 남기고, 나머지에서 점수 상위 (k - r)개를 남긴다. 키는 원래 위치로 RoPE를 걸어 저장하므로
  축출해도 위치 번호는 바뀌지 않는다. 동률이면 오래된 토큰을 남긴다(공식 코드의 torch.topk는 동률 규칙이 정해져 있지 않다).
실행: pytest h2o_kv/analysis -q  (수 초, 메모리 100 MB 미만)
"""
from __future__ import annotations

import itertools
import math

import torch
import torch.nn as nn

DTYPE = torch.float64
MODES = ("accum", "instant", "mean")


# ------------------------------------------------------------------ 모델
def rope(x: torch.Tensor, pos: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """x: [B,H,n,dh], pos: [n] 정수 위치. 회전 반분할 방식."""
    half = x.shape[-1] // 2
    inv = base ** (-torch.arange(half, dtype=DTYPE) / half)
    ang = pos.to(DTYPE)[None, None, :, None] * inv
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def ln(x):
    return torch.nn.functional.layer_norm(x, x.shape[-1:])


class TinyDecoder(nn.Module):
    def __init__(self, n_layers=2, d=32, heads=4, ff=64, seed=0, qk_scale=3.0, zero_q=False):
        super().__init__()
        assert d % heads == 0
        self.d, self.h, self.dh, self.nl = d, heads, d // heads, n_layers
        g = torch.Generator().manual_seed(seed)

        def w(a, b, s=1.0):
            return nn.Parameter(torch.randn(a, b, generator=g, dtype=DTYPE) * s / math.sqrt(a), requires_grad=False)

        self.p = nn.ParameterList()
        for _ in range(n_layers):
            wq = w(d, d, qk_scale)
            if zero_q:  # 질의가 0이면 모든 로짓이 0이라 어텐션이 균등하다(닫힌 식 검증용)
                wq = nn.Parameter(torch.zeros(d, d, dtype=DTYPE), requires_grad=False)
            for t in (wq, w(d, d, qk_scale), w(d, d), w(d, d), w(d, ff), w(ff, d)):
                self.p.append(t)

    def layer(self, l):
        return self.p[6 * l: 6 * l + 6]  # wq, wk, wv, wo, w1, w2

    def qkv(self, l, a, pos):
        wq, wk, wv = self.layer(l)[:3]
        B, n, _ = a.shape

        def sp(t):
            return t.view(B, n, self.h, self.dh).transpose(1, 2)

        return rope(sp(a @ wq), pos), rope(sp(a @ wk), pos), sp(a @ wv)

    def finish(self, l, h, o):
        """o: [B,H,n,dh] 어텐션 출력 -> 잔차와 FFN."""
        wo, w1, w2 = self.layer(l)[3:]
        B, _, n, _ = o.shape
        h = h + o.transpose(1, 2).reshape(B, n, self.d) @ wo
        return h + torch.relu(ln(h) @ w1) @ w2


def _causal_probs(q, k):
    n = q.shape[2]
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), float("-inf"))
    return torch.softmax(s, dim=-1)


def dense_forward(model, x):
    """전체 KV를 쓰는 기준 순전파."""
    h, pos = x, torch.arange(x.shape[1])
    for l in range(model.nl):
        q, k, v = model.qkv(l, ln(h), pos)
        h = model.finish(l, h, _causal_probs(q, k) @ v)
    return h


# ------------------------------------------------------------------ 점수와 축출 규칙
def policy_score(mode, acc, last, pos, t):
    """acc: 누적 어텐션, last: 가장 최근 질의 행, pos: 원래 위치, t: 현재 위치."""
    if mode == "accum":
        return acc
    if mode == "instant":
        return last
    if mode == "mean":
        return acc / (t - pos + 1).to(DTYPE)
    raise ValueError(mode)


class CompactCache:
    """헤드마다 같은 크기(budget)의 KV를 위치 순서대로 들고 있다. 헤드마다 다른 토큰이 남을 수 있다."""

    def __init__(self, budget, recent, mode="accum"):
        assert 0 <= recent <= budget and mode in MODES
        self.budget, self.r, self.mode = budget, recent, mode

    def prefill(self, k, v, probs):
        B, H, P, _ = k.shape
        self.k, self.v = k, v
        self.pos = torch.arange(P).expand(B, H, P).clone()
        self.acc = probs.sum(2)                      # 열 합: 각 토큰이 prompt 질의들에게서 받은 어텐션
        self.last = probs[:, :, -1, :].clone()
        self.t = P - 1
        self._evict()

    def step(self, q, k, v, t):
        B, H = k.shape[:2]
        self.k, self.v = torch.cat([self.k, k], 2), torch.cat([self.v, v], 2)
        self.pos = torch.cat([self.pos, torch.full((B, H, 1), t)], 2)
        self.acc = torch.cat([self.acc, torch.zeros(B, H, 1, dtype=DTYPE)], 2)
        probs = torch.softmax(q @ self.k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1)  # [B,H,1,n+1]
        out = probs @ self.v
        self.acc = self.acc + probs[:, :, 0, :]
        self.last = probs[:, :, 0, :].clone()
        self.t = t
        self._evict()
        return out

    def _evict(self):
        n = self.k.shape[2]
        if n <= self.budget:
            return
        B, H, _, dh = self.k.shape
        hh, cand = self.budget - self.r, n - self.r      # 최근 r개는 항상 남기고 앞 cand개에서 hh개를 고른다
        s = policy_score(self.mode, self.acc, self.last, self.pos, self.t)[..., :cand]
        order = torch.sort(s, dim=-1, descending=True, stable=True).indices[..., :hh]
        keep = torch.cat([order.sort(dim=-1).values, torch.arange(cand, n).expand(B, H, self.r)], dim=-1)
        g = keep.unsqueeze(-1).expand(B, H, keep.shape[-1], dh)
        self.k, self.v = self.k.gather(2, g), self.v.gather(2, g)
        self.pos, self.acc, self.last = (x.gather(2, keep) for x in (self.pos, self.acc, self.last))

    def positions(self):
        return self.pos

    def scores(self):
        return self.acc


class MaskedCache:
    """전체 길이 버퍼와 alive 마스크로 같은 규칙을 구현한 기준(정의 2.2)."""

    def __init__(self, budget, recent, mode="accum", total=None):
        assert 0 <= recent <= budget and mode in MODES
        self.budget, self.r, self.mode, self.total = budget, recent, mode, total

    def prefill(self, k, v, probs):
        B, H, P, dh = k.shape
        T = self.total
        self.K = torch.zeros(B, H, T, dh, dtype=DTYPE)
        self.V = torch.zeros(B, H, T, dh, dtype=DTYPE)
        self.K[:, :, :P], self.V[:, :, :P] = k, v
        self.alive = torch.zeros(B, H, T, dtype=torch.bool)
        self.alive[:, :, :P] = True
        self.acc = torch.zeros(B, H, T, dtype=DTYPE)
        self.last = torch.zeros(B, H, T, dtype=DTYPE)
        self.acc[:, :, :P] = probs.sum(2)
        self.last[:, :, :P] = probs[:, :, -1, :]
        self.t = P - 1
        self._evict()

    def step(self, q, k, v, t):
        self.K[:, :, t], self.V[:, :, t] = k[:, :, 0], v[:, :, 0]
        self.alive[:, :, t] = True
        s = (q @ self.K.transpose(-1, -2) / math.sqrt(q.shape[-1])).masked_fill(~self.alive[:, :, None, :], float("-inf"))
        probs = torch.softmax(s, dim=-1)                 # 버려진 항은 정확히 0, 정규화에서도 빠진다
        out = probs @ self.V
        self.acc = self.acc + probs[:, :, 0, :]
        self.last = probs[:, :, 0, :].clone()
        self.t = t
        self._evict()
        return out

    def _evict(self):
        n = int(self.alive[0, 0].sum())
        if n <= self.budget:
            return
        B, H, T = self.alive.shape
        pos = torch.arange(T).expand(B, H, T)
        recent = self.alive & (pos > self.t - self.r)
        cand = self.alive & ~recent
        s = policy_score(self.mode, self.acc, self.last, pos, self.t).masked_fill(~cand, float("-inf"))
        top = torch.sort(s, dim=-1, descending=True, stable=True).indices[..., : self.budget - self.r]
        keep = torch.zeros_like(self.alive).scatter(-1, top, True) & cand
        self.alive = keep | recent

    def positions(self):
        B, H, T = self.alive.shape
        return torch.arange(T).expand(B, H, T)[self.alive].view(B, H, -1)

    def scores(self):
        return self.acc[self.alive].view(self.alive.shape[0], self.alive.shape[1], -1)


def cached_forward(model, x, n_prompt, make_cache, record=False):
    """prompt n_prompt개는 전체 어텐션으로 prefill하고 캐시를 한 번 고른 뒤, 나머지는 한 토큰씩 디코딩한다(교사 강제).
    반환: 출력 [B,T,d], 층별 캐시, (record이면) 스텝별·층별 남은 위치 목록."""
    B, T, _ = x.shape
    caches = [make_cache() for _ in range(model.nl)]
    h, pos = x[:, :n_prompt], torch.arange(n_prompt)
    for l in range(model.nl):
        q, k, v = model.qkv(l, ln(h), pos)
        probs = _causal_probs(q, k)
        caches[l].prefill(k, v, probs)
        h = model.finish(l, h, probs @ v)
    outs, hist = [h], []
    for t in range(n_prompt, T):
        h = x[:, t:t + 1]
        for l in range(model.nl):
            q, k, v = model.qkv(l, ln(h), torch.tensor([t]))
            h = model.finish(l, h, caches[l].step(q, k, v, t))
        outs.append(h)
        if record:
            hist.append([c.positions().clone() for c in caches])
    return torch.cat(outs, 1), caches, hist


# ------------------------------------------------------------------ KV 메모리 산술
MODEL_SHAPES = {  # 층 수, 은닉 차원, 헤드 수 (다중 헤드 어텐션이라 KV 차원 = 은닉 차원)
    "opt-6.7b": dict(L=32, d=4096, H=32),
    "opt-13b": dict(L=40, d=5120, H=40),
    "opt-30b": dict(L=48, d=7168, H=56),
    "llama-7b": dict(L=32, d=4096, H=32),
}


def kv_bytes(L, d, tokens, batch=1, bytes_per_el=2):
    """K와 V 두 텐서: 2 * L * d * tokens * batch * bytes."""
    return 2 * L * d * tokens * batch * bytes_per_el


def flexgen_cache_tokens(prompt_len, hh_ratio):
    """공식 FlexGen 구현: hh_k = int(prompt_len * hh_ratio), 캐시 = heavy hitter hh_k + 최근 hh_k = 2 hh_k 토큰."""
    return 2 * int(prompt_len * hh_ratio)


# ------------------------------------------------------------------ 이론 검산 도구
def sparsity_worst_tail_mass(n, frac_below=0.95, tau=0.01):
    """그림 2(a)의 희소성 정의(행 최댓값의 tau배 미만인 원소의 비율)가 frac_below일 때,
    '상위 (1-frac_below) n개가 아닌' 원소들이 가질 수 있는 질량 비율의 최댓값.
    최악: 최댓값 원소 1개 = a_max, 나머지 상위 원소는 tau*a_max 바로 위, 꼬리 원소는 tau*a_max 바로 아래."""
    n_tail = frac_below * n
    n_top = n - n_tail
    top = 1.0 + max(n_top - 1.0, 0.0) * tau
    tail = n_tail * tau
    return tail / (tail + top)


def evicted_error(probs, V, evict):
    """어텐션 행 probs [n], 값 V [n,dh], 버릴 인덱스 evict. 정규화를 다시 한 뒤의 출력 오차.
    반환 (o, o_tilde, m_E, bound) : o - o_tilde = m_E (mean_E - mean_S), ||o - o_tilde|| <= 2 m_E max||v||."""
    n = probs.shape[0]
    mask = torch.zeros(n, dtype=torch.bool)
    mask[evict] = True
    o = probs @ V
    p_s = probs[~mask] / probs[~mask].sum()
    o_t = p_s @ V[~mask]
    m_e = probs[mask].sum()
    return o, o_t, m_e, 2 * m_e * V.norm(dim=-1).max()


def subsets(n):
    return [frozenset(c) for r in range(n + 1) for c in itertools.combinations(range(n), r)]


def is_submodular(f, n):
    """모든 X ⊂ Y, x ∉ Y에서 f(X+x)-f(X) >= f(Y+x)-f(Y) (수치 허용 1e-12)."""
    S = subsets(n)
    for X in S:
        for Y in S:
            if X < Y:
                for x in range(n):
                    if x not in Y and f(X | {x}) - f(X) < f(Y | {x}) - f(Y) - 1e-12:
                        return False
    return True


def best_subset(f, n, k):
    return max((f(frozenset(c)), c) for c in itertools.combinations(range(n), k))


def greedy_subset(f, n, k):
    S = frozenset()
    for _ in range(k):
        S = S | {max((x for x in range(n) if x not in S), key=lambda x: f(S | {x}))}
    return f(S), S
