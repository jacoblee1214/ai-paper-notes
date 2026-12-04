"""GPT-3 논문(arXiv:2005.14165)의 공개 수치를 다시 계산하는 최소 구현.

학습도 추론도 하지 않는다. 다루는 것은 네 가지다.
  1. 파라미터 수: 닫힌 식(12 L d^2 + 임베딩)과 meta 장치의 torch 모듈 개수 세기(메모리 0)
  2. 학습 계산량: 6ND, petaflop/s-day 환산, 어텐션 항의 비중
  3. 멱법칙 L = a C^-b 적합(Huber 손실 + L-BFGS)과 블록 부트스트랩 구간
  4. 문항 수 표본 오차: 이항 SE, Wilson 구간, 두 비율의 z, 깨끗한 부분집합 대 전체의 차이 SE
"""
import math

import numpy as np
from scipy.optimize import minimize

PF_DAY = 1e15 * 86400  # petaflop/s-day = 8.64e19 flop
VOCAB = 50257  # GPT-2 BPE 어휘
N_CTX = 2048

# 표 2.1 그대로 (n_params는 논문 표기, 단위 개). 13B의 d_model 5140은 표 그대로 옮긴 값이다.
TABLE_2_1 = {
    "Small": dict(n_layer=12, d_model=768, n_heads=12, d_head=64, batch_tokens=0.5e6, lr=6.0e-4, n_params=125e6),
    "Medium": dict(n_layer=24, d_model=1024, n_heads=16, d_head=64, batch_tokens=0.5e6, lr=3.0e-4, n_params=350e6),
    "Large": dict(n_layer=24, d_model=1536, n_heads=16, d_head=96, batch_tokens=0.5e6, lr=2.5e-4, n_params=760e6),
    "XL": dict(n_layer=24, d_model=2048, n_heads=24, d_head=128, batch_tokens=1e6, lr=2.0e-4, n_params=1.3e9),
    "2.7B": dict(n_layer=32, d_model=2560, n_heads=32, d_head=80, batch_tokens=1e6, lr=1.6e-4, n_params=2.7e9),
    "6.7B": dict(n_layer=32, d_model=4096, n_heads=32, d_head=128, batch_tokens=2e6, lr=1.2e-4, n_params=6.7e9),
    "13B": dict(n_layer=40, d_model=5140, n_heads=40, d_head=128, batch_tokens=2e6, lr=1.0e-4, n_params=13.0e9),
    "175B": dict(n_layer=96, d_model=12288, n_heads=96, d_head=128, batch_tokens=3.2e6, lr=0.6e-4, n_params=175.0e9),
}


# ---------------------------------------------------------------- 1. 파라미터 수
def n_params_approx(n_layer, d_model):
    """비임베딩 파라미터의 근사: 12 L d^2 (어텐션 4d^2 + MLP 8d^2)."""
    return 12 * n_layer * d_model ** 2


def n_params_exact(n_layer, d_model, vocab=VOCAB, n_ctx=N_CTX, d_ff_mult=4, tied_head=True):
    """GPT-2 구조의 정확한 개수(편향, LayerNorm, 학습형 위치 임베딩 포함).

    층마다: qkv 3d^2+3d, 출력 d^2+d, MLP 2*m*d^2 + (m+1)d, LayerNorm 2개 4d.
    """
    m = d_ff_mult
    per_layer = (4 * d_model ** 2 + 4 * d_model) + (2 * m * d_model ** 2 + (m + 1) * d_model) + 4 * d_model
    total = n_layer * per_layer + 2 * d_model  # 마지막 LayerNorm
    total += vocab * d_model + n_ctx * d_model  # 토큰 + 위치 임베딩
    if not tied_head:
        total += vocab * d_model
    return total


def n_nonembed_exact(n_layer, d_model, d_ff_mult=4):
    return n_params_exact(n_layer, d_model, vocab=0, n_ctx=0, d_ff_mult=d_ff_mult)


def count_params_torch(n_layer, d_model, vocab=VOCAB, n_ctx=N_CTX):
    """meta 장치에 GPT-2 모양의 모듈을 만들어 parameter 개수를 센다(메모리를 쓰지 않는다)."""
    import torch
    import torch.nn as nn

    with torch.device("meta"):
        mods = [nn.Embedding(vocab, d_model), nn.Embedding(n_ctx, d_model), nn.LayerNorm(d_model)]
        for _ in range(n_layer):
            mods += [nn.LayerNorm(d_model), nn.Linear(d_model, 3 * d_model), nn.Linear(d_model, d_model),
                     nn.LayerNorm(d_model), nn.Linear(d_model, 4 * d_model), nn.Linear(4 * d_model, d_model)]
    return sum(p.numel() for m in mods for p in m.parameters())


# ---------------------------------------------------------------- 2. 계산량
def train_flops(n_params, tokens, flops_per_param_token=6):
    """학습 계산량 C = 6 N D (순전파 2 + 역전파 4, 어텐션 항 제외)."""
    return flops_per_param_token * n_params * tokens


def to_pf_days(flops):
    return flops / PF_DAY


def attention_flops_ratio(n_layer, d_model, n_ctx, n_params):
    """어텐션 점수 항(Kaplan 식: 층당 토큰당 2*n_ctx*d_attn 순전파, 학습은 3배)을 6N에 대한 비로 준다."""
    return (6 * n_layer * n_ctx * d_model) / (6 * n_params)


# ---------------------------------------------------------------- 3. 멱법칙 적합
def _huber(r, delta):
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * r ** 2, delta * (a - 0.5 * delta))


def fit_power_law(C, L, delta=None, fixed_exponent=None):
    """L = a C^-b 를 log-log 공간에서 적합한다. delta가 None이면 최소제곱(닫힌 해), 아니면 Huber + L-BFGS-B.

    반환: (a, b). fixed_exponent를 주면 b를 고정하고 a만 적합한다(로그 잔차 평균).
    """
    x = np.log(np.asarray(C, float))
    y = np.log(np.asarray(L, float))
    if fixed_exponent is not None:
        return float(np.exp(np.mean(y + fixed_exponent * x))), float(fixed_exponent)
    A = np.vstack([np.ones_like(x), -x]).T
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    if delta is None:
        return float(np.exp(sol[0])), float(sol[1])
    f = lambda p: float(np.sum(_huber(y - (p[0] - p[1] * x), delta)))
    res = minimize(f, sol, method="L-BFGS-B")
    return float(np.exp(res.x[0])), float(res.x[1])


def block_bootstrap_power_law(C, L, n_boot=1000, block=None, seed=0, delta=None):
    """인접한 점이 상관되어 있으므로 연속 블록을 통째로 다시 뽑는 부트스트랩. (a, b)의 2.5-97.5% 구간."""
    rng = np.random.default_rng(seed)
    C, L = np.asarray(C, float), np.asarray(L, float)
    n = len(C)
    block = block or max(2, n // 10)
    nb = int(math.ceil(n / block))
    out = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        out.append(fit_power_law(C[idx], L[idx], delta=delta))
    out = np.array(out)
    return dict(a=np.percentile(out[:, 0], [2.5, 97.5]).tolist(), b=np.percentile(out[:, 1], [2.5, 97.5]).tolist())


def loglog_curvature(C, L):
    """log L = c0 + c1 log C + c2 (log C)^2 의 c2. 0이면 멱법칙, 양수이면 완만해지는 곡선(아래로 볼록)."""
    x = np.log10(np.asarray(C, float))
    y = np.log10(np.asarray(L, float))
    return float(np.polyfit(x - x.mean(), y, 2)[0])


def ols_slope(x, y):
    """y = s x + c 의 기울기와 표준오차(점 개수 - 2 자유도)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    xc = x - x.mean()
    s = float(np.sum(xc * (y - y.mean())) / np.sum(xc ** 2))
    resid = y - (y.mean() + s * xc)
    se = float(np.sqrt(np.sum(resid ** 2) / (n - 2) / np.sum(xc ** 2)))
    return s, se


# ---------------------------------------------------------------- 4. 표본 오차
def binom_se(p, n):
    return math.sqrt(p * (1 - p) / n)


def wilson(p, n, z=1.96):
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def two_prop_z(p1, n1, p2, n2):
    """독립 두 비율의 차이 p1 - p2 와 z. 같은 문항으로 잰 두 설정이면 이 SE는 쌍체보다 크다(보수적)."""
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return p1 - p2, (p1 - p2) / se if se > 0 else float("nan")


def clean_minus_all_se(p_clean, n_clean, n_all):
    """깨끗한 부분집합 점수 - 전체 점수의 SE. 깨끗한 집합이 전체에 포함되므로 분산은 p(1-p)(1/n_c - 1/N)."""
    if n_clean >= n_all:
        return 0.0
    return math.sqrt(p_clean * (1 - p_clean) * (1 / n_clean - 1 / n_all))
