"""QLoRA(arXiv:2305.14314)의 순전파·산술 성질을 확인하는 최소 구현. 학습은 하지 않는다.

들어 있는 것
  - NF4 값표: 공식 구현(bitsandbytes create_normal_map)의 방법으로 만든 표와, 논문 식 (4)를 글자 그대로 읽은 표
  - INT4, FP4(E2M1) 값표 (비교용)
  - 블록별 absmax 양자화·역양자화 (식 1-2), 이중 양자화 (식 5-6: absmax의 평균을 빼고 8비트로 다시 양자화)
  - QLoRALinear: 양자화된 기저 가중치 + LoRA 어댑터의 선형층 (식 5)
  - 닫힌 식(정규분포 적분)으로 계산하는 구간 확률, 평균제곱오차, 블록 absmax 정규화 분포의 오차 (표본 평균 없음)
  - 메모리·파라미터 수·Elo 산술

float64, CPU, 시드 고정. 사전학습 가중치·데이터셋·optimizer·표본 평균(몬테카를로)은 쓰지 않는다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import norm

torch.set_default_dtype(torch.float64)

# 논문 부록 E의 NF4 값 (16개)
NF4_APPENDIX_E = [
    -1.0, -0.6961928009986877, -0.5250730514526367,
    -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
    -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434,
    0.5626170039176941, 0.7229568362236023, 1.0,
]


# ---------------------------------------------------------------- 값표 (코드북)
def create_normal_map(offset: float = 0.9677083) -> torch.Tensor:
    """공식 구현(bitsandbytes functional.create_normal_map, use_extra_value=True)과 같은 방법.

    양수 8개: 확률 offset..0.5를 8등분한 점의 분위수(0.5 제외), 음수 7개: offset..0.5를 7등분한 점의 분위수,
    0 하나. 전체를 최대값으로 나눠 [-1, 1]로 정규화한다. 식 (4)와는 다른 구성이다(NF4 구성 비교 테스트).
    """
    p_pos = np.linspace(offset, 0.5, 9)[:-1]
    p_neg = np.linspace(offset, 0.5, 8)[:-1]
    v = np.concatenate([norm.ppf(p_pos), [0.0], -norm.ppf(p_neg)])
    v = np.sort(v)
    v = v / v.max()
    return torch.tensor(v)


def eq4_literal(k: int = 4) -> torch.Tensor:
    """논문 식 (4)를 글자 그대로 읽은 값: q_i = (Q(i/(2^k+1)) + Q((i+1)/(2^k+1))) / 2, i = 0..2^k-1.

    i = 0에서 Q(0) = -inf라 값표가 되지 못한다(i의 범위가 0..2^k-1이라 위쪽 +inf는 없다). 나머지 15개는 0 중심 대칭이다.
    """
    n = 2 ** k + 1
    q = [0.5 * (norm.ppf(i / n) + norm.ppf((i + 1) / n)) for i in range(2 ** k)]
    return torch.tensor(q)


def int4_table() -> torch.Tensor:
    """absmax 대칭 INT4: k/7, k = -7..7 (15개 값. -8은 쓰지 않는다)."""
    return torch.tensor([k / 7 for k in range(-7, 8)])


def fp4_e2m1_table() -> torch.Tensor:
    """FP4 E2M1 (부호 1, 지수 2, 가수 1): 양의 값 {0.5, 1, 1.5, 2, 3, 4, 6}과 0을 6으로 나눠 [-1, 1]로 정규화 (15개 값)."""
    pos = [0.5, 1, 1.5, 2, 3, 4, 6]
    v = sorted([-x for x in pos] + [0.0] + pos)
    return torch.tensor([x / 6 for x in v])


def create_dynamic_map(max_exponent_bits: int = 7, total_bits: int = 8) -> torch.Tensor:
    """공식 구현의 2단계 양자화 값표(bitsandbytes create_dynamic_map, signed). 논문은 이를 "8-bit Float"라고 부른다.

    지수가 바뀔 때마다 가수 개수가 2배가 되는 동적 지수 형식. 값 256개, 0과 +1.0을 포함하지만 -1.0은 없다.
    """
    data: list[float] = []
    non_sign_bits = total_bits - 1
    additional_items = 2 ** (non_sign_bits - max_exponent_bits) - 1
    for i in range(max_exponent_bits):
        fraction_items = 2 ** (i + non_sign_bits - max_exponent_bits) + 1
        boundaries = np.linspace(0.1, 1, fraction_items)
        means = (boundaries[:-1] + boundaries[1:]) / 2.0
        data += list((10 ** (-(max_exponent_bits - 1) + i)) * means)
        data += list(-(10 ** (-(max_exponent_bits - 1) + i)) * means)
    if additional_items > 0:
        boundaries = np.linspace(0.1, 1, additional_items + 1)
        means = (boundaries[:-1] + boundaries[1:]) / 2.0
        data += list(means)
        data += list(-means)
    data.append(0.0)
    data.append(1.0)
    assert len(data) == 2 ** total_bits
    return torch.tensor(sorted(data))


# ---------------------------------------------------------------- 블록별 absmax 양자화 (식 1-2)
def _nearest(y: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
    """가장 가까운 값표 항목의 인덱스. 동률이면 낮은 쪽."""
    return (y.reshape(-1, 1) - code.reshape(1, -1)).abs().argmin(dim=1)


def quantize_blockwise(x: torch.Tensor, code: torch.Tensor, block: int):
    """x를 1차원으로 펴서 block 크기로 나누고 블록별 absmax로 [-1, 1]에 정규화한 뒤 값표의 최근접 항목으로 보낸다.

    반환: (인덱스 [n_blocks, block], absmax [n_blocks], 원래 원소 수). 끝 블록은 0으로 채운다(0은 값표에 정확히 있다).
    """
    flat = x.reshape(-1)
    n = flat.numel()
    nb = -(-n // block)
    padded = torch.zeros(nb * block, dtype=flat.dtype)
    padded[:n] = flat
    blocks = padded.reshape(nb, block)
    absmax = blocks.abs().amax(dim=1)
    scale = torch.where(absmax > 0, absmax, torch.ones_like(absmax))
    y = blocks / scale[:, None]
    idx = _nearest(y, code).reshape(nb, block)
    return idx, absmax, n


def dequantize_blockwise(idx: torch.Tensor, absmax: torch.Tensor, code: torch.Tensor, n: int, shape=None) -> torch.Tensor:
    out = (code[idx] * absmax[:, None]).reshape(-1)[:n]
    return out.reshape(shape) if shape is not None else out


# ---------------------------------------------------------------- 이중 양자화 (식 5-6)
@dataclass
class DoubleQuantState:
    qabsmax_idx: torch.Tensor   # 8비트 인덱스 [n_blocks2, block2]
    absmax2: torch.Tensor       # 2단계 상수 (FP32) [n_blocks2]
    offset: torch.Tensor        # 1단계 absmax의 평균 (FP32 스칼라)
    n_absmax: int


def double_quantize(absmax: torch.Tensor, block2: int = 256, code2: torch.Tensor | None = None) -> DoubleQuantState:
    """1단계 상수 absmax(모두 0 이상)의 평균을 빼서 0 중심으로 만든 뒤 블록 256개씩 8비트로 다시 양자화한다."""
    code2 = create_dynamic_map() if code2 is None else code2
    offset = absmax.mean()
    idx2, absmax2, n = quantize_blockwise(absmax - offset, code2, block2)
    return DoubleQuantState(idx2, absmax2, offset, n)


def double_dequantize(state: DoubleQuantState, code2: torch.Tensor | None = None) -> torch.Tensor:
    code2 = create_dynamic_map() if code2 is None else code2
    return dequantize_blockwise(state.qabsmax_idx, state.absmax2, code2, state.n_absmax) + state.offset


def storage_bits(n_params: int, block: int = 64, block2: int = 256, double_quant: bool = True) -> int:
    """4비트 값표 인덱스 + 상수의 저장 비트 수(끝 블록 채움 포함, 정확히 센 값)."""
    nb = -(-n_params // block)
    bits = 4 * nb * block
    if double_quant:
        nb2 = -(-nb // block2)
        bits += 8 * nb + 32 * nb2 + 32          # 8비트 absmax + 2단계 FP32 상수 + FP32 offset
    else:
        bits += 32 * nb
    return bits


def constant_bits_per_param(block: int = 64, block2: int = 256, double_quant: bool = True) -> float:
    """점근적(채움 없는) 상수 오버헤드, 매개변수당 비트. 논문 3절의 32/64 -> 8/64 + 32/(64*256)."""
    return 8 / block + 32 / (block * block2) if double_quant else 32 / block


# ---------------------------------------------------------------- QLoRA 선형층 (식 5)
class QLoRALinear(torch.nn.Module):
    """Y = X doubleDequant(W^NF4) + s X L1 L2,  s = alpha / r.  기저 가중치는 버퍼(기울기 없음), 어댑터만 학습 대상.

    논문 식 (3)·(5)의 L1 in x r, L2 r x out. L2는 0으로 초기화한다(LoRA 관례. 논문 본문에는 초기화 서술이 없다).
    """

    def __init__(self, weight: torch.Tensor, r: int, alpha: float, block: int = 64, block2: int = 256,
                 code: torch.Tensor | None = None, double_quant: bool = True, generator: torch.Generator | None = None):
        super().__init__()
        self.in_features, self.out_features = weight.shape
        self.code = create_normal_map() if code is None else code
        self.block, self.block2, self.double_quant = block, block2, double_quant
        idx, absmax, n = quantize_blockwise(weight, self.code, block)
        self.register_buffer("idx", idx)
        self.n = n
        if double_quant:
            self.dq = double_quantize(absmax, block2)
            self.register_buffer("absmax", absmax)  # 비교용 원본 absmax (저장 대상 아님)
        else:
            self.dq = None
            self.register_buffer("absmax", absmax)
        self.scaling = alpha / r
        g = generator
        self.L1 = torch.nn.Parameter(torch.randn(self.in_features, r, generator=g) / math.sqrt(self.in_features))
        self.L2 = torch.nn.Parameter(torch.zeros(r, self.out_features))

    def dequant_weight(self) -> torch.Tensor:
        absmax = double_dequantize(self.dq) if self.double_quant else self.absmax
        return dequantize_blockwise(self.idx, absmax, self.code, self.n, (self.in_features, self.out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.dequant_weight() + self.scaling * (x @ self.L1) @ self.L2


# ---------------------------------------------------------------- 닫힌 식: 정규분포 위의 구간 적분
def _cells(code: np.ndarray):
    """최근접 반올림의 구간 [lo, hi]와 값 a. 양 끝 구간은 +-inf까지."""
    b = (code[:-1] + code[1:]) / 2
    lo = np.concatenate([[-np.inf], b])
    hi = np.concatenate([b, [np.inf]])
    return lo, hi, code


def _moments(lo, hi):
    """정규분포 N(0,1) 위에서 [lo, hi]의 0·1·2차 적률의 닫힌 식."""
    m0 = norm.cdf(hi) - norm.cdf(lo)
    m1 = -(norm.pdf(hi) - norm.pdf(lo))
    f = lambda x: np.where(np.isinf(x), 0.0, np.where(np.isinf(x), 0.0, x) * norm.pdf(x))
    m2 = m0 - (f(hi) - f(lo))
    return m0, m1, m2


def cell_masses(code: torch.Tensor, sigma: float = 1.0) -> np.ndarray:
    """값표가 있는 N(0, sigma^2) 위에서 각 값(최근접 반올림 구간)이 받는 확률."""
    lo, hi, _ = _cells(code.numpy())
    return norm.cdf(hi / sigma) - norm.cdf(lo / sigma)


def mse_fixed_sigma(code: torch.Tensor, scale: float) -> float:
    """X ~ N(0,1)을 값표 scale*code로 최근접 반올림했을 때의 평균제곱오차 (닫힌 식)."""
    c = code.numpy() * scale
    lo, hi, a = _cells(c)
    m0, m1, m2 = _moments(lo, hi)
    return float(np.sum(m2 - 2 * a * m1 + a * a * m0))


def best_scale_mse(code: torch.Tensor) -> tuple[float, float]:
    """N(0,1)에 대해 scale을 격자로 훑어 평균제곱오차가 최소인 (scale, mse)."""
    grid = np.linspace(0.3, 4.0, 3701)
    vals = [mse_fixed_sigma(code, s) for s in grid]
    j = int(np.argmin(vals))
    return float(grid[j]), float(vals[j])


def lloyd_max(k: int = 16, iters: int = 400) -> tuple[np.ndarray, float]:
    """N(0,1)에 대한 평균제곱오차 최적 k-준위 양자화기. 구간 평균(닫힌 식) 반복이라 결정적."""
    a = norm.ppf((np.arange(k) + 0.5) / k)
    for _ in range(iters):
        lo, hi, _ = _cells(a)
        m0, m1, _ = _moments(lo, hi)
        a = m1 / m0
    lo, hi, _ = _cells(a)
    m0, m1, m2 = _moments(lo, hi)
    return a, float(np.sum(m2 - 2 * a * m1 + a * a * m0))


_GL = np.polynomial.legendre.leggauss(800)


def _block_integrate(fn, block: int, lo: float = 0.2, hi: float = 7.5) -> float:
    """B개 i.i.d. N(0,1)의 최대 절댓값 M의 밀도 f_M(m) = B 2 phi(m) (2Phi(m)-1)^(B-1) 위에서 fn(m)을 적분 (가우스-르장드르)."""
    x, w = _GL
    m = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
    w = 0.5 * (hi - lo) * w
    f_m = block * 2 * norm.pdf(m) * (2 * norm.cdf(m) - 1) ** (block - 1)
    return float(np.sum(w * f_m * fn(m)))


def block_mass_total(block: int) -> float:
    return _block_integrate(lambda m: np.ones_like(m), block)


def mse_block_absmax(code: torch.Tensor, block: int) -> float:
    """블록 B개가 i.i.d. N(0,1)일 때 absmax 정규화 -> 값표 반올림 -> 역정규화의 원소당 평균제곱오차 (정확한 적분).

    최댓값 원소는 +-1(값표에 있음)로 가서 오차가 0이다. 나머지 B-1개는 M = m이 주어지면 [-m, m]에서 잘린 정규분포의 i.i.d.이다.
    원소당 오차 = (B-1)/B * E_M[ e(M) ],  e(m) = int_{-m}^{m} (x - m Q(x/m))^2 phi(x) dx / (2 Phi(m) - 1).
    """
    c = code.numpy()
    mid = (c[:-1] + c[1:]) / 2

    def e(m):
        out = np.zeros_like(m)
        for j, mj in enumerate(m):
            edges = np.concatenate([[-mj], mj * mid, [mj]])
            lo, hi = edges[:-1], edges[1:]
            m0, m1, m2 = _moments(lo, hi)
            a = mj * c
            out[j] = np.sum(m2 - 2 * a * m1 + a * a * m0) / (2 * norm.cdf(mj) - 1)
        return out

    return (block - 1) / block * _block_integrate(e, block)


def block_cell_masses(code: torch.Tensor, block: int) -> np.ndarray:
    """블록 absmax 정규화 뒤의 값이 각 값표 항목으로 가는 확률(최댓값 원소 포함). 합은 1."""
    c = code.numpy()
    mid = (c[:-1] + c[1:]) / 2

    def mass_j(j):
        def fn(m):
            lo = np.concatenate([[-np.inf], mid])[j]
            hi = np.concatenate([mid, [np.inf]])[j]
            lo_x, hi_x = np.clip(lo * m, -m, m), np.clip(hi * m, -m, m)
            return (norm.cdf(hi_x) - norm.cdf(lo_x)) / (2 * norm.cdf(m) - 1)
        return (block - 1) / block * _block_integrate(fn, block)

    masses = np.array([mass_j(j) for j in range(len(c))])
    # 최댓값 원소(확률 1/B)는 +1 또는 -1 항목으로 반반
    masses[0] += 0.5 / block
    masses[-1] += 0.5 / block
    return masses


def lloyd_max_block(block: int = 64, k: int = 16, iters: int = 200) -> torch.Tensor:
    """블록 absmax 정규화 뒤의 분포(위 block_cell_masses와 같은 분포)에서 평균제곱오차를 최소로 하는 k-준위 값표.

    양 끝 값은 -1, +1로 고정한다(absmax 원소가 정확히 복원되는 조건). 나머지는 구간 평균(닫힌 식 + 가우스-르장드르) 반복.
    """
    x, w = _GL
    lo_m, hi_m = 0.2, 7.5
    m = 0.5 * (hi_m - lo_m) * x + 0.5 * (hi_m + lo_m)
    wt = 0.5 * (hi_m - lo_m) * w * block * 2 * norm.pdf(m) * (2 * norm.cdf(m) - 1) ** (block - 1) * (block - 1) / block
    den = 2 * norm.cdf(m) - 1
    a = np.linspace(-1, 1, k)
    for _ in range(iters):
        mid = (a[:-1] + a[1:]) / 2
        edges = np.concatenate([[-1.0], mid, [1.0]])
        new = a.copy()
        for j in range(1, k - 1):
            l, h = edges[j], edges[j + 1]
            mass = np.sum(wt * (norm.cdf(m * h) - norm.cdf(m * l)) / den)
            mom = np.sum(wt * (-(norm.pdf(m * h) - norm.pdf(m * l))) / (m * den))
            new[j] = mom / mass
        a = new
    return torch.tensor(a)


def entropy_bits(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


# ---------------------------------------------------------------- 메모리·파라미터 수 산술
LLAMA = {
    "7B": dict(d=4096, L=32, ffn=11008, vocab=32000),
    "13B": dict(d=5120, L=40, ffn=13824, vocab=32000),
    "33B": dict(d=6656, L=60, ffn=17920, vocab=32000),
    "65B": dict(d=8192, L=80, ffn=22016, vocab=32000),
}


def llama_linear_shapes(cfg: dict):
    d, f = cfg["d"], cfg["ffn"]
    return [(d, d)] * 4 + [(d, f), (d, f), (f, d)]  # q k v o gate up down


def llama_param_count(cfg: dict) -> dict:
    lin = sum(i * o for i, o in llama_linear_shapes(cfg)) * cfg["L"]
    emb = 2 * cfg["vocab"] * cfg["d"]            # 입력 임베딩 + lm_head (묶지 않음)
    norms = (2 * cfg["L"] + 1) * cfg["d"]
    return dict(linear=lin, embed=emb, norms=norms, total=lin + emb + norms)


def lora_param_count(cfg: dict, r: int, targets: str = "all") -> int:
    shapes = llama_linear_shapes(cfg)
    if targets == "qv":
        shapes = [shapes[0], shapes[2]]
    return cfg["L"] * sum(r * (i + o) for i, o in shapes)


def full_finetune_bytes(n_params: int) -> int:
    """16비트 전체 미세조정: 가중치 2 + 기울기 2 + Adam 상태 8(FP32 2개) = 12 B/param (논문 서론 "780 GB"의 출처로 추정)."""
    return 12 * n_params


def elo_win_prob(diff: float) -> float:
    return 1.0 / (1.0 + 10 ** (-diff / 400))
