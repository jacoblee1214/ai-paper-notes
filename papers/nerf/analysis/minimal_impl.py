"""NeRF(arXiv:2003.08934)의 계산 부분을 작게 구현한 토이. 학습과 데이터셋은 없다.

구현 범위
  - 부피 렌더링의 구간 상수 구적(식 3, 알파 합성)과 가중치(식 5), 최종 합성
  - 위치 부호화 γ (식 4, 논문 형식과 공식 코드 형식 둘 다)
  - 계층 샘플링: 가중치 → 구간 상수 PDF → 역 CDF 표본 (5.2절)
  - 층화 표본(식 2)과 공식 코드의 변형
  - 식 1의 참값(조밀 적분)과 밀도에 대한 기울기의 닫힌 식
  - 무작위 초기화한 MLP의 구조와 파라미터 수(순전파만)

모든 함수는 float64 입력에서 1e-12 안으로 맞는다. 광선 하나는 (N,) 모양, 광선 묶음은 (R, N) 모양이다.
"""
import math

import torch
import torch.nn as nn


# ---------------------------------------------------------------- 구적 (식 3, 5)

def interval_lengths(t, last=None):
    """δ_i = t_{i+1} − t_i (식 3 아래). 식은 N개의 표본에 N개의 δ가 필요한데 간격은 N−1개뿐이다.
    last 가 None 이면 마지막 간격을 만들지 않고 길이 N−1 을 돌려주고,
    값이 있으면 공식 코드처럼 그 값(1e10)을 마지막 δ 로 붙인다."""
    d = t[..., 1:] - t[..., :-1]
    if last is None:
        return d
    pad = torch.full_like(d[..., :1], last)
    return torch.cat([d, pad], dim=-1)


def alpha_from_density(sigma, delta):
    """α_i = 1 − exp(−σ_i δ_i)."""
    return 1.0 - torch.exp(-sigma * delta)


def transmittance(sigma, delta):
    """T_i = exp(−Σ_{j<i} σ_j δ_j), i=1..N. 길이 N, T_1 = 1."""
    s = sigma * delta
    cum = torch.cumsum(s, dim=-1) - s  # 배타적 누적합
    return torch.exp(-cum)


def render_weights(sigma, delta):
    """w_i = T_i α_i (식 5). 반환 (w, T)."""
    T = transmittance(sigma, delta)
    return T * alpha_from_density(sigma, delta), T


def composite(sigma, color, delta):
    """Ĉ = Σ w_i c_i (식 3). color 는 (..., N, 3). 반환 (C, w, T)."""
    w, T = render_weights(sigma, delta)
    return (w[..., None] * color).sum(dim=-2), w, T


def composite_back_to_front(sigma, color, delta):
    """같은 값을 뒤에서 앞으로의 'over' 재귀로 계산한다: C_i = α_i c_i + (1−α_i) C_{i+1}."""
    alpha = alpha_from_density(sigma, delta)
    N = sigma.shape[-1]
    C = torch.zeros_like(color[..., 0, :])
    for i in range(N - 1, -1, -1):
        a = alpha[..., i, None]
        C = a * color[..., i, :] + (1 - a) * C
    return C


def composite_official(raw_sigma, raw_rgb, z_vals, rays_d_norm=1.0):
    """공식 코드(raw2outputs)의 계산: σ=relu(raw), c=sigmoid(raw), 마지막 δ=1e10, δ에 ||d||를 곱함,
    누적곱에 1e-10 을 더한다. 반환 (rgb, weights, acc)."""
    delta = interval_lengths(z_vals, last=1e10) * rays_d_norm
    alpha = 1.0 - torch.exp(-torch.relu(raw_sigma) * delta)
    ones = torch.ones_like(alpha[..., :1])
    T = torch.cumprod(torch.cat([ones, 1.0 - alpha + 1e-10], dim=-1), dim=-1)[..., :-1]
    w = alpha * T
    rgb = (w[..., None] * torch.sigmoid(raw_rgb)).sum(dim=-2)
    return rgb, w, w.sum(dim=-1)


# ---------------------------------------------------------------- 식 1의 참값, 기울기

def exact_integral(sigma_fn, color_fn, tn, tf, n=200001):
    """식 1을 조밀한 사다리꼴 적분으로 계산하는 참값. T 는 같은 격자에서 누적 사다리꼴로 구한다.
    sigma_fn: t -> (n,), color_fn: t -> (n, 3)"""
    t = torch.linspace(tn, tf, n, dtype=torch.float64)
    s = sigma_fn(t)
    h = (tf - tn) / (n - 1)
    cum = torch.cumsum((s[1:] + s[:-1]) * 0.5 * h, dim=0)
    cum = torch.cat([torch.zeros(1, dtype=torch.float64), cum])
    T = torch.exp(-cum)
    f = (T * s)[:, None] * color_fn(t)
    return ((f[1:] + f[:-1]) * 0.5 * h).sum(dim=0)


def density_gradient_closed_form(sigma, color, delta):
    """∂Ĉ/∂σ_j = δ_j [ T_{j+1} c_j − Σ_{i>j} w_i c_i ]  (식 3에서 유도, 03절).
    반환 (N, 3)."""
    w, T = render_weights(sigma, delta)
    T_next = T * torch.exp(-sigma * delta)  # T_{j+1}
    wc = w[:, None] * color
    behind = torch.flip(torch.cumsum(torch.flip(wc, [0]), 0), [0]) - wc  # Σ_{i>j} w_i c_i
    return delta[:, None] * (T_next[:, None] * color - behind)


# ---------------------------------------------------------------- 표본 추출

def stratified_samples(tn, tf, N, u):
    """식 2: [tn,tf]를 N등분해 칸마다 u_i∈[0,1)로 한 점씩 고른다. u: (..., N)."""
    i = torch.arange(N, dtype=u.dtype)
    return tn + (i + u) / N * (tf - tn)


def stratified_samples_official(tn, tf, N, u):
    """공식 코드의 변형: 먼저 linspace(tn,tf,N) 격자를 만들고, 각 격자점을 이웃 격자점과의 중점 사이에서 흔든다.
    첫 표본은 [tn, 중점], 마지막 표본은 [중점, tf] 로 폭이 절반인 칸이다. 식 2의 균등 N등분과 다르다."""
    z = torch.linspace(tn, tf, N, dtype=u.dtype)
    mids = 0.5 * (z[1:] + z[:-1])
    upper = torch.cat([mids, z[-1:]])
    lower = torch.cat([z[:1], mids])
    return lower + (upper - lower) * u


def sample_pdf(bins, weights, n_samples, u=None, eps=0.0):
    """역 CDF 표집(5.2절). bins: (M+1,) 구간 경계, weights: (M,) 비정규 가중치.
    PDF 는 구간마다 상수이고 CDF 는 구간마다 선형이다. u 가 없으면 [0,1] 균등 격자(공식 코드의 det 모드).
    eps=1e-5 이면 공식 코드의 NaN 방지항."""
    w = weights + eps
    pdf = w / w.sum(-1, keepdim=True)
    cdf = torch.cat([torch.zeros_like(pdf[..., :1]), torch.cumsum(pdf, -1)], -1)
    if u is None:
        u = torch.linspace(0.0, 1.0, n_samples, dtype=cdf.dtype)
    idx = torch.searchsorted(cdf, u.contiguous(), right=True)
    below = (idx - 1).clamp(min=0)
    above = idx.clamp(max=cdf.shape[-1] - 1)
    c0, c1 = cdf[below], cdf[above]
    b0, b1 = bins[below], bins[above]
    denom = c1 - c0
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    return b0 + (u - c0) / denom * (b1 - b0)


def hierarchical_samples(t_coarse, w_coarse, n_fine, u=None, official=True):
    """계층 샘플링 한 단계. official=True 이면 공식 코드처럼 중점 구간과 w[1:-1] 을 쓴다.
    official=False 이면 논문 문장 그대로 표본 구간(t_i, t_{i+1})마다 w_i 를 쓴다(w[:-1], 마지막 w_N 은 버림)."""
    if official:
        mids = 0.5 * (t_coarse[1:] + t_coarse[:-1])
        s = sample_pdf(mids, w_coarse[1:-1], n_fine, u, eps=1e-5)
    else:
        s = sample_pdf(t_coarse, w_coarse[:-1], n_fine, u)
    return torch.sort(torch.cat([t_coarse, s]))[0], s


# ---------------------------------------------------------------- 위치 부호화 (식 4)

def positional_encoding(p, L, pi=True, include_input=False):
    """γ(p) = (sin 2^0 πp, cos 2^0 πp, …, sin 2^{L−1} πp, cos 2^{L−1} πp) (식 4).
    p: (..., D) 각 성분에 따로 적용, 출력 (..., D·2L [+D]) — 순서는 주파수마다 (sin, cos) 로 묶고 성분 순.
    pi=False 는 공식 코드 형식 sin(2^k p). include_input 은 공식 코드가 원 입력을 앞에 붙이는 동작."""
    out = [p] if include_input else []
    scale = math.pi if pi else 1.0
    for k in range(L):
        a = (2.0 ** k) * scale * p
        out += [torch.sin(a), torch.cos(a)]
    return torch.cat(out, dim=-1)


def encoding_gradient_norm_sq(L, pi=True):
    """한 성분에 대한 ||dγ/dp||² = (π)² Σ_k 4^k = π²(4^L − 1)/3, p 와 무관."""
    s = math.pi if pi else 1.0
    return s * s * (4.0 ** L - 1.0) / 3.0


# ---------------------------------------------------------------- MLP 구조 (공식 코드 init_nerf_model)

class NeRFMLP(nn.Module):
    """공식 코드의 구조: 8층 ReLU(256) + 5번째 층 뒤 입력 재연결(skip) + σ 머리 + 256 병목 + 시선 층(128) + RGB.
    논문 3절은 skip 을 적지 않았다(보충 자료에 있음)."""

    def __init__(self, L_x=10, L_d=4, width=256, depth=8, skip_after=4, include_input=True):
        super().__init__()
        self.L_x, self.L_d, self.include_input, self.skip_after = L_x, L_d, include_input, skip_after
        dx = 3 * (2 * L_x + (1 if include_input else 0))
        dd = 3 * (2 * L_d + (1 if include_input else 0))
        self.dx, self.dd = dx, dd
        layers = []
        for i in range(depth):
            fan_in = dx if i == 0 else width + (dx if i == skip_after + 1 else 0)
            layers.append(nn.Linear(fan_in, width))
        self.layers = nn.ModuleList(layers)
        self.sigma = nn.Linear(width, 1)
        self.bottleneck = nn.Linear(width, width)
        self.view = nn.Linear(width + dd, width // 2)
        self.rgb = nn.Linear(width // 2, 3)

    def forward(self, x, d):
        gx = positional_encoding(x, self.L_x, pi=False, include_input=self.include_input)
        gd = positional_encoding(d, self.L_d, pi=False, include_input=self.include_input)
        h = gx
        for i, lin in enumerate(self.layers):
            h = torch.relu(lin(h))
            if i == self.skip_after:
                h = torch.cat([gx, h], dim=-1)
        raw_sigma = self.sigma(h)[..., 0]
        feat = self.bottleneck(h)
        h2 = torch.relu(self.view(torch.cat([feat, gd], dim=-1)))
        return raw_sigma, self.rgb(h2)


def count_params(m):
    return sum(p.numel() for p in m.parameters())
