"""Consistency Models (Song et al., 2023, arXiv:2303.01469) 최소 구현: 학습 없이 정의, 경계 조건, 증류·학습 손실, 다단계 표집을 검산한다.

신경망을 학습하지 않는다. 데이터 분포를 1차원 가우시안 혼합(GMM1D)으로 두면 (i) 최적 잡음 제거기와 점수가 닫힌 식이고
(ii) 1차원에서는 확률 흐름 ODE의 흐름이 단조 사상이라 **정확한 일관성 함수**가 분위수 사상 f*(x, t) = Q_eps(F_t(x))로 닫힌다
(F_t는 p_t = p_data (*) N(0, t^2)의 누적분포, Q_eps는 p_eps의 분위수 함수). 가우시안 데이터는 f*가 선형이다.
초기점은 분위수 격자(결정적), 기댓값은 가우스-에르미트 구적법이라 몬테카를로는 쓰지 않는다. 표집 분포는 동일 질량 원자(atom)의 집합으로 추적한다.

구성
  1. 닫힌 식 데이터 분포와 구적법 (EDM 분석의 함수 설계를 가져와 쓴다): GMM1D, expected_over_y_n
  2. 시간 격자 (식 5 아래, 부록 C)와 ODE 한 스텝 (식 6): cm_time_grid, solver_step, rk4_flow
  3. 정확한 일관성 함수: gauss_consistency, exact_consistency, pf_velocity
  4. 매개화 (식 4, 5, 부록 C): CMParam, cm_param, consistency_from_F, oracle_F, hard_switch, TinyNet
  5. 증류 손실 (정의 1, 식 7), 정리 1의 고정점: cd_pair_loss, cd_loss, CDFixedPoint
  6. 학습 손실 (식 10)과 정리 2: ct_pair_loss, TabFn, TabFixedPoint
  7. 다단계 표집 (알고리즘 1): mixture_quantiles, multistep_law, w2_to_gmm
  8. 산술: N(k), mu(k) 일정(논문 대 공식 코드), 정리 1 재귀
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

DT = torch.float64
EPS = 0.002
T_MAX = 80.0
RHO = 7.0


def T(x) -> torch.Tensor:
    return torch.as_tensor(x, dtype=DT)


# ---------------------------------------------------------------------------
# 1. 닫힌 식 데이터 분포와 구적법
# ---------------------------------------------------------------------------
class GMM1D:
    """p_data = sum_k w_k N(m_k, s_k^2). p_t = p_data (*) N(0, t^2)도 혼합이다(분산 s_k^2 + t^2)."""

    def __init__(self, w, m, s):
        self.w = T(w) / T(w).sum()
        self.m = T(m)
        self.s = T(s)

    def mean(self):
        return (self.w * self.m).sum()

    def second_moment(self):
        return (self.w * (self.s ** 2 + self.m ** 2)).sum()

    def var(self):
        return self.second_moment() - self.mean() ** 2

    def _posterior(self, x, sigma):
        x, sigma = T(x), T(sigma)
        v = self.s ** 2 + sigma ** 2
        xx = x[..., None]
        logits = torch.log(self.w) - 0.5 * torch.log(v) - 0.5 * (xx - self.m) ** 2 / v
        return torch.softmax(logits, dim=-1), v

    def denoise(self, x, sigma):
        """최적 잡음 제거기 D(x; sigma) = E[y | y + n = x]."""
        r, v = self._posterior(x, sigma)
        xx = T(x)[..., None]
        return (r * (self.m + self.s ** 2 / v * (xx - self.m))).sum(-1)

    def score(self, x, sigma):
        sigma = T(sigma)
        return (self.denoise(x, sigma) - T(x)) / sigma ** 2

    def posterior_var(self, x, sigma):
        """Var(y | y + n = x) (혼합의 전분산 공식)."""
        r, v = self._posterior(x, sigma)
        xx = T(x)[..., None]
        mu = self.m + self.s ** 2 / v * (xx - self.m)
        nu = self.s ** 2 * T(sigma) ** 2 / v
        mean = (r * mu).sum(-1)
        return (r * (nu + mu ** 2)).sum(-1) - mean ** 2

    def noisy_cdf(self, x, sigma):
        sd = torch.sqrt(self.s ** 2 + T(sigma) ** 2)
        return (self.w * torch.special.ndtr((T(x)[..., None] - self.m) / sd)).sum(-1)

    def noisy_quantile(self, q, sigma, iters=70):
        """p_t의 분위수 함수(이분법, 결정적)."""
        q = T(q)
        sd = torch.sqrt(self.s ** 2 + T(sigma) ** 2)
        lo = torch.full_like(q, float((self.m - 12 * sd).min()))
        hi = torch.full_like(q, float((self.m + 12 * sd).max()))
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            up = self.noisy_cdf(mid, sigma) < q
            lo = torch.where(up, mid, lo)
            hi = torch.where(up, hi, mid)
        return 0.5 * (lo + hi)


def quantile_grid(n: int) -> torch.Tensor:
    """(i + 0.5) / n. 몬테카를로 대신 쓰는 결정적 격자."""
    return (torch.arange(n, dtype=DT) + 0.5) / n


def normal_quantiles(n: int) -> torch.Tensor:
    return torch.special.ndtri(quantile_grid(n))


_GH: dict = {}


def gauss_hermite(n: int):
    """물리학자 노드 a와 표준정규 기댓값용 가중 w (합 1): E f(Z) = sum w_j f(sqrt(2) a_j)."""
    if n not in _GH:
        a, w = np.polynomial.hermite.hermgauss(n)
        _GH[n] = (T(a), T(w / math.sqrt(math.pi)))
    return _GH[n]


def expected_over_y_n(fn, gmm: GMM1D, sigma, n_nodes: int = 48):
    """E_{y ~ p_data, n ~ N(0, sigma^2)}[fn(y, n)]를 가우스-에르미트 2차원 구적법으로 계산한다(표본 없음)."""
    sigma = T(sigma)
    a, wa = gauss_hermite(n_nodes)
    total = T(0.0)
    for k in range(len(gmm.w)):
        y = gmm.m[k] + math.sqrt(2.0) * gmm.s[k] * a
        n = math.sqrt(2.0) * sigma * a
        Y, N = torch.meshgrid(y, n, indexing="ij")
        W = wa[:, None] * wa[None, :]
        total = total + gmm.w[k] * (W * fn(Y, N)).sum()
    return total


# ---------------------------------------------------------------------------
# 2. 시간 격자와 ODE 한 스텝
# ---------------------------------------------------------------------------
def cm_time_grid(N: int, eps: float = EPS, t_max: float = T_MAX, rho: float = RHO) -> torch.Tensor:
    """4절: t_i = (eps^(1/rho) + (i-1)/(N-1) (T^(1/rho) - eps^(1/rho)))^rho, i = 1..N. 오름차순, t_1 = eps, t_N = T."""
    i = torch.arange(N, dtype=DT)
    return (eps ** (1 / rho) + i / (N - 1) * (t_max ** (1 / rho) - eps ** (1 / rho))) ** rho


def solver_step(g: GMM1D, x, t, t_next, order: int = 1):
    """식 6의 Phi를 쓴 한 스텝 x_hat = x + (t_next - t) Phi(x, t). Phi = (x - D(x; t)) / t (EDM, sigma = t).
    order = 1은 오일러, 2는 헌(공식 코드의 heun_solver: 두 번째 평가가 t_next >= eps > 0에서도 적용됨)."""
    t, t_next = T(t), T(t_next)
    d = (x - g.denoise(x, t)) / t
    xn = x + (t_next - t) * d
    if order == 2:
        d2 = (xn - g.denoise(xn, t_next)) / t_next
        xn = x + (t_next - t) * 0.5 * (d + d2)
    return xn


def pf_velocity(g: GMM1D, x, t):
    """확률 흐름 ODE(식 3, sigma = t): dx/dt = -t * score = (x - D(x; t)) / t."""
    return (x - g.denoise(x, t)) / T(t)


def rk4_flow(g: GMM1D, x, t_from, t_to, n: int, rho: float = RHO):
    """t_from에서 t_to(< t_from)까지 PF ODE를 RK4로 n 단계 적분(격자는 t^(1/rho)에서 균등). 독립 기준 해."""
    a, b = float(t_from) ** (1 / rho), float(t_to) ** (1 / rho)
    grid = (a + (b - a) * torch.arange(n + 1, dtype=DT) / n) ** rho
    for i in range(n):
        s0, s1 = grid[i], grid[i + 1]
        h = s1 - s0
        k1 = pf_velocity(g, x, s0)
        k2 = pf_velocity(g, x + 0.5 * h * k1, s0 + 0.5 * h)
        k3 = pf_velocity(g, x + 0.5 * h * k2, s0 + 0.5 * h)
        k4 = pf_velocity(g, x + h * k3, s1)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


# ---------------------------------------------------------------------------
# 3. 정확한 일관성 함수
# ---------------------------------------------------------------------------
def gauss_consistency(x, t, m, s, eps: float = EPS):
    """N(m, s^2) 데이터의 PF ODE 해: x(t) - m 은 sqrt(s^2 + t^2)에 비례하므로 f*(x, t) = m + (x - m) sqrt((s^2 + eps^2) / (s^2 + t^2))."""
    x, t = T(x), T(t)
    return T(m) + (x - T(m)) * torch.sqrt((T(s) ** 2 + eps ** 2) / (T(s) ** 2 + t ** 2))


def exact_consistency(g: GMM1D, x, t, eps: float = EPS):
    """1차원 PF ODE의 흐름은 p_t를 p_eps로 보내는 단조 사상이고 그런 사상은 유일하다: f*(x, t) = Q_eps(F_t(x))."""
    return g.noisy_quantile(g.noisy_cdf(x, t), eps)


# ---------------------------------------------------------------------------
# 4. 매개화 (식 4, 5, 부록 C)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CMParam:
    name: str
    c_skip: callable
    c_out: callable
    c_in: callable


def cm_param(variant: str = "paper", sigma_data: float = 0.5, eps: float = EPS) -> CMParam:
    """variant
    paper      부록 C에 인쇄된 식: c_skip = sd^2 / ((t - eps)^2 + sd^2), c_out = sd (t - eps) / sqrt(sd^2 + t^2)  (공식 코드와 같음)
    full_shift c_out의 분모도 (t - eps)로 옮긴 EDM 식: c_out = sd (t - eps) / sqrt(sd^2 + (t - eps)^2)
    edm        EDM 원식(eps 이동 없음). 경계 조건 c_skip(eps) = 1, c_out(eps) = 0을 만족하지 않는다.
    c_in은 공식 코드처럼 모두 1 / sqrt(t^2 + sd^2)."""
    sd2 = sigma_data ** 2
    c_in = lambda t: 1.0 / torch.sqrt(T(t) ** 2 + sd2)
    if variant == "paper":
        return CMParam(variant, lambda t: sd2 / ((T(t) - eps) ** 2 + sd2),
                       lambda t: sigma_data * (T(t) - eps) / torch.sqrt(T(t) ** 2 + sd2), c_in)
    if variant == "full_shift":
        return CMParam(variant, lambda t: sd2 / ((T(t) - eps) ** 2 + sd2),
                       lambda t: sigma_data * (T(t) - eps) / torch.sqrt((T(t) - eps) ** 2 + sd2), c_in)
    if variant == "edm":
        return CMParam(variant, lambda t: sd2 / (T(t) ** 2 + sd2),
                       lambda t: sigma_data * T(t) / torch.sqrt(T(t) ** 2 + sd2), c_in)
    raise ValueError(variant)


def consistency_from_F(p: CMParam, F, x, t):
    """식 5: f(x, t) = c_skip(t) x + c_out(t) F(c_in(t) x, t). F는 자유 형식 네트워크."""
    return p.c_skip(t) * x + p.c_out(t) * F(p.c_in(t) * x, t)


def hard_switch(F, x, t, eps: float = EPS):
    """식 4: t = eps이면 x, 아니면 F(x, t). 경계에서 불연속일 수 있다."""
    return torch.where(T(t) == eps, x, F(x, t))


def oracle_F(p: CMParam, g: GMM1D, x, t, eps: float = EPS):
    """정확한 f*를 식 5로 만드는 F: F = (f*(x, t) - c_skip x) / c_out ( t > eps )."""
    return (exact_consistency(g, x, t, eps) - p.c_skip(t) * x) / p.c_out(t)


class TinyNet(torch.nn.Module):
    """무작위 초기화한 작은 MLP(float64). 학습하지 않고 순전파 성질만 본다. 입력 (x, 0.25 ln t)."""

    def __init__(self, dim: int = 8, hidden: int = 32, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.l1 = torch.nn.Linear(dim + 1, hidden).to(DT)
        self.l2 = torch.nn.Linear(hidden, dim).to(DT)
        for lin in (self.l1, self.l2):
            with torch.no_grad():
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=gen, dtype=DT) / math.sqrt(lin.in_features))
                lin.bias.copy_(0.1 * torch.randn(lin.bias.shape, generator=gen, dtype=DT))
        self.requires_grad_(False)  # 학습하지 않는다. 입력에 대한 도함수만 쓴다.

    def forward(self, x, t):
        te = (0.25 * torch.log(T(t))).expand(*x.shape[:-1], 1)
        return self.l2(torch.tanh(self.l1(torch.cat([x, te], dim=-1))))


# ---------------------------------------------------------------------------
# 5. 증류 손실과 정리 1의 고정점
# ---------------------------------------------------------------------------
def sq_l2(a, b):
    return (a - b) ** 2


def cd_pair_loss(f, g: GMM1D, t_hi, t_lo, order: int = 1, metric=sq_l2, n_nodes: int = 48, f_target=None):
    """정의 1(식 7)의 한 쌍 기댓값 E d(f(x_{t_{n+1}}, t_{n+1}), f^-(x_hat_{t_n}, t_n)), lambda = 1. f_target이 없으면 theta^- = theta.
    x ~ p_data, x_{t_{n+1}} = x + t_{n+1} z."""
    ft = f if f_target is None else f_target

    def fn(y, n):
        xt = y + n
        return metric(f(xt, t_hi), ft(solver_step(g, xt, t_hi, t_lo, order), t_lo))
    return expected_over_y_n(fn, g, t_hi, n_nodes)


def cd_loss(f, g: GMM1D, ts, order: int = 1, metric=sq_l2, n_nodes: int = 48):
    """L_CD^N: n ~ U{1..N-1}에 대한 평균(ts 오름차순, 쌍 (t_{n+1}, t_n) = (ts[n], ts[n-1]))."""
    N = len(ts)
    return sum(cd_pair_loss(f, g, ts[n], ts[n - 1], order, metric, n_nodes) for n in range(1, N)) / (N - 1)


class CDFixedPoint:
    """교사가 정확하고 모델이 무제한일 때 L_CD^N = 0의 (경계 조건을 만족하는) 유일한 해. 정리 1의 증명이 쓰는 함수다.
    f(x, t_1) = x, f(x, t_n) = f(solver_step(x, t_n -> t_{n-1}), t_{n-1}). 즉 한 번의 평가가 격자 위 N-1 스텝 교사 표집기와 같다."""

    def __init__(self, g: GMM1D, ts: torch.Tensor, order: int = 1):
        self.g, self.ts, self.order = g, ts, order

    def index(self, t) -> int:
        i = int(torch.argmin(torch.abs(self.ts - T(t))))
        if abs(float(self.ts[i]) - float(t)) > 1e-9 * max(1.0, float(t)):
            raise ValueError(f"t={float(t)} is not on the grid")
        return i

    def at_index(self, x, n: int):
        for k in range(n, 0, -1):
            x = solver_step(self.g, x, self.ts[k], self.ts[k - 1], self.order)
        return x

    def __call__(self, x, t):
        return self.at_index(x, self.index(t))


def lipschitz_on_grid(f_of_x, lo: float, hi: float, n: int = 20001) -> float:
    """f_of_x: 텐서 -> 텐서(원소별). 자동미분 도함수의 격자 위 최댓값(정리 1의 L)."""
    x = torch.linspace(lo, hi, n, dtype=DT, requires_grad=True)
    y = f_of_x(x)
    (d,) = torch.autograd.grad(y.sum(), x)
    return float(d.abs().max())


# ---------------------------------------------------------------------------
# 6. 학습 손실과 정리 2
# ---------------------------------------------------------------------------
def ct_pair_loss(f, g: GMM1D, t_hi, t_lo, metric=sq_l2, n_nodes: int = 48, f_target=None):
    """식 10의 한 쌍: E d(f(x + t_hi z, t_hi), f^-(x + t_lo z, t_lo)). 같은 z를 쓰고 교사가 없다. y + n = x + t_hi z이므로 x + t_lo z = y + (t_lo / t_hi) n."""
    ratio = float(T(t_lo) / T(t_hi))
    ft = f if f_target is None else f_target

    def fn(y, n):
        return metric(f(y + n, t_hi), ft(y + ratio * n, t_lo))
    return expected_over_y_n(fn, g, t_hi, n_nodes)


def ct_variance_term(f_dx, g: GMM1D, t, n_nodes: int = 48):
    """정리 2의 2차 항: E[(d f/d x (x_t, t))^2 Var(z | x_t)], Var(z | x_t) = Var(y | x_t) / t^2 (x_t ~ p_t).
    f_dx(x, t) = d f / d x. 구적은 x_t = y + n 위에서."""
    t = T(t)
    return expected_over_y_n(lambda y, n: f_dx(y + n, t) ** 2 * g.posterior_var(y + n, t) / t ** 2, g, t, n_nodes)


class TabFn:
    """균등 격자 [lo, hi]의 표 + 4점 라그랑주 3차 보간(오차 O(h^4)), 바깥은 끝 기울기로 선형 외삽."""

    def __init__(self, lo: float, hi: float, vals: torch.Tensor):
        self.lo, self.M = lo, len(vals)
        self.h = (hi - lo) / (self.M - 1)
        self.vals = vals

    def __call__(self, y):
        u = (T(y) - self.lo) / self.h
        uc = u.clamp(1.0, self.M - 2.0001)
        i = uc.floor().long().clamp(1, self.M - 3)
        s = uc - i
        p0, p1, p2, p3 = self.vals[i - 1], self.vals[i], self.vals[i + 1], self.vals[i + 2]
        out = (-s * (s - 1) * (s - 2) / 6 * p0 + (s + 1) * (s - 1) * (s - 2) / 2 * p1
               - (s + 1) * s * (s - 2) / 2 * p2 + (s + 1) * s * (s - 1) / 6 * p3)
        lo_slope = (self.vals[1] - self.vals[0]) / self.h
        hi_slope = (self.vals[-1] - self.vals[-2]) / self.h
        over = u - uc
        return out + over * self.h * torch.where(over < 0, lo_slope, hi_slope)


class TabFixedPoint:
    """층(격자 시각) n마다 f_n을 표로 저장하는 고정점. kind
    cd1, cd2  : CD 고정점(오일러, 헌). CDFixedPoint(롤아웃)와 같아야 한다(보간 검증).
    ct        : 식 10의 CT 고정점. 교사 없이 theta^-가 고정일 때 l2 손실의 최소해는 조건부 기댓값이다:
                f_{n+1}(y) = E_{x | y}[ f_n( a y + (1 - a) x ) ], a = t_n / t_{n+1}  (x + t_n z = a (x + t_{n+1} z) + (1 - a) x).
                CD 오일러는 같은 식에서 x를 사후 평균 D(y)로 바꾼 것이다(옌센 간극)."""

    def __init__(self, g: GMM1D, ts: torch.Tensor, kind: str, M: int = 8001, n_gh: int = 24, span: float = 10.0):
        self.g, self.ts, self.kind = g, ts, kind
        rms2 = float(g.second_moment())
        self.fns = []
        for n in range(len(ts)):
            R = span * math.sqrt(float(ts[n]) ** 2 + rms2)
            Y = torch.linspace(-R, R, M, dtype=DT)
            if n == 0:
                self.fns.append(TabFn(-R, R, Y.clone()))
                continue
            prev = self.fns[-1]
            self.fns.append(TabFn(-R, R, self._next(prev, Y, ts[n], ts[n - 1], n_gh)))

    def _next(self, prev, Y, t_hi, t_lo, n_gh):
        g, kind = self.g, self.kind
        if kind == "cd1":
            return prev(solver_step(g, Y, t_hi, t_lo, 1))
        if kind == "cd2":
            return prev(solver_step(g, Y, t_hi, t_lo, 2))
        if kind != "ct":
            raise ValueError(kind)
        a = float(t_lo / t_hi)
        a_nodes, w_nodes = gauss_hermite(n_gh)
        nu = g.s ** 2 * t_hi ** 2 / (g.s ** 2 + t_hi ** 2)             # [K]
        out = []
        for Yc in torch.split(Y, 1024):                                # 메모리를 1 GB 아래로 두려고 격자를 나눠 처리
            r, v = g._posterior(Yc, t_hi)                              # [m, K]
            mu = g.m + g.s ** 2 / v * (Yc[:, None] - g.m)              # [m, K]
            xs = mu[..., None] + math.sqrt(2.0) * torch.sqrt(nu)[None, :, None] * a_nodes  # [m, K, J]
            arg = a * Yc[:, None, None] + (1 - a) * xs
            out.append(((prev(arg) * w_nodes).sum(-1) * r).sum(-1))
        return torch.cat(out)

    def __call__(self, x, t):
        n = int(torch.argmin(torch.abs(self.ts - T(t))))
        return self.fns[n](x)


# ---------------------------------------------------------------------------
# 7. 다단계 표집 (알고리즘 1)을 분포 수준에서 결정적으로 추적
# ---------------------------------------------------------------------------
def mixture_quantiles(atoms: torch.Tensor, sd: float, q: torch.Tensor, iters: int = 60, chunk: int = 256) -> torch.Tensor:
    """동일 질량 원자 x_i 위의 가우시안 혼합 (1/n) sum_i N(x_i, sd^2)의 분위수 Q(q). 알고리즘 1의 x + sqrt(tau^2 - eps^2) z의 분포이고,
    원자마다 가우시안을 두므로 구적 노드의 계단 오차가 없다. 이분법(결정적)."""
    lo0, hi0 = float(atoms.min()) - 10 * sd, float(atoms.max()) + 10 * sd
    out = []
    for s in range(0, len(q), chunk):
        qq = q[s:s + chunk]
        lo, hi = torch.full_like(qq, lo0), torch.full_like(qq, hi0)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            cdf = torch.special.ndtr((mid[:, None] - atoms[None, :]) / sd).mean(1)
            up = cdf < qq
            lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid)
        out.append(0.5 * (lo + hi))
    return torch.cat(out)


def multistep_law(f, taus, t_max: float = T_MAX, eps: float = EPS, n_atoms: int = 1024):
    """알고리즘 1의 출력 분포를 결정적으로 추적한다.
    x_T ~ N(0, T^2)의 분위수 격자 -> x = f(x_T, T) -> (각 tau마다) x_hat = x + sqrt(tau^2 - eps^2) z의 분위수를 원자 혼합의 누적분포에서
    이분법으로 구하고 f(., tau)를 통과(f가 단조면 분위수가 보존된다). f(x, t): 일관성 모델, taus: 내림차순 중간 시각(격자 위).
    한 번의 f 평가가 1 NFE. 반환: 오름차순 동일 질량 원자(길이 n_atoms)."""
    u = quantile_grid(n_atoms)
    x = f(t_max * normal_quantiles(n_atoms), T(t_max))
    for tau in taus:
        xh = mixture_quantiles(torch.sort(x).values, math.sqrt(float(tau) ** 2 - eps ** 2), u)
        x = f(xh, T(tau))
    return torch.sort(x).values


def w2_to_gmm(atoms: torch.Tensor, g: GMM1D, sigma: float = EPS) -> float:
    """동일 질량 원자 집합과 p_sigma 사이의 W2(1차원: 분위수 함수의 L2 거리, 중점 구적)."""
    q = g.noisy_quantile(quantile_grid(len(atoms)), sigma)
    return float(torch.sqrt(((torch.sort(atoms).values - q) ** 2).mean()))


# ---------------------------------------------------------------------------
# 8. 산술: CT 일정 (부록 C)과 공식 코드 대조, 정리 1 재귀
# ---------------------------------------------------------------------------
def ct_scales_paper(k, K, s0, s1):
    """부록 C: N(k) = ceil(sqrt(k / K ((s1 + 1)^2 - s0^2) + s0^2) - 1) + 1."""
    return math.ceil(math.sqrt(k / K * ((s1 + 1) ** 2 - s0 ** 2) + s0 ** 2) - 1) + 1


def ct_mu_paper(k, K, s0, s1, mu0):
    """부록 C: mu(k) = exp(s0 log mu0 / N(k))."""
    return math.exp(s0 * math.log(mu0) / ct_scales_paper(k, K, s0, s1))


def ct_scales_code(k, K, s0, s1):
    """공식 코드(create_ema_and_scales_fn, adaptive + progressive): scales = max(ceil(sqrt(...) - 1), 1) 뒤에 +1 (손실이 쓰는 격자점 수)."""
    m = max(math.ceil(math.sqrt(k / K * ((s1 + 1) ** 2 - s0 ** 2) + s0 ** 2) - 1), 1)
    return m + 1


def ct_mu_code(k, K, s0, s1, mu0):
    """공식 코드: target_ema = exp(-c / m), c = -log(mu0) s0, m = +1을 하기 전의 scales."""
    m = max(math.ceil(math.sqrt(k / K * ((s1 + 1) ** 2 - s0 ** 2) + s0 ** 2) - 1), 1)
    return math.exp(math.log(mu0) * s0 / m)


def theorem1_step(g: GMM1D, f_theta, t_hi, t_lo, x_hi, order: int, n_ref: int = 200):
    """정리 1 증명의 한 걸음. x_hi(x_{t_{n+1}})에서 참 경로를 따라 t_lo로 간 x_lo(RK4), 솔버가 간 x_hat_lo, 그리고
    e_{n+1} = f_theta(x_hi, t_hi) - f*(x_hi, t_hi) 와 e_n = f_theta(x_lo, t_lo) - f*(x_lo, t_lo)."""
    x_lo = rk4_flow(g, x_hi, t_hi, t_lo, n_ref)
    x_hat = solver_step(g, x_hi, t_hi, t_lo, order)
    e_hi = f_theta(x_hi, t_hi) - exact_consistency(g, x_hi, t_hi)
    e_lo = f_theta(x_lo, t_lo) - exact_consistency(g, x_lo, t_lo)
    return x_lo, x_hat, e_hi, e_lo
