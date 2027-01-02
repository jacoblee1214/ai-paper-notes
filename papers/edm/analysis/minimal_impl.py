"""EDM (Karras et al., 2022, arXiv:2206.00364) 최소 구현: 학습 없이 전처리 식과 샘플러를 검산한다.

신경망 F_theta 대신 닫힌 식 잡음 제거기를 쓴다. 데이터 분포를 1차원 가우시안 혼합(GMM1D)으로 두면
최적 잡음 제거기 D(x; sigma) = E[y | y + n = x]가 닫힌 식이고, 점수는 (D - x) / sigma^2이다(논문 식 3).
초기점은 분위수 격자(결정적)이고, 기댓값은 가우스-에르미트 구적법으로 계산한다. 몬테카를로는 쓰지 않는다.

구성
  1. 전처리와 손실 가중 (표 1, 식 7, 8, 부록 B.6): edm_precond, vp_precond, ve_precond
  2. 닫힌 식 데이터 분포와 구적법: GMM1D, expected_over_y_n
  3. 잡음 일정과 시간 격자 (표 1, 식 5): EDMSchedule, VPSchedule, VESchedule
  4. 결정적 샘플러 (알고리즘 1)와 확률적 샘플러 (알고리즘 2): heun_sample, stochastic_sample
  5. 기준 해와 국소 절단 오차 (부록 D.1): reference_flow, local_truncation_error
  6. 산술 (NFE, 잡음 분포, iDDPM 격자, 최솟값 편향)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

DT = torch.float64


def T(x) -> torch.Tensor:
    return torch.as_tensor(x, dtype=DT)


# ---------------------------------------------------------------------------
# 1. 전처리 (표 1, 식 7, 식 8)
#    D(x; s) = c_skip(s) x + c_out(s) F(c_in(s) x; c_noise(s)),  손실 가중 lambda(s)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Precond:
    name: str
    c_skip: callable
    c_out: callable
    c_in: callable
    lam: callable  # 손실 가중 lambda(sigma)

    def denoiser(self, F, x, sigma):
        """식 7. F(입력, sigma)는 원시 네트워크(여기서는 닫힌 식 함수)."""
        sigma = T(sigma)
        return self.c_skip(sigma) * x + self.c_out(sigma) * F(self.c_in(sigma) * x, sigma)

    def f_target(self, y, n, sigma):
        """식 8, 113: F의 학습 목표 (y - c_skip (y + n)) / c_out."""
        sigma = T(sigma)
        return (y - self.c_skip(sigma) * (y + n)) / self.c_out(sigma)

    def f_oracle(self, D, x_in, sigma):
        """D가 최적 잡음 제거기일 때 식 7을 만족하는 F: F = (D(x) - c_skip x) / c_out, x = x_in / c_in."""
        sigma = T(sigma)
        x = x_in / self.c_in(sigma)
        return (D(x, sigma) - self.c_skip(sigma) * x) / self.c_out(sigma)

    def effective_weight(self, sigma):
        """식 8의 유효 가중 lambda * c_out^2."""
        sigma = T(sigma)
        return self.lam(sigma) * self.c_out(sigma) ** 2


def edm_precond(sigma_data: float = 0.5) -> Precond:
    sd2 = sigma_data ** 2
    return Precond(
        "EDM",
        c_skip=lambda s: sd2 / (s ** 2 + sd2),
        c_out=lambda s: s * sigma_data / torch.sqrt(s ** 2 + sd2),
        c_in=lambda s: 1.0 / torch.sqrt(s ** 2 + sd2),
        lam=lambda s: (s ** 2 + sd2) / (s * sigma_data) ** 2,
    )


def vp_precond() -> Precond:
    """표 1 VP/iDDPM+DDIM 열: c_skip = 1, c_out = -sigma, c_in = 1/sqrt(sigma^2+1), lambda = 1/sigma^2."""
    return Precond(
        "VP",
        c_skip=lambda s: torch.ones_like(s),
        c_out=lambda s: -s,
        c_in=lambda s: 1.0 / torch.sqrt(s ** 2 + 1.0),
        lam=lambda s: 1.0 / s ** 2,
    )


def ve_precond() -> Precond:
    """표 1 VE 열: c_skip = 1, c_out = sigma, c_in = 1, lambda = 1/sigma^2."""
    return Precond(
        "VE",
        c_skip=lambda s: torch.ones_like(s),
        c_out=lambda s: s,
        c_in=lambda s: torch.ones_like(s),
        lam=lambda s: 1.0 / s ** 2,
    )


def c_noise_edm(sigma):
    return 0.25 * torch.log(T(sigma))


# ---------------------------------------------------------------------------
# 2. 닫힌 식 데이터 분포와 구적법
# ---------------------------------------------------------------------------
class GMM1D:
    """1차원 가우시안 혼합 p_data = sum_k w_k N(m_k, s_k^2). 잡음 섞인 분포 p(x; sigma)도 혼합이다(s_k^2 + sigma^2)."""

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
        x = T(x)
        sigma = T(sigma)
        v = self.s ** 2 + sigma[..., None] ** 2 if sigma.dim() else self.s ** 2 + sigma ** 2
        xx = x[..., None]
        logits = torch.log(self.w) - 0.5 * torch.log(v) - 0.5 * (xx - self.m) ** 2 / v
        r = torch.softmax(logits, dim=-1)
        return r, v

    def denoise(self, x, sigma):
        """최적 잡음 제거기 D(x; sigma) = E[y | x] (식 2의 최소 해)."""
        r, v = self._posterior(x, sigma)
        xx = T(x)[..., None]
        return (r * (self.m + self.s ** 2 / v * (xx - self.m))).sum(-1)

    def score(self, x, sigma):
        """식 3: (D - x) / sigma^2."""
        sigma = T(sigma)
        return (self.denoise(x, sigma) - T(x)) / sigma ** 2

    def noisy_cdf(self, x, sigma):
        sd = torch.sqrt(self.s ** 2 + T(sigma) ** 2)
        return (self.w * torch.special.ndtr((T(x)[..., None] - self.m) / sd)).sum(-1)

    def noisy_quantile(self, q, sigma, iters=200):
        """p(x; sigma)의 분위수 함수. 이분법(결정적)."""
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
    """(i + 0.5) / n, i = 0..n-1. 몬테카를로 대신 쓰는 결정적 격자."""
    return (torch.arange(n, dtype=DT) + 0.5) / n


def normal_quantiles(n: int) -> torch.Tensor:
    return torch.special.ndtri(quantile_grid(n))


_GH_CACHE: dict = {}


def _gh(n):
    if n not in _GH_CACHE:
        a, w = np.polynomial.hermite.hermgauss(n)
        _GH_CACHE[n] = (T(a), T(w / math.sqrt(math.pi)))
    return _GH_CACHE[n]


def expected_over_y_n(fn, gmm: GMM1D, sigma, n_nodes: int = 64):
    """E_{y ~ p_data, n ~ N(0, sigma^2)}[fn(y, n)]를 가우스-에르미트 2차원 구적법으로 계산한다(표본 없음)."""
    sigma = T(sigma)
    a, wa = _gh(n_nodes)
    total = T(0.0)
    for k in range(len(gmm.w)):
        y = gmm.m[k] + math.sqrt(2.0) * gmm.s[k] * a  # [n]
        n = math.sqrt(2.0) * sigma * a
        Y, N = torch.meshgrid(y, n, indexing="ij")
        W = wa[:, None] * wa[None, :]
        total = total + gmm.w[k] * (W * fn(Y, N)).sum()
    return total


def mmse(gmm: GMM1D, sigma, n_nodes=64):
    """E (D*(y + n; sigma) - y)^2, 최적 잡음 제거기의 제곱 오차."""
    return expected_over_y_n(lambda y, n: (gmm.denoise(y + n, sigma) - y) ** 2, gmm, sigma, n_nodes)


def expected_weighted_loss(gmm: GMM1D, sigma, D, weight, n_nodes=64):
    """lambda(sigma) E (D(y + n; sigma) - y)^2 (식 2, 105)."""
    return T(weight) * expected_over_y_n(lambda y, n: (D(y + n, sigma) - y) ** 2, gmm, sigma, n_nodes)


# ---------------------------------------------------------------------------
# 3. 잡음 일정과 시간 격자
# ---------------------------------------------------------------------------
def edm_sigmas(N: int, sigma_min=0.002, sigma_max=80.0, rho=7.0) -> torch.Tensor:
    """식 5. sigma_0 = sigma_max, sigma_{N-1} = sigma_min, sigma_N = 0. 길이 N + 1."""
    i = torch.arange(N, dtype=DT)
    s = (sigma_max ** (1 / rho) + i / (N - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return torch.cat([s, T([0.0])])


class EDMSchedule:
    """sigma(t) = t, s(t) = 1."""
    name = "edm"

    def __init__(self, sigma_min=0.002, sigma_max=80.0, rho=7.0):
        self.sigma_min, self.sigma_max, self.rho = sigma_min, sigma_max, rho

    def sigma(self, t): return T(t)
    def sigma_dot(self, t): return torch.ones_like(T(t))
    def s(self, t): return torch.ones_like(T(t))
    def s_dot(self, t): return torch.zeros_like(T(t))
    def t_steps(self, N): return edm_sigmas(N, self.sigma_min, self.sigma_max, self.rho)


class VPSchedule:
    """표 1 VP: sigma(t) = sqrt(exp(u) - 1), u = beta_d t^2 / 2 + beta_min t, s(t) = exp(-u / 2)."""
    name = "vp"

    def __init__(self, beta_d=19.9, beta_min=0.1, eps_s=1e-3):
        self.bd, self.bm, self.eps_s = beta_d, beta_min, eps_s

    def _u(self, t): return 0.5 * self.bd * T(t) ** 2 + self.bm * T(t)
    def sigma(self, t): return torch.sqrt(torch.expm1(self._u(t)))
    def s(self, t): return torch.exp(-0.5 * self._u(t))

    def sigma_dot(self, t):
        t = T(t)
        sg = self.sigma(t)
        return 0.5 * (self.bd * t + self.bm) * (sg + 1.0 / sg)

    def s_dot(self, t):
        t = T(t)
        return -0.5 * (self.bd * t + self.bm) * self.s(t)

    def t_steps(self, N):
        i = torch.arange(N, dtype=DT)
        t = 1 + i / (N - 1) * (self.eps_s - 1)
        return torch.cat([t, T([0.0])])


class VESchedule:
    """표 1 VE: sigma(t) = sqrt(t), s(t) = 1, t_i = sigma_max^2 (sigma_min^2 / sigma_max^2)^(i / (N-1))."""
    name = "ve"

    def __init__(self, sigma_min=0.02, sigma_max=100.0):
        self.sigma_min, self.sigma_max = sigma_min, sigma_max

    def sigma(self, t): return torch.sqrt(T(t))
    def sigma_dot(self, t): return 0.5 / torch.sqrt(T(t))
    def s(self, t): return torch.ones_like(T(t))
    def s_dot(self, t): return torch.zeros_like(T(t))

    def t_steps(self, N):
        i = torch.arange(N, dtype=DT)
        t = self.sigma_max ** 2 * (self.sigma_min ** 2 / self.sigma_max ** 2) ** (i / (N - 1))
        return torch.cat([t, T([0.0])])


class Counting:
    """D 호출 횟수(NFE)를 센다."""

    def __init__(self, D):
        self.D, self.n = D, 0

    def __call__(self, x, sigma):
        self.n += 1
        return self.D(x, sigma)


# ---------------------------------------------------------------------------
# 4. 샘플러
# ---------------------------------------------------------------------------
def ode_drift(D, sched, x, t):
    """알고리즘 1의 4행과 식 81: dx/dt = (sigma'/sigma + s'/s) x - (sigma' s / sigma) D(x / s; sigma)."""
    t = T(t)
    sg, sgd, s, sd = sched.sigma(t), sched.sigma_dot(t), sched.s(t), sched.s_dot(t)
    return (sgd / sg + sd / s) * x - (sgd * s / sg) * D(x / s, sg)


def ode_drift_from_score(score_fn, sched, x, t):
    """식 4를 점수로 직접 쓴 것: dx/dt = (s'/s) x - s^2 sigma' sigma grad_x log p(x / s; sigma). 식 81과 같아야 한다.
    x에 대한 기울기는 식 73에 따라 (1 / s) * score(x / s; sigma)이다."""
    t = T(t)
    sg, sgd, s, sd = sched.sigma(t), sched.sigma_dot(t), sched.s(t), sched.s_dot(t)
    return (sd / s) * x - s ** 2 * sgd * sg * score_fn(x / s, sg) / s


def heun_sample(D, sched, t_steps, x0, order: int = 2):
    """알고리즘 1. order = 1이면 오일러(6-8행 생략). x0는 이미 s(t0) sigma(t0) z로 스케일된 초기점."""
    x = x0
    for i in range(len(t_steps) - 1):
        ti, tn = t_steps[i], t_steps[i + 1]
        d = ode_drift(D, sched, x, ti)
        xn = x + (tn - ti) * d
        if order == 2 and sched.sigma(tn) != 0:
            d2 = ode_drift(D, sched, xn, tn)
            xn = x + (tn - ti) * (0.5 * d + 0.5 * d2)
        x = xn
    return x


def initial_points(sched, t_steps, n_grid: int) -> tuple[torch.Tensor, torch.Tensor]:
    """분위수 격자 z (표준정규)와 x0 = s(t0) sigma(t0) z. 반환: (x0, xhat0 = sigma(t0) z)."""
    z = normal_quantiles(n_grid)
    t0 = t_steps[0]
    sg0, s0 = sched.sigma(t0), sched.s(t0)
    return s0 * sg0 * z, sg0 * z


def stochastic_sample(D, t_steps, x0, eps, S_churn=0.0, S_tmin=0.0, S_tmax=float("inf"), S_noise=1.0,
                      heun: bool = True, eval_at_initial_state: bool = False):
    """알고리즘 2 (sigma(t) = t, s(t) = 1). eps[i]는 단계 i의 표준정규 잡음(호출자가 준다).

    eval_at_initial_state=True는 4절이 말한 오일러-마루야마식 평가(x_i, t_i에서 D를 평가)를 오일러 한 스텝으로 흉내 낸 변형이다.
    """
    N = len(t_steps) - 1
    x = x0
    for i in range(N):
        ti, tn = t_steps[i], t_steps[i + 1]
        gamma = min(S_churn / N, math.sqrt(2.0) - 1.0) if S_tmin <= float(ti) <= S_tmax else 0.0
        th = ti + gamma * ti
        xh = x + torch.sqrt(th ** 2 - ti ** 2) * S_noise * eps[i]
        if eval_at_initial_state:
            d = (x - D(x, ti)) / ti
        else:
            d = (xh - D(xh, th)) / th
        xn = xh + (tn - th) * d
        if heun and tn != 0 and not eval_at_initial_state:
            d2 = (xn - D(xn, tn)) / tn
            xn = xh + (tn - th) * (0.5 * d + 0.5 * d2)
        x = xn
    return x


def linear_sampler_output_variance(D_lin, t_steps, x0_std, **kw):
    """D가 x에 선형(영점 통과)이면 샘플러 출력은 x0와 eps_1..eps_N의 선형결합이다. 실제 구현에 기저 입력을 넣어
    계수를 구해 출력 분산을 정확히 계산한다(표본 없음): Var = (a0 x0_std)^2 + sum_j b_j^2."""
    N = len(t_steps) - 1
    zero = torch.zeros(N, 1, dtype=DT)
    a0 = stochastic_sample(D_lin, t_steps, T([1.0]), zero, **kw)[0]
    var = (a0 * x0_std) ** 2
    for j in range(N):
        e = torch.zeros(N, 1, dtype=DT)
        e[j, 0] = 1.0
        b = stochastic_sample(D_lin, t_steps, T([0.0]), e, **kw)[0]
        var = var + b ** 2
    return var


# ---------------------------------------------------------------------------
# 5. 기준 해와 국소 절단 오차
# ---------------------------------------------------------------------------
def rk4_flow(D, x, sig_a, sig_b, n: int, rho: float = 7.0):
    """sigma 영역의 확률 흐름 ODE dx/dsigma = (x - D(x; sigma)) / sigma (식 1, sigma = t)를 sigma_a에서 sigma_b(< sigma_a, > 0)까지
    RK4로 n 단계 적분한다. 격자는 sigma^(1/rho)에서 균등."""
    a, b = float(sig_a) ** (1 / rho), float(sig_b) ** (1 / rho)
    grid = (a + (b - a) * torch.arange(n + 1, dtype=DT) / n) ** rho

    def f(x, s):
        return (x - D(x, s)) / s

    for i in range(n):
        s0, s1 = grid[i], grid[i + 1]
        h = s1 - s0
        k1 = f(x, s0)
        k2 = f(x + 0.5 * h * k1, s0 + 0.5 * h)
        k3 = f(x + 0.5 * h * k2, s0 + 0.5 * h)
        k4 = f(x + h * k3, s1)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def reference_flow(D, xhat0, sigma_start, n: int = 3000, sigma_floor: float = 1e-5):
    """sigma_start에서 0까지의 기준 해. sigma_floor까지 RK4, 마지막 한 걸음은 오일러(= D(x; sigma_floor), 오차 O(sigma_floor^2))."""
    x = rk4_flow(D, xhat0, sigma_start, sigma_floor, n)
    return D(x, T(sigma_floor))


def local_truncation_error(D, x_a, sig_a, sig_b, method: str, n_ref: int = 400):
    """sigma_a의 점 x_a에서 sigma_b로 한 스텝(오일러 또는 헌)을 간 결과와 잘게 쪼갠 RK4 결과의 차이(부록 D.1의 tau)."""
    d = (x_a - D(x_a, T(sig_a))) / T(sig_a)
    h = T(sig_b) - T(sig_a)
    x_e = x_a + h * d
    if method == "heun" and float(sig_b) > 0:
        d2 = (x_e - D(x_e, T(sig_b))) / T(sig_b)
        x_e = x_a + h * (0.5 * d + 0.5 * d2)
    x_ref = rk4_flow(D, x_a, sig_a, sig_b, n_ref)
    return x_e - x_ref


# ---------------------------------------------------------------------------
# 6. 산술
# ---------------------------------------------------------------------------
def nfe_heun(N: int) -> int:
    """마지막 스텝은 오일러라 헌 N단계의 NFE는 2N - 1."""
    return 2 * N - 1


def lognormal_cdf(sigma, p_mean=-1.2, p_std=1.2):
    """ln(sigma) ~ N(P_mean, P_std^2)일 때 P(sigma' <= sigma)."""
    return torch.special.ndtr((torch.log(T(sigma)) - p_mean) / p_std)


def lognormal_quantile(q, p_mean=-1.2, p_std=1.2):
    return torch.exp(p_mean + p_std * torch.special.ndtri(T(q)))


def vp_sigma_train_cdf(sigma, beta_d=19.9, beta_min=0.1, eps_t=1e-5):
    """표 1 VP 학습: sigma^-1(sigma) ~ U(eps_t, 1). sigma의 CDF."""
    u = torch.log1p(T(sigma) ** 2)  # = beta_d t^2 / 2 + beta_min t
    t = (-beta_min + torch.sqrt(beta_min ** 2 + 2 * beta_d * u)) / beta_d
    return ((t - eps_t) / (1 - eps_t)).clamp(0, 1)


def ve_sigma_train_cdf(sigma, sigma_min=0.02, sigma_max=100.0):
    """표 1 VE 학습: ln(sigma) ~ U(ln sigma_min, ln sigma_max)."""
    return ((torch.log(T(sigma)) - math.log(sigma_min)) / (math.log(sigma_max) - math.log(sigma_min))).clamp(0, 1)


def expected_min_normals(k: int, n: int = 400001) -> float:
    """E[min of k iid N(0,1)] = -k int z phi(z) Phi(z)^(k-1) dz. 촘촘한 결정적 격자의 사다리꼴 적분."""
    z = torch.linspace(-12, 12, n, dtype=DT)
    phi = torch.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    f = z * phi * torch.special.ndtr(z) ** (k - 1)
    return float(-k * torch.trapezoid(f, z))


def iddpm_sigmas(M: int = 1000, C1: float = 0.001, C2: float = 0.008) -> torch.Tensor:
    """표 1 iDDPM 열의 u_j (u_M = 0, u_{j-1} = sqrt((u_j^2 + 1) / max(abar_{j-1} / abar_j, C1) - 1)), 길이 M + 1."""
    abar = lambda j: math.sin(0.5 * math.pi * j / M / (C2 + 1)) ** 2
    u = [0.0] * (M + 1)
    for j in range(M, 0, -1):
        u[j - 1] = math.sqrt((u[j] ** 2 + 1) / max(abar(j - 1) / abar(j), C1) - 1)
    return T(u)


def ddim_step(x_t, eps, abar_t, abar_prev):
    """DDIM 결정적 스텝 (DDIM 식 12, sigma = 0)."""
    x0_pred = (x_t - math.sqrt(1 - abar_t) * eps) / math.sqrt(abar_t)
    return math.sqrt(abar_prev) * x0_pred + math.sqrt(1 - abar_prev) * eps
