"""Rectified flow (Liu, Gong, Liu, 2022, arXiv:2209.03003) 최소 구현: 학습 없이 닫힌 식 속도장으로 성질을 검산한다.

신경망 v_theta 대신 속도장의 정확한 최솟값 v^X(x, t) = E[dX_t/dt | X_t = x] (식 2, 식 6)를 닫힌 식으로 쓴다.
X_0, X_1이 1차원 가우시안 혼합(Mix1D)이고 서로 독립이면 (X_t, dX_t/dt)는 성분별로 가우시안이라 v^X가 닫힌 식이고,
다차원 가우시안(결합 공분산을 가진 임의의 가우시안 결합)에서는 v^X가 x에 대한 선형식이라 행렬 ODE로 풀린다.
초기점은 분위수 격자나 에르미트 구적법 격자(결정적)이고, 기댓값은 가우스-에르미트·심프슨 구적법이다. 몬테카를로는 쓰지 않는다.

구성
  1. 1차원 혼합 분포, 격자, 보간 곡선 (RF, VP, sub-VP, VE): Mix1D, Interp
  2. 닫힌 식 속도장과 식 (4), 식 (5): velocity, velocity_eq4, nw_velocity
  3. 흐름 적분과 지표: flow, straightness, extrapolation_error, euler_pushforward, cost 계열, V(X)
  4. 다차원 가우시안 결합의 reflow (행렬 ODE): GaussCoupling, rectify_gaussian
  5. 논문 표 산술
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
# 1. 1차원 가우시안 혼합, 격자, 보간 곡선
# ---------------------------------------------------------------------------
class Mix1D:
    """1차원 가우시안 혼합. w: 무게, m: 평균, s: 표준편차."""

    def __init__(self, w, m, s):
        self.w, self.m, self.s = T(w), T(m), T(s)
        self.w = self.w / self.w.sum()

    @property
    def mean(self):
        return float((self.w * self.m).sum())

    @property
    def var(self):
        return float((self.w * (self.s ** 2 + self.m ** 2)).sum() - self.mean ** 2)

    def pdf(self, x):
        x = T(x)[..., None]
        return (self.w * torch.exp(-0.5 * ((x - self.m) / self.s) ** 2) / (self.s * math.sqrt(2 * math.pi))).sum(-1)

    def cdf(self, x):
        x = T(x)[..., None]
        return (self.w * torch.special.ndtr((x - self.m) / self.s)).sum(-1)

    def quantile(self, u, iters: int = 90):
        """cdf의 이분법 역함수(결정적). u는 (0, 1)의 텐서."""
        u = T(u)
        lo = torch.full_like(u, float((self.m - 12 * self.s).min()))
        hi = torch.full_like(u, float((self.m + 12 * self.s).max()))
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            below = self.cdf(mid) < u
            lo = torch.where(below, mid, lo)
            hi = torch.where(below, hi, mid)
        return 0.5 * (lo + hi)


def gauss(m, s):
    return Mix1D([1.0], [m], [s])


def quantile_grid(mix: Mix1D, n: int):
    """분위수 격자: u_i = (i + 1/2)/n의 분위수. 모든 점의 무게는 1/n. (n <= 4096)"""
    u = (torch.arange(n, dtype=DT) + 0.5) / n
    return mix.quantile(u), torch.full((n,), 1.0 / n, dtype=DT), u


def gh_nodes(k: int):
    """확률가중 에르미트 구적법 노드 z_k와 무게 (sum = 1): E[f(Z)] = sum w_k f(z_k), Z ~ N(0, 1)."""
    x, w = np.polynomial.hermite.hermgauss(k)
    return T(np.sqrt(2.0) * x), T(w / np.sqrt(np.pi))


def hermite_grid(mix: Mix1D, k: int = 64):
    """혼합의 성분마다 에르미트 노드를 둔 구적법 격자(결정적). 점 수 = 성분 수 x k."""
    z, wz = gh_nodes(k)
    xs = (mix.m[:, None] + mix.s[:, None] * z[None, :]).reshape(-1)
    ws = (mix.w[:, None] * wz[None, :]).reshape(-1)
    return xs, ws


def simpson_weights(n_intervals: int) -> torch.Tensor:
    """[0, 1]을 n_intervals(짝수)로 나눈 심프슨 무게 (합 = 1)."""
    assert n_intervals % 2 == 0
    w = torch.ones(n_intervals + 1, dtype=DT)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return w / (3.0 * n_intervals)


@dataclass(frozen=True)
class Interp:
    """X_t = alpha_t X1 + beta_t X0 (논문 2.3절). 반환: (alpha, alpha', beta, beta', beta*beta').
    beta*beta'는 beta -> 0인 끝(VP의 t = 1)에서도 유한하게 따로 계산한다."""
    name: str
    fn: callable

    def __call__(self, t):
        return self.fn(T(t))


def rf_interp() -> Interp:
    """선형 보간 alpha = t, beta = 1 - t (식 1)."""
    return Interp("RF", lambda t: (t, T(1.0), 1 - t, T(-1.0), -(1 - t)))


def _vp_alpha(t, a=19.9, b=0.1):
    al = torch.exp(-0.25 * a * (1 - t) ** 2 - 0.5 * b * (1 - t))
    dal = al * (0.5 * a * (1 - t) + 0.5 * b)
    return al, dal


def vp_interp(a=19.9, b=0.1) -> Interp:
    """VP ODE (식 7, 8): alpha는 식 (7), beta = sqrt(1 - alpha^2)."""
    def fn(t):
        al, dal = _vp_alpha(t, a, b)
        be = torch.sqrt(torch.clamp(1 - al ** 2, min=0.0))
        bdb = -al * dal
        dbe = torch.where(be > 1e-12, bdb / torch.clamp(be, min=1e-12), torch.zeros_like(be))
        return al, dal, be, dbe, bdb
    return Interp("VP", fn)


def subvp_interp(a=19.9, b=0.1) -> Interp:
    """sub-VP ODE (식 7, 8): beta = 1 - alpha^2."""
    def fn(t):
        al, dal = _vp_alpha(t, a, b)
        be = 1 - al ** 2
        dbe = -2 * al * dal
        return al, dal, be, dbe, be * dbe
    return Interp("subVP", fn)


def vp_const_speed_interp() -> Interp:
    """논문 그림 5의 마지막 열: VP의 곡선은 그대로 두고 alpha_t = t로 시간만 바꾼 것 (beta = sqrt(1 - t^2))."""
    def fn(t):
        be = torch.sqrt(torch.clamp(1 - t ** 2, min=0.0))
        bdb = -t
        dbe = torch.where(be > 1e-12, bdb / torch.clamp(be, min=1e-12), torch.zeros_like(be))
        return t, T(1.0), be, dbe, bdb
    return Interp("VP_const_speed", fn)


def ve_interp(sigma_min=0.01, sigma_max=3.0) -> Interp:
    """VE ODE (2.3.1절): alpha = 1, beta = sigma_min sqrt(r^(2(1-t)) - 1), r = sigma_max/sigma_min."""
    r = sigma_max / sigma_min
    lr = math.log(r)

    def fn(t):
        p = torch.exp(2 * (1 - t) * lr)
        be = sigma_min * torch.sqrt(p - 1)
        bdb = -(sigma_min ** 2) * p * lr
        dbe = torch.where(be > 1e-12, bdb / torch.clamp(be, min=1e-12), torch.zeros_like(be))
        return T(1.0), T(0.0), be, dbe, bdb
    return Interp("VE", fn)


# ---------------------------------------------------------------------------
# 2. 닫힌 식 속도장
# ---------------------------------------------------------------------------
def _components(pi0: Mix1D, pi1: Mix1D, ip: Interp, t):
    """(X_0 성분 i, X_1 성분 j)마다 X_t의 평균·분산, dX_t/dt의 평균, 공분산 Cov(dX_t/dt, X_t)와 무게."""
    a, da, b, db, bdb = ip(t)
    m0, s0, m1, s1 = pi0.m[:, None], pi0.s[:, None], pi1.m[None, :], pi1.s[None, :]
    mean = (a * m1 + b * m0).reshape(-1)
    var = (a ** 2 * s1 ** 2 + b ** 2 * s0 ** 2).reshape(-1)
    dmean = (da * m1 + db * m0).reshape(-1)
    cov = (da * a * s1 ** 2 + bdb * s0 ** 2).reshape(-1)
    w = (pi0.w[:, None] * pi1.w[None, :]).reshape(-1)
    return w, mean, var, dmean, cov


def velocity(x, t, pi0: Mix1D, pi1: Mix1D, ip: Interp):
    """v^X(x, t) = E[dX_t/dt | X_t = x] (정의 3.1). X_0, X_1 독립이고 성분별 가우시안이라 닫힌 식이다.
    X_t = alpha X1 + beta X0 꼴이면 성분 (i, j)에서 (dX, X_t)가 결합 가우시안이므로 조건부 평균이 선형식."""
    x = T(x)
    w, mean, var, dmean, cov = _components(pi0, pi1, ip, t)
    xx = x[..., None]
    logp = torch.log(w) - 0.5 * (xx - mean) ** 2 / var - 0.5 * torch.log(var)
    r = torch.softmax(logp, dim=-1)
    return (r * (dmean + cov / var * (xx - mean))).sum(-1)


def marginal(t, pi0: Mix1D, pi1: Mix1D, ip: Interp) -> Mix1D:
    """Law(X_t)는 성분 (i, j)의 가우시안 혼합 (정리 3.3에서 Law(Z_t)와 같다)."""
    w, mean, var, _, _ = _components(pi0, pi1, ip, t)
    return Mix1D(w, mean, torch.sqrt(var))


def velocity_eq4(z, t, pi0: Mix1D, pi1: Mix1D, k: int = 200):
    """식 (4): v^X(z, t) = E[(X1 - z)/(1 - t) eta_t(X1, z)], eta = rho((z - t X1)/(1 - t)) / E rho(...).
    X_0의 밀도 rho는 pi0, 기댓값은 X_1 ~ pi1 성분별 에르미트 구적법. 선형 보간 전용(t < 1).
    t가 1에 가까우면 rho((z - t x1)/(1 - t))가 x1에서 좁아져 노드 200개로는 해상도가 모자란다(t = 0.9에서 오차 1e-6)."""
    z = T(z)
    x1, w1 = hermite_grid(pi1, k)
    arg = (z[..., None] - t * x1) / (1 - t)
    rho = pi0.pdf(arg)
    eta = rho / (w1 * rho).sum(-1, keepdim=True)
    return (w1 * (x1 - z[..., None]) / (1 - t) * eta).sum(-1)


def nw_velocity(z, t, h: float, pi0: Mix1D, pi1: Mix1D, k: int = 96):
    """식 (5)의 Nadaraya-Watson 추정량 v^{X,h}(z, t) = E[(X1 - z)/(1 - t) omega_h(X_t, z)] (가우시안 커널).
    pi0가 가우시안 하나이면 X_0에 대한 기댓값이 닫힌 식이라 X_1의 구적법만 남는다(h가 작아도 정확)."""
    assert len(pi0.w) == 1
    z = T(z)
    x1, w1 = hermite_grid(pi1, k)
    mu = t * x1 + (1 - t) * pi0.m[0]
    tau2 = ((1 - t) * pi0.s[0]) ** 2
    s2 = h ** 2 + tau2
    kern = h / torch.sqrt(s2) * torch.exp(-0.5 * (z[..., None] - mu) ** 2 / s2)  # E_{X0}[kappa_h(X_t, z)] given X1
    num = (w1 * (x1 - z[..., None]) / (1 - t) * kern).sum(-1)
    return num / (w1 * kern).sum(-1)


# ---------------------------------------------------------------------------
# 3. 흐름 적분과 지표
# ---------------------------------------------------------------------------
def rk4_path(vfun, x0, n_steps: int):
    """dZ/dt = vfun(Z, t)를 t = 0..1에서 균일 RK4 n_steps로 적분해 (n_steps + 1, n) 경로를 준다."""
    h = 1.0 / n_steps
    z = T(x0).clone()
    out = [z]
    for i in range(n_steps):
        t = i * h
        k1 = vfun(z, t)
        k2 = vfun(z + 0.5 * h * k1, t + 0.5 * h)
        k3 = vfun(z + 0.5 * h * k2, t + 0.5 * h)
        k4 = vfun(z + h * k3, t + h)
        z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(z)
    return torch.stack(out)


def flow(x0, pi0, pi1, ip, n_steps: int = 200):
    """1-rectified flow(또는 보간 ip가 유도한 흐름)의 경로."""
    return rk4_path(lambda z, t: velocity(z, t, pi0, pi1, ip), x0, n_steps)


def euler_path(vfun, x0, n_steps: int):
    """논문 5절의 기본 샘플러: 균일 스텝 1/N의 오일러. (n_steps + 1, n) 경로."""
    h = 1.0 / n_steps
    z = T(x0).clone()
    out = [z]
    for i in range(n_steps):
        z = z + h * vfun(z, i * h)
        out.append(z)
    return torch.stack(out)


def straightness(path, w, vfun):
    """식 (3): S(Z) = int_0^1 E[(Z_1 - Z_0 - dZ_t/dt)^2] dt. dZ_t/dt = v(Z_t, t), 심프슨 적분, 무게 w는 초기점의 무게."""
    n = path.shape[0] - 1
    ts = torch.arange(n + 1, dtype=DT) / n
    sw = simpson_weights(n)
    d = path[-1] - path[0]
    vals = torch.stack([((d - vfun(path[i], float(ts[i]))) ** 2 * w).sum() for i in range(n + 1)])
    return float((sw * vals).sum())


def extrapolation_error(path, vfun, ts_eval):
    """그림 10의 양: z_hat_1^t = z_t + (1 - t) v(z_t, t)와 실제 Z_1의 평균제곱 차이를 t별로 (무게 없이 평균하지 않고 호출 쪽이 무게를 준다)."""
    n = path.shape[0] - 1
    out = []
    for t in ts_eval:
        i = int(round(t * n))
        zt = path[i]
        out.append((zt + (1 - t) * vfun(zt, i / n) - path[-1]))
    return out


def coupling_interp_straightness(z0, z1, w, ip: Interp, n: int = 400):
    """결정적 단조 결합 (z0, z1)을 보간 ip(X_t = alpha_t z1 + beta_t z0)로 잇고, 그 경로(1차원 단조 결합이면 경로가 서로 만나지 않아
    흐름이 경로를 그대로 따른다)의 S = int E[(X_1 - X_0 - dX_t/dt)^2] dt를 잰다. 선형 보간이면 0, 비선형 보간이면 (beta'가 유한한 경우) 0이 아니다."""
    a0, _, b0, _, _ = ip(0.0)
    x_start = a0 * z1 + b0 * z0
    ts = torch.arange(n + 1, dtype=DT) / n
    vals = []
    for t in ts:
        _, da, _, db, _ = ip(float(t))
        vals.append((w * ((z1 - x_start) - (da * z1 + db * z0)) ** 2).sum())
    return float((simpson_weights(n) * torch.stack(vals)).sum())


def weighted_mean(x, w):
    return float((x * w).sum())


def pushforward_w2(z1, w, target: Mix1D):
    """1차원 W2 (정확: 분위수 결합). z1을 정렬하고 같은 분위수 수준에서 target의 분위수와 비교한다(무게는 균일 격자 전제)."""
    zs, _ = torch.sort(z1)
    n = zs.numel()
    u = (torch.arange(n, dtype=DT) + 0.5) / n
    q = target.quantile(u)
    return float(torch.sqrt(((zs - q) ** 2).mean()))


def indep_cost(pi0: Mix1D, pi1: Mix1D, c, k: int = 96):
    """독립 결합의 E[c(X1 - X0)]: X1 - X0는 성분 (i, j)의 가우시안 혼합이라 구적법으로 정확하다."""
    z, wz = gh_nodes(k)
    mean = (pi1.m[None, :] - pi0.m[:, None]).reshape(-1)
    sd = torch.sqrt(pi1.s[None, :] ** 2 + pi0.s[:, None] ** 2).reshape(-1)
    w = (pi0.w[:, None] * pi1.w[None, :]).reshape(-1)
    vals = c(mean[:, None] + sd[:, None] * z[None, :])
    return float((w[:, None] * wz[None, :] * vals).sum())


def coupling_cost(z0, z1, w, c):
    return float((w * c(z1 - z0)).sum())


def V_indep(pi0: Mix1D, pi1: Mix1D, ip: Interp | None = None, n_t: int = 64, k: int = 64):
    """식 (12): V = int_0^1 E[|X1 - X0 - E[X1 - X0 | X_t]|^2] dt = int (E D^2 - E v(X_t, t)^2) dt (선형 보간, 독립 결합).
    시간은 가우스-르장드르 n_t점, X_t의 기댓값은 성분별 에르미트 구적법."""
    ip = ip or rf_interp()
    z, wz = gh_nodes(k)
    xt_, wt_ = np.polynomial.legendre.leggauss(n_t)
    ts, wts = T(0.5 * (xt_ + 1)), T(0.5 * wt_)
    ed2 = float((pi0.w[:, None] * pi1.w[None, :] * ((pi1.m[None, :] - pi0.m[:, None]) ** 2
                + pi1.s[None, :] ** 2 + pi0.s[:, None] ** 2)).sum())
    tot = 0.0
    for t, wt in zip(ts, wts):
        mk = marginal(float(t), pi0, pi1, ip)
        xs, ws = hermite_grid(mk, k)
        ev2 = float((ws * velocity(xs, float(t), pi0, pi1, ip) ** 2).sum())
        tot += float(wt) * (ed2 - ev2)
    return tot


# ---------------------------------------------------------------------------
# 4. 다차원 가우시안 결합의 rectification (행렬 ODE)
#    (X0, X1)이 결합 가우시안이면 E[X1 - X0 | X_t = x] = dbar + A_t (x - m_t), A_t = C_t Sigma_t^{-1}.
# ---------------------------------------------------------------------------
@dataclass
class GaussCoupling:
    """평균 m0, m1, 공분산 S0, S1, 교차 공분산 S01 = Cov(X0, X1)을 가진 결합 가우시안."""
    m0: torch.Tensor
    m1: torch.Tensor
    S0: torch.Tensor
    S1: torch.Tensor
    S01: torch.Tensor

    @staticmethod
    def independent(m0, m1, S0, S1):
        m0, m1, S0, S1 = T(m0), T(m1), T(S0), T(S1)
        return GaussCoupling(m0, m1, S0, S1, torch.zeros_like(S0))

    def mt(self, t):
        return t * self.m1 + (1 - t) * self.m0

    def Sigma_t(self, t):
        cross = self.S01 + self.S01.T
        return t ** 2 * self.S1 + t * (1 - t) * cross + (1 - t) ** 2 * self.S0

    def C_t(self, t):
        """Cov(D, X_t), D = X1 - X0 (일반적으로 대칭 아님)."""
        S10 = self.S01.T
        return t * self.S1 + (1 - t) * S10 - t * self.S01 - (1 - t) * self.S0

    def A_t(self, t):
        return self.C_t(t) @ torch.linalg.inv(self.Sigma_t(t))

    def cov_D(self):
        return self.S0 + self.S1 - self.S01 - self.S01.T

    def mean_cost2(self):
        """E|X1 - X0|^2."""
        d = self.m1 - self.m0
        return float(d @ d + torch.trace(self.cov_D()))

    def V(self, n: int = 200):
        """식 (12)의 V = int (tr Cov(D) - tr(C_t Sigma_t^{-1} C_t^T)) dt, 심프슨."""
        ts = torch.arange(n + 1, dtype=DT) / n
        vals = []
        for t in ts:
            t = float(t)
            C, Sg = self.C_t(t), self.Sigma_t(t)
            vals.append(torch.trace(self.cov_D()) - torch.trace(C @ torch.linalg.solve(Sg, C.T)))
        return float((simpson_weights(n) * torch.stack(vals)).sum())


def flow_matrix(gc: GaussCoupling, n: int = 400):
    """y = Z_t - m_t는 dy/dt = A_t y를 따르므로 y_t = Phi_t y_0, dPhi/dt = A_t Phi, Phi_0 = I. RK4.
    반환: Phi의 경로 (n + 1, d, d)."""
    d = gc.m0.numel()
    Phi = torch.eye(d, dtype=DT)
    out = [Phi]
    h = 1.0 / n
    for i in range(n):
        t = i * h
        k1 = gc.A_t(t) @ Phi
        k2 = gc.A_t(t + h / 2) @ (Phi + h / 2 * k1)
        k3 = gc.A_t(t + h / 2) @ (Phi + h / 2 * k2)
        k4 = gc.A_t(t + h) @ (Phi + h * k3)
        Phi = Phi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(Phi)
    return torch.stack(out)


def gaussian_straightness(gc: GaussCoupling, Phis):
    """S(Z) = int tr[((T - I) - A_t Phi_t) S0 ((T - I) - A_t Phi_t)^T] dt (Z_0 ~ N(m0, S0), 식 3)."""
    n = Phis.shape[0] - 1
    Tm = Phis[-1]
    I = torch.eye(Tm.shape[0], dtype=DT)
    vals = []
    for i in range(n + 1):
        M = (Tm - I) - gc.A_t(i / n) @ Phis[i]
        vals.append(torch.trace(M @ gc.S0 @ M.T))
    return float((simpson_weights(n) * torch.stack(vals)).sum())


def rectify_gaussian(gc: GaussCoupling, n: int = 400):
    """Rectify((X0, X1)) = (Z0, Z1) (식 1, 정리 3.3). 반환: 새 결합, 흐름 사상 T = Phi_1, 경로 Phi, S(Z), V(X), 비용."""
    Phis = flow_matrix(gc, n)
    Tm = Phis[-1]
    new = GaussCoupling(gc.m0, gc.m1, gc.S0, Tm @ gc.S0 @ Tm.T, gc.S0 @ Tm.T)
    # Z_1 = m1 + T (Z_0 - m0): 평균은 m1, 공분산은 T S0 T^T (정리 3.3이 S1과 같음을 주장), 교차 공분산 S0 T^T.
    return {"coupling": new, "T": Tm, "Phis": Phis, "S": gaussian_straightness(gc, Phis), "V": gc.V(n),
            "cost": new.mean_cost2()}


def sqrtm_psd(M):
    w, U = torch.linalg.eigh((M + M.T) / 2)
    return (U * torch.sqrt(torch.clamp(w, min=0.0))) @ U.T


def bures_w2sq(m0, m1, S0, S1):
    """가우시안 사이의 2-Wasserstein 제곱 (닫힌 식): |m1 - m0|^2 + tr(S0 + S1 - 2 (S0^{1/2} S1 S0^{1/2})^{1/2})."""
    m0, m1, S0, S1 = T(m0), T(m1), T(S0), T(S1)
    r = sqrtm_psd(S0)
    d = m1 - m0
    return float(d @ d + torch.trace(S0 + S1 - 2 * sqrtm_psd(r @ S1 @ r)))


# ---------------------------------------------------------------------------
# 5. 논문 표 산술
# ---------------------------------------------------------------------------
def vp_alpha_beta(t, a=19.9, b=0.1):
    al, _ = _vp_alpha(T(t), a, b)
    return float(al), float(torch.sqrt(1 - al ** 2))


def theorem_37_bound(K: int, e_cost2: float) -> float:
    """정리 3.7: sum_{k=0}^{K} [S(Z^{k+1}) + V(Z^k)] <= E|X1 - X0|^2, 따라서 K + 1개 항의 최솟값은 E/(K + 1) 이하."""
    return e_cost2 / (K + 1)
