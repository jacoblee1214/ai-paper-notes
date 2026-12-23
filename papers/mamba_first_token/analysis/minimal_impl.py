"""First-Token Attraction in Mamba Dynamics (arXiv:2611.08303)의 토큰 동역학 최소 구현.

학습, 사전학습 가중치, 데이터셋을 쓰지 않는다. 고정 시드의 작은 행렬(D <= 64, 토큰 <= 32,
층 <= 256)에서 논문의 동역학 식을 결정적으로 적분하거나 한 번 평가해 식·정리의 성질을 확인한다.
CPU, float64, 몬테카를로 없음(초기값은 고정 시드 또는 손으로 구성).

구성
  S6 층              식 (1)-(3) 순차 재귀 / 식 (4)-(5) 닫힌 꼴
  일반 흐름          식 (6)-(8)  구 위의 흐름 (채널별 Delta_d, a_d)
  동질 흐름          식 (10)-(11) 과 부록 식 (27)  (S_Delta,d = alpha, a_d = a)
  첫 토큰 흐름       식 (9), (17)-(19)
  이산 층            x <- normalize(x + h y)  (식 (6)의 오일러 이산화)
  선형화             정합 상태와 안장점의 야코비안
"""
from __future__ import annotations

import itertools
import math

import torch
import torch.nn.functional as F

DT = torch.float64
# 정합 상태에서 첫 토큰이 아닌 좌표의 수축 지수: ln(1+e) - ln 2
LN_RATE = math.log((1.0 + math.e) / 2.0)


# ----------------------------------------------------------------------------
# 고정 시드 재료
# ----------------------------------------------------------------------------
def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def randn(g: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=g, dtype=DT)


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True)


def sym_matrix(D: int, seed: int, shift: float = 0.0) -> torch.Tensor:
    """대칭 행렬 (M + M^T) / (2 sqrt(D)) + shift * I. shift가 작으면 부정부호."""
    M = randn(gen(seed), D, D)
    return (M + M.T) / (2.0 * math.sqrt(D)) + shift * torch.eye(D, dtype=DT)


def pd_matrix(D: int, seed: int, shift: float = 0.5) -> torch.Tensor:
    M = randn(gen(seed), D, D)
    return M @ M.T / D + shift * torch.eye(D, dtype=DT)


# ----------------------------------------------------------------------------
# S6 층: 식 (1)-(5)
# ----------------------------------------------------------------------------
def delta_all(X: torch.Tensor, Sdelta: torch.Tensor) -> torch.Tensor:
    """Delta_d(x_l) = softplus(S_Delta,d . x_l). X: (L, D), Sdelta의 d번째 열이 S_Delta,d. 반환 (L, D)."""
    return F.softplus(X @ Sdelta)


def s6_recurrence(X, SB, SC, Sdelta, a):
    """식 (1)-(3) 그대로의 순차 재귀. SB, SC: (N, D), a: (D,). 반환 y (L, D)."""
    L, D = X.shape
    N = SB.shape[0]
    dl = delta_all(X, Sdelta)
    y = torch.zeros(L, D, dtype=DT)
    h = torch.zeros(D, N, dtype=DT)
    for l in range(L):
        Abar = torch.exp(-a[:, None] * dl[l][:, None])            # (D, 1)
        Bv = SB @ X[l]                                            # (N,)
        h = Abar * h + dl[l][:, None] * Bv[None, :] * X[l][:, None]
        y[l] = h @ (SC @ X[l])
    return y


def mamba_coeffs(X, SBC, Sdelta, a):
    """식 (5)/(8)의 A[l, j, d] (j <= l, 나머지는 0). Delta는 x_j 쪽(수신 토큰이 아니라 입력 토큰)."""
    L, D = X.shape
    dl = delta_all(X, Sdelta)
    c = torch.cumsum(dl, 0)
    G = X @ SBC @ X.T
    expo = torch.exp(-a[None, None, :] * (c[:, None, :] - c[None, :, :]))   # sum_{k=j+1}^l
    A = G[:, :, None] * dl[None, :, :] * expo
    return A * torch.tril(torch.ones(L, L, dtype=DT))[:, :, None]


def s6_closed_form(X, SBC, Sdelta, a):
    """식 (4): y_l = sum_{j<=l} A_lj x_j (A_lj는 대각)."""
    return torch.einsum("ljd,jd->ld", mamba_coeffs(X, SBC, Sdelta, a), X)


def project(X, V):
    """P_x(v) = v - <v, x> x (행마다)."""
    return V - (V * X).sum(-1, keepdim=True) * X


def field_general(X, SBC, Sdelta, a):
    """식 (6): dx_l/dt = P_{x_l}( sum_{j<=l} A_lj x_j )."""
    return project(X, s6_closed_form(X, SBC, Sdelta, a))


# ----------------------------------------------------------------------------
# 동질 흐름: 식 (10)-(11), (27)
# ----------------------------------------------------------------------------
def hom_a(X, alpha, a, variant: str = "j"):
    """양의 스칼라 a_lj (j < l), 부록 식 (27)의 a_ij.

    variant "j": Delta(x_j) exp(-a sum_{k=j+1}^l Delta(x_k))   (식 (5), (8)에서 유도되는 것)
    variant "l": Delta(x_l) exp(-a sum_{k=j+1}^l Delta(x_k))   (식 (11), (27)에 인쇄된 것)
    """
    dl = F.softplus(X @ alpha)
    c = torch.cumsum(dl, 0)
    expo = torch.exp(-a * (c[:, None] - c[None, :]))
    pref = dl[None, :] if variant == "j" else dl[:, None]
    return torch.tril(pref * expo, -1)


def hom_coeffs(X, S, alpha, a, variant: str = "j"):
    """스칼라 계수 A_lj = <x_l, S x_j> a_lj (j < l)."""
    return (X @ S @ X.T) * hom_a(X, alpha, a, variant)


def field_hom(X, S, alpha, a, variant: str = "j"):
    """식 (10): dx_l/dt = sum_{j<l} A_lj P_{x_l}(x_j). 첫 토큰은 정지."""
    A = hom_coeffs(X, S, alpha, a, variant)
    XX = X @ X.T
    return A @ X - (A * XX).sum(1, keepdim=True) * X


def pair_vars(X, S):
    """X_ij = <x_i, x_j>, U_ij = <x_i, S x_j>."""
    return X @ X.T, X @ S @ X.T


# ----------------------------------------------------------------------------
# 첫 토큰 흐름: 식 (17)-(19)
# ----------------------------------------------------------------------------
def first_token_field(y, S, Sdelta):
    """y_i' = <S y, y> (Delta_i(y) - Dbar(y)) y_i."""
    d = F.softplus(y @ Sdelta)
    dbar = (d * y * y).sum()
    q = y @ S @ y
    return q * (d - dbar) * y


def first_token_equilibria(Sdelta, tol: float = 1e-9):
    """정리 B.1의 유형 1 평형점을 모든 지지 집합 A에 대해 열거한다.

    지지가 A인 y가 평형이려면 모든 i in A에 대해 (S_Delta,i - S_Delta,k1) . y = 0.
    """
    D = Sdelta.shape[0]
    out = []
    for r in range(1, D + 1):
        for A in itertools.combinations(range(D), r):
            A = list(A)
            if r == 1:
                v = torch.zeros(D, dtype=DT)
                v[A[0]] = 1.0
                out += [v, -v]
                continue
            sub = Sdelta[A]                                           # (r, D) 행 = 좌표
            M = torch.stack([sub[:, j] - sub[:, A[0]] for j in A[1:]])  # (r-1, r)
            _, sv, Vh = torch.linalg.svd(M)
            if sv.min() < tol:
                continue
            nv = Vh[-1]
            if (nv.abs() > tol).all():
                v = torch.zeros(D, dtype=DT)
                v[A] = nv
                out += [v, -v]
    return out


def phi_rate_2d(phi, lam, Sdelta):
    """D = 2에서 y = (cos phi, sin phi)의 phi'. 정의식: q y1 y2 (Delta_2 - Delta_1)."""
    y = torch.stack([torch.cos(phi), torch.sin(phi)], -1)
    d = F.softplus(y @ Sdelta)
    q = lam[0] * y[..., 0] ** 2 + lam[1] * y[..., 1] ** 2
    return q * y[..., 0] * y[..., 1] * (d[..., 1] - d[..., 0])


def phi_rate_2d_paper(phi, lam, Sdelta):
    """부록 정리 B.7의 인쇄된 식. 괄호를 인쇄된 대로 읽은 것(두 번째 항만 곱해짐)과
    괄호를 보충한 것을 함께 돌려준다."""
    R1, R2 = Sdelta[:, 0].norm(), Sdelta[:, 1].norm()
    al = torch.atan2(Sdelta[1, 0], Sdelta[0, 0])
    be = torch.atan2(Sdelta[1, 1], Sdelta[0, 1])
    h = lambda R, u: 0.25 * torch.log1p(torch.exp(R * torch.cos(u)))
    dh = h(R2, phi - be) - h(R1, phi - al)
    as_printed = (lam[0] + lam[1]) + (lam[0] - lam[1]) * torch.cos(2 * phi) * torch.sin(2 * phi) * dh
    bracketed = ((lam[0] + lam[1]) + (lam[0] - lam[1]) * torch.cos(2 * phi)) * torch.sin(2 * phi) * dh
    return as_printed, bracketed


# ----------------------------------------------------------------------------
# 적분과 이산 층
# ----------------------------------------------------------------------------
def integrate(f, X0, T: float, dt: float, renorm: bool = True):
    """고전 RK4. f(X, t) -> dX. 단계마다 구 위로 재정규화하고 재정규화 전 노름 편차 최대값을 센다.
    반환: ts (n+1,), traj (n+1, L, D), max_norm_drift."""
    X = X0.clone()
    n = int(round(T / dt))
    ts = torch.arange(n + 1, dtype=DT) * dt
    traj = torch.empty((n + 1,) + tuple(X.shape), dtype=DT)
    traj[0] = X
    drift = 0.0
    for k in range(n):
        t = k * dt
        k1 = f(X, t)
        k2 = f(X + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = f(X + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = f(X + dt * k3, t + dt)
        X = X + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        nrm = X.norm(dim=-1, keepdim=True)
        drift = max(drift, (nrm - 1).abs().max().item())
        if renorm:
            X = X / nrm
        traj[k + 1] = X
    return ts, traj, drift


def discrete_layers(X0, h: float, n_layers: int, SBC, Sdelta, a):
    """깊은 Mamba를 오일러 한 걸음씩: x <- normalize(x + h * (sum_{j<=l} A_lj x_j)). 식 (6)의 이산판."""
    X = X0.clone()
    for _ in range(n_layers):
        X = X + h * s6_closed_form(X, SBC, Sdelta, a)
        X = X / X.norm(dim=-1, keepdim=True)
    return X


def fit_rate(ts, dist, t0: float, t1: float) -> float:
    """log dist의 [t0, t1] 구간 최소제곱 기울기의 부호를 바꾼 값(수축률 > 0)."""
    m = (ts >= t0) & (ts <= t1)
    t = ts[m]
    y = torch.log(dist[m])
    tc = t - t.mean()
    return float(-(tc * (y - y.mean())).sum() / (tc * tc).sum())


def fit_rate_band(ts, dist, hi: float = 1e-3, lo: float = 1e-9) -> float:
    """dist가 [lo, hi]에 있는 구간(선형화가 맞고 반올림 바닥보다 위)에서 수축률을 적합한다."""
    m = (dist < hi) & (dist > lo)
    t = ts[m]
    y = torch.log(dist[m])
    tc = t - t.mean()
    return float(-(tc * (y - y.mean())).sum() / (tc * tc).sum())


# ----------------------------------------------------------------------------
# 정합 상태의 예측 지수와 야코비안
# ----------------------------------------------------------------------------
def consensus_coeffs(alpha, x1, a, signs, gamma_unused=None, variant: str = "j"):
    """토큰 x_k = s_k x1 (s_1 = +1)에서의 계수 a_ij* (i > j). 행렬 (L, L)."""
    s = torch.as_tensor(signs, dtype=DT)
    X = s[:, None] * x1[None, :]
    dl = F.softplus(X @ alpha)
    c = torch.cumsum(dl, 0)
    expo = torch.exp(-a * (c[:, None] - c[None, :]))
    pref = dl[None, :] if variant == "j" else dl[:, None]
    return torch.tril(pref * expo, -1)


def consensus_rates(S, alpha, x1, a, signs, variant: str = "j"):
    """lambda_i = gamma * sum_{j<i} a_ij* (i = 2..L). 정합 상태의 선형화 고유값은 -lambda_i (각 D-1중)."""
    gamma = float(x1 @ S @ x1)
    A = consensus_coeffs(alpha, x1, a, signs, variant=variant)
    return gamma * A.sum(1)[1:]


def tangent_jacobian(f, Xstar, free):
    """f(X) -> (L, D). free 토큰만 흔들고, 그 토큰들의 접공간 위에서의 야코비안(고유값 계산용)을 돌려준다."""
    L, D = Xstar.shape
    free = list(free)

    def g(z):
        rows = []
        for i in range(L):
            rows.append(z[free.index(i)] if i in free else Xstar[i])
        return f(torch.stack(rows))[free].reshape(-1)

    z0 = Xstar[free].clone()
    J = torch.autograd.functional.jacobian(g, z0).reshape(len(free) * D, len(free) * D)
    blocks = []
    for i in free:
        P = torch.eye(D, dtype=DT) - torch.outer(Xstar[i], Xstar[i])
        w, V = torch.linalg.eigh(P)
        blocks.append(V[:, w > 0.5])                              # (D, D-1)
    B = torch.block_diag(*blocks)
    return B.T @ J @ B


def sorted_real_eigs(M):
    return torch.sort(torch.linalg.eigvals(M).real).values


# ----------------------------------------------------------------------------
# 은닉 어텐션 sink 지표 (부록 C 식 (37))
# ----------------------------------------------------------------------------
def sink_importance(A):
    """alpha_k = (1/(T-k+1)) sum_{i>=k} A[i, k]. A: (T, T) 하삼각 은닉 어텐션 행렬."""
    T = A.shape[0]
    return torch.stack([A[k:, k].sum() / (T - k) for k in range(T)])


# ----------------------------------------------------------------------------
# 고정 시드 설정
# ----------------------------------------------------------------------------
def cluster_setup(D: int = 8, L: int = 5, seed: int = 3, a: float = 0.7, alpha_norm: float = 0.8,
                  shift: float = 0.8):
    """동질 흐름의 고정 설정. S는 대칭이고(부정부호일 수 있음) <x1, S x1> > 0이 되도록 x1을 고른다."""
    S = sym_matrix(D, seed, shift=shift)
    g = gen(seed + 100)
    w, V = torch.linalg.eigh(S)
    x1 = unit(V[:, -1] + 0.3 * randn(g, D))
    assert float(x1 @ S @ x1) > 0
    alpha = alpha_norm * unit(randn(g, D))
    return dict(D=D, L=L, S=S, alpha=alpha, a=a, x1=x1, g=g)


def positive_angle_init(cfg, spread: float = 0.9):
    """모든 <x_i, S x_j> > 0인 초기값. 고정 시드 열 seed, seed+1, ...에서 처음 조건을 만족하는 것을 쓴다(결정적)."""
    D, L, S, x1 = cfg["D"], cfg["L"], cfg["S"], cfg["x1"]
    for k in range(1000):
        g = gen(1000 + k)
        X = torch.cat([x1[None], unit(x1[None] + spread * randn(g, L - 1, D))])
        if bool(((X @ S @ X.T) > 0).all()):
            return X, k
    raise RuntimeError("조건을 만족하는 초기값이 없음")


def mixed_init(cfg, spread: float = 0.9):
    """토큰 2는 -x1 쪽(U_21 < 0), 나머지는 +x1 쪽에서 시작하는 고정 초기값."""
    D, L, S, x1 = cfg["D"], cfg["L"], cfg["S"], cfg["x1"]
    for k in range(1000):
        g = gen(5000 + k)
        X = torch.cat([x1[None], unit(x1[None] + spread * randn(g, L - 1, D))])
        X[1] = unit(-x1 + 0.5 * randn(g, D))
        if float(X[1] @ S @ x1) < 0 and bool((X[2:] @ S @ x1 > 0).all()):
            return X, k
    raise RuntimeError("조건을 만족하는 초기값이 없음")
