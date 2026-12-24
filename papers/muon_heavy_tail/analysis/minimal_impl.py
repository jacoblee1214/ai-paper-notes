"""Free Heavy-Tailed Lunch for Muon (arXiv:2606.14560) 최소 구현.

학습도 무작위 잡음 표집도 하지 않는다. 고정된 작은 행렬에서 결정적 성질만 확인한다.
  - 스펙트럼·Schatten-r 노름, 쌍대 노름, 선형 최소화 오라클(LMO)
  - Newton-Schulz 직교화(Kovarik 3차, Muon 5차 계수)
  - NSGD-M(식 NSSD-M) 갱신 한 스텝과 Muon
  - 정리 3.5의 매개변수·우변·표본 복잡도 식
  - 정리 3.7 하한 구성의 정확한 기댓값 열거
numpy만 쓴다.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

KOVARIK = (1.5, -0.5, 0.0)            # 3차: s -> 1.5 s - 0.5 s^3
MUON_QUINTIC = (3.4445, -4.7750, 2.0315)  # 공개 Muon 구현의 5차 계수


# ---------------------------------------------------------------- 노름
def singular_values(a: np.ndarray) -> np.ndarray:
    return np.linalg.svd(a, compute_uv=False)


def schatten_norm(a: np.ndarray, r: float) -> float:
    s = singular_values(a)
    if math.isinf(r):
        return float(s.max())
    return float((s ** r).sum() ** (1.0 / r))


def dual_exponent(r: float) -> float:
    """r' = r/(r-1). r=1 -> inf, r=inf -> 1."""
    if math.isinf(r):
        return 1.0
    if r == 1.0:
        return math.inf
    return r / (r - 1.0)


def lmo(g: np.ndarray, r: float) -> np.ndarray:
    """argmin_{||d||_Sr <= 1} <g, d> (정확한 SVD 해). 값은 -||g||_{S r'}.

    r=inf: -U V^T (식 (2)와 부록 C.2.2의 극분해), r=1: -u1 v1^T (최대 특잇값 한 쌍).
    """
    u, s, vh = np.linalg.svd(g, full_matrices=False)
    if math.isinf(r):
        return -(u @ vh)
    if r == 1.0:
        return -np.outer(u[:, 0], vh[0])
    q = dual_exponent(r)
    coeff = s ** (q - 1.0)
    denom = (s ** q).sum() ** ((q - 1.0) / q)
    return -((u * (coeff / denom)) @ vh)


# ------------------------------------------------------ Newton-Schulz
def ns_scalar_map(s: np.ndarray, coeffs=MUON_QUINTIC) -> np.ndarray:
    a, b, c = coeffs
    return a * s + b * s ** 3 + c * s ** 5


def newton_schulz(g: np.ndarray, steps: int, coeffs=MUON_QUINTIC) -> np.ndarray:
    """X0 = G/||G||_F, X <- aX + b(XX^T)X + c(XX^T)^2 X. 특잇값은 스칼라 사상 f의 반복이다."""
    a, b, c = coeffs
    x = g / np.linalg.norm(g)
    tr = x.shape[0] > x.shape[1]
    if tr:
        x = x.T
    for _ in range(steps):
        aa = x @ x.T
        bb = aa @ x
        x = a * x + b * bb + c * aa @ bb
    return x.T if tr else x


# ------------------------------------------------ NSSD-M / Muon 갱신
def momentum_update(m_prev: np.ndarray, grad: np.ndarray, beta: float) -> np.ndarray:
    """m_t = beta m_{t-1} + (1-beta) grad (식 NSSD-M)."""
    return beta * m_prev + (1.0 - beta) * grad


def nssd_m_step(x, m_prev, grad, beta, eta, r=math.inf, lmo_fn=None):
    m = momentum_update(m_prev, grad, beta)
    d = lmo(m, r) if lmo_fn is None else lmo_fn(m)
    return x + eta * d, m


# ------------------------------------------ 정리 3.5 / 따름정리 3.2 식
def kappa(m: int, n: int, p: float) -> float:
    return min(m, n) ** ((p - 1.0) / p)


def thm35_params(T, delta, L, sigma, p, m, n):
    """정리 3.5의 eta, beta (eta = sqrt(Delta(1-beta)/(L T)))."""
    k = kappa(m, n, p)
    one_minus_beta = min(1.0, max((delta * L / (sigma ** 2 * k ** 2 * T)) ** (p / (3 * p - 2)),
                                  T ** (-p / (2 * p - 1))))
    eta = math.sqrt(delta * one_minus_beta / (L * T))
    return 1.0 - one_minus_beta, eta


def thm35_bound(T, delta, L, sigma, p, m, n):
    """정리 3.5 우변: 9 sqrt(DL/T) + 14 (min DL sigma^{p/(p-1)}/T)^{(p-1)/(3p-2)} + 10 min^{(p-1)/p} sigma / T^{(p-1)/(2p-1)}."""
    mn = min(m, n)
    t1 = 9.0 * math.sqrt(delta * L / T)
    t2 = 14.0 * (mn * delta * L * sigma ** (p / (p - 1.0)) / T) ** ((p - 1.0) / (3 * p - 2))
    t3 = 10.0 * mn ** ((p - 1.0) / p) * sigma / T ** ((p - 1.0) / (2 * p - 1))
    return t1 + t2 + t3


def muon_complexity(eps, delta, L, sigma, p, m, n):
    """O(min{m,n} (DL/eps^2) (sigma/eps)^{p/(p-1)}) (상수 1)."""
    return min(m, n) * delta * L / eps ** 2 * (sigma / eps) ** (p / (p - 1.0))


def euclid_to_nuclear_complexity(eps, delta, L, sigma, p, m, n):
    """식 (5): O(min^{(3p-2)/(2(p-1))} (DL/eps^2)(sigma/eps)^{p/(p-1)})."""
    return min(m, n) ** ((3 * p - 2) / (2 * (p - 1.0))) * delta * L / eps ** 2 * (sigma / eps) ** (p / (p - 1.0))


def advantage_given_noise_ratio(mn: float, ratio: float, p: float) -> float:
    """sigma_S1 = ratio * sigma_F일 때 (식 (5)의 복잡도)/(정리 3.5의 복잡도) = (sqrt(min)/ratio)^{p/(p-1)}.
    ratio = sqrt(min)(최악)이면 1: 두 보장이 같아지고, ratio = 1이면 min^{p/(2(p-1))}(σ를 같다고 둘 때)."""
    return (math.sqrt(mn) / ratio) ** (p / (p - 1.0))


def rho_schatten(m, n, p, q):
    """Lemma A.2: ||A||_Sp <= rho ||A||_Sq, rho = min^{1/p - 1/q}."""
    return min(m, n) ** (1.0 / p - 1.0 / q)


def schatten_r_factor(m, n, p, r):
    """Schatten-r 기하(쌍대 S_{r'})의 차원 인자 rho^{p/(p-1)}. r <= p/(p-1)이면 1 (따름정리 3.2),
    넘으면 rho = min^{1-1/r-1/p} (정리 C.6, 노름 ||.||_p = S_p). r=inf에서 min."""
    q = p / (p - 1.0)
    if r <= q:
        return 1.0
    inv_r = 0.0 if math.isinf(r) else 1.0 / r
    rho = min(m, n) ** (1.0 - inv_r - 1.0 / p)
    return rho ** (p / (p - 1.0))


# ----------------------------------------------- 정리 3.7 하한 구성
def lb_instance(kappa_: int, L: float, eps: float, sigma: float, p: float):
    q = (4.0 * eps / sigma) ** (p / (p - 1.0))
    return dict(kappa=kappa_, L=L, eps=eps, sigma=sigma, p=p, q=q)


def lb_grad_mean(inst, x, s):
    """F_s의 참 기울기 (L/k) x - (2 eps/k) S_s, S_s = diag(s)."""
    k, L, eps = inst["kappa"], inst["L"], inst["eps"]
    return L / k * x - 2 * eps / k * np.diag(s)


def lb_stoch_grad(inst, x, s, b, i):
    k, L, eps, q = inst["kappa"], inst["L"], inst["eps"], inst["q"]
    e = np.zeros_like(x)
    e[i, i] = 1.0
    return L / k * x - 2 * eps / q * b * s[i] * e


def lb_exact_moments(inst, x, s):
    """(B,I) 전수 열거로 E[stoch grad]와 E||stoch - true||_S1^p를 정확히 계산 (표집 없음)."""
    k, q, p = inst["kappa"], inst["q"], inst["p"]
    mean = np.zeros_like(x)
    cases = [(0, None, 1.0 - q)] + [(1, i, q / k) for i in range(k)]
    for b, i, pr in cases:
        mean += pr * lb_stoch_grad(inst, x, s, b, 0 if i is None else i)
    true = lb_grad_mean(inst, x, s)
    mom = 0.0
    for b, i, pr in cases:
        g = lb_stoch_grad(inst, x, s, b, 0 if i is None else i)
        mom += pr * schatten_norm(g - true, 1.0) ** p
    return mean, true, mom


def lb_coupon_expected_time(inst):
    """k개 좌표를 모두 발견하는 기대 반복수 = (k/q) H_k >= k/q."""
    k, q = inst["kappa"], inst["q"]
    return k / q * sum(1.0 / j for j in range(1, k + 1))


def lb_signavg_stationarity(inst, x, undiscovered):
    """s in {+-1}^k 전수 평균 sum_{i in U} |(L/k) x_ii - (2 eps/k) s_i| (미발견 좌표의 S1 기여 하한)."""
    k, L, eps = inst["kappa"], inst["L"], inst["eps"]
    tot, cnt = 0.0, 0
    for s in itertools.product([-1.0, 1.0], repeat=k):
        tot += sum(abs(L / k * x[i, i] - 2 * eps / k * s[i]) for i in undiscovered)
        cnt += 1
    return tot / cnt


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    g = rng.standard_normal((6, 4))
    for steps in (1, 3, 5, 10):
        sv = singular_values(newton_schulz(g, steps))
        print(f"NS quintic {steps:2d}: sigma in [{sv.min():.4f}, {sv.max():.4f}]")
    print("LMO value", float((g * lmo(g, math.inf)).sum()), "-||g||_S1", -schatten_norm(g, 1.0))
