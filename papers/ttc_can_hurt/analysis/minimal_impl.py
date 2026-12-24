"""잡음 있는 점수기의 상위 b 유지(top-b retention)와 과대평가 편향의 최소 구현.

More Test-Time Compute Can Hurt (arXiv:2603.15377)의 3절을 결정적 수치 적분으로 다시 계산한다.
무작위 표집(몬테카를로), 모델 추론, 학습은 없다. numpy와 scipy만 쓴다.

내용
  - 정규 순서통계량의 기댓값 E[Z_{r:m}]의 1차원 적분                    (식 3)
  - 상위 b 편향 B_b(σ, m)과 근사: 분위수 식 (5), 굼벨, √(2 ln m)       (식 5, 부록 B, 식 8)
  - 임계값: 상위 1 선택 n̂ (식 8), 상위 k 유지 k̂ (식 9, 11)
  - 정확한 탈락 확률(1차원 적분)과 칸텔리 상한                          (식 7)
  - 순위 간격비 ρ_k (표 4)와 다른 분포에서의 값
  - 이중정규 점수 모형의 best-of-N 정확도 (끝-과제 수준 대조용, 우리 추가)

실행: python3 -I analysis/minimal_impl.py
"""
from __future__ import annotations

import math

import numpy as np
from scipy import integrate, special, stats

EULER_GAMMA = 0.5772156649015329
_LO, _HI = -14.0, 14.0


# ------------------------------------------------------------------ 순서통계량
def _log_density(x, r, m):
    """정규 m개 중 r번째(오름차순) 순서통계량의 로그 밀도."""
    logc = special.gammaln(m + 1) - special.gammaln(r) - special.gammaln(m - r + 1)
    return logc + (r - 1) * special.log_ndtr(x) + (m - r) * special.log_ndtr(-x) + stats.norm.logpdf(x)


def order_stat_moment(r: int, m: int, power: int = 1) -> float:
    """E[Z_{r:m}^power]. Z_{r:m}은 표준정규 m개 중 r번째로 작은 값(1 ≤ r ≤ m)."""
    if not (1 <= r <= m):
        raise ValueError("1 <= r <= m 이어야 합니다")
    if m == 1:  # 순서통계량이 그냥 표준정규
        return 0.0 if power == 1 else 1.0
    centre = float(stats.norm.ppf(r / (m + 1)))
    f = lambda x: (x ** power) * math.exp(_log_density(x, r, m))
    pts = sorted({centre, centre - 1, centre + 1})
    val = 0.0
    edges = [_LO] + [p for p in pts if _LO < p < _HI] + [_HI]
    for a, b in zip(edges[:-1], edges[1:]):
        val += integrate.quad(f, a, b, epsabs=1e-13, epsrel=1e-13, limit=400)[0]
    return val


def order_stat_mean(r: int, m: int) -> float:
    return order_stat_moment(r, m, 1)


def order_stat_var(r: int, m: int) -> float:
    mu = order_stat_mean(r, m)
    return order_stat_moment(r, m, 2) - mu * mu


def emax(m: int) -> float:
    """z(m) = E[max of m 표준정규]. 식 (3)에서 b = 1."""
    return order_stat_mean(m, m)


# ------------------------------------------------------------------ 편향 B_b와 근사 (식 3, 5, 부록 B)
def bias_exact(b: int, m: int, sigma: float = 1.0) -> float:
    """식 (3): B_b(σ, m) = σ E[Z_{m-b+1:m}]. m개 오답 중 b번째로 큰 점수의 기대 편차."""
    if not (1 <= b <= m):
        raise ValueError("1 <= b <= m 이어야 합니다")
    return sigma * order_stat_mean(m - b + 1, m)


def bias_quantile(b: int, m: int, sigma: float = 1.0) -> float:
    """식 (5): σ Φ^{-1}(1 - b/(m+1))."""
    return sigma * float(stats.norm.ppf(1.0 - b / (m + 1)))


def bias_gumbel_top1(m: int, sigma: float = 1.0) -> float:
    """부록 B: a_m + γ c_m, a_m = σΦ^{-1}(1-1/m), c_m = σ[Φ^{-1}(1-1/(em)) - Φ^{-1}(1-1/m)]."""
    a = stats.norm.ppf(1.0 - 1.0 / m)
    c = stats.norm.ppf(1.0 - 1.0 / (math.e * m)) - a
    return sigma * float(a + EULER_GAMMA * c)


def bias_sqrt2log(m: int, sigma: float = 1.0) -> float:
    """식 (8)의 바탕: B_1 ≈ σ √(2 ln m)."""
    return sigma * math.sqrt(2.0 * math.log(m))


def beam_cutoff(k: int, sigma: float = 1.0) -> float:
    """폭 k 빔(n = k², b = k)의 유지 편향 B_k(σ, k²-1)."""
    return bias_exact(k, k * k - 1, sigma)


# ------------------------------------------------------------------ 임계값 (식 8, 9, 11)
def n_top1_paper(delta_over_sigma: float) -> float:
    """식 (8): n̂_top-1 ≈ 1 + exp(Δ²/2σ²)."""
    return 1.0 + math.exp(delta_over_sigma ** 2 / 2.0)


def k_top1_paper(delta_over_sigma: float) -> float:
    """n = k² 일 때 k̂_top-1 ≈ exp(Δ²/4σ²)."""
    return math.exp(delta_over_sigma ** 2 / 4.0)


def n_top1_exact(delta_over_sigma: float) -> int:
    """정확한 상위 1 기준: B_1(σ, n-1) < Δ 를 만족하는 가장 큰 n (n ≥ 2). z(m)은 m에 대해 증가한다."""
    d = delta_over_sigma
    if d <= 0:
        return 1
    hi = 2
    while emax(hi) < d:
        hi *= 2
    lo = 1  # emax(1) = 0 < d
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if emax(mid) < d:
            lo = mid
        else:
            hi = mid
    return lo + 1  # 마지막으로 B_1(n-1) < Δ 인 m = lo, 따라서 n = lo + 1


def k_retain_exact(delta_over_sigma: float, k_max: int = 400) -> int:
    """식 (9): max{k ≥ 2 : B_k(σ, k²-1) < Δ}. 찾지 못하면 1을 돌려준다(Δ ≤ 0 이면)."""
    best = 1
    for k in range(2, k_max + 1):
        if beam_cutoff(k) < delta_over_sigma:
            best = k
        else:
            break  # B_k는 k에 대해 증가한다(테스트에서 k ≤ 60 확인)
    return best


def k_retain_paper(delta_over_sigma: float) -> float:
    """식 (11): k̂_retain ≈ 1 / (1 - Φ(Δ/σ))."""
    return 1.0 / float(stats.norm.sf(delta_over_sigma))


# ------------------------------------------------------------------ 탈락 확률 (식 7과 정확값)
def cantelli_bound(delta_eff: float, sigma: float = 1.0) -> float:
    """식 (7): Pr(R_(b) > R_c) ≤ (1 + (Δ_eff/ (√2 σ))²)^{-1}. Δ_eff > 0 일 때만 쓴다."""
    if delta_eff <= 0:
        return 1.0
    return 1.0 / (1.0 + delta_eff ** 2 / (2.0 * sigma ** 2))


def drop_probability(b: int, m: int, delta: float, sigma: float = 1.0) -> float:
    """정확한 탈락 확률(균질 최악 사례): 정답 점수 R_c = Δ + σe, 오답 m개는 N(0, σ²) 독립.
    오답 중 b개 이상이 R_c를 넘으면 탈락. = E_e[ P(Binom(m, 1-Φ((R_c)/σ)) ≥ b) ]. 1차원 적분."""
    def f(e):
        q = stats.norm.sf(delta / sigma + e)
        return stats.norm.pdf(e) * stats.binom.sf(b - 1, m, q)
    return integrate.quad(f, _LO, _HI, epsabs=1e-13, epsrel=1e-12, limit=400, points=[-delta / sigma])[0]


def top1_win_probability(n: int, delta: float, sigma: float = 1.0) -> float:
    """정답 하나가 n-1개 오답을 제치고 1등일 확률 = 1 - drop_probability(1, n-1, Δ)."""
    f = lambda x: stats.norm.pdf(x - delta / sigma) * stats.norm.cdf(x) ** (n - 1)
    return integrate.quad(f, _LO, _HI, epsabs=1e-13, epsrel=1e-12, limit=400, points=[delta / sigma])[0]


# ------------------------------------------------------------------ 순위 간격비 (표 4)
def expected_order_stat_from_quantile(ppf, r: int, n: int) -> float:
    """E[X_{r:n}] = ∫ Q(u) Beta(u; r, n-r+1) du (Q: 분위수 함수)."""
    pts = [r / (n + 1)]
    f = lambda u: ppf(u) * stats.beta.pdf(u, r, n - r + 1)
    return integrate.quad(f, 0.0, 1.0, epsabs=1e-12, epsrel=1e-12, limit=400, points=pts)[0]


def rho_k(k: int, n: int, ppf=stats.norm.ppf) -> float:
    """ρ_k = E[R_(1) - R_(k)] / E[R_(1) - R_(2)]. R_(j)는 n개 중 j번째로 큰 점수."""
    top = lambda j: expected_order_stat_from_quantile(ppf, n - j + 1, n)
    return (top(1) - top(k)) / (top(1) - top(2))


# ------------------------------------------------------------------ best-of-N 정확도 (끝-과제 수준, 우리 추가)
def best_of_n_accuracy(N: int, p: float, mu_c: float, sd_c: float, mu_w: float, sd_w: float) -> float:
    """후보 N개 각각이 확률 p로 정답(점수 N(mu_c, sd_c²)), 아니면 오답(N(mu_w, sd_w²)).
    점수 최고 후보가 정답일 확률 = N p ∫ f_c(s) G(s)^{N-1} ds, G는 혼합 분포함수."""
    def f(s):
        G = p * stats.norm.cdf(s, mu_c, sd_c) + (1 - p) * stats.norm.cdf(s, mu_w, sd_w)
        return N * p * stats.norm.pdf(s, mu_c, sd_c) * G ** (N - 1)
    lo = min(mu_c - 12 * sd_c, mu_w - 12 * sd_w)
    hi = max(mu_c + 12 * sd_c, mu_w + 12 * sd_w)
    return integrate.quad(f, lo, hi, epsabs=1e-13, epsrel=1e-12, limit=800, points=[mu_c, mu_w])[0]


def main():
    print("m   z(m)=E[max]   sqrt(2 ln m)  Gumbel     상대오차(sqrt)  상대오차(Gumbel)")
    for m in (2, 3, 5, 10, 15, 50, 100, 1000, 10**4, 10**5):
        z = emax(m)
        s, g = bias_sqrt2log(m), bias_gumbel_top1(m)
        print(f"{m:<7d}{z:8.4f}{s:13.4f}{g:11.4f}{(s - z) / z:12.3f}{(g - z) / z:15.3f}")
    print("\nn=16 (m=15): B_1 = %.4f, B_4 = %.4f, 분위수 근사 B_4 = %.4f, 감소율 %.1f%%" % (
        bias_exact(1, 15), bias_exact(4, 15), bias_quantile(4, 15), 100 * (1 - bias_exact(4, 15) / bias_exact(1, 15))))
    print("rho_3,4,5 (n=16) =", [round(rho_k(k, 16), 3) for k in (3, 4, 5)])


if __name__ == "__main__":
    main()
