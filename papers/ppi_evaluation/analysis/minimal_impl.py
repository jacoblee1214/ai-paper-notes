"""예측 기반 평가(prediction-powered evaluation)의 최소 구현. numpy만 쓴다.

논문: Gao, Sicilia, Shi, "Which Metrics Save the Most Human Annotation?
Prediction-Powered Evaluation and Meta-Evaluation" (arXiv:2608.26638, EMNLP 2026).

기호(논문 §3-§5):
  Z = 사람 점수 차이 Y1 - Y2 (비싼 값), G = 자동 지표 점수 차이 F(X1) - F(X2) (싼 값)
  L개는 Z와 G를 모두 알고(라벨), U개는 G만 안다.
  식 (3)/(4): theta_PP = mean(G_unlabeled) * lam + mean(Z_l - lam * G_l)

이 파일은 논문 결과를 재현하는 코드가 아니라 식의 성질을 확인하려는 토이다.
반복 표집으로 분산이나 포함 확률을 재는 시뮬레이션은 여기에 없다.
"""
from __future__ import annotations

from itertools import combinations, product
from statistics import NormalDist

import numpy as np

# ----------------------------------------------------------------------------
# 기본 도구
# ----------------------------------------------------------------------------


def zcrit(alpha: float = 0.05, two_sided: bool = True) -> float:
    """표준정규 임계값. 양측이면 z_{1-alpha/2}, 한쪽이면 z_{1-alpha}."""
    return NormalDist().inv_cdf(1.0 - (alpha / 2.0 if two_sided else alpha))


def _moments(z_l, g_l, g_u):
    """표본 모멘트(ddof=1). 논문 Alg. 3처럼 Var[G]는 라벨+비라벨을 합쳐 추정한다."""
    z_l, g_l, g_u = (np.asarray(a, dtype=float) for a in (z_l, g_l, g_u))
    L, U = z_l.size, g_u.size
    g_all = np.concatenate([g_l, g_u])
    var_z = float(np.var(z_l, ddof=1))
    var_g = float(np.var(g_all, ddof=1))
    cov = float(np.sum((z_l - z_l.mean()) * (g_l - g_l.mean())) / (L - 1))
    return L, U, var_z, var_g, cov


# ----------------------------------------------------------------------------
# 평균 추정량 (식 3, 4)
# ----------------------------------------------------------------------------


def classical_mean(z_l) -> float:
    """사람 라벨만 쓴 고전 추정량 (식 1의 일반형)."""
    return float(np.mean(z_l))


def ppi_mean(z_l, g_l, g_u, lam: float) -> float:
    """식 (3): lam * mean(g_u) + mean(z_l - lam * g_l). lam은 고정값."""
    z_l, g_l, g_u = (np.asarray(a, dtype=float) for a in (z_l, g_l, g_u))
    return float(lam * g_u.mean() + np.mean(z_l - lam * g_l))


def ppi_var_formula(var_z: float, var_g: float, cov: float, L: int, U: int, lam: float) -> float:
    """Prop. 1: 고정 lam에서 분산 = lam^2 (1/U + 1/L) Var[G] - 2 lam Cov/L + Var[Z]/L."""
    return lam**2 * (1.0 / U + 1.0 / L) * var_g - 2.0 * lam * cov / L + var_z / L


def lam_star(cov: float, var_g: float, L: int, U: int) -> float:
    """Prop. 2: 분산을 최소로 하는 lam* = Cov / ((1 + L/U) Var[G])."""
    return cov / ((1.0 + L / U) * var_g) if var_g > 0 else 0.0


def ppi_var_at_opt(var_z: float, var_g: float, cov: float, L: int, U: int) -> float:
    """Prop. 2: lam*에서의 분산 = Var[Z]/L - U Cov^2 / (L (L+U) Var[G])."""
    if var_g <= 0:
        return var_z / L
    return var_z / L - U * cov**2 / (L * (L + U) * var_g)


def lam_hat(z_l, g_l, g_u) -> float:
    """Alg. 3의 lam-hat (표본 모멘트를 lam*에 대입). [0,1]로 자르지 않는다(논문 §4.1)."""
    L, U, _, var_g, cov = _moments(z_l, g_l, g_u)
    return lam_star(cov, var_g, L, U)


def ppi_ci(z_l, g_l, g_u, alpha: float = 0.05, lam: float | None = None, variance: str = "alg3") -> dict:
    """PPI 점추정과 정규 근사 구간.

    lam=None이면 lam-hat(PPI++ 방식, 논문 Alg. 3)을 쓴다.
    variance="alg3": Prop. 1 식에 풀링한 Var[G] 표본값을 대입(공식 코드의 z 검정과 같다).
    variance="split": var(z_l - lam g_l)/L + lam^2 var(g_u)/U (공식 코드의 CI 도우미와 같다).
    """
    z_l, g_l, g_u = (np.asarray(a, dtype=float) for a in (z_l, g_l, g_u))
    L, U, var_z, var_g, cov = _moments(z_l, g_l, g_u)
    lam_used = lam_star(cov, var_g, L, U) if lam is None else float(lam)
    est = ppi_mean(z_l, g_l, g_u, lam_used)
    if variance == "alg3":
        var = ppi_var_formula(var_z, var_g, cov, L, U, lam_used)
    elif variance == "split":
        var = float(np.var(z_l - lam_used * g_l, ddof=1) / L + lam_used**2 * np.var(g_u, ddof=1) / U)
    else:
        raise ValueError(variance)
    se = float(np.sqrt(max(var, 0.0)))
    z = zcrit(alpha)
    return {"estimate": est, "lam": lam_used, "var": var, "se": se, "lo": est - z * se, "hi": est + z * se}


def classical_ci(z_l, alpha: float = 0.05) -> dict:
    z_l = np.asarray(z_l, dtype=float)
    est, var = float(z_l.mean()), float(np.var(z_l, ddof=1) / z_l.size)
    se = float(np.sqrt(var))
    z = zcrit(alpha)
    return {"estimate": est, "var": var, "se": se, "lo": est - z * se, "hi": est + z * se}


# ----------------------------------------------------------------------------
# 짝지은 / 짝짓지 않은 시스템 비교 (§4.1, §4.3)
# ----------------------------------------------------------------------------


def ppi_diff_paired(y1_l, y2_l, f1_l, f2_l, f1_u, f2_u, alpha: float = 0.05, lam=None, variance: str = "alg3") -> dict:
    """식 (4): Z = Y1 - Y2, G = F(X1) - F(X2)로 두고 ppi_ci를 쓴다."""
    z_l = np.asarray(y1_l, float) - np.asarray(y2_l, float)
    g_l = np.asarray(f1_l, float) - np.asarray(f2_l, float)
    g_u = np.asarray(f1_u, float) - np.asarray(f2_u, float)
    return ppi_ci(z_l, g_l, g_u, alpha, lam, variance)


def ppi_diff_unpaired(y1_l, f1_l, f1_u, y2_l, f2_l, f2_u, alpha: float = 0.05) -> dict:
    """§4.3 짝짓지 않은 설계: 시스템마다 lam_i를 따로 두고 분산을 더한다(Prop. 3)."""
    parts = []
    for y_l, f_l, f_u in ((y1_l, f1_l, f1_u), (y2_l, f2_l, f2_u)):
        L, U, var_y, var_f, cov = _moments(y_l, f_l, f_u)
        lam = lam_star(cov, var_f, L, U)
        parts.append((ppi_mean(y_l, f_l, f_u, lam), ppi_var_formula(var_y, var_f, cov, L, U, lam), lam))
    est = parts[0][0] - parts[1][0]
    var = parts[0][1] + parts[1][1]
    se = float(np.sqrt(max(var, 0.0)))
    z = zcrit(alpha)
    return {"estimate": est, "lam": (parts[0][2], parts[1][2]), "var": var, "se": se, "lo": est - z * se, "hi": est + z * se}


def var_human_paired(var_y1, var_y2, cov_y1y2, L):
    return (var_y1 + var_y2 - 2.0 * cov_y1y2) / L


def var_human_unpaired(var_y1, var_y2, L):
    return (var_y1 + var_y2) / L


def gap_unpaired_minus_paired_human(cov_y1y2: float, L: int) -> float:
    """Prop. 4(사람만): 짝짓지 않은 분산 - 짝지은 분산 = 2 Cov[Y1, Y2] / L."""
    return 2.0 * cov_y1y2 / L


# ----------------------------------------------------------------------------
# 사람 라벨 절감 (§5, Prop. 5)
# ----------------------------------------------------------------------------


def saving_ratio(rho: float, L: int, U: float = np.inf) -> float:
    """Prop. 5: 같은 L에서 최적 lam의 PPI가 사람만 쓴 추정량보다 줄이는 분산 비율 = rho^2 U/(L+U).

    U -> inf이면 rho^2 (PPSR의 한 쌍 몫). 이 값은 '같은 분산을 얻는 사람만 설계가 필요로 하는 라벨 중
    아낀 비율' (L_eq - L)/L_eq과 같다.
    """
    frac = 1.0 if np.isinf(U) else U / (L + U)
    return float(rho**2 * frac)


def equivalent_human_n(L: int, rho: float, U: float = np.inf) -> float:
    """L개 라벨 + U개 비라벨의 PPI와 같은 분산을 내는 사람만 설계의 라벨 수 L_eq = L / (1 - rho^2 U/(L+U))."""
    return L / (1.0 - saving_ratio(rho, L, U))


def labels_needed(n_human: float, rho: float, U: float = np.inf) -> float:
    """사람만으로 n_human개가 필요한 정밀도를 PPI로 얻는 데 필요한 라벨 수 L (U는 고정).

    Var_PPI(L) = (sigma^2 / L)(1 - rho^2 U/(L+U)) = sigma^2 / n_human 을 L에 대해 풀면
    L^2 + (U - n) L - n U (1 - rho^2) = 0 이고, 양의 근이 답이다.
    U -> inf이면 L = n (1 - rho^2). rho=0이면 L = n, rho=1이면 L = max(n - U, 0).
    """
    n, r2 = float(n_human), rho**2
    if np.isinf(U):
        return n * (1.0 - r2)
    b = n - U
    return 0.5 * (b + np.sqrt(b * b + 4.0 * n * U * (1.0 - r2)))


def human_n_for_halfwidth(sigma2: float, halfwidth: float, alpha: float = 0.05) -> float:
    """사람만 쓴 평균의 정규 구간 반폭 w를 얻는 데 필요한 n = z^2 sigma^2 / w^2."""
    return zcrit(alpha) ** 2 * sigma2 / halfwidth**2


def pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size <= 1 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def ppsr(Y, F) -> float:
    """PPSR(§5.1): 모든 시스템 쌍에서 (Y_p - Y_q, F_p - F_q)의 표본 Pearson r^2의 평균.

    Y, F: shape (N 시스템, L 입력)의 사람 점수와 지표 점수. 라벨 쪽 데이터만 쓴다.
    차이가 상수인 쌍(r 정의 안 됨)은 공식 코드처럼 건너뛴다.
    """
    Y, F = np.asarray(Y, float), np.asarray(F, float)
    vals = []
    for p, q in combinations(range(Y.shape[0]), 2):
        r = pearson(Y[p] - Y[q], F[p] - F[q])
        if np.isfinite(r):
            vals.append(r * r)
    return float(np.mean(vals)) if vals else float("nan")


def n_human_for_power(var_z: float, delta: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """한쪽 z 검정이 효과 delta를 power로 검출하는 데 필요한 사람 라벨 수 n = (z_a + z_b)^2 Var[Z] / delta^2."""
    return (zcrit(alpha, two_sided=False) + NormalDist().inv_cdf(power)) ** 2 * var_z / delta**2


def ppsr_label_weighted(Y, F, alpha: float = 0.05, power: float = 0.80) -> float:
    """우리가 덧붙인 변형(논문에 없음): 쌍마다 r^2를 '사람만 설계가 필요로 하는 라벨 수'로 가중한 평균.

    sum_pq n_pq r_pq^2 / sum_pq n_pq 는 U=inf에서 80% 검정력에 필요한 사람 라벨 총량 중 아끼는 비율이다
    (Prop. 5를 쌍마다 n_pq에 곱해 더함). 효과가 0에 가까운 쌍(n이 큰 쌍)일수록 가중이 커진다.
    같은 n_pq이면 ppsr와 같다. 효과가 정확히 0인 쌍은 건너뛴다.
    """
    Y, F = np.asarray(Y, float), np.asarray(F, float)
    num = den = 0.0
    for p, q in combinations(range(Y.shape[0]), 2):
        dy, df = Y[p] - Y[q], F[p] - F[q]
        r = pearson(dy, df)
        delta = float(dy.mean())
        if not np.isfinite(r) or delta == 0.0:
            continue
        n = n_human_for_power(float(np.var(dy, ddof=1)), abs(delta), alpha, power)
        num += n * r * r
        den += n
    return num / den if den > 0 else float("nan")


# ----------------------------------------------------------------------------
# 비모수 검정 (§4.2, Alg. 6): 부호 뒤집기의 정확 열거판 (작은 배열 전용)
# ----------------------------------------------------------------------------


def _ppi_point(d, f, L):
    """Alg. 3의 3-11단계 점추정(lam-hat 포함). d는 라벨 L개, f는 L+U개(앞 L개가 라벨)."""
    return ppi_ci(d, f[:L], f[L:])["estimate"]


def ppi_perm_pvalue_exact(d, f, center_metric: bool = True) -> float:
    """Alg. 6의 한쪽 p값을 부호 2^(L+U)개를 모두 열거해 정확히 계산한다(M <= 16 전용).

    d: 라벨 L개의 사람 차이, f: L+U개의 지표 차이(앞 L개가 라벨).
    p = #{b: stat_b >= stat_obs} / 2^M. 논문은 B번 무작위 뒤집기에 (1+count)/(B+1)을 쓴다.
    center_metric=True이면 Alg. 6의 7단계(f에서 전체 평균을 뺌)를 한다.
    """
    d, f = np.asarray(d, float), np.asarray(f, float)
    L, M = d.size, f.size
    if M > 16:
        raise ValueError("정확 열거는 M <= 16 전용")
    if center_metric:
        f = f - f.mean()
    obs = _ppi_point(d, f, L)
    count = 0
    for signs in product((-1.0, 1.0), repeat=M):
        s = np.array(signs)
        stat = _ppi_point(s[:L] * d, s * f, L)
        count += stat >= obs - 1e-12
    return count / 2**M
