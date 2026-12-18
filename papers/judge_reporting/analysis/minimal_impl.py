"""LLM 판정자 평가 보고법의 최소 구현. numpy와 표준 라이브러리만 쓴다.

논문: Lee, Zeng, Jeong, Sohn, Lee, "How to Correctly Report LLM-as-a-Judge Evaluations"
(arXiv:2511.21140, ICML 2026).

기호(논문 §3-§5):
  theta = 사람이 정한 참 정답률 Pr(Z=1)
  q1 = 민감도 Pr(Zhat=1 | Z=1), q0 = 특이도 Pr(Zhat=0 | Z=0), J = q0 + q1 - 1
  p  = 판정자가 "정답"이라 한 비율(원시 통과율), n = 시험 표본 수
  m1, m0 = 보정(calibration) 표본 중 사람이 정답/오답이라 한 개수
  식 (4)/(5): theta_hat = (p + q0 - 1) / (q0 + q1 - 1)   (Rogan-Gladen)
  식 (10): 델타법 분산,  식 (6)-(8): "두 성공 두 실패를 더한" 조정 Wald 구간

이 파일은 논문 결과를 재현하는 코드가 아니라 식의 성질을 확인하려는 토이다.
무작위 표집 시뮬레이션은 없다. 대신 이항 분포의 모든 결과를 더하는 정확 열거
(exact_coverage, exact_moments)가 있다. 논문의 몬테카를로를 확률 가중 합으로 바꾼 것이다.
"""
from __future__ import annotations

from math import lgamma, log, sqrt
from statistics import NormalDist

import numpy as np

# ----------------------------------------------------------------------------
# 기본 도구
# ----------------------------------------------------------------------------


def zcrit(alpha: float = 0.05) -> float:
    """양측 (1 - alpha) 구간의 표준정규 임계값 z_{1-alpha/2}."""
    return NormalDist().inv_cdf(1.0 - alpha / 2.0)


def clip01(x):
    return np.clip(x, 0.0, 1.0)


def binom_pmf(n: int, p: float) -> np.ndarray:
    """Binomial(n, p)의 확률질량 벡터(길이 n+1). p가 0 또는 1이어도 정확하다."""
    k = np.arange(n + 1)
    if p <= 0.0:
        out = np.zeros(n + 1)
        out[0] = 1.0
        return out
    if p >= 1.0:
        out = np.zeros(n + 1)
        out[n] = 1.0
        return out
    logc = np.array([lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) for i in k])
    return np.exp(logc + k * log(p) + (n - k) * log(1.0 - p))


# ----------------------------------------------------------------------------
# 1. 원시 통과율의 편향과 보정 추정량 (식 4, 5, 9)
# ----------------------------------------------------------------------------


def judge_mean(theta, q0, q1):
    """식 (9): E[p_hat] = (q0 + q1 - 1) theta + (1 - q0)."""
    return (q0 + q1 - 1.0) * theta + (1.0 - q0)


def naive_bias(theta, q0, q1):
    """E[p_hat] - theta. 낮은 theta에서 양, 높은 theta에서 음."""
    return judge_mean(theta, q0, q1) - theta


def bias_flip_threshold(q0, q1):
    """편향의 부호가 바뀌는 theta = (1 - q0) / (2 - q0 - q1) (§5.1)."""
    return (1.0 - q0) / (2.0 - q0 - q1)


def rg_point(p, q0, q1, clip: bool = True):
    """식 (4)/(5) Rogan-Gladen. 논문 코드 point_estimator는 [0, 1]로 자른다."""
    th = (p + q0 - 1.0) / (q0 + q1 - 1.0)
    return float(clip01(th)) if clip else float(th)


def calib_rates(tp: int, fn: int, tn: int, fp: int):
    """보정 표본의 혼동 개수 -> (q0_hat, q1_hat, m0, m1).
    tp: 사람 정답, 판정자 정답 / fn: 사람 정답, 판정자 오답
    tn: 사람 오답, 판정자 오답 / fp: 사람 오답, 판정자 정답
    """
    m1, m0 = tp + fn, tn + fp
    return tn / m0, tp / m1, m0, m1


# ----------------------------------------------------------------------------
# 2. 분산과 신뢰구간 (식 10, 6-8)
# ----------------------------------------------------------------------------


def var_terms(p, q0, q1, n, m0, m1, theta=None):
    """식 (10)의 세 항(시험, 특이도 보정, 민감도 보정)을 (q0+q1-1)^2로 나눈 값."""
    j = q0 + q1 - 1.0
    th = (p + q0 - 1.0) / j if theta is None else theta
    return {
        "test": p * (1.0 - p) / n / j**2,
        "cal0": (1.0 - th) ** 2 * q0 * (1.0 - q0) / m0 / j**2,
        "cal1": th**2 * q1 * (1.0 - q1) / m1 / j**2,
    }


def var_delta(p, q0, q1, n, m0, m1, theta=None):
    """식 (10): Var(theta_hat) = [p(1-p)/n + (1-th)^2 q0(1-q0)/m0 + th^2 q1(1-q1)/m1] / J^2."""
    return sum(var_terms(p, q0, q1, n, m0, m1, theta).values())


def adjusted_inputs(p, q0, q1, n, m0, m1, alpha: float = 0.05):
    """식 (7): p~, q0~, q1~, n~, m0~, m1~."""
    z = zcrit(alpha)
    return {
        "p": (n * p + z * z / 2.0) / (n + z * z),
        "q0": (m0 * q0 + 1.0) / (m0 + 2.0),
        "q1": (m1 * q1 + 1.0) / (m1 + 2.0),
        "n": n + z * z,
        "m0": m0 + 2.0,
        "m1": m1 + 2.0,
    }


def ci_wald(p, q0, q1, n, m0, m1, alpha: float = 0.05):
    """조정 없는 Wald 구간: theta_hat +- z sqrt(식 10). [0, 1]로 자른다."""
    z = zcrit(alpha)
    th = (p + q0 - 1.0) / (q0 + q1 - 1.0)
    se = np.sqrt(var_delta(p, q0, q1, n, m0, m1))
    return clip01(th - z * se), clip01(th + z * se)


def ci_adjusted(p, q0, q1, n, m0, m1, alpha: float = 0.05, shift: bool = True):
    """식 (6)-(8). 논문 부록 F의 confidence_interval과 같은 계산(배열 입력 가능).
    shift=False면 중심 이동 d_theta(식 8)를 뺀다.
    반환: dict(lo, hi, center, shift, se). 분모 q0~ + q1~ - 1이 0 이하면 nan이 나올 수 있다.
    """
    z = zcrit(alpha)
    a = adjusted_inputs(p, q0, q1, n, m0, m1, alpha)
    pt, q0t, q1t = a["p"], a["q0"], a["q1"]
    j = q0t + q1t - 1.0
    th = (pt + q0t - 1.0) / j
    dth = (
        2.0 * z * z * (-(1.0 - th) * q0t * (1.0 - q0t) / a["m0"] + th * q1t * (1.0 - q1t) / a["m1"])
        if shift
        else 0.0 * th
    )
    se = np.sqrt(
        pt * (1.0 - pt) / a["n"]
        + (1.0 - th) ** 2 * q0t * (1.0 - q0t) / a["m0"]
        + th**2 * q1t * (1.0 - q1t) / a["m1"]
    ) / j
    return {
        "lo": clip01(th + dth - z * se),
        "hi": clip01(th + dth + z * se),
        "center": th,
        "shift": dth,
        "se": se,
    }


def second_order_bias(theta, q0, q1, m0, m1):
    """보정 표본이 유한할 때 theta_hat의 2차 델타 편향(부록 E.2):
    {-(1-th) q0(1-q0)/m0 + th q1(1-q1)/m1} / J^2.  (시험 표본 n은 선형이라 기여 없음)"""
    j = q0 + q1 - 1.0
    return (-(1.0 - theta) * q0 * (1.0 - q0) / m0 + theta * q1 * (1.0 - q1) / m1) / j**2


# ----------------------------------------------------------------------------
# 3. 두 시스템 차이 (논문에는 없는 확장, 같은 델타법)
# ----------------------------------------------------------------------------


def diff_estimate_shared(pA, pB, q0, q1):
    """같은 판정자·같은 보정 표본으로 보정한 차이 = (pA - pB) / J. q0는 분자에서 상쇄된다."""
    return (pA - pB) / (q0 + q1 - 1.0)


def diff_var_shared(pA, pB, q0, q1, nA, nB, m0, m1):
    """보정 추정치(q0_hat, q1_hat)를 두 시스템이 공유할 때 델타법 분산:
    [pA(1-pA)/nA + pB(1-pB)/nB + D^2 (q0(1-q0)/m0 + q1(1-q1)/m1)] / J^2,  D = (pA-pB)/J.
    보정 항이 D^2에 비례해 두 시스템이 같으면(D=0) 사라진다."""
    j = q0 + q1 - 1.0
    d = (pA - pB) / j
    test = pA * (1 - pA) / nA + pB * (1 - pB) / nB
    cal = d * d * (q0 * (1 - q0) / m0 + q1 * (1 - q1) / m1)
    return (test + cal) / j**2


def diff_estimate_separate(pA, q0A, q1A, pB, q0B, q1B):
    """시스템마다 자기 보정 표본으로 보정: theta_A_hat - theta_B_hat."""
    return (pA + q0A - 1.0) / (q0A + q1A - 1.0) - (pB + q0B - 1.0) / (q0B + q1B - 1.0)


def diff_var_separate(pA, q0A, q1A, nA, m0A, m1A, pB, q0B, q1B, nB, m0B, m1B):
    """보정 표본이 서로 독립이면 두 분산의 합."""
    return var_delta(pA, q0A, q1A, nA, m0A, m1A) + var_delta(pB, q0B, q1B, nB, m0B, m1B)


def pooled_diff_expectation(thetaA, qA, thetaB, qB, q_pool):
    """시스템별 (q0, q1)이 다른데 하나의 q_pool로 보정할 때 차이 추정량의 기댓값 - 참 차이.
    qA, qB, q_pool은 (q0, q1). 둘이 같으면 0이다."""
    eA = judge_mean(thetaA, *qA)
    eB = judge_mean(thetaB, *qB)
    return (eA - eB) / (q_pool[0] + q_pool[1] - 1.0) - (thetaA - thetaB)


# ----------------------------------------------------------------------------
# 4. 보정 표본 배분 (명제 5.2, 알고리즘 1)
# ----------------------------------------------------------------------------


def cal_variance(theta, q0, q1, m0, m1):
    """n -> inf에서 보정 표본만에서 오는 분산."""
    j = q0 + q1 - 1.0
    return ((1 - theta) ** 2 * q0 * (1 - q0) / m0 + theta**2 * q1 * (1 - q1) / m1) / j**2


def alloc_ratio_exact(theta, q0, q1):
    """cal_variance를 m0 + m1 고정에서 최소화하는 m0/m1 = (1-th) sqrt(q0(1-q0)) / (th sqrt(q1(1-q1)))."""
    return (1 - theta) * sqrt(q0 * (1 - q0)) / (theta * sqrt(q1 * (1 - q1)))


def alloc_ratio_paper(p, q0, q1):
    """명제 5.2의 근사 m0/m1 = (1/p - 1) sqrt(kappa), kappa = (1-q0)/(1-q1). q가 1에 가까울 때만 맞다."""
    return (1.0 / p - 1.0) * sqrt((1.0 - q0) / (1.0 - q1))


def allocate_algorithm1(m, p_hat, q0_pilot, q1_pilot, m_pilot):
    """알고리즘 1(그리고 공개 코드 allocate_calibration_sample).
    q*_pilot은 파일럿(라벨 종류마다 m_pilot개)의 원시 비율이고, kappa는 (1-q0~)/(1-q1~)다.
    반환: (m0, m1)."""
    if m_pilot == 0:  # 공개 코드: 파일럿이 없으면 주어진 q로 kappa = (1-q0)/(1-q1)
        kappa = (1.0 - q0_pilot) / (1.0 - q1_pilot)
    else:
        kappa = (m_pilot * (1 - q0_pilot) + 1.0) / (m_pilot * (1 - q1_pilot) + 1.0)
    m1_star = round(m / (1.0 + (1.0 / p_hat - 1.0) * sqrt(kappa)))
    m1 = int(min(max(m1_star, m_pilot), m - m_pilot))
    return m - m1, m1


def best_integer_allocation(theta, q0, q1, m):
    """m0 + m1 = m(둘 다 >= 1)을 모두 훑어 cal_variance가 최소인 (m0, m1)."""
    best = min(range(1, m), key=lambda m0: cal_variance(theta, q0, q1, m0, m - m0))
    return best, m - best


# ----------------------------------------------------------------------------
# 5. 판정자 평가가 사람만 평가보다 분산이 작은 구간 (명제 6.1)
# ----------------------------------------------------------------------------


def human_only_var(theta, m):
    return theta * (1.0 - theta) / m


def calibrated_var_large_m(theta, q0, q1, m):
    """n -> inf, m -> inf에서 M1 ~ m theta로 근사한 식 (17): [(1-th) a + th b] / (m J^2)."""
    j = q0 + q1 - 1.0
    return ((1 - theta) * q0 * (1 - q0) + theta * q1 * (1 - q1)) / (m * j**2)


def favorable_interval(q0, q1):
    """식 (15): m -> inf에서 Var(theta_hat) <= Var(human-only)인 theta의 구간. 없으면 None."""
    j = q0 + q1 - 1.0
    a, b = q0 * (1 - q0), q1 * (1 - q1)
    delta = (a - b) / j**2
    disc = (1 + delta) ** 2 / 4.0 - a / j**2
    if disc < 0:
        return None
    return ((1 + delta) / 2.0 - sqrt(disc), (1 + delta) / 2.0 + sqrt(disc))


def favorable_interval_symmetric(q):
    """식 (16): q0 = q1 = q. 1/2 -+ sqrt(1/2 - 1/(4 (2q-1)^2))."""
    disc = 0.5 - 1.0 / (4.0 * (2 * q - 1) ** 2)
    if disc < 0:
        return None
    return 0.5 - sqrt(disc), 0.5 + sqrt(disc)


def favorable_sufficient(theta, q0, q1, m, delta: float = 0.05):
    """식 (14): 확률 1-delta 이상으로 Var(theta_hat) <= Var(human-only)가 되는 충분 조건.
    eps = sqrt(log(2/delta)/(2m))이고 eps < min(theta, 1-theta)여야 한다."""
    eps = sqrt(log(2.0 / delta) / (2.0 * m))
    if not eps < min(theta, 1.0 - theta):
        return False
    j = q0 + q1 - 1.0
    rhs = ((1 - theta) ** 2 / (1 - theta - eps) * q0 * (1 - q0) + theta**2 / (theta - eps) * q1 * (1 - q1)) / j**2
    return theta * (1 - theta) >= rhs


MIN_SYMMETRIC_Q = 0.5 + 1.0 / (2.0 * sqrt(2.0))  # 식 (16)이 비지 않는 최소 q


# ----------------------------------------------------------------------------
# 6. 둘 이상 범주 (부록 B)와 분포 이동 (§8)
# ----------------------------------------------------------------------------


def confusion_from_counts(z, zhat, k: int) -> np.ndarray:
    """[Pr(Zhat=a | Z=b)]_{a,b} 열 정규화 혼동 행렬. 범주는 0..k-1."""
    z, zhat = np.asarray(z), np.asarray(zhat)
    c = np.zeros((k, k))
    for a in range(k):
        for b in range(k):
            c[a, b] = np.sum((zhat == a) & (z == b))
    return c / c.sum(axis=0, keepdims=True)


def correct_distribution(conf: np.ndarray, phat: np.ndarray) -> np.ndarray:
    """식 (13): theta_hat = Pr(Zhat|Z)^{-1} p_hat (정칙일 때)."""
    return np.linalg.solve(conf, np.asarray(phat, float))


def binary_confusion(q0, q1):
    """이진 혼동 행렬(범주 순서: 1, 0): [[q1, 1-q0], [1-q1, q0]]."""
    return np.array([[q1, 1.0 - q0], [1.0 - q1, q0]])


def estimator_expectations(theta_P, theta_Q, q0, q1):
    """표 2의 추정량 (i)-(v)가 시험 분포 P에서 갖는 기댓값(판정자 조건부 행동은 P와 Q에서 같음).
    (ii) 보정만 E_Q[Z] = theta_Q, (iii) 차이 E_P[Zhat] + E_Q[Z - Zhat], (iv) 조건부 보정
    Pr_Q(Z=1|Zhat=1) E_P[Zhat=1] + Pr_Q(Z=1|Zhat=0) E_P[Zhat=0], (v) 오분류 보정."""
    pP = judge_mean(theta_P, q0, q1)
    pQ = judge_mean(theta_Q, q0, q1)
    # Q에서 Pr(Z=1 | Zhat=1) = q1 theta_Q / pQ, Pr(Z=1 | Zhat=0) = (1-q1) theta_Q / (1-pQ)
    cond1 = q1 * theta_Q / pQ
    cond0 = (1 - q1) * theta_Q / (1 - pQ)
    return {
        "i_naive": pP,
        "ii_cal_only": theta_Q,
        "iii_difference": pP + (theta_Q - pQ),
        "iv_conditional": cond1 * pP + cond0 * (1 - pP),
        "v_ours": (pP + q0 - 1.0) / (q0 + q1 - 1.0),
    }


# ----------------------------------------------------------------------------
# 7. 후속 문헌과 비교: 보정 표본이 무작위일 때 점근 분산 (Chen 외 2026, 식 7과 9)
# ----------------------------------------------------------------------------


def var_rg_random_cal(theta, q0, q1, n, m):
    """보정 표본이 같은 모집단에서 무작위(m1 ~ m theta)일 때 Rogan-Gladen의 점근 분산.
    논문 식 (10)에 m0 = (1-th) m, m1 = th m을 넣은 것과 같다."""
    j = q0 + q1 - 1.0
    p = judge_mean(theta, q0, q1)
    return (p * (1 - p) / n + ((1 - theta) * q0 * (1 - q0) + theta * q1 * (1 - q1)) / m) / j**2


def var_ppi_binary(theta, q0, q1, n, m):
    """PPI 추정량 p_hat - mean(Zhat_j - Z_j)의 분산: p(1-p)/n + Var(Zhat - Z)/m."""
    p = judge_mean(theta, q0, q1)
    err = (1 - theta) * (1 - q0) + theta * (1 - q1)  # Pr(Zhat != Z)
    return p * (1 - p) / n + (err - (p - theta) ** 2) / m


# ----------------------------------------------------------------------------
# 8. 정확 열거 (몬테카를로 대신 확률 가중 합)
# ----------------------------------------------------------------------------


def exact_moments(theta, q0, q1, n, m0, m1):
    """theta_hat(식 5, 자르지 않음)의 정확한 평균과 분산을 모든 (X, K0, K1) 조합에서 계산한다.
    X ~ Bin(n, p), K0 ~ Bin(m0, q0), K1 ~ Bin(m1, q1). q0_hat + q1_hat <= 1인 조합은
    추정량이 정의되지 않아 제외하고 그 확률 질량을 함께 돌려준다."""
    p = judge_mean(theta, q0, q1)
    px, pk0, pk1 = binom_pmf(n, p), binom_pmf(m0, q0), binom_pmf(m1, q1)
    x = np.arange(n + 1)[:, None, None] / n
    k0 = np.arange(m0 + 1)[None, :, None] / m0
    k1 = np.arange(m1 + 1)[None, None, :] / m1
    w = px[:, None, None] * pk0[None, :, None] * pk1[None, None, :]
    j = np.broadcast_to(k0 + k1 - 1.0, w.shape)
    ok = j > 0
    th = np.where(ok, (x + k0 - 1.0) / np.where(ok, j, 1.0), 0.0)
    mass = float(w[ok].sum())
    mean = float((w * th)[ok].sum() / mass)
    var = float((w * (th - mean) ** 2)[ok].sum() / mass)
    return {"mean": mean, "var": var, "excluded_mass": 1.0 - mass}


def exact_coverage(thetas, q0, q1, n, m0, m1, alpha: float = 0.05, shift: bool = True):
    """식 (6)의 구간이 참 theta를 덮을 정확한 확률. 논문 그림 5b의 반복 10,000회 평균을
    (n+1)(m0+1)(m1+1)개 결과의 확률 가중 합으로 바꾼 것이다. 구간은 theta와 무관하므로
    k0마다 (X, K1) 격자의 구간을 한 번 구하고 theta마다 가중 합을 누적한다(메모리는 격자 한 장).
    분모 q0~ + q1~ - 1 <= 0인 조합(nan)은 덮지 못한 것으로 센다(질량은 아주 작다)."""
    thetas = np.atleast_1d(np.asarray(thetas, float))
    xs = np.arange(n + 1)[:, None] / n
    k1s = np.arange(m1 + 1)[None, :] / m1
    pk0 = binom_pmf(m0, q0)
    pk1 = binom_pmf(m1, q1)
    px = [binom_pmf(n, judge_mean(th, q0, q1)) for th in thetas]
    out = np.zeros(thetas.size)
    for k0 in range(m0 + 1):
        with np.errstate(divide="ignore", invalid="ignore"):
            c = ci_adjusted(xs, k0 / m0, k1s, n, m0, m1, alpha, shift)
        for i, th in enumerate(thetas):
            hit = (c["lo"] <= th) & (th <= c["hi"])  # nan은 False
            out[i] += pk0[k0] * float(px[i] @ hit.astype(float) @ pk1)
    return out


def exact_coverage_naive(thetas, q0, q1, n, alpha: float = 0.05):
    """조정 없는 원시 통과율 구간 p_hat +- z sqrt(p_hat(1-p_hat)/n)가 참 theta를 덮을 정확한 확률."""
    z = zcrit(alpha)
    x = np.arange(n + 1) / n
    half = z * np.sqrt(x * (1 - x) / n)
    out = []
    for th in np.atleast_1d(np.asarray(thetas, float)):
        px = binom_pmf(n, judge_mean(th, q0, q1))
        out.append(float(px[(x - half <= th) & (th <= x + half)].sum()))
    return np.array(out)
