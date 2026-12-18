"""Choi et al., "Diagnosing the Reliability of LLM-as-a-Judge via Item Response Theory"(arXiv:2602.00521)의 최소 구현.

고정한 모수에서만 계산한다. 모수 적합(MCMC, 최적화)과 반복 표집은 하지 않는다.
  - 등급 반응 모형(GRM)의 범주 확률, 가능도, 점수 함수, 정보 함수(식 1, 13)
  - 격자 구적으로 구한 사후 평균·분산과 주변 신뢰도 rho(식 4)의 정확한 값
  - 판정자 진단 지표: CV(식 2, 3), theta_range와 theta_ratio(식 5, 6), Wasserstein 거리(식 7)
numpy만 쓴다. 기호는 논문과 같다: theta 잠재 품질, alpha 변별도, betas 임계값(K-1개, 오름차순).
"""
import itertools

import numpy as np

GRID = np.linspace(-8.0, 8.0, 3201)


# ---------------------------------------------------------------------------
# 1. GRM 범주 확률, 가능도, 점수, 정보
# ---------------------------------------------------------------------------
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def cumulative_probs(theta, alpha, betas):
    """P(Y >= k | theta), k = 1..K+1. 첫 열은 1(경계 beta_1 = -inf), 마지막 열은 0. 형태 (..., K+1)."""
    theta = np.asarray(theta, dtype=float)[..., None]
    betas = np.asarray(betas, dtype=float)
    inner = sigmoid(alpha * (theta - betas))  # (..., K-1): k = 2..K
    ones = np.ones(inner.shape[:-1] + (1,))
    zeros = np.zeros(inner.shape[:-1] + (1,))
    return np.concatenate([ones, inner, zeros], axis=-1)


def category_probs(theta, alpha, betas):
    """P(Y = k | theta) = P(Y >= k) - P(Y >= k+1) (식 13). 형태 (..., K)."""
    c = cumulative_probs(theta, alpha, betas)
    return c[..., :-1] - c[..., 1:]


def check_ordered(betas):
    return bool(np.all(np.diff(np.asarray(betas, dtype=float)) > 0))


def loglik(y, theta, alpha, betas):
    """한 변형 p의 로그 가능도. y는 1..K의 정수 배열(문항 j마다), theta는 같은 길이."""
    p = category_probs(theta, alpha, betas)
    y = np.asarray(y, dtype=int)
    return float(np.sum(np.log(p[np.arange(len(y)), y - 1])))


def loglik_variants(Y, theta, alphas, betas_list):
    """Y[p][j]: 변형 p가 문항 j에 준 점수. theta를 공유하고 변형마다 (alpha_p, beta_p)를 가진다(식 1의 결합)."""
    return sum(loglik(Y[p], theta, alphas[p], betas_list[p]) for p in range(len(alphas)))


def score_theta(theta, alpha, betas):
    """d/dtheta log P(Y=k | theta)의 닫힌 식. 형태 (..., K).

    P*_k = P(Y>=k)이면 dP*_k/dtheta = alpha P*_k (1 - P*_k)라서
    score_k = alpha [w_k - w_{k+1}] / P_k, w_k = P*_k (1 - P*_k) (w_1 = w_{K+1} = 0).
    """
    c = cumulative_probs(theta, alpha, betas)
    w = alpha * c * (1.0 - c)
    return (w[..., :-1] - w[..., 1:]) / category_probs(theta, alpha, betas)


def information(theta, alpha, betas):
    """Fisher 정보 I(theta) = sum_k P_k score_k^2 = alpha^2 sum_k (w_k - w_{k+1})^2 / P_k."""
    p = category_probs(theta, alpha, betas)
    return np.sum(p * score_theta(theta, alpha, betas) ** 2, axis=-1)


def information_numeric(theta, alpha, betas, h=1e-4):
    """-E[d^2/dtheta^2 log P_Y]를 중심 차분으로 구한 값(닫힌 식과 비교용)."""
    p0 = category_probs(theta, alpha, betas)
    logp = lambda t: np.log(category_probs(t, alpha, betas))
    d2 = (logp(np.asarray(theta) + h) - 2 * np.log(p0) + logp(np.asarray(theta) - h)) / h**2
    return -np.sum(p0 * d2, axis=-1)


def information_variants(theta, alphas, betas_list):
    """변형들이 theta 조건부로 독립이라는 가정(지역 독립) 아래 정보는 변형별 정보의 합."""
    return sum(information(theta, a, b) for a, b in zip(alphas, betas_list))


def reparam(theta, alpha, betas, a, c):
    """논문 부록 A.1의 불변 변환: theta -> a theta + c, beta -> a beta + c, alpha -> alpha / a (a > 0)."""
    if a <= 0:
        raise ValueError("a must be positive")
    return a * np.asarray(theta, dtype=float) + c, alpha / a, a * np.asarray(betas, dtype=float) + c


def param_counts(n_items, n_variants, K):
    """부록 A.1의 모수 수 |D| + |P| + |P|(K-1)와 관측 수 |P||D|. 코드의 n_params = n_id + n_prompt*K와 같다."""
    n_params = n_items + n_variants + n_variants * (K - 1)
    return n_params, n_variants * n_items


# ---------------------------------------------------------------------------
# 2. 사후분포와 주변 신뢰도 rho (식 4)의 정확한 값 (격자 구적, 표본 추출 없음)
# ---------------------------------------------------------------------------
def prior_weights(grid=GRID):
    """theta ~ N(0,1)을 격자 위의 이산 분포로. 합이 1."""
    w = np.exp(-0.5 * grid**2)
    return w / w.sum()


def pattern_posteriors(alphas, betas_list, grid=GRID):
    """모든 응답 패턴 y = (y_1..y_|P|)에 대해 (패턴, 주변 확률, 사후 평균, 사후 분산)을 돌려준다.

    변형 수 |P|와 범주 수 K에 대해 K^|P|개 패턴을 모두 센다(작은 K, |P|에서만 쓴다).
    """
    w0 = prior_weights(grid)
    probs = [category_probs(grid, a, b) for a, b in zip(alphas, betas_list)]  # (G, K_p)
    ks = [p.shape[1] for p in probs]
    pats, marg, mean, var = [], [], [], []
    for pat in itertools.product(*[range(k) for k in ks]):
        lik = np.ones_like(grid)
        for p, k in zip(probs, pat):
            lik = lik * p[:, k]
        joint = w0 * lik
        m = joint.sum()
        post = joint / m
        mu = float(np.sum(post * grid))
        pats.append(tuple(k + 1 for k in pat))
        marg.append(float(m))
        mean.append(mu)
        var.append(float(np.sum(post * (grid - mu) ** 2)))
    return pats, np.array(marg), np.array(mean), np.array(var)


def marginal_reliability(alphas, betas_list, grid=GRID):
    """식 (4)의 모집단 값: Var(E[theta|Y]) / (Var(E[theta|Y]) + E[Var(theta|Y)]).

    반환: (rho, Var(E), E(Var), 사전 분산). 전분산 법칙으로 Var(E) + E(Var)는 사전 분산(= 1)과 같다.
    """
    _, m, mu, var = pattern_posteriors(alphas, betas_list, grid)
    mean_all = float(np.sum(m * mu))
    var_e = float(np.sum(m * (mu - mean_all) ** 2))
    e_var = float(np.sum(m * var))
    w0 = prior_weights(grid)
    prior_var = float(np.sum(w0 * grid**2) - np.sum(w0 * grid) ** 2)
    return var_e / (var_e + e_var), var_e, e_var, prior_var


def van_trees_bound(alphas, betas_list, grid=GRID):
    """Bayesian Cramer-Rao(van Trees): E[Var(theta|Y)] >= 1 / (J_prior + E_theta[I(theta)]), J_prior = 1.

    반환: (하한, 정보의 사전 평균). 이 하한으로 rho <= Ibar / (1 + Ibar)가 따른다.
    """
    w0 = prior_weights(grid)
    ibar = float(np.sum(w0 * information_variants(grid, alphas, betas_list)))
    return 1.0 / (1.0 + ibar), ibar


def quantizer_ceiling(thresholds):
    """변형이 하나이고 alpha -> infinity일 때 rho의 상한: 임계값이 나누는 구간들의 조건부 평균이 설명하는 분산 sum_k p_k mu_k^2.

    theta ~ N(0,1)이 K개 구간으로 나뉘고 구간 평균만 아는 경우의 Var(E[theta|cell]). 유한 alpha의 rho는 이보다 작다.
    이진(임계값 0)이면 2/pi = 0.6366, 3점(+-0.612)이면 약 0.810이다.
    """
    from math import erf, exp, pi, sqrt

    edges = [-np.inf] + [float(t) for t in thresholds] + [np.inf]
    cdf = lambda x: 0.5 * (1 + erf(x / sqrt(2))) if np.isfinite(x) else (1.0 if x > 0 else 0.0)
    pdf = lambda x: exp(-x * x / 2) / sqrt(2 * pi) if np.isfinite(x) else 0.0
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        p = cdf(hi) - cdf(lo)
        total += (pdf(lo) - pdf(hi)) ** 2 / p  # p * mu^2, mu = (pdf(lo) - pdf(hi)) / p
    return total


def marginal_category_probs(alpha, betas, prior_mean=0.0, prior_sd=1.0, grid=None):
    """한 변형만 있을 때 Y의 주변 분포(theta ~ N(prior_mean, prior_sd^2)를 격자로 적분)."""
    if grid is None:
        grid = prior_mean + prior_sd * GRID
    w = np.exp(-0.5 * ((grid - prior_mean) / prior_sd) ** 2)
    w = w / w.sum()
    return np.sum(w[:, None] * category_probs(grid, alpha, betas), axis=0)


def match_betas(alpha_new, target_marginals, grid_b=np.linspace(-12, 12, 4801)):
    """변형이 하나일 때, 주어진 주변 분포(P(Y=k))를 alpha_new에서 똑같이 내는 임계값.

    P(Y>=k) = E_theta sigmoid(alpha (theta - beta_k))가 beta_k에 대해 단조 감소임을 이용해 보간으로 되짚는다.
    적합이 아니라 단조 함수의 역함수 계산이다.
    """
    target = np.asarray(target_marginals, dtype=float)
    tail = np.cumsum(target[::-1])[::-1][1:]  # P(Y >= k), k = 2..K
    w = prior_weights()
    surv = np.array([np.sum(w * sigmoid(alpha_new * (GRID - b))) for b in grid_b])  # 감소 함수
    return np.interp(-tail, -surv, grid_b)


# ---------------------------------------------------------------------------
# 3. 판정자 진단 지표 (고정한 theta 추정값과 점수에서)
# ---------------------------------------------------------------------------
def v_bar(theta_hat, y, ddof=1, denom="count"):
    """식 (2)의 V_bar_p: 점수값마다 theta_hat의 분산을 구해 평균. 원소가 1개뿐인 점수값은 뺀다(공식 코드).

    denom="count"는 평균(공식 코드와 본문 문장), denom="count-1"은 식 (2)에 인쇄된 1/(|K_p|-1) 앞 계수.
    """
    theta_hat, y = np.asarray(theta_hat, dtype=float), np.asarray(y)
    vs = [np.var(theta_hat[y == k], ddof=ddof) for k in np.unique(y) if np.sum(y == k) > 1]
    if not vs:
        return np.nan
    d = len(vs) if denom == "count" else len(vs) - 1
    return float(np.sum(vs) / d)


def cv_across_variants(theta_hat, Y, denom="count"):
    """식 (3): 변형별 V_bar_p의 표본 표준편차(ddof=1) / 평균. theta_hat은 변형들이 공유하는 추정값."""
    vb = np.array([v_bar(theta_hat, y, denom=denom) for y in Y])
    return float(np.std(vb, ddof=1) / np.mean(vb))


def theta_range(theta_hat, y):
    """식 (6): 최고 점수 문항들의 theta 중앙값 - 최저 점수 문항들의 theta 중앙값."""
    theta_hat, y = np.asarray(theta_hat, dtype=float), np.asarray(y)
    return float(np.median(theta_hat[y == y.max()]) - np.median(theta_hat[y == y.min()]))


def theta_ratio(theta_llm, y_llm, theta_human, y_human):
    """식 (5): 판정자의 theta_range / 사람의 theta_range."""
    return theta_range(theta_llm, y_llm) / theta_range(theta_human, y_human)


def wasserstein_1d(x, y):
    """식 (7)의 W1(경험 분포 두 개). 표본 수가 달라도 정확: 두 경험 CDF 차이의 절댓값 적분."""
    x, y = np.sort(np.asarray(x, dtype=float)), np.sort(np.asarray(y, dtype=float))
    pts = np.sort(np.concatenate([x, y]))
    fx = np.searchsorted(x, pts[:-1], side="right") / len(x)
    fy = np.searchsorted(y, pts[:-1], side="right") / len(y)
    return float(np.sum(np.abs(fx - fy) * np.diff(pts)))


def conditional_theta_median(alpha, betas, k, grid=GRID):
    """모집단에서 theta ~ N(0,1), 점수가 k일 때 theta의 조건부 중앙값(고정 모수, 격자)."""
    dens = prior_weights(grid) * category_probs(grid, alpha, betas)[:, k - 1]
    cdf = np.cumsum(dens) / dens.sum()
    return float(np.interp(0.5, cdf, grid))


def population_theta_range(alpha, betas, grid=GRID):
    """고정 모수에서 식 (6)의 모집단 판. 점수 1과 K의 조건부 중앙값 차이."""
    K = len(betas) + 1
    return conditional_theta_median(alpha, betas, K, grid) - conditional_theta_median(alpha, betas, 1, grid)


def posterior_mean_by_rating(alpha, betas, grid=GRID):
    """변형이 하나일 때 theta의 사후 평균 E[theta | Y = k], k = 1..K (EAP). 형태 (K,).

    변형이 하나뿐인 적합에서는 문항의 theta 추정값이 자기 점수의 함수라서, 식 (5)~(7)의 입력이 이 K개 값과 점수 빈도로 정해진다.
    """
    dens = prior_weights(grid)[:, None] * category_probs(grid, alpha, betas)
    return np.sum(dens * grid[:, None], axis=0) / dens.sum(axis=0)


# ---------------------------------------------------------------------------
# 4. 부록 A.1의 생성 이야기(로지스틱 잡음)와 CV 기준 해석
# ---------------------------------------------------------------------------
def logistic_survival(t, alpha):
    """잡음 eps ~ Logistic(0, 1/alpha)의 P(eps >= t) = 1 / (1 + exp(alpha t)) (식 11)."""
    return 1.0 / (1.0 + np.exp(alpha * np.asarray(t, dtype=float)))


def logistic_noise_variance(alpha, n=400001, span=60.0):
    """Logistic(0, 1/alpha)의 분산을 밀도의 수치 적분으로(닫힌 식은 pi^2 / (3 alpha^2))."""
    t = np.linspace(-span / alpha, span / alpha, n)
    f = alpha * np.exp(-alpha * t) / (1.0 + np.exp(-alpha * t)) ** 2
    g = f * t**2
    return float(np.sum((g[1:] + g[:-1]) * np.diff(t)) / 2.0)


def chebyshev_within(cv, width=0.20):
    """CV = sigma/mu일 때 평균에서 +-width(상대) 안에 드는 비율의 하한 1 - 1/k^2, k = width / cv (k >= 1일 때)."""
    k = width / cv
    return max(0.0, 1.0 - 1.0 / k**2) if k >= 1 else 0.0


def max_sample_cv(n):
    """양수 n개 값의 표본 CV(ddof=1)의 최댓값 sqrt(n). 값 하나가 전부를 차지할 때."""
    return float(np.sqrt(n))
