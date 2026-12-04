"""Self-consistency(Wang et al., 2022, arXiv:2203.11171) 최소 구현: 답 집계 산술만 다룬다. 모델 추론은 없다.

들어 있는 것
  1. 집계 규칙: 다수결, 정규화·비정규화 로그확률 가중 합과 가중 평균 (논문 Sec 2, 식 1, 표 1)
  2. 정확식: 문항의 답 분포 p(p[0]이 정답)가 주어졌을 때, 표본 m개의 다수결이 맞을 확률
     (다항분포를 정확히 합산한다. 반복 시뮬레이션이 아니다). 동점 규칙 세 가지.
  3. 성질: m -> 무한대의 극한 (정답이 단독 최빈일 때만 1), 오류 확률의 체르노프형 상계
  4. 문항 집합: 정답 확률 p0가 Beta 분포를 따르는 문항 집합의 정확도 곡선 (포화 모양)
  5. 가중 합산 토이: 경로 확률 가중치가 왜 비정규화에서 한 경로에 쏠리는지 (유효 표본 수)

가정: 표본은 서로 독립이고 같은 분포(i.i.d.)다. 실제 모델의 표본은 같은 프롬프트에서 나와 상관이 있을 수 있다.
의존성은 표준 라이브러리와 numpy뿐이다(텐서·자동미분이 필요 없어 PyTorch를 쓰지 않았다).
실행 예: python3 -c "import minimal_impl as mi; print(mi.majority_correct_prob([0.5,0.3,0.2], 40))"
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from fractions import Fraction

import numpy as np

TIE_RULES = ("random", "optimistic", "pessimistic")
M_MAX = 150  # float64로 m!을 다룰 수 있는 한계 안에서 쓴다


# --------------------------------------------------------------------------------------
# 1. 집계 규칙
# --------------------------------------------------------------------------------------
def majority_vote(answers):
    """가장 많이 나온 답. 동점이면 먼저 나온 답(표본 순서 기준)을 고른다. 논문의 arg max_a sum_i 1(a_i = a)."""
    counts = Counter(answers)
    best = max(counts.values())
    for a in answers:
        if counts[a] == best:
            return a


def path_weights(logps, lengths, normalized):
    """경로 가중치. 정규화(식 1): exp(logP / K), 비정규화: exp(logP). logP는 경로 (r_i, a_i)의 토큰 로그확률 합, K는 토큰 수."""
    logps = np.asarray(logps, dtype=float)
    if normalized:
        logps = logps / np.asarray(lengths, dtype=float)
    return np.exp(logps - logps.max())  # 최댓값으로 나눈 상수배라 argmax는 같다(오버플로 방지)


def aggregate(answers, logps, lengths, scheme):
    """표 1의 다섯 규칙. scheme: majority, sum_norm, sum_unnorm, avg_norm, avg_unnorm.
    sum은 답마다 가중치를 더하고, avg는 그 합을 답의 등장 횟수로 나눈다. 동점은 먼저 나온 답. 반환: (고른 답, 답별 점수)."""
    if scheme == "majority":
        w, avg = np.ones(len(answers)), False
    else:
        kind, norm = scheme.split("_")
        w, avg = path_weights(logps, lengths, norm == "norm"), kind == "avg"
    score, cnt = {}, Counter(answers)
    for a, wi in zip(answers, w):
        score[a] = score.get(a, 0.0) + wi
    if avg:
        score = {a: s / cnt[a] for a, s in score.items()}
    best = max(score.values())
    for a in answers:
        if math.isclose(score[a], best, rel_tol=1e-12, abs_tol=0.0):
            return a, score


def sample_and_rank(answers, logps, lengths, normalized):
    """표본 중 확률이 가장 높은 경로 하나의 답 (논문 Sec 3.4, 그림 3의 비교 대상)."""
    w = path_weights(logps, lengths, normalized)
    return answers[int(np.argmax(w))]


def effective_sample_size(w):
    """(sum w)^2 / sum w^2. 가중치가 같으면 표본 수 n, 한 경로에 쏠리면 1."""
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / (w ** 2).sum())


# --------------------------------------------------------------------------------------
# 2. 정확식: 다수결이 정답일 확률
# --------------------------------------------------------------------------------------
def _tie_weight(t, tie):
    """정답과 같은 최다 득표를 한 오답이 t개일 때 정답이 뽑힐 확률."""
    if t == 0:  # 단독 최다 득표
        return 1.0
    if tie == "random":  # 무작위 또는 먼저 나온 답. 표본 순서가 교환 가능해서 같은 값이다
        return 1.0 / (t + 1)
    if tie == "optimistic":  # 동점이면 정답
        return 1.0
    if tie == "pessimistic":  # 동점이면 오답 (엄격한 최빈만 인정)
        return 0.0
    raise ValueError(tie)


def _check_p(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or len(p) < 1 or (p < 0).any() or abs(p.sum() - 1) > 1e-9:
        raise ValueError("p는 합이 1인 비음수 벡터여야 한다 (p[0] = 정답)")
    return p


def majority_correct_prob(p, m, tie="random"):
    """답 분포 p(p[0]이 정답)에서 독립 표본 m개를 뽑아 다수결할 때 정답일 확률. 결정적 계산이다.

    정답 득표 수 j를 고정하면 정답 확률은 Binom(m, p0)이고, 나머지 m-j개는 q_i = p_i/(1-p0)인 다항분포를 따른다.
    오답 득표가 모두 j 이하이면서 정확히 t개가 j와 같은 확률을 생성함수
        prod_i ( sum_{c<j} (q_i x)^c / c!  +  y (q_i x)^j / j! )
    의 x^(m-j) y^t 계수에 (m-j)!를 곱해 얻는다. 동점 t개에는 정답이 뽑힐 확률 w(t)를 곱한다.
    """
    p = _check_p(p)
    if m < 1 or m > M_MAX:
        raise ValueError(f"1 <= m <= {M_MAX}")
    p0, others = float(p[0]), p[1:]
    if len(others) == 0:
        return 1.0
    if p0 >= 1.0:
        return 1.0
    q = others / (1.0 - p0)
    total = 0.0
    for j in range(1, m + 1):
        r = m - j
        # 정답 득표 j: 이항 확률(로그로 계산)
        if p0 == 0.0:
            break
        logb = math.lgamma(m + 1) - math.lgamma(j + 1) - math.lgamma(r + 1) + j * math.log(p0)
        if r > 0:
            logb += r * math.log1p(-p0)
        # D[t, s]: 지금까지 본 오답들 중 t개가 정확히 j표, 표 합이 s인 계수
        T = len(others)
        D = np.zeros((T + 1, r + 1))
        D[0, 0] = 1.0
        for qi in q:
            below = np.array([qi ** c / math.factorial(c) if qi > 0 or c == 0 else 0.0 for c in range(min(j - 1, r) + 1)])
            eq = (qi ** j / math.factorial(j) if (qi > 0 and j <= r) else 0.0)
            new = np.zeros_like(D)
            for t in range(T + 1):
                new[t] += np.convolve(D[t], below)[: r + 1]
                if eq != 0.0 and t + 1 <= T:
                    shifted = np.zeros(r + 1)
                    shifted[j:] = D[t][: r + 1 - j] * eq
                    new[t + 1] += shifted
            D = new
        fact = math.exp(math.lgamma(r + 1))
        win = sum(_tie_weight(t, tie) * D[t, r] * fact for t in range(T + 1))
        total += math.exp(logb) * win
    return min(max(total, 0.0), 1.0)


def majority_correct_prob_enum(p, m, tie="random"):
    """같은 값을 Fraction으로 모든 득표 벡터를 열거해 구한다(작은 m, 작은 답 수 검증용). 확률 p는 Fraction이어도 된다."""
    p = [Fraction(x).limit_denominator(10 ** 9) for x in p]
    K, total = len(p), Fraction(0)
    fact = [math.factorial(i) for i in range(m + 1)]
    for c in itertools.product(range(m + 1), repeat=K - 1):
        c0 = m - sum(c)
        if c0 < 0:
            continue
        cs = (c0,) + c
        pr = Fraction(fact[m])
        for ci, pi in zip(cs, p):
            pr *= pi ** ci / fact[ci]
        top = max(cs)
        if c0 < top:
            continue
        t = sum(1 for x in c if x == top)
        w = {"random": Fraction(1, t + 1), "optimistic": Fraction(1), "pessimistic": Fraction(0 if t else 1)}[tie]
        total += pr * w
    return float(total)


def first_occurrence_correct_prob(p, m):
    """표본 순서 전체(K^m가지)를 열거하고 majority_vote(먼저 나온 답)를 실제로 돌려 정답일 확률을 구한다.
    무작위 동점 규칙의 정확식과 같아야 한다."""
    p = [Fraction(x).limit_denominator(10 ** 9) for x in p]
    total = Fraction(0)
    for seq in itertools.product(range(len(p)), repeat=m):
        pr = Fraction(1)
        for a in seq:
            pr *= p[a]
        if majority_vote(list(seq)) == 0:
            total += pr
    return float(total)


def majority_limit(p):
    """m -> 무한대에서 다수결이 정답일 극한. 정답이 단독 최빈이면 1, 오답이 최빈이면 0,
    정답이 최빈과 같고 같은 표의 오답이 t개면 1/(t+1). 이 경우 정확히 같은 표가 되는 사건의 확률이 m^(-1/2)로 0에 가서
    동점 규칙(무작위·낙관·비관)은 극한에 영향이 없고, 대칭성만 남는다."""
    p = _check_p(p)
    top_other = float(p[1:].max()) if len(p) > 1 else 0.0
    if p[0] > top_other + 1e-12:
        return 1.0
    if p[0] < top_other - 1e-12:
        return 0.0
    t = int(np.sum(np.isclose(p[1:], p[0])))
    return 1.0 / (t + 1)


def error_bound(p, m):
    """체르노프형 상계: 1 - P(정답이 엄격한 최빈) <= sum_j (1 - (sqrt(p0) - sqrt(pj))^2)^m.
    오답 j가 정답과 같거나 많이 나올 사건 {n_j >= n_0}에 E[exp(s(1_j - 1_0))] 곱을 s로 최소화(s = ln sqrt(p0/pj))해 얻는다.
    s >= 0이어야 하므로 pj >= p0인 항은 최적 s가 0이고 상계가 1이다(쓸모가 없다).
    정답이 단독 최빈일 때만 모든 항이 1보다 작아 m에 따라 지수로 줄어든다."""
    p = _check_p(p)
    return float(sum(1.0 if pj >= p[0] else (1.0 - (math.sqrt(p[0]) - math.sqrt(pj)) ** 2) ** m for pj in p[1:] if pj > 0))


def decay_rate(p):
    """m이 클 때 오류 확률의 지수 감쇠율의 상계 -ln(1 - (sqrt(p0) - sqrt(p_top))^2). 0이면 감쇠가 없다(최빈이 아님)."""
    p = _check_p(p)
    pt = float(p[1:].max())
    if p[0] <= pt:
        return 0.0
    return -math.log(1.0 - (math.sqrt(p[0]) - math.sqrt(pt)) ** 2)


# --------------------------------------------------------------------------------------
# 3. 문항 집합: p0가 Beta 분포인 문항들의 정확도 곡선
# --------------------------------------------------------------------------------------
def answer_dist(p0, rho=0.5, n_wrong=4):
    """정답 확률 p0인 문항의 답 분포. 오답 질량 (1-p0)의 rho가 한 오답에 몰리고 나머지는 n_wrong개에 균등.
    rho와 n_wrong은 가정이다(논문은 문항별 답 분포를 공개하지 않았다)."""
    rest = (1.0 - p0) * (1.0 - rho) / n_wrong
    return np.array([p0, (1.0 - p0) * rho] + [rest] * n_wrong)


def beta_grid(a, b, n=40):
    """Beta(a, b)를 (0,1) 위 n개 구간 중점으로 근사한 (p0, 가중치)."""
    x = (np.arange(n) + 0.5) / n
    lw = (a - 1) * np.log(x) + (b - 1) * np.log1p(-x)
    w = np.exp(lw - lw.max())
    return x, w / w.sum()


_CURVE_CACHE: dict = {}


def curve_table(ms, tie="random", rho=0.5, n_wrong=4, n=40):
    """격자 p0마다 m별 다수결 정답 확률 표 (len(grid), len(ms)). 같은 설정은 한 번만 계산한다."""
    key = (tuple(ms), tie, rho, n_wrong, n)
    if key not in _CURVE_CACHE:
        x = (np.arange(n) + 0.5) / n
        _CURVE_CACHE[key] = np.array([[majority_correct_prob(answer_dist(p0, rho, n_wrong), m, tie) for m in ms] for p0 in x])
    return _CURVE_CACHE[key]


def mixture_curve(a, b, ms, tie="random", rho=0.5, n_wrong=4, n=40):
    """p0 ~ Beta(a, b)인 문항 집합에서 m별 다수결 정확도와 (m=1의 표본 정확도 = a/(a+b))."""
    x, w = beta_grid(a, b, n)
    return w @ curve_table(ms, tie, rho, n_wrong, n)


def mixture_limit(a, b, rho=0.5, n_wrong=4, n=400):
    """m -> 무한대 극한 정확도 = 정답이 최빈인 문항의 비율(동점은 규칙대로)."""
    x, w = beta_grid(a, b, n)
    return float(sum(wi * majority_limit(answer_dist(xi, rho, n_wrong)) for xi, wi in zip(x, w)))


# --------------------------------------------------------------------------------------
# 5. 가중 합산 토이: 경로 확률 가중치
# --------------------------------------------------------------------------------------
def simulate_schemes(p, m, n_trials, seed=0, len_mean=60.0, len_sd=15.0, lp_mean=-0.25, lp_sd=0.03, tok_noise=0.10):
    """한 문항의 표본 m개마다 답은 p에서, 토큰 수 K는 정규분포(최소 5)에서, 토큰 평균 로그확률은 정답과 무관한 정규분포에서 뽑는다
    (논문 각주 2: 모델이 정답과 오답을 잘 구분하지 못한다는 관측을 가정으로 쓴다). 경로 로그확률 = K * (평균 + 잡음).
    다섯 규칙과 sample_and_rank의 정답률을 반환한다. 시드 고정 몬테카를로이며 규칙 사이의 순서만 보는 토이다."""
    rng = np.random.default_rng(seed)
    p = _check_p(p)
    schemes = ["majority", "sum_norm", "sum_unnorm", "avg_norm", "avg_unnorm"]
    hit = {s: 0 for s in schemes}
    hit["rank_unnorm"] = 0
    ess = {"norm": 0.0, "unnorm": 0.0}
    for _ in range(n_trials):
        ans = rng.choice(len(p), size=m, p=p).tolist()
        K = np.maximum(rng.normal(len_mean, len_sd, size=m), 5.0)
        mu = rng.normal(lp_mean, lp_sd, size=m) + rng.normal(0.0, tok_noise * abs(lp_mean), size=m)
        logps = K * mu
        for s in schemes:
            hit[s] += aggregate(ans, logps, K, s)[0] == 0
        hit["rank_unnorm"] += sample_and_rank(ans, logps, K, False) == 0
        ess["norm"] += effective_sample_size(path_weights(logps, K, True))
        ess["unnorm"] += effective_sample_size(path_weights(logps, K, False))
    out = {s: hit[s] / n_trials for s in hit}
    out["ess_norm"], out["ess_unnorm"] = ess["norm"] / n_trials, ess["unnorm"] / n_trials
    return out
