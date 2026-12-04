"""Let's Verify Step by Step (PRM) 최소 구현: 점수 산술과 best-of-N·다수결의 정확한 기대 정답률.

모델 추론도 학습도 없다. 검증기가 낸 점수가 주어졌다고 보고, 그 점수로 풀이를 고르는 규칙의 성질만 계산한다.
numpy와 scipy만 쓴다(torch가 필요한 계산이 없다). 모든 기대값은 반복 시뮬레이션이 아니라 결정적 계산이다.

구성
  1. 집계    prm_score(곱·최솟값), step_prob(neutral 처리), orm_score, first_error_distribution
  2. 선택    best_of_n_pick, majority_vote
  3. 기대 정답률(정확)
     expected_best_of_n_pool     유한 풀(점수와 정오가 주어진 M개)에서 n개를 비복원으로 뽑을 때. 순서통계량 식, 동점은 균등 분할.
     best_of_n_binormal          정규 점수 모형. acc(n) = n p ∫ f_c(s) G(s)^(n-1) ds  (구적법)
     best_of_n_binary            이진 검증기(수락/거절). 닫힌 식.
     majority_vote_accuracy      답의 분포가 주어질 때 다수결 정답률. 다항분포를 DP로 정확히 합함.
  4. 열거 기준(시험용)  enumerate_*  : 모든 경우를 직접 세어 위 식과 대조한다.

핵심 식 (3절, 03 §3에서 유도)
  acc(n) = ∫_0^1 ρ(u) · n u^(n-1) du ,  ρ(u) = P(정답 | 점수의 분위수가 u)
  즉 best-of-n 정답률은 '보정된 정밀도 곡선 ρ'를 n개 중 최대 분위수(Beta(n,1) 분포)에서 평균낸 것이다.
  n→∞이면 ρ(1-)(점수 최상단의 정밀도)로 간다. 평균 판별력(AUC)이 아니라 꼬리가 정한다.

실행: python3 -I analysis/minimal_impl.py   (결과는 minimal_impl_results.json)
"""
import json
import math
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.stats import binom, norm

# =============================================================================================
# 1. 집계
# =============================================================================================


def step_prob(p_pos, p_neu, neutral_as_positive=True):
    """단계가 '긍정'일 확률. 논문 부록 F.2: neutral을 긍정으로 보면 p_pos + p_neu, 부정으로 보면 p_pos."""
    return p_pos + p_neu if neutral_as_positive else p_pos


def prm_score(step_probs, how="product"):
    """풀이 점수. product(논문 기본): 모든 단계가 맞을 확률. min: 가장 약한 단계."""
    q = np.asarray(step_probs, dtype=float)
    if q.size == 0 or (q < 0).any() or (q > 1).any():
        raise ValueError("단계 확률은 [0,1]의 비어 있지 않은 배열이어야 한다")
    if how == "product":
        return float(np.prod(q))
    if how == "min":
        return float(q.min())
    raise ValueError(how)


def orm_score(final_token_prob):
    """ORM 점수: 마지막 토큰의 '정답' 확률(논문 부록 E)."""
    return float(final_token_prob)


def first_error_distribution(step_probs):
    """q_i = P(단계 i가 맞음 | 앞 단계가 모두 맞음)일 때(첫 오류까지만 라벨한 PRM의 의미, 2.6절)
    첫 오류가 단계 i일 확률 (i=1..k)과 오류 없음 확률. 합은 1이고 오류 없음 = 곱 점수."""
    q = np.asarray(step_probs, float)
    surv = np.concatenate([[1.0], np.cumprod(q)])
    first = surv[:-1] * (1 - q)
    return first, float(surv[-1])


# =============================================================================================
# 2. 선택 규칙
# =============================================================================================


def best_of_n_pick(scores, n=None):
    """앞 n개 풀이 중 점수가 가장 큰 것의 색인. 동점이면 가장 앞(결정적)."""
    s = np.asarray(scores, float)[:n]
    return int(np.argmax(s))


def majority_vote(answers):
    """가장 많이 나온 답. 동점이면 먼저 나온 답(결정적)."""
    counts = {}
    for a in answers:
        counts[a] = counts.get(a, 0) + 1
    best = max(counts.values())
    for a in answers:
        if counts[a] == best:
            return a


# =============================================================================================
# 3. 기대 정답률 (정확)
# =============================================================================================


def expected_best_of_n_pool(scores, correct, n):
    """크기 M의 풀에서 n개를 비복원 균등 추출해 점수 최대(동점은 균등 선택)를 고를 때의 정답 확률. 정확(유리수).

    점수 내림차순으로 같은 점수의 묶음(크기 g)을 보고, 그 위에 a개가 있다면
    '표본의 최댓값이 이 묶음에 있을' 확률 = [C(M-a, n) - C(M-a-g, n)] / C(M, n),
    묶음 안에서는 균등하게 고르므로 정답 비율 c/g를 곱한다.
    """
    s = np.asarray(scores)
    c = np.asarray(correct, dtype=int)
    M = len(s)
    if not 1 <= n <= M:
        raise ValueError("1 <= n <= M")
    order = np.argsort(-s, kind="stable")
    s, c = s[order], c[order]
    total = math.comb(M, n)
    acc = Fraction(0)
    a = 0
    while a < M:
        g = 1
        while a + g < M and s[a + g] == s[a]:
            g += 1
        w = math.comb(M - a, n) - math.comb(M - a - g, n)
        acc += Fraction(int(c[a:a + g].sum()), g) * Fraction(w, total)
        a += g
    return float(acc)


def best_of_n_binormal(p, mu_c, sd_c, mu_w, sd_w, n, half=14.0, grid=40001):
    """정답 풀이의 점수 ~ N(mu_c, sd_c²), 오답 ~ N(mu_w, sd_w²), 정답 비율 p(문제의 통과율).
    acc(n) = n p ∫ f_c(s) G(s)^(n-1) ds,  G = p F_c + (1-p) F_w. 사다리꼴 구적법(격자 4만 점, 오차 ≲1e-7)."""
    lo = min(mu_c - half * sd_c, mu_w - half * sd_w)
    hi = max(mu_c + half * sd_c, mu_w + half * sd_w)
    s = np.linspace(lo, hi, grid)
    G = p * norm.cdf(s, mu_c, sd_c) + (1 - p) * norm.cdf(s, mu_w, sd_w)
    y = n * p * norm.pdf(s, mu_c, sd_c) * G ** (n - 1)
    return float(np.sum((y[1:] + y[:-1]) * np.diff(s)) / 2)


def binormal_auc(mu_c, sd_c, mu_w, sd_w):
    """P(정답 점수 > 오답 점수) = Φ((mu_c-mu_w)/sqrt(sd_c²+sd_w²))."""
    return float(norm.cdf((mu_c - mu_w) / math.hypot(sd_c, sd_w)))


def best_of_n_binary(p, tpr, fpr, n):
    """이진 검증기: 정답을 tpr 확률로, 오답을 fpr 확률로 '수락'. 수락된 것 중 균등 선택, 하나도 없으면 거절된 것 중 균등 선택.
    r = p·tpr + (1-p)·fpr (수락 확률), 정밀도 π = p·tpr / r, 거절된 표본의 정답 비율 ρ0 = p(1-tpr) / (1-r) 일 때
    acc(n) = π (1-(1-r)^n) + ρ0 (1-r)^n.   n=1이면 p, n→∞이면 π."""
    r = p * tpr + (1 - p) * fpr
    if r == 0:
        return p
    prec = p * tpr / r
    if r == 1:
        return prec
    rej = p * (1 - tpr) / (1 - r)
    miss = (1 - r) ** n
    return prec * (1 - miss) + rej * miss


def majority_vote_accuracy(probs, n):
    """독립 표본 n개의 답이 확률 probs (probs[0]이 정답, 나머지는 서로 다른 오답)로 나올 때
    다수결 정답률. 동점이면 동점인 답들 중 균등 선택. 다항분포를 정확히 합한다.

    정답이 k번 나왔다고 조건을 걸면 나머지 n-k번은 오답들 사이의 다항분포다.
    각 오답의 횟수 c_j ≤ k이고, c_j = k인 답이 t개면 정답이 이길 확률은 1/(t+1).
    (합, 동점 수) 상태의 DP로 합을 구한다(순차 이항 분해라 큰 n에서도 넘치지 않는다)."""
    p0 = float(probs[0])
    others = [float(x) for x in probs[1:]]
    if abs(sum(probs) - 1) > 1e-9:
        raise ValueError("probs의 합은 1")
    if not others or p0 >= 1.0:
        return 1.0
    q0 = 1.0 - p0
    r = [x / q0 for x in others]  # 오답들 사이의 조건부 확률
    K = len(r)
    tail = [sum(r[j:]) for j in range(K)]
    total = 0.0
    for k in range(n + 1):
        pk = math.comb(n, k) * p0 ** k * q0 ** (n - k)
        if pk < 1e-18:  # 합에서 빠지는 양은 n * 1e-18 이하
            continue
        m = n - k
        if m == 0:
            total += pk
            continue
        if k == 0:
            continue  # 오답이 모두 0번일 수 없다
        # dp[s, t]: 앞의 오답들이 s번 나왔고 그중 t개가 정확히 k번(정답과 동점)이며 모두 k번 이하일 확률
        # 오답 j의 횟수는 남은 m-s번 중 이항(r_j / 남은 질량)으로 나뉜다(다항분포의 순차 분해).
        dp = np.zeros((m + 1, K + 1))
        dp[0, 0] = 1.0
        for j in range(K):
            new = np.zeros_like(dp)
            pj = min(1.0, r[j] / tail[j])
            for ssum in range(m + 1):
                row = dp[ssum]
                if not row.any():
                    continue
                cmax = min(k, m - ssum)
                c = np.arange(cmax + 1)
                w = binom.pmf(c, m - ssum, pj)
                for t in range(K + 1):
                    if row[t] == 0.0:
                        continue
                    for ci, wi in zip(c, w):
                        tt = t + (1 if ci == k else 0)
                        if tt <= K:
                            new[ssum + ci, tt] += row[t] * wi
            dp = new
        total += pk * sum(dp[m, t] / (t + 1) for t in range(K + 1))
    return float(total)


def majority_vote_limit(probs):
    """n→∞의 다수결 정답률: 정답이 유일한 최빈이면 1, 정답과 k개 오답이 공동 최빈이면 대칭에 의해 1/(k+1), 아니면 0."""
    p0, others = probs[0], probs[1:]
    mx = max(others) if others else 0.0
    if p0 > mx + 1e-12:
        return 1.0
    if abs(p0 - mx) <= 1e-12:
        return 1.0 / (1 + sum(1 for x in others if abs(x - mx) <= 1e-12))
    return 0.0


# =============================================================================================
# 4. 열거 기준 (시험용: 식을 쓰지 않고 모든 경우를 센다)
# =============================================================================================


def enumerate_best_of_n_pool(scores, correct, n):
    """모든 n-부분집합을 세어 평균. 최대 점수가 동점이면 그중 정답 비율."""
    M = len(scores)
    tot, cnt = Fraction(0), 0
    for comb_ in combinations(range(M), n):
        top = max(scores[i] for i in comb_)
        tied = [correct[i] for i in comb_ if scores[i] == top]
        tot += Fraction(sum(tied), len(tied))
        cnt += 1
    return float(tot / cnt)


def enumerate_best_of_n_iid(support_scores, probs, correct, n):
    """독립 동분포 표본 n개의 모든 열(길이 n 수열)을 세어 평균(유리수 확률)."""
    K = len(support_scores)
    probs = [Fraction(x).limit_denominator(10 ** 9) for x in probs]
    tot = Fraction(0)
    for seq in product(range(K), repeat=n):
        w = Fraction(1)
        for i in seq:
            w *= probs[i]
        top = max(support_scores[i] for i in seq)
        tied = [correct[i] for i in seq if support_scores[i] == top]
        tot += w * Fraction(sum(tied), len(tied))
    return float(tot)


def enumerate_majority(probs, n):
    """모든 답 수열을 세어 다수결 정답률(동점은 균등)."""
    K = len(probs)
    pf = [Fraction(x).limit_denominator(10 ** 9) for x in probs]
    tot = Fraction(0)
    for seq in product(range(K), repeat=n):
        w = Fraction(1)
        counts = [0] * K
        for i in seq:
            w *= pf[i]
            counts[i] += 1
        mx = max(counts)
        tied = [j for j in range(K) if counts[j] == mx]
        if 0 in tied:
            tot += w * Fraction(1, len(tied))
    return float(tot)


# =============================================================================================
# 데모: 03 §3의 표를 만든다
# =============================================================================================

NS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384]


def curve(fn):
    return {n: round(fn(n), 5) for n in NS}


def main():
    out = {}
    # (a) 정규 점수, 분산 같음: AUC 0.921, 문제 통과율 p = 0.1
    a = dict(p=0.1, mu_c=2.0, sd_c=1.0, mu_w=0.0, sd_w=1.0)
    out["정규 점수, 같은 분산"] = {"AUC": round(binormal_auc(2, 1, 0, 1), 4), "p": 0.1,
                              "정답률": curve(lambda n: best_of_n_binormal(n=n, **a))}
    # (b) 정규 점수, 오답의 퍼짐이 더 큼: AUC 0.952(오히려 더 높다), p = 0.1
    b = dict(p=0.1, mu_c=3.0, sd_c=1.0, mu_w=0.0, sd_w=1.5)
    accs = {n: best_of_n_binormal(n=n, **b) for n in NS}
    out["정규 점수, 오답 sd 1.5"] = {"AUC": round(binormal_auc(3, 1, 0, 1.5), 4), "p": 0.1,
                                 "정답률": {n: round(v, 5) for n, v in accs.items()}}
    # 최적 n (b)
    grid_n = list(range(1, 200)) + list(range(200, 20001, 100))
    vals = [best_of_n_binormal(n=n, **b) for n in grid_n]
    k = int(np.argmax(vals))
    out["정규 점수, 오답 sd 1.5"]["최적 N"] = grid_n[k]
    out["정규 점수, 오답 sd 1.5"]["최적 N의 정답률"] = round(vals[k], 5)
    # 통과율별 최적 N (b)
    out["정규 점수, 오답 sd 1.5"]["통과율별 최적 N"] = {}
    for p in (0.02, 0.1, 0.5, 0.9):
        v = [best_of_n_binormal(p=p, mu_c=3.0, sd_c=1.0, mu_w=0.0, sd_w=1.5, n=n) for n in grid_n]
        kk = int(np.argmax(v))
        out["정규 점수, 오답 sd 1.5"]["통과율별 최적 N"][str(p)] = {"N*": grid_n[kk], "최대": round(v[kk], 4),
                                                         "N=16384": round(best_of_n_binormal(p=p, mu_c=3.0, sd_c=1.0, mu_w=0.0, sd_w=1.5, n=16384), 4)}
    # (c) 이진 검증기: tpr 0.9, fpr 0.05, p = 0.05
    out["이진 검증기"] = {"tpr": 0.9, "fpr": 0.05, "p": 0.05,
                      "정밀도(n→∞ 한계)": round(0.05 * 0.9 / (0.05 * 0.9 + 0.95 * 0.05), 4),
                      "정답률": curve(lambda n: best_of_n_binary(0.05, 0.9, 0.05, n))}
    out["이진 검증기, 통과율별 한계"] = {str(p): round(p * 0.9 / (p * 0.9 + (1 - p) * 0.05), 4) for p in (0.02, 0.05, 0.1, 0.3, 0.5, 0.9)}
    # (d) 다수결
    out["다수결"] = {
        "정답 .30 오답 .25 .25 .20": {n: round(majority_vote_accuracy([.30, .25, .25, .20], n), 5) for n in (1, 3, 5, 9, 17, 33, 65)},
        "정답 .20 오답 .40 .20 .20": {n: round(majority_vote_accuracy([.20, .40, .20, .20], n), 5) for n in (1, 3, 5, 9, 17, 33, 65)},
        "정답 .45 오답 .45 .10": {n: round(majority_vote_accuracy([.45, .45, .10], n), 5) for n in (1, 3, 5, 9, 17, 33, 65)},
    }
    # (e) 집계 예: 곱과 최솟값의 순위가 뒤집히는 풀이 쌍
    A = [0.90] * 3
    B = [0.97] * 12
    out["곱 대 최솟값 순위 뒤집힘"] = {
        "A (3단계 x 0.90)": {"곱": round(prm_score(A), 4), "최솟값": prm_score(A, "min")},
        "B (12단계 x 0.97)": {"곱": round(prm_score(B), 4), "최솟값": prm_score(B, "min")},
    }
    (Path(__file__).parent / "minimal_impl_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
