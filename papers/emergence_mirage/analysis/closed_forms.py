"""닫힌 식과 정확 계산으로 논문 §2·부록 A의 핵심 논증을 검산한다(난수 없음, 수 초, 메모리 수십 MB).

실행: OMP_NUM_THREADS=1 python3 -I closed_forms.py   ->  closed_forms_results.json
(fig_points.json이 있으면 읽어 수식 모형 패널과 대조한다.)
"""
import itertools
import json
import math
import os

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}
LN10 = math.log(10)

# ---------------------------------------------------------------- C1 정확도 곡선은 L=1 곡선의 평행이동
# acc_L(N) = exp(-L (N/c)^alpha) = acc_1(N * L^(1/alpha))  (alpha<0). 이동량(자릿수) = log10(L)/|alpha|
def width_decades(alpha_abs, lo=0.1, hi=0.9):
    """acc=lo 에서 hi 까지 가는 데 필요한 log10 N 폭 (L과 무관)."""
    f = lambda y: math.log(math.log(1 / y)) / alpha_abs / LN10      # log10 N - log10 c
    return f(lo) - f(hi)

C1 = {}
for name, a in [("Kaplan N 지수 0.076", 0.076), ("Chinchilla 파라미터 지수 0.34", 0.34), ("논문 그림 모형 0.5(아래 C2에서 읽음)", 0.5), ("1.0", 1.0)]:
    C1[name] = dict(alpha_abs=a, width_10_90_decades=round(width_decades(a), 2),
                    shift_L5_over_L1_decades=round(math.log10(5) / a, 2), shift_L2_over_L1_decades=round(math.log10(2) / a, 2))
R["C1_width_and_shift"] = C1
R["C1_note"] = "GPT-3 계열 평가 구간은 350M-175B = 2.70 decades. 폭이 이보다 크면 한 곡선에서 시그모이드의 일부만 보인다."
# 폭이 평가 구간(2.70)을 넘지 않으려면 필요한 |alpha|
R["C1_alpha_needed_for_10_90_within_2p7_decades"] = round(width_decades(1.0) / 2.70, 3)

# ---------------------------------------------------------------- C2 논문 그림 3 왼쪽(수식 모형)에서 alpha, c 읽기
fp = os.path.join(HERE, "fig_points.json")
if os.path.exists(fp):
    F = json.load(open(fp))
    acc = {c["L"]: c for c in F["math_acc"]["curves"]}
    ted = {c["L"]: c for c in F["math_ted"]["curves"]}
    x = np.array(acc[1]["log10N"])
    p1 = np.array(acc[1]["y"])
    # -ln p1 = (N/c)^alpha  -> ln(-ln p1) = alpha*(lnN - ln c)
    A = np.polyfit(x * LN10, np.log(-np.log(p1)), 1)
    alpha, lnc = A[0], -A[1] / A[0]
    maxerr_geo = max(abs(np.array(acc[L]["y"]) - p1 ** L).max() for L in acc if L > 1)
    ted_pred = {L: L * (1 - p1) for L in ted}
    maxerr_ted = max(abs(np.array(ted[L]["y"]) - ted_pred[L]).max() for L in ted)
    R["C2_math_panel"] = dict(alpha=round(alpha, 3), c=float(f"{math.exp(lnc):.3g}"), p_single_token=[round(v, 4) for v in p1],
                              max_abs_err_acc_vs_p1_pow_L=round(float(maxerr_geo), 4), max_abs_err_ted_vs_L_times_1_minus_p1=round(float(maxerr_ted), 4),
                              log10N_points=[round(v, 3) for v in x])

# ---------------------------------------------------------------- C3 emergence score (식 1)가 표집 밀도에 얼마나 민감한가
def emergence_score(y):
    y = np.asarray(y, float)
    d2 = np.diff(y) ** 2
    med = np.median(d2)
    sgn = np.sign(np.argmax(y) - np.argmin(y))
    num = sgn * (y.max() - y.min())
    return float(num / math.sqrt(med)) if med > 0 else float("inf")

def p_of_logN(lgN, alpha=0.5, c=2e9):
    return np.exp(-(10 ** lgN / c) ** (-alpha))

pts4 = np.array([8.544, 9.114, 9.826, 11.301])
C3 = {}
for label, grid in [("논문의 4점", pts4), ("균등 8점(8.5-11.3)", np.linspace(8.5, 11.3, 8)), ("균등 40점", np.linspace(8.5, 11.3, 40))]:
    row = {}
    for L in (1, 3, 5):
        a = p_of_logN(grid) ** L
        t = L * (1 - p_of_logN(grid))
        row[f"L={L}"] = dict(acc=round(emergence_score(a), 2), neg_ted=round(emergence_score(-t), 2), n_steps=len(grid) - 1)
    C3[label] = row
R["C3_emergence_score_on_math_model"] = C3
R["C3_note"] = "선형 곡선의 점수는 점 수 - 1이다. 점이 촘촘하면(8점, 40점) 정확도 곡선의 점수가 매끄러운 지표(-TED)보다 높지 않고, 4점일 때만 L=5에서 3배 이상 높다. 즉 모형이 만드는 '급함'의 일부는 점 4개의 성긴 표집에서 온다."

# ---------------------------------------------------------------- C4 편집 거리: 치환만 있는 모형의 정확 기댓값 (V=10, 모든 출력 열거)
def lev(a, b):
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[lb]

V = 10
C4 = {}
for L in (3, 5):
    for tname, target in [("서로 다른 숫자", tuple(range(1, L + 1))), ("모두 같은 숫자", (7,) * L), ("교대 12121", tuple([1, 2] * L)[:L])]:
        outs = list(itertools.product(range(V), repeat=L))
        lv = np.array([lev(o, target) for o in outs])
        ham = np.array([sum(x != y for x, y in zip(o, target)) for o in outs])
        for eps in (0.05, 0.2, 0.5, 0.8):
            w = np.array([(1 - eps) ** (L - h) * (eps / (V - 1)) ** h for h in ham])
            assert abs(w.sum() - 1) < 1e-9
            C4[f"L={L},{tname},eps={eps}"] = dict(E_hamming=round(float((w * ham).sum()), 4), L_eps=round(L * eps, 4),
                                                 E_levenshtein=round(float((w * lv).sum()), 4), ratio_lev_over_L_eps=round(float((w * lv).sum()) / (L * eps), 3),
                                                 P_exact=round(float(w[ham == 0].sum()), 6), P_exact_formula=round((1 - eps) ** L, 6))
R["C4_levenshtein_vs_hamming_exact"] = C4
R["C4_note"] = "치환만 있고 위치별 독립·같은 eps이면 E[해밍] = L*eps가 정확히 성립(부록 A 식 9는 L(1-eps)로 적혀 있어 eps가 '오류 확률'이면 부호 오기). 편집 거리(삽입·삭제 허용)는 항상 해밍 이하이고 eps가 클수록 L*eps보다 작아진다."

# ---------------------------------------------------------------- C5 오류가 예시마다 상관되면(베타 이항) 곡선이 완만해진다: acc_L = E[q^L], q~Beta(a,b)
def acc_beta(mu, kappa, L):
    if math.isinf(kappa):
        return mu ** L
    a, b = mu * kappa, (1 - mu) * kappa
    return float(np.prod([(a + j) / (a + b + j) for j in range(L)]))

def lgN_of_mu(mu, alpha=0.5, c=2e9):
    return math.log10(c) + math.log(-math.log(mu)) / (-alpha) / LN10

C5 = {}
for kappa in (math.inf, 50, 10, 4, 2):
    row = {}
    for L in (5,):
        lo = brentq(lambda m: acc_beta(m, kappa, L) - 0.1, 1e-6, 1 - 1e-9)
        hi = brentq(lambda m: acc_beta(m, kappa, L) - 0.9, 1e-6, 1 - 1e-9)
        row[f"L={L}"] = dict(mu_at_acc10=round(lo, 4), mu_at_acc90=round(hi, 4), log10N_at_acc10=round(lgN_of_mu(lo), 2), log10N_at_acc90=round(lgN_of_mu(hi), 2), width_decades=round(lgN_of_mu(hi) - lgN_of_mu(lo), 2),
                             acc_at_mu_0p5=round(acc_beta(0.5, kappa, L), 4), acc_at_mu_0p3=round(acc_beta(0.3, kappa, L), 4))
    C5["kappa=inf(독립)" if math.isinf(kappa) else f"kappa={kappa}"] = row
R["C5_beta_binomial_heterogeneity"] = C5
R["C5_note"] = "예시별 단일 토큰 정답 확률 q가 Beta(mu*kappa,(1-mu)*kappa)이면 정확 일치율 = E[q^L] = prod_j (a+j)/(a+b+j) >= mu^L (옌센). kappa가 작을수록 낮은 mu에서도 정확도가 0보다 커서 10% 지점이 더 작은 모델 쪽으로 이동하지만, 10-90% 폭은 거의 그대로다(5% 안팎). 독립 가정은 '아래쪽 꼬리가 가장 얇은' 곡선이다."

# ---------------------------------------------------------------- C6 해상도 논증(검정력): 문항 수 n에서 참 정확도 a가 0으로 보일 확률
C6 = {}
for p in (0.3, 0.5, 0.7):
    for L in (3, 5):
        a = p ** L
        row = dict(true_acc=round(a, 5), n_for_95pct_to_see_a_success=int(math.ceil(math.log(0.05) / math.log(1 - a))))
        for n in (100, 500, 1000, 2000, 10000):
            row[f"P_zero_of_{n}"] = float(f"{(1 - a) ** n:.3g}")
        C6[f"p={p},L={L}"] = row
R["C6_resolution_power"] = C6
# 정확 이항 단측 검정: n문항 중 0개 정답일 때 '참 정확도가 a0 이상'을 기각할 수 있는 최소 a0 (p<0.05)
R["C6_upper_bound_when_zero_observed"] = {str(n): float(f"{1 - 0.05 ** (1 / n):.3g}") for n in (50, 100, 200, 1000, 2000, 10000)}
R["C6_note"] = "0개 정답 관찰 시 95% 단측 상한은 1-0.05^(1/n) ≈ 3/n(3의 법칙). 즉 n=100 문항 평가는 참 정확도 3% 이하를 '0'과 구별하지 못한다."

# ---------------------------------------------------------------- C7 다중 비교 산술(§6)
R["C7_multiple_comparisons"] = dict(tasks=220, metrics_per_task=40, families=10, product=220 * 40 * 10,
                                    paper_claim="~10^6", ratio_claim_over_product=round(1e6 / (220 * 40 * 10), 1))

json.dump(R, open(os.path.join(HERE, "closed_forms_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: R[k] for k in ("C1_width_and_shift", "C1_alpha_needed_for_10_90_within_2p7_decades", "C2_math_panel", "C3_emergence_score_on_math_model", "C5_beta_binomial_heterogeneity", "C7_multiple_comparisons")}, indent=1, ensure_ascii=False))
