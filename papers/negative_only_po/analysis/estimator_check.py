"""NOPO(arXiv:2611.17287) 음성 전용 기울기 추정량 검산. 몬테카를로 없이 정확한 열거와 닫힌 식만 쓴다.

모형: 프롬프트 하나, 출력 K개의 표 형태 softmax 정책(로짓 파라미터). 출력 y 마다 검증기 보상 r(y) in {0,1} 과
참 정답 r*(y) in {0,1}. 한쪽 검증(OSV)은 r >= r* (qneg = 1). 점수 s_y = d log pi(y) / d logit = e_y - pi.
그룹 G 개 표본의 결과는 다항분포이고 추정량은 개수 벡터 n 만의 함수이므로, 개수 구성(composition)을 모두 열거해 정확한 평균과 분산을 구한다.

실행: OMP_NUM_THREADS=1 python3 -I analysis/estimator_check.py -> analysis/estimator_check_results.json
"""
import itertools
import json
import math
import os
from fractions import Fraction

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}


# ---------------------------------------------------------------- 공통
def compositions(G, K):
    """합이 G 인 길이 K 의 음이 아닌 정수 벡터를 모두 만든다."""
    if K == 1:
        yield (G,)
        return
    for i in range(G + 1):
        for rest in compositions(G - i, K - 1):
            yield (i,) + rest


def multinom(n, p):
    G = sum(n)
    c = math.factorial(G)
    out = 1.0
    for ni, pi in zip(n, p):
        c //= math.factorial(ni)
    out = float(c)
    for ni, pi in zip(n, p):
        out *= pi ** ni
    return out


def build(q, rho, G):
    """출력 5개: 0 진짜 통과(tp), 1 거짓 통과(fp), 2-4 검증기가 걸러내는 실패. q = 검증기 통과 확률, rho = 통과 중 진짜 비율."""
    pi = np.array([q * rho, q * (1 - rho), (1 - q) * 0.5, (1 - q) * 0.3, (1 - q) * 0.2])
    r = np.array([1, 1, 0, 0, 0])
    rs = np.array([1, 0, 0, 0, 0])
    return pi, r, rs


def estimators(G, lam=0.1):
    """개수 벡터 n, 보상 r 에서 표본 i 의 가중 w_i 를 돌려주는 함수 모음. 갱신 방향 = (1/G) sum_i w_i s_{y_i} (상승 방향)."""
    def wvec(kind, nr, c):
        # nr[y] in {0,1} 는 출력 y 의 r 값. c = 그룹의 통과 수. 반환: r=1 인 표본 가중, r=0 인 표본 가중
        if kind == "pos_only":
            return 1.0, 0.0
        if kind == "neg_only":
            return 0.0, -1.0
        if kind == "mean_baseline":  # Dr.GRPO/RLOO 꼴: A = r - mean(r)
            m = c / G
            return 1 - m, -m
        if kind == "grpo":  # A = (r - mean)/ (std_unbiased + 1e-6)
            m = c / G
            var = (c * (1 - m) ** 2 + (G - c) * m ** 2) / (G - 1)
            sd = math.sqrt(var)
            return (1 - m) / (sd + 1e-6), (-m) / (sd + 1e-6)
        if kind == "nopo_linear":  # beta -> 0 : NPO 가중 2*sigmoid(0)=1, omega = c/G (식 10, gamma=1), 음성 표본만
            return 0.0, -(c / G)
        if kind == "w_reinforce":  # 양성 lambda, 음성 -1
            return lam, -1.0
        raise ValueError(kind)
    return wvec


KINDS = ["pos_only", "neg_only", "mean_baseline", "grpo", "nopo_linear", "w_reinforce"]


def moments(pi, r, G, kind):
    """정확한 E[g], tr Var[g], 그리고 E[ghat] (K 벡터)."""
    K = len(pi)
    S = np.eye(K) - pi[None, :]  # S[y] = e_y - pi
    wf = estimators(G)
    E = np.zeros(K)
    E2 = 0.0
    for n in compositions(G, K):
        pm = multinom(n, pi)
        if pm == 0:
            continue
        c = int(sum(n[y] for y in range(K) if r[y] == 1))
        w1, w0 = wf(kind, None, c)
        g = np.zeros(K)
        for y in range(K):
            if n[y]:
                g += n[y] * (w1 if r[y] == 1 else w0) * S[y]
        g /= G
        E += pm * g
        E2 += pm * float(g @ g)
    trvar = E2 - float(E @ E)
    return E, trvar


# ---------------------------------------------------------------- 1. 정확한 항등식(유리수, G=4)
def exact_identities():
    G = 4
    K = 5
    pi = [Fraction(3, 20), Fraction(1, 10), Fraction(1, 4), Fraction(3, 10), Fraction(1, 5)]
    r = [1, 1, 0, 0, 0]
    rs = [1, 0, 0, 0, 0]
    q = sum(p for p, ri in zip(pi, r) if ri)
    a = sum(p for p, ri in zip(pi, rs) if ri)
    S = [[(1 if j == y else 0) - pi[j] for j in range(K)] for y in range(K)]

    def mult(n):
        c = math.factorial(G)
        for ni in n:
            c //= math.factorial(ni)
        v = Fraction(c)
        for ni, p in zip(n, pi):
            v *= p ** ni
        return v

    def expect(w):  # w(c) -> (w1, w0)
        E = [Fraction(0)] * K
        for n in compositions(G, K):
            pm = mult(n)
            c = sum(n[y] for y in range(K) if r[y])
            w1, w0 = w(c)
            for y in range(K):
                for j in range(K):
                    E[j] += pm * Fraction(n[y], G) * (w1 if r[y] else w0) * S[y][j]
        return E

    gV = [pi[j] * (r[j] - q) for j in range(K)]        # J_V = Pr(r=1) 의 기울기
    gT = [pi[j] * (rs[j] - a) for j in range(K)]       # J* = Pr(r*=1) 의 기울기
    E_pos = expect(lambda c: (Fraction(1), Fraction(0)))
    E_neg = expect(lambda c: (Fraction(0), Fraction(-1)))
    E_nopo = expect(lambda c: (Fraction(0), -Fraction(c, G)))
    E_base = expect(lambda c: (1 - Fraction(c, G), -Fraction(c, G)))
    Gf = Fraction(G)
    res = {
        "G": G, "pi": [str(x) for x in pi], "q": str(q), "a": str(a),
        "E_pos_equals_gV": E_pos == gV,
        "E_neg_equals_gV": E_neg == gV,
        "E_nopo_equals_((G-1)/G)*q*gV": E_nopo == [((Gf - 1) / Gf) * q * x for x in gV],
        "E_mean_baseline_equals_((G-1)/G)*gV": E_base == [((Gf - 1) / Gf) * x for x in gV],
        "gV": [str(x) for x in gV], "g_true": [str(x) for x in gT],
        "fp_component_of_E_nopo_positive": bool(E_nopo[1] > 0),
        "fp_component_of_gV": str(gV[1]),
        "tp_component_of_gV": str(gV[0]),
    }
    return res


OUT["A_exact_identities_rational_G4"] = exact_identities()

# ---------------------------------------------------------------- 2. 기호 검산(sympy)
q, G_, a, f = sp.symbols("q G a f", positive=True)
c_other = sp.symbols("c")
# E[omega | r_1 = 0] where omega = c/G, c = sum r_j, r_1=0, other G-1 ~ Bin(G-1, q): E c = (G-1) q
OUT["B_symbolic"] = {
    "E_omega_given_neg": str(sp.simplify((G_ - 1) * q / G_)),
    "NOPO_expected_scalar_times_gV": "((G-1)/G) * q * grad Pr(r=1)",
    "NOPO_equals_gradient_of": "((G-1)/(2G)) * Pr(r=1)^2 (q 를 상수로 보지 않고 미분하면 q*grad q = grad(q^2/2))",
    "mean_baseline_scalar": str(sp.simplify((G_ - 1) / G_)),
}
# 정의 항등식: qneg=1 이면 P(r=0)=rneg*(1-a), P(r=1)=1-rneg(1-a)=a+f, f=(1-rneg)(1-a), qpos=f/(a+f)
rneg_s = sp.symbols("rneg", positive=True)
fexpr = (1 - rneg_s) * (1 - a)
qpos_expr = sp.simplify(fexpr / (a + fexpr))
OUT["B_symbolic"]["qpos_given_a_rneg"] = str(qpos_expr)
OUT["B_symbolic"]["qpos_given_a_rneg_expanded"] = str(sp.simplify(sp.expand(qpos_expr)))
# 올림 정리: d a / d eta (논리 파라미터에서 J_V 상승 방향의 1차 변화) = <g*, gV> = sum pi^2 (r*-a)(r-q)
tp, fp, fl = sp.symbols("tp fp fl", positive=True)
pis = [tp, fp, fl]
rr = [1, 1, 0]
rrs = [1, 0, 0]
qq = tp + fp
aa = tp
inner = sum(p ** 2 * (rs_ - aa) * (r_ - qq) for p, rs_, r_ in zip(pis, rrs, rr))
OUT["B_symbolic"]["d_a_along_gV_symbolic"] = str(sp.factor(sp.simplify(inner.subs(fl, 1 - tp - fp))))
ex_neg = inner.subs({tp: sp.Rational(1, 100), fp: sp.Rational(6, 10), fl: sp.Rational(39, 100)})
ex_pos = inner.subs({tp: sp.Rational(30, 100), fp: sp.Rational(10, 100), fl: sp.Rational(60, 100)})
OUT["B_symbolic"]["example_fp_dominant_tp0.01_fp0.60"] = {"d_a": str(ex_neg), "float": float(ex_neg), "sign": "negative" if ex_neg < 0 else "nonneg"}
OUT["B_symbolic"]["example_tp_dominant_tp0.30_fp0.10"] = {"d_a": str(ex_pos), "float": float(ex_pos)}

# ---------------------------------------------------------------- 3. 프롬프트당 스칼라 s(q) (정확, 이항)
def scalar(G, q, kind):
    """E[w | r_i=1] - E[w | r_i=0] 로 기대 갱신 = s * gV. (r 만 보는 추정량이면 정확히 이 꼴)"""
    wf = estimators(G)
    tot = {}
    for ri in (1, 0):
        e = 0.0
        for k in range(G):  # 나머지 G-1 중 통과 수 k
            pm = math.comb(G - 1, k) * q ** k * (1 - q) ** (G - 1 - k)
            c = k + ri
            w1, w0 = wf(kind, None, c)
            e += pm * (w1 if ri == 1 else w0)
        tot[ri] = e
    return tot[1] - tot[0]


G = 16
qs = [0.02, 0.05, 0.0625, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95]
sc = {}
for kind in ["grpo", "mean_baseline", "nopo_linear", "w_reinforce", "pos_only", "neg_only"]:
    sc[kind] = [round(scalar(G, qv, kind), 4) for qv in qs]
OUT["C_scalar_vs_q_G16"] = {"q": qs, **sc,
                            "ratio_grpo_over_nopo": [round(scalar(G, qv, "grpo") / scalar(G, qv, "nopo_linear"), 2) for qv in qs],
                            "note": "기대 갱신 = s(q) * grad Pr(r=1). NOPO 의 s 는 (G-1)q/G, GRPO 는 표본 표준편차로 나눔"}
# 닫힌 식과의 일치
OUT["C_scalar_vs_q_G16"]["nopo_closed_form_max_abs_err"] = max(abs(scalar(G, qv, "nopo_linear") - (G - 1) * qv / G) for qv in qs)
OUT["C_scalar_vs_q_G16"]["mean_baseline_closed_form_max_abs_err"] = max(abs(scalar(G, qv, "mean_baseline") - (G - 1) / G) for qv in qs)

# ---------------------------------------------------------------- 4. 정확한 분산과 신호 대 잡음(G=16)
rows = []
for qv in [0.0625, 0.125, 0.25, 0.5, 0.75]:
    for rho in [0.8, 0.5, 0.2]:
        pi, r, rs = build(qv, rho, G)
        aval = float(pi @ rs)
        gT = pi * (rs - aval)
        entry = {"q": qv, "precision_of_pass": rho, "a": round(aval, 4)}
        for kind in KINDS:
            E, tv = moments(pi, r, G, kind)
            nE = float(E @ E)
            entry[kind] = {"E_norm": round(math.sqrt(nE), 6), "trVar": round(tv, 6),
                           "SNR": round(nE / tv, 4) if tv > 0 else None,
                           "cos_with_true_grad": round(float(E @ gT / (math.sqrt(nE) * np.linalg.norm(gT) + 1e-300)), 4) if nE > 0 else None}
        rows.append(entry)
OUT["D_moments_G16"] = rows
# 요약: neg_only 와 pos_only 의 기대는 같다(정확), 분산 비
summ = []
for e in rows:
    summ.append({"q": e["q"], "rho": e["precision_of_pass"],
                 "E_equal": abs(e["pos_only"]["E_norm"] - e["neg_only"]["E_norm"]) < 1e-9,
                 "trVar_neg_over_pos": round(e["neg_only"]["trVar"] / e["pos_only"]["trVar"], 3),
                 "SNR_nopo_over_neg": round(e["nopo_linear"]["SNR"] / e["neg_only"]["SNR"], 3),
                 "SNR_nopo_over_grpo": round(e["nopo_linear"]["SNR"] / e["grpo"]["SNR"], 3),
                 "SNR_nopo_over_meanbase": round(e["nopo_linear"]["SNR"] / e["mean_baseline"]["SNR"], 3)})
OUT["D_summary"] = summ

# ---------------------------------------------------------------- 5. 거짓 통과 정렬: 일차 변화 a 의 부호 격자
grid = []
for tpv in np.linspace(0.01, 0.6, 12):
    for fpv in np.linspace(0.01, 0.8, 12):
        if tpv + fpv >= 0.99:
            continue
        flv = 1 - tpv - fpv
        pis_ = np.array([tpv, fpv, flv])
        val = float(np.sum(pis_ ** 2 * (np.array(rrs) - tpv) * (np.array(rr) - tpv - fpv)))
        grid.append((float(tpv), float(fpv), val))
neg = [g for g in grid if g[2] < 0]
OUT["E_first_order_da_sign"] = {"cells": len(grid), "negative_cells": len(neg),
                                "all_negative_have_fp_over_tp": all(g[1] > g[0] for g in neg),
                                "min_fp_over_tp_among_negative": round(min(g[1] / g[0] for g in neg), 2) if neg else None,
                                "note": "표 형태 softmax 로짓 공간에서 Pr(r=1) 상승 방향이 Pr(r*=1) 을 1차로 내리는 격자 칸"}

# ---------------------------------------------------------------- 6. NPO 가중 2*sigmoid(beta*Delta) 의 효과(1단계 이후)
# Delta = log pi - log pi_ref. 첫 단계는 Delta=0 이라 가중 1. 이후 음성 출력만 Delta<0 이 되어 가중이 줄어든다.
beta = 0.1
OUT["F_npo_weight"] = {"beta": beta, "weight_at_delta": {str(d): round(2 / (1 + math.exp(-beta * d)), 4) for d in [-50, -20, -10, -5, 0, 5, 10, 20]},
                       "delta_for_half_weight": round(-math.log(3) / beta, 2),
                       "note": "가중 2σ(βΔ): Δ=-11 에서 0.5. 로그 확률이 기준보다 11 nat 낮아져야 절반"}

json.dump(OUT, open(os.path.join(HERE, "estimator_check_results.json"), "w"), ensure_ascii=False, indent=1, default=float)
print("ok")
