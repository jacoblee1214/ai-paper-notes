"""Dead Salmons (arXiv:2512.18792) 결정적 검산. 모델 실행, 합성 몬테카를로, 네트워크 없음.

  S1  식 (2) 몬테카를로 p값의 해상도와 정확한 크기(순위 전수 계산)
  S2  다중 비교와 널 추출 수 B의 하한 (Bonferroni, Holm, BH)
  S3  그림 1의 상관 임계값(n = 300)과 보정 없는 거짓 양성 기댓값, 그림 1(A) 셀 수(래스터 판독)
  S4  부록 B 두 경로 예시의 전수 계산 (sympy): 명제 B.1–B.3, 식별 가능한 질의 집합, 단조성
  S5  "무작위 직교 회전" 널이 회전 등변 추정량에서 비어 있음을 고정 배열로 확인
  S6  통제 입력 N개에서 위양성 0건일 때의 Clopper-Pearson 일방 95% 상한 (몬테카를로 해상도와 같은 구조)

실행: python3 -I analysis/recompute.py     (수 초, 메모리 수십 MB)
"""
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp
from scipy import stats

OUT = Path(__file__).resolve().parent / "recompute_results.json"
res = {}

# ---------------------------------------------------------------- S1
ALPHA = 0.05
s1 = []
for B in [9, 19, 20, 49, 99, 100, 199, 999]:
    n = B + 1
    min_p = 1 / n
    # 교환 가능하고 동률 없음: T_obs의 순위(큰 쪽부터) r는 {1..B+1}에서 균등, p = r/(B+1).
    ranks = range(1, n + 1)
    size = Fraction(sum(1 for r in ranks if Fraction(r, n) <= Fraction(5, 100)), n)
    s1.append({"B": B, "min_p": round(min_p, 5), "exact_size_alpha05": float(size),
               "size_formula_floor": math.floor(ALPHA * n) / n, "can_reject_at_alpha05": min_p <= ALPHA})
res["S1_mc_p_resolution"] = s1
# 동률: 널 통계가 관측 통계와 모두 같으면 (T_null >= T_obs 가 항상 참) p = 1
res["S1_all_ties_p"] = (1 + 100) / (100 + 1)

# ---------------------------------------------------------------- S2
s2 = []
for m in [1, 3, 5, 12, 13, 24, 100]:
    b_bonf = math.ceil(m / ALPHA) - 1          # 1/(B+1) <= alpha/m
    s2.append({"m_tests": m, "B_needed_bonferroni_or_holm": b_bonf,
               "min_adjusted_p_B20": min(1.0, m / 21), "min_adjusted_p_B100": min(1.0, m / 101),
               "bonf_threshold": ALPHA / m})
res["S2_multiplicity"] = s2
res["S2_max_tests_bonferroni"] = {"B20": math.floor(ALPHA * 21), "B100": math.floor(ALPHA * 101),
                                   "B999": math.floor(ALPHA * 1000)}
# BH: 모든 m개 층의 p가 최소값 1/(B+1)이면 p_(m) <= alpha 가 필요 -> B >= 19
res["S2_BH_all_minimal_p_rejects_all_if_B_ge"] = math.ceil(1 / ALPHA) - 1

# ---------------------------------------------------------------- S3
n_obs, df = 300, 298
def r_crit(a):
    t = stats.t.ppf(1 - a / 2, df)
    return t / math.sqrt(df + t * t)
s3 = {"n": n_obs, "r_crit_alpha05": round(r_crit(0.05), 4)}
s3["by_cells"] = [{"m_cells": m, "expected_false_positives_uncorrected": 0.05 * m,
                   "r_crit_bonferroni": round(r_crit(0.05 / m), 4),
                   "P_at_least_one_FP_if_independent": round(1 - 0.95 ** m, 4)} for m in [10, 50, 100, 200, 300]]
res["S3_fig1_correlation"] = s3
# 그림 1(A)에서 센 셀 수(analysis/digitize_fig1.py, 래스터 판독): 12 x 20 = 240 셀 중 칠해진 수
cells_path = Path(__file__).resolve().parent / "fig1_cells.json"
if cells_path.exists():
    fc = json.loads(cells_path.read_text(encoding="utf-8"))
    m_, k_ = fc["total_cells"], fc["colored_cells"]
    res["S3b_fig1_cell_count"] = {
        "cells": m_, "colored": k_, "fraction": round(k_ / m_, 4), "expected_under_null_independent": 0.05 * m_,
        "binom_tail_P_X_ge_k_independent": float(stats.binom.sf(k_ - 1, m_, 0.05)),
        "r_crit_bonferroni_m240": round(r_crit(0.05 / m_), 4), "r_crit_uncorrected": round(r_crit(0.05), 4),
        "note": "셀(층, 성분)은 독립이 아니므로 꼬리 확률은 참고용. 색 눈금이 없어 |r| 판독 불가"}

# ---------------------------------------------------------------- S4
p = sp.symbols("p", positive=True)
# 모델: X in {0,1}, A=B=X, Y=A or B. 회로 e: e 밖 노드는 0으로 절제. 질의: 관측 q0, do(A=a), do(B=b).
def model(x, do):
    a = do.get("A", x); b = do.get("B", x)
    return int(a or b)
def surrogate(e, x, do):
    a = do.get("A", x) if "A" in e else 0
    b = do.get("B", x) if "B" in e else 0
    return int(a or b)
circuits = {"{}": frozenset(), "{A}": frozenset("A"), "{B}": frozenset("B"), "{A,B}": frozenset("AB")}
queries = {"q0": {}, "qA0": {"A": 0}, "qA1": {"A": 1}, "qB0": {"B": 0}, "qB1": {"B": 1}}
prob = {0: 1 - p, 1: p}
loss = {}
for cn, e in circuits.items():
    for qn, do in queries.items():
        loss[(cn, qn)] = sp.simplify(sum(prob[x] * abs(model(x, do) - surrogate(e, x, do)) for x in (0, 1)))
res["S4_loss_table"] = {cn: {qn: str(loss[(cn, qn)]) for qn in queries} for cn in circuits}

def Z(qset):
    """실현 가능한 경우의 정확한 최소화자 집합: 모든 질의에서 손실 0 (p in (0,1))."""
    return sorted(cn for cn in circuits if all(loss[(cn, qn)] == 0 for qn in qset))
res["S4_B1_Z_mu0"] = Z(["q0"])                                    # 기대: {A},{B},{A,B}
res["S4_B1_L_empty_mu0"] = str(loss[("{}", "q0")])               # 기대: p
res["S4_B3_Z_mu1_all5"] = Z(list(queries))                       # 기대: {A,B}
# 명제 B.3의 하한: L({A}) >= mu1(qB1)(1-p), L({B}) >= mu1(qA1)(1-p); 균등 mu1 (질의 5개 각 1/5)
w = sp.Rational(1, 5)
L_A = sum(w * loss[("{A}", q)] for q in queries); L_B = sum(w * loss[("{B}", q)] for q in queries)
res["S4_B3_L_A_uniform_mu1"] = str(sp.simplify(L_A))
res["S4_B3_L_B_uniform_mu1"] = str(sp.simplify(L_B))
res["S4_B3_L_AB_uniform_mu1"] = str(sp.simplify(sum(w * loss[("{A,B}", q)] for q in queries)))
res["S4_B3_bound_holds_exact"] = {
    "A_ge_w_qB1_(1-p)": bool(sp.simplify(sum(w * loss[("{A}", q)] for q in queries) - w * (1 - p)).is_nonnegative),
    "B_ge_w_qA1_(1-p)": bool(sp.simplify(sum(w * loss[("{B}", q)] for q in queries) - w * (1 - p)).is_nonnegative)}
res["S4_B3_loss_A_on_qB1"] = str(loss[("{A}", "qB1")])
res["S4_B3_loss_A_on_qA0_extra_term"] = str(loss[("{A}", "qA0")])  # 논문 하한에 없는 추가 항: p

# 질의 부분집합 31개 중 어떤 것이 식별 가능한가(유일 최소화자 {A,B}), 단조성(질의 추가 -> Z 축소)
names = list(queries)
ident, zs = [], {}
for k in range(1, 6):
    for sub in itertools.combinations(names, k):
        z = Z(sub); zs[sub] = set(z)
        if z == ["{A,B}"]:
            ident.append(list(sub))
res["S4_identifying_query_sets_count"] = len(ident)
minimal = [s for s in ident if not any(set(t) < set(s) for t in ident)]
res["S4_minimal_identifying_sets"] = minimal
mono = all(zs[big] <= zs[small] for small in zs for big in zs if set(small) <= set(big))
res["S4_monotone_Z_in_queries"] = bool(mono)
res["S4_q0_alone_identifying"] = ["q0"] in ident
res["S4_no_single_query_identifies"] = not any(len(s) == 1 for s in ident)

# ---------------------------------------------------------------- S5
n, d = 40, 5
i = np.arange(n)[:, None]; j = np.arange(d)[None, :]
X = np.sin(0.7 * (i + 1) * (j + 1) / 3.0) + 0.3 * np.cos(1.3 * (i + 2) * (j + 2) / 5.0)
y = (np.sin(0.9 * i[:, 0] + 0.2) > 0.1).astype(float)
Xc = X - X.mean(0)
v = np.array([1.0, -2.0, 0.5, 3.0, -1.0]); v /= np.linalg.norm(v)
Q = np.eye(d) - 2 * np.outer(v, v)                      # 고정 하우스홀더 반사(직교)
assert np.allclose(Q @ Q.T, np.eye(d))
def ridge_pred(Xm, lam=1.0):
    w = np.linalg.solve(Xm.T @ Xm + lam * np.eye(Xm.shape[1]), Xm.T @ (y - y.mean()))
    return Xm @ w
pred0, pred1 = ridge_pred(Xc), ridge_pred(Xc @ Q)
def r2(pr): return 1 - np.sum((y - y.mean() - pr) ** 2) / np.sum((y - y.mean()) ** 2)
# 좌표별(뉴런별) 최대 |상관|은 기저에 의존한다
def max_coord_corr(Xm): return float(max(abs(np.corrcoef(Xm[:, k], y)[0, 1]) for k in range(Xm.shape[1])))
# 첫 주성분과 라벨의 |상관|은 회전에 불변
def pc1_corr(Xm):
    u, s, vt = np.linalg.svd(Xm, full_matrices=False)
    return float(abs(np.corrcoef(Xm @ vt[0], y)[0, 1]))
res["S5_rotation"] = {
    "ridge_pred_max_abs_diff": float(np.max(np.abs(pred0 - pred1))),
    "ridge_R2_original": float(r2(pred0)), "ridge_R2_rotated": float(r2(pred1)),
    "max_coordinate_corr_original": max_coord_corr(Xc), "max_coordinate_corr_rotated": max_coord_corr(Xc @ Q),
    "pc1_abs_corr_original": pc1_corr(Xc), "pc1_abs_corr_rotated": pc1_corr(Xc @ Q),
    "p_hat_if_T_null_equals_T_obs_B100": (1 + 100) / 101,
}

# ---------------------------------------------------------------- S6
res["S6_zero_hit_upper95"] = {str(N): round(1 - 0.05 ** (1 / N), 4) for N in [10, 17, 30, 50, 100, 250]}

OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("wrote", OUT)
for k in ["S1_mc_p_resolution", "S2_max_tests_bonferroni", "S3_fig1_correlation", "S4_B1_Z_mu0", "S4_B3_Z_mu1_all5",
          "S4_minimal_identifying_sets", "S4_monotone_Z_in_queries", "S5_rotation", "S6_zero_hit_upper95"]:
    print(k, json.dumps(res[k], ensure_ascii=False, default=str)[:600])
