"""논문 수치와 식의 재계산. 난수 없이 결정적으로 계산하고 recompute_results.json에 저장한다.

  python3 analysis/recompute.py

항목
  A. 그림 3 재계산: CI 길이 대 보정 표본 크기, 본문 "m ~ 200" 예시 점검
  B. 그림 5b의 포함률을 정확 열거로 재계산(몬테카를로 아님)
  C. 보정 표본이 유한할 때의 편향: 정확 평균 대 2차 델타 식
  D. 명제 6.1 유리 구간, 명제 5.2 배분 근사의 손실
  E. 후속 문헌(Chen 외 2026)의 RG 대 PPI 분산 비
  F. 두 시스템 차이의 보정 항, 시스템별 q가 다를 때 공통 q로 보정한 편향
  G. 편향 대 분산: 보정이 원시 통과율보다 제곱오차가 작아지는 보정 표본 크기
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import minimal_impl as m

HERE = Path(__file__).resolve().parent
res: dict = {}
t0 = time.time()

# ---------------------------------------------------------------- A. 그림 3
q0, q1, n_inf = 0.7, 0.9, 10**9
fig3 = {}
for p in (0.3, 0.5, 0.7, 0.9):
    rows = {}
    first_eq = first_ad = None
    for mm in range(100, 10001, 10):
        c_eq = m.ci_adjusted(p, q0, q1, n_inf, mm // 2, mm // 2)
        a0, a1 = m.allocate_algorithm1(mm, p, q0, q1, 0)
        c_ad = m.ci_adjusted(p, q0, q1, n_inf, a0, a1)
        l_eq, l_ad = float(c_eq["hi"] - c_eq["lo"]), float(c_ad["hi"] - c_ad["lo"])
        if first_eq is None and l_eq < 0.1:
            first_eq = mm
        if first_ad is None and l_ad < 0.1:
            first_ad = mm
        if mm in (100, 200, 400, 1000, 10000):
            rows[str(mm)] = {"equal": round(l_eq, 4), "adaptive": round(l_ad, 4), "alloc": [a0, a1]}
    fig3[str(p)] = {"lengths": rows, "first_m_below_0.1_equal": first_eq, "first_m_below_0.1_adaptive": first_ad}
res["A_fig3"] = fig3

# ---------------------------------------------------------------- B. 정확 포함률
thetas = np.round(np.linspace(0, 1, 21), 2)
cov = {}
for (a0_, a1_) in ((0.7, 0.9), (0.7, 0.7), (0.9, 0.7), (0.9, 0.9)):
    for mm in (200, 500):
        c_shift = m.exact_coverage(thetas, a0_, a1_, 1000, mm // 2, mm // 2, shift=True)
        c_noshift = m.exact_coverage(thetas, a0_, a1_, 1000, mm // 2, mm // 2, shift=False)
        key = f"q0={a0_},q1={a1_},n=1000,m={mm}"
        cov[key] = {
            "with_shift": {"min": round(float(c_shift.min()), 4), "max": round(float(c_shift.max()), 4),
                           "mean": round(float(c_shift.mean()), 4)},
            "no_shift": {"min": round(float(c_noshift.min()), 4), "max": round(float(c_noshift.max()), 4),
                         "mean": round(float(c_noshift.mean()), 4)},
        }
        if (a0_, a1_, mm) == (0.7, 0.9, 200):
            cov[key]["theta"] = thetas.tolist()
            cov[key]["with_shift"]["by_theta"] = np.round(c_shift, 4).tolist()
            cov[key]["no_shift"]["by_theta"] = np.round(c_noshift, 4).tolist()
            naive = m.exact_coverage_naive(thetas, a0_, a1_, 1000)
            cov[key]["naive_p_hat_interval_by_theta"] = np.round(naive, 4).tolist()
res["B_exact_coverage"] = cov

# ---------------------------------------------------------------- C. 유한 보정 표본의 편향
bias_rows = []
for (th, qa, qb, n_, ma, mb) in ((0.2, 0.85, 0.85, 40, 30, 30), (0.8, 0.85, 0.85, 40, 30, 30),
                                 (0.3, 0.9, 0.9, 30, 20, 20), (0.3, 0.7, 0.9, 40, 30, 30),
                                 (0.5, 0.7, 0.9, 40, 30, 30)):
    ex = m.exact_moments(th, qa, qb, n_, ma, mb)
    bias_rows.append({
        "theta": th, "q0": qa, "q1": qb, "n": n_, "m0": ma, "m1": mb,
        "exact_bias": round(ex["mean"] - th, 5),
        "second_order_bias": round(m.second_order_bias(th, qa, qb, ma, mb), 5),
        "naive_bias": round(m.naive_bias(th, qa, qb), 5),
        "exact_var": round(ex["var"], 6),
        "delta_var_at_truth": round(m.var_delta(m.judge_mean(th, qa, qb), qa, qb, n_, ma, mb, theta=th), 6),
        "excluded_mass": ex["excluded_mass"],
    })
res["C_finite_calibration_bias"] = bias_rows

# ---------------------------------------------------------------- D. 유리 구간과 배분
regime = {
    "min_symmetric_q": round(m.MIN_SYMMETRIC_Q, 4),
    "symmetric": {str(q): (None if (r := m.favorable_interval_symmetric(q)) is None else [round(r[0], 4), round(r[1], 4)])
                  for q in (0.8, 0.85, 0.86, 0.9, 0.95, 0.99)},
    "asymmetric": {f"{a},{b}": (None if (r := m.favorable_interval(a, b)) is None else [round(r[0], 4), round(r[1], 4)])
                   for a, b in ((0.7, 0.9), (0.9, 0.7), (0.8, 0.95), (0.95, 0.8), (0.95, 0.99))},
}
res["D_regime_prop61"] = regime

alloc = {}
for (a0_, a1_) in ((0.7, 0.9), (0.9, 0.9), (0.95, 0.99)):
    rows = []
    for th in (0.05, 0.1, 0.3, 0.5, 0.7, 0.9):
        mm = 200
        best = m.best_integer_allocation(th, a0_, a1_, mm)
        vb = m.cal_variance(th, a0_, a1_, *best)
        ve = m.cal_variance(th, a0_, a1_, 100, 100)
        pp = m.judge_mean(th, a0_, a1_)
        a = m.allocate_algorithm1(mm, pp, a0_, a1_, 10)
        va = m.cal_variance(th, a0_, a1_, *a)
        rows.append({"theta": th, "best": list(best), "algorithm1": list(a),
                     "var_equal_over_best": round(ve / vb, 3), "var_alg1_over_best": round(va / vb, 3)})
    alloc[f"{a0_},{a1_}"] = rows
res["D_allocation_loss"] = alloc

# ---------------------------------------------------------------- E. Chen 외 2026 대 이 논문
chen = {}
for q in (0.6, 0.7, 0.8, 0.9):
    row = {}
    for g in (10, 1000):
        vr = m.var_rg_random_cal(0.5, q, q, g * 100, 100)
        vp = m.var_ppi_binary(0.5, q, q, g * 100, 100)
        row[f"n/m={g}"] = {"se_ratio_RG_over_PPI": round(float(np.sqrt(vr / vp)), 3)}
    chen[f"q0=q1={q}"] = row
worst = 1e9
for qa in np.linspace(0.55, 1, 19):
    for qb in np.linspace(0.55, 1, 19):
        for th in np.linspace(0.02, 0.98, 25):
            for g in (0.1, 1.0, 10.0, 1000.0):
                worst = min(worst, m.var_rg_random_cal(th, qa, qb, g, 1.0) - m.var_ppi_binary(th, qa, qb, g, 1.0))
chen["min(V_RG - V_PPI) on grid"] = float(worst)
res["E_rg_vs_ppi"] = chen

# ---------------------------------------------------------------- F. 두 시스템 차이
pA, pB, nA, nB, qq0, qq1, mm0, mm1 = 0.52, 0.40, 400, 400, 0.90, 0.85, 40, 40
j = qq0 + qq1 - 1
d = m.diff_estimate_shared(pA, pB, qq0, qq1)
v_sh = m.diff_var_shared(pA, pB, qq0, qq1, nA, nB, mm0, mm1)
v_sep = m.diff_var_separate(pA, qq0, qq1, nA, mm0, mm1, pB, qq0, qq1, nB, mm0, mm1)
v_test_only = (pA * (1 - pA) / nA + pB * (1 - pB) / nB) / j**2
res["F_two_system"] = {
    "inputs": {"pA": pA, "pB": pB, "nA": nA, "nB": nB, "q0": qq0, "q1": qq1, "m0": mm0, "m1": mm1},
    "delta_hat": round(d, 4),
    "se_shared_calibration": round(float(np.sqrt(v_sh)), 4),
    "se_separate_calibration": round(float(np.sqrt(v_sep)), 4),
    "se_test_only": round(float(np.sqrt(v_test_only)), 4),
    "z_shared": round(d / float(np.sqrt(v_sh)), 3),
    "z_raw_difference": round((pA - pB) / float(np.sqrt(pA * (1 - pA) / nA + pB * (1 - pB) / nB)), 3),
    "pooled_q_bias_example": {
        "thetaA=thetaB": 0.5, "qA": [0.9, 0.9], "qB": [0.7, 0.9], "q_pool": [0.8, 0.9],
        "expected_pooled_difference": round(m.pooled_diff_expectation(0.5, (0.9, 0.9), 0.5, (0.7, 0.9), (0.8, 0.9)), 4),
    },
}

# ---------------------------------------------------------------- G. 편향 대 분산: 보정이 제곱오차를 줄이는 m
mse = {}
for q in (0.9, 0.95, 0.99):
    for th in (0.2,):
        rows = {}
        b2 = m.naive_bias(th, q, q) ** 2
        for mm in (20, 50, 100, 200, 400, 1000):
            pt = m.judge_mean(th, q, q)
            var = m.var_delta(pt, q, q, 10**9, mm / 2, mm / 2, theta=th)
            bias = m.second_order_bias(th, q, q, mm / 2, mm / 2)
            rows[str(mm)] = round((var + bias**2) / b2, 3)
        mse[f"q={q},theta={th}"] = {"naive_bias_sq": round(b2, 6), "mse_corrected_over_mse_naive(n->inf)": rows}
res["G_bias_variance_tradeoff"] = mse

res["runtime_sec"] = round(time.time() - t0, 2)
(HERE / "recompute_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps({k: res[k] for k in ("A_fig3",)}, ensure_ascii=False)[:1500])
print("saved", HERE / "recompute_results.json", res["runtime_sec"], "s")
