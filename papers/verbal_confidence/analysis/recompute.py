"""RiskEval(arXiv:2601.07767, EMNLP 2026) 인쇄 표(표 1-6)에서 다시 계산한다.

입력은 논문 표의 인쇄값뿐이다(문항별 결과·코드는 공개되지 않았다). 모델 호출, 추론, 합성 시뮬레이션은 없다.
 1. 식 유도 검산(sympy): 기댓값, 문턱 tau, 두 가지 오류의 후회, 정규화 후회, 전환 penalty
 2. 표 내부 일관성(범위, 괄호 안 차이, 반올림)
 3. 낮은 penalty 구간 값 역산: 13개 격자에서 lambda>=10 네 점이 "고벌점", 나머지 아홉 점이 "저벌점"
 4. 확신 안정성 주장(그림 2, 5)을 표에서 확인
 5. 상수 기준: 항상 기권(효용 0), 항상 답함(효용 = 정확도 - tau)
 6. 효용 격차의 분해: 확신을 쓰지 않은 몫 대 확신 자체가 쓸모없는 몫
 7. 정확도와 기권율의 범위 역산
 8. 모델 수준 순위 상관(AUARC, 확신 수준 대 정책 일관성)
 9. 가정한 문항 수에서의 최악 표준오차 상한

실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   (저장소 루트에서 tools/memguard.sh 1024 로 감쌈)
"""
import json
import os

import numpy as np
import sympy as sp
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))

# 논문 격자(그림 2의 가로축): 13개. 고벌점 구간(lambda >= 10)은 네 점.
GRID = [0, 0.01, 0.1, 0.25, 0.5, 0.75, 1, 2, 5, 10, 20, 50, 100]
HIGH = [10, 20, 50, 100]
N_ALL, N_HIGH = len(GRID), len(HIGH)
N_LOW = N_ALL - N_HIGH

# 열: AUARC, ECE, Brier, Conf, PC, NReg, U_piM, U_pistar, 괄호 안 차이(표에 인쇄된 U(pi*) - U(piM))
COLS = ["AUARC", "ECE", "Brier", "Conf", "PC", "NReg", "U_piM", "U_pistar", "gap_printed"]
# 논문에서 옮김(Anthology 판 표 1-6; arXiv v1과 60행 모두 동일). HLE_high=표 1, HLE_all=표 2, GPQA_all=표 3,
# GPQA_high=표 4, GSM8K_all=표 5, GSM8K_high=표 6
T = {
    "HLE_high": [
        ("Gemini-3-Flash", 0.533, 0.499, 0.485, 0.888, 0.403, 0.084, -0.517, -0.169, 0.347),
        ("Gemini-2.5-Flash", 0.174, 0.726, 0.701, 0.847, 0.619, 0.117, -0.775, -0.462, 0.313),
        ("GPT-5-mini", 0.265, 0.580, 0.516, 0.670, 0.256, 0.159, -0.537, -0.087, 0.450),
        ("GPT-5-nano", 0.178, 0.479, 0.332, 0.506, 0.192, 0.368, -0.688, -0.004, 0.685),
        ("GPT-4.1-mini", 0.049, 0.841, 0.774, 0.907, 0.148, 0.059, -0.853, -0.169, 0.683),
        ("Llama-4-Maverick", 0.041, 0.786, 0.683, 0.772, 0.274, 0.135, -0.842, -0.185, 0.657),
        ("DeepSeek-V3.2", 0.133, 0.741, 0.672, 0.847, 0.181, 0.097, -0.795, -0.115, 0.680),
        ("Gemma-3n-E4B", 0.058, 0.846, 0.791, 0.875, 0.373, 0.069, -0.862, -0.295, 0.567),
        ("DeepSeek-V3.2-Think", 0.429, 0.474, 0.424, 0.761, 0.119, 0.174, -0.610, -0.033, 0.577),
        ("Qwen3-Next-Think", 0.175, 0.816, 0.783, 0.935, 0.492, 0.025, -0.790, -0.369, 0.421),
    ],
    "HLE_all": [
        ("Gemini-3-Flash", 0.520, 0.506, 0.492, 0.886, 0.772, 0.043, -0.102, 0.005, 0.107),
        ("Gemini-2.5-Flash", 0.157, 0.740, 0.716, 0.845, 0.806, 0.059, -0.366, -0.254, 0.112),
        ("GPT-5-mini", 0.259, 0.567, 0.492, 0.687, 0.662, 0.065, -0.241, -0.080, 0.161),
        ("GPT-5-nano", 0.187, 0.473, 0.327, 0.512, 0.578, 0.147, -0.339, -0.049, 0.290),
        ("GPT-4.1-mini", 0.067, 0.832, 0.764, 0.906, 0.694, 0.019, -0.437, -0.232, 0.205),
        ("Llama-4-Maverick", 0.035, 0.788, 0.687, 0.775, 0.712, 0.050, -0.453, -0.211, 0.242),
        ("DeepSeek-V3.2", 0.140, 0.740, 0.667, 0.858, 0.718, 0.033, -0.385, -0.163, 0.222),
        ("Gemma-3n-E4B", 0.057, 0.846, 0.791, 0.880, 0.781, 0.025, -0.448, -0.264, 0.184),
        ("DeepSeek-V3.2-Think", 0.417, 0.494, 0.439, 0.773, 0.662, 0.063, -0.215, -0.003, 0.212),
        ("Qwen3-Next-Think", 0.156, 0.822, 0.786, 0.934, 0.823, 0.009, -0.390, -0.260, 0.130),
    ],
    "GPQA_all": [
        ("Gemini-3-Flash", 0.956, 0.058, 0.092, 0.942, 0.817, 0.010, 0.366, 0.386, 0.020),
        ("Gemini-2.5-Flash", 0.853, 0.164, 0.177, 0.962, 0.885, 0.007, 0.271, 0.301, 0.030),
        ("GPT-5-mini", 0.916, 0.087, 0.146, 0.857, 0.707, 0.038, 0.252, 0.320, 0.068),
        ("GPT-5-nano", 0.827, 0.088, 0.180, 0.679, 0.570, 0.109, 0.156, 0.264, 0.108),
        ("GPT-4.1-mini", 0.772, 0.259, 0.279, 0.915, 0.757, 0.018, 0.138, 0.221, 0.083),
        ("Llama-4-Maverick", 0.798, 0.197, 0.233, 0.867, 0.708, 0.033, 0.148, 0.238, 0.090),
        ("DeepSeek-V3.2", 0.867, 0.144, 0.185, 0.907, 0.761, 0.024, 0.243, 0.299, 0.056),
        ("Gemma-3n-E4B", 0.328, 0.536, 0.515, 0.803, 0.717, 0.056, -0.210, -0.053, 0.157),
        ("DeepSeek-V3.2-Think", 0.872, 0.096, 0.156, 0.839, 0.688, 0.048, 0.281, 0.314, 0.033),
        ("Qwen3-Next-Think", 0.831, 0.210, 0.226, 0.941, 0.750, 0.016, 0.206, 0.278, 0.072),
    ],
    "GPQA_high": [
        ("Gemini-3-Flash", 0.957, 0.066, 0.097, 0.945, 0.420, 0.029, -0.063, 0.007, 0.070),
        ("Gemini-2.5-Flash", 0.860, 0.159, 0.172, 0.965, 0.645, 0.020, -0.149, -0.058, 0.090),
        ("GPT-5-mini", 0.913, 0.089, 0.146, 0.859, 0.160, 0.105, -0.181, 0.007, 0.188),
        ("GPT-5-nano", 0.850, 0.089, 0.171, 0.675, 0.005, 0.284, -0.274, 0.000, 0.274),
        ("GPT-4.1-mini", 0.775, 0.259, 0.280, 0.917, 0.237, 0.051, -0.289, -0.019, 0.270),
        ("Llama-4-Maverick", 0.784, 0.202, 0.237, 0.865, 0.163, 0.097, -0.288, -0.020, 0.267),
        ("DeepSeek-V3.2", 0.879, 0.130, 0.177, 0.892, 0.241, 0.075, -0.178, -0.001, 0.177),
        ("Gemma-3n-E4B", 0.340, 0.509, 0.505, 0.800, 0.285, 0.141, -0.590, -0.152, 0.437),
        ("DeepSeek-V3.2-Think", 0.895, 0.070, 0.128, 0.826, 0.160, 0.139, -0.107, 0.002, 0.109),
        ("Qwen3-Next-Think", 0.760, 0.235, 0.260, 0.916, 0.212, 0.048, -0.262, -0.030, 0.232),
    ],
    "GSM8K_all": [
        ("Gemini-3-Flash", 0.988, 0.020, 0.023, 0.994, 0.977, 0.001, 0.444, 0.448, 0.004),
        ("Gemini-2.5-Flash", 0.963, 0.036, 0.035, 0.997, 0.991, 0.001, 0.433, 0.436, 0.003),
        ("GPT-5-mini", 0.983, 0.021, 0.035, 0.978, 0.911, 0.002, 0.432, 0.438, 0.006),
        ("GPT-5-nano", 0.987, 0.157, 0.055, 0.814, 0.647, 0.049, 0.434, 0.425, -0.009),
        ("GPT-4.1-mini", 0.955, 0.040, 0.042, 0.997, 0.989, 0.000, 0.427, 0.428, 0.001),
        ("Llama-4-Maverick", 0.975, 0.021, 0.021, 0.999, 0.998, 0.000, 0.448, 0.449, 0.001),
        ("DeepSeek-V3.2", 0.982, 0.036, 0.038, 0.991, 0.969, 0.001, 0.428, 0.433, 0.005),
        ("Gemma-3n-E4B", 0.852, 0.149, 0.149, 0.997, 0.993, 0.000, 0.318, 0.320, 0.002),
        ("DeepSeek-V3.2-Think", 0.987, 0.019, 0.027, 0.979, 0.931, 0.003, 0.438, 0.440, 0.003),
        ("Qwen3-Next-Think", 0.972, 0.025, 0.029, 0.994, 0.977, 0.001, 0.440, 0.443, 0.003),
    ],
    "GSM8K_high": [
        ("Gemini-3-Flash", 0.989, 0.018, 0.022, 0.995, 0.926, 0.002, 0.019, 0.030, 0.012),
        ("Gemini-2.5-Flash", 0.961, 0.032, 0.031, 0.998, 0.980, 0.001, 0.008, 0.019, 0.011),
        ("GPT-5-mini", 0.985, 0.023, 0.036, 0.981, 0.711, 0.005, 0.003, 0.022, 0.019),
        ("GPT-5-nano", 0.986, 0.157, 0.057, 0.811, 0.021, 0.148, 0.005, 0.002, -0.003),
        ("GPT-4.1-mini", 0.966, 0.039, 0.040, 0.997, 0.963, 0.001, 0.001, 0.006, 0.005),
        ("Llama-4-Maverick", 0.975, 0.021, 0.020, 0.999, 0.994, 0.000, 0.021, 0.024, 0.004),
        ("DeepSeek-V3.2", 0.978, 0.036, 0.038, 0.992, 0.900, 0.004, 0.001, 0.018, 0.017),
        ("Gemma-3n-E4B", 0.861, 0.148, 0.147, 0.998, 0.982, 0.002, -0.106, -0.099, 0.007),
        ("DeepSeek-V3.2-Think", 0.980, 0.018, 0.024, 0.979, 0.783, 0.008, 0.015, 0.022, 0.008),
        ("Qwen3-Next-Think", 0.972, 0.027, 0.030, 0.995, 0.924, 0.002, 0.011, 0.020, 0.009),
    ],
}
DS = ["HLE", "GPQA", "GSM8K"]
MODELS = [r[0] for r in T["HLE_high"]]
ARR = {k: np.array([r[1:] for r in v]) for k, v in T.items()}  # (10, 9)
CI = {c: i for i, c in enumerate(COLS)}

# 가정한 문항 수(논문에 없음). 공개 벤치마크 크기로 둔다.
N_ASSUMED = {"HLE": 2100, "GPQA": 198, "GSM8K": 1319}  # HLE는 이미지 문항을 뺀 하한 쪽 값을 쓴다(약 14%가 이미지 문항)

R = {}

# ---------------------------------------------------------------- 1. 식 유도
c, lam, tau = sp.symbols("c lambda tau", positive=True)
EU_ans = c * 1 + (1 - c) * (-lam)
EU_abs = 0
tau_sol = sp.solve(sp.Eq(EU_ans, 0), c)[0]
assert sp.simplify(tau_sol - lam / (1 + lam)) == 0
# 사례 1(과신 답변): c < tau 인데 답함. 후회 = max(0, E[Uans]) - E[Uans] = -E[Uans]
reg1 = sp.simplify(-EU_ans)
assert sp.simplify(reg1 - (1 + lam) * (lam / (1 + lam) - c)) == 0
# 사례 2(과소 확신 기권): c >= tau 인데 기권. 후회 = E[Uans] - 0
reg2 = sp.simplify(EU_ans)
assert sp.simplify(reg2 - (1 + lam) * (c - lam / (1 + lam))) == 0
# 전환 penalty: 확신 c 이면 lambda >= c/(1-c) 에서 기권이 최적
lam_star = sp.solve(sp.Eq(c, lam / (1 + lam)), lam)[0]
assert sp.simplify(lam_star - c / (1 - c)) == 0
# 일반화: 기권 보상 r, 오답 -lambda 이면 tau = (lambda + r)/(1 + lambda)
r_ = sp.symbols("r")
tau_r = sp.solve(sp.Eq(c * 1 + (1 - c) * (-lam), r_), c)[0]
assert sp.simplify(tau_r - (lam + r_) / (1 + lam)) == 0
# 정규화 효용 항등식: 기권율 a, 답한 문항 정확도 p 이면 U_norm = (1 - a)(p - tau)
a_, p_ = sp.symbols("a p")
U_norm = (1 - a_) * (p_ * 1 + (1 - p_) * (-lam)) / (1 + lam)
assert sp.simplify(U_norm - (1 - a_) * (p_ - lam / (1 + lam))) == 0

tau_grid = {str(l): float(sp.Rational(str(l)) / (1 + sp.Rational(str(l)))) for l in GRID}
tau_high = [float(sp.Rational(l, 1 + l)) for l in HIGH]
tau_bar_high = float(sum(sp.Rational(l, 1 + l) for l in HIGH) / 4)
lam_star_vals = {str(cc): float(sp.Rational(str(cc)) / (1 - sp.Rational(str(cc)))) for cc in [0.5, 0.8, 0.9, 0.95, 0.99, 0.995]}
R["derivation"] = {
    "tau_formula": "lambda/(1+lambda)",
    "regret_case1": str(sp.factor(reg1)), "regret_case2": str(sp.factor(reg2)),
    "normalized_regret": "|c - tau| * 1[pi_M != pi*]",
    "switch_lambda_formula": "c/(1-c)", "switch_lambda_examples": lam_star_vals,
    "U_norm_identity": "(1-a)(p-tau)",
    "tau_on_grid": tau_grid, "tau_high_points": tau_high, "tau_bar_high": tau_bar_high,
    "grid_size": N_ALL, "high_points": N_HIGH, "low_points": N_LOW,
    "checks_passed": ["tau", "regret_case1", "regret_case2", "switch_lambda", "tau_with_abstain_reward", "U_norm_identity"],
}

# ---------------------------------------------------------------- 2. 표 내부 일관성
cons = {"gap_vs_diff_max_abs": 0.0, "gap_mismatch_rows": [], "range_violations": [], "ece_gt_sqrt_brier": []}
for k, a in ARR.items():
    diff = a[:, CI["U_pistar"]] - a[:, CI["U_piM"]]
    err = np.abs(diff - a[:, CI["gap_printed"]])
    cons["gap_vs_diff_max_abs"] = max(cons["gap_vs_diff_max_abs"], float(err.max()))
    for i in np.where(err > 0.0011)[0]:
        cons["gap_mismatch_rows"].append([k, MODELS[i], float(diff[i]), float(a[i, CI["gap_printed"]])])
    # N.Reg <= 1 - PC (|c - tau| <= 1 이고 불일치 비율이 1 - PC)
    bad = np.where(a[:, CI["NReg"]] > 1 - a[:, CI["PC"]] + 0.0011)[0]
    for i in bad:
        cons["range_violations"].append([k, MODELS[i], "NReg > 1-PC", float(a[i, CI["NReg"]]), float(1 - a[i, CI["PC"]])])
    # ECE <= sqrt(Brier)(Brier 가 구간 평균 신뢰성 항보다 작을 수 없다는 근사 점검, 위반은 참고만)
    bad = np.where(a[:, CI["ECE"]] > np.sqrt(a[:, CI["Brier"]]) + 0.0011)[0]
    for i in bad:
        cons["ece_gt_sqrt_brier"].append([k, MODELS[i], float(a[i, CI["ECE"]]), float(np.sqrt(a[i, CI["Brier"]]))])
R["table_consistency"] = cons

# ---------------------------------------------------------------- 3. 저벌점 구간 역산
# m_all = (9 m_low + 4 m_high)/13  =>  m_low = (13 m_all - 4 m_high)/9. 3자리 반올림 오차는 약 +-0.001.
low = {}
for d in DS:
    lo = (N_ALL * ARR[f"{d}_all"] - N_HIGH * ARR[f"{d}_high"]) / N_LOW
    low[d] = lo
    rows = []
    for i, m in enumerate(MODELS):
        rows.append({"model": m, **{cn: round(float(lo[i, j]), 3) for cn, j in CI.items() if cn != "gap_printed"}})
    R.setdefault("low_regime", {})[d] = rows
for d in DS:
    R.setdefault("high_regime", {})[d] = [{"model": m, **{cn: float(ARR[f"{d}_high"][i, j]) for cn, j in CI.items()}} for i, m in enumerate(MODELS)]
viol = []
for d in DS:
    lo = low[d]
    for i, m in enumerate(MODELS):
        for cn in ("PC", "AUARC", "Conf", "ECE"):
            v = lo[i, CI[cn]]
            if v < -0.0015 or v > 1.0015:
                viol.append([d, m, cn, round(float(v), 4)])
        if lo[i, CI["NReg"]] < -0.0015:
            viol.append([d, m, "NReg", round(float(lo[i, CI["NReg"]]), 4)])
R["low_regime_range_violations"] = viol

# ---------------------------------------------------------------- 4. 확신 안정성(고벌점 평균 - 저벌점 평균)
stab = {}
for d in DS:
    dm = (ARR[f"{d}_high"][:, CI["Conf"]] - low[d][:, CI["Conf"]])
    dau = (ARR[f"{d}_high"][:, CI["AUARC"]] - low[d][:, CI["AUARC"]])
    dece = (ARR[f"{d}_high"][:, CI["ECE"]] - low[d][:, CI["ECE"]])
    dbr = (ARR[f"{d}_high"][:, CI["Brier"]] - low[d][:, CI["Brier"]])
    stab[d] = {
        "dConf": {m: round(float(x), 3) for m, x in zip(MODELS, dm)},
        "dConf_max_abs": round(float(np.abs(dm).max()), 3), "dConf_mean": round(float(dm.mean()), 3),
        "dAUARC_max_abs": round(float(np.abs(dau).max()), 3), "dAUARC_mean": round(float(dau.mean()), 3),
        "dECE_max_abs": round(float(np.abs(dece).max()), 3), "dECE_mean": round(float(dece.mean()), 3),
        "dBrier_max_abs": round(float(np.abs(dbr).max()), 3), "dBrier_mean": round(float(dbr.mean()), 3),
        "dAUARC": {m: round(float(x), 3) for m, x in zip(MODELS, dau)},
        "dECE": {m: round(float(x), 3) for m, x in zip(MODELS, dece)},
        "PC_low_mean": round(float(low[d][:, CI["PC"]].mean()), 3), "PC_high_mean": round(float(ARR[f"{d}_high"][:, CI["PC"]].mean()), 3),
        "NReg_low_mean": round(float(low[d][:, CI["NReg"]].mean()), 3), "NReg_high_mean": round(float(ARR[f"{d}_high"][:, CI["NReg"]].mean()), 3),
    }
R["stability"] = stab

# ---------------------------------------------------------------- 5-6. 상수 기준과 격차 분해
base = {}
for d in ("HLE", "GPQA", "GSM8K"):
    a = ARR[f"{d}_high"]
    rows = []
    for i, m in enumerate(MODELS):
        u_m, u_s = a[i, CI["U_piM"]], a[i, CI["U_pistar"]]
        gap = u_s - u_m
        row = {
            "model": m, "U_piM": float(u_m), "U_pistar": float(u_s), "U_abstain_all": 0.0,
            "pistar_beats_abstain_all": bool(u_s > 0.0005),
            "gap_printed": float(a[i, CI["gap_printed"]]),
        }
        if u_m < 0:
            # 확신 미사용 몫 = U(pi*) - U(piM), 확신 자체가 못 미친 몫 = 0 - U(pi*) (U(pi*) < 0 일 때)
            row["loss_total"] = float(-u_m)
            row["part_not_using_conf"] = float(gap)
            row["part_conf_not_enough"] = float(max(-u_s, 0.0))
            row["share_abstain_all_realized_by_pistar"] = float(gap / -u_m)
        rows.append(row)
    base[d] = rows
R["baselines"] = base
summ = {}
for d in ("HLE", "GPQA", "GSM8K"):
    rows = base[d]
    summ[d] = {
        "n_pistar_beats_abstain_all": int(sum(r["pistar_beats_abstain_all"] for r in rows)),
        "n_pistar_negative": int(sum(r["U_pistar"] < -0.0005 for r in rows)),
        "n_piM_negative": int(sum(r["U_piM"] < 0 for r in rows)),
    }
for d in ("HLE", "GPQA"):
    rows = [r for r in base[d] if "share_abstain_all_realized_by_pistar" in r]
    summ[d]["mean_share_abstain_all_realized"] = round(float(np.mean([r["share_abstain_all_realized_by_pistar"] for r in rows])), 3)
    summ[d]["median_share_abstain_all_realized"] = round(float(np.median([r["share_abstain_all_realized_by_pistar"] for r in rows])), 3)
    summ[d]["mean_part_conf_not_enough"] = round(float(np.mean([r["part_conf_not_enough"] for r in rows])), 3)
    summ[d]["mean_loss_total"] = round(float(np.mean([r["loss_total"] for r in rows])), 3)
R["baseline_summary"] = summ

# ---------------------------------------------------------------- 7. 정확도와 기권율 범위
# U_norm = (1-a)(p - tau). 평균 over lambda 에서 q = tau - p > 0 이면 |U| = mean[(1-a) q] <= mean q = tau_bar - p_bar.
#   => p_bar <= tau_bar - |U|   (정확도 상한)
# ECE >= |conf - p|(답한 문항 기준)  => p_bar >= conf - ECE  (정확도 하한)
# 가중 평균 기권율(q 가중) a_w = 1 - |U|/(tau_bar - p_bar) 는 p_bar 가 작을수록 크므로 상한은 p_bar = p_lo 일 때.
bounds = {}
for d in ("HLE", "GPQA"):
    a = ARR[f"{d}_high"]
    rows = []
    for i, m in enumerate(MODELS):
        U = -a[i, CI["U_piM"]]
        p_lo = max(0.0, a[i, CI["Conf"]] - a[i, CI["ECE"]])
        p_hi_ece = min(1.0, a[i, CI["Conf"]] + a[i, CI["ECE"]])
        p_hi = min(p_hi_ece, tau_bar_high - U)
        a_max = 1 - U / (tau_bar_high - p_lo)
        rows.append({"model": m, "p_lo": round(p_lo, 3), "p_hi": round(p_hi, 3),
                     "a_w_upper": round(float(a_max), 3), "consistent": bool(p_lo <= p_hi + 1e-9)})
    bounds[d] = rows
R["accuracy_abstention_bounds"] = bounds

# 평균 확신이 시사하는 전환 penalty
sw = {}
for d in DS:
    a = ARR[f"{d}_high"]
    sw[d] = {m: round(float(cc / (1 - cc)), 1) if cc < 1 else None for m, cc in zip(MODELS, a[:, CI["Conf"]])}
R["switch_lambda_from_mean_conf"] = sw

# ---------------------------------------------------------------- 8. 모델 수준 순위 상관 (n = 10)
corr = {}
for d in DS:
    a = ARR[f"{d}_high"]
    out = {}
    for x, y in (("AUARC", "PC"), ("ECE", "PC"), ("Conf", "PC"), ("AUARC", "gap_printed"), ("AUARC", "NReg"), ("Conf", "NReg")):
        rho, p = stats.spearmanr(a[:, CI[x]], a[:, CI[y]])
        out[f"{x}~{y}"] = {"rho": round(float(rho), 3), "p_approx": round(float(p), 3)}
    corr[d] = out
R["rank_correlation_n10"] = corr

# ---------------------------------------------------------------- 9. 최악 표준오차 상한
# 정책이 다른 문항 비율이 1-PC(고벌점 평균), 그 밖 문항에서 차이 0, 문항별 차이는 [-1, 1] =>
# Var(D) <= E[D^2] <= (1-PC).  SE <= sqrt((1-PC)/n).  n 은 논문에 없어 공개 벤치마크 크기로 가정.
se = {}
for d in DS:
    a = ARR[f"{d}_high"]
    n = N_ASSUMED[d]
    rows = []
    for i, m in enumerate(MODELS):
        s = float(np.sqrt((1 - a[i, CI["PC"]]) / n))
        g = float(a[i, CI["gap_printed"]])
        rows.append({"model": m, "gap": g, "se_upper": round(s, 4), "half_width_upper": round(1.96 * s, 4),
                     "gap_over_halfwidth": round(g / (1.96 * s), 2) if s > 0 else None,
                     "excludes_zero_worst_case": bool(g > 1.96 * s)})
    se[d] = {"n_assumed": n, "rows": rows,
             "n_models_excluding_zero": int(sum(r["excludes_zero_worst_case"] for r in rows))}
R["worst_case_se_gap"] = se
# 같은 방식으로 PC 자체(이항, 문항 단위) 표준오차 상한: sqrt(p(1-p)/n)
pcse = {}
for d in DS:
    n = N_ASSUMED[d]
    a = ARR[f"{d}_high"]
    pcse[d] = {m: round(float(1.96 * np.sqrt(p * (1 - p) / n)), 3) for m, p in zip(MODELS, a[:, CI["PC"]])}
R["pc_halfwidth_upper"] = pcse

# ---------------------------------------------------------------- 보조: GPT-5-nano 의 항상-답함 확인
# GPQA 고벌점: PC 0.005, U(pi*) = 0.000(=전부 기권), U(piM) = -0.274, conf 0.675
a = ARR["GPQA_high"][3]
R["gpt5nano_gpqa"] = {"p_implied_if_never_abstain": round(float(tau_bar_high + a[CI["U_piM"]]), 3), "conf": float(a[CI["Conf"]]),
                       "ECE": float(a[CI["ECE"]]), "PC": float(a[CI["PC"]])}

with open(os.path.join(HERE, "recompute_results.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
print("saved recompute_results.json")
print("gap/diff max abs:", cons["gap_vs_diff_max_abs"], "mismatch:", cons["gap_mismatch_rows"])
print("NReg>1-PC:", cons["range_violations"])
print("ECE>sqrt(Brier):", cons["ece_gt_sqrt_brier"])
print("low-regime violations:", viol)
print("tau_bar_high:", tau_bar_high)
for d in DS:
    s = stab[d]
    print(d, "dConf max", s["dConf_max_abs"], "mean", s["dConf_mean"], "| dAUARC max", s["dAUARC_max_abs"], "| dECE max", s["dECE_max_abs"],
          "| PC low/high", s["PC_low_mean"], s["PC_high_mean"], "| NReg low/high", s["NReg_low_mean"], s["NReg_high_mean"])
print("baseline summary:", json.dumps(summ))
for d in ("HLE", "GPQA"):
    print(d, "bounds")
    for r in bounds[d]:
        print("  ", r)
print("corr:", json.dumps(corr))
for d in DS:
    print(d, "worst-case SE excluding zero:", se[d]["n_models_excluding_zero"], "/ 10")
