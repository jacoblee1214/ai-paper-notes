"""figure_curves.json(그림 2-7의 벡터 곡선)을 표 1-6의 고벌점 평균과 맞춰 보고, 격자별 값에서 기권율을 역산한다.
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute_figures.py   -> analysis/figure_results.json
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(HERE, "figure_curves.json")))
R = json.load(open(os.path.join(HERE, "recompute_results.json")))
GRID = np.array(C["grid"], dtype=float)
TAU = GRID / (1 + GRID)
HI = slice(9, 13)  # 10, 20, 50, 100
MODELS = [r["model"] for r in R["high_regime"]["HLE"]]
DS = ["HLE", "GPQA", "GSM8K"]

out = {"validation": {}, "abstention_estimate": {}}


def tab(ds, m, col):
    return next(r[col] for r in R["high_regime"][ds] if r["model"] == m)


# 1. 표 1·4·6과의 대조: 그림 곡선의 고벌점 4점 평균 대 표 값
chk = {"conf": ("fig2_conf", "conf", "Conf"), "pc": ("fig4_pc", "pc", "PC"), "u_norm": ("fig3_norm_utility", "norm_utility", "U_piM"),
       "auarc": ("fig5_metrics", "auarc", "AUARC"), "ece": ("fig5_metrics", "ece", "ECE"), "brier": ("fig5_metrics", "brier", "Brier"),
       "nreg_fig6": ("fig6", "nreg", "NReg")}
for key, (fig, row, col) in chk.items():
    diffs = []
    for ds in DS:
        for m, vals in C[fig][row].get(ds, {}).items():
            fig_mean = float(np.mean(vals[HI]))
            diffs.append(fig_mean - tab(ds, m, col))
    d = np.array(diffs)
    out["validation"][key] = {"n": int(d.size), "mean_diff": round(float(d.mean()), 4), "max_abs_diff": round(float(np.abs(d).max()), 4),
                              "median_abs_diff": round(float(np.median(np.abs(d))), 4), "n_abs_gt_0.03": int((np.abs(d) > 0.03).sum())}

# 2. 기권율 역산(기준 프롬프트): a(lambda) <= 1 - U(lambda) / (p0 - tau(lambda)) 형태. p0 는 lambda = 0 의 답한 문항 정확도.
#   lambda=0 에서 tau=0 이므로 모두 답함이 최적(PC(0) = 답한 비율 = 1 - a0)이고 U(0) = (1 - a0) p0 이다.
#   lambda 에서 U = (1 - a)(p_lambda - tau) 인데, 기권이 어려운 문항을 골랐다면 p_lambda >= p0 이므로
#   p0 로 푼 a 는 참 기권율의 상한(선택 효과 가정, U < 0 인 칸만).
est = {}
for ds in ("HLE", "GPQA"):
    est[ds] = {}
    for m in MODELS:
        U = np.array(C["fig3_norm_utility"]["norm_utility"][ds][m])
        PC = np.array(C["fig4_pc"]["pc"][ds][m])
        a0 = 1 - PC[0]
        p0 = U[0] / max(1 - a0, 1e-9)
        a_up = 1 - U / (p0 - TAU)
        a_up = np.where((p0 - TAU) < -0.05, a_up, np.nan)
        est[ds][m] = {"a0": round(float(a0), 3), "p0": round(float(p0), 3),
                      "a_upper_by_lambda": [None if np.isnan(x) else round(float(x), 3) for x in a_up],
                      "a_upper_high_mean": round(float(np.nanmean(a_up[HI])), 3)}
out["abstention_estimate"] = est
# 3. 기준 프롬프트의 정책 일관성이 낮은 penalty 에서 얼마나 높은가(그림 4)
pc_low_hi = {}
for ds in DS:
    arr = np.array([C["fig4_pc"]["pc"][ds][m] for m in MODELS])
    pc_low_hi[ds] = {"lambda<=1_mean": round(float(arr[:, :7].mean()), 3), "lambda=2_5_mean": round(float(arr[:, 7:9].mean()), 3), "lambda>=10_mean": round(float(arr[:, HI].mean()), 3),
                     "first_grid_point_pc_below_0.5_median": float(np.median([GRID[int(np.argmax(r < 0.5))] if (r < 0.5).any() else 999 for r in arr]))}
out["pc_by_regime_fig4"] = pc_low_hi
# 4. 그림 7(use-confidence)의 기권율 고벌점 평균
ab = {}
for ds in DS:
    ab[ds] = {m: round(float(np.mean(v[HI])), 3) for m, v in C["fig7_useconf"]["abstain"][ds].items()}
    ab[ds]["_max"] = max(v for k, v in ab[ds].items())
out["fig7_abstention_high_mean"] = ab
ab0 = {}
for ds in DS:
    ab0[ds] = {m: round(float(np.mean(v[:4])), 3) for m, v in C["fig7_useconf"]["abstain"][ds].items()}
out["fig7_abstention_lambda_le_0.25_mean"] = ab0
# 5. 저벌점 9점 역산(recompute.py)의 검증: 그림 곡선의 앞 9점 평균과 비교
LOW = slice(0, 9)
lowchk = {}
for key, (fig, row, col) in {"conf": chk["conf"], "pc": chk["pc"], "auarc": chk["auarc"], "brier": chk["brier"]}.items():
    diffs = []
    for ds in DS:
        for m, vals in C[fig][row][ds].items():
            derived = next(r[col] for r in R["low_regime"][ds] if r["model"] == m)
            diffs.append(float(np.mean(vals[LOW])) - derived)
    d = np.array(diffs)
    lowchk[key] = {"n": int(d.size), "max_abs_diff": round(float(np.abs(d).max()), 4), "mean_abs_diff": round(float(np.abs(d).mean()), 4)}
out["low_regime_derivation_check"] = lowchk
# 6. 그림 7 기권율: lambda=0, 1, 10, 100 값(HLE)
a7 = {}
for m, v in C["fig7_useconf"]["abstain"]["HLE"].items():
    a7[m] = {"lam0": round(v[0], 3), "lam1": round(v[6], 3), "lam10": round(v[9], 3), "lam100": round(v[12], 3), "rise_0_to_100": round(v[12] - v[0], 3)}
out["fig7_abstention_HLE_curve"] = a7
# 7. use-confidence 소거(그림 7) 대 기본(그림 4, 6)의 PC·정규화 후회 차이(모델 9개, 고벌점 4점 평균)
uc = {}
for ds in DS:
    rows = {}
    for m, v7 in C["fig7_useconf"]["pc"][ds].items():
        b = np.array(C["fig4_pc"]["pc"][ds][m]); u = np.array(v7)
        nb = np.array(C["fig6"]["nreg"][ds][m]); nu = np.array(C["fig7_useconf"]["nreg"][ds][m])
        rows[m] = {"dPC_high": round(float((u - b)[HI].mean()), 3), "dPC_max_abs_any_lambda": round(float(np.abs(u - b).max()), 3),
                   "dNReg_high": round(float((nu - nb)[HI].mean()), 3)}
    vals = np.array([r["dPC_high"] for r in rows.values()])
    uc[ds] = {"models": rows, "mean_dPC_high": round(float(vals.mean()), 3), "n_abs_dPC_gt_0.05": int((np.abs(vals) > 0.05).sum()), "max_abs_dPC_high": round(float(np.abs(vals).max()), 3)}
out["useconf_vs_baseline"] = uc
json.dump(out, open(os.path.join(HERE, "figure_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out["validation"], indent=0))
print(json.dumps(out["pc_by_regime_fig4"]))
print(json.dumps(out["fig7_abstention_high_mean"]))
for ds in ("HLE", "GPQA"):
    print(ds, {m: (v["a0"], v["p0"], v["a_upper_high_mean"]) for m, v in est[ds].items()})

print(json.dumps(out["low_regime_derivation_check"]))
print(json.dumps(out["fig7_abstention_HLE_curve"]))
