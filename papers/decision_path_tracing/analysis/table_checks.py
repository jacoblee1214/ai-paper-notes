"""논문 표의 산술과 표본 오차를 다시 계산한다 (표 2, 3, 5, A, B, E). 모델 추론 없음.

입력: 논문 표 A를 옮겨 적은 아래 TABLE_A, 그리고 analysis/recompute_paths_results.json의 표본 수 N
      (repo/CPT/paper_results의 추적 결과 개수). recompute_paths.py를 먼저 실행한다.
실행: python3 analysis/table_checks.py     결과: analysis/table_checks_results.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent

LANG = [("GPT2-xs", "K"), ("GPT2-xs", "T"), ("Pythia-14m", "K"), ("Pythia-14m", "T"), ("Pythia-1b", "K"), ("Pythia-1b", "T")]
VIS = [("DeiT-tiny", "I"), ("DeiT-tiny", "O"), ("ViT-tiny", "I"), ("ViT-tiny", "O")]
DSNAME = {"K": "KNOWNS1000", "T": "T-REx", "I": "ImageNet", "O": "OfficeHome"}

# 표 A (Hit, FSt, PSt). K=KNOWNS1000, T=T-REx, I=ImageNet, O=OfficeHome
def row(*v):
    return {k: tuple(v[i * 3:(i + 1) * 3]) for i, k in enumerate(["K", "T"])}

TABLE_A = {
    "NT1": {
        "GPT2-xs": row(0.000, 0.000, 0.071, 0.000, 0.000, 0.071), "Pythia-14m": row(0.000, 0.041, 0.167, 0.000, 0.029, 0.167),
        "Pythia-1b": row(0.000, 0.017, 0.100, 0.000, 0.021, 0.100),
        "DeiT-tiny": {"I": (0.000, 0.000, 0.125), "O": (0.018, 0.001, 0.125)}, "ViT-tiny": {"I": (0.000, 0.002, 0.125), "O": (0.014, 0.011, 0.126)}},
    "NT10%": {
        "GPT2-xs": row(0.000, 0.033, 0.077, 0.000, 0.006, 0.074), "Pythia-14m": row(0.000, 0.050, 0.179, 0.000, 0.038, 0.175),
        "Pythia-1b": row(0.000, 0.060, 0.111, 0.000, 0.063, 0.111),
        "DeiT-tiny": {"I": (0.000, 0.000, 0.125), "O": (0.018, 0.000, 0.125)}, "ViT-tiny": {"I": (0.000, 0.000, 0.125), "O": (0.018, 0.001, 0.125)}},
    "ETall": {
        "GPT2-xs": row(0.556, 0.953, 0.750, 0.709, 0.972, 0.702), "Pythia-14m": row(0.000, 0.888, 0.750, 0.000, 0.888, 0.667),
        "Pythia-1b": row(0.000, 0.958, 0.844, 0.000, 0.958, 0.838),
        "DeiT-tiny": {"I": (0.483, 0.972, 0.740), "O": (0.532, 0.981, 0.760)}, "ViT-tiny": {"I": (0.285, 0.972, 0.844), "O": (0.405, 0.981, 0.792)}},
    "ETcls": {
        "GPT2-xs": row(0.556, 0.952, 0.740, 0.631, 0.955, 0.718), "Pythia-14m": row(0.104, 0.930, 0.687, 0.201, 0.961, 0.741),
        "Pythia-1b": row(0.554, 0.988, 0.848, 0.448, 0.991, 0.838),
        "DeiT-tiny": {"I": (0.441, 0.964, 0.742), "O": (0.315, 0.953, 0.718)}, "ViT-tiny": {"I": (0.070, 0.929, 0.726), "O": (0.217, 0.899, 0.680)}},
    "ET-IGall": {
        "GPT2-xs": row(0.556, 0.963, 0.774, 0.466, 0.963, 0.726), "Pythia-14m": row(0.373, 0.998, 0.917, 0.791, 0.998, 0.917),
        "Pythia-1b": row(0.976, 1.000, 0.906, 0.970, 1.000, 0.913),
        "DeiT-tiny": {"I": (0.721, 0.963, 0.813), "O": (0.611, 0.981, 0.750)}, "ViT-tiny": {"I": (0.021, 0.981, 0.781), "O": (0.175, 0.972, 0.708)}},
    "ET-IGcls": {
        "GPT2-xs": row(0.611, 0.932, 0.698, 0.534, 0.917, 0.721), "Pythia-14m": row(0.269, 0.997, 0.808, 0.458, 0.997, 0.812),
        "Pythia-1b": row(0.964, 1.000, 0.895, 0.969, 1.000, 0.903),
        "DeiT-tiny": {"I": (0.593, 0.964, 0.768), "O": (0.397, 0.945, 0.714)}, "ViT-tiny": {"I": (0.030, 0.911, 0.702), "O": (0.127, 0.895, 0.669)}},
    "CPT": {
        "GPT2-xs": row(1.000, 0.720, 0.578, 0.990, 0.699, 0.558), "Pythia-14m": row(0.970, 0.956, 0.725, 0.992, 0.945, 0.696),
        "Pythia-1b": row(0.952, 0.689, 0.470, 0.984, 0.658, 0.444),
        "DeiT-tiny": {"I": (0.968, 0.645, 0.486), "O": (0.963, 0.662, 0.505)}, "ViT-tiny": {"I": (0.974, 0.779, 0.623), "O": (0.951, 0.687, 0.526)}},
}
# 표 3 (Language Hit FSt PSt | Vision Hit FSt PSt)
TABLE3 = {
    "NT1": (0.000, 0.018, 0.113, 0.008, 0.004, 0.125), "NT10%": (0.000, 0.042, 0.121, 0.009, 0.000, 0.125),
    "ETall": (0.211, 0.936, 0.758, 0.426, 0.977, 0.784), "ETcls": (0.416, 0.963, 0.762, 0.261, 0.936, 0.717),
    "ET-IGall": (0.689, 0.987, 0.859, 0.382, 0.974, 0.763), "ET-IGcls": (0.634, 0.974, 0.806, 0.287, 0.929, 0.713),
    "CPT": (0.981, 0.778, 0.578, 0.964, 0.693, 0.535),
}
# 표 5: 모델별 (FSt, 감소율 %, PSt, 감소율 %)
TABLE5 = {"GPT2-xs": (0.659, -7.1, 0.406, -28.5), "Pythia-1b": (0.650, -3.4, 0.362, -20.6), "Pythia-14m": (0.950, -0.0, 0.678, -4.6),
          "ViT-tiny": (0.619, -18.5, 0.441, -23.3), "DeiT-tiny": (0.566, -16.8, 0.389, -21.3)}
# 표 5의 평균 행
TABLE5_AVG = {"language": (0.753, -3.2, 0.482, -16.6), "vision": (0.593, -17.7, 0.415, -22.4)}


def wilson(k, n, z=1.959964):
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main():
    rp = json.load(open(HERE / "recompute_paths_results.json"))["settings"]
    N = {(k.split("|")[0], [x for x, v in DSNAME.items() if v == k.split("|")[1]][0]): v["N"] for k, v in rp.items()}
    out = {"N": {f"{m}|{DSNAME[d]}": n for (m, d), n in N.items()}}

    # 표 3 재계산
    t3 = {}
    worst = 0.0
    for meth, cells in TABLE_A.items():
        lang = np.array([cells[m][d] for m, d in LANG])
        vis = np.array([cells[m][d] for m, d in VIS])
        mine = tuple(np.round(np.concatenate([lang.mean(axis=0), vis.mean(axis=0)]), 3))
        diff = max(abs(a - b) for a, b in zip(mine, TABLE3[meth]))
        worst = max(worst, diff)
        t3[meth] = {"recomputed": [float(x) for x in mine], "paper": list(TABLE3[meth]), "max_abs_diff": round(float(diff), 4)}
    out["table3_recompute"] = t3
    out["table3_worst_abs_diff"] = round(float(worst), 4)

    # 표 5: 감소율은 표 A의 CPT 두 데이터 평균 대비 상대 감소
    t5 = {}
    for m, (f, fr, p, pr) in TABLE5.items():
        ds = ["K", "T"] if m in ("GPT2-xs", "Pythia-14m", "Pythia-1b") else ["I", "O"]
        fa = np.mean([TABLE_A["CPT"][m][d][1] for d in ds])
        pa = np.mean([TABLE_A["CPT"][m][d][2] for d in ds])
        t5[m] = {"paper_F": f, "paper_F_pct": fr, "recomp_F_pct": round(100 * (f / fa - 1), 1),
                 "paper_P": p, "paper_P_pct": pr, "recomp_P_pct": round(100 * (p / pa - 1), 1),
                 "CPT_F": round(float(fa), 3), "CPT_P": round(float(pa), 3)}
    out["table5_recompute"] = t5
    # 표 5 평균 행: 논문은 모델 세 개의 단순 평균
    lm = ["GPT2-xs", "Pythia-1b", "Pythia-14m"]
    out["table5_avg_recompute"] = {
        "language": {"F": round(float(np.mean([TABLE5[m][0] for m in lm])), 3), "P": round(float(np.mean([TABLE5[m][2] for m in lm])), 3),
                     "F_pct_mean": round(float(np.mean([t5[m]["paper_F_pct"] for m in lm])), 1), "P_pct_mean": round(float(np.mean([t5[m]["paper_P_pct"] for m in lm])), 1)},
        "vision": {"F": round(float(np.mean([TABLE5[m][0] for m in ["ViT-tiny", "DeiT-tiny"]])), 3), "P": round(float(np.mean([TABLE5[m][2] for m in ["ViT-tiny", "DeiT-tiny"]])), 3)},
    }

    # 표 2의 속도비, 표 E의 적중 개수 (Pythia-14m KNOWNS N=67, Pythia-1b KNOWNS N=83)
    out["table2_speedups"] = {"w/o Union": round(26.97 / 10.04, 2), "w/o Min": round(11.45 / 10.04, 2), "w/o both": round(273.83 / 10.04, 2)}
    n14, n1b = N[("Pythia-14m", "K")], N[("Pythia-1b", "K")]
    k_cpt14 = round(0.970 * n14)
    out["table2_hit"] = {"N": n14, "CPT_k": k_cpt14, "CPT_rate_exact": k_cpt14 / n14,
                         "fisher_p_vs_all_hit": float(fisher_exact([[k_cpt14, n14 - k_cpt14], [n14, 0]])[1]),
                         "CPT_wilson": wilson(k_cpt14, n14)}
    tabE = {"CPT": 0.952, "APP": 0.699, "PT(Top-1)": 0.0, "PT(Top-61)": 0.012, "PT(Top-100)": 0.084, "PT(Top-150)": 0.759, "PT(Top-200)": 0.940, "PT(Top-all)": 0.940}
    e = {}
    kc = round(0.952 * n1b)
    for name, r in tabE.items():
        k = round(r * n1b)
        cons = abs(k / n1b - r) < 0.0005 + 1e-12
        e[name] = {"k": k, "N": n1b, "rate_kN": round(k / n1b, 4), "consistent_kN": bool(cons), "wilson95": [round(x, 3) for x in wilson(k, n1b)],
                   "fisher_p_vs_CPT": float(fisher_exact([[kc, n1b - kc], [k, n1b - k]])[1]) if name != "CPT" else None}
    out["tableE"] = e

    # 설정별 CPT 적중률 Wilson 구간
    cw = {}
    for (m, d), n in N.items():
        r = TABLE_A["CPT"][m][d][0]
        k = round(r * n)
        cw[f"{m}|{DSNAME[d]}"] = {"N": n, "k": k, "wilson95": [round(x, 3) for x in wilson(k, n)]}
    out["CPT_hit_wilson"] = cw

    # 표 B: 표본당 실행 시간 x 표본 수 (표 2, 표 E의 값이 KNOWNS1000임을 근거로, KNOWNS 표본 수만 곱한 하한)
    tb = {"GPT2-xs": (17632.17, ("GPT2-xs", "K"), ("GPT2-xs", "T"), 14, 6), "Pythia-1b": (3114.00, ("Pythia-1b", "K"), ("Pythia-1b", "T"), 10, 16),
          "Pythia-14m": (10.04, ("Pythia-14m", "K"), ("Pythia-14m", "T"), 6, 6)}
    b = {}
    for m, (sec, k, t, n, D) in tb.items():
        b[m] = {"sec_per_sample": sec, "hours_per_sample": round(sec / 3600, 2), "KNOWNS_N": N[k], "KNOWNS_GPU_hours": round(sec * N[k] / 3600, 1),
                "if_TREx_same_per_sample_GPU_hours": round(sec * (N[k] + N[t]) / 3600, 1), "log2_search_space": n * D,
                "worst_case_subsets_per_block": 2 ** n}
    out["tableB_cost"] = b
    out["tableB_gpt2_vs_pythia1b_ratio"] = round(17632.17 / 3114.0, 2)

    with open(HERE / "table_checks_results.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    print("table3 worst abs diff:", out["table3_worst_abs_diff"])
    for m, v in t3.items():
        if v["max_abs_diff"] > 0.0006:
            print("  table3 mismatch", m, v)
    print("table5:", json.dumps(t5))
    print("table5 avg:", out["table5_avg_recompute"])
    print("table2:", out["table2_speedups"], out["table2_hit"])
    for k, v in e.items():
        print("tableE", k, v)
    print("CPT Wilson:", {k: v["wilson95"] for k, v in cw.items()})
    print("tableB:", json.dumps(b))


if __name__ == "__main__":
    main()
