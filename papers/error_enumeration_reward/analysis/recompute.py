"""When Rubrics Fail (arXiv:2603.05659 v3) 인쇄된 표 재계산. 입력은 논문 표에서 옮긴 값뿐이고 모델 호출·학습·표집은 없다.
실행: 논문 폴더에서  python3 -I analysis/recompute.py  -> analysis/recompute_results.json
(numpy, scipy 필요. OMP_NUM_THREADS=1)
"""
import json
import math
import os

import numpy as np
from scipy import stats
from scipy.special import expit

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = ["CEC", "RaR", "Direct", "Garm", "Attr", "Real", "Light", "SrcInt"]
LOWER_BETTER = {"CEC"}

# 표 8(flat), 표 9(non-flat): 모델 -> 범주 -> 8개 지표의 (평균, 표준편차)
def row(s):
    v = [float(x) for x in s.split()]
    return [(v[i], v[i + 1]) for i in range(0, 16, 2)]

T8 = {  # flat
    "Baseline": {"all": "6.018 1.73 0.760 0.14 0.796 0.06 0.793 0.16 0.815 0.13 0.735 0.12 0.760 0.10 0.914 0.08",
                 "top": "5.220 1.15 0.753 0.14 0.801 0.03 0.812 0.10 0.818 0.13 0.726 0.10 0.737 0.09 0.936 0.03",
                 "lower": "5.652 1.25 0.777 0.10 0.776 0.03 0.795 0.12 0.768 0.14 0.707 0.12 0.734 0.11 0.900 0.10",
                 "dress": "6.072 1.76 0.760 0.14 0.796 0.06 0.792 0.17 0.816 0.13 0.736 0.12 0.762 0.10 0.913 0.08"},
    "Direct": {"all": "5.373 1.57 0.854 0.11 0.840 0.04 0.864 0.09 0.873 0.08 0.785 0.08 0.771 0.09 0.925 0.07",
               "top": "4.701 1.05 0.833 0.09 0.828 0.03 0.856 0.07 0.865 0.07 0.759 0.08 0.738 0.09 0.941 0.03",
               "lower": "5.250 1.80 0.856 0.06 0.809 0.03 0.847 0.06 0.788 0.15 0.759 0.06 0.755 0.08 0.918 0.07",
               "dress": "5.415 1.59 0.855 0.11 0.842 0.05 0.865 0.10 0.876 0.08 0.787 0.08 0.773 0.09 0.924 0.07"},
    "RaR": {"all": "5.596 1.69 0.826 0.14 0.833 0.05 0.858 0.09 0.858 0.09 0.771 0.09 0.764 0.10 0.929 0.06",
            "top": "5.066 1.07 0.805 0.11 0.829 0.03 0.856 0.07 0.865 0.07 0.761 0.07 0.740 0.09 0.943 0.03",
            "lower": "5.286 1.22 0.824 0.07 0.799 0.04 0.833 0.08 0.772 0.14 0.747 0.08 0.749 0.10 0.921 0.09",
            "dress": "5.634 1.72 0.827 0.14 0.834 0.05 0.859 0.09 0.859 0.09 0.772 0.09 0.765 0.10 0.929 0.06"},
    "EEC": {"all": "6.032 1.86 0.761 0.19 0.807 0.06 0.846 0.10 0.849 0.09 0.735 0.10 0.709 0.11 0.915 0.06",
            "top": "5.355 1.01 0.714 0.15 0.797 0.03 0.834 0.07 0.848 0.07 0.711 0.08 0.677 0.10 0.935 0.03",
            "lower": "5.830 1.58 0.762 0.11 0.776 0.03 0.821 0.08 0.775 0.14 0.710 0.08 0.696 0.09 0.903 0.07",
            "dress": "6.076 1.90 0.764 0.19 0.808 0.06 0.847 0.10 0.851 0.09 0.737 0.10 0.711 0.11 0.914 0.06"},
    "IEC": {"all": "5.312 1.72 0.875 0.09 0.854 0.04 0.873 0.08 0.886 0.07 0.803 0.07 0.794 0.07 0.933 0.06",
            "top": "4.951 1.25 0.819 0.12 0.838 0.03 0.861 0.06 0.867 0.08 0.774 0.07 0.766 0.08 0.945 0.03",
            "lower": "4.661 1.79 0.872 0.04 0.813 0.03 0.839 0.07 0.802 0.15 0.759 0.07 0.761 0.08 0.929 0.05",
            "dress": "5.347 1.74 0.878 0.09 0.856 0.04 0.875 0.09 0.889 0.07 0.806 0.07 0.796 0.07 0.932 0.06"},
}
T9 = {  # non-flat
    "Baseline": {"all": "5.489 1.48 0.811 0.13 0.815 0.05 0.835 0.12 0.848 0.11 0.754 0.11 0.767 0.10 0.902 0.10",
                 "top": "5.049 1.03 0.837 0.07 0.808 0.03 0.828 0.09 0.845 0.10 0.741 0.09 0.742 0.10 0.922 0.08",
                 "lower": "6.089 1.98 0.759 0.18 0.743 0.08 0.758 0.13 0.818 0.11 0.655 0.14 0.680 0.15 0.846 0.15",
                 "dress": "5.502 1.48 0.811 0.13 0.817 0.05 0.837 0.12 0.848 0.11 0.757 0.11 0.770 0.10 0.902 0.10"},
    "Direct": {"all": "5.284 1.54 0.867 0.11 0.837 0.04 0.870 0.07 0.879 0.07 0.782 0.08 0.770 0.09 0.906 0.11",
               "top": "4.559 0.99 0.846 0.06 0.827 0.03 0.851 0.09 0.873 0.07 0.756 0.09 0.754 0.08 0.929 0.07",
               "lower": "5.804 1.14 0.848 0.13 0.761 0.08 0.787 0.10 0.816 0.12 0.680 0.11 0.686 0.11 0.873 0.14",
               "dress": "5.316 1.56 0.868 0.11 0.840 0.04 0.873 0.07 0.881 0.07 0.786 0.08 0.773 0.09 0.905 0.11"},
    "RaR": {"all": "5.533 1.65 0.850 0.14 0.829 0.05 0.862 0.08 0.863 0.09 0.769 0.09 0.770 0.10 0.905 0.13",
            "top": "4.704 1.27 0.838 0.12 0.827 0.04 0.845 0.09 0.868 0.07 0.756 0.09 0.753 0.09 0.940 0.04",
            "lower": "6.286 1.56 0.852 0.13 0.783 0.08 0.798 0.11 0.838 0.09 0.694 0.12 0.724 0.10 0.898 0.11",
            "dress": "5.565 1.65 0.851 0.14 0.830 0.05 0.864 0.08 0.863 0.09 0.772 0.09 0.772 0.10 0.903 0.13"},
    "EEC": {"all": "5.721 1.70 0.769 0.18 0.806 0.05 0.856 0.08 0.855 0.08 0.739 0.09 0.712 0.11 0.893 0.12",
            "top": "4.980 1.32 0.763 0.19 0.802 0.04 0.835 0.08 0.852 0.07 0.725 0.09 0.697 0.10 0.926 0.06",
            "lower": "5.411 1.30 0.748 0.11 0.755 0.05 0.787 0.10 0.801 0.11 0.667 0.10 0.661 0.11 0.885 0.10",
            "dress": "5.771 1.72 0.770 0.18 0.808 0.05 0.859 0.07 0.857 0.08 0.741 0.09 0.714 0.11 0.891 0.12"},
    "IEC": {"all": "5.203 1.48 0.883 0.10 0.852 0.04 0.882 0.07 0.893 0.06 0.803 0.07 0.796 0.08 0.910 0.11",
            "top": "5.079 1.25 0.826 0.08 0.837 0.03 0.854 0.09 0.878 0.08 0.772 0.07 0.772 0.08 0.938 0.05",
            "lower": "6.071 1.57 0.841 0.15 0.773 0.08 0.798 0.10 0.827 0.10 0.691 0.11 0.710 0.11 0.869 0.15",
            "dress": "5.191 1.48 0.888 0.09 0.855 0.04 0.885 0.07 0.895 0.06 0.807 0.07 0.800 0.08 0.909 0.11"},
}
# 표 2의 IEC w/o GC (non-flat, all)
IEC_NOGC_NF = row("5.259 1.51 0.890 0.11 0.852 0.04 0.878 0.07 0.887 0.06 0.799 0.07 0.799 0.08 0.918 0.10")
CAT_N = {"top": 79, "lower": 122, "dress": 149}  # 3절: 평가 범주별 쌍 수(flat/non-flat 각각)

# 표 10 (Qwen 판정자, non-flat). 열: CEC, Rub, Dir, Garm, Attr, Real, Light, SrcInt
T10_ALL = {
    "Baseline": [7.114, 0.087, 0.879, 0.878, 0.895, 0.868, 0.885, 0.918],
    "Direct": [5.550, 0.107, 0.919, 0.919, 0.927, 0.913, 0.920, 0.940],
    "RaR": [5.905, 0.106, 0.906, 0.907, 0.917, 0.899, 0.909, 0.932],
    "IEC": [5.377, 0.110, 0.919, 0.919, 0.927, 0.913, 0.921, 0.941],
}
T10_CAT = {
    "Baseline": {"top": [7.444, .211, .868, .868, .897, .860, .871, .931], "lower": [6.714, .045, .829, .837, .865, .803, .834, .875], "dress": [7.103, .081, .880, .879, .895, .870, .887, .919]},
    "Direct": {"top": [6.773, .201, .882, .883, .909, .869, .883, .932], "lower": [6.080, .042, .846, .854, .868, .832, .846, .891], "dress": [5.467, .103, .923, .923, .929, .918, .924, .941]},
    "RaR": {"top": [6.444, .191, .881, .884, .914, .866, .882, .939], "lower": [4.714, .036, .892, .899, .917, .874, .889, .941], "dress": [5.899, .102, .908, .908, .917, .902, .911, .931]},
    "IEC": {"top": [6.618, .168, .896, .896, .916, .887, .898, .951], "lower": [5.625, .027, .868, .876, .891, .851, .863, .911], "dress": [5.299, .108, .922, .922, .929, .916, .923, .941]},
}
# 표 6: VITON-HD(LPIPS, SSIM, FID, KID) | DressCode(LPIPS, SSIM, FID, KID); None = 표에 '-'
T6 = {
    "CatVTON": [0.057, 0.870, 5.430, 0.410, 0.046, 0.892, 3.990, 0.820],
    "CatV2TON": [0.057, 0.890, 8.100, 2.250, 0.037, 0.922, 5.720, 2.340],
    "CAT-DM": [0.080, 0.877, 5.600, 0.830, None, None, None, None],
    "IDM-VTON": [0.102, 0.870, 6.290, None, 0.062, 0.920, 8.640, 0.900],
    "OOTDiffusion": [0.071, 0.878, 8.810, 0.820, 0.045, 0.927, 4.200, 0.370],
    "OmniVTON": [0.145, 0.832, 7.760, None, 0.119, 0.865, 5.340, None],
    "Baseline(SFT)": [0.059, 0.872, 5.490, 0.820, 0.038, 0.893, 4.130, 0.990],
    "Direct": [0.049, 0.888, 4.980, 0.650, 0.029, 0.921, 3.680, 0.840],
    "RaR": [0.055, 0.878, 5.210, 0.690, 0.031, 0.915, 3.920, 0.940],
    "IEC w/o GC": [0.052, 0.875, 5.190, 0.660, 0.034, 0.913, 3.980, 0.930],
    "IEC": [0.047, 0.892, 5.120, 0.660, 0.035, 0.927, 3.610, 0.790],
}
T6_COLS = ["V-LPIPS", "V-SSIM", "V-FID", "V-KID", "D-LPIPS", "D-SSIM", "D-FID", "D-KID"]
T6_LOWER = {"V-LPIPS", "V-FID", "V-KID", "D-LPIPS", "D-FID", "D-KID"}

res = {}

# ---- S1: 표 1·2 대 표 4·5·8·9 일치, 상대 개선율 ----
def allrow(T, m):
    return [x[0] for x in row(T[m]["all"])]

s1 = {}
for name, T in (("flat", T8), ("nonflat", T9)):
    iec, rar, dr = allrow(T, "IEC"), allrow(T, "RaR"), allrow(T, "Direct")
    rel = {}
    for i, m in enumerate(METRICS):
        r = (rar[i] - iec[i]) / rar[i] if m in LOWER_BETTER else (iec[i] - rar[i]) / rar[i]
        d = (dr[i] - iec[i]) / dr[i] if m in LOWER_BETTER else (iec[i] - dr[i]) / dr[i]
        rel[m] = {"iec_vs_rar_rel_pct": round(100 * r, 2), "iec_vs_direct_rel_pct": round(100 * d, 2)}
    s1[name] = rel
res["S1_relative_improvement"] = s1
res["S1_paper_text_nonflat_vs_rar"] = {"CEC": 5.96, "RaR": 3.88, "Garm": 2.32, "Attr": 3.48, "Real": 4.33, "Light": 3.3, "SrcInt": 0.6}

# ---- S2: 범주별 '최고' 횟수(20/24, 14/24) ----
def best_count(T):
    wins, ties, detail = 0, 0, []
    for cat in ("top", "lower", "dress"):
        for i, m in enumerate(METRICS):
            vals = {k: row(T[k][cat])[i][0] for k in T}
            best = min(vals.values()) if m in LOWER_BETTER else max(vals.values())
            winners = [k for k, v in vals.items() if v == best]
            if "IEC" in winners:
                wins += 1
                if len(winners) > 1:
                    ties += 1
            else:
                detail.append(f"{cat}/{m}: {winners[0]} {best}")
    return {"iec_best_of_24": wins, "of_which_ties": ties, "not_best": detail}

res["S2_category_wins"] = {"flat": best_count(T8), "nonflat": best_count(T9), "paper_claims": {"flat": 20, "nonflat": 14}}
# 3 범주의 비교 대상을 Baseline/Direct/RaR만 둔 경우(EEC 제외, 본문 비교 집합)
def best_count_sub(T, keep):
    return best_count({k: T[k] for k in keep})
res["S2_category_wins"]["flat_without_EEC"] = best_count_sub(T8, ["Baseline", "Direct", "RaR", "IEC"])
res["S2_category_wins"]["nonflat_without_EEC"] = best_count_sub(T9, ["Baseline", "Direct", "RaR", "IEC"])

# ---- S3: 'all' 행과 범주 행의 일관성 ----
s3 = {}
for name, T in (("flat", T8), ("nonflat", T9)):
    out_of_range, maxdev, rows = 0, 0.0, 0
    devs = []
    for mdl in T:
        for i, m in enumerate(METRICS):
            a = row(T[mdl]["all"])[i][0]
            c = {k: row(T[mdl][k])[i][0] for k in CAT_N}
            lo, hi = min(c.values()), max(c.values())
            if not (lo - 1e-9 <= a <= hi + 1e-9):
                out_of_range += 1
            w = sum(CAT_N[k] * c[k] for k in CAT_N) / sum(CAT_N.values())
            devs.append(a - w)
            rows += 1
    devs = np.array(devs)
    # 'all'이 dress 행과 얼마나 같은가
    dd = []
    for mdl in T:
        for i, m in enumerate(METRICS):
            dd.append(row(T[mdl]["all"])[i][0] - row(T[mdl]["dress"])[i][0])
    dd = np.array(dd)
    s3[name] = {"cells": rows, "all_outside_category_range": out_of_range,
                "all_minus_countweighted_mean_abs_max": round(float(np.abs(devs).max()), 4),
                "all_minus_countweighted_mean_abs_mean": round(float(np.abs(devs).mean()), 4),
                "all_minus_dress_abs_max": round(float(np.abs(dd).max()), 4),
                "all_minus_dress_abs_mean": round(float(np.abs(dd).mean()), 4)}
    # CEC 한 칸 예시
    ex = {}
    for mdl in ("Baseline", "IEC"):
        c = {k: row(T[mdl][k])[0][0] for k in CAT_N}
        ex[mdl] = {"all": row(T[mdl]["all"])[0][0], "countweighted": round(sum(CAT_N[k] * c[k] for k in CAT_N) / 350, 3), **c}
    s3[name]["CEC_example"] = ex
res["S3_all_row_consistency"] = s3


# ---- S3b: 범주 크기(79/122/149)로 가중한 평균 ----
s3b = {}
for name, T in (("flat", T8), ("nonflat", T9)):
    cw = {}
    for mdl in T:
        cw[mdl] = [round(sum(CAT_N[k] * row(T[mdl][k])[i][0] for k in CAT_N) / 350, 4) for i in range(8)]
    best = {}
    for i, m in enumerate(METRICS):
        vals = {k: cw[k][i] for k in cw}
        b = min(vals.values()) if m in LOWER_BETTER else max(vals.values())
        best[m] = [k for k, v in vals.items() if v == b]
    s3b[name] = {"countweighted": cw, "best_model_per_metric": best,
                 "iec_best_count_of_8": sum("IEC" in v for v in best.values())}
res["S3b_countweighted"] = s3b

# 그래프용: 범주별 CEC
res["S3c_cec_by_category"] = {name: {mdl: {k: row(T[mdl][k])[0][0] for k in ("all", "top", "lower", "dress")} for mdl in T} for name, T in (("flat", T8), ("nonflat", T9))}

# ---- S4: 표 3 사람 평가 ----
def wilson(p, n, z=1.959964):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]

s4 = {"chance_top1_top3_top5_of_8": [1 / 8, 3 / 8, 5 / 8],
      "table3": {"Direct": [0.30, 0.80, 1.0], "RaR": [0.30, 0.90, 1.0], "CEC": [0.60, 1.0, 1.0]},
      "n25_top1_030_is_integer": (0.30 * 25).is_integer(),
      "possible_n_for_all_table_values_to_be_integer": [n for n in range(5, 101) if all(abs(p * n - round(p * n)) < 1e-9 for p in (0.30, 0.60, 0.80, 0.90))][:8]}
for n in (10, 20, 25, 50):
    ent = {"n": n}
    for k, p in (("CEC", 0.60), ("Direct", 0.30), ("RaR", 0.30)):
        ent[f"wilson_top1_{k}"] = wilson(p, n)
    kc = round(0.6 * n)
    ent["binom_p_CEC_top1_vs_chance_1of8"] = float(stats.binomtest(kc, n, 1 / 8, alternative="greater").pvalue)
    kd = round(0.3 * n) if (0.3 * n).is_integer() else math.floor(0.3 * n)
    # 짝 비교(같은 25개 표본에 세 선택기 적용)에서 가장 유리한 경우: Direct가 맞힌 표본이 모두 CEC도 맞힌 경우
    b, c = kc - kd, 0
    ent["mcnemar_exact_best_case_p_CEC_vs_Direct"] = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    ent["fisher_unpaired_p_CEC_vs_Direct"] = float(stats.fisher_exact([[kc, n - kc], [kd, n - kd]])[1])
    s4[f"n={n}"] = ent
res["S4_human_study"] = s4

# ---- S5: 벤치마크 차이의 표본 오차(± 해석 불명 → 양 끝 가정) ----
def zp(d, s1_, s2_, n, rho):
    se = math.sqrt(max(s1_ ** 2 + s2_ ** 2 - 2 * rho * s1_ * s2_, 1e-12) / n)
    z = d / se
    return z, 2 * stats.norm.sf(abs(z))

comps = []
for ref, T in (("flat", T8), ("nonflat", T9)):
    for other in ("RaR", "Direct", "Baseline"):
        for i, m in enumerate(METRICS):
            a, sa = row(T["IEC"]["all"])[i]
            b, sb = row(T[other]["all"])[i]
            comps.append((ref, other, m, a - b, sa, sb))
for i, m in enumerate(METRICS):
    a, sa = row(T9["IEC"]["all"])[i]
    b, sb = IEC_NOGC_NF[i]
    comps.append(("nonflat", "IEC_w/o_GC", m, a - b, sa, sb))
settings = {"conservative_n350_rho0": (350, 0.0), "mid_n350_rho0.5": (350, 0.5), "optimistic_n2800_rho0.8": (2800, 0.8)}
s5 = {}
for sname, (n, rho) in settings.items():
    rows_ = []
    for ref, other, m, d, sa, sb in comps:
        z, p = zp(d, sa, sb, n, rho)
        good = (d < 0) if m in LOWER_BETTER else (d > 0)
        rows_.append({"ref": ref, "vs": other, "metric": m, "diff": round(d, 4), "z": round(z, 2), "p": p, "iec_favored": bool(good)})
    # Holm (전체 비교 집합)
    order = np.argsort([r["p"] for r in rows_])
    mtot = len(rows_)
    holm_sig = set()
    for rank, idx in enumerate(order):
        if rows_[idx]["p"] <= 0.05 / (mtot - rank):
            holm_sig.add(int(idx))
        else:
            break
    for i, r in enumerate(rows_):
        r["holm_sig"] = i in holm_sig
    summ = {}
    for other in ("RaR", "Direct", "Baseline", "IEC_w/o_GC"):
        for ref in ("flat", "nonflat"):
            sub = [r for r in rows_ if r["vs"] == other and r["ref"] == ref]
            if sub:
                summ[f"{other}/{ref}"] = {"n_cells": len(sub), "iec_favored": sum(r["iec_favored"] for r in sub),
                                         "holm_sig_and_favored": sum(r["holm_sig"] and r["iec_favored"] for r in sub),
                                         "p<0.05_unadj_and_favored": sum(r["p"] < 0.05 and r["iec_favored"] for r in sub)}
    s5[sname] = {"n_comparisons": mtot, "summary": summ,
                 "CEC_rows": [r for r in rows_ if r["metric"] == "CEC"]}
res["S5_benchmark_noise"] = s5

# ---- S5b: "RaR는 Direct보다도 나쁘다"(§4.1)의 CEC 차이 ----
s5b = {}
for ref, T in (("flat", T8), ("nonflat", T9)):
    a, sa = row(T["RaR"]["all"])[0]
    b, sb = row(T["Direct"]["all"])[0]
    for sname, (n, rho) in settings.items():
        z, p = zp(a - b, sa, sb, n, rho)
        s5b[f"{ref}/{sname}"] = {"diff_RaR_minus_Direct": round(a - b, 3), "z": round(z, 2), "p": float(p)}
res["S5b_RaR_vs_Direct_CEC"] = s5b

# ---- S6: 표 5/10 (Qwen 판정자) 엄밀한 순서 ----
cols = METRICS
s6 = {"IEC_vs_Direct_all": {}, "IEC_vs_RaR_all": {}}
for i, m in enumerate(cols):
    a, d, r = T10_ALL["IEC"][i], T10_ALL["Direct"][i], T10_ALL["RaR"][i]
    def rel(x, y):
        if abs(x - y) < 1e-9:
            return "tie"
        return "IEC better" if ((x < y) if m in LOWER_BETTER else (x > y)) else "IEC worse"
    s6["IEC_vs_Direct_all"][m] = rel(a, d)
    s6["IEC_vs_RaR_all"][m] = rel(a, r)
    s6.setdefault("Direct_vs_RaR_all", {})[m] = rel(d, r) if False else ("tie" if abs(d - r) < 1e-9 else ("Direct better" if ((d < r) if m in LOWER_BETTER else (d > r)) else "Direct worse"))
s6["strict_wins_IEC_over_Direct"] = sum(v == "IEC better" for v in s6["IEC_vs_Direct_all"].values())
s6["ties_IEC_Direct"] = sum(v == "tie" for v in s6["IEC_vs_Direct_all"].values())
# 범주별(top/lower/dress) IEC가 Direct·RaR보다 나쁜 칸
worse = []
for cat in ("top", "lower", "dress"):
    for i, m in enumerate(cols):
        iv = T10_CAT["IEC"][cat][i]
        for other in ("Direct", "RaR"):
            ov = T10_CAT[other][cat][i]
            if ((iv > ov) if m in LOWER_BETTER else (iv < ov)):
                worse.append(f"{cat}/{m} vs {other}: IEC {iv} vs {ov}")
s6["IEC_worse_cells_by_category"] = worse
s6["IEC_worse_cells_count_of_48"] = len(worse)
s6["rub_range_qwen_vs_gpt5"] = {"qwen_rub_baseline_to_best": [T10_ALL["Baseline"][1], max(v[1] for v in T10_ALL.values())],
                                 "gpt5_rub_baseline_to_best": [0.811, 0.883]}
res["S6_qwen_judge"] = s6

# ---- S7: 표 6 재집계 ----
def t6_count(rows_keep, label):
    wins, tie, notwin = [], [], []
    for j, c in enumerate(T6_COLS):
        vals = {k: T6[k][j] for k in rows_keep if T6[k][j] is not None}
        best = min(vals.values()) if c in T6_LOWER else max(vals.values())
        w = [k for k, v in vals.items() if abs(v - best) < 1e-12]
        if "IEC" in w:
            (tie if len(w) > 1 else wins).append(c)
        else:
            notwin.append(f"{c}: {w[0]} {best}")
    return {"set": label, "iec_best_strict": wins, "iec_tied_best": tie, "iec_not_best": notwin, "count_best_incl_ties": len(wins) + len(tie)}

ext = ["CatVTON", "CatV2TON", "CAT-DM", "IDM-VTON", "OOTDiffusion", "OmniVTON"]
res["S7_table6"] = {
    "vs_external_six_plus_IEC": t6_count(ext + ["IEC"], "외부 SFT 6개 + IEC"),
    "vs_all_rows": t6_count(list(T6), "표 6의 모든 행(우리 Direct, RaR 포함)"),
    "direct_vs_iec_cells": {c: {"Direct": T6["Direct"][j], "IEC": T6["IEC"][j]} for j, c in enumerate(T6_COLS)},
    "direct_better_than_iec_count": sum(((T6["Direct"][j] < T6["IEC"][j]) if c in T6_LOWER else (T6["Direct"][j] > T6["IEC"][j])) for j, c in enumerate(T6_COLS)),
    "iec_better_than_direct_count": sum(((T6["Direct"][j] > T6["IEC"][j]) if c in T6_LOWER else (T6["Direct"][j] < T6["IEC"][j])) for j, c in enumerate(T6_COLS)),
}

# ---- S8: 판정 호출 수 ----
K = 12
res["S8_judge_calls_per_group"] = {"K": K, "IEC": K, "Direct": K, "RaR_paper_counts": 2 * K,
                                    "RaR_rubric_shared_per_pair": K + 1,
                                    "paper_claimed_ratio": 2.0, "shared_rubric_ratio": round((K + 1) / K, 3)}

# ---- S9: 그룹 보정(식 3-4)의 결정적 성질 ----
def calib(R, floor=0.05, alpha=1.0, eps=1e-6):
    R = np.asarray(R, float)
    med = np.median(R)
    mad = np.median(np.abs(R - med))
    z = (R - med) / (1.4826 * mad + eps)
    return floor + (1 - floor) * expit(alpha * z), z

def grpo_adv(R):
    R = np.asarray(R, float)
    return (R - R.mean()) / (R.std() + 1e-12)

g1 = np.array([0.20, 0.35, 0.50, 0.52, 0.55, 0.58, 0.60, 0.64, 0.70, 0.75, 0.80, 0.85])
c1, z1 = calib(g1)
inv = bool(np.all(np.argsort(g1) == np.argsort(c1)))
shift = calib(3.0 * g1 + 7.0)[0]
# 보정이 보상 점수 간격(순위만이 아니라)을 얼마나 바꾸나: GRPO 어드밴티지 비교
g2 = np.array([0.70, 0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77, 0.78, 0.79, 0.80, 0.05])  # 한 후보가 크게 나쁨
c2, z2 = calib(g2)
# MAD = 0: 12개 중 7개가 같은 점수
g3 = np.array([0.80] * 7 + [0.60, 0.70, 0.85, 0.90, 0.95])
c3, z3 = calib(g3)
res["S9_group_calibration"] = {
    "order_preserved_g1": inv,
    "affine_invariance_max_abs_diff": float(np.abs(shift - c1).max()),
    "g1_calibrated": [round(float(x), 4) for x in c1],
    "g1_adv_raw": [round(float(x), 3) for x in grpo_adv(g1)],
    "g1_adv_after": [round(float(x), 3) for x in grpo_adv(c1)],
    "outlier_group_raw_adv_of_outlier": round(float(grpo_adv(g2)[-1]), 3),
    "outlier_group_adv_after_calib_of_outlier": round(float(grpo_adv(c2)[-1]), 3),
    "outlier_group_adv_of_best_raw_vs_after": [round(float(grpo_adv(g2)[10]), 3), round(float(grpo_adv(c2)[10]), 3)],
    "mad0_group_raw": g3.tolist(),
    "mad0_calibrated_eps1e-6": [round(float(x), 4) for x in c3],
    "mad0_distinct_levels": int(len(set(np.round(c3, 6)))),
    "note": "eps 값은 논문에 없다(식 3의 ε). 1e-6으로 가정.",
}

# ---- S10: 식 (20) 문면대로의 EEC 축 점수 R_a = (1/|E|) sum w_k ----
def eq20(ws):
    return float(np.mean(ws)) if len(ws) else None  # |E|=0이면 0으로 나눔(정의되지 않음)

res["S10_eq20_as_printed"] = {
    "zero_errors": eq20([]),
    "one_major(w=1)": eq20([1.0]),
    "seventeen_major": eq20([1.0] * 17),
    "one_major_plus_three_minor(w=0.1)": round(eq20([1.0, 0.1, 0.1, 0.1]), 4),
    "reward_one_axis_1_minus_Ra": {"one_major": round(1 - eq20([1.0]), 4), "one_major_plus_three_minor": round(1 - eq20([1.0, 0.1, 0.1, 0.1]), 4)},
    "note": "식 (20)은 오류 수가 아니라 오류당 평균 가중치다. 오류를 더해도(부차 오류 추가) 보상이 올라가고 0건은 정의되지 않는다. 그림 9의 EEC 보상(0건 1.000, 17건 0.000)과 맞지 않으므로 구현은 식 (2)의 g(합)일 가능성이 크다(추정).",
}

json.dump(res, open(os.path.join(HERE, "recompute_results.json"), "w"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("wrote recompute_results.json")
