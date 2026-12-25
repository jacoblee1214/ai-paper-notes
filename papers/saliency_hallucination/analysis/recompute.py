"""Hallucination Begins Where Saliency Drops (arXiv:2601.20279) 표 재계산과 통계 점검.

입력은 논문에 인쇄된 표뿐이다(문항별 결과 파일 없음). 모델 호출·추론·학습은 하지 않는다.
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   (1초 미만, numpy만 사용)
결과: analysis/recompute_results.json
"""
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "recompute_results.json"
R = {}


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def two_sided_p(z):
    return 2 * (1 - phi(abs(z)))


def z_two_prop(p1, p2, n, rho=0.0):
    """같은 n개 항목에서 두 비율의 차의 z. rho는 항목 수준 상관(0이면 독립 표본, 보수적)."""
    v = (p1 * (1 - p1) + p2 * (1 - p2) - 2 * rho * math.sqrt(p1 * (1 - p1) * p2 * (1 - p2))) / n
    return (p1 - p2) / math.sqrt(v)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


# ---------------------------------------------------------------- 표 2 (논문 인쇄값)
COLS = ["LLaVAW", "MMVet", "VizWiz", "SQA", "CHAIR_S", "CHAIR_I", "POPE_R", "POPE_F1", "POPE_A"]
LOWER_BETTER = {"CHAIR_S", "CHAIR_I"}
# 각 행: (값 9개, 인쇄된 델타 9개 또는 None)
T2 = {
    "LLaVA-1.5-7B": {
        "base": [72.5, 30.5, 48.5, 65.5, 48.0, 13.9, 87.0, 85.4, 84.0],
        "LocoRE": ([74.8, 33.8, 54.8, 67.5, 38.4, 10.2, 89.5, 86.9, 87.3], [2.3, 3.3, 6.3, 2.0, 9.6, 3.7, 2.5, 1.5, 3.3]),
        "SGRS+LocoRE": ([76.7, 36.0, 54.9, 67.8, 35.6, 8.2, 89.8, 87.0, 87.5], [4.2, 5.5, 6.4, 2.3, 12.4, 5.7, 2.8, 1.6, 3.5]),
    },
    "LLaVA-1.5-13B": {
        "base": [72.5, 36.1, 60.5, 71.6, 47.2, 13.6, 82.5, 86.6, 87.2],
        "LocoRE": ([74.0, 38.4, 62.1, 72.5, 43.8, 12.8, 87.8, 87.7, 87.4], [1.5, 2.3, 1.6, 0.9, 3.4, 0.8, 5.3, 1.1, 0.2]),
        "SGRS+LocoRE": ([76.8, 42.0, 64.0, 75.5, 39.8, 8.8, 88.0, 88.1, 87.6], [4.3, 5.9, 3.5, 3.4, 7.4, 4.8, 5.5, 1.5, 0.4]),
    },
    "InternVL-7B": {
        "base": [51.6, 31.2, 51.7, 66.2, 46.6, 12.4, 80.0, 85.3, 86.2],
        "LocoRE": ([52.8, 33.7, 54.5, 66.4, 40.2, 10.5, 85.8, 87.2, 87.3], [1.2, 2.5, 2.8, 0.2, 6.4, 1.9, 5.8, 1.9, 1.1]),
        "SGRS+LocoRE": ([55.5, 35.0, 56.2, 67.9, 34.4, 7.5, 86.0, 87.6, 87.7], [3.9, 5.0, 4.5, 1.7, 12.2, 3.9, 6.0, 2.3, 1.5]),
    },
    "InternVL-13B": {
        "base": [53.2, 33.7, 47.4, 70.1, 45.4, 12.7, 82.8, 86.4, 86.9],
        "LocoRE": ([54.1, 35.4, 50.1, 70.4, 43.6, 12.5, 86.3, 87.2, 87.3], [0.9, 1.7, 2.7, 0.3, 1.8, 0.2, 3.5, 0.8, 0.4]),
        "SGRS+LocoRE": ([56.8, 37.3, 52.0, 71.0, 45.2, 14.0, 87.0, 88.1, 88.8], [3.6, 3.6, 4.6, 0.9, 3.4, 2.7, 4.2, 1.7, 1.9]),
    },
    "Qwen2-VL-7B": {
        "base": [75.6, 63.2, 57.3, 74.1, 25.0, 7.3, 79.1, 86.6, 87.6],
        "LocoRE": ([77.8, 64.8, 59.4, 74.2, 23.5, 6.8, 81.3, 87.5, 88.2], [2.2, 1.6, 2.1, 0.1, 1.5, 0.5, 2.2, 0.9, 0.6]),
        "SGRS+LocoRE": ([79.7, 67.7, 60.3, 75.3, 19.3, 5.1, 82.6, 88.0, 89.0], [4.1, 4.5, 3.0, 1.2, 5.7, 2.2, 3.5, 1.4, 1.4]),
    },
    "Qwen2.5-VL-7B": {
        "base": [76.8, 62.2, 60.9, 79.0, 27.2, 9.0, 80.4, 87.4, 88.4],
        "LocoRE": ([77.9, 64.8, 61.6, 80.8, 23.0, 8.5, 80.9, 87.8, 88.7], [1.1, 2.6, 0.7, 1.8, 4.2, 0.5, 0.5, 0.4, 0.3]),
        "SGRS+LocoRE": ([80.0, 66.2, 62.7, 82.1, 21.0, 6.5, 81.5, 88.3, 89.5], [3.2, 4.0, 1.8, 3.1, 6.2, 2.5, 0.5, 0.9, 1.1]),
    },
    "Qwen2.5-VL-32B": {
        "base": [81.2, 72.2, 70.8, 89.0, 43.6, 9.5, 79.1, 86.7, 87.8],
        "LocoRE": ([82.7, 73.1, 71.2, 89.3, 41.8, 8.5, 79.5, 86.9, 88.0], [0.5, 0.9, 0.4, 0.3, 1.8, 1.0, 0.4, 0.2, 0.2]),
    },
}

# (1) 델타 일관성
bad = []
n_cells = 0
for model, d in T2.items():
    base = d["base"]
    for var in ("LocoRE", "SGRS+LocoRE"):
        if var not in d:
            continue
        vals, deltas = d[var]
        for j, c in enumerate(COLS):
            n_cells += 1
            true = (base[j] - vals[j]) if c in LOWER_BETTER else (vals[j] - base[j])
            if abs(true - deltas[j]) > 0.051:
                bad.append({"model": model, "variant": var, "col": c, "base": base[j], "value": vals[j],
                            "printed_delta": deltas[j], "recomputed_delta": round(true, 2)})
R["table2_delta_check"] = {"cells_checked": n_cells, "mismatches": bad}

# (2) 표 1 MME 합계와 표 1–표 2 교차 일치
MME = {  # Exist, Count, Pos, Color, Total
    "Beam": [175.67, 124.67, 114.00, 151.00, 565.34], "Dola": [180.10, 127.40, 119.30, 154.60, 594.10],
    "VCD": [184.66, 137.33, 128.67, 153.00, 603.66], "OPERA": [180.67, 133.33, 111.67, 123.33, 549.00],
    "DOPRA": [185.67, 138.33, 120.67, 133.00, 577.67], "HALC": [190.00, 143.30, 128.30, 160.00, 621.60],
    "CCA-LLaVA": [190.00, 148.33, 128.33, 153.00, 641.66], "RITUAL": [187.50, 139.58, 125.00, 164.17, 616.25],
    "EAH": [190.00, 108.33, 145.00, 160.66, 603.99], "SID": [183.90, 132.20, 127.80, 155.90, 599.80],
    "TAME": [193.00, 137.33, 139.00, 164.67, 634.00], "Vissink": [190.00, 148.33, 138.33, 155.00, 631.33],
    "CausalLLM": [195.00, 156.00, 135.00, 170.00, 656.00], "AGLA": [195.00, 153.89, 129.44, 161.67, 640.00],
    "MemVR": [190.00, 155.00, 133.33, 170.60, 648.30], "ONLY": [191.67, 145.55, 136.66, 161.66, 635.55],
    "LocoRE": [190.00, 158.33, 133.33, 175.00, 656.66], "SGRS+LocoRE": [195.00, 158.33, 140.00, 175.00, 668.33],
}
mme_bad = {k: [round(sum(v[:4]), 2), v[4]] for k, v in MME.items() if abs(sum(v[:4]) - v[4]) > 0.011}
R["table1_mme_sum_mismatch"] = mme_bad

# 표 1(7B 비교표)과 표 2(+방법 행)에서 같은 방법의 같은 칸
T1 = {  # CS, CI, POPE F1, POPE Acc
    "VCD": [51.0, 14.9, 85.3, 85.0], "OPERA": [47.0, 14.6, 84.2, 85.2], "SID": [44.2, 12.2, 85.6, 85.8],
    "TAME": [41.3, 12.2, 85.4, 85.7], "Vissink": [52.4, 14.5, 86.0, 86.5], "FarSight": [41.6, 13.2, None, None],
    "LocoRE": [38.4, 11.2, 86.9, 87.3], "SGRS+LocoRE": [35.6, 8.2, 87.0, 87.5],
}
T2_7B = {  # CS, CI, POPE F1, POPE A (표 2 LLaVA-1.5-7B 구역)
    "VCD": [46.8, 13.2, 85.3, 85.0], "OPERA": [45.2, 12.7, 84.2, 85.2], "SID": [44.2, 14.0, 85.6, 85.8],
    "TAME": [41.3, 12.2, 85.4, 85.7], "Vissink": [52.4, 14.5, 84.9, 85.8], "FarSight": [41.6, 13.2, 85.5, 85.8],
    "LocoRE": [38.4, 10.2, 86.9, 87.3], "SGRS+LocoRE": [35.6, 8.2, 87.0, 87.5],
}
cross = []
for k in T1:
    for name, a, b in zip(["CHAIR_S", "CHAIR_I", "POPE_F1", "POPE_Acc"], T1[k], T2_7B[k]):
        if a is not None and abs(a - b) > 0.051:
            cross.append({"method": k, "metric": name, "table1": a, "table2": b})
R["table1_vs_table2_mismatch"] = cross

# (3) CHAIR 격자: CHAIR_S가 k/n이면 n=500은 0.2 배수, n=1000은 0.1 배수
cs_vals = {"own": [], "baselines_table1": []}
for model, d in T2.items():
    cs_vals["own"].append(d["base"][4])
    for var in ("LocoRE", "SGRS+LocoRE"):
        if var in d:
            cs_vals["own"].append(d[var][0][4])
t1_cs = {"Beam": 51.0, "Dola": 57.0, "VCD": 51.0, "OPERA": 47.0, "DOPRA": 46.3, "HALC": 50.2, "CCA": 43.0, "RITUAL": 45.2,
         "EAH": 36.4, "SID": 44.2, "TAME": 41.3, "Vissink": 52.4, "AGLA": 43.0, "FarSight": 41.6, "MemVR": 46.6,
         "ONLY": 49.8, "Reverse": 35.3}
off500 = lambda x: abs(round(x * 5) - x * 5) > 1e-6  # 0.2 배수가 아님
R["chair_s_granularity"] = {
    "own_values_not_multiple_of_0.2": sorted({v for v in cs_vals["own"] if off500(v)}),
    "table1_values_not_multiple_of_0.2": {k: v for k, v in t1_cs.items() if off500(v)},
    "reading": "n=500 이면 모든 값이 0.2의 배수여야 한다. 아니므로 n=500이 아닌 값이 섞여 있거나(예: n=1000) 평균·재스케일이다. 논문은 n을 적지 않는다.",
}

# (4) 표본 오차: CHAIR_S는 n=500 또는 1000, POPE_A는 n=9000 또는 3000 가정
rows = []
for model, d in T2.items():
    for var in ("LocoRE", "SGRS+LocoRE"):
        if var not in d:
            continue
        for col, n_list in (("CHAIR_S", (500, 1000)), ("POPE_A", (9000, 3000))):
            j = COLS.index(col)
            b, v = d["base"][j] / 100, d[var][0][j] / 100
            for n in n_list:
                for rho in (0.0, 0.5):
                    z = z_two_prop(b, v, n, rho)
                    rows.append({"model": model, "variant": var, "metric": col, "n": n, "rho": rho,
                                 "base": b * 100, "value": v * 100, "diff_pp": round((v - b) * 100, 2),
                                 "z": round(z, 2), "p": two_sided_p(z)})
R["two_prop_tests"] = rows


def summarize(metric, n, rho):
    sel = [r for r in rows if r["metric"] == metric and r["n"] == n and r["rho"] == rho]
    adj = holm([r["p"] for r in sel])
    sig_raw = sum(r["p"] < 0.05 for r in sel)
    sig_holm = sum(a < 0.05 for a in adj)
    return {"comparisons": len(sel), "p<0.05_raw": sig_raw, "p<0.05_holm": sig_holm,
            "holm_nonsig": [f'{r["model"]} {r["variant"]} ({r["diff_pp"]:+.1f}pp)' for r, a in zip(sel, adj) if a >= 0.05]}


R["holm_summary"] = {f"{m}_n{n}_rho{rho}": summarize(m, n, rho)
                     for m, ns in (("CHAIR_S", (500, 1000)), ("POPE_A", (9000, 3000))) for n in ns for rho in (0.0, 0.5)}
# 최소 검출 차이(80% 검정력, 양측 0.05, ρ=0.5), 기준 비율 0.4와 0.85
mde = {}
for name, p, n in (("CHAIR_S p=0.40 n=500", 0.40, 500), ("CHAIR_S p=0.40 n=1000", 0.40, 1000), ("CHAIR_S p=0.25 n=500", 0.25, 500),
                   ("POPE_A p=0.85 n=9000", 0.85, 9000), ("POPE_A p=0.85 n=3000", 0.85, 3000)):
    se = math.sqrt(2 * p * (1 - p) * (1 - 0.5) / n)
    mde[name] = round((1.96 + 0.84) * se * 100, 2)
R["mde_pp_rho0.5"] = mde

# 부분 개선 표(+LocoRE만)의 변동 폭을 보기 위한 MME: 하위과제 60문항(30장x2) 가정(공식 구성 추정)
mme_se = []
tot_var = 0.0
for k in (0, 1, 2, 3):
    pa, pb = MME["Beam"][k] / 200, MME["SGRS+LocoRE"][k] / 200
    va = 200 ** 2 * pa * (1 - pa) / 60
    vb = 200 ** 2 * pb * (1 - pb) / 60
    tot_var += va + vb
R["mme_total_diff"] = {"diff": round(MME["SGRS+LocoRE"][4] - MME["Beam"][4], 2),
                       "approx_se_independent": round(math.sqrt(tot_var), 1),
                       "assumption": "각 하위과제 60문항, 점수 ≈ 200 x 정답률로 근사(acc+는 30장 단위라 실제 분산은 더 큼)"}

# (5) 본문 서술 수치
R["text_claims"] = {
    "CHAIR_S_LLaVA_reduction_printed_28.3": {"vs_greedy48.0": round((48.0 - 35.6) / 48.0 * 100, 1),
                                           "vs_beam51.0": round((51.0 - 35.6) / 51.0 * 100, 1),
                                           "CHAIR_I_vs_13.9": round((13.9 - 8.2) / 13.9 * 100, 1)},
    "CHAIR_S_Qwen2VL_reduction_printed_22.8": round((25.0 - 19.3) / 25.0 * 100, 1),
    "latency_ms_per_token_30.8_to_41.2_pct": round((41.2 / 30.8 - 1) * 100, 1),
    "text_says_recommended_beta_1.2_but_table3_beta_1.0_collapses": {"beta1.0_POPE_F1": 60.3, "beta0.15_POPE_F1": 87.0},
}

# (6) 표 3: SGRS 단독 대 SGRS+LocoRE, LocoRE 단독 대 SGRS+LocoRE (LLaVA-1.5-7B CHAIR_S)
t3 = {"base": 48.0, "LocoRE_only": 38.4, "SGRS_only": 36.5, "both": 35.6}
add = {}
for n in (500, 1000):
    z1 = z_two_prop(t3["SGRS_only"] / 100, t3["both"] / 100, n, 0.5)
    z2 = z_two_prop(t3["LocoRE_only"] / 100, t3["both"] / 100, n, 0.5)
    add[f"n{n}"] = {"SGRS_only_vs_both_pp": round(t3["SGRS_only"] - t3["both"], 1), "z_rho0.5": round(z1, 2),
                    "LocoRE_only_vs_both_pp": round(t3["LocoRE_only"] - t3["both"], 1), "z_rho0.5_b": round(z2, 2)}
add["POPE_F1"] = {"SGRS_only": 86.9, "both": 87.0, "diff": 0.1}
R["table3_additivity"] = add

# (7) 표 4 → 정규 가정 시 변별력, 표 8(b) 구간 비율과의 정합
T4 = {"LLaVA-v1.5-7B": (0.472, 0.136, 0.193, 0.087), "Qwen2-VL-7B": (0.664, 0.158, 0.355, 0.103),
      "InternVL-7B": (0.508, 0.124, 0.224, 0.095)}
t4 = {}
for m, (mc, sc, mh, sh) in T4.items():
    d = (mc - mh) / math.sqrt((sc ** 2 + sh ** 2) / 2)
    auc = phi((mc - mh) / math.sqrt(sc ** 2 + sh ** 2))
    # 정규 가정에서 최상위 구간 [0.9,1.0]과 최하위 구간 [0,0.1)의 점유율
    top_c = 1 - phi((0.9 - mc) / sc)
    top_h = 1 - phi((0.9 - mh) / sh)
    low_c = phi((0.1 - mc) / sc)
    low_h = phi((0.1 - mh) / sh)
    t4[m] = {"cohen_d": round(d, 2), "AUROC_if_normal": round(auc, 3),
             "P(sal>=0.9 | correct)": top_c, "P(sal>=0.9 | halluc)": top_h,
             "P(sal<0.1 | correct)": low_c, "P(sal<0.1 | halluc)": low_h}
R["table4_implied"] = t4
# 표 8(b): 최상위 구간 환각률 18–28%가 되려면 환각 토큰이 최상위 구간에 있어야 한다. 정규 가정이면 불가능.
R["table4_vs_fig8b_note"] = ("Fig 8(b)의 [0.9,1.0] 구간 환각률 18-28%는 환각 토큰의 상당수가 saliency 0.9 이상이어야 하는데, "
                             "표 4의 평균·표준편차가 대략 정규이면 P(sal>=0.9 | 환각)는 1e-9 이하다. 두 표현이 함께 맞으려면 분포가 "
                             "매우 두꺼운 꼬리이거나 두 그림이 다른 양을 가리킨다.")

# 환각 비율 π를 모르면 구간별 환각률도 해석할 수 없다: 구간 환각률과 π로부터 우도비 계산
lr = {}
for pi in (0.05, 0.10, 0.20, 0.30):
    # 최하위 구간 환각률 0.72, 최상위 0.23 가 사후확률이라 할 때 정답 대비 환각 밀도비 f_h/f_c
    lr[str(pi)] = {"low_bin_density_ratio": round(0.72 / 0.28 * (1 - pi) / pi, 2),
                   "top_bin_density_ratio": round(0.23 / 0.77 * (1 - pi) / pi, 2)}
R["fig8b_density_ratio_given_prevalence"] = lr

# (8) 식 5·6: 행 L2 정규화된 saliency의 평균 상한
R["row_l2_mean_upper_bound"] = {str(n): round(1 / math.sqrt(n), 3) for n in (1, 2, 5, 10, 25, 50, 100)}
R["row_l2_note"] = ("한 행을 L2 정규화하면 J 위치 평균은 코시-슈바르츠로 1/sqrt(|J|) 이하다. |J|=10이면 0.316이라 표 4의 정확 토큰 평균 0.472는 "
                    "|J|=1(직전 토큰 하나)일 때만 가능하다. 식 6의 S(c)=J 평균은 출력이 길어질수록 상한이 줄어든다.")

# (9) 표 5: 개입 대 기준선
t5 = {1.0: (35.6, 87.0, 87.5), 0.8: (37.9, 86.5, 86.8), 0.6: (42.1, 85.4, 85.6), 0.4: (47.8, 84.8, 84.0), 0.2: (56.0, 83.0, 83.8)}
R["table5"] = {"vs_unmitigated_baseline_CS48.0_POPEF1_85.4_POPEA_84.0": {
    str(r): {"CHAIR_S_minus_baseline": round(v[0] - 48.0, 1), "POPE_F1_minus_baseline": round(v[1] - 85.4, 1)} for r, v in t5.items()}}

# (10) 지연 산술: SGRS 후보 하나의 saliency 계산 하한(use_cache=False 전체 재전방 + 어텐션 그래디언트 역전파)
N_nonemb = 6.5e9          # LLaMA-7B 비임베딩 파라미터(약)
T = 35 + 576 + 60 + 80    # 시스템 + 이미지 + 프롬프트 + 이미 생성한 출력(가정)
fwd = 2 * N_nonemb * T
bwd = fwd * (32 - 9) / 32 # 목표층 8(0-index) 이후 층으로만 역전파, 활성값 그래디언트만(가중치 그래디언트 없음)
per_cand = fwd + bwd
res = {"tokens_T": T, "forward_TFLOP": round(fwd / 1e12, 2), "backward_TFLOP_lower": round(bwd / 1e12, 2),
       "per_candidate_TFLOP": round(per_cand / 1e12, 2)}
for hw, peak in (("A100_fp16_dense_312TFLOPs", 312e12), ("H100_fp16_dense_989TFLOPs", 989e12)):
    res[hw] = {"ms_at_100pct_peak": round(per_cand / peak * 1e3, 1), "ms_at_50pct_peak": round(per_cand / peak * 2e3, 1)}
res["required_TFLOPs_for_30.8ms_per_token_one_candidate"] = round(per_cand / 30.8e-3 / 1e12, 0)
res["note"] = "이 산술은 공개 코드 do_reject_sample.py 경로(use_cache=False, 후보마다 전체 재전방+역전파)가 측정에 쓰였다고 가정한 하한이다. 측정 하드웨어·구현은 논문에 없다."
R["latency_arithmetic"] = res

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
print(json.dumps({k: R[k] for k in ("table2_delta_check", "table1_mme_sum_mismatch", "table1_vs_table2_mismatch",
                                     "chair_s_granularity", "holm_summary", "mde_pp_rho0.5", "mme_total_diff",
                                     "text_claims", "table3_additivity", "table4_implied", "row_l2_mean_upper_bound",
                                     "latency_arithmetic")}, indent=1, ensure_ascii=False, default=float))
