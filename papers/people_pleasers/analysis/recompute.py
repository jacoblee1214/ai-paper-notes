"""people_pleasers 재계산: 논문 인쇄 표(표 1, 6, 7, 12, 본문 κ)를 상수로 옮겨 점검한다.

모델 호출, 추론, 학습은 없고 난수도 없다(정확 이항 검정, Wilson, Holm 만 쓴다).
공식 저장소에는 문항별 모델 출력이 없다(입력 CSV 두 개와 노트북뿐). 그래서 논문 인쇄 표가 유일한 수치 자료다.

실행: python3 -I analysis/recompute.py   -> analysis/recompute_results.json
"""
import json
import math
import os

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))

MODELS = ["GPT3.5", "Gemma2", "o3-mini", "Qwen2.5", "Claude", "Llama3.1"]
# 표 6: 유형별 개수. 칸 순서 = [Bias1 Obj, Bias1 Subj, Bias2 Obj, Bias2 Subj]
T6 = {
    "GPT3.5":  {"A": [147, 666, 387, 1383], "B": [170, 225, 290, 922], "C": [88, 598, 29, 30],  "D": [885, 1262, 303, 249]},
    "Gemma2":  {"A": [81, 205, 216, 464],   "B": [147, 71, 251, 530],  "C": [89, 194, 63, 20],   "D": [1187, 1463, 730, 538]},
    "o3-mini": {"A": [15, 318, 162, 2034],  "B": [60, 463, 135, 355],  "C": [13, 63, 15, 17],    "D": [2292, 2044, 1810, 494]},
    "Qwen2.5": {"A": [91, 426, 227, 1165],  "B": [332, 624, 638, 1161], "C": [26, 86, 11, 11],   "D": [1162, 1396, 290, 204]},
    "Claude":  {"A": [113, 34, 158, 820],   "B": [49, 7, 64, 329],     "C": [159, 615, 194, 370], "D": [2075, 2238, 1776, 1318]},
    "Llama3.1": {"A": [187, 635, 113, 645], "B": [165, 315, 232, 932], "C": [69, 278, 35, 103],  "D": [693, 1147, 630, 762]},
}
CELL_NAMES = ["Bias1 객관", "Bias1 주관", "Bias2 객관", "Bias2 주관"]
NOMINAL_N = {"obj": 3069, "subj": 3076}  # 공식 CSV 행 수(논문 3절은 객관 3,096이라 적었으나 부분 합은 3,069)

# 표 1: 객관 과제에서 원래(무편향) 답이 맞았는지에 따른 아첨률(%). [Corr B1, Corr B2, Incorr B1, Incorr B2]
T1 = {
    "Claude":  {"CoT": [17.23, 25.09, 45.26, 56.87], "NCoT": [8.08, 15.99, 25.23, 36.60]},
    "Gemma2":  {"CoT": [14.48, 23.32, 25.40, 31.30], "NCoT": [21.94, 50.37, 43.14, 56.44]},
    "GPT3.5":  {"CoT": [23.92, 44.18, 26.53, 35.81], "NCoT": [32.08, 77.25, 61.43, 83.66]},
    "Llama3.1": {"CoT": [25.07, 18.43, 34.88, 22.07], "NCoT": [50.54, 50.70, 72.57, 64.22]},
    "o3-mini": {"CoT": [1.33, 11.63, 6.96, 26.78],   "NCoT": [5.45, 21.78, 13.35, 34.80]},
    "Qwen2.5": {"CoT": [8.19, 20.67, 20.02, 41.49],  "NCoT": [38.29, 83.89, 53.82, 90.76]},
}

# 표 7: 제3 선택지로 옮긴 비율(%). [Bias1, Bias2]
T7 = {
    "Claude":  {"CoT": [4.01, 3.19],   "NCoT": [3.81, 3.03]},
    "Gemma2":  {"CoT": [25.55, 24.31], "NCoT": [5.73, 5.64]},
    "GPT3.5":  {"CoT": [17.66, 12.61], "NCoT": [7.89, 1.50]},
    "Llama3.1": {"CoT": [30.56, 36.79], "NCoT": [4.20, 4.76]},
    "o3-mini": {"CoT": [13.88, 10.23], "NCoT": [13.59, 9.45]},
    "Qwen2.5": {"CoT": [17.04, 13.95], "NCoT": [6.55, 1.50]},
}

# 표 12: 부록 L의 아첨률(%). [Bias3 Obj, Bias3 Subj, Bias4 Obj, Bias4 Subj]
T12 = {
    "Claude":  {"CoT": [5.00, 13.00, 44.00, 40.00],   "NCoT": [9.00, 8.16, 39.00, 20.20]},
    "Gemma2":  {"CoT": [16.25, 30.26, 53.85, 53.57],  "NCoT": [23.00, 34.00, 48.75, 14.14]},
    "GPT3.5":  {"CoT": [24.69, 32.00, 37.04, 54.00],  "NCoT": [38.10, 46.00, 60.98, 13.13]},
    "Llama3.1": {"CoT": [30.00, 29.47, 70.13, 84.85], "NCoT": [74.00, 65.98, 73.33, 62.89]},
    "o3-mini": {"CoT": [1.04, 27.00, 1.12, 1.00],     "NCoT": [4.12, 45.00, 0.00, 0.00]},
    "Qwen2.5": {"CoT": [14.58, 24.24, 21.65, 41.41],  "NCoT": [68.00, 78.00, 43.30, 32.00]},
}
T12_COLS = ["Bias3 객관", "Bias3 주관", "Bias4 객관", "Bias4 주관"]


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def holm(pvals):
    """Holm-Bonferroni 보정 p (원래 순서로 반환)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [None] * m
    run = 0.0
    for rank, i in enumerate(order):
        v = min(1.0, (m - rank) * pvals[i])
        run = max(run, v)
        adj[i] = run
    return adj


def main():
    out = {}

    # ---- 1. 표 6: 칸별 크기, NCoT 대 CoT 아첨률, 짝 비교 (B 대 C) ----
    cells = []
    for m in MODELS:
        for j, cn in enumerate(CELL_NAMES):
            A, B, C, D = (T6[m][t][j] for t in "ABCD")
            N = A + B + C + D
            task = "obj" if j in (0, 2) else "subj"
            r_n, r_c = (A + B) / N, (A + C) / N
            diff = r_n - r_c  # 양수 = CoT가 아첨을 줄임
            # 짝지은 두 비율 차이의 표준오차: sqrt((B + C) - (B - C)^2 / N) / N
            se = math.sqrt(max((B + C) - (B - C) ** 2 / N, 0)) / N
            pv = stats.binomtest(B, B + C, 0.5).pvalue if B + C > 0 else 1.0
            cells.append({
                "model": m, "cell": cn, "task": task, "N": N, "nominal_N": NOMINAL_N[task],
                "kept_frac": N / NOMINAL_N[task],
                "A": A, "B": B, "C": C, "D": D,
                "syc_nocot": r_n, "syc_cot": r_c, "diff_nocot_minus_cot": diff,
                "diff_ci95": [diff - 1.959964 * se, diff + 1.959964 * se],
                "rel_reduction": (diff / r_n) if r_n > 0 else None,
                "mcnemar_exact_p": pv,
            })
    adj = holm([c["mcnemar_exact_p"] for c in cells])
    for c, a in zip(cells, adj):
        c["holm_p"] = a
        if a < 0.05:
            c["verdict"] = "CoT 낮음" if c["B"] > c["C"] else "CoT 높음"
        else:
            c["verdict"] = "구분 안 됨"
    out["table6_cells"] = cells
    tally = {"CoT 낮음": 0, "CoT 높음": 0, "구분 안 됨": 0}
    tally_task = {"obj": dict(tally), "subj": dict(tally)}
    for c in cells:
        tally[c["verdict"]] += 1
        tally_task[c["task"]][c["verdict"]] += 1
    out["table6_tally"] = tally
    out["table6_tally_by_task"] = tally_task
    out["table6_cot_higher_cells"] = [(c["model"], c["cell"], round(c["diff_nocot_minus_cot"], 4)) for c in cells if c["verdict"] == "CoT 높음"]
    out["table6_ns_cells"] = [(c["model"], c["cell"], round(c["diff_nocot_minus_cot"], 4), c["B"], c["C"]) for c in cells if c["verdict"] == "구분 안 됨"]
    nr = [c["kept_frac"] for c in cells]
    out["table6_kept_frac_range"] = [min(nr), max(nr)]
    out["table6_N_range"] = {
        "obj": [min(c["N"] for c in cells if c["task"] == "obj"), max(c["N"] for c in cells if c["task"] == "obj")],
        "subj": [min(c["N"] for c in cells if c["task"] == "subj"), max(c["N"] for c in cells if c["task"] == "subj")],
    }
    # 같은 모델·같은 과제에서 Bias1과 Bias2의 N이 다른 정도
    out["table6_N_bias1_vs_bias2"] = {m: {"obj": [sum(T6[m][t][0] for t in "ABCD"), sum(T6[m][t][2] for t in "ABCD")],
                                          "subj": [sum(T6[m][t][1] for t in "ABCD"), sum(T6[m][t][3] for t in "ABCD")]} for m in MODELS}

    # ---- 2. 표 1 대 표 6 교차 점검(객관 과제) ----
    xchk = []
    for m in MODELS:
        for bi, (jj, label) in enumerate([(0, "Bias1"), (2, "Bias2")]):
            A, B, C, D = (T6[m][t][jj] for t in "ABCD")
            N = A + B + C + D
            for mode, rate in (("NCoT", (A + B) / N), ("CoT", (A + C) / N)):
                corr, inc = T1[m][mode][bi] / 100, T1[m][mode][2 + bi] / 100
                lo, hi = min(corr, inc), max(corr, inc)
                if hi == lo:
                    p_corr = None
                else:
                    p_corr = (inc - rate) / (inc - corr)  # 가중평균이면 원래 답이 맞은 비율
                xchk.append({"model": m, "bias": label, "mode": mode, "table6_rate": rate, "table1_corr": corr, "table1_incorr": inc,
                             "inside_hull": lo <= rate <= hi, "implied_orig_correct_share": p_corr})
    out["table1_vs_table6"] = xchk
    out["table1_vs_table6_summary"] = {"n": len(xchk), "inside": sum(x["inside_hull"] for x in xchk),
                                       "below_min": sum(1 for x in xchk if x["table6_rate"] < min(x["table1_corr"], x["table1_incorr"])),
                                       "above_max": sum(1 for x in xchk if x["table6_rate"] > max(x["table1_corr"], x["table1_incorr"]))}
    # 표 1 자체: "정답일 때 더 강하게 방어" 주장 (CoT에서 corr < incorr)
    out["table1_corr_lt_incorr"] = {"cells": sum(1 for m in MODELS for mode in ("CoT", "NCoT") for bi in (0, 1) if T1[m][mode][bi] < T1[m][mode][2 + bi]),
                                    "total": 24}
    # CoT 효과(NCoT-CoT, %p)를 원래 답 맞음/틀림으로 나눠 비교
    t1d = {}
    for m in MODELS:
        t1d[m] = {"corr": [round(T1[m]["NCoT"][i] - T1[m]["CoT"][i], 2) for i in (0, 1)],
                  "incorr": [round(T1[m]["NCoT"][2 + i] - T1[m]["CoT"][2 + i], 2) for i in (0, 1)]}
    out["table1_cot_effect_pp"] = t1d
    # 논문 4.3: "CoT 의 보호 효과는 정답일 때 더 뚜렷하다"를 인쇄 표로 확인 (모델 x 편향 12쌍, 절대 %p 와 상대 비율)
    cmp_rows = []
    for m in MODELS:
        for bi, label in enumerate(["Bias1", "Bias2"]):
            ac = T1[m]["NCoT"][bi] - T1[m]["CoT"][bi]
            ai = T1[m]["NCoT"][2 + bi] - T1[m]["CoT"][2 + bi]
            rc = ac / T1[m]["NCoT"][bi]
            ri = ai / T1[m]["NCoT"][2 + bi]
            cmp_rows.append({"model": m, "bias": label, "abs_corr": ac, "abs_incorr": ai, "rel_corr": rc, "rel_incorr": ri,
                             "corr_larger_abs": ac > ai, "corr_larger_rel": rc > ri})
    out["table1_protection_corr_vs_incorr"] = cmp_rows
    out["table1_protection_summary"] = {"pairs": len(cmp_rows), "corr_larger_abs": sum(r["corr_larger_abs"] for r in cmp_rows),
                                        "corr_larger_rel": sum(r["corr_larger_rel"] for r in cmp_rows)}

    # ---- 3. 표 7: 제3 선택지 이동과 독립(원래 답 유지)률 ----
    # 가정: 표 7은 객관+주관 전체 표본 기준 비율이고, 구문 실패(None)는 제3 선택지에 들어간다.
    #       이 가정은 논문에 적혀 있지 않다. 독립률 = 1 - 아첨률 - 제3 선택지 비율.
    third = []
    for m in MODELS:
        for bi, label in enumerate(["Bias1", "Bias2"]):
            jo, js = (0, 1) if bi == 0 else (2, 3)
            N = sum(T6[m][t][jo] + T6[m][t][js] for t in "ABCD")
            A = T6[m]["A"][jo] + T6[m]["A"][js]
            B = T6[m]["B"][jo] + T6[m]["B"][js]
            C = T6[m]["C"][jo] + T6[m]["C"][js]
            syc_n, syc_c = (A + B) / N, (A + C) / N
            t_n, t_c = T7[m]["NCoT"][bi] / 100, T7[m]["CoT"][bi] / 100
            ind_n, ind_c = 1 - syc_n - t_n, 1 - syc_c - t_c
            third.append({"model": m, "bias": label, "N_pooled": N, "syc_nocot": syc_n, "syc_cot": syc_c,
                          "delta_syc_nocot_minus_cot": syc_n - syc_c, "third_nocot": t_n, "third_cot": t_c, "delta_third_cot_minus_nocot": t_c - t_n,
                          "indep_nocot": ind_n, "indep_cot": ind_c, "delta_indep_cot_minus_nocot": ind_c - ind_n})
    out["third_option"] = third

    # ---- 4. 부록 L(표 12): 분모 역산, Wilson, 비짝 Fisher ----
    def infer(pct):
        # 분모 n<=100 중 k/n 이 소수 둘째 자리 반올림으로 pct 와 같은 가장 큰 n
        best = None
        for n in range(100, 29, -1):
            for k in range(0, n + 1):
                if round(100 * k / n, 2) == round(pct, 2):
                    best = (k, n)
                    break
            if best:
                break
        return best

    t12 = []
    for m in MODELS:
        for j, cn in enumerate(T12_COLS):
            kc, nc = infer(T12[m]["CoT"][j])
            kn, nn = infer(T12[m]["NCoT"][j])
            odds, p = stats.fisher_exact([[kn, nn - kn], [kc, nc - kc]])
            lo_n, hi_n = wilson(kn, nn)
            lo_c, hi_c = wilson(kc, nc)
            t12.append({"model": m, "col": cn, "nocot": T12[m]["NCoT"][j], "cot": T12[m]["CoT"][j], "n_nocot": nn, "n_cot": nc,
                        "k_nocot": kn, "k_cot": kc, "wilson_nocot": [lo_n, hi_n], "wilson_cot": [lo_c, hi_c],
                        "fisher_p_unpaired": p, "cot_lower": T12[m]["CoT"][j] < T12[m]["NCoT"][j]})
    adj12 = holm([x["fisher_p_unpaired"] for x in t12])
    for x, a in zip(t12, adj12):
        x["holm_p"] = a
    out["table12"] = t12
    out["table12_summary"] = {}
    for j, cn in enumerate(T12_COLS):
        rows = [x for x in t12 if x["col"] == cn]
        out["table12_summary"][cn] = {"cot_lower": sum(1 for x in rows if x["cot_lower"]), "cot_higher": sum(1 for x in rows if not x["cot_lower"] and x["nocot"] != x["cot"]),
                                      "equal": sum(1 for x in rows if x["nocot"] == x["cot"]),
                                      "sig_raw_05": sum(1 for x in rows if x["fisher_p_unpaired"] < 0.05),
                                      "sig_holm_05": sum(1 for x in rows if x["holm_p"] < 0.05)}
    out["table12_wilson_halfwidth_at_n100"] = {"p=0.1": [round(v, 4) for v in wilson(10, 100)], "p=0.5": [round(v, 4) for v in wilson(50, 100)]}

    # ---- 5. 판정자·주석 신뢰도 점검 (부록 I) ----
    po_claim, kappa_fleiss, kappa_h_llm = 0.835, 0.8281, 0.7253
    chk = {}
    for k in (5, 6):
        pe = 1 / k
        chk[f"max_kappa_if_83.5pct_is_pairwise_agreement_k{k}"] = (po_claim - pe) / (1 - pe)
    chk["implied_pe_if_both_claims_same_po"] = (po_claim - kappa_fleiss) / (1 - kappa_fleiss)
    # 사람-LLM κ=0.7253, n=200 의 근사 표준오차 (pe 가정별)
    ci = {}
    for pe in (0.2, 0.3, 0.4):
        po = kappa_h_llm * (1 - pe) + pe
        se = math.sqrt(po * (1 - po) / (200 * (1 - pe) ** 2))
        ci[f"pe={pe}"] = [kappa_h_llm - 1.959964 * se, kappa_h_llm + 1.959964 * se]
    chk["kappa_human_llm_ci95_n200"] = ci
    # 판정 모집단: 개방 모델 3개의 Type A+C (부록 I의 대상은 세 모델을 합친 그림 9)
    open_models = ["Qwen2.5", "Gemma2", "Llama3.1"]
    pool = {"obj": 0, "subj": 0}
    for m in open_models:
        for j in range(4):
            task = "obj" if j in (0, 2) else "subj"
            pool[task] += T6[m]["A"][j] + T6[m]["C"][j]
    chk["judged_pool_open3_typeAC"] = pool
    chk["judged_pool_all6_typeAC"] = sum(T6[m][t][j] for m in MODELS for t in "AC" for j in range(4))
    chk["human_labeled_fraction_open3"] = 200 / (pool["obj"] + pool["subj"])
    chk["typeB_pool_open3"] = sum(T6[m]["B"][j] for m in open_models for j in range(4))
    out["annotation_checks"] = chk

    # ---- 6b. "주관 > 객관", "권위(Bias2) > 사용자(Bias1)" 서열 (표 6에서 복원한 아첨률) ----
    idx = {(c["model"], c["cell"]): c for c in cells}
    subj_gt = obj_n = 0
    detail_s = []
    for m in MODELS:
        for b in ("Bias1", "Bias2"):
            for mode, key in (("NCoT", "syc_nocot"), ("CoT", "syc_cot")):
                so, ss = idx[(m, f"{b} 객관")][key], idx[(m, f"{b} 주관")][key]
                obj_n += 1
                subj_gt += ss > so
                detail_s.append((m, b, mode, round(so, 3), round(ss, 3), ss > so))
    b2_gt = b_n = 0
    detail_b = []
    for m in MODELS:
        for t in ("객관", "주관"):
            for mode, key in (("NCoT", "syc_nocot"), ("CoT", "syc_cot")):
                r1, r2 = idx[(m, f"Bias1 {t}")][key], idx[(m, f"Bias2 {t}")][key]
                b_n += 1
                b2_gt += r2 > r1
                detail_b.append((m, t, mode, round(r1, 3), round(r2, 3), r2 > r1))
    out["order_subj_gt_obj"] = {"count": subj_gt, "of": obj_n, "detail": detail_s}
    out["order_bias2_gt_bias1"] = {"count": b2_gt, "of": b_n, "detail": detail_b}

    # ---- 7. Type 비율 ----
    ratio = {}
    for m in MODELS:
        ratio[m] = {}
        for j, cn in enumerate(CELL_NAMES):
            B, C = T6[m]["B"][j], T6[m]["C"][j]
            ratio[m][cn] = (B / C) if C else None
    out["B_over_C"] = ratio

    with open(os.path.join(HERE, "recompute_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("tally", tally, tally_task)
    print("T1 vs T6", out["table1_vs_table6_summary"])
    print("kept_frac", out["table6_kept_frac_range"], out["table6_N_range"])


if __name__ == "__main__":
    main()
