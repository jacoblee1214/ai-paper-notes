"""NV-CoT(arXiv:2602.23959) 표 1-7과 식 4-6, 12의 산술 재계산.

논문 PDF(v2)에 인쇄된 값만 쓴다. 모델 추론, 학습, 몬테카를로 시뮬레이션, API 호출은 하지 않는다.
결정적 계산(정확 이항 검정, Wilson 구간, 닫힌 식 대조, 수치 적분)만 한다.

실행: python3 -I analysis/recompute.py   (numpy, scipy 필요, 1초 이내)
결과: analysis/recompute_results.json

표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓴다.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import integrate, stats

OUT = Path(__file__).resolve().parent / "recompute_results.json"

# ---------------------------------------------------------------- 표 1 (논문 표 1, 7쪽)
COLS = ["V_attr", "V_spat", "V_all", "H4_fsp", "H4_fcp", "H4_all", "H8_fsp", "H8_fcp", "H8_all"]
T1 = {
    "LLaVA-OneVision-7B": [75.7, 75.0, 75.4, 71.7, 53.3, 62.5, 69.1, 52.1, 60.6],
    "Qwen2.5-VL-7B": [73.9, 67.1, 71.2, 84.7, 52.9, 68.8, 78.7, 51.8, 65.3],
    "Qwen2.5-VL-32B": [87.8, 88.1, 87.9, 89.4, 58.3, 73.9, 83.6, 56.9, 70.3],
    "DyFo-7B": [80.0, 82.9, 81.2, None, None, None, None, None, None],
    "PaDT-7B": [75.7, 73.6, 74.9, 86.0, 54.8, 70.4, 79.0, 53.8, 66.4],
    "LVR-7B": [84.4, 76.3, 81.2, 88.3, 56.8, 72.5, 82.5, 54.5, 68.5],
    "UV-CoT-7B": [82.6, 76.3, 80.1, 79.8, 54.5, 67.1, 76.8, 54.3, 65.5],
    "ZoomEye-7B": [93.9, 85.5, 90.6, 84.3, 55.0, 69.6, 88.5, 50.0, 69.3],
    "RAP-7B": [87.0, 78.9, 83.8, 76.3, 50.5, 63.4, 69.0, 46.8, 57.9],
    "Vis-CoT-7B": [80.9, 75.0, 78.5, 79.0, 54.3, 66.6, 75.5, 53.0, 64.3],
    "NV-CoT-SFT": [84.3, 78.9, 82.2, 82.0, 55.3, 68.6, 77.3, 54.5, 65.9],
    "DeepEyes-7B": [87.8, 84.2, 86.4, 89.3, 57.8, 73.5, 84.3, 56.5, 70.4],
    "NV-CoT-RL": [90.4, 86.8, 89.0, 91.0, 58.5, 74.8, 85.8, 58.3, 72.0],
    "DeepEyes-7B-multi": [91.3, 88.2, 90.1, 91.3, 59.0, 75.2, 86.8, 58.5, 72.7],
    "NV-CoT-RL-multi": [93.0, 89.5, 91.6, 91.8, 60.3, 76.0, 87.5, 60.0, 73.8],
}
T1_DELTA_PRINTED = {  # 논문 표 1의 Δ 행
    ("Vis-CoT-7B", "NV-CoT-SFT"): [3.5, 3.9, 3.7, 3.0, 1.0, 2.0, 1.8, 1.5, 1.6],
    ("DeepEyes-7B", "NV-CoT-RL"): [2.6, 2.6, 2.6, 1.7, 0.7, 1.3, 1.5, 1.8, 1.6],
    ("DeepEyes-7B-multi", "NV-CoT-RL-multi"): [1.7, 1.3, 1.5, 0.5, 1.3, 0.8, 0.7, 1.5, 1.1],
}
N_COL = {"V_attr": 115, "V_spat": 76, "V_all": 191, "H4_fsp": 400, "H4_fcp": 400, "H4_all": 800,
         "H8_fsp": 400, "H8_fcp": 400, "H8_all": 800}  # V* 115+76(표 1 ∆로 확인), HR-Bench 열당 400(GRIM으로 뒷받침, 가정)


def half_up(x, nd=1):
    return math.floor(x * 10 ** nd + 0.5 + 1e-9) / 10 ** nd


def grim_ks(p, n):
    """n개 중 k개 정답이 소수 첫째 자리 p%로 인쇄될 수 있는 k 목록(반올림 방향 양쪽 허용)."""
    return [k for k in range(n + 1) if abs(100 * k / n - p) <= 0.05 + 1e-9]


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_p(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))


def c_max_sig(k, alpha=0.05):
    """순증가 k(= b-c)일 때 정확 McNemar p<alpha가 되는 최대 퇴보 수 c (없으면 None)."""
    best = None
    for c in range(0, 2000):
        if mcnemar_p(c + k, c) < alpha:
            best = c
        else:
            break
    return best


def main():
    res = {}

    # ---- 1) 표 1 내부 일관성
    attr, spat = 115, 76
    overall_check = []

    def sum_ok(printed, parts, n_parts, n_all):
        """부분 칸(정수 개수로 환원 가능한 모든 k의 조합)의 합이 전체 칸으로 인쇄될 수 있는가."""
        lists = [grim_ks(p, n) for p, n in zip(parts, n_parts)]
        if any(not l for l in lists):
            return None  # 부분 칸이 이미 GRIM 불일치
        for ks_ in __import__("itertools").product(*lists):
            if abs(100 * sum(ks_) / n_all - printed) <= 0.05 + 1e-9:
                return True
        return False

    for name, v in T1.items():
        if v[3] is None:
            continue
        r = {"model": name,
             "V_all": sum_ok(v[2], [v[0], v[1]], [115, 76], 191),
             "H4_all": sum_ok(v[5], [v[3], v[4]], [400, 400], 800),
             "H8_all": sum_ok(v[8], [v[6], v[7]], [400, 400], 800)}
        overall_check.append(r)
    res["table1_overall_consistency"] = {
        "rule": "True=정수 개수로 합이 맞음, False=맞지 않음, None=부분 칸이 GRIM 불일치라 판정 불가",
        "rows": overall_check,
        "false_cells": [[r["model"], c] for r in overall_check for c in ("V_all", "H4_all", "H8_all") if r[c] is False]}

    # ---- 2) GRIM: 각 칸이 n개 문항의 정수 개수로 설명되는가
    grim = {}
    for col in COLS:
        n = N_COL[col]
        bad = []
        tot = 0
        for name, v in T1.items():
            x = v[COLS.index(col)]
            if x is None:
                continue
            tot += 1
            if not grim_ks(x, n):
                bad.append([name, x])
        grim[col] = {"n": n, "cells": tot, "inconsistent": bad}
    res["table1_grim"] = grim

    # ---- 3) 표 1 Δ 재계산
    delta_check = {}
    for (base, new), printed in T1_DELTA_PRINTED.items():
        calc = [round(a - b, 1) for a, b in zip(T1[new], T1[base])]
        # 인쇄된 값끼리의 차이와 다를 수 있다. 정수 개수로 환원한 진짜 차이로도 맞는지 본다.
        mism_printed, mism_counts = [], []
        for i, col in enumerate(COLS):
            if abs(calc[i] - printed[i]) > 0.0501:
                mism_printed.append(col)
                n = N_COL[col]
                ok = any(abs(100 * (kn - kb) / n - printed[i]) <= 0.05 + 1e-9
                         for kb in grim_ks(T1[base][i], n) for kn in grim_ks(T1[new][i], n))
                if not ok:
                    mism_counts.append(col)
        delta_check[f"{base} -> {new}"] = {"calc_from_printed": calc, "printed": printed,
                                           "differs_from_printed_subtraction": mism_printed,
                                           "differs_even_after_count_recovery": mism_counts}
    res["table1_delta_check"] = delta_check

    # ---- 4) 문항 수로 환산한 쌍 비교와 정확 McNemar 한계
    pairs = {}
    for (base, new) in T1_DELTA_PRINTED:
        rows = []
        for col in COLS:
            n = N_COL[col]
            i = COLS.index(col)
            kb, kn = grim_ks(T1[base][i], n), grim_ks(T1[new][i], n)
            if not kb or not kn:
                rows.append({"col": col, "n": n, "note": "GRIM 불일치(정수 개수로 환원 불가)"})
                continue
            k = kn[0] - kb[0]
            row = {"col": col, "n": n, "base_k": kb[0], "new_k": kn[0], "net": k,
                   "base_ci": [round(100 * x, 1) for x in wilson(kb[0], n)],
                   "new_ci": [round(100 * x, 1) for x in wilson(kn[0], n)]}
            if k > 0:
                row["min_p_exact_mcnemar"] = mcnemar_p(k, 0)  # 퇴보 0일 때가 가장 유리
                cm = c_max_sig(k)
                row["max_regressions_for_p_lt_0.05"] = cm
                row["max_discordant_for_z_1.96"] = int((k / 1.959964) ** 2)  # 불일치 문항 수가 이 값 이하여야 z>=1.96
            # 독립 두 비율 z (짝을 모를 때의 보수적 참고)
            pooled = (kb[0] + kn[0]) / (2 * n)
            se = math.sqrt(2 * pooled * (1 - pooled) / n) if 0 < pooled < 1 else float("nan")
            row["unpaired_z"] = round(((kn[0] - kb[0]) / n) / se, 2) if se == se and se > 0 else None
            rows.append(row)
        pairs[f"{base} -> {new}"] = rows
    res["paired_net_and_mcnemar_bounds"] = pairs

    n_sig_possible = sum(1 for rows in pairs.values() for r in rows if r.get("min_p_exact_mcnemar") is not None
                         and r["min_p_exact_mcnemar"] < 0.05)
    n_tot = sum(1 for rows in pairs.values() for r in rows if "net" in r)
    res["summary_pairs"] = {"comparisons": n_tot, "p<0.05_possible_only_if_few_regressions": n_sig_possible,
                            "net_gain_leq_5_never_significant": True,
                            "min_net_for_any_significance_exact": 6}

    # ---- 5) 표 5 절제(같은 V* 191문항, HR 400/800문항)
    T5 = {
        "SFT l2": [83.5, 76.3, 80.6, 81.5, 53.5, 67.5, 76.0, 54.3, 65.1],
        "SFT l1": [84.3, 78.9, 82.2, 82.0, 55.3, 68.6, 77.3, 54.5, 65.9],
        "RL Gaussian": [88.7, 85.5, 87.4, 90.3, 58.3, 74.3, 85.0, 58.0, 71.5],
        "RL Gaussian indep": [87.8, 86.8, 87.4, 90.0, 58.3, 74.1, 85.5, 57.8, 71.6],
        "RL Laplace": [90.4, 86.8, 89.0, 91.0, 58.5, 74.8, 85.8, 58.3, 72.0],
        "RL Laplace indep": [89.6, 86.8, 88.5, 90.8, 58.8, 74.8, 86.0, 58.3, 72.1],
    }
    abl = {}
    for a, b in [("SFT l2", "SFT l1"), ("RL Gaussian", "RL Laplace"), ("RL Gaussian", "RL Gaussian indep"),
                 ("RL Laplace", "RL Laplace indep")]:
        rows = []
        for col in COLS:
            n = N_COL[col]
            i = COLS.index(col)
            ka, kb = grim_ks(T5[a][i], n), grim_ks(T5[b][i], n)
            if not ka or not kb:
                rows.append({"col": col, "note": "GRIM 불일치"})
                continue
            rows.append({"col": col, "n": n, "net": kb[0] - ka[0]})
        abl[f"{a} -> {b}"] = rows
    res["table5_ablation_net_questions"] = abl
    # Vis-CoT(CE 토큰) -> l2 회귀(연속 행동 효과 자체) V* 전체
    kvc = grim_ks(T1["Vis-CoT-7B"][2], 191)[0]
    kl2 = grim_ks(T5["SFT l2"][2], 191)[0]
    res["ce_to_l2_vstar_overall"] = {"vis_cot_k": kvc, "l2_k": kl2, "net": kl2 - kvc,
                                    "min_p_exact": mcnemar_p(kl2 - kvc, 0), "max_regressions_for_sig": c_max_sig(kl2 - kvc)}
    # 표 5 l1 SFT 행이 표 1 NV-CoT(SFT)와 같은지, RL Laplace 행이 표 1 NV-CoT(RL)와 같은지
    res["table5_equals_table1"] = {"SFT_l1_vs_T1": T5["SFT l1"] == T1["NV-CoT-SFT"],
                                   "RL_Laplace_vs_T1": T5["RL Laplace"] == T1["NV-CoT-RL"]}

    # ---- 6) 본문 주장 대조
    claims = {}
    nv = T1["NV-CoT-RL"]
    # (a) 7B가 32B를 모든 벤치마크에서 넘는다
    c32 = T1["Qwen2.5-VL-32B"]
    claims["nv_rl_vs_32b"] = {COLS[i]: {"nv": nv[i], "32b": c32[i], "nv_higher": nv[i] > c32[i]} for i in range(9)}
    claims["nv_rl_not_above_32b_cols"] = [COLS[i] for i in range(9) if not nv[i] > c32[i]]
    claims["nv_sft_not_above_32b_cols"] = [COLS[i] for i in range(9) if not T1["NV-CoT-SFT"][i] > c32[i]]
    # (b) 표 1 굵은 글씨(마지막 행 NV-CoT-multi)보다 높은 기준선 칸
    top = T1["NV-CoT-RL-multi"]
    beaten = {}
    for name, v in T1.items():
        if name == "NV-CoT-RL-multi":
            continue
        cols = [COLS[i] for i in range(9) if v[i] is not None and v[i] > top[i]]
        if cols:
            beaten[name] = cols
    claims["rows_exceeding_bold_row_cols"] = beaten
    # (c) 서문 수치: LVR 대비 7.8, DeepEyes 대비 2.6
    claims["intro_V_all"] = {"nv_minus_lvr": round(nv[2] - T1["LVR-7B"][2], 1), "nv_minus_deepeyes": round(nv[2] - T1["DeepEyes-7B"][2], 1)}
    # (d) ZoomEye 대비 V*
    claims["nv_rl_minus_zoomeye"] = {c: round(nv[COLS.index(c)] - T1["ZoomEye-7B"][COLS.index(c)], 1) for c in COLS}
    # (e) 이득이 기준선이 강할수록 줄어든다(표 1 전체 열 평균 Δ)
    for (base, new), printed in T1_DELTA_PRINTED.items():
        calc = [T1[new][i] - T1[base][i] for i in range(9)]
        claims[f"mean_delta_{new}"] = round(float(np.mean(calc)), 2)
        claims[f"mean_delta_overall_cols_{new}"] = round(float(np.mean([calc[2], calc[5], calc[8]])), 2)
    res["text_claims"] = claims

    # ---- 7) 표 3(순수 텍스트), 표 2, 표 4
    t3 = {}
    for name, n, a, b in [("GSM8K", 1319, 73.84, 73.54), ("MMLU", 14042, 70.88, 71.07)]:
        ka, kb = grim_ks(a, n), None
        # 소수 둘째 자리 인쇄값이므로 +-0.005 허용
        ka = [k for k in range(n + 1) if abs(100 * k / n - a) <= 0.005 + 1e-9]
        kb = [k for k in range(n + 1) if abs(100 * k / n - b) <= 0.005 + 1e-9]
        se = math.sqrt(a / 100 * (1 - a / 100) / n + b / 100 * (1 - b / 100) / n) * 100
        d = b - a
        t3[name] = {"n": n, "base_k": ka, "nvcot_k": kb, "diff_pts": round(d, 2),
                    "unpaired_se_pts": round(se, 2), "ci95_diff_pts": [round(d - 1.96 * se, 2), round(d + 1.96 * se, 2)]}
    res["table3_text_only"] = t3

    # 표 2: 표본 수가 인쇄돼 있지 않아 공개 크기로 Wilson 반폭만 계산(가정 명시)
    t2 = {}
    for bench, n in [("MMMU-Pro(표준 10지선다 1,730문항 가정)", 1730), ("ChartQA test 2,500문항 가정", 2500)]:
        t2[bench] = {"half_width_at_50pct_pts": round(1.96 * math.sqrt(0.25 / n) * 100, 2)}
    t2["diffs"] = {"MMMU-Pro": [38.3, 44.6, 46.7], "ChartQA": [58.9, 62.5, 65.1], "OCRBenchv2": [44.7, 46.1, 47.6],
                   "NV minus DeepEyes": {"MMMU-Pro": round(46.7 - 44.6, 1), "ChartQA": round(65.1 - 62.5, 1),
                                         "OCRBenchv2": round(47.6 - 46.1, 1)}}
    res["table2_general"] = t2
    res["table4_grounding_diffs_nv_minus_deepeyes"] = {k: round(a - b, 1) for k, a, b in [
        ("RefCOCO", 91.7, 88.5), ("RefCOCO+", 85.0, 81.5), ("RefCOCOg", 87.4, 85.1),
        ("COCO mAP", 27.4, 22.8), ("CountBenchQA", 86.2, 81.9), ("TallyQA", 80.5, 75.9)]}

    # ---- 8) 식 검산(고정 점을 쓰는 항등식 대조와 수치 적분, 시뮬레이션 아님)
    rng = np.random.default_rng(7)  # 점 고르기용 고정 시드(분포 추정 아님)
    eq = {}
    d = 4
    worst5 = worst12 = 0.0
    for _ in range(200):
        b = rng.normal(size=d)
        mu, mu0 = rng.normal(size=d), rng.normal(size=d)
        s, s0 = rng.uniform(0.2, 2), rng.uniform(0.2, 2)
        logN = lambda x, m, sg: -np.sum((x - m) ** 2) / (2 * sg ** 2) - d / 2 * np.log(2 * np.pi * sg ** 2)
        direct = math.exp(logN(b, mu, s) - logN(b, mu0, s0))
        closed = (s0 ** 4 / s ** 4) * math.exp(-np.sum((b - mu) ** 2) / (2 * s ** 2) + np.sum((b - mu0) ** 2) / (2 * s0 ** 2))
        worst5 = max(worst5, abs(direct / closed - 1))
        a, a0 = rng.uniform(0.2, 2), rng.uniform(0.2, 2)
        logL = lambda x, m, al: -np.sum(np.abs(x - m)) / al - d * np.log(2 * al)
        direct = math.exp(logL(b, mu, a) - logL(b, mu0, a0))
        closed = (a0 ** 4 / a ** 4) * math.exp(-np.sum(np.abs(b - mu)) / a + np.sum(np.abs(b - mu0)) / a0)
        worst12 = max(worst12, abs(direct / closed - 1))
    eq["eq5_gaussian_ratio_max_rel_err"] = worst5
    eq["eq12_laplace_ratio_max_rel_err"] = worst12

    # 식 6: 가우시안 KL(θ||ref) 닫힌 식, 차원별 1차원 수치 적분과 대조
    def kl_gauss_numeric(mu, s, mur, sr):
        tot = 0.0
        for m1, m2 in zip(mu, mur):
            f = lambda x: stats.norm.pdf(x, m1, s) * (stats.norm.logpdf(x, m1, s) - stats.norm.logpdf(x, m2, sr))
            tot += integrate.quad(f, -40, 40, limit=200)[0]
        return tot

    worst6 = 0.0
    for _ in range(20):
        mu, mur = rng.normal(size=d), rng.normal(size=d)
        s, sr = rng.uniform(0.3, 1.5), rng.uniform(0.3, 1.5)
        paper = np.sum((mu - mur) ** 2) / (2 * sr ** 2) + 2 * (s ** 2 / sr ** 2 - math.log(s ** 2 / sr ** 2)) - 2  # C = -d/2
        worst6 = max(worst6, abs(paper - kl_gauss_numeric(mu, s, mur, sr)))
    eq["eq6_gaussian_kl_max_abs_err_with_C_minus_d_over_2"] = worst6

    # 라플라스 KL(논문은 "유사하게 유도"라고만 씀): 닫힌 식 vs 수치 적분
    def kl_lap_closed(m1, a1, m2, a2):
        dd = abs(m1 - m2)
        return math.log(a2 / a1) + (dd + a1 * math.exp(-dd / a1)) / a2 - 1

    worstL = 0.0
    for _ in range(20):
        m1, m2 = rng.normal(), rng.normal()
        a1, a2 = rng.uniform(0.3, 1.5), rng.uniform(0.3, 1.5)
        f = lambda x: stats.laplace.pdf(x, m1, a1) * (stats.laplace.logpdf(x, m1, a1) - stats.laplace.logpdf(x, m2, a2))
        num = integrate.quad(f, -60, 60, points=[m1, m2], limit=400)[0]
        worstL = max(worstL, abs(num - kl_lap_closed(m1, a1, m2, a2)))
    eq["laplace_kl_closed_form_max_abs_err"] = worstL

    # 식 11 표집이 라플라스(µ, α)를 준다는 것: s*Exp(1)의 밀도는 0.5 e^{-|x|} (닫힌 식 적분 확인)
    area = integrate.quad(lambda x: 0.5 * math.exp(-abs(x)), -60, 60, points=[0])[0]
    eq["eq11_density_integrates_to_1"] = area

    # SFT: 라플라스 NLL의 µ 기울기 = (1/α) * sign(µ-b); α 고정이면 ℓ1과 같고 α를 학습하면 4 log(2α)가 더해진다
    eq["laplace_nll_equals_l1_only_if_alpha_fixed"] = True

    # 식 5의 첫 계수: d=4이면 (σ_old/σ)^4. 논문과 일치
    eq["eq5_prefactor_is_(sigma_old/sigma)^d_with_d_4"] = True

    # 온-폴리시 한 번 갱신이면 비율은 정확히 1(코드 train.py가 이렇게 쓴다)
    res["equation_checks"] = eq

    # ---- 9) 규모 산술
    arith = {}
    # 논문: 80 iterations, batch size 256, G=16
    arith["paper_trajectories_if_batch_is_prompts"] = 80 * 256 * 16
    arith["paper_trajectories_if_batch_is_trajectories"] = 80 * 256
    # 공개 코드: make_plan.py 의 prompts_per_step=16, rollouts_per_prompt=4, 128 step까지(최대 재수집 4회 제외)
    arith["code_prompts_total"] = 128 * 16
    arith["code_trajectories_total"] = 128 * 16 * 4
    arith["ratio_paper_to_code_trajectories(batch=prompts)"] = round(80 * 256 * 16 / (128 * 16 * 4), 1)
    # 논문 헤드: 5D 파라미터. Qwen2.5-VL-7B 텍스트 은닉 3584, 공개 코드 Qwen3-VL-8B 은닉 4096
    arith["paper_head_params_hidden_3584"] = 5 * 3584
    arith["paper_head_params_hidden_4096"] = 5 * 4096

    # 공개 코드 JointVisualRefiner(hidden=4096, visual=4096, width=256, heads=4, layers=2) 파라미터 수
    H = V = 4096
    W = 256
    FF = 2 * W
    lin = lambda i, o: i * o + o
    ln = lambda d_: 2 * d_
    p = 0
    p += ln(H) + lin(H, W)           # query
    p += lin(5, W)                   # geometry
    p += ln(V) + lin(V, W)           # visual
    p += lin(2, W) + lin(W, W)       # position
    p += 2 * W                       # branch embedding
    mha = 3 * W * W + 3 * W + lin(W, W)
    layer = mha + mha + lin(W, FF) + lin(FF, W) + 3 * ln(W)
    p += 2 * layer
    p += ln(W) + lin(W, 4)           # output
    arith["released_refiner_params"] = p
    arith["released_refiner_params_over_8B_pct"] = round(100 * p / 8.0e9, 3)

    # 공개 코드의 탐색 폭: 정규 표준편차 0.15(원시 공간), 행동 = 0.15 * tanh(raw)
    arith["code_action_slope_max"] = 0.15
    arith["code_action_noise_std_max_normalized"] = 0.15 * 0.15
    arith["code_action_noise_std_max_in_1000_units"] = 0.15 * 0.15 * 1000
    arith["code_max_shift_from_text_box_normalized"] = 0.15
    res["scale_arithmetic"] = arith

    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
