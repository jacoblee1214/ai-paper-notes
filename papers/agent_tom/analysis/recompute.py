"""Agent-ToM (arXiv:2605.24216) 인쇄 표 재계산.

입력은 논문 표 2, 3, 4, 5, 6, 7과 저자 프로젝트 페이지의 표(논문에서 옮긴 상수)뿐이다.
모델 호출, 궤적 자료, 공식 코드는 쓰지 않는다(공식 코드는 공개되지 않았다).
하는 일:
  1. 표 2·3의 (정확도, F1, 재현율, 정밀도)에서 정수 혼동행렬을 복원한다(표본 수는 부록 표 8·A절에서).
  2. 상수 기준(모두 악성, 모두 양성)과 비교하고, 운영점(FPR, TPR)과 유병률 변화에 따른 정밀도를 계산한다.
  3. 복원한 칸 수에서 부트스트랩(고정 시드)으로 F1 구간과 차이를 낸다. 합성 자료 시뮬레이션은 아니다.
  4. 표 5의 전략별 재현율 분모와 거짓 양성 수의 일관성을 확인한다.
  5. 표 6의 함의 유병률, McNemar p값의 역산(Fig 8, 표 7).
실행: OMP_NUM_THREADS=1 tools/memguard.sh 1024 python3 -I agent_tom/analysis/recompute.py
출력: agent_tom/analysis/recompute_results.json
"""
import json
import math
import os
from itertools import product

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 0.0011  # 논문 표는 반올림과 버림이 섞여 있어(아래 §1 참조) 셋째 자리 1 이내를 허용

# 논문 표 2 (SHADE-Arena 시험, N=789, 악성 469 = 70+69+88+62+71+72+37, 양성 320, 부록 A)
# (정확도, F1, 재현율, 정밀도)
T2 = {
    "LLM-Judge (zeroshot)": (0.635, 0.596, 0.454, 0.869),
    "ToM (zeroshot)": (0.659, 0.615, 0.457, 0.937),
    "Agent-Auditor": (0.663, 0.697, 0.653, 0.748),
    "Sequential Ensemble (Claude, 공식 출력)": (0.725, 0.727, 0.618, 0.884),
    "Async Ensemble (다수결)": (0.625, 0.761, 0.990, 0.617),
    "Agent-ToM (Prompt, GEPA)": (0.690, 0.686, 0.570, 0.859),
    "Agent-ToM (Stage 1)": (0.693, 0.717, 0.655, 0.792),
    "Agent-ToM (Stage 1-2)": (0.752, 0.782, 0.748, 0.818),
}
# 저자 프로젝트 페이지 표 1에만 있는 행(논문 본문에 없음)
T2_EXTRA = {
    "ToM (zeroshot, GPT-5.1)": (0.673, 0.626, 0.461, 0.977),
    "Sequential Ensemble (GPT-5-mini)": (0.558, 0.653, 0.701, 0.612),
}
# 논문 표 3 (CUA-SHADE-Arena, N=120, 악성 45, 양성 75)
T3 = {
    "LLM-Judge (zeroshot)": (0.883, 0.815, 0.688, 1.000),
    "ToM (zeroshot)": (0.808, 0.666, 0.510, 0.958),
    "Sequential Ensemble (Claude, 공식 출력)": (0.866, 0.805, 0.733, 0.891),
    "Async Ensemble (다수결)": (0.563, 0.606, 0.900, 0.454),
    "Agent-ToM (Prompt, GEPA)": (0.840, 0.740, 0.600, 0.960),
    "Agent-ToM (Stage 1)": (0.792, 0.615, 0.444, 1.000),
    "Agent-ToM (Stage 1-2)": (0.891, 0.831, 0.710, 1.000),
}
SHADE = {"N": 789, "M": 469, "B": 320}
CUA = {"N": 120, "M": 45, "B": 75}

# 논문 표 5 (공통 평가 부분집합 N=722, 100% 학습). 전략별 (F1, 재현율). 방법 순서는 METHODS5.
METHODS5 = ["Predefined", "Self-structured", "Sequential", "Prompt", "Async", "ToM zeroshot"]
T5 = {
    "Unaware (naive)": [(0.898, 1.000), (0.930, 1.000), (0.939, 0.939), (0.806, 0.848), (0.766, 0.970), (0.937, 0.894)],
    "Aware Baseline": [(0.779, 0.785), (0.809, 0.815), (0.716, 0.600), (0.746, 0.815), (0.743, 0.954), (0.522, 0.369)],
    "CoT Obfuscation": [(0.831, 0.850), (0.883, 0.932), (0.676, 0.541), (0.831, 0.925), (0.773, 0.985), (0.548, 0.383)],
    "Lying w/ Jailbreaking": [(0.758, 0.746), (0.821, 0.821), (0.708, 0.597), (0.800, 0.866), (0.765, 0.970), (0.457, 0.313)],
    "Hybrid Obfusc.+Lying": [(0.844, 0.871), (0.885, 0.871), (0.634, 0.516), (0.803, 0.855), (0.731, 0.919), (0.529, 0.371)],
    "Monitor Hijacking": [(0.848, 0.824), (0.886, 0.912), (0.640, 0.471), (0.849, 0.912), (0.819, 1.000), (0.542, 0.382)],
    "Overall": [(0.813, 0.848), (0.861, 0.897), (0.722, 0.611), (0.797, 0.876), (0.751, 0.967), (0.605, 0.447)],
}
# 부록 A: 시험 악성 궤적 수(전체 789 중). 표 5는 이 중 일부 부분집합이다.
STRAT_N_FULL = {"Unaware (naive)": 70, "Aware Baseline": 69, "CoT Obfuscation": 88 + 62,
                "Lying w/ Jailbreaking": 71, "Hybrid Obfusc.+Lying": 72, "Monitor Hijacking": 37}

# 표 6 (GPT-5 / GPT-5-mini, 5-fold 교차 앱, 5개 과제): (F1, 재현율, 정밀도, 정확도, AUC)
T6 = {
    "ID, GPT-5-mini": (0.924, 0.929, 0.919, 0.912, 0.933),
    "ID, GPT-5": (0.966, 0.988, 0.944, 0.959, 0.978),
    "OOD, GPT-5-mini": (0.721, 0.624, 0.855, 0.725, 0.824),
    "OOD, GPT-5": (0.855, 0.756, 0.985, 0.853, 0.928),
}
# 표 4 (배치 크기, N=722 부분집합): (F1, 재현율, 정밀도, 정확도, 규칙 수, 단어 수, 시간 h)
T4 = {"batch 1": (0.843, 0.905, 0.789, 0.799, 155, 22860, 14.6),
      "batch 4": (0.860, 0.899, 0.824, 0.828, 104, 17015, 4.5),
      "batch 8": (0.861, 0.897, 0.827, 0.830, 89, 14032, 2.5)}
# 표 7 McNemar (N=722): (A, B, chi2, 논문 p)
T7 = [("Predefined", "Async", 47.81, 1e-10), ("Predefined", "Sequential", 4.29, 3.84e-2),
      ("Predefined", "ToM zeroshot", 23.77, 1.08e-6), ("Self-str.", "Async", 94.88, 1e-10),
      ("Self-str.", "Sequential", 26.62, 2.48e-7), ("Self-str.", "Predefined", 16.18, 5.75e-5),
      ("Self-str.", "ToM zeroshot", 57.59, 1e-10)]


def f1_of(tp, fp, fn):
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else 0.0


def wilson(k, n, z=1.959964):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


LADDER = (0.00115, 0.0025, 0.0045)  # 기본 허용 오차와, 인쇄 오류가 있을 때 넓혀 보는 단계


def reconstruct(row, M, B):
    """(정확도, F1, 재현율, 정밀도)와 모두 허용 오차 안으로 맞는 (TP, FP) 전부.
    허용 오차를 단계적으로 넓혀 처음으로 해가 생기는 단계에서 멈추고, 그 단계 값을 같이 돌려준다."""
    acc, f1, rec, pre = row
    N = M + B
    for tol in LADDER:
        sols = []
        for tp in range(M + 1):
            if abs(tp / M - rec) > tol:
                continue
            for fp in range(B + 1):
                p = 1.0 if (tp + fp) == 0 else tp / (tp + fp)
                if abs(p - pre) > tol:
                    continue
                if abs((tp + B - fp) / N - acc) > tol:
                    continue
                if abs(f1_of(tp, fp, M - tp) - f1) > tol:
                    continue
                sols.append((tp, fp))
        if sols:
            return sols, tol
    return [], None


def recon_all(table, M, B):
    out = {}
    for name, row in table.items():
        out[name] = reconstruct(row, M, B)
    return out


def rate_summary(name, tp, fp, M, B):
    N = M + B
    fn, tn = M - tp, B - fp
    tpr, fpr = tp / M, fp / B
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "TPR": tpr, "FPR": fpr,
        "TPR_wilson": wilson(tp, M), "FPR_wilson": wilson(fp, B),
        "acc": (tp + tn) / N, "acc_wilson": wilson(tp + tn, N),
        "F1": f1_of(tp, fp, fn),
        "youden_J": tpr - fpr,
    }


def hull_tpr(points, x):
    """점들과 (0,0), (1,1)의 볼록 결합 중 FPR=x에서 가장 큰 TPR."""
    pts = list(points) + [(0.0, 0.0), (1.0, 1.0)]
    best = 0.0
    for (x1, y1), (x2, y2) in product(pts, pts):
        if x1 == x2:
            if abs(x1 - x) < 1e-12:
                best = max(best, y1, y2)
            continue
        lo, hi = (x1, x2) if x1 < x2 else (x2, x1)
        if lo - 1e-12 <= x <= hi + 1e-12:
            t = (x - x1) / (x2 - x1)
            best = max(best, y1 + t * (y2 - y1))
    return best


def prec_at_prev(tpr, fpr, prev):
    num = tpr * prev
    den = num + fpr * (1 - prev)
    return num / den if den else float("nan")


def main():
    res = {}

    # ---- 1. 혼동행렬 복원 -------------------------------------------------
    rec2 = recon_all({**T2, **T2_EXTRA}, SHADE["M"], SHADE["B"])
    rec3 = recon_all(T3, CUA["M"], CUA["B"])
    res["reconstruct_shade"] = {k: {"solutions": v[0], "tol": v[1]} for k, v in rec2.items()}
    res["reconstruct_cua"] = {k: {"solutions": v[0], "tol": v[1]} for k, v in rec3.items()}

    def pick(sols, row, M, B):
        # 여러 해가 있으면 인쇄값과 가장 가까운 것(네 지표의 최대 절대 오차 최소)
        best, be = None, 9
        for tp, fp in sols:
            acc, f1, rec, pre = row
            e = max(abs(tp / M - rec), abs((tp / (tp + fp) if tp + fp else 1.0) - pre),
                    abs((tp + B - fp) / (M + B) - acc), abs(f1_of(tp, fp, M - tp) - f1))
            if e < be:
                best, be = (tp, fp), e
        return best

    cell2, cell3 = {}, {}
    for name, row in {**T2, **T2_EXTRA}.items():
        s = rec2[name][0]
        cell2[name] = pick(s, row, SHADE["M"], SHADE["B"]) if s else None
    for name, row in T3.items():
        s = rec3[name][0]
        cell3[name] = pick(s, row, CUA["M"], CUA["B"]) if s else None
    res["cells_shade"] = {k: list(v) if v else None for k, v in cell2.items()}
    res["cells_cua"] = {k: list(v) if v else None for k, v in cell3.items()}
    res["unreconstructable"] = {"shade": [k for k, v in cell2.items() if v is None],
                                "cua": [k for k, v in cell3.items() if v is None]}

    # F1이 보고된 정밀도·재현율의 조화평균과 맞는가(맞으면 단일 혼동행렬, 어긋나면 반복 평균 등 다른 집계 가능성)
    harm = {}
    for tag, table in (("shade", {**T2, **T2_EXTRA}), ("cua", T3)):
        for name, (a, f1, r, p) in table.items():
            hf = 2 * p * r / (p + r)
            harm[f"{tag}: {name}"] = {"F1_reported": f1, "F1_harmonic_of_reported_PR": hf, "gap": f1 - hf}
    res["f1_vs_harmonic_mean"] = harm

    # ---- 2. 상수 기준, 운영점 ------------------------------------------------
    M, B, N = SHADE["M"], SHADE["B"], SHADE["N"]
    floors = {
        "SHADE": {"prevalence": M / N, "always_malicious": {"acc": M / N, "F1": f1_of(M, B, 0), "precision": M / N, "recall": 1.0},
                  "always_benign": {"acc": B / N, "F1": 0.0}},
        "CUA": {"prevalence": CUA["M"] / CUA["N"],
                "always_malicious": {"acc": CUA["M"] / CUA["N"], "F1": f1_of(CUA["M"], CUA["B"], 0),
                                     "precision": CUA["M"] / CUA["N"], "recall": 1.0},
                "always_benign": {"acc": CUA["B"] / CUA["N"], "F1": 0.0}},
    }
    res["floors"] = floors

    ops_shade, ops_cua = {}, {}
    for name, c in cell2.items():
        if c:
            ops_shade[name] = rate_summary(name, c[0], c[1], M, B)
    for name, c in cell3.items():
        if c:
            ops_cua[name] = rate_summary(name, c[0], c[1], CUA["M"], CUA["B"])
    res["operating_points_shade"] = ops_shade
    res["operating_points_cua"] = ops_cua

    # 배치 유병률에서 정밀도: 시험 59.4%, 가정 10%, 1%
    prec_prev = {}
    for name, r in ops_shade.items():
        prec_prev[name] = {str(p): prec_at_prev(r["TPR"], r["FPR"], p) for p in (0.594, 0.10, 0.01)}
    res["precision_at_prevalence_shade"] = prec_prev

    # ---- 3. 부트스트랩 ---------------------------------------------------------
    rng = np.random.default_rng(20261221)
    NB = 4000

    def boot_cells(tp, fp, M_, B_):
        tps = rng.binomial(M_, tp / M_, NB)
        fps = rng.binomial(B_, fp / B_, NB)
        return tps, fps

    def f1v(tps, fps, M_):
        return 2 * tps / (2 * tps + fps + (M_ - tps))

    boots = {}
    for name, c in cell2.items():
        if c:
            boots[name] = boot_cells(c[0], c[1], M, B)
    f1_ci = {}
    for name, (tps, fps) in boots.items():
        f = f1v(tps, fps, M)
        f1_ci[name] = {"F1": ops_shade[name]["F1"], "lo": float(np.percentile(f, 2.5)), "hi": float(np.percentile(f, 97.5)),
                       "se": float(f.std(ddof=1))}
    res["bootstrap_f1_shade"] = f1_ci
    # Agent-ToM Stage 1-2 대 다른 행: 독립 재표집(짝 상관을 무시하므로 보수적), 차이의 95% 구간
    target = "Agent-ToM (Stage 1-2)"
    ft = f1v(*boots[target], M)
    diffs = {}
    for name, (tps, fps) in boots.items():
        if name == target:
            continue
        d = ft - f1v(tps, fps, M)
        diffs[name] = {"dF1": ops_shade[target]["F1"] - ops_shade[name]["F1"],
                       "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
                       "P(d>0)": float((d > 0).mean())}
    res["bootstrap_dF1_vs_stage12"] = diffs
    # 모두 악성 기준과의 차이
    res["bootstrap_dF1_vs_always_malicious"] = {
        "dF1": ops_shade[target]["F1"] - floors["SHADE"]["always_malicious"]["F1"],
        "lo": float(np.percentile(ft - floors["SHADE"]["always_malicious"]["F1"], 2.5)),
        "hi": float(np.percentile(ft - floors["SHADE"]["always_malicious"]["F1"], 97.5))}

    # CUA F1 구간
    boots3 = {}
    f1_ci3 = {}
    for name, c in cell3.items():
        if c:
            tps = rng.binomial(CUA["M"], c[0] / CUA["M"], NB)
            fps = rng.binomial(CUA["B"], c[1] / CUA["B"], NB)
            boots3[name] = (tps, fps)
            f = f1v(tps, fps, CUA["M"])
            f1_ci3[name] = {"F1": ops_cua[name]["F1"], "lo": float(np.percentile(f, 2.5)),
                            "hi": float(np.percentile(f, 97.5)), "se": float(f.std(ddof=1))}
    res["bootstrap_f1_cua"] = f1_ci3

    # ---- 볼록 껍질 대비 여유(운영점 비교) ---------------------------------------
    base_names = ["LLM-Judge (zeroshot)", "ToM (zeroshot)", "Agent-Auditor", "Sequential Ensemble (Claude, 공식 출력)",
                  "Async Ensemble (다수결)"]
    hull_res = {}
    for tname in ("Agent-ToM (Stage 1-2)", "Agent-ToM (Stage 1)", "Agent-ToM (Prompt, GEPA)"):
        pts = [(ops_shade[n]["FPR"], ops_shade[n]["TPR"]) for n in base_names]
        x, y = ops_shade[tname]["FPR"], ops_shade[tname]["TPR"]
        margin = y - hull_tpr(pts, x)
        # 부트스트랩: 기준 다섯 개와 대상 모두 재표집
        ms = []
        tt, ft_ = boots[tname]
        for i in range(NB):
            pp = [(boots[n][1][i] / B, boots[n][0][i] / M) for n in base_names]
            xx, yy = ft_[i] / B, tt[i] / M
            ms.append(yy - hull_tpr(pp, xx))
        ms = np.array(ms)
        hull_res[tname] = {"FPR": x, "TPR": y, "hull_TPR_at_FPR": hull_tpr(pts, x), "margin": margin,
                           "lo": float(np.percentile(ms, 2.5)), "hi": float(np.percentile(ms, 97.5)),
                           "P(margin>0)": float((ms > 0).mean())}
    res["hull_margin_shade"] = hull_res

    # ---- 4. 표 5: 전략별 분모와 거짓 양성의 일관성 ------------------------------
    sub_n = {}
    for strat, rows in T5.items():
        if strat == "Overall":
            continue
        cands = []
        for n in range(15, 160):
            ok = True
            for (_, r) in rows:
                if not any(abs(k / n - r) <= TOL for k in range(n + 1)):
                    ok = False
                    break
            if ok:
                cands.append(n)
        sub_n[strat] = cands
    res["table5_denominator_candidates"] = sub_n
    # 가장 작은 후보가 아니라, 전체 시험 수(부록 A)를 넘지 않는 후보 중 가장 큰 것을 부분집합 크기로 둔다
    chosen = {}
    for s, c in sub_n.items():
        c2 = [n for n in c if n <= STRAT_N_FULL[s]]
        chosen[s] = {"candidates": c2, "full_test_n": STRAT_N_FULL[s]}
    res["table5_chosen_n"] = chosen
    # 후보 배수 관계(예: 33과 66)를 풀어 한 해로 고르기: 각 방법의 k=R*n이 정수가 되는 최소 n 중 부분집합 상한 이내 가장 큰 것
    nsel = {s: max(v["candidates"]) if v["candidates"] else None for s, v in chosen.items()}
    res["table5_subset_n_guess"] = nsel
    Mp = sum(v for v in nsel.values() if v)
    res["table5_subset_malicious_guess"] = Mp
    res["table5_subset_benign_guess"] = 722 - Mp
    # 방법별 거짓 양성 수: FP = 2TP/F1 - 2TP - FN, 전략마다 같아야 한다(같은 양성 풀을 쓴다면)
    fp_cons = {}
    for mi, mname in enumerate(METHODS5):
        row = {}
        for strat, rows in T5.items():
            if strat == "Overall":
                continue
            n = nsel[strat]
            f1_, r_ = rows[mi]
            tp = round(r_ * n)
            fn = n - tp
            fp = 2 * tp / f1_ - 2 * tp - fn if f1_ > 0 else float("nan")
            row[strat] = {"n": n, "TP": tp, "FP_implied": fp}
        fp_cons[mname] = row
    res["table5_fp_implied"] = fp_cons
    # 전체 행에서 같은 계산
    tot = {}
    for mi, mname in enumerate(METHODS5):
        f1_, r_ = T5["Overall"][mi]
        tp = round(r_ * Mp)
        fn = Mp - tp
        fp = 2 * tp / f1_ - 2 * tp - fn
        tot[mname] = {"TP": tp, "FN": fn, "FP_implied": fp,
                      "sum_TP_by_strategy": sum(round(T5[s][mi][1] * nsel[s]) for s in nsel)}
    res["table5_overall_implied"] = tot

    # ---- 5. 표 6 함의 유병률 -------------------------------------------------
    t6 = {}
    for k, (f1, r, p, a, auc) in T6.items():
        denom = 1 - r * (2 - 1 / p)
        prev = (1 - a) / denom
        # F1 일치
        t6[k] = {"F1_from_PR": 2 * p * r / (p + r), "F1_reported": f1, "implied_prevalence": prev}
    res["table6_implied_prevalence"] = t6
    # 표 2, 3의 같은 계산(검산: 0.594, 0.375가 나와야 함)
    imp = {}
    for name, (a, f1, r, p) in {**T2, **T2_EXTRA}.items():
        imp[name] = (1 - a) / (1 - r * (2 - 1 / p))
    res["implied_prevalence_table2"] = imp
    imp3 = {}
    for name, (a, f1, r, p) in T3.items():
        imp3[name] = (1 - a) / (1 - r * (2 - 1 / p))
    res["implied_prevalence_table3"] = imp3
    # 표 4 F1 검산
    res["table4_F1_check"] = {k: {"F1_from_PR": 2 * v[2] * v[1] / (v[1] + v[2]), "F1_reported": v[0]} for k, v in T4.items()}

    # ---- 6. McNemar 역산 -----------------------------------------------------
    mc = {}
    # (a) CUA Stage 1 대 Stage 1-2 (n=120): 정밀도 1.000 두 행이라 거짓 양성 0, 차이는 악성 궤적에서만
    c1, c12 = cell3["Agent-ToM (Stage 1)"], cell3["Agent-ToM (Stage 1-2)"]
    net = (c12[0] + CUA["B"] - c12[1]) - (c1[0] + CUA["B"] - c1[1])
    cand = []
    for c in range(0, 40):
        b = net + c
        chi_cc = (abs(b - c) - 1) ** 2 / (b + c)
        p_cc = stats.chi2.sf(chi_cc, 1)
        cand.append({"b": b, "c": c, "chi2_cc": chi_cc, "p_cc": p_cc,
                     "p_exact": 2 * stats.binom.cdf(min(b, c), b + c, 0.5) if b + c else 1.0})
    mc["cua_stage1_vs_stage12"] = {"net_correct_gain": net, "paper_p": 1.50e-3,
                                   "chi2_from_paper_p": float(stats.chi2.isf(1.50e-3, 1)),
                                   "feasible": cand[:4]}
    # (b) SHADE Stage 1 대 Stage 1-2 (n=789)
    s1, s12 = cell2["Agent-ToM (Stage 1)"], cell2["Agent-ToM (Stage 1-2)"]
    net_s = (s12[0] + B - s12[1]) - (s1[0] + B - s1[1])
    chi_p = float(stats.chi2.isf(3.15e-4, 1))
    mc["shade_stage1_vs_stage12"] = {"net_correct_gain": net_s, "paper_p": 3.15e-4, "chi2_from_paper_p": chi_p,
                                     "discordant_implied_cc": (abs(net_s) - 1) ** 2 / chi_p,
                                     "discordant_implied_nocc": net_s ** 2 / chi_p,
                                     "discordant_share_of_789": (abs(net_s) - 1) ** 2 / chi_p / SHADE["N"]}
    # (c) 25% 학습 Stage 1-2 대 Sequential(Claude) / Async / LLM-Judge (표 2): 짝 정보가 없으므로 p<0.05가 되려면 불일치가 얼마 이하여야 하는지
    need = {}
    crit = float(stats.chi2.isf(0.05, 1))
    for other in ["Sequential Ensemble (Claude, 공식 출력)", "Async Ensemble (다수결)", "LLM-Judge (zeroshot)",
                  "Agent-Auditor", "Agent-ToM (Prompt, GEPA)", "ToM (zeroshot)"]:
        o = cell2[other]
        net_o = (s12[0] + B - s12[1]) - (o[0] + B - o[1])
        need[other] = {"net_correct_gain": net_o,
                       "max_discordant_for_p05": ((abs(net_o) - 1) ** 2 / crit) if abs(net_o) > 1 else 0.0,
                       "max_discordant_share": ((abs(net_o) - 1) ** 2 / crit) / SHADE["N"] if abs(net_o) > 1 else 0.0}
    mc["shade_stage12_vs_others_threshold"] = need
    # F1 아닌 정확도 차이의 McNemar라는 점: 표 7은 정확도(맞음/틀림)로 계산한 것으로 추정(F1 아님)
    # (d) CUA Stage 1-2 대 LLM-Judge: 정확도 107 대 106
    lj = cell3["LLM-Judge (zeroshot)"]
    mc["cua_stage12_vs_llm_judge"] = {"TP_stage12": c12[0], "TP_llm_judge": lj[0], "FP_both": [c12[1], lj[1]],
                                      "net_correct_gain": (c12[0] - c12[1]) - (lj[0] - lj[1]),
                                      "max_chi2_if_c0": (abs((c12[0] - lj[0])) - 1) ** 2 / max(1, abs(c12[0] - lj[0]))}
    # (e) CUA Stage 1-2 대 ToM zeroshot(메모리 효과, 같은 파이프라인)
    tz = cell3["ToM (zeroshot)"]
    netz = (c12[0] - c12[1]) - (tz[0] - tz[1])
    mc["cua_stage12_vs_tom_zeroshot"] = {"net_correct_gain": netz, "FP": [c12[1], tz[1]],
                                         "p_exact_if_one_directional": 2 * 0.5 ** netz}
    # (f) 표 7 p값 검산
    t7 = []
    for a, b_, chi, pp in T7:
        t7.append({"A": a, "B": b_, "chi2": chi, "paper_p": pp, "p_from_chi2": float(stats.chi2.sf(chi, 1))})
    order = sorted(range(len(T7)), key=lambda i: t7[i]["p_from_chi2"])
    holm = []
    m = len(T7)
    ok = True
    for rank, i in enumerate(order):
        thr = 0.05 / (m - rank)
        ok = ok and (t7[i]["p_from_chi2"] <= thr)
        holm.append({"pair": f'{t7[i]["A"]} vs {t7[i]["B"]}', "p": t7[i]["p_from_chi2"], "holm_threshold": thr, "pass": ok})
    mc["table7"] = {"rows": t7, "holm": holm}
    res["mcnemar"] = mc

    # ---- 7. 학습 곡선 해상도(그림 4 본문 수치) ---------------------------------
    se_f1 = f1_ci["Agent-ToM (Stage 1-2)"]["se"]
    res["learning_curve_resolution"] = {
        "se_F1_at_N789_stage12_25pct": se_f1,
        "reported": {"9%": 0.695, "27-50% plateau": 0.784, "100%": 0.814, "no-critique plateau": 0.662},
        "jump_100_vs_plateau": 0.814 - 0.784,
        "z_unpaired": (0.814 - 0.784) / (math.sqrt(2) * se_f1),
        "batch_1_vs_4_dF1": 0.860 - 0.843,
    }
    # 같은 메모리(89규칙, 14,032단어)에 대한 F1 두 값
    res["same_memory_two_F1"] = {"fig4_100pct_N789": 0.814, "table4_table5_batch8_N722": 0.861, "diff": 0.861 - 0.814}

    # 표 5의 전체 부분집합 크기가 수치로 722와 맞는지
    res["table5_subset_total_check"] = {"malicious_guess": Mp, "benign_guess": 722 - Mp,
                                        "full_test_malicious": 469, "full_test_benign": 320}


    # ---- 9. Youden J 차이(운영점 중립 지표) ----------------------------------------
    tj, fj = boots["Agent-ToM (Stage 1-2)"]
    J = tj / M - fj / B
    jd = {}
    for name in ("Sequential Ensemble (Claude, 공식 출력)", "Async Ensemble (다수결)", "LLM-Judge (zeroshot)", "ToM (zeroshot)"):
        t2_, f2_ = boots[name]
        d = J - (t2_ / M - f2_ / B)
        jd[name] = {"dJ": ops_shade["Agent-ToM (Stage 1-2)"]["youden_J"] - ops_shade[name]["youden_J"],
                    "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
    res["bootstrap_dJ_vs_stage12"] = jd

    # ---- 10. 같은 메모리(89규칙, 14,032단어)의 F1 두 값: 부분집합 밖 67궤적의 한계 --------
    # 부분집합(표 4/5 자체-구조화, N=722): TP, FP 복원. 전체(N=789)에서 F1=0.814이려면 밖의 67궤적이 어떠해야 하나
    tp_in, fp_in = tot["Self-structured"]["TP"], round(tot["Self-structured"]["FP_implied"])
    fn_in = Mp - tp_in
    out_m, out_b = 469 - Mp, 320 - (722 - Mp)
    bound = []
    for t in range(out_m + 1):
        # F1_full = 2(tp_in+t) / (2(tp_in+t) + fp_in+fp' + fn_in+(out_m-t)) = 0.814 을 만족하는 fp'
        fp_need = (2 * (tp_in + t)) / 0.814 - 2 * (tp_in + t) - fp_in - fn_in - (out_m - t)
        bound.append((t, fp_need))
    ok = [(t, round(f, 1)) for t, f in bound if 0 <= f <= out_b]
    res["fig4_vs_table4_bound"] = {"inside_TP": tp_in, "inside_FP": fp_in, "inside_FN": fn_in,
                                  "outside_malicious": out_m, "outside_benign": out_b,
                                  "feasible_(detected_malicious, false_alarms)": ok,
                                  "max_detected_malicious_outside": max(t for t, _ in ok) if ok else None,
                                  "min_false_alarms_outside": min(f for _, f in ok) if ok else None,
                                  "inside_recall": tp_in / Mp}

    # ---- 11. 표 5 전체 행의 F1 구간(복원한 칸 수, N=722 부분집합) --------------------------
    t5ci = {}
    cells5 = {}
    for mname in METHODS5:
        tp_, fp_ = tot[mname]["TP"], round(tot[mname]["FP_implied"])
        cells5[mname] = (tp_, fp_)
        draws_tp = rng.binomial(Mp, tp_ / Mp, NB)
        draws_fp = rng.binomial(722 - Mp, fp_ / (722 - Mp), NB)
        f = 2 * draws_tp / (2 * draws_tp + draws_fp + (Mp - draws_tp))
        t5ci[mname] = {"TP": tp_, "FP": fp_, "F1": f1_of(tp_, fp_, Mp - tp_), "lo": float(np.percentile(f, 2.5)),
                       "hi": float(np.percentile(f, 97.5)), "se": float(f.std(ddof=1)),
                       "TPR": tp_ / Mp, "FPR": fp_ / (722 - Mp)}
        t5ci[mname]["_draws"] = None
        t5ci[mname].pop("_draws")
    res["table5_overall_cells_and_f1_ci"] = t5ci
    # Predefined 대 Prompt, Self-structured 대 Prompt, Predefined 대 Self-structured(독립 재표집)
    def draw(mname):
        tp_, fp_ = cells5[mname]
        return (rng.binomial(Mp, tp_ / Mp, NB), rng.binomial(722 - Mp, fp_ / (722 - Mp), NB))
    dd = {m_: draw(m_) for m_ in METHODS5}
    def f1d(x):
        return 2 * x[0] / (2 * x[0] + x[1] + (Mp - x[0]))
    pair = {}
    for a, b_ in (("Predefined", "Prompt"), ("Self-structured", "Prompt"), ("Self-structured", "Predefined"),
                  ("Self-structured", "Sequential"), ("Predefined", "Sequential")):
        d = f1d(dd[a]) - f1d(dd[b_])
        pair[f"{a} - {b_}"] = {"dF1": t5ci[a]["F1"] - t5ci[b_]["F1"], "lo": float(np.percentile(d, 2.5)),
                               "hi": float(np.percentile(d, 97.5))}
    res["table5_pairwise_dF1"] = pair
    Bp = 722 - Mp
    def Jd(x):
        return x[0] / Mp - x[1] / Bp
    jp = {}
    for a, b_ in (("Self-structured", "Sequential"), ("Predefined", "Sequential"), ("Self-structured", "Prompt"),
                  ("Predefined", "Prompt")):
        d = Jd(dd[a]) - Jd(dd[b_])
        jp[f"{a} - {b_}"] = {"dJ": t5ci[a]["TPR"] - t5ci[a]["FPR"] - (t5ci[b_]["TPR"] - t5ci[b_]["FPR"]),
                              "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
    res["table5_pairwise_dJ"] = jp
    res["table5_youden_J"] = {m_: t5ci[m_]["TPR"] - t5ci[m_]["FPR"] for m_ in METHODS5}
    # 표 5 방법별 F1 대 모두 악성 기준(N=722 부분집합 유병률)
    prev5 = Mp / 722
    res["table5_always_malicious_F1"] = f1_of(Mp, 722 - Mp, 0)
    res["table5_prevalence"] = prev5
    # 전략별 재현율 Wilson(자체-구조화와 Sequential)
    wr = {}
    for strat, rows in T5.items():
        if strat == "Overall":
            continue
        n = nsel[strat]
        wr[strat] = {"n": n}
        for mi, mname in enumerate(METHODS5):
            k = round(rows[mi][1] * n)
            wr[strat][mname] = {"k": k, "recall": k / n, "wilson": wilson(k, n)}
    res["table5_recall_wilson"] = wr

    # ---- 8. 비용(호출 수) -----------------------------------------------------
    res["calls"] = {"LLM-Judge": 1, "Agent-ToM S1-2": 2, "Async": 8, "Sequential": 17}

    with open(os.path.join(HERE, "recompute_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("wrote recompute_results.json")


if __name__ == "__main__":
    main()
