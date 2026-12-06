"""Abstain and Validate(arXiv:2510.03217) 논문 표·본문 수치의 재계산.

입력은 모두 논문 본문·그림 범례·표에서 옮긴 상수다(그림의 곡선은 읽지 않는다). 모델 호출·실험은 하지 않는다.
실행: cd analysis && OMP_NUM_THREADS=1 python3 -I recompute.py   (numpy, scipy, 수 초)
결과: recompute_results.json
"""
import json
import math

import numpy as np
from scipy import stats

OUT = {}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def wilson_p(p, n, z=1.959964):
    """비율 p(소수 가능)를 n개 단위의 이항으로 본 Wilson 구간. 버그별 비율의 평균이면 분산의 상한."""
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


# ---------------------------------------------------------------- 1. 기권 정수 복원 (표 1, §6.1, 그림 4, 8, 9)
N, FIX = 174, 47                      # 27.01% = 47/174 (§6.1 "prevalence 27%")
OUT["A1_integer_checks"] = {
    "prevalence_47_of_174_pct": round(47 / 174 * 100, 2),            # 27.01 (그림 4, 논문 27.01%)
    "pass20_abstention_17_of_38_pct": round(17 / 38 * 100, 2),        # 44.74 (논문 44.74%)
    "pass20_if_17_of_39_pct": round(17 / 39 * 100, 2),
    "pass20_if_18_of_39_pct": round(18 / 39 * 100, 2),
    "pass20_if_18_of_38_pct": round(18 / 38 * 100, 2),
    "fpr_21_of_127_pct": round(21 / 127 * 100, 2),                    # 16.54 (논문 16.5%)
    "fpr_22_of_127_pct": round(22 / 127 * 100, 2),
    "note": "17/38(44.74)과 21/127(16.5)이 함께 맞는다. 즉 B'=38, 통과 17, 오통과 21. 그림 8·9와 본문은 39개라고 쓴다(한 건 차이).",
}

# 무작위 기권(같은 개수를 무작위로 통과)의 통과한 '해결 가능 버그' 수: 초기하
A2 = {}
for n_acc, tp in [(38, 17), (39, 17), (39, 18)]:
    hg = stats.hypergeom(N, FIX, n_acc)
    A2[f"n{n_acc}_tp{tp}"] = {
        "expected_fixable_kept": round(hg.mean(), 2),
        "p_ge": float(hg.sf(tp - 1)),
        "precision": round(tp / n_acc, 3),
        "recall": round(tp / FIX, 3),
        "lift_over_prevalence": round(tp / n_acc / (FIX / N), 2),
    }
OUT["A2_random_abstention_hypergeom"] = A2

# AP 0.434 vs 0.389, 유병률 0.27: 양성 47개짜리 AP의 대략 표준오차(보수적 이항 근사)
OUT["A3_ap"] = {
    "ap_r2": 0.434, "ap_r1": 0.389, "prevalence": 0.27,
    "se_approx_r2": round(math.sqrt(0.434 * 0.566 / 47), 3),
    "diff_r2_r1": round(0.434 - 0.389, 3),
    "z_unpaired_approx": round((0.434 - 0.389) / math.sqrt(2 * (0.434 * 0.566 / 47)), 2),
    "note": "같은 174개 버그라 짝지어진 비교면 더 좁아지지만 논문에 구간·검정이 없다. 비짝 근사로는 0.045 차이가 SE 0.07 안.",
}

# ---------------------------------------------------------------- 2. 깔때기: 버그 수 x 비율 = 기대 보인 해결 수(k=1), 최악 분산 Wilson
# (이름, 버그 수, filtered pass@1 또는 accept@1, 기준 비율, 기준 버그 수)
FUN = [
    ("no_filter", 174, 0.1129, None, None),
    ("abstention_r2", 39, 0.2105, 0.1129, 174),        # 그림 9 표기는 21.5%
    ("build_and_test", 163, 0.14, None, None),
    ("validation_binary", 146, 0.16, 0.14, 163),
    ("validation_p75", 107, 0.21, 0.14, 163),
    ("validation_p90", 59, 0.29, 0.14, 163),
    ("nospec_p75", 119, 0.16, 0.14, 163),
    ("nospec_p90", 79, 0.22, 0.14, 163),
    ("combined_binary", 33, 0.29, 0.1129, 174),
    ("combined_p75", 25, 0.35, 0.1129, 174),
    ("combined_p90", 12, 0.53, 0.1129, 174),
]
rows = []
for name, nb, r, ref, refn in FUN:
    row = {"name": name, "bugs": nb, "rate_at_1": r,
           "expected_correct_shown_at1": round(nb * r, 2),
           "wilson_worst_var": wilson_p(r, nb)}
    if ref is not None:
        floor = nb * ref
        row["random_bug_subset_floor_correct"] = round(floor, 2)
        row["ratio_to_floor"] = round(nb * r / floor, 2)
        # 기준 비율을 상수로 보고 최악 분산 z (하한 근사). 기준 쪽 불확실성은 무시하지 않고 합산
        se = math.sqrt(r * (1 - r) / nb + ref * (1 - ref) / refn)
        z = (r - ref) / se
        row["z_worstvar"] = round(z, 2)
        row["p_two_sided"] = float(2 * stats.norm.sf(abs(z)))
    rows.append(row)
# Holm: 기준과 비교한 10개 행
ps = [(i, r["p_two_sided"]) for i, r in enumerate(rows) if "p_two_sided" in r]
order = sorted(ps, key=lambda t: t[1])
m = len(order)
running = 0.0
for rank, (i, p) in enumerate(order):
    adj = min(1.0, (m - rank) * p)
    running = max(running, adj)
    rows[i]["p_holm"] = float(running)
OUT["B_funnel"] = rows
OUT["B_funnel_note"] = ("버그별 비율의 평균이라 분산이 Bernoulli(평균, 버그 수)를 넘지 않는다는 상한으로 Wilson을 썼다. "
                         "기준은 전체 버그(또는 build-and-test)이고 부분집합 대 상위집합이라 독립이 아니며 선택 효과가 있다. "
                         "pass@1 평균 = 보인 패치 하나의 기대 정답이므로 버그 수 x 비율 = 기대 정답 수가 맞다.")

# 해결 가능한 총 기대 정답(k=1, 필터 없음) 대비 보존율
base_total = 174 * 0.1129
OUT["B2_yield_vs_unfiltered"] = {
    "unfiltered_expected_correct_at1": round(base_total, 2),
    **{r["name"]: round(r["expected_correct_shown_at1"] / base_total, 3) for r in rows if r["name"].startswith(("abst", "comb"))},
}

# ---------------------------------------------------------------- 3. 표 4(이진 판정)에서 혼동행렬 복원
def confusion(prev, tpr, prec_true):
    # prec = prev*tpr / (prev*tpr + (1-prev)*fpr)
    fpr = prev * tpr * (1 - prec_true) / (prec_true * (1 - prev))
    acc = prev * tpr + (1 - prev) * fpr
    return {"prevalence": prev, "TPR": tpr, "FPR_implied": round(fpr, 3), "TNR_implied": round(1 - fpr, 3),
            "accept_rate": round(acc, 3), "precision_true": prec_true,
            "youden_J": round(tpr - fpr, 3), "LR_plus": round(tpr / fpr, 2) if fpr > 0 else None}

spec = confusion(0.19, 0.76, 0.30)
nospec = confusion(0.19, 1.00, 0.20)
# FALSE 쪽 정밀도로 역검산
def neg_precision(prev, tpr, fpr):
    tn = (1 - prev) * (1 - fpr)
    fn = prev * (1 - tpr)
    return tn / (tn + fn) if tn + fn > 0 else None

spec["neg_precision_check"] = round(neg_precision(0.19, 0.76, spec["FPR_implied"]), 3)      # 표 4: 0.91
spec["TNR_in_table4_recall_FALSE"] = 0.58
nospec["neg_precision_check"] = round(neg_precision(0.19, 1.0, nospec["FPR_implied"]) or 0, 3)  # 표 4: 0.99
nospec["TNR_in_table4_recall_FALSE"] = 0.07
OUT["C_table4_confusion"] = {
    "spec": spec, "nospec": nospec,
    "text_FPR_spec": 0.28, "text_FPR_nospec": 0.64,
    "precision_if_text_FPR_spec": round(0.19 * 0.76 / (0.19 * 0.76 + 0.81 * 0.28), 3),
    "note": "표 4의 정밀도·재현율로 복원한 FPR(0.42, 0.94)이 본문 §6.2의 FPR(0.28, 0.64)과 다르다. 본문 FPR로는 정밀도 0.39가 되어 표 4의 0.30과 맞지 않는다. 분모 정의(버그 평균 대 풀링)가 다를 수 있으나 논문에 설명이 없다.",
}
# 상수 기준선: 항상 수용 = 유병률, no-spec 이진은 94%를 수용
OUT["C2_constant_floors"] = {
    "always_accept_precision": 0.19,
    "nospec_binary_accept_rate": nospec["accept_rate"],
    "spec_binary_accept_rate": spec["accept_rate"],
    "nospec_precision_lift": round(0.20 / 0.19, 2),
    "spec_precision_lift": round(0.30 / 0.19, 2),
}

# 백분위 컷: 수용 비율 a, 본문 FPR 사용 -> 암시 TPR, 정밀도
P = {}
for name, a, fpr in [("spec_p75", 0.25, 0.13), ("spec_p90", 0.10, 0.04), ("nospec_p75", 0.25, 0.15), ("nospec_p90", 0.10, 0.06)]:
    tpr = (a - 0.81 * fpr) / 0.19
    P[name] = {"accept_share": a, "text_FPR": fpr, "implied_TPR": round(tpr, 3),
               "implied_precision": round(0.19 * tpr / a, 3), "lift_over_prev": round(0.19 * tpr / a / 0.19, 2)}
OUT["C3_percentile_implied"] = P
OUT["C3_note"] = ("수용 비율이 a라면 정밀도 = 0.19 x TPR / a. 본문 FPR(0.13, 0.04)로 복원하면 p75의 TPR이 0.76으로 이진 판정(TPR 0.76, FPR 0.42)과 같아지는데, "
                  "p75는 이진 수용의 부분집합이라 FPR만 0.42에서 0.13으로 줄고 TPR이 그대로이려면 정답 패치가 모두 상위 25%여야 한다. 부록 C.1의 버그 평균 재현율은 0.54, 0.36, 0.16이다. "
                  "본문 FPR의 분모가 표 4와 다르다고 보는 것이 자연스럽지만 논문에 정의가 없다. p90 정밀도는 약 0.68(3.6배)로 복원되어 '최대 3배'와 같은 방향이다.")


# ---------------------------------------------------------------- 3b. 재현율 삼각 측량: 그림 7(-2,-4,-7pp), 부록 C.1(0.54, 0.36, 0.16), 풀링 TPR
RET = {}
for name, drop, bug_avg in [("binary", 0.02, 0.54), ("p75", 0.04, 0.36), ("p90", 0.07, 0.16)]:
    RET[name] = {"retained_if_base_0.1129": round(1 - drop / 0.1129, 2), "retained_if_base_0.14": round(1 - drop / 0.14, 2),
                 "bug_averaged_recall_appendix_C1": bug_avg}
OUT["C4_recall_triangulation"] = {**RET, "note": "그림 7의 (pass & validation)@1 감소분(본문 2, 4, 7pp)을 기준 pass@1로 나눈 보존율은 이진 82%, p75 65%, p90 38%(기준 0.1129)다. "
    "부록 C.1의 버그 평균 재현율은 0.54, 0.36, 0.16으로 훨씬 낮다. 풀링(패치 수 가중) 값이 높고 버그 평균이 낮다는 것은 검증이 정답 패치가 많은 쉬운 버그에서 더 잘 수용한다는 뜻이다."}

# ---------------------------------------------------------------- 4. 헤드라인 산술
OUT["D_headline_arithmetic"] = {
    "abstention_r2_gain_pp_k1": round((0.2105 - 0.1129) * 100, 2),
    "abstention_r2_gain_pp_k20": round((0.4474 - 0.2701) * 100, 2),
    "abstract_says_up_to_pp": 13,
    "validation_p90_vs_build_test_pp": round((0.29 - 0.14) * 100, 1),
    "validation_p90_vs_no_filter_pp": round((0.29 - 0.1129) * 100, 1),
    "combined_p90_vs_build_test_pp": round((0.53 - 0.14) * 100, 1),       # 초록 39
    "combined_p90_vs_no_filter_pp": round((0.53 - 0.1129) * 100, 1),
    "combined_binary_minus_validation_binary_pp": round((0.29 - 0.16) * 100, 1),   # 본문 +13
    "combined_binary_minus_abstention_pp": round((0.29 - 0.2105) * 100, 1),         # 본문 +5 (반올림 0.24)
    "validation_p90_relative_to_build_test": round(0.29 / 0.14, 2),
    "fig9_abstention_rate_vs_text": [0.215, 0.2105],
}

# ---------------------------------------------------------------- 5. NPE·sanitizer
def two_prop(p1, n1, p0, n0):
    se = math.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    z = (p1 - p0) / se
    return round(z, 2), float(2 * stats.norm.sf(abs(z)))

NPE = {}
for name, nb, r in [("validation_binary", 104, None), ("validation_p75", 43, 0.38 + 0.08), ("validation_p90", 21, 0.62),
                    ("nospec_p75", 53, 0.38 + 0.20), ("nospec_p90", 24, 0.38 + 0.24)]:
    if r is None:
        continue
    z, p = two_prop(r, nb, 0.38, 135)
    NPE[name] = {"bugs": nb, "accept_at1": round(r, 2), "wilson_worst_var": wilson_p(r, nb), "z": z, "p": p}
OUT["E_npe"] = {"baseline": {"bugs": 135, "accept_at1": 0.38, "wilson": wilson_p(0.38, 135)}, "arms": NPE,
                "note": "NPE: 기준 0.38(135개), p90 0.62(21개). 라벨 일부는 저자 검사(배치 중 검증을 통과해 소유자에게 간 패치와 아닌 패치의 라벨러가 다름)."}
z, p = two_prop(0.62, 15, 0.50, 48)
z2, p2 = two_prop(0.65, 21, 0.50, 48)
OUT["E_sanitizer"] = {"validation_p90": {"bugs": 15, "accept_at1": 0.62, "wilson_worst_var": wilson_p(0.62, 15), "z": z, "p": p},
                      "nospec_p90": {"bugs": 21, "accept_at1": 0.65, "wilson_worst_var": wilson_p(0.65, 21), "z": z2, "p": p2},
                      "repro_test": {"bugs": 48, "accept_at1": 0.50, "wilson_worst_var": wilson_p(0.50, 48),
                                     "k4_accept": 0.74, "note": "k=4면 재현 테스트 통과 패치를 무작위로 4개 보는 것이 모든 검증 변형 k=1보다 높다"}}

# ---------------------------------------------------------------- 6. 임계값 선택의 후행성
OUT["F_multiplicity"] = {
    "configs_reported_on_same_174": ["r1", "r2", "val-binary", "val-p75", "val-p90", "nospec-binary", "nospec-p75", "nospec-p90",
                                      "comb-binary", "comb-p75", "comb-p90"],
    "tau_dev_set": "tau=0.5는 별도 개발 집합에서 선택(§6.1), p75와 p90은 개발 집합 없이 평가 집합 점수의 백분위(§3.2.6)",
    "n_configs": 11,
}

with open("recompute_results.json", "w", encoding="utf-8") as f:
    json.dump(OUT, f, ensure_ascii=False, indent=1)
print(json.dumps({k: OUT[k] for k in ["A1_integer_checks", "A2_random_abstention_hypergeom", "C_table4_confusion"]}, ensure_ascii=False, indent=1))
for r in OUT["B_funnel"]:
    print(r["name"], r["bugs"], r["rate_at_1"], r["expected_correct_shown_at1"], r["wilson_worst_var"], r.get("ratio_to_floor"), r.get("p_holm"))
print(OUT["C3_percentile_implied"])
print(OUT["D_headline_arithmetic"])
print(OUT["E_npe"]["arms"], OUT["E_sanitizer"])
