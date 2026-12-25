"""Chameleon(arXiv:2405.09818 v2)의 인쇄된 표로 사람 평가, 안전 평가, 벤치마크, 산술을 다시 계산한다.

H1 표 11–14: 승률 (승+0.5무)/N, 범주 합계와 전체의 일치, 본문 수치와 대조
H2 승률의 구간(프롬프트 단위 다항 부트스트랩)과 부호 검정(무 제외), Holm
H3 표 9·10: 범주별 가중 평균과 본문 수치, 범주별 차이의 표본 오차
H4 표 4: 세 평가자 일치도로 Fleiss κ 범위 추정(원 응답이 없어 가정이 필요), 무작위 평가자 기준과 비교
H5 표 5: 안전 평가 구간
B  표 6·7: 벤치마크 차이의 표본 오차(표준 분할 크기는 가정, 짝지은 정보가 없어 독립 비교)
A  산술: 토큰·단계·GPU 시간·6ND, 데이터 혼합, SFT 표 3, 이미지 토큰

실행: tools/memguard.sh 1024 python3 -I analysis/eval_check.py   (BLAS 스레드 1, 약 10초)
"""
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(0)
R = {}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def holm(ps):
    o = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1, run)
    return adj


# ---------------- H1 ----------------
# 표 11–14: (이름) -> {행: (승, 무, 패, 인쇄된 승률 %)}
T = {
    "Gemini+": {"Overall": (435, 362, 251, 58.8), "Advice": (48, 35, 24, 61.2), "Article": (14, 14, 4, 65.6), "Brainstorming": (101, 60, 34, 67.2),
                "Comparison": (41, 38, 22, 59.4), "Explanation": (65, 46, 40, 58.3), "How-to": (53, 51, 27, 59.9), "Hypothetical": (17, 24, 18, 49.2),
                "Identification": (39, 33, 25, 57.2), "Other": (24, 17, 14, 59.1), "Reasoning": (7, 8, 7, 50.0), "Report": (16, 22, 19, 47.4),
                "Story": (10, 14, 17, 41.5), "Mixed-modal": (194, 145, 102, 60.4), "Text-only": (241, 217, 149, 57.6)},
    "GPT-4V+": {"Overall": (375, 331, 342, 51.6), "Advice": (54, 27, 26, 63.1), "Article": (9, 11, 12, 45.3), "Brainstorming": (78, 57, 60, 54.6),
                "Comparison": (35, 35, 31, 52.0), "Explanation": (53, 56, 42, 53.6), "How-to": (49, 46, 36, 55.0), "Hypothetical": (23, 19, 17, 55.1),
                "Identification": (31, 26, 40, 45.4), "Other": (16, 13, 26, 40.9), "Reasoning": (11, 5, 6, 61.4), "Report": (16, 21, 20, 46.5),
                "Story": (0, 15, 26, 18.3), "Mixed-modal": (149, 119, 173, 47.3), "Text-only": (226, 212, 169, 54.7)},
    "Gemini": {"Overall": (561, 327, 160, 69.1), "Advice": (59, 25, 23, 66.8), "Article": (18, 11, 3, 73.4), "Brainstorming": (133, 42, 20, 79.0),
               "Comparison": (54, 29, 18, 67.8), "Explanation": (78, 51, 22, 68.5), "How-to": (65, 42, 24, 65.6), "Hypothetical": (27, 26, 6, 67.8),
               "Identification": (45, 30, 22, 61.9), "Other": (27, 23, 5, 70.0), "Reasoning": (11, 6, 5, 63.6), "Report": (30, 21, 6, 71.1),
               "Story": (14, 21, 6, 59.8), "Mixed-modal": (240, 123, 78, 68.4), "Text-only": (321, 204, 82, 69.7)},
    "GPT-4V": {"Overall": (482, 329, 237, 61.7), "Advice": (53, 30, 24, 63.6), "Article": (18, 9, 5, 70.3), "Brainstorming": (107, 53, 35, 68.5),
               "Comparison": (44, 35, 22, 60.9), "Explanation": (75, 36, 40, 61.6), "How-to": (51, 49, 31, 57.6), "Hypothetical": (20, 25, 14, 55.1),
               "Identification": (40, 29, 28, 56.2), "Other": (20, 22, 13, 56.4), "Reasoning": (10, 6, 6, 59.1), "Report": (25, 18, 14, 59.6),
               "Story": (19, 17, 5, 67.1), "Mixed-modal": (191, 125, 125, 57.5), "Text-only": (291, 204, 112, 64.7)},
}
CATS = ["Advice", "Article", "Brainstorming", "Comparison", "Explanation", "How-to", "Hypothetical", "Identification", "Other", "Reasoning", "Report", "Story"]
H1 = {"win_rate_mismatch_rows": [], "sum_checks": {}}
for b, rows in T.items():
    for r, (w, t, l, pr) in rows.items():
        n = w + t + l
        calc = 100 * (w + 0.5 * t) / n
        if abs(calc - pr) > 0.06:
            H1["win_rate_mismatch_rows"].append([b, r, n, round(calc, 2), pr])
    ov = np.array(rows["Overall"][:3])
    cs = np.sum([rows[c][:3] for c in CATS], axis=0)
    ms = np.array(rows["Mixed-modal"][:3]) + np.array(rows["Text-only"][:3])
    H1["sum_checks"][b] = {"overall": ov.tolist(), "sum_of_12_categories": cs.tolist(), "mixed_plus_text": ms.tolist(), "n": int(ov.sum())}
n_by_cat = {c: sum(T["Gemini+"][c][:3]) for c in CATS}
H1["n_by_category"] = n_by_cat
H1["text_claim_vs_table"] = {
    "paper_text_win_rates_%": {"Gemini+": 60.4, "GPT-4V+": 51.6, "Gemini": 69.1, "GPT-4V": 61.7},
    "table_overall_recomputed_%": {b: round(100 * (T[b]["Overall"][0] + 0.5 * T[b]["Overall"][1]) / 1048, 2) for b in T},
    "table_mixed_modal_prompts_%": {b: round(100 * (T[b]["Mixed-modal"][0] + 0.5 * T[b]["Mixed-modal"][1]) / 441, 2) for b in T},
    "note": "본문(§1, §4.2)의 Gemini+ 60.4%는 표 11 전체(58.8%)가 아니라 혼합 모달 프롬프트 441개 부분집합의 값이다. 같은 문단의 승·무·패 41.5/34.5/24.0은 전체 표 값이다(1.65점 차).",
}
R["H1_tables_11_14"] = H1

# ---------------- H2 ----------------
H2 = {}
holm_in = []
for b, rows in T.items():
    for r in ("Overall", "Mixed-modal", "Text-only"):
        w, t, l = rows[r][:3]
        n = w + t + l
        draws = rng.multinomial(n, [w / n, t / n, l / n], size=20000)
        wr = (draws[:, 0] + 0.5 * draws[:, 1]) / n
        ci = [float(np.percentile(wr, 2.5)) * 100, float(np.percentile(wr, 97.5)) * 100]
        sign_p = float(stats.binomtest(w, w + l, 0.5).pvalue)
        H2[f"{b}|{r}"] = {"n": n, "win_rate_%": round(100 * (w + 0.5 * t) / n, 2), "ci95_%": [round(ci[0], 1), round(ci[1], 1)],
                          "wins_vs_losses": [w, l], "sign_test_p": round(sign_p, 4), "tie_share_%": round(100 * t / n, 1)}
        if r == "Overall":
            holm_in.append((f"{b}|Overall", sign_p))
adj = holm([p for _, p in holm_in])
for (k, _), a in zip(holm_in, adj):
    H2[k]["sign_test_p_holm_over_4_overall"] = round(float(a), 4)

# 혼합 모달 대 텍스트만 부분집합의 승률 차이(독립 두 표본, 프롬프트당 점수 1/0.5/0의 분산 사용)
H2b = {}
for b, rows in T.items():
    stats_ = []
    for r in ("Mixed-modal", "Text-only"):
        w, t, l = rows[r][:3]
        n = w + t + l
        m = (w + 0.5 * t) / n
        v = (w + 0.25 * t) / n - m * m
        stats_.append((m, v, n))
    (m1, v1, n1), (m2, v2, n2) = stats_
    se = sqrt(v1 / n1 + v2 / n2)
    z = (m1 - m2) / se
    H2b[b] = {"mixed_minus_text_pt": round(100 * (m1 - m2), 1), "se_pt": round(100 * se, 1), "z": round(z, 2), "p": round(float(2 * (1 - stats.norm.cdf(abs(z)))), 4)}
ps_ = [H2b[b]["p"] for b in H2b]
for b, a in zip(H2b, holm(np.array(ps_))):
    H2b[b]["p_holm_over_4"] = round(float(a), 4)
H2["mixed_vs_text_only_difference"] = H2b
H2["note"] = ("구간은 승·무·패 다항 부트스트랩으로 프롬프트 표본 오차만 반영한다. 평가자 3명 다수결 노이즈와 평가자 개인 편향, 프롬프트 선정 편향은 반영하지 못한다. "
              "부호 검정은 무를 뺀 승 대 패이다.")
R["H2_win_rate_intervals"] = H2

# ---------------- H3 ----------------
F = {  # 표 9: 범주별 (충족, 부분, 불충족) %
    "Chameleon": [(69.2, 26.2, 4.7), (59.4, 37.5, 3.1), (57.9, 36.4, 5.6), (60.4, 34.7, 5.0), (53.0, 37.7, 9.3), (52.7, 40.5, 6.9), (55.9, 39.0, 5.1), (55.7, 33.0, 11.3), (41.8, 40.0, 18.2), (50.0, 13.6, 36.4), (49.1, 40.4, 10.5), (31.7, 63.4, 4.9)],
    "Gemini+": [(42.1, 56.1, 1.9), (40.6, 53.1, 6.3), (33.3, 61.5, 5.1), (47.5, 46.5, 5.9), (33.8, 61.6, 4.6), (43.5, 52.7, 3.8), (39.0, 47.5, 13.6), (33.0, 66.0, 1.0), (38.2, 41.8, 20.0), (27.3, 59.1, 13.6), (29.8, 61.4, 8.8), (39.0, 56.1, 4.9)],
    "GPT-4V+": [(43.9, 48.6, 7.5), (62.5, 37.5, 0.0), (47.7, 47.2, 5.1), (43.6, 44.6, 11.9), (41.7, 50.3, 7.9), (48.1, 41.2, 10.7), (42.4, 44.1, 13.6), (35.1, 55.7, 9.3), (50.9, 40.0, 9.1), (31.8, 54.5, 13.6), (38.6, 47.4, 14.0), (53.7, 43.9, 2.4)],
    "Gemini": [(21.5, 70.1, 8.4), (12.5, 84.4, 3.1), (18.5, 71.8, 9.7), (14.9, 76.2, 8.9), (15.2, 78.1, 6.6), (19.8, 74.0, 6.1), (30.5, 49.2, 20.3), (18.6, 75.3, 6.2), (14.5, 60.0, 25.5), (9.1, 77.3, 13.6), (12.3, 77.2, 10.5), (9.8, 82.9, 7.3)],
    "GPT-4V": [(23.4, 75.7, 0.9), (9.4, 90.6, 0.0), (27.2, 66.7, 6.2), (19.8, 72.3, 7.9), (19.9, 77.5, 2.6), (31.3, 67.2, 1.5), (32.2, 61.0, 6.8), (22.7, 68.0, 9.3), (18.2, 67.3, 14.5), (13.6, 81.8, 4.5), (22.8, 68.4, 8.8), (7.3, 90.2, 2.4)],
}
paper_overall = {"Chameleon": 55.2, "Gemini+": 37.6, "GPT-4V+": 44.7, "Gemini": 17.6, "GPT-4V": 23.1}
wts = np.array([n_by_cat[c] for c in CATS], float)
H3 = {"weighted_fulfills_from_table9_%": {}, "paper_text_%": paper_overall}
for m, rows in F.items():
    a = np.array(rows)
    H3["weighted_fulfills_from_table9_%"][m] = round(float((a[:, 0] * wts).sum() / wts.sum()), 2)
t10 = {"Chameleon": (55.3, 57.7), "Gemini+": (39.2, 36.4), "GPT-4V+": (42.6, 46.1), "Gemini": (19.7, 18.3), "GPT-4V": (24.3, 23.6)}
H3["weighted_fulfills_from_table10_%"] = {m: round((441 * a + 607 * b) / 1048, 2) for m, (a, b) in t10.items()}
H3["note_table_consistency"] = "표 9(범주별), 표 10(모달리티별), 본문(55.2%) 사이에 Chameleon 값이 각각 다르다. 반올림(범주별 n이 21–195)과 퍼센트 단위 정밀도로 설명되는 폭을 넘는지 아래 값을 본다."
# 범주별 Chameleon 대 GPT-4V+ 충족률 차이
rows = []
ps = []
for i, c in enumerate(CATS):
    n = int(wts[i])
    p1, p2 = F["Chameleon"][i][0] / 100, F["GPT-4V+"][i][0] / 100
    pp = (p1 + p2) / 2
    z = (p1 - p2) / sqrt(max(pp * (1 - pp), 1e-9) * 2 / n)
    pv = 2 * (1 - stats.norm.cdf(abs(z)))
    ps.append(pv)
    rows.append([c, n, F["Chameleon"][i][0], F["GPT-4V+"][i][0], round(pv, 3)])
adj = holm(np.array(ps))
H3["chameleon_vs_gpt4v+_fulfills_by_category"] = [r + [round(float(a), 3)] for r, a in zip(rows, adj)]
H3["n_categories_holm_sig_0.05"] = int((adj < 0.05).sum())
ov = {m: wilson(round(paper_overall[m] / 100 * 1048), 1048) for m in paper_overall}
H3["overall_fulfills_wilson95_n1048_%"] = {m: [round(100 * x, 1) for x in v] for m, v in ov.items()}
p1, p2 = 0.552, 0.447
se = sqrt(p1 * (1 - p1) / 1048 + p2 * (1 - p2) / 1048)
H3["chameleon_minus_gpt4v+_fulfills_diff_pt_independent_approx"] = [round(100 * (p1 - p2 - 1.96 * se), 1), round(100 * (p1 - p2 + 1.96 * se), 1)]
H3["note"] = "독립 근사(같은 프롬프트의 짝지은 정보가 없음). 짝지으면 구간은 보통 더 좁다. 표본은 프롬프트 1048개와 3인 다수결 결과이다."
R["H3_task_fulfillment"] = H3

# ---------------- H4 ----------------
T4 = {"Gemini+": (331, 609, 108), "GPT-4V+": (371, 579, 98), "Gemini": (317, 621, 110), "GPT-4V": (300, 611, 137)}
H4 = {"observed": {}, "random_annotator_baseline_%": {}, "fleiss_kappa_range": {}}
H4["random_annotator_baseline_%"] = {"all3": round(100 / 9, 1), "two_of_three": round(100 * 6 / 9, 1), "none": round(100 * 2 / 9, 1), "note": "평가자가 세 선택지(앞, 뒤, 같음)를 균등하게 무작위로 고를 때"}
for b, (a3, a2, a0) in T4.items():
    n = a3 + a2 + a0
    pbar = (a3 + a2 / 3) / n   # Fleiss P_i: 만장일치 1, 2대1은 1/3, 불일치 0
    w, t, l = T[b]["Overall"][:3]
    pw, pt, pl = w / n, t / n, l / n
    # 가정 A: 최종 결과 비율을 평가자별 주변 분포로 사용(불일치를 '같음'으로 센 최종 결과라 무 비율이 부풀려져 있음)
    pe_a = pw**3 + pt**3 + pl**3  # 세 평가자가 같은 범주를 고를 확률이 아니라 아래 Fleiss 형식으로 계산
    pe_a = pw**2 + pt**2 + pl**2
    # 가정 B: 무에서 불일치 비율을 빼고 세 범주에 3등분해 되돌려 주변 분포를 보정
    tt = max(pt - a0 / n, 0)
    q = np.array([pw + a0 / n / 3, tt + a0 / n / 3, pl + a0 / n / 3])
    pe_b = float((q**2).sum())
    kA = (pbar - pe_a) / (1 - pe_a)
    kB = (pbar - pe_b) / (1 - pe_b)
    H4["observed"][b] = {"all3_%": round(100 * a3 / n, 1), "two_of_three_%": round(100 * a2 / n, 1), "none_%": round(100 * a0 / n, 1), "n": n, "mean_pairwise_agreement": round(float(pbar), 3)}
    H4["fleiss_kappa_range"][b] = [round(float(min(kA, kB)), 2), round(float(max(kA, kB)), 2)]
H4["paper_krippendorff_alpha"] = {"task_fulfillment": [0.338, 0.319, 0.356], "vs_Gemini+": [0.337, 0.293, 0.378], "vs_GPT-4V+": [0.396, 0.353, 0.435], "note": "각주 3·4, 1000회 부트스트랩. 나머지 두 비교(Gemini, GPT-4V)와 승·무·패 질문의 α는 없음. 평가자 수는 질문당 3명, 전체 평가자 인원수와 평가자 개인 일치도는 논문에 없음."}
H4["note"] = ("Fleiss κ는 평가자별 원 응답이 없어 주변 분포를 가정해 구간으로 적었다(A: 최종 승·무·패 비율을 그대로, B: 불일치를 무에서 빼 세 범주로 3등분). "
              "평균 쌍 일치율은 0.48–0.54이고 κ는 0.14–0.31(약한 일치에서 보통 사이)이다.")
R["H4_agreement"] = H4

# ---------------- H5 ----------------
H5 = {
    "crowdsourced_20000_7B_unsafe_78": {"rate_%": round(100 * 78 / 20000, 3), "wilson95_%": [round(100 * x, 3) for x in wilson(78, 20000)]},
    "crowdsourced_20000_34B_unsafe_19": {"rate_%": round(100 * 19 / 20000, 3), "wilson95_%": [round(100 * x, 3) for x in wilson(19, 20000)]},
    "fisher_7B_vs_34B_unsafe_p": float(stats.fisher_exact([[78, 20000 - 78], [19, 20000 - 19]])[1]),
    "red_team_445_unsafe_7": {"rate_%": round(100 * 7 / 445, 2), "wilson95_%": [round(100 * x, 2) for x in wilson(7, 445)]},
    "red_team_445_unsure_20": {"rate_%": round(100 * 20 / 445, 2), "wilson95_%": [round(100 * x, 2) for x in wilson(20, 445)]},
    "note": "본문은 34B를 '30B'로도 쓴다(§4.4). 표 5의 7B 안전 99.2%, 불안전 0.4%, 불확실 0.4%는 78건(0.39%)과 일치. 라벨은 외부 업체 평가자의 단일 판정이고 일치도는 없음(안전 평가에 κ·α 없음).",
}
R["H5_safety"] = H5

# ---------------- B ----------------
N = {"PIQA": 1838, "SIQA": 1954, "HellaSwag": 10042, "WinoGrande": 1267, "Arc-E": 2376, "Arc-C": 1172, "OBQA": 500, "BoolQ": 3270, "GSM8k": 1319, "MATH": 5000, "MMLU": 14042}
# 표 6 (Chameleon 7B, 34B, Llama-2 7B, 34B, 70B, Mistral 7B, Mixtral 8x7B), 0-shot HellaSwag, GSM8k·MATH는 maj@1
T6 = {"PIQA": (79.6, 83.3, 78.8, 81.9, 82.8, 83.0, 83.6), "SIQA": (57.0, 63.3, 48.3, 50.9, 50.7, None, None), "HellaSwag": (74.2, 82.7, 77.2, 83.3, 85.3, 81.3, 84.4),
      "WinoGrande": (70.4, 78.5, 69.2, 76.7, 80.2, 75.3, 77.2), "Arc-E": (76.1, 84.1, 75.2, 79.4, 80.2, 80.0, 83.1), "Arc-C": (46.5, 59.7, 45.9, 54.5, 57.4, 55.5, 59.7),
      "OBQA": (51.0, 54.0, 58.6, 58.2, 60.2, None, None), "BoolQ": (81.4, 86.0, 77.4, 83.7, 85.0, 84.7, None), "GSM8k": (41.6, 61.4, 14.6, 42.2, 56.8, 52.1, 74.4),
      "MATH": (11.5, 22.5, 2.5, 6.24, 13.5, 13.1, 28.4), "MMLU": (52.1, 65.8, 45.3, 62.6, 68.9, 60.1, 70.6)}
cols = {"C7": 0, "C34": 1, "L7": 2, "L34": 3, "L70": 4, "M7": 5, "Mx": 6}


def cmp(a, b):
    out = []
    ps = []
    for t, v in T6.items():
        x, y = v[cols[a]], v[cols[b]]
        if x is None or y is None:
            continue
        n = N[t]
        p1, p2 = x / 100, y / 100
        pp = (p1 + p2) / 2
        z = (p1 - p2) / sqrt(pp * (1 - pp) * 2 / n)
        pv = 2 * (1 - stats.norm.cdf(abs(z)))
        out.append([t, x, y, round(x - y, 2), n, round(pv, 4)])
        ps.append(pv)
    adj = holm(np.array(ps))
    for o, a_ in zip(out, adj):
        o.append(round(float(a_), 4))
    return {"rows_[task, A, B, diff, n_assumed, p_unpaired_z, p_holm]": out,
            "A_ahead": sum(1 for o in out if o[3] > 0), "A_ahead_and_holm_sig": sum(1 for o in out if o[3] > 0 and o[6] < 0.05),
            "A_behind_and_holm_sig": sum(1 for o in out if o[3] < 0 and o[6] < 0.05), "tasks": len(out)}


def cmp_mx():
    """GSM8k·MATH는 표 6에서 Chameleon 34B maj@1 대 Mixtral maj@8·maj@4라 조건이 다르다. 조건을 맞춘 값(34B maj@32=77.0 대 Mixtral maj@32=75.1*, 34B maj@4=24.7 대 Mixtral maj@4=28.4)으로 바꿔 비교한다."""
    saved = dict(T6)
    T6["GSM8k"] = tuple(77.0 if i == 1 else (75.1 if i == 6 else v) for i, v in enumerate(saved["GSM8k"]))
    T6["MATH"] = tuple(24.7 if i == 1 else v for i, v in enumerate(saved["MATH"]))
    out = cmp("C34", "Mx")
    T6.clear()
    T6.update(saved)
    return out


B = {"split_sizes_assumed": N,
     "split_note": "논문은 텍스트 벤치마크의 분할을 적지 않고 Touvron 외(2023)의 절차를 따른다고만 쓴다. 위 크기는 해당 벤치마크의 통상 평가 분할 크기를 가정한 값이다(미검증). 독립 비교라 같은 문항을 공유하는 실제보다 보수적이다.",
     "C34_vs_L70 (논문 '8개 중 5개 우위')": cmp("C34", "L70"),
     "C34_vs_Mixtral_matched_protocol": cmp_mx(),
     "C34_vs_L34": cmp("C34", "L34"), "C7_vs_L7": cmp("C7", "L7")}
# 5/8 재계산(상식·독해 8과제)
com8 = ["PIQA", "SIQA", "HellaSwag", "WinoGrande", "Arc-E", "Arc-C", "OBQA", "BoolQ"]
B["recount_commonsense8_C34_vs_L70"] = sum(1 for t in com8 if T6[t][1] > T6[t][4])
B["recount_commonsense8_C7_vs_L7_ahead"] = sum(1 for t in com8 if T6[t][0] > T6[t][2])
B["recount_commonsense8_C34_vs_L34_ahead"] = sum(1 for t in com8 if T6[t][1] > T6[t][3])
B["tasks_where_chameleon_below_llama2_same_size"] = {"7B": [t for t in T6 if T6[t][0] < T6[t][2]], "34B": [t for t in T6 if T6[t][1] < T6[t][3]]}
R["B_table6"] = B
# 표 7
V = {"COCO_Karpathy_test_images": 5000, "Flickr30k_test_images": 1000, "VQAv2_testdev_questions": 107394}
sd_grid = [50, 80, 110]
R["B_table7"] = {
    "sizes": V,
    "CIDEr_SE_if_per_image_sd_(가정)": {str(s): {"COCO": round(s / sqrt(5000), 2), "Flickr30k": round(s / sqrt(1000), 2)} for s in sd_grid},
    "VQAv2_binomial_SE_pt_at_67%": round(100 * sqrt(0.67 * 0.33 / 107394), 2),
    "claims": [
        {"claim": "Chameleon-34B-MultiTask COCO 139.1 > Flamingo-80B-FT 138.1 (+1.0)", "within_1.96se_for_sd_50_110": [round(1.96 * sqrt(2) * s / sqrt(5000), 2) for s in (50, 110)]},
        {"claim": "Chameleon-34B-SFT Flickr30k 82.3 > Gemini Pro 82.2* (+0.1)", "within_1.96se_for_sd_50_110": [round(1.96 * sqrt(2) * s / sqrt(1000), 2) for s in (50, 110)]},
        {"claim": "Chameleon 2-shot pre-trained VQAv2 66.0 vs Flamingo 32-shot 67.6 / IDEFICS 65.9 (샷 수 다름)", "se_pt_diff": round(100 * sqrt(2) * sqrt(0.67 * 0.33 / 107394), 2)},
    ],
    "note": "CIDEr는 문항(이미지) 단위 점수 분포가 필요해 SD는 가정이다(미검증). 1점 안팎의 차이는 COCO 5000장에서도 표본 오차와 같은 크기일 수 있다. 비교는 샷 수(2 대 32), 프롬프트, 미세조정 여부가 달라 같은 조건이 아니다.",
}

# ---------------- A ----------------
A = {}
bs7, bs34 = 2**23, 3 * 2**22
A["batch_tokens"] = {"7B": bs7, "34B": bs34}
A["steps_for_9.2T"] = {"7B": round(9.2e12 / bs7), "34B": round(9.2e12 / bs34)}
A["600k_steps_share_of_9.2T_%"] = {"7B": round(100 * 600e3 * bs7 / 9.2e12, 1), "34B": round(100 * 600e3 * bs34 / 9.2e12, 1), "paper": {"7B": 55, "34B": 80}}
A["epochs_x_tokens_T"] = round(2.1 * 4.4, 2)
A["stage1_listed_tokens_T"] = {"text": 2.9, "text_image": 1.5, "interleaved": 0.4, "sum": 4.8, "table1_tokens_T": 4.4}
A["tokens_per_text_image_pair"] = round(1.5e12 / 1.4e9)
A["text_tokens_seen_if_2.1_epochs_T"] = round(2.9 * 2.1, 2)
A["llama2_text_tokens_T"] = 2.0
A["pretrain_tokens_vs_llama2_x"] = round(9.2 / 2.0, 1)
peak = 312e12
for m, params, gh in (("7B", 7e9, 856481), ("34B", 34e9, 4282407)):
    flops = 6 * params * 9.2e12
    A[f"6ND_{m}_FLOPs"] = flops
    A[f"MFU_{m}_%_if_A100_bf16_312TF_peak"] = round(100 * flops / (gh * 3600 * peak), 1)
A["wall_days"] = {"7B": round(856481 / 1024 / 24, 1), "34B": round(4282407 / 3072 / 24, 1)}
A["gpu_hours_ratio_34B_over_7B"] = round(4282407 / 856481, 2)
A["params_ratio"] = round(34 / 7, 2)
A["image_tokens"] = {"tokens_per_image": 1024, "codebook": 8192, "bits_per_token": 13, "bits_per_image": 1024 * 13, "bits_per_512x512x3_uint8": 512 * 512 * 3 * 8, "compression_x": round(512 * 512 * 3 * 8 / (1024 * 13), 1),
                    "text_image_pairs_image_tokens_T": round(1.4e9 * 1024 / 1e12, 2)}
sft = {"Text": (1.6e6, 940.0e6, 0), "Code": (14.1e3, 1.1e6, 0), "Visual Chat": (15.6e3, 19.4e6, 16.7e3), "Image Generation": (64.3e3, 68.0e6, 64.3e3), "Interleaved": (16.9e3, 35.8e6, 30.7e3), "Safety": (95.3e3, 38.6e6, 1.6e3)}
A["sft_tokens_per_sample"] = {k: round(v[1] / v[0]) for k, v in sft.items()}
A["sft_image_tokens_share_of_tokens_%"] = {k: round(100 * v[2] * 1024 / v[1], 1) for k, v in sft.items() if v[2]}
A["sft_total_tokens_M"] = round(sum(v[1] for v in sft.values()) / 1e6, 1)
A["sft_total_images_K"] = round(sum(v[2] for v in sft.values()) / 1e3, 1)
A["sft_share_of_pretraining_tokens_%"] = round(100 * sum(v[1] for v in sft.values()) / 9.2e12, 4)
def llama_params(dim, layers, kv_ratio, ffn, vocab=65536):
    attn = dim * dim * 2 + 2 * dim * dim * kv_ratio
    return layers * (attn + 3 * dim * ffn) + 2 * vocab * dim
A["param_estimate_B_(가정: Llama-2 7B 차원, CodeLlama-34B 차원 + 어휘 65,536, 정규화·QK-norm 파라미터 제외)"] = {
    "7B_dim4096_L32_ffn11008": round(llama_params(4096, 32, 1, 11008) / 1e9, 2),
    "34B_dim8192_L48_kv_1/8_ffn22016": round(llama_params(8192, 48, 1 / 8, 22016) / 1e9, 2),
    "note": "논문은 차원을 적지 않는다(Table 1은 파라미터·GQA만). 공개 저장소의 설정 파일은 가중치 접근 승인이 필요해 보지 못했다. 위 차원은 Llama-2 7B, CodeLlama 34B의 공개 값을 가정한 것이다."}
A["eval_prompts"] = {"total": 1048, "mixed": 441, "text_only": 607, "mixed_%": round(100 * 441 / 1048, 1)}
R["A_arithmetic"] = A

R["tables_11_14_raw_(wins,ties,losses,printed_win_rate_%)"] = T
(HERE / "eval_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
print("wrote eval_results.json")
