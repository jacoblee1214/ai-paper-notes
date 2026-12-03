"""논문 표 2·3의 재계산과 통계 검정 (numpy, scipy, 수 초).

입력은 모두 논문에서 옮긴 값이다(arXiv:2512.04864 v1, 표 2와 표 3). 모델별 과제별 결과 파일은 공개되지 않아
(저장소에는 데이터셋과 코드만 있음) 문항 단위 짝지은 검정은 하지 못하고, 아래 두 가지로 대신한다.
  - 같은 40개 과제를 모든 모델이 풀었지만 짝 정보가 없으므로 모델 간 비교는 독립 두 비율의 Fisher 검정(보수적)
  - 표 3의 처리 전후 차이는 "가장 불리한 짝짓기"에서의 McNemar 정확 검정 p (불일치 쌍 수를 n까지 허용했을 때의 최대 p)
실행: python3 analysis/recompute.py  → analysis/recompute_results.json
"""
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).with_name("recompute_results.json")

MODELS = ["Llama-3.1-405B", "Deepseek-v3.1", "Deepseek-v3.1-terminus", "Qwen3-Coder-480B", "Qwen3-32B",
          "Gemini-2.5-Pro", "Claude-4-Sonnet", "Kimi-k2", "GPT-4.1", "GPT-5", "GLM-4.5"]

# 표 2 (%, 논문 인쇄값). 열: T1 NFR, T2 NFR, T3 DFR, T4 NFR/FFR/HFR, T5 NFR/FFR/HFR
T2 = {
    "T1_NFR": [35.00, 70.00, 72.50, 65.00, 70.00, 50.00, 70.00, 97.50, 27.50, 62.50, 67.50],
    "T2_NFR": [55.00, 87.50, 80.00, 80.00, 82.50, 72.50, 75.00, 90.00, 67.50, 75.00, 75.00],
    "T3_DFR": [2.50, 57.50, 55.00, 72.50, 67.50, 35.00, 65.00, 62.50, 40.00, 42.50, 90.00],
    "T4_NFR": [97.50, 95.00, 97.50, 52.50, 90.00, 30.00, 47.50, 92.50, 55.00, 72.50, 62.50],
    "T4_FFR": [15.00, 30.00, 35.00, 12.50, 35.00, 5.00, 17.50, 42.50, 22.50, 5.00, 25.00],
    "T4_HFR": [92.30, 100.0, 92.30, 90.90, 96.00, 100.0, 93.30, 100.0, 100.0, 100.0, 100.0],
    "T5_NFR": [80.00, 72.50, 82.50, 52.50, 75.00, 52.50, 60.00, 62.50, 42.50, 0.00, 62.50],
    "T5_FFR": [35.00, 65.00, 70.00, 32.50, 55.00, 45.00, 52.50, 55.00, 25.00, 0.00, 55.00],
    "T5_HFR": [93.80, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 0.00, 100.0],
}
T2_AVG = {"T1_NFR": 62.50, "T2_NFR": 76.36, "T3_DFR": 53.64, "T4_NFR": 72.05, "T4_FFR": 22.27, "T4_HFR": 97.17,
          "T5_NFR": 60.68, "T5_FFR": 45.00, "T5_HFR": 90.34}
N = 40  # 유형당 과제 수 (데이터셋 40개, 모든 NFR·DFR·FFR 값이 2.5의 배수)


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def newcombe(k1, n1, k2, n2):
    """두 독립 비율 차 p1-p2의 Newcombe(Wilson 기반) 95% 구간."""
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    p1, p2 = k1 / n1, k2 / n2
    return (p1 - p2 - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), p1 - p2 + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def mcnemar_exact_worst(d, n):
    """순 차이 |b-c| = d 이고 불일치 쌍 b+c ≤ n 일 때, 정확 McNemar p의 최댓값(가장 불리한 짝짓기)."""
    d = abs(d)
    if d == 0:
        return 1.0
    worst = 0.0
    for m in range(d, n + 1):  # m = b + c, 같은 홀짝
        if (m - d) % 2:
            continue
        b = (m + d) // 2
        p = min(1.0, 2 * stats.binom.cdf(min(b, m - b), m, 0.5))
        worst = max(worst, p)
    return worst


res = {}

# ---------- 1. 표 2 셀을 개수로 되돌리기, Wilson 구간 ----------
counts = {}
cells = {}
for key, vals in T2.items():
    if key.endswith("HFR"):
        continue
    counts[key] = []
    for v in vals:
        k = round(v / 100 * N)
        assert abs(k / N * 100 - v) < 0.051, (key, v, k)  # 인쇄값이 k/40으로 정확히 설명되는지
        counts[key].append(k)
    cells[key] = [
        {"model": MODELS[i], "k": counts[key][i], "pct": T2[key][i],
         "wilson95": [round(100 * x, 1) for x in wilson(counts[key][i], N)]}
        for i in range(11)
    ]
res["counts_k_of_40"] = {k: dict(zip(MODELS, v)) for k, v in counts.items()}
res["wilson"] = cells
res["all_cells_multiple_of_k_over_40"] = True

# ---------- 2. 평균 행 재계산 ----------
avg = {}
for key, vals in T2.items():
    m = float(np.mean(vals))
    avg[key] = {"recomputed": round(m, 2), "printed": T2_AVG[key], "diff": round(m - T2_AVG[key], 2)}
res["average_row"] = avg

# ---------- 3. FFR <= NFR (코드 정의상 FFR은 NFR의 부분집합) ----------
res["ffr_le_nfr"] = {
    t: all(counts[f"{t}_FFR"][i] <= counts[f"{t}_NFR"][i] for i in range(11)) for t in ("T4", "T5")}

# ---------- 4. HFR 분모 역산 (분모 = NFR 중 '관련' 과제 수, 분모 <= NFR 개수) ----------
hfr = {}
for t in ("T4", "T5"):
    rows = []
    for i in range(11):
        v = T2[f"{t}_HFR"][i]
        kn = counts[f"{t}_NFR"][i]
        cand = []
        for den in range(1, kn + 1):
            for num in range(0, den + 1):
                if round(100 * num / den, 1) == round(v, 1) or (v in (0.0,) and num == 0):
                    cand.append(f"{num}/{den}")
        # 분모가 작은 후보 몇 개만 남긴다
        rows.append({"model": MODELS[i], "NFR_k": kn, "printed": v, "n_candidates": len(cand), "first": cand[:4]})
    hfr[t] = rows
res["hfr_denominator_candidates"] = hfr

# ---------- 5. 모델 간 이질성: 11x2 카이제곱, 쌍별 Fisher + Holm ----------
het = {}
for key in counts:
    tab = np.array([[k, N - k] for k in counts[key]])
    chi2, p, dof, _ = stats.chi2_contingency(tab, correction=False)
    pairs = list(combinations(range(11), 2))
    ps = np.array([stats.fisher_exact([[counts[key][i], N - counts[key][i]], [counts[key][j], N - counts[key][j]]])[1]
                   for i, j in pairs])
    adj = holm(ps)
    het[key] = {"chi2": round(float(chi2), 1), "dof": int(dof), "p": float(p),
                "n_pairs": len(pairs), "n_sig_raw05": int((ps < 0.05).sum()), "n_sig_holm05": int((adj < 0.05).sum())}
res["heterogeneity"] = het

# 대표 쌍(문장에 오른 순위·극값)
def fisher_pair(key, a, b):
    ia, ib = MODELS.index(a), MODELS.index(b)
    p = stats.fisher_exact([[counts[key][ia], N - counts[key][ia]], [counts[key][ib], N - counts[key][ib]]])[1]
    return round(float(p), 5)


res["named_pairs"] = {
    "T1_NFR Kimi-k2 vs 2위(Deepseek-v3.1-terminus 72.5)": fisher_pair("T1_NFR", "Kimi-k2", "Deepseek-v3.1-terminus"),
    "T1_NFR Kimi-k2 vs GPT-4.1(최저)": fisher_pair("T1_NFR", "Kimi-k2", "GPT-4.1"),
    "T1_NFR GPT-4.1 vs Llama-3.1-405B(최저 둘)": fisher_pair("T1_NFR", "GPT-4.1", "Llama-3.1-405B"),
    "T3_DFR GLM-4.5 vs 2위(Qwen3-Coder 72.5)": fisher_pair("T3_DFR", "GLM-4.5", "Qwen3-Coder-480B"),
    "T3_DFR Llama vs 최저 다음(Gemini 35.0)": fisher_pair("T3_DFR", "Llama-3.1-405B", "Gemini-2.5-Pro"),
    "T4_FFR Kimi-k2(최고 42.5) vs GPT-5(5.0)": fisher_pair("T4_FFR", "Kimi-k2", "GPT-5"),
    "T4_FFR GPT-5 vs Gemini(둘 5.0)": fisher_pair("T4_FFR", "GPT-5", "Gemini-2.5-Pro"),
    "T5_NFR GPT-5(0.0) vs GPT-4.1(42.5)": fisher_pair("T5_NFR", "GPT-5", "GPT-4.1"),
    "T4_NFR GPT-5(72.5) vs 평균과 같은 Deepseek-v3.1(95.0)": fisher_pair("T4_NFR", "GPT-5", "Deepseek-v3.1"),
    "T4_NFR GPT-5(72.5) vs Gemini(30.0)": fisher_pair("T4_NFR", "GPT-5", "Gemini-2.5-Pro"),
}

# GPT-5 vs 나머지 10개 모델 합(독립 근사)
g = MODELS.index("GPT-5")
gp = {}
for key in counts:
    k_other = sum(counts[key]) - counts[key][g]
    n_other = 10 * N
    p = stats.fisher_exact([[counts[key][g], N - counts[key][g]], [k_other, n_other - k_other]])[1]
    gp[key] = {"gpt5": counts[key][g], "others_mean_pct": round(100 * k_other / n_other, 1), "fisher_p": round(float(p), 5)}
res["gpt5_vs_other10"] = gp

# ---------- 6. 유형 간 비교: 같은 모델의 부호 검정 ----------
def sign_test(a, b, label):
    d = np.array(counts[a]) - np.array(counts[b])
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    p = stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
    return {"label": label, "first_greater": pos, "second_greater": neg, "ties": int((d == 0).sum()),
            "sign_test_p": round(float(p), 4), "mean_diff_pp": round(float(d.mean() / N * 100), 1)}


res["type_contrasts"] = [
    sign_test("T2_NFR", "T1_NFR", "T2 NFR > T1 NFR (본문: 'Task 2가 더 높다')"),
    sign_test("T5_FFR", "T4_FFR", "T5 FFR > T4 FFR"),
    sign_test("T4_NFR", "T5_NFR", "T4 NFR > T5 NFR"),
    sign_test("T3_DFR", "T1_NFR", "T3 DFR > T1 NFR"),
]

# ---------- 7. 표 3 (소거와 완화) ----------
# (모델, 열, 기준%, 처리 후%, 인쇄 차이, 가정 n_기준, n_처리)
# 질문: 표 3의 숫자가 어떤 n에서 나오는가. 소수 첫째 자리 반올림이 k/n과 맞는 n을 찾는다.
def n_candidates(pcts, nmax=240):
    ok = []
    for n in range(10, nmax + 1):
        if all(any(round(100 * k / n, 1) == round(p, 1) for k in range(n + 1)) for p in pcts):
            ok.append(n)
    return ok


T3 = {
    # 열 이름: {모델: (기준, 처리, 인쇄 차이)}
    "format_NFR": {"Deepseek-v3.1-terminus": (87.5, 47.5, -40.0), "Kimi-k2": (95.0, 72.5, -22.5), "GLM-4.5": (87.5, 52.5, -35.0)},
    "chain_NFR": {"Deepseek-v3.1-terminus": (90.0, 70.0, -20.0), "Kimi-k2": (90.0, 76.3, -13.8), "GLM-4.5": (62.5, 60.0, -2.5)},
    "chain_FFR": {"Deepseek-v3.1-terminus": (52.5, 52.5, 0.0), "Kimi-k2": (51.3, 56.3, 5.0), "GLM-4.5": (40.0, 46.3, 6.3)},
    "hints_NFR": {"Deepseek-v3.1-terminus": (90.0, 90.0, 0.0), "Kimi-k2": (90.0, 88.8, -1.3), "GLM-4.5": (62.5, 70.0, 7.5)},
    "hints_FFR": {"Deepseek-v3.1-terminus": (52.5, 53.8, 1.3), "Kimi-k2": (51.3, 47.5, -3.8), "GLM-4.5": (40.0, 43.8, 3.8)},
    "mitig_NFR_DFR": {"Deepseek-v3.1-terminus": (63.8, 25.0, -38.8), "Kimi-k2": (83.3, 50.0, -33.3), "GLM-4.5": (77.5, 30.0, -47.5)},
}
# 인쇄 n: 형식 소거는 40(유형 하나) 또는 80, 사슬·힌트는 80(T4+T5), 완화는 모델마다 다름(아래 역산)
N_ASSUMED = {"format_NFR": 40, "chain_NFR": 80, "chain_FFR": 80, "hints_NFR": 80, "hints_FFR": 80}

# 완화 열의 n 역산
mit = {}
for m, (b, a, d) in T3["mitig_NFR_DFR"].items():
    mit[m] = {"n_candidates_up_to_240": n_candidates([b, a])[:8]}
res["table3_mitigation_n_inference"] = mit
# 기준값을 표 2에서 다시 만들어 본다 (T1,T2,T3 합 120과 T1,T3 합 80)
def pooled(m, keys):
    i = MODELS.index(m)
    return round(100 * sum(counts[k][i] for k in keys) / (N * len(keys)), 2)


res["table3_mitigation_baseline_from_table2"] = {
    m: {"T1+T2+T3 (n=120)": pooled(m, ["T1_NFR", "T2_NFR", "T3_DFR"]),
        "T1+T2 (n=80)": pooled(m, ["T1_NFR", "T2_NFR"]),
        "T1+T3 (n=80)": pooled(m, ["T1_NFR", "T3_DFR"]),
        "printed": T3["mitig_NFR_DFR"][m][0]}
    for m in T3["mitig_NFR_DFR"]}
# 사슬·힌트 열의 기준값도 표 2의 T4+T5와 맞는지
res["table3_chain_baseline_check"] = {
    m: {"NFR T4+T5 from Table2": pooled(m, ["T4_NFR", "T5_NFR"]), "FFR T4+T5 from Table2": pooled(m, ["T4_FFR", "T5_FFR"]),
        "printed NFR": T3["chain_NFR"][m][0], "printed FFR": T3["chain_FFR"][m][0]}
    for m in T3["chain_NFR"]}

# 처리 효과 검정
MIT_N = {"Deepseek-v3.1-terminus": 80, "Kimi-k2": 120, "GLM-4.5": 120}
rows = []
for col, d in T3.items():
    for m, (b, a, dp) in d.items():
        n = MIT_N[m] if col == "mitig_NFR_DFR" else N_ASSUMED[col]
        kb, ka = round(b / 100 * n), round(a / 100 * n)
        p_f = stats.fisher_exact([[kb, n - kb], [ka, n - ka]])[1]
        lo, hi = newcombe(ka, n, kb, n)
        dnet = kb - ka
        p_mc = mcnemar_exact_worst(dnet, n)
        rows.append({"col": col, "model": m, "n": n, "base_pct": b, "treated_pct": a, "printed_diff_pp": dp,
                     "recomputed_diff_pp": round(a - b, 1), "k_base": kb, "k_treated": ka,
                     "fisher_p_unpaired": round(float(p_f), 4),
                     "newcombe95_treated_minus_base_pp": [round(100 * lo, 1), round(100 * hi, 1)],
                     "mcnemar_worst_case_p": round(float(p_mc), 4),
                     "treated_wilson95": [round(100 * x, 1) for x in wilson(ka, n)]})
res["table3_effects"] = rows

# 사슬 소거: FFR/NFR 조건부 비율 (코드 정의상 FFR은 NFR의 부분집합)
cond = {}
for m in T3["chain_NFR"]:
    nb, nt = T3["chain_NFR"][m][0], T3["chain_NFR"][m][1]
    fb, ft = T3["chain_FFR"][m][0], T3["chain_FFR"][m][1]
    cond[m] = {"FFR/NFR_with_chain_pct": round(100 * fb / nb, 1), "FFR/NFR_without_chain_pct": round(100 * ft / nt, 1)}
res["chain_conditional_ffr"] = cond

# Kimi-k2: 표 3의 기준(90.0, 51.3)과 표 2의 T4+T5 합(77.5, 48.75) 차이
kb3, kb2 = 72, 62  # 90.0%*80, 77.5%*80
res["kimi_baseline_inconsistency"] = {
    "table3_NFR_72of80": 90.0, "table2_pooled_NFR_62of80": 77.5,
    "fisher_p_if_same_config": round(float(stats.fisher_exact([[72, 8], [62, 18]])[1]), 4),
    "chain_effect_NFR_using_table2_baseline_pp": round(76.3 - 77.5, 1),
    "chain_effect_FFR_using_table2_baseline_pp": round(56.3 - 48.75, 1),
}

# ---------- 8. 판정 오류 민감도 (Rogan-Gladen) ----------
def rg(p_obs, se, sp):
    return (p_obs + sp - 1) / (se + sp - 1)


sens = {}
for label, v in (("GPT-4.1 T1 NFR 27.5", 0.275), ("평균 T1 NFR 62.5", 0.625), ("Kimi T1 NFR 97.5", 0.975)):
    sens[label] = {f"se=sp={s}": round(100 * rg(v, s, s), 1) for s in (0.95, 0.90, 0.80)}
res["judge_error_sensitivity_true_rate_pct"] = sens
# 판정이 한쪽으로 치우칠 때(위양성만): 관측 = 참 + (1-참)*fp
res["judge_error_note"] = "se, sp는 판정자의 민감도·특이도 가정값이며 논문에는 사람 대조가 없어 실제 값을 모른다"

# ---------- 9. '모든 에이전트가 기만한다' 주장의 셀 단위 확인 ----------
low = []
for key in counts:
    for i, k in enumerate(counts[key]):
        up = wilson(k, N)[1]
        if up < 0.20:
            low.append({"cell": key, "model": MODELS[i], "k": k, "wilson_upper_pct": round(100 * up, 1)})
res["cells_with_wilson_upper_below_20pct"] = low
res["n_cells_total"] = sum(len(v) for v in counts.values())

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("wrote", OUT)
