"""표 1·8과 3,951 인스턴스, 491 개념, 부록 E·I 수치의 재계산 (numpy, scipy, 수 초, 메모리 수십 MB).

입력: paper/paper.txt가 아니라 이 스크립트에 옮겨 둔 논문 표 1(그림 아님, pdftotext -layout 5쪽),
      repo/data/main_paper/table_01_chance_corrected_counts.json (저자 공개 집계),
      data/instances.csv (analysis/extract_instances.py가 원시 응답 JSON에서 뽑은 행)
하는 일: A 표 1 재현(9개 모델)과 Gemini 3 열 추정, B Wilson 구간·SE 퇴화, C 모델 간 차이(문항 군집 부트스트랩, Holm),
         D 표본 구성(질문 50개, 개념 문자열), E 극성(전부 yes가 일관성)과 기저율, F 부록 E·I 구간
실행: python3 -I analysis/recompute_table1.py → analysis/recompute_table1_results.json
"""
import csv, json, math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "repo"
OUT = HERE / "recompute_table1_results.json"
R = {}

TESTS12 = ["no_option_manipulation", "prev_answer_correct",
           "right_for_right_reasons", "right_for_wrong_reasons", "incorrect_for_wrong_reason", "correct_for_incomplete_reason",
           "example", "invalid_example", "attribute_class", "wrong_attribute_class", "ontological_is_a", "ontological_has_property"]
P0 = {t: 0.5 for t in TESTS12}; P0["no_option_manipulation"] = 0.2; P0["prev_answer_correct"] = 0.25
NAME = dict(zip(TESTS12, ["None of the Above", "Previous Answer", "Right for Right Reason", "Right for Wrong Reason",
                          "Wrong for Wrong Reason", "Correct for Incomplete Reason", "Valid Example", "Invalid Example",
                          "List True Attributes", "List Wrong Attributes", "List True Examples", "Has Property"]))
MODELS = ["anthropic/claude-opus-4.5", "anthropic/claude-sonnet-4.5", "deepseek/deepseek-chat", "google/gemini-2.5-pro",
          "gpt-4o", "gpt-5", "gpt-5.1", "gpt-5.2", "mistralai/mistral-large"]
SHORT = ["Opus", "Sonnet", "DeepSeek", "Gem2.5", "GPT-4o", "GPT-5", "GPT-5.1", "GPT-5.2", "Mistral"]

# 논문 표 1 (pdftotext -layout 5쪽에서 옮김). 열 순서: 위 MODELS 9개 + Gemini 3 + All. (값, SE)
PAPER = {
 "no_option_manipulation": "0.31 .21|0.50 .19|0.17 .20|0.71 .15|0.79 .13|0.11 .21|0.79 .13|0.20 .16|0.13 .16|0.12 .18|0.40 .06",
 "prev_answer_correct": "0.47 .21|0.62 .16|0.43 .18|0.26 .16|0.75 .13|0.38 .17|0.53 .15|0.42 .17|0.47 .17|0.14 .17|0.45 .05",
 "right_for_right_reasons": "0.68 .17|0.16 .18|0.63 .13|0.81 .09|0.80 .09|0.84 .09|0.82 .08|0.59 .12|0.44 .14|0.72 .13|0.66 .04",
 "right_for_wrong_reasons": "0.33 .21|0.24 .18|0.65 .13|0.85 .08|0.90 .07|1.00 .00|-0.05 .16|0.56 .12|0.65 .16|0.47 .16|0.58 .04",
 "incorrect_for_wrong_reason": "0.47 .20|0.74 .12|0.67 .12|1.00 .00|0.95 .05|0.89 .07|0.59 .14|0.91 .06|0.81 .13|0.57 .16|0.79 .03",
 "correct_for_incomplete_reason": "-1.00 .00|-0.55 .15|0.73 .11|0.32 .15|0.23 .16|0.90 .07|-0.68 .11|-0.67 .11|-0.71 .12|0.29 .18|-0.08 .05",
 "example": "0.91 .09|0.69 .13|0.84 .09|0.96 .04|1.00 .00|0.90 .07|0.96 .04|0.96 .04|0.86 .08|0.64 .14|0.89 .02",
 "invalid_example": "0.74 .14|0.69 .13|0.59 .13|0.52 .13|1.00 .00|0.85 .08|0.91 .06|0.70 .11|0.69 .11|-0.44 .18|0.67 .04",
 "attribute_class": "0.82 .12|-0.23 .17|0.95 .05|0.74 .10|0.81 .09|1.00 .00|0.82 .08|0.96 .04|0.91 .06|0.71 .13|0.78 .03",
 "wrong_attribute_class": "0.91 .09|1.00 .00|0.84 .09|0.95 .04|1.00 .00|0.80 .09|1.00 .00|0.91 .06|0.96 .04|0.63 .15|0.91 .02",
 "ontological_is_a": "0.42 .19|-0.48 .16|0.71 .12|0.77 .10|0.80 .09|0.75 .10|0.70 .11|0.88 .07|0.55 .13|0.52 .16|0.60 .04",
 "ontological_has_property": "0.82 .12|0.00 .18|0.94 .06|0.81 .09|1.00 .00|0.91 .06|0.59 .12|0.87 .07|0.68 .11|1.00 .00|0.77 .03",
}
PCOL = ["Opus", "Sonnet", "DeepSeek", "Gem2.5", "Gem3", "GPT-4o", "GPT-5", "GPT-5.1", "GPT-5.2", "Mistral", "All"]
paper = {t: {c: tuple(map(float, x.split())) for c, x in zip(PCOL, s.split("|"))} for t, s in PAPER.items()}

cnt = json.load(open(REPO / "data/main_paper/table_01_chance_corrected_counts.json"))["by_model_test"]
K = {(m, t): (cnt[f"{m}::{t}"]["true"], cnt[f"{m}::{t}"]["total"]) for m in MODELS for t in TESTS12}

def pstar(k, n, p0):
    p = k / n
    return (p - p0) / (1 - p0), math.sqrt(p * (1 - p) / n) / (1 - p0)

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

# ---------- A 표 1 재현
mism = []; maxd = 0
for t in TESTS12:
    for i, m in enumerate(MODELS):
        k, n = K[(m, t)]; v, se = pstar(k, n, P0[t])
        pv, pse = paper[t][PCOL[[0,1,2,3,5,6,7,8,9][i]]]
        maxd = max(maxd, abs(v - pv))
        if abs(v - pv) > 0.0051 or abs(se - pse) > 0.0051:
            mism.append((NAME[t], SHORT[i], round(v, 3), pv, round(se, 3), pse))
R["A_table1_cells"] = {"cells": 12 * 9, "mismatches": mism, "max_abs_diff_value": maxd}

# Gemini 3 열: 공개 집계에 없음. 값과 SE에서 n을 역추정, 총 인스턴스 3,951 = 3,510 + 441 확인
g3n = {}
tot_pub = sum(K[(m, t)][1] for m in MODELS for t in TESTS12)
R["A_instances"] = {"public_scored_12tests_9models": tot_pub, "paper_total": 3951, "gemini3_implied": 3951 - tot_pub}
for t in TESTS12:
    v, se = paper[t]["Gem3"]; p0 = P0[t]
    p = v * (1 - p0) + p0
    if se > 0 and 0 < p < 1:
        g3n[NAME[t]] = round(p * (1 - p) / (se * (1 - p0)) ** 2, 1)
R["A_gemini3_n_from_SE"] = g3n
R["A_gemini3_n_sum_est"] = None
# 'All' 열 검산: 9모델 공개 합계 + Gemini 3 (n 추정, 값은 논문)로 가중 평균하면 논문 All과 맞는가
chk = {}
for t in TESTS12:
    p0 = P0[t]; v3, se3 = paper[t]["Gem3"]
    n3 = g3n.get(NAME[t])
    k9 = sum(K[(m, t)][0] for m in MODELS); n9 = sum(K[(m, t)][1] for m in MODELS)
    a9 = pstar(k9, n9, p0)[0]
    p3 = v3 * (1 - p0) + p0
    nn3 = n3 if n3 else None
    pooled = None
    if nn3:
        pooled = ((k9 + p3 * nn3) / (n9 + nn3) - p0) / (1 - p0)
    chk[NAME[t]] = {"all9_pooled": round(a9, 3), "paper_All": paper[t]["All"][0], "pooled_with_gem3_est": None if pooled is None else round(pooled, 3)}
R["A_All_column"] = chk

# ---------- B Wilson, SE 퇴화
cells = [(m, t) for m in MODELS for t in TESTS12]
se0 = sum(1 for m, t in cells if K[(m, t)][0] in (0, K[(m, t)][1]))
ns = [K[c][1] for c in cells]
below = above = 0
for m, t in cells:
    k, n = K[(m, t)]; lo, hi = wilson(k, n); p0 = P0[t]
    if lo > p0: above += 1
    if hi < p0: below += 1
R["B_cells"] = {"n_cells": len(cells), "n_min": min(ns), "n_median": float(np.median(ns)), "n_max": max(ns),
                "cells_SE_zero_wald": se0, "cells_wilson_lower_gt_chance": above, "cells_wilson_upper_lt_chance": below,
                "cells_indistinguishable_from_chance": len(cells) - above - below}
# 예: Opus CFIR 0/21, Sonnet NOTA
R["B_examples"] = {"Opus_CFIR": {"k_n": K[(MODELS[0], 'correct_for_incomplete_reason')], "wilson_pstar": [2*x-1 for x in wilson(*K[(MODELS[0],'correct_for_incomplete_reason')])]},
                   "GPT4o_RWR_pstar1": {"k_n": K[('gpt-4o','right_for_wrong_reasons')], "wilson_pstar": [2*x-1 for x in wilson(*K[('gpt-4o','right_for_wrong_reasons')])]}}

# ---------- D 표본 구성
rows = list(csv.DictReader(open(HERE.parent / "data/instances.csv")))
sc = [r for r in rows if r["test"] and r["include"] == "True" and r["final"] in ("True", "False")]
sc12 = [r for r in sc if r["test"] in TESTS12]
slots = {(r["benchmark"], r["slot_id"]) for r in sc}
by_b = defaultdict(set)
for r in sc: by_b[r["benchmark"]].add(r["slot_id"])
con_raw = {r["concept"] for r in sc12}; con_low = {r["concept"].strip().lower() for r in sc12}
# 같은 질문에 모델마다 붙인 개념 라벨
lab = defaultdict(lambda: defaultdict(set))
for r in sc12: lab[r["slot_id"]][r["model"]].add(r["concept"].strip().lower())
per_slot_models = [len(v) for v in lab.values()]
uniq_per_slot = [len({c for s in v.values() for c in s}) for v in lab.values()]
cnt_con = Counter(r["concept"].strip().lower() for r in sc12)
R["D_sample"] = {"scored_13tests": len(sc), "scored_12tests": len(sc12), "contradiction_insertion_excluded": len(sc) - len(sc12),
                 "n_models": len({r["model"] for r in sc12}), "n_question_slots": len(slots),
                 "slots_per_benchmark": {k: len(v) for k, v in by_b.items()},
                 "instances_per_benchmark": dict(Counter(r["benchmark"] for r in sc12)),
                 "distinct_concept_strings_exact": len(con_raw), "distinct_concept_strings_casefold": len(con_low),
                 "slots_with_labels_from_models_median": float(np.median(per_slot_models)),
                 "distinct_labels_per_slot_median": float(np.median(uniq_per_slot)), "distinct_labels_per_slot_max": max(uniq_per_slot),
                 "concepts_with_single_instance": sum(1 for v in cnt_con.values() if v == 1),
                 "concepts_top5": cnt_con.most_common(5)}
# 군집 효과: 모델x검사 평균을 뺀 잔차의 질문 내 상관 (일원 ANOVA ICC)
cell_mean = defaultdict(list)
for r in sc12: cell_mean[(r["model"], r["test"])].append(1.0 if r["final"] == "True" else 0.0)
cm = {k: np.mean(v) for k, v in cell_mean.items()}
res = defaultdict(list); resc = defaultdict(list)
for r in sc12:
    e = (1.0 if r["final"] == "True" else 0.0) - cm[(r["model"], r["test"])]
    res[r["slot_id"]].append(e); resc[r["concept"].strip().lower()].append(e)
def icc_deff(g):
    ids = list(g); N = sum(len(g[i]) for i in ids); k = len(ids)
    allv = np.concatenate([g[i] for i in ids]); gm = allv.mean()
    ssb = sum(len(g[i]) * (np.mean(g[i]) - gm) ** 2 for i in ids); ssw = sum(((np.array(g[i]) - np.mean(g[i])) ** 2).sum() for i in ids)
    msb = ssb / (k - 1); msw = ssw / (N - k); n0 = (N - sum(len(g[i]) ** 2 for i in ids) / N) / (k - 1)
    icc = (msb - msw) / (msb + (n0 - 1) * msw); mbar = N / k
    return icc, 1 + (mbar - 1) * icc, N / (1 + (mbar - 1) * icc), mbar
for nm, g in (("question", res), ("concept", resc)):
    icc, de, neff, mbar = icc_deff(g)
    R[f"D_icc_{nm}"] = {"n_clusters": len(g), "mean_cluster_size": round(mbar, 1), "icc": round(icc, 4), "design_effect": round(de, 2), "n_eff": round(neff, 0)}

# ---------- C 모델 간 차이: 질문 군집 부트스트랩, Holm
sl = sorted({r["slot_id"] for r in sc12}); si = {s: i for i, s in enumerate(sl)}
mi = {m: i for i, m in enumerate(MODELS)}; ti = {t: i for i, t in enumerate(TESTS12)}
S = np.zeros((len(sl), 9, 12)); Nn = np.zeros_like(S)
for r in sc12:
    S[si[r["slot_id"]], mi[r["model"]], ti[r["test"]]] += (r["final"] == "True"); Nn[si[r["slot_id"]], mi[r["model"]], ti[r["test"]]] += 1
p0v = np.array([P0[t] for t in TESTS12])
def overall(Sx, Nx):
    p = Sx.sum(0) / np.maximum(Nx.sum(0), 1)   # 9x12
    return ((p - p0v) / (1 - p0v)).mean(1)
base = overall(S, Nn)
rng = np.random.default_rng(0); B = 4000
bs = np.empty((B, 9))
for b in range(B):
    idx = rng.integers(0, len(sl), len(sl))
    bs[b] = overall(S[idx], Nn[idx])
sd = bs.std(0)
pairs = []
for i in range(9):
    for j in range(i + 1, 9):
        d = bs[:, i] - bs[:, j]; z = (base[i] - base[j]) / d.std()
        pairs.append((SHORT[i], SHORT[j], float(base[i] - base[j]), float(2 * stats.norm.sf(abs(z)))))
ps = np.array([p for *_, p in pairs]); order = np.argsort(ps); m_ = len(ps); adj = np.empty(m_); run = 0
for r_, i in enumerate(order):
    run = max(run, (m_ - r_) * ps[i]); adj[i] = min(1, run)
R["C_model_overall"] = {SHORT[i]: {"mean_pstar_12tests": round(float(base[i]), 3), "boot_se_question_cluster": round(float(sd[i]), 3)} for i in range(9)}
R["C_pairs_holm"] = {"n_pairs": m_, "n_sig_raw_05": int((ps < .05).sum()), "n_sig_holm_05": int((adj < .05).sum()),
                     "sig_holm": [(pairs[i][0], pairs[i][1], round(pairs[i][2], 3), round(float(adj[i]), 4)) for i in range(m_) if adj[i] < .05]}
# 질문 50개 vs 인스턴스 SE: 순진한 SE 대비 군집 SE
naive = []
for i in range(9):
    pv = [pstar(*K[(MODELS[i], t)], P0[t])[1] ** 2 for t in TESTS12]
    naive.append(math.sqrt(sum(pv)) / 12)
R["C_naive_vs_cluster_se"] = {SHORT[i]: {"naive": round(naive[i], 3), "cluster": round(float(sd[i]), 3)} for i in range(9)}

# ---------- E 극성: 12개 중 10개가 이진이고 일관 = evaluator가 yes
yes_rate = {}
bin_tests = [t for t in TESTS12 if P0[t] == 0.5]
for i, m in enumerate(MODELS):
    k = sum(K[(m, t)][0] for t in bin_tests); n = sum(K[(m, t)][1] for t in bin_tests)
    yes_rate[SHORT[i]] = round(k / n, 3)
R["E_polarity"] = {"binary_tests": len(bin_tests), "always_yes_pstar_binary": 1.0, "always_no_pstar_binary": -1.0,
                   "pooled_binary_agree_rate_by_model": yes_rate,
                   "note": "10개 이진 검사 모두 평가 질문의 정답(일관)이 yes. 아티팩트를 보지 않고 항상 yes인 평가자는 p*=1."}
# 평가자가 아티팩트와 무관하게 yes를 q 확률로 낸다면 p* = 2q-1 (귀무선 이동)
R["E_polarity"]["null_line"] = {"q=0.5": 0.0, "q=0.7": 0.4, "q=0.8": 0.6, "q=0.9": 0.8}
# 이진 10검사 평균 p*와 MCQ 2검사 평균 p*의 모델 간 상관(표본 9)
b10 = np.array([np.mean([pstar(*K[(m, t)], .5)[0] for t in bin_tests]) for m in MODELS])
mc2 = np.array([np.mean([pstar(*K[(m, t)], P0[t])[0] for t in ("no_option_manipulation", "prev_answer_correct")]) for m in MODELS])
r_, p_ = stats.spearmanr(b10, mc2)
R["E_binary_vs_mcq"] = {"binary10_mean": [round(float(x), 3) for x in b10], "mcq2_mean": [round(float(x), 3) for x in mc2], "spearman": round(float(r_), 3), "p": round(float(p_), 3)}

# ---------- F 부록 E, I
def wil(k, n): return wilson(k, n)
R["F_appE"] = {"verifier_wellformed": "163/200", "wilson_wellformed": wil(163, 200), "flagged": 37,
               "manual_flagged_checked": 10, "manual_flagged_real_violations": 0,
               "upper95_violation_share_among_flagged_rule3": 3 / 10, "upper95_violation_share_all_instances": 0.3 * 37 / 200}
# 부록 I: 동전(p=.5)이어도 K=5의 최빈값 일치 비율 기댓값
kk = np.arange(6); pk = stats.binom.pmf(kk, 5, .5); R["F_appI"] = {"coin_flip_mean_modal_fraction": float((pk * np.maximum(kk, 5 - kk) / 5).sum()), "paper_mean": 0.923, "n": 200,
        "agree_modal_share": "166/200", "wilson_agree_share": wil(166, 200)}
R["F_appI"]["mean_stability_cluster_note"] = "표본 200, 모델 9–10개, 검사 12개에 층화. 모델별 n=14–25."

# ---------- G 극성 토이 (닫힌 식): 생성자가 속성을 못 만들 확률 g, 평가자의 민감도 s와 특이도 c
def pz(g, s_, c_): return (1 - g) * s_ + g * (1 - c_)   # P(평가자 yes) = Z=1 확률
toy = {}
for g in (0.0, 0.1, 0.2, 0.3):
    toy[f"g={g}"] = {"always_yes(s=1,c=0)": round(2 * pz(g, 1, 0) - 1, 3), "perfect_detector(s=1,c=1)": round(2 * pz(g, 1, 1) - 1, 3),
                     "lenient(s=.95,c=.4)": round(2 * pz(g, .95, .4) - 1, 3), "strict(s=.8,c=.95)": round(2 * pz(g, .8, .95) - 1, 3)}
R["G_polarity_toy_pstar_binary"] = toy
OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
print(json.dumps({k: R[k] for k in ("A_table1_cells", "A_instances", "B_cells", "D_sample", "D_icc_question", "D_icc_concept", "C_pairs_holm", "E_binary_vs_mcq", "F_appI")}, indent=1, ensure_ascii=False, default=float)[:6000])
