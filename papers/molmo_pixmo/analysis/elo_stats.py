"""사람 선호 Elo(표 1, 표 5, 그림 8, 표 9) 재계산과 불확실성 산술. 표준 라이브러리 + numpy + scipy.

실행: OMP_NUM_THREADS=1 python3 -I analysis/elo_stats.py  -> analysis/elo_results.json

논문은 Elo 점수에 구간을 주지 않고(표 1, 표 5), 평가자 일치도와 시드·반복도 적지 않았다. 그래서
  (1) 인쇄된 수치끼리의 정합(평균 열, 순위, 표 5의 승률 대 그림 8),
  (2) 논문이 밝힌 평가 규모(평가자 약 870명, 평가 325k, 모델 쌍당 약 450)로 만든 해석적 불확실성 하한,
  (3) 독립 평가(표 9, Chatbot Arena)와의 순위 대조
를 한다. (2)는 평가 하나하나가 독립이라는 가정의 하한이라 실제 불확실성은 이보다 크다.
"""
import itertools
import json
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tables import ARENA, BENCH, T1, T5, T5_DEFAULT_ELO  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "elo_results.json")
LOGIT_TO_ELO = 400 / math.log(10)  # 173.7
res = {}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


# ---------------------------------------------------------------- 1. 표 1 정합
rows = []
avg_diff = []
for name, grp, v, avg, elo, rank in T1:
    mean = sum(v) / len(v)
    avg_diff.append(round(mean - avg, 2))
    rows.append({"model": name, "group": grp, "avg_printed": avg, "avg_recomputed": round(mean, 2),
                 "elo": elo, "rank_printed": rank,
                 "avg_excl_pixmo_count": round(sum(v[:-1]) / 10, 2),
                 "avg_excl_both_counting": round(sum(v[:-2]) / 9, 2)})
res["table1_avg_check"] = {
    "max_abs_diff": max(abs(x) for x in avg_diff),
    "n_rows": len(T1),
    "n_rows_diff_over_0.05": sum(1 for x in avg_diff if abs(x) > 0.05),
    "diffs_over_0.05": [(r["model"], r["avg_printed"], r["avg_recomputed"]) for r in rows
                        if abs(r["avg_printed"] - r["avg_recomputed"]) > 0.05],
}

# Elo 순위 재계산 (같은 Elo는 같은 순위가 되는지)
elos = [r[4] for r in T1]
sorted_elos = sorted(elos, reverse=True)
rank_re = [1 + sorted_elos.index(e) for e in elos]
rank_ties = [(T1[i][0], T1[i][4], T1[i][5], rank_re[i]) for i in range(len(T1)) if rank_re[i] != T1[i][5]]
res["table1_rank_check"] = {"mismatch_rows (name, elo, printed, recomputed_min_rank)": rank_ties}

# 평균 대 Elo 상관
avg_p = np.array([r["avg_printed"] for r in rows])
elo_a = np.array(elos, dtype=float)
rho, p = stats.spearmanr(avg_p, elo_a)
res["elo_vs_avg"] = {"spearman_all27": round(float(rho), 3), "p": float(p)}
mask_nomolmo = np.array([r["group"] != "Molmo" for r in rows])
rho2, _ = stats.spearmanr(avg_p[mask_nomolmo], elo_a[mask_nomolmo])
# 학습 데이터 밖(10개 벤치마크)만의 평균
avg_ex = np.array([r["avg_excl_pixmo_count"] for r in rows])
rho3, _ = stats.spearmanr(avg_ex, elo_a)
res["elo_vs_avg"].update({"spearman_non_molmo_23": round(float(rho2), 3),
                          "spearman_avg_excl_pixmo_count": round(float(rho3), 3)})

# 선형 적합으로 Molmo가 평균 대비 Elo가 높은지 (다른 모델 23개로 적합)
sl, ic, r_, p_, se_ = stats.linregress(avg_p[mask_nomolmo], elo_a[mask_nomolmo])
pred = {r["model"]: round(ic + sl * r["avg_printed"], 1) for r in rows if r["group"] == "Molmo"}
resid = {r["model"]: round(r["elo"] - pred[r["model"]], 1) for r in rows if r["group"] == "Molmo"}
res["elo_vs_avg"]["fit_non_molmo"] = {"slope_elo_per_point": round(sl, 2), "intercept": round(ic, 1),
                                      "r": round(r_, 3), "pred_molmo": pred, "resid_molmo": resid}

# 평균 구성 민감도: PixMo-Count(학습 분포와 같은 수집 파이프라인)를 빼면 순위
def rank_by(key, names):
    order = sorted(rows, key=lambda r: -r[key])
    return {r["model"]: i + 1 for i, r in enumerate(order) if r["model"] in names}


top = ["Molmo-72B", "Qwen2-VL-72B", "GPT-4o-0513", "Gemini 1.5 Pro", "Claude-3.5 Sonnet", "InternVL2-Llama-3-76B"]
res["avg_rank_sensitivity"] = {
    "printed_11": rank_by("avg_printed", top),
    "excl_pixmo_count_10": rank_by("avg_excl_pixmo_count", top),
    "excl_both_counting_9": rank_by("avg_excl_both_counting", top),
    "values_top": {r["model"]: (r["avg_printed"], r["avg_excl_pixmo_count"], r["avg_excl_both_counting"])
                   for r in rows if r["model"] in top},
}
# 어느 모델이 Molmo-72B를 넘는 열 수
m72 = next(r for r in T1 if r[0] == "Molmo-72B")[2]
beat = {}
for name, grp, v, avg, elo, rank in T1:
    if name == "Molmo-72B":
        continue
    beat[name] = [BENCH[i] for i in range(11) if v[i] > m72[i]]
res["benchmarks_where_model_beats_molmo72b"] = {k: v for k, v in beat.items() if len(v) >= 6}
res["molmo72b_best_in_n_columns"] = sum(1 for i in range(11) if all(m72[i] >= r[2][i] for r in T1))
res["molmo72b_best_columns"] = [BENCH[i] for i in range(11) if all(m72[i] >= r[2][i] for r in T1)]

# ---------------------------------------------------------------- 2. 평가 규모 산술
N_MODELS = len(T1)
pairs = N_MODELS * (N_MODELS - 1) // 2
res["scale"] = {
    "models": N_MODELS, "model_pairs": pairs,
    "ratings_total_stated": 325_000, "per_pair_stated": 450,
    "ratings_if_450_per_unordered_pair": pairs * 450,
    "ratings_if_450_per_ordered_pair": pairs * 450 * 2,
    "implied_per_unordered_pair": round(325_000 / pairs, 1),
    "annotators": 870, "ratings_per_annotator": round(325_000 / 870, 1),
    "prompts": 15_000, "ratings_per_prompt": round(325_000 / 15_000, 1),
    "ratings_per_model_if_925_per_pair": round(325_000 / pairs * (N_MODELS - 1)),
    "ratings_per_model_if_450_per_pair": 450 * (N_MODELS - 1),
}

# 해석적 SE (BT, 모든 쌍 같은 횟수, 독립 평가, 이진 승패의 보수적 분산 p(1-p)=0.25)
def se_diff_elo(n_pair, n_models=N_MODELS, tie_frac=0.0):
    var_logit = 2 / (0.25 * n_pair * n_models)  # 완전그래프 BT의 두 모델 평점 차 분산
    return LOGIT_TO_ELO * math.sqrt(var_logit * (1 - tie_frac))


se_tab = {}
for n_pair in (450, 925):
    for tie in (0.0, 0.4):
        se_tab[f"n_pair={n_pair},ties={tie}"] = round(se_diff_elo(n_pair, tie_frac=tie), 2)
res["elo_se_diff"] = se_tab

by_elo = sorted(T1, key=lambda r: -r[4])
comp = []
for a, b in itertools.combinations(by_elo[:8], 2):
    d = a[4] - b[4]
    comp.append({"a": a[0], "b": b[0], "diff": d,
                 "z_n450_binary": round(d / se_diff_elo(450), 2),
                 "z_n925_ties0.4": round(d / se_diff_elo(925, tie_frac=0.4), 2)})
res["elo_pairs_top8"] = comp
# Molmo-72B 대 관련 모델
claims = {}
for other in ["GPT-4o-0513", "Gemini 1.5 Pro", "Claude-3.5 Sonnet", "Gemini 1.5 Flash", "Llama-3.2V-90B",
              "Qwen2-VL-72B", "GPT-4V"]:
    e = next(r[4] for r in T1 if r[0] == other)
    d = 1077 - e
    claims[other] = {"diff": d, "z_conservative": round(d / se_diff_elo(450), 2),
                     "z_optimistic": round(d / se_diff_elo(925, tie_frac=0.4), 2)}
res["molmo72b_claims_z"] = claims
# 모델 쌍 직접 비교(450개): 승률 표준오차를 Elo로
p_se = 0.5 / math.sqrt(450)
res["head_to_head_450"] = {"se_winrate_pp": round(100 * p_se, 2),
                           "ci95_winrate_pp": round(196 * p_se, 2),
                           "ci95_elo_equiv": round(LOGIT_TO_ELO * 4 * 1.96 * p_se, 1)}

# ---------------------------------------------------------------- 3. 표 5와 그림 8
t5 = []
for name, elo, win_pct, w, l, tg, tb in T5:
    tot = w + l + tg + tb
    wl = w / (w + l)
    half = (w + 0.5 * (tg + tb)) / tot
    elo_diff_half = LOGIT_TO_ELO * math.log(half / (1 - half))
    row = {"model": name, "table5_elo": elo, "table5_win_pct": win_pct, "sum_fig8": round(tot, 1),
           "win_excl_ties_pct": round(100 * wl, 1), "win_pct_match": abs(100 * wl - win_pct) < 1.0,
           "tie_total_pct": round(tg + tb, 1), "both_bad_share_of_ties": round(tb / (tg + tb), 2),
           "elo_diff_table5": elo - T5_DEFAULT_ELO,
           "elo_diff_from_halfscore": round(elo_diff_half, 1)}
    for N in (500, 1000):
        n_nt = N * (w + l) / 100
        lo, hi = wilson(round(n_nt * wl), round(n_nt))
        row[f"N{N}_nontie"] = round(n_nt)
        row[f"N{N}_ci"] = [round(100 * lo, 1), round(100 * hi, 1)]
        row[f"N{N}_excludes50"] = bool(lo > 0.5 or hi < 0.5)
    t5.append(row)
res["table5"] = t5
res["table5_all_win_pct_match"] = all(r["win_pct_match"] for r in t5)
res["table5_n_excl50_N500"] = [r["model"] for r in t5 if r["N500_excludes50"]]
res["table5_n_not_excl50_N500"] = [r["model"] for r in t5 if not r["N500_excludes50"]]
res["table5_elo_gap_default_to_gpt4o_captions"] = 1018 - 1014

# ---------------------------------------------------------------- 4. 독립 평가와 대조
ar = np.array([[a[1], a[2]] for a in ARENA], dtype=float)
rho_a, p_a = stats.spearmanr(ar[:, 0], ar[:, 1])
tau_a, _ = stats.kendalltau(ar[:, 0], ar[:, 1])
res["arena_cross"] = {
    "n_shared_models": len(ARENA),
    "spearman": round(float(rho_a), 3), "p": round(float(p_a), 4), "kendall_tau": round(float(tau_a), 3),
    "molmo72b_rank_in_house_among_shared": 1 + sum(1 for a in ARENA if a[1] > 1077),
    "molmo72b_rank_arena_among_shared": 1 + sum(1 for a in ARENA if a[2] > 1115),
    "gap_molmo72b_minus_gpt4o": {"in_house": 1077 - 1079, "arena": 1115 - 1213},
    "gap_molmo72b_minus_sonnet": {"in_house": 1077 - 1069, "arena": 1115 - 1187},
    "gap_molmo72b_minus_qwen72": {"in_house": 1077 - 1037, "arena": 1115 - 1113},
    "gap_molmo72b_minus_pixtral": {"in_house": 1077 - 1016, "arena": 1115 - 1085},
    "arena_listed_models_above_molmo72b": 13,
}
# 같은 모델 차 (Molmo - 다른 모델): 두 평가 사이의 차이와 Arena CI
diffs = []
for a in ARENA:
    if a[0] == "Molmo-72B":
        continue
    diffs.append({"model": a[0], "in_house_gap": 1077 - a[1], "arena_gap": 1115 - a[2],
                  "shift": (1115 - a[2]) - (1077 - a[1])})
res["arena_cross"]["molmo72b_gap_shift"] = diffs
# 순위 상관을 Molmo 둘 빼고도
non = [a for a in ARENA if not a[0].startswith("Molmo")]
rho_n, _ = stats.spearmanr([a[1] for a in non], [a[2] for a in non])
res["arena_cross"]["spearman_without_molmo"] = round(float(rho_n), 3)
res["arena_cross"]["n_without_molmo"] = len(non)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ["table1_avg_check", "table1_rank_check", "elo_vs_avg",
                                      "avg_rank_sensitivity", "scale", "elo_se_diff", "molmo72b_claims_z",
                                      "table5_all_win_pct_match", "table5_n_excl50_N500",
                                      "table5_n_not_excl50_N500", "arena_cross",
                                      "molmo72b_best_columns"]}, ensure_ascii=False, indent=1))
