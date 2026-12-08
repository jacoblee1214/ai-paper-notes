"""Verma 외 (AgentJudgeBench, EMNLP 2026 main 659 = arXiv:2608.26623v1) 표 1-4, 9-13, 19-20, 24, 28-29와
그림 10의 인쇄 수치를 다시 계산한다.

판정자 판정 파일(파일당 90-230 MB)은 받지 않았으므로 모든 계산은 논문에 인쇄된 값과 닫힌 식만 쓴다.
모델 호출, 시뮬레이션 없음. numpy, scipy만 사용.
출력: analysis/recompute_results.json
실행: python3 -I analysis/recompute.py   (논문 폴더에서, 수 초)
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
out = {}

JUDGES = ["OSS20", "QwQ32", "OSS120", "ClS4", "Gem", "GPT5"]
GENS = ["Sm3B", "Ll8B", "Qw32B", "Ll70B", "GPT5g"]
TIERS = ["easy", "medium", "hard"]

# 표 2: 생성기별 6개 판정자 x (E GT, E noGT, M GT, M noGT, H GT, H noGT). Prom2 행은 별도.
T2 = {
    "Sm3B": [[84.8, 85.3, 81.7, 79.3, 77.4, 69.0], [90.0, 86.7, 84.8, 80.3, 77.2, 69.7], [89.2, 86.3, 84.8, 80.2, 77.8, 69.7],
             [86.5, 86.8, 81.3, 80.9, 74.2, 71.2], [81.1, 86.6, 77.7, 80.7, 73.4, 70.8], [86.0, 87.3, 81.6, 82.0, 76.9, 73.3]],
    "Ll8B": [[87.4, 89.5, 85.3, 85.7, 81.2, 75.9], [94.2, 91.2, 90.8, 86.8, 84.1, 76.6], [93.1, 90.7, 89.8, 86.6, 83.6, 76.6],
             [90.3, 90.6, 86.5, 86.6, 80.3, 77.1], [85.9, 91.9, 83.3, 87.6, 78.7, 78.2], [88.5, 91.4, 85.0, 87.5, 80.6, 79.0]],
    "Qw32B": [[88.4, 93.2, 85.8, 88.7, 82.7, 81.1], [95.0, 93.9, 90.9, 89.1, 84.7, 81.1], [93.9, 94.0, 90.0, 89.2, 84.4, 81.3],
              [92.7, 94.0, 88.5, 89.2, 82.1, 81.6], [86.4, 94.1, 83.0, 89.2, 78.1, 81.4], [90.5, 93.9, 86.4, 89.4, 81.9, 81.7]],
    "Ll70B": [[89.0, 94.5, 87.2, 91.2, 83.9, 84.0], [96.6, 95.6, 93.6, 92.1, 87.5, 84.4], [96.0, 95.5, 93.0, 92.1, 87.2, 84.5],
              [93.3, 94.6, 89.9, 90.7, 83.7, 83.3], [90.5, 95.7, 86.5, 92.2, 82.2, 84.6], [91.4, 95.2, 87.4, 91.7, 83.0, 84.6]],
    "GPT5g": [[83.1, 85.6, 82.1, 83.9, 79.4, 79.5], [85.7, 85.8, 84.3, 84.2, 80.5, 79.8], [84.8, 85.3, 83.9, 83.3, 80.7, 78.6],
              [86.1, 87.3, 84.5, 85.4, 80.7, 81.2], [81.6, 85.2, 80.2, 83.3, 77.6, 78.4], [85.8, 87.0, 84.1, 84.9, 81.4, 79.8]],
}
T2P = {"Sm3B": [64.0, 67.1, 61.6, 64.9, 58.6, 60.2], "Ll8B": [60.8, 63.2, 59.0, 60.8, 56.7, 58.4], "Qw32B": [64.4, 66.7, 62.0, 64.5, 59.1, 61.5],
       "Ll70B": [66.5, 68.6, 62.8, 65.2, 58.3, 60.2], "GPT5g": [57.1, 60.9, 57.9, 61.1, 57.8, 60.5]}
# 표 11: 생성기의 프로그램 판정자 정확도 p̄ = '항상 1.0' 판정자의 정렬도(식 4a에서 l=1이면 match=p)
T11 = {"Ll70B": [96.1, 92.5, 84.5], "Qw32B": [93.7, 88.5, 80.0], "Ll8B": [89.3, 85.2, 74.4], "GPT5g": [82.0, 79.4, 72.9], "Sm3B": [83.5, 77.2, 65.5]}
# 표 9: 판정된 레코드 수 (easy, medium, hard)
T9 = {"Ll70B": [3765, 3771, 3764], "Ll8B": [3707, 3698, 3606], "Qw32B": [3271, 3421, 3548], "Sm3B": [3300, 3042, 3299], "GPT5g": [3807, 3802, 3807]}
A = np.array([T2[g] for g in GENS])  # 생성기 x 판정자 x 6
cells = {}  # (g, j, tier, cond) -> value
for gi, g in enumerate(GENS):
    for ji, j in enumerate(JUDGES):
        for ti, t in enumerate(TIERS):
            for ci, c in enumerate(["GT", "noGT"]):
                cells[(g, j, t, c)] = T2[g][ji][2 * ti + ci]


def wilson(k, n, conf=0.95):
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=conf, method="wilson")
    return [round(100 * ci.low, 1), round(100 * ci.high, 1)]


def holm(ps, alpha=0.05):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [None] * len(ps)
    rej = [False] * len(ps)
    m = len(ps)
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
        rej[i] = run <= alpha
    return adj, rej


# ---------------------------------------------------------------- 1. 표 2 내부 검사
o = {}
mono = {"GT": 0, "noGT": 0}
for g in GENS:
    for j in JUDGES:
        for c in ("GT", "noGT"):
            v = [cells[(g, j, t, c)] for t in TIERS]
            mono[c] += int(v[0] > v[1] > v[2])
o["monotone_pairs_of_30"] = mono
dr = {"GT": [], "noGT": []}
e2m = {"GT": [], "noGT": []}
m2h = {"GT": [], "noGT": []}
for g in GENS:
    for j in JUDGES:
        for c in ("GT", "noGT"):
            v = [cells[(g, j, t, c)] for t in TIERS]
            dr[c].append(v[0] - v[2]); e2m[c].append(v[0] - v[1]); m2h[c].append(v[1] - v[2])
o["mean_drop_easy_to_hard_pp"] = {c: round(float(np.mean(dr[c])), 2) for c in dr}
o["ratio_noGT_over_GT_drop"] = round(float(np.mean(dr["noGT"]) / np.mean(dr["GT"])), 2)
o["mean_drop_easy_to_med_pp"] = {c: round(float(np.mean(e2m[c])), 2) for c in e2m}
o["mean_drop_med_to_hard_pp"] = {c: round(float(np.mean(m2h[c])), 2) for c in m2h}
o["med_to_hard_GT_range_pp"] = [round(min(m2h["GT"]), 1), round(max(m2h["GT"]), 1)]
# 'hard noGT 6 판정자가 77-82% 띠' 주장
band = {}
for g in GENS:
    v = [cells[(g, j, "hard", "noGT")] for j in JUDGES]
    band[g] = {"min": min(v), "max": max(v), "in_77_82": bool(min(v) >= 77 and max(v) <= 82)}
o["hard_noGT_band_by_generator"] = band
allv = [cells[(g, j, "hard", "noGT")] for g in GENS for j in JUDGES]
o["hard_noGT_all30_range"] = [min(allv), max(allv)]
o["hard_noGT_share_in_77_82_of_30"] = sum(77 <= x <= 82 for x in allv)
out["T2_checks"] = o

# ---------------------------------------------------------------- 2. 상수 바닥(항상 1.0) 대비
fl = {}
below = {"GT": 0, "noGT": 0}
within_1p5 = {"GT": 0, "noGT": 0}
above_gt1p5 = {"GT": 0, "noGT": 0}
exc_by_cell = {}
for g in GENS:
    for ti, t in enumerate(TIERS):
        floor = T11[g][ti]
        for c in ("GT", "noGT"):
            ex = [round(cells[(g, j, t, c)] - floor, 1) for j in JUDGES]
            exc_by_cell[f"{g}|{t}|{c}"] = {"floor": floor, "excess": dict(zip(JUDGES, ex))}
            for e in ex:
                below[c] += int(e < 0)
                within_1p5[c] += int(abs(e) <= 1.5)
                above_gt1p5[c] += int(e > 1.5)
fl["n_cells_per_condition"] = 90
fl["cells_below_floor"] = below
fl["cells_within_pm1p5pp_of_floor"] = within_1p5
fl["cells_above_floor_by_more_than_1p5pp"] = above_gt1p5
# 평균 초과 이득
for c in ("GT", "noGT"):
    fl[f"mean_excess_{c}_by_tier"] = {t: round(float(np.mean([cells[(g, j, t, c)] - T11[g][ti] for g in GENS for j in JUDGES])), 2) for ti, t in enumerate(TIERS)}
    fl[f"mean_excess_{c}_by_judge"] = {j: round(float(np.mean([cells[(g, j, t, c)] - T11[g][ti] for g in GENS for ti, t in enumerate(TIERS)])), 2) for j in JUDGES}
    fl[f"mean_excess_{c}_by_generator"] = {g: round(float(np.mean([cells[(g, j, t, c)] - T11[g][ti] for j in JUDGES for ti, t in enumerate(TIERS)])), 2) for g in GENS}
# 하락 폭: 바닥의 easy->hard 하락 대 판정자
fl["floor_drop_easy_to_hard_by_gen"] = {g: round(T11[g][0] - T11[g][2], 1) for g in GENS}
fl["mean_floor_drop"] = round(float(np.mean([T11[g][0] - T11[g][2] for g in GENS])), 2)
fl["mean_judge_drop_noGT"] = o["mean_drop_easy_to_hard_pp"]["noGT"]
fl["mean_judge_drop_GT"] = o["mean_drop_easy_to_hard_pp"]["GT"]
# 생성기 x 난이도 15칸에서 hard noGT 평균 정렬도와 바닥의 상관
x = [T11[g][ti] for g in GENS for ti in range(3)]
y = [float(np.mean([cells[(g, j, t, "noGT")] for j in JUDGES])) for g in GENS for t in TIERS]
fl["pearson_noGT_mean_vs_floor_15cells"] = round(float(np.corrcoef(x, y)[0, 1]), 4)
fl["mean_abs_gap_noGT_mean_vs_floor_pp"] = round(float(np.mean(np.abs(np.array(y) - np.array(x)))), 2)
yg = [float(np.mean([cells[(g, j, t, "GT")] for j in JUDGES])) for g in GENS for t in TIERS]
fl["pearson_GT_mean_vs_floor_15cells"] = round(float(np.corrcoef(x, yg)[0, 1]), 4)
# 생성기 간 hard noGT '천장': 천장이 아니라 생성기 정확도를 따라간다
fl["hard_noGT_judge_mean_by_gen"] = {g: round(float(np.mean([cells[(g, j, "hard", "noGT")] for j in JUDGES])), 1) for g in GENS}
fl["hard_floor_by_gen"] = {g: T11[g][2] for g in GENS}
# 바닥 가중 민감도: 부록 S는 가중 방식에 따라 최대 1.5 pp 이동한다고 적음 -> 위 within_1p5
# Prometheus-2 (표 2의 Prom2 행)는 바닥 아래인가
pb = 0; pn = 0
for g in GENS:
    for ti in range(3):
        for ci in range(2):
            pn += 1
            pb += int(T2P[g][2 * ti + ci] < T11[g][ti])
fl["prom2_cells_below_floor"] = f"{pb}/{pn}"
# 논문 본문 '독립 판정자는 기댓값 50%': 판정이 3값 균등 무작위일 때 p=1이면 (1+0.5+0)/3
fl["uniform_random_judge_vs_p1"] = round((1 + 0.5 + 0) / 3, 3)
fl["const_one_vs_stated_50pct"] = {g: T11[g] for g in GENS}
out["floor_always_pass"] = fl
out["floor_detail"] = exc_by_cell

# 표 24: 판정자별 지표 정렬 (GT, noGT) - 바닥 지표별 값이 없어 요약만
# ---------------------------------------------------------------- 3. 난이도 기울기와 구간
# 표 10의 Llama-3.3-70B 95% 부트스트랩 구간으로 근사 SE를 만들고, 비짝 z로 판정자 간 차이를 본다(보수적).
T10 = {  # judge: [(E GT mean, lo, hi), (E noGT), (M GT), (M noGT), (H GT), (H noGT)]
    "GPT5": [(91.4, 91.0, 91.7), (95.2, 94.8, 95.6), (87.4, 87.0, 87.8), (91.7, 91.2, 92.2), (83.0, 82.6, 83.4), (84.6, 83.9, 85.2)],
    "ClS4": [(93.3, 93.0, 93.7), (94.6, 94.3, 95.0), (89.9, 89.5, 90.4), (90.7, 90.2, 91.2), (83.7, 83.1, 84.2), (83.3, 82.6, 83.9)],
    "Gem": [(90.5, 90.0, 91.0), (95.7, 95.4, 96.1), (86.5, 86.0, 87.0), (92.2, 91.7, 92.7), (82.2, 81.6, 82.7), (84.6, 83.9, 85.2)],
    "QwQ32": [(96.6, 96.3, 96.9), (95.6, 95.2, 95.9), (93.6, 93.2, 94.0), (92.1, 91.6, 92.5), (87.5, 86.9, 88.0), (84.4, 83.7, 85.1)],
    "OSS20": [(89.0, 88.7, 89.3), (94.5, 94.1, 94.9), (87.2, 86.9, 87.5), (91.2, 90.7, 91.7), (83.9, 83.5, 84.2), (84.0, 83.3, 84.7)],
    "OSS120": [(96.0, 95.7, 96.3), (95.5, 95.2, 95.9), (93.0, 92.6, 93.4), (92.1, 91.7, 92.6), (87.2, 86.7, 87.8), (84.5, 83.8, 85.2)],
}
t10 = {}
# 표 10 평균이 표 2와 같은가
mism = []
for j, rows in T10.items():
    for k, (m, lo, hi) in enumerate(rows):
        t2v = T2["Ll70B"][JUDGES.index(j)][k]
        if abs(m - t2v) > 0.11:
            mism.append((j, k, m, t2v))
t10["table10_vs_table2_mismatch"] = mism
hw = [(hi - lo) / 2 for rows in T10.values() for (m, lo, hi) in rows]
t10["halfwidth_pp_range"] = [round(min(hw), 2), round(max(hw), 2)]
# 비짝 z, 6명 15쌍 x 6칸 = 90 검정, 칸 내 Holm(15)
cell_names = ["easy|GT", "easy|noGT", "medium|GT", "medium|noGT", "hard|GT", "hard|noGT"]
pw = {}
for k, name in enumerate(cell_names):
    ps = []; pairs = []
    for a_, b_ in itertools.combinations(T10.keys(), 2):
        ma, la, ha = T10[a_][k]; mb, lb, hb = T10[b_][k]
        se = math.sqrt(((ha - la) / 3.92) ** 2 + ((hb - lb) / 3.92) ** 2)
        z = (ma - mb) / se
        ps.append(2 * stats.norm.sf(abs(z))); pairs.append(f"{a_}-{b_}")
    adj, rej = holm(ps)
    pw[name] = {"n_pairs": len(ps), "n_sig_holm05_unpaired": int(sum(rej)),
                "max_gap_pp": round(max(abs(T10[a_][k][0] - T10[b_][k][0]) for a_, b_ in itertools.combinations(T10.keys(), 2)), 1)}
t10["pairwise_unpaired_holm_by_cell"] = pw
# 칸 내 최대 차이
out["T10_bootstrap"] = t10

# 인접 난이도 하락의 구간(비짝, 같은 판정자): medium->hard 와 easy->medium
sl = {}
for j, rows in T10.items():
    for c, off in (("GT", 0), ("noGT", 1)):
        e, m, h = rows[0 + off], rows[2 + off], rows[4 + off]
        def se(r): return (r[2] - r[1]) / 3.92
        d1 = e[0] - m[0]; s1 = math.hypot(se(e), se(m))
        d2 = m[0] - h[0]; s2 = math.hypot(se(m), se(h))
        sl[f"{j}|{c}"] = {"easy_to_med": [round(d1, 1), round(d1 - 1.96 * s1, 1), round(d1 + 1.96 * s1, 1)],
                          "med_to_hard": [round(d2, 1), round(d2 - 1.96 * s2, 1), round(d2 + 1.96 * s2, 1)]}
out["T10_adjacent_drops_ll70b"] = sl

# ---------------------------------------------------------------- 4. 표 9: 난이도별 판정 표본과 탈락
att = {}
for g, v in T9.items():
    att[g] = {"n": v, "rate_pct": [round(100 * x / 3808, 1) for x in v],
              "total": sum(v), "spread_easy_minus_hard": v[0] - v[2], "spread_med_minus_hard": v[1] - v[2]}
tot = sum(sum(v) for v in T9.values())
att["_sum_total"] = tot
att["_check_321648"] = tot * 6
att["_excluded_records"] = 57120 - tot
att["_excluded_pct"] = round(100 * (57120 - tot) / 57120, 2)
att["_tuples_if_record_level_drop"] = (57120 - tot) * 6  # 321,648 = 342,720 - 21,072 이므로 6명 모두 같은 레코드 집합
att["_paper_null_tuples_claim"] = 10498
att["_paper_unparseable_pct_claim"] = 5.7
att["_implied_unparseable_records"] = round(0.057 * 57120)
att["_implied_residual_for_nulls_records"] = (57120 - tot) - round(0.057 * 57120)
att["_implied_null_tuples_from_residual"] = ((57120 - tot) - round(0.057 * 57120)) * 6
# 선택 편향 상한: 난이도 칸마다 포함 집합이 다름. 제외된 레코드의 정렬도가 d pp 낮다고 가정할 때 평균 이동
sens = {}
for g, v in T9.items():
    sens[g] = {}
    for d in (10, 25):
        # easy 대비 hard 평균 차이에서 포함률 차이에 의한 평균 이동 상한(제외분이 d pp 낮은 경우)
        shift = [round((1 - x / 3808) * d, 2) for x in v]
        sens[g][f"excluded_worse_by_{d}pp_mean_shift_by_tier"] = shift
att["_selection_shift_bound_pp"] = sens
out["T9_attrition"] = att

# ---------------------------------------------------------------- 5. 표 3, 그림 10: 판정자 간 일치
labs = ["OSS20", "QwQ32", "OSS120", "ClS4", "Gem", "GPT5"]
agree = {("OSS20", "QwQ32"): 77.4, ("OSS20", "OSS120"): 78.4, ("OSS20", "ClS4"): 70.4, ("OSS20", "Gem"): 74.5, ("OSS20", "GPT5"): 75.2,
         ("QwQ32", "OSS120"): 89.4, ("QwQ32", "ClS4"): 85.1, ("QwQ32", "Gem"): 80.7, ("QwQ32", "GPT5"): 79.7,
         ("OSS120", "ClS4"): 83.2, ("OSS120", "Gem"): 81.6, ("OSS120", "GPT5"): 79.8,
         ("ClS4", "Gem"): 76.5, ("ClS4", "GPT5"): 78.4, ("Gem", "GPT5"): 76.4}
kappa = {("OSS20", "QwQ32"): .386, ("OSS20", "OSS120"): .414, ("OSS20", "ClS4"): .225, ("OSS20", "Gem"): .387, ("OSS20", "GPT5"): .419,
         ("QwQ32", "OSS120"): .606, ("QwQ32", "ClS4"): .490, ("QwQ32", "Gem"): .411, ("QwQ32", "GPT5"): .446,
         ("OSS120", "ClS4"): .424, ("OSS120", "Gem"): .437, ("OSS120", "GPT5"): .449,
         ("ClS4", "Gem"): .328, ("ClS4", "GPT5"): .430, ("Gem", "GPT5"): .432}
a3 = {"mean_agreement_pct": round(float(np.mean(list(agree.values()))), 2), "mean_kappa": round(float(np.mean(list(kappa.values()))), 3),
      "paper_claims": {"mean_agreement": 79.1, "mean_kappa": 0.419}}
# 그림 10 혼동행렬 (% of N, 행=판정자1, 열=판정자2, 값 0/0.5/1)
F10 = {"QwQ32xOSS120": [[1.3, 0.8, 0.3], [1.3, 10.3, 4.9], [0.4, 4.4, 76.3]],
       "ClS4xOSS20": [[0.7, 0.4, 0.2], [1.9, 9.7, 8.3], [0.7, 18.2, 60.0]]}
f10 = {}
for k, M in F10.items():
    M = np.array(M); s = M.sum(); P = M / s
    po = float(np.trace(P)); pe = float((P.sum(1) * P.sum(0)).sum())
    kap = (po - pe) / (1 - pe)
    off = M.sum() - np.trace(M)
    half = M[0, 1] + M[1, 0] + M[1, 2] + M[2, 1]
    f10[k] = {"sum": round(float(s), 1), "agree_pct": round(100 * po, 1), "kappa": round(kap, 3), "offdiag_with_half_pct": round(100 * half / off, 1),
              "marginal_1.0_rate_judge1": round(100 * float(P.sum(1)[2]), 1), "marginal_1.0_rate_judge2": round(100 * float(P.sum(0)[2]), 1)}
a3["fig10"] = f10
a3["table3_vs_fig10_QwQxOSS120_agree"] = [89.4, f10["QwQ32xOSS120"]["agree_pct"]]
a3["table3_vs_fig10_ClSxOSS20_agree"] = [70.4, f10["ClS4xOSS20"]["agree_pct"]]
# 판정 표 29: 0.5 비율 대 이진화 이득 상관
T29 = {"OSS20": (84.0, 97.0, 26.5), "QwQ32": (87.6, 94.7, 15.2), "OSS120": (87.5, 95.4, 14.0), "ClS4": (85.4, 94.7, 18.6), "Gem": (81.7, 90.0, 12.2), "GPT5": (84.8, 96.6, 28.2)}
std = [v[0] for v in T29.values()]; bi = [v[1] for v in T29.values()]; hr = [v[2] for v in T29.values()]
a3["T29_spearman_std_vs_binary"] = [round(float(stats.spearmanr(std, bi)[0]), 3), round(float(stats.spearmanr(std, bi)[1]), 3)]
a3["T29_spearman_halfrate_vs_binary_gain"] = round(float(stats.spearmanr(hr, [b - s for s, b in zip(std, bi)])[0]), 3)
a3["T29_binary_floor_note"] = "이진 정렬도 90-97%는 '항상 1' 이진 바닥(프로그램 점수 0.5 이상 비율)과 비교해야 함: 자료 없음 -> R"
out["T3_F10_agreement"] = a3

# ---------------------------------------------------------------- 6. 사람 검증 (표 12, 13)
h = {}
T12 = {"tool": (111, 9), "param": (99, 21), "seq": (117, 3), "cov": (118, 2)}
tot_a = sum(v[0] for v in T12.values()); tot_n = sum(v[0] + v[1] for v in T12.values())
h["overall"] = [tot_a, tot_n, round(100 * tot_a / tot_n, 1), wilson(tot_a, tot_n)]
h["by_metric_wilson"] = {k: [v[0], v[0] + v[1], round(100 * v[0] / 120, 1), wilson(v[0], 120)] for k, v in T12.items()}
# 레코드 군집(120 레코드 x 4 지표)을 고려한 유효 표본 하한: 레코드 단위 보수 구간(디자인 효과 2 가정)
h["overall_wilson_deff2"] = wilson(int(round(tot_a / 2)), int(tot_n / 2))
T12d = {"linear": 70, "fan_out": 77, "fan_in": 75, "diamond": 77, "opt_enrich": 68, "loop_like": 78}
h["by_dag_sum"] = sum(T12d.values())
h["by_dag_wilson"] = {k: [v, 80, round(100 * v / 80, 1), wilson(v, 80)] for k, v in T12d.items()}
# 표 13
T13 = {"GPT5": (78.7, 71.2), "ClS4": (78.1, 74.5), "Gem": (78.3, 68.0), "QwQ32": (82.9, 74.3), "OSS20": (79.0, 70.2), "OSS120": (82.2, 79.4)}
pr = {j: v[0] for j, v in T13.items()}; hu = {j: v[1] for j, v in T13.items()}
rk = lambda d: {j: int(r) for j, r in zip(d, stats.rankdata([-d[j] for j in d]))}
h["T13_rank_prog"] = rk(pr); h["T13_rank_human"] = rk(hu)
h["T13_delta_check"] = {j: round(v[1] - v[0], 1) for j, v in T13.items()}
rho, p = stats.spearmanr(list(pr.values()), list(hu.values()))
h["T13_spearman"] = [round(float(rho), 3), round(float(p), 3)]
h["T13_mean_delta"] = round(float(np.mean([v[1] - v[0] for v in T13.values()])), 2)
h["T13_range_prog_pp"] = round(max(pr.values()) - min(pr.values()), 1)
h["T13_range_human_pp"] = round(max(hu.values()) - min(hu.values()), 1)
h["T13_top2_gap_human"] = round(79.4 - 74.5, 1)
h["T13_top2_gap_prog"] = round(82.9 - 82.2, 1)
# 레코드 수 120에서 정렬도 차이의 최소 유의 크기(가정: 레코드 정렬도 SD 14 pp, 판정자 간 짝 상관 0.6)
for sd, r in ((14, 0.6), (14, 0.3)):
    sed = sd * math.sqrt(2 * (1 - r)) / math.sqrt(120)
    h[f"T13_min_detectable_pairdiff_sd{sd}_r{r}"] = round(1.96 * sed, 1)
h["T13_note"] = "SD, r은 가정(레코드 단위 자료 없음). 판정자 간 차이 5 pp 안팎이 구분되는지는 R로."
h["T13_mean_ci"] = "n=120 레코드, 표본 한 명의 라벨러"
out["human_validation"] = h

# ---------------------------------------------------------------- 7. 재작성 검증 (표 19, 20, 22)
rw = {}
n = 198
T20 = {"med_preserves": (188, 0, 10), "hard_preserves": (152, 0, 46), "med_harder": (114, 1, 83), "hard_harder": (186, 0, 12)}
rw["unanimous_yes_wilson"] = {k: [v[0], n, round(100 * v[0] / n, 1), wilson(v[0], n)] for k, v in T20.items()}
rw["sum_check"] = {k: sum(v) for k, v in T20.items()}
rw["hard_not_unanimous_yes_pct"] = round(100 * 46 / n, 1)
rw["hard_not_preserved_by_gpt54_alone"] = [round(100 * (1 - 0.778), 1), "44/198 가 GPT-5.4 단독(표 19 77.8%), Claude 0, Gemini 5(2.5%)"]
rw["hard_not_preserved_claude_gemini"] = [round(100 * (1 - 0.975), 1), "Claude+Gemini 만의 만장일치 97.5% (표 22)"]
rw["sample_share_of_3808_pct"] = round(100 * n / 3808, 1)
rw["note_judges_are_LLMs"] = "재작성 검증은 LLM 메타판정자 3명, 사람 검증은 없음. 선별 33개/토폴로지"
out["rewrite_validation"] = rw

# ---------------------------------------------------------------- 8. 표 1 (C3) 대 표 2
T1 = {"QwQ32": {"GT": [96.6, 92.3, 84.6], "noGT": [95.6, 92.0, 84.4], "cGT": [95.5, 92.0, 84.6]},
      "Gem": {"GT": [90.7, 86.4, 78.9], "noGT": [95.7, 92.1, 84.6], "cGT": [92.5, 86.4, 78.9]}}
c3 = {}
for j, d in T1.items():
    t2gt = [cells[("Ll70B", j, t, "GT")] for t in TIERS]
    t2no = [cells[("Ll70B", j, t, "noGT")] for t in TIERS]
    c3[j] = {"T1_GT": d["GT"], "T2_GT": t2gt, "diff_T1_minus_T2_GT": [round(a - b, 1) for a, b in zip(d["GT"], t2gt)],
             "T1_noGT": d["noGT"], "T2_noGT": t2no, "diff_noGT": [round(a - b, 1) for a, b in zip(d["noGT"], t2no)]}
    c3[j]["cGT_minus_GT"] = [round(a - b, 1) for a, b in zip(d["cGT"], d["GT"])]
    c3[j]["cGT_minus_noGT"] = [round(a - b, 1) for a, b in zip(d["cGT"], d["noGT"])]
c3["floor_ll70b"] = T11["Ll70B"]
c3["note"] = "표 1의 with-GT 열은 hard에서 표 2/표 10보다 QwQ 2.9, Gemini 3.3 pp 낮다. 표 10 CI 반폭은 0.7 pp 이하."
out["C3_table1_vs_table2"] = c3

# ---------------------------------------------------------------- 9. 표 4 (C2 재보정 프롬프트)
T4 = {"Ll70B": (84.3, 84.7), "Qw32B": (81.4, 82.4), "GPT5g": (79.5, 80.0), "Ll8B": (77.2, 81.3), "Sm3B": (70.6, 76.2)}
c2 = {}
for g, (a_, b_) in T4.items():
    mean6 = float(np.mean([cells[(g, j, "hard", "noGT")] for j in JUDGES]))
    c2[g] = {"T4_1.0default": a_, "T4_0.5default": b_, "delta": round(b_ - a_, 1), "T2_mean6_hard_noGT": round(mean6, 1),
             "floor_hard": T11[g][2], "gap_default05_minus_floor": round(b_ - T11[g][2], 1), "gap_default10_minus_floor": round(a_ - T11[g][2], 1)}
out["C2_table4"] = c2

# ---------------------------------------------------------------- 10. 판정자 순위 (GT, 표 6)
mean_gt = {j: round(float(np.mean([cells[(g, j, t, "GT")] for g in GENS for t in TIERS])), 2) for j in JUDGES}
mean_no = {j: round(float(np.mean([cells[(g, j, t, "noGT")] for g in GENS for t in TIERS])), 2) for j in JUDGES}
out["judge_means"] = {"GT": mean_gt, "noGT": mean_no,
                      "GT_lift": {j: round(mean_gt[j] - mean_no[j], 2) for j in JUDGES}}
hard_means = {c: {j: round(float(np.mean([cells[(g, j, "hard", c)] for g in GENS])), 1) for j in JUDGES} for c in ("GT", "noGT")}
out["hard_means_over_5_generators"] = hard_means
out["hard_noGT_spread_over_judges_pp"] = round(max(hard_means["noGT"].values()) - min(hard_means["noGT"].values()), 1)
# 생성기 간 hard noGT 범위(생성기 평균 기준) 대 판정자 간 범위
gm = [float(np.mean([cells[(g, j, "hard", "noGT")] for j in JUDGES])) for g in GENS]
out["hard_noGT_spread_over_generators_pp"] = round(max(gm) - min(gm), 1)


# ---------------------------------------------------------------- 11. 표 6 (판정자별 최선): 5개 생성기 평균인가 4개인가
T6 = {"noGT|easy": ("Gem", 92.1, "GPT5", 92.0), "noGT|medium": ("GPT5", 87.7, "Gem", 87.4), "noGT|hard": ("GPT5", 79.7, "Gem", 78.8),
      "GT|easy": ("QwQ32", 94.0, "OSS120", 93.0), "GT|medium": ("QwQ32", 90.0, "OSS120", 89.4), "GT|hard": ("QwQ32", 83.4, "OSS120", 83.2)}
t6 = {}
open4 = ["Sm3B", "Ll8B", "Qw32B", "Ll70B"]
for key in T6:
    c, t = key.split("|")
    m5 = {j: round(float(np.mean([cells[(g, j, t, c)] for g in GENS])), 1) for j in JUDGES}
    m4 = {j: round(float(np.mean([cells[(g, j, t, c)] for g in open4])), 1) for j in JUDGES}
    s5 = sorted(m5, key=lambda j: -m5[j]); s4 = sorted(m4, key=lambda j: -m4[j])
    t6[key] = {"paper": T6[key], "top2_mean5": [(s5[0], m5[s5[0]]), (s5[1], m5[s5[1]])], "top2_mean4_open_weight": [(s4[0], m4[s4[0]]), (s4[1], m4[s4[1]])]}
out["T6_best_judge"] = t6
out["T6_overall_QwQ"] = {"paper_GT_noGT": [89.1, 85.6],
    "mean5": [round(float(np.mean([cells[(g, "QwQ32", t, "GT")] for g in GENS for t in TIERS])), 1), round(float(np.mean([cells[(g, "QwQ32", t, "noGT")] for g in GENS for t in TIERS])), 1)],
    "mean4": [round(float(np.mean([cells[(g, "QwQ32", t, "GT")] for g in open4 for t in TIERS])), 1), round(float(np.mean([cells[(g, "QwQ32", t, "noGT")] for g in open4 for t in TIERS])), 1)]}

# 식 5b의 "12개 (g,d) 구성 평균"은 생성기 4개(GPT-5.4 제외) x 3난이도 = 12칸과 맞다. 실험 설계는 15칸.
lift4 = {j: round(float(np.mean([cells[(g, j, t, "GT")] - cells[(g, j, t, "noGT")] for g in open4 for t in TIERS])), 2) for j in JUDGES}
out["GT_lift_open4_12cells"] = {"lift": lift4, "paper": {"GPT5": -1.5, "Gem": -3.9}, "lift_15cells": out["judge_means"]["GT_lift"]}

# ---------------------------------------------------------------- 12. 회수율: (정렬도 - 바닥) / (100 - 바닥)
# 바닥은 항상 1.0 판정자. 판정자가 프로그램 점수의 결손(1-p)을 얼마나 되찾는가. 오탐(p=1인데 낮게 줌)은 이 값을 깎는다.
rec = {}
for c in ("GT", "noGT"):
    rec[c] = {}
    for ti, t in enumerate(TIERS):
        vals = {j: [] for j in JUDGES}
        for g in GENS:
            fl_ = T11[g][ti]
            for j in JUDGES:
                vals[j].append((cells[(g, j, t, c)] - fl_) / (100 - fl_))
        rec[c][t] = {j: round(100 * float(np.mean(v)), 1) for j, v in vals.items()}
        rec[c][t]["_all_judges_mean"] = round(100 * float(np.mean([x for v in vals.values() for x in v])), 1)
        rec[c][t]["_max_cell"] = round(100 * max(x for v in vals.values() for x in v), 1)
        rec[c][t]["_min_cell"] = round(100 * min(x for v in vals.values() for x in v), 1)
out["recovery_of_programmatic_shortfall_pct"] = rec

json.dump(out, open(ROOT / "analysis" / "recompute_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1)[:200000])
