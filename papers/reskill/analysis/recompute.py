"""RESKILL (arXiv:2609.15684, EMNLP 2026) 인쇄된 표 재계산.

입력은 논문 표 1, 2, 3에서 옮긴 상수뿐이다(문항별 결과·코드 비공개). 모델 호출, 에이전트 실행 없음.
실행: python3 -I recompute.py  -> recompute_results.json
"""
import json
import math
from pathlib import Path

from scipy.stats import binomtest

OUT = Path(__file__).resolve().parent / "recompute_results.json"
R = {}

# ---------------------------------------------------------------- 표 입력
# 표 1. ALFWorld: Overall, Pick, Look, Clean, Heat, Cool. 가족별 과제 수는 인쇄 비율에서 역산(T2)
AL_FAM = ["Pick", "Look", "Clean", "Heat", "Cool"]
AL = {  # model -> method -> (overall, pick, look, clean, heat, cool)
    "Qwen3-1.7B": {
        "No skills": (7.7, 9.0, 19.4, 5.2, 2.6, 4.3),
        "With skills": (16.8, 9.0, 35.5, 27.6, 12.8, 10.9),
        "Direct": (30.7, 22.0, 48.4, 46.6, 30.8, 17.4),
        "Hypothesis": (27.7, 18.0, 48.4, 48.3, 23.1, 13.0),
        "RESKILL": (33.2, 25.0, 58.1, 53.4, 23.1, 17.4)},
    "Qwen2.5-3B": {
        "No skills": (9.9, 9.0, 25.8, 6.9, 5.1, 8.7),
        "With skills": (22.6, 22.0, 45.2, 17.2, 17.9, 19.6),
        "Direct": (53.3, 50.0, 74.2, 67.2, 41.0, 39.1),
        "Hypothesis": (52.2, 47.0, 77.4, 51.7, 51.3, 47.8),
        "RESKILL": (54.7, 47.0, 77.4, 58.6, 59.0, 47.8)},
    "Qwen3-4B": {
        "No skills": (54.7, 73.0, 48.4, 37.9, 64.1, 32.6),
        "With skills": (80.7, 82.0, 93.5, 89.7, 61.5, 73.9),
        "Direct": (93.8, 96.0, 100.0, 96.6, 92.3, 82.6),
        "Hypothesis": (93.4, 98.0, 100.0, 94.8, 87.2, 82.6),
        "RESKILL": (95.6, 97.0, 100.0, 98.3, 92.3, 89.1)},
}
AL_N = 274
AL_FAM_N = [100, 31, 58, 39, 46]  # T2에서 역산·검증

TC = {  # TextCraft: Overall, D1, D2
    "Qwen3-1.7B": {
        "No skills": (26.3, 70.9, 5.6), "With skills": (21.1, 74.6, 5.2),
        "Direct": (28.5, 85.1, 13.9), "Hypothesis": (28.9, 86.6, 14.2), "RESKILL": (30.7, 91.8, 15.3)},
    "Qwen2.5-3B": {
        "No skills": (13.0, 29.9, 5.2), "With skills": (9.9, 29.9, 4.9),
        "Direct": (17.5, 50.7, 9.4), "Hypothesis": (22.8, 61.2, 14.2), "RESKILL": (29.4, 85.8, 15.6)},
    "Qwen3-4B": {
        "No skills": (42.4, 81.3, 24.3), "With skills": (47.4, 87.3, 28.8),
        "Direct": (48.1, 89.6, 28.8), "Hypothesis": (49.3, 91.0, 29.9), "RESKILL": (50.7, 92.5, 31.2)},
}
TC_D1, TC_D2 = 134, 288          # T2: D1·D2 과제 수(모든 모델 인쇄 비율과 정수 일치)
TC_N = {"Qwen3-1.7B": 778, "Qwen2.5-3B": 778, "Qwen3-4B": 422}   # 1.7B, 3B 풀은 인쇄 비율과 일치하는 가장 작은 N(778). 정확한 N은 논문에 없음
TC_N_ALT = [800, 848]            # 민감도

# 표 2, 3: 누적 성공률 R0..R7(ALFWorld), R0..R4(TextCraft)
T2 = {
    "Qwen3-1.7B": {"Direct": [16.8, 20.8, 25.2, 26.6, 28.8, 29.6, 30.3, 30.7],
                   "Hypothesis": [16.8, 21.2, 24.8, 25.5, 25.9, 26.6, 26.6, 27.7],
                   "RESKILL": [16.8, 21.5, 25.2, 27.4, 28.8, 30.7, 32.1, 33.2]},
    "Qwen2.5-3B": {"Direct": [22.6, 33.2, 41.2, 45.3, 47.8, 49.6, 52.2, 53.3],
                   "Hypothesis": [22.6, 29.9, 38.7, 42.3, 45.6, 48.2, 50.7, 52.2],
                   "RESKILL": [22.6, 33.2, 46.0, 50.0, 52.2, 52.9, 54.4, 54.7]},
    "Qwen3-4B": {"Direct": [80.7, 86.9, 90.9, 92.3, 93.4, 93.8, 93.8, 93.8],
                 "Hypothesis": [80.7, 87.2, 91.6, 92.7, 92.7, 93.4, 93.4, 93.4],
                 "RESKILL": [80.7, 88.7, 91.6, 93.1, 94.5, 95.6, 95.6, 95.6]},
}
T3 = {
    "Qwen3-1.7B": {"Direct": [21.1, 24.6, 26.1, 27.2, 28.5], "Hypothesis": [21.1, 24.4, 27.0, 27.6, 28.9],
                   "RESKILL": [21.1, 26.1, 27.8, 29.0, 30.7]},
    "Qwen2.5-3B": {"Direct": [9.9, 14.3, 15.6, 17.1, 17.5], "Hypothesis": [9.9, 14.0, 17.5, 21.3, 22.8],
                   "RESKILL": [9.9, 21.9, 25.7, 27.6, 29.4]},
    "Qwen3-4B": {"Direct": [47.4, 47.9, 48.1, 48.1, 48.1], "Hypothesis": [47.4, 47.4, 48.8, 49.1, 49.3],
                 "RESKILL": [47.4, 47.4, 48.3, 49.3, 50.7]},
}
# 표 1의 괄호 안 증분(With skills 대비)을 검산하려고 옮긴 값: ALFWorld Overall, TextCraft Overall
PAREN_AL = {"Qwen3-1.7B": {"Direct": 13.9, "Hypothesis": 10.9, "RESKILL": 16.4},
            "Qwen2.5-3B": {"Direct": 30.7, "Hypothesis": 29.6, "RESKILL": 32.1},
            "Qwen3-4B": {"Direct": 13.1, "Hypothesis": 12.7, "RESKILL": 14.9}}
PAREN_TC = {"Qwen3-1.7B": {"Direct": 7.4, "Hypothesis": 7.8, "RESKILL": 9.6},
            "Qwen2.5-3B": {"Direct": 7.6, "Hypothesis": 12.9, "RESKILL": 19.5},
            "Qwen3-4B": {"Direct": 0.7, "Hypothesis": 1.9, "RESKILL": 3.3}}

MODELS = list(AL)
CELLS = [("ALFWorld", m) for m in MODELS] + [("TextCraft", m) for m in MODELS]


def cnt(p, n):
    return round(p * n / 100)


def n_of(bench, model):
    return AL_N if bench == "ALFWorld" else TC_N[model]


def overall(bench, model, method):
    return (AL if bench == "ALFWorld" else TC)[model][method][0]


# ---------------------------------------------------------------- T1 표 내부 정합
t1 = {"alf_family_weighted_overall": [], "paren_alf": [], "paren_tc": [], "t2_t3_vs_t1": [],
      "monotone_violations": [], "tc4b_weighted": []}
for m in MODELS:
    for meth, v in AL[m].items():
        tot = sum(cnt(p, n) for p, n in zip(v[1:], AL_FAM_N))
        t1["alf_family_weighted_overall"].append(
            {"model": m, "method": meth, "printed": v[0], "from_families": round(100 * tot / AL_N, 1),
             "match": abs(round(100 * tot / AL_N, 1) - v[0]) < 0.051})
    for meth in ("Direct", "Hypothesis", "RESKILL"):
        t1["paren_alf"].append({"model": m, "method": meth, "printed": PAREN_AL[m][meth],
                                "recomputed": round(AL[m][meth][0] - AL[m]["With skills"][0], 1)})
        t1["paren_tc"].append({"model": m, "method": meth, "printed": PAREN_TC[m][meth],
                               "recomputed": round(TC[m][meth][0] - TC[m]["With skills"][0], 1)})
        t1["t2_t3_vs_t1"].append({"model": m, "method": meth,
                                  "alf_R7_eq_table1": T2[m][meth][-1] == AL[m][meth][0],
                                  "tc_R4_eq_table1": T3[m][meth][-1] == TC[m][meth][0],
                                  "alf_R0_eq_withskills": T2[m][meth][0] == AL[m]["With skills"][0],
                                  "tc_R0_eq_withskills": T3[m][meth][0] == TC[m]["With skills"][0]})
        for name, seq in (("ALFWorld", T2[m][meth]), ("TextCraft", T3[m][meth])):
            if any(b < a for a, b in zip(seq, seq[1:])):
                t1["monotone_violations"].append({"bench": name, "model": m, "method": meth})
# 4B TextCraft: 풀 = D1 134 + D2 288 = 422, Overall 가중 검산
for meth, (o, d1, d2) in TC["Qwen3-4B"].items():
    w = 100 * (cnt(d1, TC_D1) + cnt(d2, TC_D2)) / (TC_D1 + TC_D2)
    t1["tc4b_weighted"].append({"method": meth, "printed": o, "from_depths": round(w, 1)})
R["T1_internal_consistency"] = t1
R["T1_summary"] = {
    "alf_family_all_match": all(x["match"] for x in t1["alf_family_weighted_overall"]),
    "paren_alf_all_match": all(abs(x["printed"] - x["recomputed"]) < 0.051 for x in t1["paren_alf"]),
    "paren_tc_all_match": all(abs(x["printed"] - x["recomputed"]) < 0.051 for x in t1["paren_tc"]),
    "t2_t3_all_match": all(all(v for k, v in x.items() if k not in ("model", "method")) for x in t1["t2_t3_vs_t1"]),
    "monotone_violations": len(t1["monotone_violations"]),
    "tc4b_all_match": all(abs(x["printed"] - x["from_depths"]) < 0.051 for x in t1["tc4b_weighted"]),
}

# ---------------------------------------------------------------- T2 과제 수 역산
def n_consistent(vals, n):
    return all(abs(round(v * n / 100) * 100 / n - v) < 0.0501 for v in vals)


fam_vals = []
for i in range(5):
    fam_vals.append([AL[m][me][i + 1] for m in MODELS for me in AL[m]])
t2 = {"alfworld_family_n_candidates": [[n for n in range(5, 150) if n_consistent(fam_vals[i], n)] for i in range(5)],
      "alfworld_family_n_chosen": AL_FAM_N, "alfworld_sum": sum(AL_FAM_N)}
d1v = [TC[m][me][1] for m in MODELS for me in TC[m]]
d2v = [TC[m][me][2] for m in MODELS for me in TC[m]]
t2["textcraft_d1_n_candidates"] = [n for n in range(5, 400) if n_consistent(d1v, n)][:6]
t2["textcraft_d2_n_candidates"] = [n for n in range(5, 500) if n_consistent(d2v, n)][:6]
ov = {m: [TC[m][me][0] for me in TC[m]] + [x for me in T3[m] for x in T3[m][me]] for m in MODELS}
t2["textcraft_4B_pool_candidates"] = [n for n in range(50, 1200) if n_consistent(ov["Qwen3-4B"], n)][:8]
common = [n for n in range(422, 1200) if n_consistent(ov["Qwen3-1.7B"], n) and n_consistent(ov["Qwen2.5-3B"], n)]
t2["textcraft_full_pool_candidates_common_1p7B_3B"] = common[:8]
R["T2_task_counts"] = t2

# ---------------------------------------------------------------- T3 헤드라인 평균
d_dir, d_hyp, d_hd = {}, {}, {}
for b, m in CELLS:
    r = overall(b, m, "RESKILL")
    d_dir[f"{b}/{m}"] = round(r - overall(b, m, "Direct"), 1)
    d_hyp[f"{b}/{m}"] = round(r - overall(b, m, "Hypothesis"), 1)
    d_hd[f"{b}/{m}"] = round(overall(b, m, "Hypothesis") - overall(b, m, "Direct"), 1)


def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs); n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


t3 = {"delta_vs_direct": d_dir, "delta_vs_hypothesis": d_hyp, "hyp_minus_direct": d_hd,
      "mean_vs_direct": round(mean(d_dir.values()), 2), "mean_vs_hypothesis": round(mean(d_hyp.values()), 2),
      "median_vs_direct": median(list(d_dir.values())), "median_vs_hypothesis": median(list(d_hyp.values())),
      "mean_hyp_minus_direct": round(mean(d_hd.values()), 2)}
big = "TextCraft/Qwen2.5-3B"
t3["share_of_sum_vs_direct_from_big_cell"] = round(d_dir[big] / sum(d_dir.values()), 3)
t3["share_of_sum_vs_hyp_from_big_cell"] = round(d_hyp[big] / sum(d_hyp.values()), 3)
t3["mean_vs_direct_without_big_cell"] = round(mean([v for k, v in d_dir.items() if k != big]), 2)
t3["mean_vs_hyp_without_big_cell"] = round(mean([v for k, v in d_hyp.items() if k != big]), 2)
t3["hyp_minus_direct_sign"] = {"ALFWorld_negative": sum(1 for k, v in d_hd.items() if k.startswith("ALF") and v < 0),
                               "TextCraft_positive": sum(1 for k, v in d_hd.items() if k.startswith("Text") and v > 0)}
t3["all_six_positive_vs_both"] = all(v > 0 for v in d_dir.values()) and all(v > 0 for v in d_hyp.values())
t3["sign_test_two_sided_p_6of6"] = 2 * 0.5 ** 6
R["T3_headline"] = t3

# ---------------------------------------------------------------- T4 짝지은 McNemar 범위(불일치 쌍 수 역산 불가라 범위)
def mc_p(b, c):
    n = b + c
    return 1.0 if n == 0 else binomtest(min(b, c), n, 0.5).pvalue


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [None] * len(ps); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = run
    return adj


def paired_cell(n, k0, k_new, k_base):
    """RESKILL(k_new) 대 기준(k_base). 같은 첫 시도(k0 성공) 위에서 실패 풀 n-k0만 갈린다.
    b = RESKILL만 성공, c = 기준만 성공, b-c = k_new-k_base. 불일치 m = b+c."""
    d = k_new - k_base
    pool = n - k0
    rec_base, rec_new = k_base - k0, k_new - k0
    c_max = max(0, min(rec_base, pool - rec_new))
    out = {"n": n, "pool": pool, "d": d, "rec_base": rec_base, "rec_new": rec_new, "c_max": c_max}
    sc = {}
    sc["min_discordant"] = (abs(d), 0)  # (b, c) 방향은 d>0 가정
    for s in (0.10, 0.20):
        c = max(0, min(c_max, round((s * pool - abs(d)) / 2)))
        sc[f"discordant_{int(s*100)}pct_of_pool"] = (c + abs(d), c)
    sc["max_discordant"] = (c_max + abs(d), c_max)
    out["scenarios"] = {k: {"b": b, "c": c, "p": mc_p(b, c)} for k, (b, c) in sc.items()}
    return out


t4 = {"cells": {}, "holm": {}}
for vs in ("Direct", "Hypothesis"):
    keys, ps_by_scn = [], {}
    for b, m in CELLS:
        n = n_of(b, m)
        k0 = cnt(overall(b, m, "With skills"), n)
        kn, kb = cnt(overall(b, m, "RESKILL"), n), cnt(overall(b, m, vs), n)
        res = paired_cell(n, k0, kn, kb)
        t4["cells"][f"{b}/{m}/vs_{vs}"] = res
        keys.append(f"{b}/{m}/vs_{vs}")
    for scn in ("min_discordant", "discordant_10pct_of_pool", "discordant_20pct_of_pool", "max_discordant"):
        ps = [t4["cells"][k]["scenarios"][scn]["p"] for k in keys]
        adj = holm(ps)
        t4["holm"][f"vs_{vs}/{scn}"] = {"raw": [round(p, 4) for p in ps], "holm": [round(a, 4) for a in adj],
                                         "n_sig_holm_0.05": sum(a < 0.05 for a in adj)}
# 12개 비교 전체에 Holm
allkeys = list(t4["cells"].keys())
for scn in ("min_discordant", "discordant_10pct_of_pool", "discordant_20pct_of_pool", "max_discordant"):
    ps = [t4["cells"][k]["scenarios"][scn]["p"] for k in allkeys]
    adj = holm(ps)
    t4["holm"][f"all12/{scn}"] = {"keys": allkeys, "raw": [round(p, 4) for p in ps], "holm": [round(a, 4) for a in adj],
                                  "n_sig_holm_0.05": sum(a < 0.05 for a in adj)}
# TextCraft 1.7B/3B의 N 민감도
t4["tc_N_sensitivity"] = {}
for n in [778] + TC_N_ALT:
    for m in ("Qwen3-1.7B", "Qwen2.5-3B"):
        for vs in ("Direct", "Hypothesis"):
            k0 = cnt(TC[m]["With skills"][0], n)
            res = paired_cell(n, k0, cnt(TC[m]["RESKILL"][0], n), cnt(TC[m][vs][0], n))
            t4["tc_N_sensitivity"][f"N{n}/{m}/vs_{vs}"] = {"d": res["d"], "p_min": res["scenarios"]["min_discordant"]["p"],
                                                            "p_20pct": res["scenarios"]["discordant_20pct_of_pool"]["p"]}
R["T4_paired_bounds"] = t4

# ---------------------------------------------------------------- T5 ALFWorld 가족별 승패와 최소 p
t5 = {"cells": [], "summary": {}}
wins = {"Direct": [0, 0, 0], "Hypothesis": [0, 0, 0]}  # RESKILL 우세, 동률, 열세
for m in MODELS:
    k0 = [cnt(p, n) for p, n in zip(AL[m]["With skills"][1:], AL_FAM_N)]
    for vs in ("Direct", "Hypothesis"):
        for i, fam in enumerate(AL_FAM):
            n = AL_FAM_N[i]
            kn, kb = cnt(AL[m]["RESKILL"][i + 1], n), cnt(AL[m][vs][i + 1], n)
            d = kn - kb
            wins[vs][0 if d > 0 else (1 if d == 0 else 2)] += 1
            pmin = mc_p(abs(d), 0) if d else 1.0
            t5["cells"].append({"model": m, "vs": vs, "family": fam, "n": n, "k_reskill": kn, "k_base": kb, "d": d,
                                "p_min_discordance": round(pmin, 4)})
t5["summary"] = {vs: {"reskill_better": w[0], "tie": w[1], "reskill_worse": w[2]} for vs, w in wins.items()}
t5["summary"]["cells_with_best_case_p_below_0.05"] = sum(1 for c in t5["cells"] if c["p_min_discordance"] < 0.05)
t5["summary"]["n_cells"] = len(t5["cells"])
R["T5_family_cells"] = t5

# ---------------------------------------------------------------- T6 예산 곡선의 격차(RESKILL - 기준)
t6 = {}
for bench, tab in (("ALFWorld", T2), ("TextCraft", T3)):
    for m in MODELS:
        for vs in ("Direct", "Hypothesis"):
            gap = [round(a - b, 1) for a, b in zip(tab[m]["RESKILL"], tab[m][vs])]
            t6[f"{bench}/{m}/vs_{vs}"] = {"gap_by_round": gap, "peak_round": int(max(range(len(gap)), key=lambda i: gap[i])),
                                          "peak": max(gap), "final": gap[-1], "mean_R1_to_final": round(mean(gap[1:]), 2)}
t6_summary = {"gap_shrinks_after_peak": [k for k, v in t6.items() if v["peak"] - v["final"] >= 1.0]}
R["T6_budget_gap"] = {"cells": t6, "summary": t6_summary}

# ---------------------------------------------------------------- T7 Wilson 95% 구간(단일 실행의 비짝 구간)
def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


R["T7_wilson_final"] = {f"{b}/{m}/{me}": {"p": overall(b, m, me), "n": n_of(b, m),
                                           "ci95": wilson(cnt(overall(b, m, me), n_of(b, m)), n_of(b, m))}
                        for b, m in CELLS for me in ("Direct", "Hypothesis", "RESKILL")}

# ---------------------------------------------------------------- T8 최소 검출 차이: 실패 풀 크기와 불일치율로
t8 = {}
for b, m in CELLS:
    n = n_of(b, m); k0 = cnt(overall(b, m, "With skills"), n); pool = n - k0
    row = {"pool": pool}
    for s in (0.10, 0.20, 0.30):
        mm = round(s * pool)
        # 불일치 mm쌍 중 한쪽이 b, 다른 쪽이 c. 유의(p<0.05)가 되는 최소 b-c
        best = None
        for dd in range(0, mm + 1):
            if (mm + dd) % 2: continue
            bb, cc = (mm + dd) // 2, (mm - dd) // 2
            if mc_p(bb, cc) < 0.05:
                best = dd; break
        row[f"min_sig_diff_count_at_{int(s*100)}pct"] = best
        row[f"min_sig_diff_pp_at_{int(s*100)}pct"] = None if best is None else round(100 * best / n, 1)
    t8[f"{b}/{m}"] = row
R["T8_min_detectable"] = t8

# ---------------------------------------------------------------- T9 §3.6 가중치 갱신식 산술 점검
def update(b_prev, recurring, new_ids, covered):
    """b_prev: dict id->weight(합 1). recurring: 유지되는 id들. new_ids: 새 가설. covered: 선택 패치가 덮는 id 집합."""
    m_t = sum(b_prev[h] for h in covered if h in b_prev)
    w = {h: b_prev[h] for h in recurring}
    for h in new_ids:
        w[h] = m_t / len(new_ids)
    z = sum(w.values())
    if z == 0:
        return {h: 1 / len(w) for h in w}, m_t
    return {h: v / z for h, v in w.items()}, m_t


b0 = {"h1": 0.5, "h2": 0.5}
a1, m1 = update(b0, ["h1", "h2"], ["h3"], {"h1"})
a2, m2 = update(b0, ["h1", "h2"], [], {"h1"})
a3, m3 = update(b0, ["h2"], ["h3", "h4"], {"h1", "h2"})
R["T9_update_rule_toy"] = {
    "case_failed_patch_covers_h1_new_h3": {"m_t": m1, "next": a1,
        "note": "덮은 h1은 감점 없이 유지되고 새 h3이 m_t만큼 받는다. 정규화만 해서 h1 비중이 0.5에서 0.333으로 내려갈 뿐"},
    "case_no_new_hypothesis": {"m_t": m2, "next": a2, "note": "새 가설이 없으면 갱신식은 가중치를 그대로 둔다(상태 유지)"},
    "case_patch_covers_all_h1_h2_h1_dropped_by_llm": {"m_t": m3, "next": a3,
        "note": "h1이 사후 귀인에서 빠지면 h2(0.5)와 새 h3, h4(각 0.5)가 정규화되어 1/3씩 가진다. 어느 가설이 남는지는 LLM의 사후 귀인이 정한다"}}

# ---------------------------------------------------------------- T10 실패 풀 회복률(첫 시도 실패 중 회복한 비율)과 Reflexion 로그의 같은 지표
t10 = {"reskill_alfworld": {}, "reskill_textcraft": {},
       "reflexion_alfworld_134env_from_reflexion_analysis": {}}
for bench, tab in (("reskill_alfworld", T2), ("reskill_textcraft", T3)):
    for m in MODELS:
        for me in ("Direct", "Hypothesis", "RESKILL"):
            seq = tab[m][me]
            t10[bench][f"{m}/{me}"] = [round(100 * (x - seq[0]) / (100 - seq[0]), 1) for x in seq[1:]]
# reflexion/analysis/03: 시행 0에서 실패한 50개 환경 중 시행별 신규 해결(Reflexion 로그)
refl_new = [19, 8, 2, 4, 1, 5, 3, 2, 1, 1, 0, 1, 2, 1]
cum, tot = [], 0
for x in refl_new:
    tot += x; cum.append(round(100 * tot / 50, 1))
t10["reflexion_alfworld_134env_from_reflexion_analysis"] = {"pool": 50, "cum_recovered_pct_by_trial_1_to_14": cum}
R["T10_recovery_fraction"] = t10

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("wrote", OUT)
