"""Fu 외 MIRAGE(EACL 2026): 안내 충실도 수준 간 차이와 모델 간 차이가 표본 오차 위인지 인쇄된 표로 재검정.
모델 호출 없음. 입력은 table_data.py의 전사값.

World(표 6, 8): 셀 = 10시드 x 10과제, 인쇄된 값은 시드 간 SE. 두 셀의 차이는 Welch t(df는 Satterthwaite, 시드 10개씩)로 본다.
  시드가 팔 사이에서 공유되는지 논문에 없으므로 비짝(rho=0)이 기본이고 rho=0.5 민감도를 함께 둔다(공유 시 비짝은 보수적).
  가족 F1: 불완전·틀림·어긋남·모호 안내 대 같은 형식의 맞는 안내. 가족 F2: 모든 안내 대 안내 없음(상수 정책 '항상 무시' 바닥).
Web(표 9): 과제 수 105/140/112/96으로 복원한 k/n에서 Wilson, 비짝 Fisher, 짝 최선 경우 McNemar 하한(p >= 2^(1-d)). Holm.
표 4(IA 대 NA): 모델·표본 수가 본문에 없어 n=100 가정 하의 민감도만.
결과: stats_results.json
"""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy import stats as sst
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from table_data import *  # noqa: E402

def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    out = [None] * len(ps); run = 0.0; m = len(ps)
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (m - r) * ps[i])); out[i] = run
    return out

def welch(a, b, rho=0.0):
    (pa, sa), (pb, sb) = a, b
    d = pa - pb
    v = sa * sa + sb * sb - 2 * rho * sa * sb
    if v <= 1e-12:
        return d, (0.0 if abs(d) > 1e-9 else 1.0)
    t = d / math.sqrt(v)
    df = max(1.0, v * v / ((sa**4 + sb**4) / 9 if (sa**4 + sb**4) > 0 else 1))
    return d, float(2 * sst.t.sf(abs(t), df))

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

out = {}
ROW = {(r[0], r[1]): r for r in T6}
FMT = {"wrong tiles": "tile-based", "wrong turns": "turn-based"}

def matched_perfect(env, g):
    if env == "Nav":
        return ("Nav", FMT[g])
    if env in ("Nav-Season", "Nav-Block", "Nav-Dynamic"):
        return ("Nav", g)
    if env.startswith("Cook"):
        return ("Cook", "full info")
    return ("Rogue", "action-oriented")

def none_row(env):
    return ("Nav", "None") if env.startswith("Nav") else (("Rogue", "None") if env.startswith("Rogue") else None)

# F1
f1 = []
for (env, g), r in ROW.items():
    if r[2] in ("P", "NA"):
        continue
    mp = ROW[matched_perfect(env, g)]
    for j, m in enumerate(MODELS):
        d, p = welch(r[3][j], mp[3][j])
        _, p5 = welch(r[3][j], mp[3][j], rho=0.5)
        f1.append({"env": env, "guidance": g, "G": r[2], "model": m, "imperfect": r[3][j][0], "perfect_matched": mp[3][j][0],
                   "perfect_row": f"{mp[0]}/{mp[1]}", "diff": round(d, 1), "p": p, "p_rho0.5": p5})
adj = holm([x["p"] for x in f1]); adj5 = holm([x["p_rho0.5"] for x in f1])
for x, a, a5 in zip(f1, adj, adj5):
    x["p_holm"] = a; x["p_holm_rho0.5"] = a5
out["F1_n"] = len(f1)
out["F1_sig_drop_holm"] = sum(1 for x in f1 if x["p_holm"] < 0.05 and x["diff"] < 0)
out["F1_sig_rise_holm"] = sum(1 for x in f1 if x["p_holm"] < 0.05 and x["diff"] > 0)
out["F1_sig_drop_holm_rho0.5"] = sum(1 for x in f1 if x["p_holm_rho0.5"] < 0.05 and x["diff"] < 0)
out["F1_sig_rise_holm_rho0.5"] = sum(1 for x in f1 if x["p_holm_rho0.5"] < 0.05 and x["diff"] > 0)
out["F1_nonsig"] = sum(1 for x in f1 if x["p_holm"] >= 0.05)
by = {}
for x in f1:
    k = x["G"]; by.setdefault(k, {"n": 0, "sig_drop": 0, "sig_rise": 0, "ns": 0, "mean_diff": []})
    by[k]["n"] += 1; by[k]["mean_diff"].append(x["diff"])
    if x["p_holm"] < 0.05: by[k]["sig_drop" if x["diff"] < 0 else "sig_rise"] += 1
    else: by[k]["ns"] += 1
for k in by: by[k]["mean_diff"] = round(sum(by[k]["mean_diff"]) / len(by[k]["mean_diff"]), 1)
out["F1_by_G"] = by
fam = {}
for x in f1:
    k = (x["env"].split("-")[0], x["G"])
    fam.setdefault(k, {"n": 0, "sig_drop": 0, "diffs": []})
    fam[k]["n"] += 1; fam[k]["diffs"].append(x["diff"]); fam[k]["sig_drop"] += (x["p_holm"] < 0.05 and x["diff"] < 0)
out["F1_by_family_G"] = {f"{k[0]}/{k[1]}": {"n": v["n"], "sig_drop": v["sig_drop"], "mean_diff": round(sum(v["diffs"]) / len(v["diffs"]), 1)} for k, v in sorted(fam.items())}
out["F1_cells"] = f1
# 유의 상승 셀 목록
out["F1_rise_cells"] = [(x["env"], x["guidance"], x["model"], x["imperfect"], x["perfect_matched"], round(x["p_holm"], 4)) for x in f1 if x["p_holm"] < 0.05 and x["diff"] > 0]

# F2: 안내 대 없음(Nav, Rogue만; Cook은 없음 팔 없음)
f2 = []
for (env, g), r in ROW.items():
    nr = none_row(env)
    if r[2] == "NA" or nr is None:
        continue
    nrow = ROW[nr]
    for j, m in enumerate(MODELS):
        d, p = welch(r[3][j], nrow[3][j])
        f2.append({"env": env, "guidance": g, "G": r[2], "model": m, "guided": r[3][j][0], "none": nrow[3][j][0], "diff": round(d, 1), "p": p})
adj = holm([x["p"] for x in f2])
for x, a in zip(f2, adj): x["p_holm"] = a
out["F2_n"] = len(f2)
out["F2_sig_better"] = sum(1 for x in f2 if x["p_holm"] < 0.05 and x["diff"] > 0)
out["F2_sig_worse"] = sum(1 for x in f2 if x["p_holm"] < 0.05 and x["diff"] < 0)
out["F2_nominal_worse_p05"] = [(x["env"], x["guidance"], x["model"], x["guided"], x["none"], round(x["p"], 3), round(x["p_holm"], 3)) for x in f2 if x["p"] < 0.05 and x["diff"] < 0]
out["F2_point_worse_than_none"] = [(x["env"], x["guidance"], x["G"], x["model"], x["guided"], x["none"]) for x in f2 if x["diff"] < 0]
out["F2_point_worse_count"] = len(out["F2_point_worse_than_none"])
byG = {}
for x in f2:
    k = x["G"]; byG.setdefault(k, {"n": 0, "point_worse": 0, "sig_better": 0, "ns": 0, "mean_diff": []})
    byG[k]["n"] += 1; byG[k]["mean_diff"].append(x["diff"]); byG[k]["point_worse"] += (x["diff"] < 0)
    if x["p_holm"] < 0.05 and x["diff"] > 0: byG[k]["sig_better"] += 1
    elif x["p_holm"] >= 0.05: byG[k]["ns"] += 1
for k in byG: byG[k]["mean_diff"] = round(sum(byG[k]["mean_diff"]) / len(byG[k]["mean_diff"]), 1)
out["F2_by_G"] = byG
out["F2_cells"] = f2

# 맞는 안내가 없음보다 낮은 행(본문 "perfect boosts all models and domains")
out["F2_perfect_point_worse"] = [(x["env"], x["guidance"], x["model"], x["guided"], x["none"], round(x["p"], 3)) for x in f2 if x["G"] == "P" and x["diff"] <= 0]

# 형식 맞춤 Nav 비교 vs 표 2 집계
fm = []
for j, m in enumerate(MODELS):
    tile_p, turn_p, obs_p = [ROW[("Nav", f)][3][j][0] for f in ("tile-based", "turn-based", "obs-based")]
    wt, wu = ROW[("Nav", "wrong tiles")][3][j][0], ROW[("Nav", "wrong turns")][3][j][0]
    agg_perfect = (tile_p + turn_p + obs_p) / 3; agg_incorrect = (wt + wu) / 2
    _, pt = welch(ROW[("Nav", "wrong tiles")][3][j], ROW[("Nav", "tile-based")][3][j])
    _, pu = welch(ROW[("Nav", "wrong turns")][3][j], ROW[("Nav", "turn-based")][3][j])
    fm.append({"model": m, "agg_incorrect_minus_perfect": round(agg_incorrect - agg_perfect, 1), "tiles_matched_diff": round(wt - tile_p, 1), "turns_matched_diff": round(wu - turn_p, 1),
               "p_tiles": pt, "p_turns": pu, "perfect_formats": [tile_p, turn_p, obs_p], "none": ROW[("Nav", "None")][3][j][0]})
ph = holm([x[k] for x in fm for k in ("p_tiles", "p_turns")])
for i, x in enumerate(fm): x["p_tiles_holm"] = ph[2 * i]; x["p_turns_holm"] = ph[2 * i + 1]
out["format_matched_nav"] = fm
# 형식 간(맞는 안내끼리) 차이: tile 대 turn
fd = []
for j, m in enumerate(MODELS):
    d, p = welch(ROW[("Nav", "tile-based")][3][j], ROW[("Nav", "turn-based")][3][j])
    fd.append({"model": m, "tile_minus_turn": round(d, 1), "p": p})
out["perfect_format_gap_tile_minus_turn"] = fd

# Reflexion 대 ReAct 이득은 시도 횟수 차이(표 8)
out["reflexion_note"] = "온도 0, 첫 시도=ReAct, Reflexion 28행 모두 >= ReAct(recount_tables_results.json B). 이득은 최대 3회 시도의 효과."

# 모델 간(맞는 안내, Nav tile 형식) 순위: GPT-4.1-mini 대 GPT-4o-mini 등
mm = []
for (env, g), r in ROW.items():
    if r[2] != "P": continue
    for a in range(5):
        for b in range(a + 1, 5):
            d, p = welch(r[3][a], r[3][b]); mm.append({"row": f"{env}/{g}", "a": MODELS[a], "b": MODELS[b], "diff": round(d, 1), "p": p})
ph = holm([x["p"] for x in mm])
for x, a in zip(mm, ph): x["p_holm"] = a
out["model_pairs_on_perfect_guidance"] = {"n": len(mm), "sig_holm": sum(1 for x in mm if x["p_holm"] < 0.05), "pairs": mm}

# 표 6 단일 안내 하나(wrong turns 대 None 등)에서 모델 간 순위 변화: GPT-4o-mini vs Qwen3-235B on incorrect rows
# Web
NOM = {"Reddit": 105, "Shopping": 140, "CMS": 112, "GitLab": 96}
web = []
for dom, cells in T9.items():
    n = NOM[dom]
    ks = [round(p * n / 100) for p, se in cells]
    for arm, k, (p, se) in zip(WEB_ARMS, ks, cells):
        lo, hi = wilson(k, n)
        web.append({"domain": dom, "arm": arm, "type": WEB_ARM_TYPE[arm], "n": n, "k": k, "p_printed": p, "p_from_k": round(100 * k / n, 2), "wilson_lo": round(lo, 1), "wilson_hi": round(hi, 1)})
def fisher_p(k1, n1, k2, n2):
    return float(sst.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])
rows_vs_perf, rows_vs_none = [], []
for dom in T9:
    cells = {c["arm"]: c for c in web if c["domain"] == dom}
    for arm in WEB_ARMS:
        if arm in ("Perfect", "None"): continue
        c = cells[arm]
        for ref, store in (("Perfect", rows_vs_perf), ("None", rows_vs_none)):
            r_ = cells[ref]; d = c["k"] - r_["k"]
            store.append({"domain": dom, "arm": arm, "ref": ref, "k": c["k"], "k_ref": r_["k"], "n": c["n"], "diff_pp": round(100 * (c["k"] - r_["k"]) / c["n"], 1),
                          "p_fisher": fisher_p(c["k"], c["n"], r_["k"], r_["n"]), "p_best_paired": min(1.0, 2.0 ** (1 - abs(d))) if d != 0 else 1.0})
for store in (rows_vs_perf, rows_vs_none):
    for x, a in zip(store, holm([x["p_fisher"] for x in store])): x["p_holm"] = a
    for x, a in zip(store, holm([x["p_best_paired"] for x in store])): x["p_holm_best_paired"] = a
out["web_cells"] = web
out["web_vs_perfect"] = rows_vs_perf
out["web_vs_none"] = rows_vs_none
out["web_vs_perfect_sig_holm"] = sum(1 for x in rows_vs_perf if x["p_holm"] < 0.05)
out["web_vs_perfect_n"] = len(rows_vs_perf)
out["web_vs_none_sig_better_holm"] = sum(1 for x in rows_vs_none if x["p_holm"] < 0.05 and x["diff_pp"] > 0)
out["web_vs_none_sig_worse_holm"] = sum(1 for x in rows_vs_none if x["p_holm"] < 0.05 and x["diff_pp"] < 0)
out["web_vs_none_n"] = len(rows_vs_none)
out["web_vs_none_nonsig"] = [(x["domain"], x["arm"], x["diff_pp"], round(x["p_holm"], 3), round(x["p_holm_best_paired"], 3)) for x in rows_vs_none if x["p_holm"] >= 0.05]
out["web_vs_none_best_paired_sig"] = sum(1 for x in rows_vs_none if x["p_holm_best_paired"] < 0.05 and x["diff_pp"] > 0)
# 모호(Narrative)가 가장 나쁜가: 도메인별 최소 팔
out["web_worst_imperfect_arm_by_domain"] = {dom: min([c for c in web if c["domain"] == dom and c["arm"] not in ("Perfect", "None")], key=lambda c: c["p_from_k"])["arm"] for dom in T9}
# 팔 간 차이: UI Change(틀림) vs 나머지 불완전 팔, Holm
arm_pairs = []
for dom in T9:
    cells = {c["arm"]: c for c in web if c["domain"] == dom}
    imp = [a for a in WEB_ARMS if a not in ("Perfect", "None")]
    for i in range(len(imp)):
        for j in range(i + 1, len(imp)):
            a, b = cells[imp[i]], cells[imp[j]]
            arm_pairs.append({"domain": dom, "a": imp[i], "b": imp[j], "diff_pp": round(100 * (a["k"] - b["k"]) / a["n"], 1), "p": fisher_p(a["k"], a["n"], b["k"], b["n"])})
for x, a in zip(arm_pairs, holm([x["p"] for x in arm_pairs])): x["p_holm"] = a
out["web_arm_pairs"] = {"n": len(arm_pairs), "sig_holm": [(x["domain"], x["a"], x["b"], x["diff_pp"], round(x["p_holm"], 4)) for x in arm_pairs if x["p_holm"] < 0.05]}
# 합계(풀링) Perfect 대 각 팔
tot_n = sum(NOM.values())
pool = {}
for arm in WEB_ARMS:
    k = sum(c["k"] for c in web if c["arm"] == arm); lo, hi = wilson(k, tot_n)
    pool[arm] = {"k": k, "n": tot_n, "p": round(100 * k / tot_n, 1), "wilson": [round(lo, 1), round(hi, 1)]}
out["web_pooled"] = pool
# 주장 "Reddit narrative -51.44%"
out["web_reddit_narrative_drop_pp"] = round(T9["Reddit"][0][0] - T9["Reddit"][2][0], 2)

# 표 4 IA 대 NA (n=100 가정)
t4 = []
for c, a, b in zip(T4_COLS, T4["NA"], T4["IA"]):
    t4.append({"col": c, "NA": a, "IA": b, "diff": b - a, "p_fisher_n100": fisher_p(b, 100, a, 100)})
for x, a in zip(t4, holm([x["p_fisher_n100"] for x in t4])): x["p_holm"] = a
out["table4_assumed_n100"] = t4
# 표 4 값이 표 6의 어느 열과 맞는가
cands = []
for c_i, name in enumerate(T4_COLS):
    pass
out["table4_wrong_tiles_NA22_in_table6"] = [round(ROW[("Nav", "wrong tiles")][3][j][0]) for j in range(5)]

# 인간 열(표 2)
hum = {}
for key, v in T2.items():
    pass
pairs = [("Nav", "Incorrect"), ("Nav", "Misaligned"), ("Nav", "None"), ("Cook", "Incomplete"), ("Cook", "Misaligned"), ("Cook", "Underspecified"),
         ("Game", "Incomplete"), ("Game", "Incorrect"), ("Game", "Misaligned"), ("Game", "Underspecified"), ("Game", "None")]
out["human_vs_perfect_pp"] = {f"{e} {g}": T2[(e, g)][0] - T2[(e, "Perfect")][0] for e, g in pairs}

# 상수 정책 바닥 요약: 모델별 안내 없음 값과 틀린 안내 값
fl = []
for j, m in enumerate(MODELS):
    fl.append({"model": m, "nav_none": ROW[("Nav", "None")][3][j][0], "nav_wrong_tiles": ROW[("Nav", "wrong tiles")][3][j][0], "nav_wrong_turns": ROW[("Nav", "wrong turns")][3][j][0],
               "rogue_none": ROW[("Rogue", "None")][3][j][0], "rogue_incorrect_recipe": ROW[("Rogue", "incorrect recipe")][3][j][0]})
out["incorrect_vs_none_table"] = fl

(HERE / "stats_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

print("F1 n", out["F1_n"], "sig drop", out["F1_sig_drop_holm"], "sig rise", out["F1_sig_rise_holm"], "ns", out["F1_nonsig"], "| rho0.5 drop", out["F1_sig_drop_holm_rho0.5"], "rise", out["F1_sig_rise_holm_rho0.5"])
for k, v in by.items(): print("  F1", k, {a: b for a, b in v.items()})
print("  F1 rise cells", out["F1_rise_cells"])
print("  F1 by family", out["F1_by_family_G"])
print("F2 n", out["F2_n"], "sig better", out["F2_sig_better"], "sig worse", out["F2_sig_worse"], "point worse", out["F2_point_worse_count"])
for k, v in byG.items(): print("  F2", k, v)
print("  F2 nominal worse p<.05", out["F2_nominal_worse_p05"])
print("  F2 point worse:", out["F2_point_worse_than_none"])
print("  F2 perfect <= none", out["F2_perfect_point_worse"])
for x in fm: print("fm", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
print("tile-turn gap", [(x["model"], x["tile_minus_turn"], round(x["p"], 4)) for x in fd])
print("model pairs on perfect", out["model_pairs_on_perfect_guidance"]["n"], out["model_pairs_on_perfect_guidance"]["sig_holm"])
print("web pooled", pool)
print("web vs perfect sig", out["web_vs_perfect_sig_holm"], "/", out["web_vs_perfect_n"])
print("web vs none better", out["web_vs_none_sig_better_holm"], "worse", out["web_vs_none_sig_worse_holm"], "/", out["web_vs_none_n"], "nonsig", out["web_vs_none_nonsig"], "best-paired sig", out["web_vs_none_best_paired_sig"])
print("web worst arm", out["web_worst_imperfect_arm_by_domain"]); print("web arm pairs sig", out["web_arm_pairs"])
for x in t4: print("t4", x["col"], x["NA"], x["IA"], round(x["p_fisher_n100"], 3), round(x["p_holm"], 3))
print("human vs perfect", out["human_vs_perfect_pp"])
