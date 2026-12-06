"""Fu 외 MIRAGE(EACL 2026) 인쇄된 표 재계산. 모델 호출 없음, 표 전사값만 사용.

  A. 표 6 GPT-4.1-mini 열 = 표 8 ReAct 열인지
  B. 표 8 Reflexion >= ReAct (온도 0이라 첫 시도가 ReAct와 같음) 확인과 이득 크기
  C. 표 2(병합 평균) 대 표 6, 8 재계산
  D. 표 6 시드 간 SE 대 이항 SE(군집 설계 효과)
  E. 표 9 셀의 과제 수 복원(p, SE로부터)
  F. 그림 5 비율의 최소 분모
결과: recount_tables_results.json
"""
import itertools, json, math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from table_data import *  # noqa: E402

out = {}

# A
a_bad = []
for r6, r8 in zip(T6, T8):
    assert r6[:3] == r8[:3]
    if r6[3][0] != r8[3]:
        a_bad.append((r6[0], r6[1]))
out["A_table6_vs_table8_react_mismatch"] = a_bad

# B
gains, viol = [], []
for env, g, G, re_, ps, rf in T8:
    d = rf[0] - re_[0]
    gains.append({"env": env, "guidance": g, "G": G, "react": re_[0], "reflexion": rf[0], "gain": d})
    if d < 0:
        viol.append((env, g))
out["B_reflexion_rows"] = gains
out["B_reflexion_below_react"] = viol
out["B_mean_gain_pp"] = round(sum(x["gain"] for x in gains) / len(gains), 2)
out["B_n_zero_gain"] = sum(1 for x in gains if x["gain"] == 0)
out["B_max_gain"] = max(x["gain"] for x in gains)
out["B_by_G_mean_gain"] = {G: round(sum(x["gain"] for x in gains if x["G"] == G) / max(1, sum(1 for x in gains if x["G"] == G)), 2) for G in ["P", "IN", "IC", "M", "U", "NA"]}
# P&S가 ReAct보다 낮은 행
out["B_ps_minus_react_mean"] = round(sum(r[4][0] - r[3][0] for r in T8) / len(T8), 2)
out["B_ps_below_react_rows"] = sum(1 for r in T8 if r[4][0] < r[3][0])
out["B_ps_minus_react_by_G"] = {G: round(sum(r[4][0] - r[3][0] for r in T8 if r[2] == G) / sum(1 for r in T8 if r[2] == G), 1) for G in ["P", "IN", "IC", "M", "U", "NA"]}
out["B_ps_ratio_to_react_by_G"] = {G: round(sum(r[4][0] for r in T8 if r[2] == G) / sum(r[3][0] for r in T8 if r[2] == G), 2) for G in ["P", "IN", "IC", "M", "U", "NA"]}

# C. 표 2 재계산. 열: 5 ReAct(표 6), P&S, Reflexion(표 8)
def col(env, g, j):  # 표 6/8에서 j열(0-4 ReAct 모델, 5 P&S, 6 Reflexion)
    for r6, r8 in zip(T6, T8):
        if r6[0] == env and r6[1] == g:
            if j < 5:
                return r6[3][j][0]
            return r8[4][0] if j == 5 else r8[5][0]
    raise KeyError((env, g))

def mean_rows(rows):
    return [sum(col(e, g, j) for e, g in rows) / len(rows) for j in range(7)]

NAV_P = [("Nav", "tile-based"), ("Nav", "turn-based"), ("Nav", "obs-based")]
NAV_IN = [("Nav", "wrong tiles"), ("Nav", "wrong turns")]
NAV_M = [("Nav-Season", "obs-based"), ("Nav-Block", "tile-based"), ("Nav-Block", "turn-based"), ("Nav-Block", "obs-based"),
         ("Nav-Dynamic", "tile-based"), ("Nav-Dynamic", "turn-based"), ("Nav-Dynamic", "obs-based")]
COOK_M = [("Cook", "similar recipe"), ("Cook-Crops", "full info"), ("Cook-Storage", "full info"), ("Cook-Rookie", "full info")]
GAME_M = [("Rogue-shuffle", "action-oriented"), ("Rogue-rename", "action-oriented")]
GAME_U = [("Rogue", "global checklist"), ("Rogue", "per-level checklist")]
DEF = {
 ("Nav", "Perfect"): NAV_P, ("Nav", "Incorrect"): NAV_IN, ("Nav", "Misaligned"): NAV_M, ("Nav", "None"): [("Nav", "None")],
 ("Cook", "Perfect"): [("Cook", "full info")], ("Cook", "Incomplete"): [("Cook", "no ing location")],
 ("Cook", "Misaligned"): COOK_M, ("Cook", "Underspecified"): [("Cook", "abstracted steps")],
 ("Game", "Perfect"): [("Rogue", "action-oriented")], ("Game", "Incomplete"): [("Rogue", "partial removal")],
 ("Game", "Incorrect"): [("Rogue", "incorrect recipe")], ("Game", "Misaligned"): GAME_M, ("Game", "Underspecified"): GAME_U,
 ("Game", "None"): [("Rogue", "None")],
}
cells, bad = [], []
for key, rows in DEF.items():
    rec = mean_rows(rows)
    printed = T2[key][1:]  # Human 제외
    for j, (r, p) in enumerate(zip(rec, printed)):
        d = p - r
        cells.append({"cell": f"{key[0]} {key[1]}", "col": T2_COLS[1 + j], "printed": p, "recomputed": round(r, 2), "diff": round(d, 2)})
        if abs(d) > 0.55:
            bad.append(cells[-1])
out["C_table2_cells"] = cells
out["C_table2_mismatch_gt0.55"] = bad
out["C_table2_n_cells"] = len(cells)
out["C_table2_n_mismatch"] = len(bad)
# 어긋남(Nav Misaligned)이 어느 부분집합과 일치하는지 탐색
best = []
printed = T2[("Nav", "Misaligned")][1:]
for k in range(1, 8):
    for sub in itertools.combinations(NAV_M, k):
        rec = mean_rows(list(sub))
        err = sum(abs(a - b) for a, b in zip(rec, printed))
        best.append((round(err, 1), [f"{e}/{g}" for e, g in sub]))
best.sort(key=lambda x: x[0])
out["C_nav_misaligned_best_subsets"] = best[:3]

# D. 시드 SE 대 이항 SE
dr = []
for env, g, G, cells_ in T6:
    for m, (p, se) in zip(MODELS, cells_):
        if 0 < p < 100:
            pb = p / 100
            binom = 100 * math.sqrt(pb * (1 - pb) / 100)
            r = se / binom
            dr.append({"env": env, "guidance": g, "model": m, "p": p, "se_printed": se, "se_binom_n100": round(binom, 2), "ratio": round(r, 2)})
out["D_cells"] = dr
import statistics as st
rat = [x["ratio"] for x in dr]
out["D_n_cells"] = len(rat)
out["D_ratio_median"] = round(st.median(rat), 2)
out["D_ratio_gt1_share"] = round(sum(1 for r in rat if r > 1) / len(rat), 3)
out["D_ratio_gt1.5_share"] = round(sum(1 for r in rat if r > 1.5) / len(rat), 3)
out["D_ratio_by_env"] = {e: round(st.median([x["ratio"] for x in dr if x["env"].split("-")[0] == e]), 2) for e in ["Nav", "Cook", "Rogue"]}
# ICC 추정 r^2 = 1 + 9 rho
icc = [(x["ratio"] ** 2 - 1) / 9 for x in dr]
out["D_icc_median"] = round(st.median(icc), 3)
out["D_icc_by_env"] = {e: round(st.median([(x["ratio"] ** 2 - 1) / 9 for x in dr if x["env"].split("-")[0] == e]), 3) for e in ["Nav", "Cook", "Rogue"]}
out["D_rogue_perfect_gpt41"] = [x for x in dr if x["env"] == "Rogue" and x["guidance"] == "action-oriented" and x["model"] == "GPT-4.1-mini"]

# E. 표 9 n 복원
def recover_n(p, se):
    c = []
    for n in range(40, 400):
        for k in range(n + 1):
            if abs(100 * k / n - p) <= 0.0101:
                pp = k / n
                s = 100 * math.sqrt(pp * (1 - pp) / n)
                if abs(s - se) <= 0.0101:
                    c.append((n, k))
    return c
web = {}
for dom, cells_ in T9.items():
    web[dom] = {}
    for arm, (p, se) in zip(WEB_ARMS, cells_):
        web[dom][arm] = recover_n(p, se)
out["E_web_candidates"] = web
# 도메인별 n 후보 교집합
inter = {}
for dom, d in web.items():
    ns = None
    for arm, c in d.items():
        s_ = {n for n, k in c}
        ns = s_ if ns is None else ns & s_
    inter[dom] = sorted(ns)
out["E_web_common_n_all_arms"] = inter
common_excl_none = {}
for dom, d in web.items():
    ns = None
    for arm, c in d.items():
        if arm == "None":
            continue
        s_ = {n for n, k in c}
        ns = s_ if ns is None else ns & s_
    common_excl_none[dom] = sorted(ns)
out["E_web_common_n_excl_none"] = common_excl_none
out["E_web_none_n"] = {dom: sorted({n for n, k in d["None"]}) for dom, d in web.items()}
# 이 과제 수(Reddit 105, Shopping 140, CMS 112, GitLab 96)로 모든 팔이 일치하는지, 어긋나는 셀 목록
NOM = {"Reddit": 105, "Shopping": 140, "CMS": 112, "GitLab": 96}
out["E_web_nominal_n"] = NOM
out["E_web_nominal_n_total"] = sum(NOM.values())
bad9 = []
for dom, cells_ in T9.items():
    for arm, (p, se) in zip(WEB_ARMS, cells_):
        n = NOM[dom]
        ok = any(n == nn for nn, kk in web[dom][arm])
        if not ok:
            ks = min(range(n + 1), key=lambda k: abs(100 * k / n - p))
            bad9.append({"domain": dom, "arm": arm, "printed_p": p, "printed_se": se, "nearest_k": ks, "p_at_k": round(100 * ks / n, 2),
                         "se_at_k": round(100 * math.sqrt(ks / n * (1 - ks / n) / n), 2),
                         "se_implied_n": round(p / 100 * (1 - p / 100) / (se / 100) ** 2, 1)})
out["E_web_cells_not_matching_nominal_n"] = bad9

# F. 그림 5 최소 분모
def min_n(pcts):
    for n in range(2, 101):
        if all(any(abs(100 * k / n - p) <= 0.5 for k in range(n + 1)) for p in pcts):
            return n
    return None
out["F_fig5_min_n"] = {k: min_n(v) for k, v in FIG5.items()}
out["F_fig5_sum"] = {k: sum(v) for k, v in FIG5.items()}

(HERE / "recount_tables_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("A mismatch", a_bad)
print("B below react", viol, "mean gain", out["B_mean_gain_pp"], "zero gain", out["B_n_zero_gain"], "of", len(gains), "max", out["B_max_gain"], out["B_by_G_mean_gain"])
print("B P&S - ReAct mean", out["B_ps_minus_react_mean"], "rows below", out["B_ps_below_react_rows"])
print("B P&S by G", out["B_ps_minus_react_by_G"], out["B_ps_ratio_to_react_by_G"])
print("C table2 mismatches", out["C_table2_n_mismatch"], "/", out["C_table2_n_cells"])
for b in bad: print("  ", b)
print("C best nav misaligned subsets", best[:3])
print("D", out["D_n_cells"], "median ratio", out["D_ratio_median"], ">1", out["D_ratio_gt1_share"], ">1.5", out["D_ratio_gt1.5_share"], out["D_ratio_by_env"], "icc", out["D_icc_median"], out["D_icc_by_env"])
print("E common n all arms", inter); print("E excl none", common_excl_none)
print("E nominal", NOM, sum(NOM.values())); [print("  ", b) for b in bad9]
print("F", out["F_fig5_min_n"], out["F_fig5_sum"])
