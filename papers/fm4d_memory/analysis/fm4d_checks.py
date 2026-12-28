"""PersistBench(arXiv:2609.20819) Table 1·보조 표 재계산과 통계 점검.

입력: ../paper/paper.txt (논문 표 1), ../data/leaderboard/scores.csv·benchmark_cases.json (저자 공개 점수·유효 사례 수).
출력: fm4d_checks_results.json. 가벼운 계산만 합니다(닫힌 식, 정확 순열 열거).
"""
import csv, json, itertools, math, re, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = {}

MODELS = ["CUT3R", "4DGT", "CogNVS", "NeoVerse", "ReCamMaster", "TrajectoryCrafter", "GEN3C",
          "HyDRA", "ViewPoint", "Imagine360", "Argus", "CubeComposer"]
MET = ["perm", "cont", "app"]
EXPLICIT_TABLE = {"4DGT", "CogNVS", "NeoVerse", "TrajectoryCrafter", "GEN3C"}  # 표 1의 Memory 열
EXPLICIT_TEXT = {"GEN3C", "TrajectoryCrafter", "NeoVerse"}                       # 6.1절 서술

# ---------- A. 논문 표 1 파싱 ----------
def parse_table1():
    txt = open(os.path.join(ROOT, "paper/paper.txt"), encoding="utf-8").read().splitlines()
    t = {}
    for ln in txt:
        for m in MODELS:
            if re.match(r"\s*" + re.escape(m) + r"(\s+\[\d+\])?\s+(Implicit|Explicit)", ln):
                nums = re.findall(r"(N/A|[\d.]+)%\s*\(\s*(N/A|[\d.]+)%?\s*\)?", ln)
                vals = re.findall(r"([\d.]+)%\s*\(\s*([\d.]+|N/A)\s*%?\s*\)", ln)
                if len(vals) < 6:
                    vals = re.findall(r"([\d.]+)%\s*\(\s*(N/A)\s*\)", ln)
                if m not in t and len(re.findall(r"[\d.]+%", ln)) >= 3:
                    cells = re.findall(r"([\d.]+)%\s*\(\s*([\d.]+%?|N/A)\s*\)", ln)
                    t[m] = [(float(a), None if b == "N/A" else float(b.strip("%"))) for a, b in cells]
    return t
T1 = parse_table1()
assert all(len(T1[m]) == 6 for m in MODELS), {m: len(T1.get(m, [])) for m in MODELS}

# ---------- 저자 공개 점수·유효 사례 수 ----------
rows = list(csv.DictReader(open(os.path.join(ROOT, "data/leaderboard/scores.csv"), encoding="utf-8")))
LB = {}
def f(x): return None if x == "" else float(x)
for r in rows:
    LB[(r["model"], r["subset"])] = {
        "perm": (f(r["object_permanence_invisible"]), f(r["object_permanence_visible"]),
                 int(r["object_permanence_invisible_valid_cases"]), int(r["object_permanence_visible_valid_cases"]) if r["object_permanence_visible_valid_cases"] else None),
        "cont": (f(r["motion_continuity_invisible"]), f(r["motion_continuity_visible"]),
                 int(r["motion_continuity_invisible_valid_cases"]), int(r["motion_continuity_visible_valid_cases"]) if r["motion_continuity_visible_valid_cases"] else None),
        "app": (f(r["appearance_preservation_invisible"]), f(r["appearance_preservation_visible"]),
                int(r["appearance_preservation_invisible_valid_cases"]), int(r["appearance_preservation_visible_valid_cases"]) if r["appearance_preservation_visible_valid_cases"] else None),
        "cases": int(r["cases"]),
    }

# 논문 표 1 ↔ 공개 점수 대조 (6열 순서: 정적 Perm, Cont, App, 동적 Perm, Cont, App)
mism = []; ncell = 0
for m in MODELS:
    for i, (inv, vis) in enumerate(T1[m]):
        sub = "static" if i < 3 else "dynamic"
        met = MET[i % 3]
        li, lv, _, _ = LB[(m, sub)][met]
        for a, b, name in ((inv, li, "inv"), (vis, lv, "vis")):
            if a is None and b is None: continue
            ncell += 1
            if a is None or b is None or abs(a - b) > 0.005:
                mism.append((m, sub, met, name, a, b))
OUT["A_table1_vs_leaderboard"] = {"cells_compared": ncell, "mismatches": mism}

# ---------- B. 'all' 행 = 유효 사례 수 가중 평균인지 ----------
allrows = {(r["model"]): r for r in rows if r["subset"] == "all"}
bad = []
for m in MODELS:
    for met, key in (("perm", "object_permanence"), ("cont", "motion_continuity"), ("app", "appearance_preservation")):
        for seg in ("invisible", "visible"):
            s = LB[(m, "static")][met]; d = LB[(m, "dynamic")][met]
            k = 0 if seg == "invisible" else 1
            if s[k] is None: continue
            ns, nd = s[2 + k], d[2 + k]
            w = (s[k] * ns + d[k] * nd) / (ns + nd)
            a = float(allrows[m][f"{key}_{seg}"])
            if abs(w - a) > 0.011: bad.append((m, met, seg, round(w, 3), a))
OUT["B_all_row_weighted_mean_mismatch"] = bad

# ---------- C. 보이는 구간 → 안 보이는 구간 하락 ----------
drops = {}
for m in MODELS:
    if m == "HyDRA": continue
    for sub in ("static", "dynamic"):
        for met in MET:
            inv, vis, _, _ = LB[(m, sub)][met]
            drops[f"{m}|{sub}|{met}"] = round(vis - inv, 2)
neg = {k: v for k, v in drops.items() if v <= 0}
OUT["C_visible_minus_invisible"] = {"n_cells": len(drops), "non_positive_cells": neg, "min_drop": min(drops.values()),
                                    "min_drop_cell": min(drops, key=drops.get),
                                    "perm_drop_range": [min(v for k, v in drops.items() if k.endswith("perm")), max(v for k, v in drops.items() if k.endswith("perm"))]}

# ---------- D. 유효 사례 비율(Cont·App의 모집단) ----------
valid = {}
for m in MODELS:
    for sub in ("static", "dynamic"):
        v = LB[(m, sub)]["cont"][2]
        valid[f"{m}|{sub}"] = v
OUT["D_cont_app_valid_cases_invisible_of_1000"] = valid
OUT["D_cont_app_valid_equal"] = all(LB[(m, s)]["cont"][2] == LB[(m, s)]["app"][2] for m in MODELS for s in ("static", "dynamic"))
OUT["D_valid_min"] = min(valid.items(), key=lambda kv: kv[1])
OUT["D_valid_total_by_model_all2000"] = {m: LB[(m, "static")]["cont"][2] + LB[(m, "dynamic")]["cont"][2] for m in MODELS}

# ---------- E. 선택 효과: Cont·Perm 순위 상관 (12개 방법, 전체 2000 사례) ----------
def allval(m, met, k):
    s = LB[(m, "static")][met]; d = LB[(m, "dynamic")][met]
    return (s[k] * s[2 + k] + d[k] * d[2 + k]) / (s[2 + k] + d[2 + k])
def frac(m): return (LB[(m, "static")]["cont"][2] + LB[(m, "dynamic")]["cont"][2]) / 2000
E = {}
for seg, k in (("invisible", 0), ("visible", 1)):
    ms = [m for m in MODELS if not (m == "HyDRA" and k == 1)]
    P = [allval(m, "perm", k) for m in ms]; C = [allval(m, "cont", k) for m in ms]; A = [allval(m, "app", k) for m in ms]
    if k == 0:
        fr = [frac(m) for m in ms]
        Cproxy1 = [c * p / 100 for c, p in zip(C, P)]      # Cont × Perm (하한 성격: P(SAM) ≥ Perm)
        Cproxy2 = [c * q for c, q in zip(C, fr)]            # Cont × 유효 사례 비율
    E[seg] = {"n": len(ms),
              "spearman_cont_perm": round(stats.spearmanr(C, P)[0], 3),
              "spearman_app_perm": round(stats.spearmanr(A, P)[0], 3),
              "spearman_cont_app": round(stats.spearmanr(C, A)[0], 3)}
    if k == 0:
        E[seg]["spearman_contXperm_vs_perm"] = round(stats.spearmanr(Cproxy1, P)[0], 3)
        E[seg]["spearman_contXvalidfrac_vs_perm"] = round(stats.spearmanr(Cproxy2, P)[0], 3)
        E[seg]["spearman_validfrac_vs_perm"] = round(stats.spearmanr(fr, P)[0], 3)
        E[seg]["rank_cont_static_invisible"] = sorted(((LB[(m, 'static')]['cont'][0], m, LB[(m, 'static')]['cont'][2], LB[(m, 'static')]['perm'][0]) for m in MODELS), reverse=True)
OUT["E_rank_corr_all2000"] = E
OUT["E_paper_table2_reported"] = {"tracked": {"cont_perm": 0.343, "app_perm": 0.965}, "allframe": {"cont_perm": 0.685, "app_perm": 0.972}}

# ---------- F. 그림 6 피어슨 상관 (안 보이는 구간, 정적·동적 24점) ----------
pts = {k: [] for k in MET}
for m in MODELS:
    for sub in ("static", "dynamic"):
        for met in MET: pts[met].append(LB[(m, sub)][met][0])
def pear(a, b): return round(float(np.corrcoef(pts[a], pts[b])[0, 1]), 3)
OUT["F_fig6a_pearson_24pts"] = {"perm_app": pear("perm", "app"), "cont_perm": pear("cont", "perm"), "cont_app": pear("cont", "app"),
                                "paper": {"perm_app": 0.93, "cont_perm": 0.34, "cont_app": 0.54}}

# ---------- G. 그림 6d 정적↔동적 상관 (12점) ----------
def fisher_ci(r, n, boot=False, spearman=False):
    se = (math.sqrt((1 + r * r / 2) / (n - 3)) if spearman else 1 / math.sqrt(n - 3))
    z = math.atanh(r)
    return [round(math.tanh(z - 1.96 * se), 3), round(math.tanh(z + 1.96 * se), 3)]
G = {}
for met in MET:
    s = [LB[(m, "static")][met][0] for m in MODELS]; d = [LB[(m, "dynamic")][met][0] for m in MODELS]
    r = float(np.corrcoef(s, d)[0, 1]); rho = float(stats.spearmanr(s, d)[0])
    G[met] = {"pearson": round(r, 3), "pearson_ci95": fisher_ci(r, 12), "spearman": round(rho, 3), "spearman_ci95": fisher_ci(rho, 12, spearman=True)}
OUT["G_static_vs_dynamic_invisible_12models"] = G
top8 = [m for m in MODELS if LB[(m, "static")]["perm"][0] >= 40]
G8 = {}
for met in MET:
    s_ = [LB[(m, "static")][met][0] for m in top8]; d_ = [LB[(m, "dynamic")][met][0] for m in top8]
    G8[met] = {"n": len(top8), "pearson": round(float(np.corrcoef(s_, d_)[0, 1]), 3), "spearman": round(float(stats.spearmanr(s_, d_)[0]), 3),
               "pearson_ci95": fisher_ci(float(np.corrcoef(s_, d_)[0, 1]), len(top8))}
OUT["G2_static_vs_dynamic_top8_by_static_perm"] = {"models": top8, "stats": G8}


# ---------- H. 표 3 스피어만 값의 도달 가능성 (n=12, 동순위 없음: rho = 1 - 6S/1716, S는 짝수 정수) ----------
lines = open(os.path.join(ROOT, "paper/paper.txt"), encoding="utf-8").read().splitlines()
i0 = next(i for i, l in enumerate(lines) if l.strip().startswith("Group") and "Variant" in l)
i1 = next(i for i, l in enumerate(lines) if l.startswith("Table 3:"))
t3_all = []
for l in lines[i0:i1]:
    for a_, b_ in re.findall(r"(-?\d\.\d{3})\s*\(\s*(-?\d\.\d{3})\s*\)", l):
        t3_all.append((float(a_), float(b_), l.strip()[:40]))
att, nonatt = [], []
for idx, (v, w, lab) in enumerate(t3_all):
    for tag, x in (("inv", v), ("vis", w)):
        S = (1 - x) * 286
        ok = abs(S - round(S)) < 0.16 and round(S) % 2 == 0
        (att if ok else nonatt).append((idx, tag, x, round(S, 2), lab[:24]))
t3 = [x for p in t3_all for x in p[:2]]
ws = [x for p in t3_all[-18:] for x in p[:2]]
OUT["H2_worldscore_nonpositive"] = {"n_values": len(ws), "n_le_0": sum(1 for x in ws if x <= 0), "labels": sorted({p[2][:22] for p in t3_all[-18:]})}
tv = [x for p in t3_all[:-18] for x in p[:2]]
OUT["H3_table3_nonworldscore"] = {"n_values": len(tv), "min": min(tv), "n_below_0.9": sum(1 for x in tv if x < 0.9), "n_below_0.95": sum(1 for x in tv if x < 0.95)}
OUT["H_table3_attainable"] = {"n_values": len(t3), "n_pairs_parsed": len(t3_all), "attainable": len(att), "not_attainable_without_ties": nonatt}

# ---------- I. 사람 연구 일치도 (n=12) ----------
I = {}
for name, rho, ncmp in (("perm", 0.944, 826), ("cont", 0.566, 676), ("app", 0.986, 675)):
    t = rho * math.sqrt(10 / (1 - rho ** 2))
    p = 2 * stats.t.sf(abs(t), 10)
    I[name] = {"rho": rho, "ci95_bonett_wright": fisher_ci(rho, 12, spearman=True), "p_two_sided_t_approx": round(p, 4), "valid_comparisons": ncmp}
OUT["I_human_agreement"] = I
OUT["I_human_arithmetic"] = {"trials_total": 66 * 24, "kept": 864, "kept_questionnaires_if_24_each": 864 / 24,
                             "excluded_fraction": round(1 - 864 / (66 * 24), 3), "pairs": 66, "trials_per_pair_mean": round(864 / 66, 1),
                             "trials_per_method_mean": round(864 * 2 / 12, 1),
                             "winratio_se_max_per_method": round(0.5 / math.sqrt(864 * 2 / 12), 3)}

# ---------- J. 표본 오차 상한과 구분 불가능한 인접 쌍 ----------
def se_max(n): return 0.5 / math.sqrt(n) * 100   # [0,1] 값의 분산 상한 0.25, 단위 %p
J = {}
tot_pairs = 0; tot_indist = 0; per = {}
for sub in ("static", "dynamic"):
    for met in MET:
        for k, seg in ((0, "invisible"), (1, "visible")):
            lst = [(LB[(m, sub)][met][k], se_max(LB[(m, sub)][met][2 + k]), m) for m in MODELS if LB[(m, sub)][met][k] is not None]
            lst.sort(reverse=True)
            pairs = []
            for a, b in zip(lst, lst[1:]):
                thr = 1.96 * math.sqrt(a[1] ** 2 + b[1] ** 2)
                pairs.append((a[2], b[2], round(a[0] - b[0], 2), round(thr, 2), (a[0] - b[0]) < thr))
            n_ind = sum(p[4] for p in pairs)
            tot_pairs += len(pairs); tot_indist += n_ind
            per[f"{sub}|{met}|{seg}"] = {"adjacent_pairs": len(pairs), "indistinguishable_worstcase": n_ind,
                                          "top_gap": pairs[0][:4], "pairs_within_bound": [p[:4] for p in pairs if p[4]]}
J = {"total_adjacent_pairs": tot_pairs, "indistinguishable_worstcase_unpaired": tot_indist, "detail": per,
     "perm_cell_halfwidth_n1000": round(1.96 * se_max(1000), 2),
     "cont_app_cut3r_dynamic_halfwidth_n267": round(1.96 * se_max(267), 2)}
OUT["J_sampling_error_bounds"] = J

# ---------- K. 원본 영상 군집 ----------
cases = json.load(open(os.path.join(ROOT, "data/leaderboard/benchmark_cases.json")))["cases"]
rx = re.compile(r"^(static|dynamic)__(Autos_Vehicles|Comedy|Education|Entertainment|Film_Animation|Howto_Style|News_Politics|People_Blogs|Pets_Animals|Science_Technology|Sports|Travel_Events|Gaming|Music|Nonprofits_Activism)_(.+)_(\d{7})_obj_(\d+)$")
vids = {}; byvs = {"static": {}, "dynamic": {}}; fails = 0
for k in cases:
    m = rx.match(k)
    if not m: fails += 1; continue
    sub, cat, vid, clip, obj = m.groups()
    vids.setdefault(vid, []).append((sub, clip, obj))
    byvs[sub].setdefault(vid, 0); byvs[sub][vid] += 1
sizes = np.array([len(v) for v in vids.values()])
clips = {(v, c) for v, lst in vids.items() for (_, c, _) in lst}
meff = float((sizes ** 2).sum() / sizes.sum())
K = {"parse_fail": fails, "cases": int(sizes.sum()), "distinct_source_videos": len(vids), "distinct_clips": len(clips),
     "cases_per_video_mean": round(float(sizes.mean()), 2), "cases_per_video_max": int(sizes.max()),
     "top1_share": round(float(sizes.max() / sizes.sum()), 4), "top10_share": round(float(np.sort(sizes)[-10:].sum() / sizes.sum()), 4),
     "m_eff_size_weighted": round(meff, 2),
     "videos_in_both_subsets": len(set(byvs["static"]) & set(byvs["dynamic"])),
     "videos_static": len(byvs["static"]), "videos_dynamic": len(byvs["dynamic"])}
K["effective_n_by_icc"] = {str(icc): round(2000 / (1 + (meff - 1) * icc), 0) for icc in (0.05, 0.1, 0.2, 0.3)}
K["design_effect_by_icc"] = {str(icc): round(1 + (meff - 1) * icc, 2) for icc in (0.05, 0.1, 0.2, 0.3)}
OUT["K_source_video_clustering"] = K

# ---------- L. '명시적 조건화가 낫다' 정확 순열 검정 ----------
def perm_test(vals, group):
    ms = list(vals); n = len(ms); k = len(group)
    x = np.array([vals[m] for m in ms]); idx = [ms.index(m) for m in group]
    obs = x[idx].mean() - np.delete(x, idx).mean()
    cnt = tot = 0
    for comb in itertools.combinations(range(n), k):
        d = x[list(comb)].mean() - np.delete(x, list(comb)).mean()
        tot += 1; cnt += abs(d) >= abs(obs) - 1e-12
    return round(float(obs), 2), round(cnt / tot, 3), tot
L = {}
for met in MET:
    for sub in ("static", "dynamic", "all"):
        vals = {m: (allval(m, met, 0) if sub == "all" else LB[(m, sub)][met][0]) for m in MODELS}
        L[f"{met}|{sub}|text_trio"] = perm_test(vals, EXPLICIT_TEXT)
        L[f"{met}|{sub}|table_label5"] = perm_test(vals, EXPLICIT_TABLE)
        L[f"{met}|{sub}|warp_inpaint4"] = perm_test(vals, EXPLICIT_TEXT | {"CogNVS"})
OUT["L_explicit_vs_other_exact_perm_test(diff_pp,p,n_partitions)"] = L
OUT["L_cogNVS_vs_recammaster_static_perm"] = {"CogNVS(explicit)": LB[("CogNVS", "static")]["perm"][0], "ReCamMaster(implicit)": LB[("ReCamMaster", "static")]["perm"][0],
                                              "Argus(implicit)": LB[("Argus", "static")]["perm"][0]}

# ---------- M. 정적→동적 Perm 변화 (360 모델 서술 점검) ----------
M = {m: round(LB[(m, "static")]["perm"][0] - LB[(m, "dynamic")]["perm"][0], 2) for m in MODELS}
OUT["M_perm_static_minus_dynamic_invisible"] = dict(sorted(M.items(), key=lambda kv: -kv[1]))

# ---------- N. 표 5 (4DGT 긴 영상, 10사례) ----------
n10 = 10
OUT["N_table5_bounds"] = {"perm_halfwidth_pp_n10": round(1.96 * se_max(10), 1), "cont_app_valid_n_max": 10, "app_valid_n": 3,
                          "app_halfwidth_pp_n3": round(1.96 * se_max(3), 1)}

# ---------- Q. Cont 값 해석: exp(-d/sqrt(A)) ----------
Q = {}
for c in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
    d = -math.log(c)  # d/sqrtA
    Q[str(c)] = {"d_over_sqrtA": round(d, 3), "d_over_equivalent_diameter(circle)": round(d / (2 / math.sqrt(math.pi)), 3)}
OUT["Q_cont_to_distance"] = Q

# ---------- R. 그림 6(a)·표 2 상관을 표 1 집계값에서 다시 만들 수 있는가 (여러 단위 시도) ----------
def table_vecs(subs, segs):
    out = {m: [] for m in MET}
    for mo in MODELS:
        for sb in subs:
            for sg in segs:
                k = 0 if sg == "invisible" else 1
                if sb == "all":
                    v = {m: allval(mo, m, k) if not (mo == "HyDRA" and k == 1) else None for m in MET}
                else:
                    v = {m: LB[(mo, sb)][m][k] for m in MET}
                if v["perm"] is None: continue
                for m in MET: out[m].append(v[m])
    return {m: np.array(x, float) for m, x in out.items()}
Rr = {}
for label, subs, segs in (("24점_정적동적_안보임", ("static", "dynamic"), ("invisible",)),
                          ("12점_전체_안보임", ("all",), ("invisible",)),
                          ("23점_전체_두구간", ("all",), ("invisible", "visible")),
                          ("46점_정적동적_두구간", ("static", "dynamic"), ("invisible", "visible"))):
    t = table_vecs(subs, segs)
    Rr[label] = {"n": int(len(t["perm"]))}
    for nm, fn in (("pearson", stats.pearsonr), ("spearman", stats.spearmanr)):
        Rr[label][nm] = {"perm_app": round(float(fn(t["perm"], t["app"])[0]), 3), "cont_perm": round(float(fn(t["cont"], t["perm"])[0]), 3),
                         "cont_app": round(float(fn(t["cont"], t["app"])[0]), 3)}
OUT["R_fig6a_table2_reproduction_variants"] = {"paper_fig6a_pearson": {"perm_app": 0.93, "cont_perm": 0.34, "cont_app": 0.54},
                                              "paper_table2_spearman_tracked": {"cont_perm": 0.343, "app_perm": 0.965}, "variants": Rr}

json.dump(OUT, open(os.path.join(HERE, "fm4d_checks_results.json"), "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: OUT[k] for k in ("A_table1_vs_leaderboard", "B_all_row_weighted_mean_mismatch", "C_visible_minus_invisible", "D_valid_min", "D_cont_app_valid_equal")}, ensure_ascii=False, indent=1))
