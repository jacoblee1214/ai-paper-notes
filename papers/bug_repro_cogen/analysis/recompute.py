"""Dynamic Cogeneration of BRT (arXiv:2601.19066v3) 인쇄된 값 재계산.

입력: 논문의 표 1-6, 그림 3-4 벤 다이어그램(손으로 옮김), 그림 2 곡선(extract_fig2.py가 복원한 fig2_extracted.json).
출력: analysis/recompute_results.json
저자 데이터(사내)는 없으므로 모든 계산은 인쇄된 값에서 한다.
"""
import itertools, json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
N = 120
fig2 = json.loads((ROOT / "fig2_extracted.json").read_text())
R = {}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return round(min(1.0, p), 4)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out = [None] * len(ps)
    run = 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = round(run, 4)
    return out


# ---- 1. 표 1
tab1 = {"C++": 36, "Dart": 2, "Go": 17, "Java": 34, "Kotlin": 14, "Python": 17}
R["table1_sum"] = {"sum": sum(tab1.values()), "ok": sum(tab1.values()) == N}

# ---- 2. 벤 다이어그램 (그림 3, 4). 키: 포함된 원의 집합
# 순서는 (A, B, C) 세 원, 영역 7개: A만, B만, C만, AB만, AC만, BC만, ABC
def venn(names, only, ab, ac, bc, abc):
    a, b, c = names
    return {(a,): only[0], (b,): only[1], (c,): only[2], (a, b): ab, (a, c): ac, (b, c): bc, (a, b, c): abc}

V = {
    "fix_a": venn(("Freeform", "TDD", "TLD"), (6, 2, 1), 5, 4, 1, 40),
    "fix_b": venn(("Freeform", "Fix-only", "BRT-only"), (8, 4, 0), 12, 0, 0, 35),
    "brt_a": venn(("Freeform", "TDD", "TLD"), (5, 6, 7), 4, 5, 4, 30),
    "brt_b": venn(("Freeform", "Fix-only", "BRT-only"), (8, 0, 8), 5, 9, 3, 22),
}


def total(v, cfg):
    return sum(n for k, n in v.items() if cfg in k)


venn_res = {}
for name, v in V.items():
    cfgs = sorted({c for k in v for c in k})
    union = sum(v.values())
    venn_res[name] = {"union": union, "totals": {c: total(v, c) for c in cfgs}}
R["venn"] = venn_res
metric = {"fix_a": "pass", "fix_b": "pass", "brt_a": "plausibleBRT", "brt_b": "plausibleBRT"}

# 그림 2 곡선에서 복원한 k=20 값과 벤 합 대조
chk = {}
for name, v in V.items():
    for c, t in venn_res[name]["totals"].items():
        chk[f"{name}:{c}"] = {"venn": t, "fig2": fig2["bugs_at_20"][metric[name]][c], "match": t == fig2["bugs_at_20"][metric[name]][c]}
R["venn_vs_fig2"] = chk

# ---- 3. 구성별 k=20 값 Wilson
wil = {}
for m, d in fig2["bugs_at_20"].items():
    wil[m] = {c: {"bugs": k, "rate": round(k / N, 4), "wilson95": wilson(k, N)} for c, k in d.items()}
R["wilson_k20"] = wil

# ---- 4. 쌍별 정확 McNemar(같은 120개 버그, 같은 벤에 있는 쌍만)
rows = []
for name, v in V.items():
    cfgs = sorted({c for k in v for c in k})
    for x, y in itertools.combinations(cfgs, 2):
        b = sum(n for k, n in v.items() if x in k and y not in k)
        c = sum(n for k, n in v.items() if y in k and x not in k)
        rows.append({"venn": name, "metric": metric[name], "x": x, "y": y, "x_only": b, "y_only": c,
                     "diff_bugs": b - c, "p_exact": mcnemar_exact(b, c)})
# Holm 가족: 사전에 정할 수 있는 8개 비교(지표마다 공동생성 3구성 사이 3쌍 + 같은 과제의 단독 기준선 1쌍)
def in_family(r):
    pair = {r["x"], r["y"]}
    if r["metric"] == "pass":
        return pair <= {"Freeform", "TDD", "TLD"} or pair == {"Freeform", "Fix-only"}
    return pair <= {"Freeform", "TDD", "TLD"} or pair == {"Freeform", "BRT-only"}
fam = [r for r in rows if in_family(r)]
for r in rows:
    r["in_family8"] = in_family(r)
hp = holm([r["p_exact"] for r in fam])
for r, p in zip(fam, hp):
    r["p_holm8"] = p
for r in rows:
    r.setdefault("p_holm8", None)
R["pairwise_mcnemar"] = rows
# 쌍별 짝차이 Wald 95% 구간(불일치 쌍 기반)
for r in rows:
    b, c = r["x_only"], r["y_only"]
    d = (b - c) / N
    se = math.sqrt(max(b + c - (b - c) ** 2 / N, 0)) / N
    r["paired_diff_ci95"] = [round(d - 1.96 * se, 4), round(d + 1.96 * se, 4)]

# ---- 5. (pass & plausibleBRT)@20: 쌍 자료가 없어 불일치 범위로 p의 구간만 낸다
both = fig2["bugs_at_20"]["pass_and_plausibleBRT"]
bounds = []
for x, y in [("Freeform", "Fix-only"), ("Freeform", "BRT-only"), ("TDD", "Fix-only"), ("TDD", "BRT-only"),
             ("TLD", "Fix-only"), ("TLD", "BRT-only"), ("Freeform", "TDD"), ("Freeform", "TLD")]:
    dx = both[x] - both[y]
    ps_ = []
    for c in range(0, min(both[y], N - both[x]) + 1 if dx >= 0 else 1):
        b = c + dx
        if b > both[x] or b + c > N or c > both[y]:
            continue
        ps_.append(mcnemar_exact(b, c))
    bounds.append({"x": x, "y": y, "x_bugs": both[x], "y_bugs": both[y], "diff": dx,
                   "p_min_over_overlap": min(ps_), "p_max_over_overlap": max(ps_)})
R["both_at_20_bounds"] = bounds

# 같은 방식: 벤에 없는 쌍(예: TDD 대 Fix-only 단독 pass)의 p 범위
nopair = []
for m, pairs in {"pass": [("TDD", "Fix-only"), ("TLD", "Fix-only"), ("Freeform", "Fix-only")],
                 "plausibleBRT": [("TDD", "BRT-only"), ("TLD", "BRT-only")]}.items():
    for x, y in pairs:
        dx = fig2["bugs_at_20"][m][x] - fig2["bugs_at_20"][m][y]
        ps_ = []
        for c in range(0, N):
            b = c + dx
            if b < 0 or b > fig2["bugs_at_20"][m][x] or c > fig2["bugs_at_20"][m][y]:
                continue
            ps_.append(mcnemar_exact(b, c))
        nopair.append({"metric": m, "x": x, "y": y, "diff_bugs": dx, "p_min": min(ps_), "p_max": max(ps_)})
R["unpaired_p_ranges"] = nopair

# ---- 6. 같은 곡선에서 k별 비교와 같은 총 예산 비교
cur = fig2["bugs_at_k"]
kk = {}
for k in (1, 5, 10, 20):
    i = k - 1
    kk[k] = {m: {c: round(v[i], 1) for c, v in d.items()} for m, d in cur.items()}
R["curves_at_k"] = kk
# 같은 총 시도 수: 분리 파이프라인은 Fix-only 10 + BRT-only 10 = 20 궤적, 공동생성은 Freeform 20
R["equal_budget_20_trajectories"] = {
    "freeform_k20": {"plausible_fix_bugs": cur["pass"]["Freeform"][19], "plausible_BRT_bugs": cur["plausibleBRT"]["Freeform"][19],
                     "both_in_one_patch_bugs": cur["pass_and_plausibleBRT"]["Freeform"][19]},
    "separate_fix10_brt10": {"plausible_fix_bugs": cur["pass"]["Fix-only"][9], "plausible_BRT_bugs": cur["plausibleBRT"]["BRT-only"][9]},
    "freeform_k10": {"plausible_fix_bugs": cur["pass"]["Freeform"][9], "plausible_BRT_bugs": cur["plausibleBRT"]["Freeform"][9],
                     "both_in_one_patch_bugs": cur["pass_and_plausibleBRT"]["Freeform"][9]},
    "same_k_fix_only_k10": {"plausible_fix_bugs": cur["pass"]["Fix-only"][9]},
    "same_k_brt_only_k10": {"plausible_BRT_bugs": cur["plausibleBRT"]["BRT-only"][9]},
}
# 곡선이 겹치는 k 구간: Freeform과 Fix-only의 pass 차이, Freeform과 BRT-only의 plausibleBRT 차이
R["freeform_minus_baseline_by_k"] = {
    "pass_minus_fixonly": [round(a - b, 2) for a, b in zip(cur["pass"]["Freeform"], cur["pass"]["Fix-only"])],
    "plausBRT_minus_brtonly": [round(a - b, 2) for a, b in zip(cur["plausibleBRT"]["Freeform"], cur["plausibleBRT"]["BRT-only"])],
    "tdd_minus_fixonly": [round(a - b, 2) for a, b in zip(cur["pass"]["TDD"], cur["pass"]["Fix-only"])],
    "tld_minus_fixonly": [round(a - b, 2) for a, b in zip(cur["pass"]["TLD"], cur["pass"]["Fix-only"])],
}

# ---- 7. 표 2 본문 범위 점검
t2 = {"BRT-only": (39.96, 68.42, 81.84, 81.79), "Fix-only": (30.54, 25.58, 2.27, 75.17), "Freeform": (39.29, 43.79, 24.54, 74.04),
      "TDD": (42.17, 55.67, 78.66, 77.54), "TLD": (40.67, 54.29, 4.16, 70.54)}
loc = [v[0] for c, v in t2.items() if c != "Fix-only"]
R["table2_text_claims"] = {
    "localized_range_excl_fix_only": [min(loc), max(loc)], "localized_text": "39-42 (Fix-only 31)",
    "edited_test_range": [min(v[1] for v in t2.values()), max(v[1] for v in t2.values())], "edited_text": "26-68",
    "ran_test_range": [min(v[3] for v in t2.values()), max(v[3] for v in t2.values())], "ran_text": "71-82",
    "tdd_edits_no_test_pct": round(100 - t2["TDD"][1], 2),
    "tdd_edited_test_first_is_among_trajectories_with_any_edit": True,
}

# ---- 8. 표 3-5 정합과 파생값 (Freeform)
t4 = {"No filter": 0.18, "No test": 0.14, "Test": 0.24, "CandidateBRT": 0.44, "LLM-reviewed CandidateBRT": 0.45,
      "PlausibleBRT*": 0.77, "LLM-judged PlausibleBRT*": 0.78}
t5 = {"Test": (0.34, 0.24, 0.58), "CandidateBRT": (0.43, 0.44, 0.41), "LLM-reviewed CandidateBRT": (0.43, 0.45, 0.41),
      "PlausibleBRT*": (0.49, 0.77, 0.36), "LLM-judged PlausibleBRT*": (0.49, 0.78, 0.36)}
base = 0.18
t5res = {}
for s, (f, p, r) in t5.items():
    f2 = 2 * p * r / (p + r)
    prev = r * base / p  # P(신호)
    # 신호가 있을 때 plausible fix 비율 p, 민감도 r, 기저율 base -> FPR = (1-p)*prev/(1-base)
    fpr = (1 - p) * prev / (1 - base)
    # 반올림 오차 +-0.005 모서리 격자
    lo_hi = {"prev": [], "fpr": [], "J": []}
    for dp, dr, db in itertools.product((-0.005, 0.005), repeat=3):
        pp, rr, bb = p + dp, r + dr, base + db
        pv = rr * bb / pp
        fp = (1 - pp) * pv / (1 - bb)
        lo_hi["prev"].append(pv); lo_hi["fpr"].append(fp); lo_hi["J"].append(rr - fp)
    t5res[s] = {"F_printed": f, "F_recomputed": round(f2, 3), "F_ok": abs(f2 - f) <= 0.006,
                "P_signal": round(prev, 3), "sensitivity": r, "FPR": round(fpr, 3), "J": round(r - fpr, 3),
                "precision_lift_over_base": round(p / base, 2), "likelihood_ratio_pos": round(r / fpr, 2) if fpr > 0 else None,
                "range_P_signal": [round(min(lo_hi["prev"]), 3), round(max(lo_hi["prev"]), 3)],
                "range_FPR": [round(min(lo_hi["fpr"]), 3), round(max(lo_hi["fpr"]), 3)],
                "range_J": [round(min(lo_hi["J"]), 3), round(max(lo_hi["J"]), 3)]}
R["table5_recompute"] = t5res
R["table4_equals_table5_precision"] = all(abs(t4[s] - t5[s][1]) < 1e-9 for s in t5)
# 바닥: 항상 plausible fix라고 예측(모든 패치 수용)의 F, 정밀도 = 기저율, 재현율 = 1
R["floor_predict_all_F"] = round(2 * base * 1 / (base + 1), 3)
R["table4_text_claims"] = {"candidate_over_nofilter": round(0.44 / 0.18, 2), "text": "2x",
                           "plausible_over_nofilter": round(0.77 / 0.18, 2), "text_2": "4x",
                           "test_over_notest": round(0.24 / 0.14, 2)}
# 후보 BRT 중 LLM 검토가 걸러낸 몫: 같은 재현율에서 정밀도가 0.44에서 0.45로
llm_removed = []
for dp1, dr1, dp2, dr2, db in itertools.product((-0.005, 0.005), repeat=5):
    s1 = (0.41 + dr1) * (0.18 + db) / (0.44 + dp1)
    s2 = (0.41 + dr2) * (0.18 + db) / (0.45 + dp2)
    llm_removed.append(1 - s2 / s1)
R["llm_review_removes_share_of_candidates"] = {"min": round(min(llm_removed), 3), "max": round(max(llm_removed), 3)}
# 후보 BRT 패치 수(대략): 2,400 x P(신호) 상한과 구간. 군집(버그) 상한은 후보 BRT가 있는 버그 85개
n_cand = round(2400 * t5res["CandidateBRT"]["P_signal"])
R["candidate_precision_wilson"] = {"n_patch_level_approx": n_cand, "wilson_patch": wilson(round(0.44 * n_cand), n_cand),
                                   "n_bug_level": 85, "wilson_bug": wilson(round(0.44 * 85), 85),
                                   "note": "패치 수준은 같은 버그의 20궤적이 독립이라는 가정(너무 좁음), 버그 수준은 후보 BRT가 하나라도 있는 버그 수(너무 넓음)"}


# 테스트는 있지만 후보 BRT는 아닌 패치의 plausible fix 비율(후보 BRT가 테스트 있는 패치의 부분집합이라는 가정)
vals = []
for d in itertools.product((-0.005, 0.005), repeat=5):
    pt, rt, pc, rc, b = 0.24 + d[0], 0.58 + d[1], 0.44 + d[2], 0.41 + d[3], 0.18 + d[4]
    st, sc = rt * b / pt, rc * b / pc  # 두 신호의 보유 비율
    if st > sc:
        vals.append((pt * st - pc * sc) / (st - sc))
base_no_test = (base - 0.24 * t5res["Test"]["P_signal"]) / (1 - t5res["Test"]["P_signal"])
R["test_but_not_candidate"] = {"P_plausible_fix": round((0.24 * t5res["Test"]["P_signal"] - 0.44 * t5res["CandidateBRT"]["P_signal"]) / (t5res["Test"]["P_signal"] - t5res["CandidateBRT"]["P_signal"]), 3),
                              "range": [round(min(vals), 3), round(max(vals), 3)],
                              "no_test_printed": 0.14, "no_test_implied_from_0.18_and_0.24": round(base_no_test, 3),
                              "assumption": "후보 BRT 패치는 모두 테스트 변경이 있는 패치(정의상 BRT가 있어야 함)"}

# 표 3 파생: 두 개의 조건부 확률에서 plausible BRT 몫
t3 = {"Freeform": (0.45, 0.45, 0.86, 0.39), "TDD": (0.53, 0.53, 0.89, 0.33), "TLD": (0.44, 0.45, 0.87, 0.54)}
R["table3_derived"] = {c: {"P(plBRT)/P(plfix)": round(v[3] / v[2], 3),
                           "note": "P(plBRT|plfix)=P(plBRT and plfix)/P(plfix), P(plfix|plBRT)=P(plBRT and plfix)/P(plBRT) -> 비는 두 값의 비"}
                        for c, v in t3.items()}
# 표 5에서 plausible BRT 비율(Freeform 모든 궤적): recall*base/precision
R["freeform_P_plausibleBRT_from_table5"] = round(0.36 * 0.18 / 0.77, 3)
R["freeform_P_plausibleBRT_from_table3_ratio"] = round(0.18 * 0.39 / 0.86, 3)

# ---- 9. 표 6 선택기: 버그당 1개 선택, 120개 버그에서 가능한가
t6 = {"Default": {"fix": (0.30, 0.81), "brt": (0.11, 0.61), "both": (0.08, 0.57)},
      "Dual-level": {"fix": (0.32, 0.79), "brt": (0.12, 0.52), "both": (0.10, 0.60)},
      "Ranked": {"fix": (0.31, 0.76), "brt": (0.19, 0.69), "both": (0.16, 0.71)},
      "Reject-no-test": {"fix": (0.32, 0.54), "brt": (0.33, 0.66), "both": (0.24, 0.71)}}
D = {"fix": fig2["bugs_at_20"]["pass"]["Freeform"], "brt": fig2["bugs_at_20"]["plausibleBRT"]["Freeform"],
     "both": fig2["bugs_at_20"]["pass_and_plausibleBRT"]["Freeform"]}
feas = []
for sel, d in t6.items():
    for kind, (p, r) in d.items():
        tp = r * D[kind]  # 선택된 plausible 버그 수 (재현율 x 분모)
        n_sel = tp / p
        feas.append({"selector": sel, "kind": kind, "precision": p, "recall": r, "denominator_bugs": D[kind],
                     "implied_true_positives": round(tp, 1), "implied_selected_patches": round(n_sel, 1),
                     "exceeds_120": n_sel > 120})
R["table6_feasibility"] = feas
R["table6_infeasible_count"] = sum(f["exceeds_120"] for f in feas)
# 인쇄된 재현율이 정수 비 k/D 로 나오는 D 범위(정수 점검)
def d_fit(recalls, lo=10, hi=120):
    out = []
    for d in range(lo, hi + 1):
        if all(any(round(k / d, 2) == r for k in range(d + 1)) for r in recalls):
            out.append(d)
    return out
R["table6_recall_integer_D_candidates"] = {
    "fix": d_fit([t6[s]["fix"][1] for s in t6]), "brt": d_fit([t6[s]["brt"][1] for s in t6]),
    "both": d_fit([t6[s]["both"][1] for s in t6]),
    "fig2_D": D}
# 최대 가능 D: 버그당 하나만 고르는 규칙이면 선택 수 <= 120 이므로 tp = p*sel <= 120p -> D = tp/r <= 120p/r
R["table6_max_D_if_one_per_bug"] = {f"{f['selector']}:{f['kind']}": round(120 * f["precision"] / f["recall"], 1) for f in feas}
# 선택기 정밀도를 선택 전 기저율과 비교 (Freeform 모든 궤적 plausible fix 비율 0.18)
R["table6_default_precision_vs_nofilter"] = {"fix_precision": 0.30, "nofilter": 0.18, "ratio": round(0.30 / 0.18, 2)}

# ---- 10. 1개 궤적 단위 대 버그 단위: 후보 BRT가 있는 궤적에서 plausible fix 비율의 이중 해석
R["collusion_proxy_freeform"] = {
    "P_plausible_fix_given_candidate_BRT": 0.44,
    "share_of_candidate_BRT_patches_whose_fix_fails_oracle_BRT": round(1 - 0.44, 2),
    "P_candidate_given_plausible_fix": 0.41,
    "P_candidate_given_nonplausible_fix": t5res["CandidateBRT"]["FPR"],
    "note": "후보 BRT = 결함에서 실패, 에이전트 자신의 수정에서 통과. 정답 BRT를 통과하지 못한 수정이 후보 BRT를 갖는 몫이 FPR"}

R["step_limit_share_fig5a"] = fig2["share_trajectories_at_25_step_limit_fig5a"]
(ROOT / "recompute_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
print("ok", len(json.dumps(R)))
