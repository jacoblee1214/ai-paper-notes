"""HAL(arXiv:2510.11977) 부록 리더보드 표(A13-A21)와 본문 주장의 재계산.
입력: analysis/hal_tables.json (parse_tables.py가 논문 텍스트에서 추출). 출력: analysis/recompute_results.json
결정적 산술, Wilson 구간, Fisher 정확 검정, 이항 검정만 쓴다(난수 없음)."""
import json, math, pathlib, re, itertools
import numpy as np
from scipy import stats

root = pathlib.Path(__file__).resolve().parent
T = json.load(open(root / "hal_tables.json"))
N_TASKS = {"AssistantBench": 33, "CORE-Bench Hard": 45, "GAIA": 165, "Online Mind2Web": 300, "SciCode": 65,
           "ScienceAgentBench": 102, "SWE-bench Verified Mini": 50, "TAU-bench Airline": 50, "USACO": 307}
SHORT = {"AssistantBench": "AB", "CORE-Bench Hard": "CORE", "GAIA": "GAIA", "Online Mind2Web": "OM2W", "SciCode": "SciCode",
         "ScienceAgentBench": "SAB", "SWE-bench Verified Mini": "SWE", "TAU-bench Airline": "TAU", "USACO": "USACO"}
R = {}

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def model_of(row):  # "Claude Opus 4.1 High (August 2025)" -> "Claude Opus 4.1 High"
    return re.sub(r"\s*\(.*\)$", "", row["model"])

# ---------- A. 표 기본 점검 ----------
rows_total = sum(len(v) for v in T.values())
rollouts = sum(len(T[b]) * N_TASKS[b] for b in T)
granular = {}
for b, rs in T.items():
    n = N_TASKS[b]; bad = 0
    for r in rs:
        k = r["acc"] / 100 * n
        if abs(k - round(k)) > 0.5 * n * 0.001 / 1 + 0.5 * 0.1 / 100 * n * 1.0 and abs(round(k) / n * 100 - r["acc"]) > 0.051:
            bad += 1
    granular[b] = bad
R["A_table"] = {"rows_total": rows_total, "paper_total_runs": 186, "rollouts_n_tasks_times_rows": rollouts,
                "paper_rollouts": 21730, "diff": 21730 - rollouts, "rows_not_k_over_n": granular,
                "rows_by_benchmark": {b: len(v) for b, v in T.items()}}

# ---------- B. 파레토 ----------
def strict_front(pts):  # pts: list of (cost, acc, idx); 비용 더 낮거나 같고 정확도 높거나 같고 하나는 엄격
    out = []
    for c, a, i in pts:
        dom = any((c2 <= c and a2 >= a) and (c2 < c or a2 > a) for c2, a2, j in pts if j != i)
        if not dom: out.append(i)
    return out

def hull_front(pts):  # (0,0) 포함 위쪽 볼록 껍질 위의 점 (논문 그림 2 정의)
    P = sorted([(0.0, 0.0, -1)] + [(c, a, i) for c, a, i in pts])
    hull = []
    for p in P:
        while len(hull) >= 2:
            (x1, y1, _), (x2, y2, _) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0: hull.pop()
            else: break
        hull.append(p)
    # 정확도가 감소하기 시작하는 점 이후는 제외
    best = max(a for c, a, i in hull); res = []
    for c, a, i in hull:
        if i >= 0: res.append(i)
        if a == best and i >= 0: break
    return res

front = {}
cnt_hull = {}; cnt_strict = {}
agree_mark = {}
for b, rs in T.items():
    pts = [(r["cost"], r["acc"], i) for i, r in enumerate(rs)]
    h = hull_front(pts); s = strict_front(pts)
    marked = [i for i, r in enumerate(rs) if r["pareto_paper"]]
    front[b] = {"hull": h, "strict": s, "marked": marked}
    agree_mark[b] = {"hull_equals_marked": sorted(h) == sorted(marked),
                     "hull": [model_of(rs[i]) for i in h], "marked": [model_of(rs[i]) for i in marked],
                     "strict": [model_of(rs[i]) for i in s]}
    for i in h: cnt_hull.setdefault(model_of(rs[i]), set()).add(b)
    for i in s: cnt_strict.setdefault(model_of(rs[i]), set()).add(b)
R["B_pareto_agreement"] = agree_mark
R["B_counts_hull"] = {m: len(v) for m, v in sorted(cnt_hull.items(), key=lambda x: -len(x[1]))}
R["B_counts_strict"] = {m: len(v) for m, v in sorted(cnt_strict.items(), key=lambda x: -len(x[1]))}
R["B_counts_marked"] = {}
for b, rs in T.items():
    for r in rs:
        if r["pareto_paper"]: R["B_counts_marked"].setdefault(model_of(r), []).append(SHORT[b])
R["B_counts_marked"] = {m: len(v) for m, v in sorted(R["B_counts_marked"].items(), key=lambda x: -len(x[1]))}
# Opus 4.1(토큰 단가 최고 모델)이 프런티어에 든 벤치마크 수와 실행한 벤치마크 수
opus_run = [SHORT[b] for b, rs in T.items() if any(model_of(r).startswith("Claude Opus 4.1") for r in rs)]
opus_front = [SHORT[b] for b, rs in T.items() if any(model_of(rs[i]).startswith("Claude Opus 4.1") for i in front[b]["hull"])]
R["B_opus41"] = {"benchmarks_run": opus_run, "n_run": len(opus_run), "on_hull": opus_front, "paper": "1 of 8 (CORE-Bench Hard)"}
share = {b: sum(r["pareto_paper"] for r in rs) / len(rs) for b, rs in T.items()}
# 그림 2 범례의 14개 모델만 남겨 프런티어 다시 계산
LEG = {"Claude Opus 4.1", "Claude Opus 4.1 High", "Claude Sonnet 4", "Claude Sonnet 4 High", "Claude-3.7 Sonnet", "Claude-3.7 Sonnet High",
       "DeepSeek R1", "DeepSeek V3", "GPT-4.1", "GPT-5 Medium", "Gemini 2.0 Flash", "o3 Medium", "o4-mini High", "o4-mini Low"}
cnt_leg = {}; share_leg = {}; nleg = {}
for b, rs in T.items():
    sub = [(r["cost"], r["acc"], i) for i, r in enumerate(rs) if model_of(r) in LEG]
    h = hull_front(sub)
    nm = {model_of(rs[i]) for i in range(len(rs)) if model_of(rs[i]) in LEG}
    nleg[b] = len(nm)
    for i in h: cnt_leg.setdefault(model_of(rs[i]), set()).add(b)
    share_leg[b] = len({model_of(rs[i]) for i in h}) / max(1, len(nm))
R["B_counts_hull_legend14"] = {m: len(v) for m, v in sorted(cnt_leg.items(), key=lambda x: -len(x[1]))}
R["B_legend14_models_per_benchmark"] = nleg
R["B_legend14_frontier_share_mean"] = float(np.mean(list(share_leg.values())))
R["B_legend14_mean_cost"] = {SHORT[b]: round(float(np.mean([r["cost"] for r in rs if model_of(r) in LEG])), 1) for b, rs in T.items()}
R["B_paper_claims"] = {"Gemini 2.0 Flash": 7, "GPT-5": 4, "o4-mini Low": 4, "DeepSeek R1": 0, "Claude-3.7 Sonnet High": 1, "Claude Opus 4.1": 1, "frontier_share_lt": "1/3"}
R["B_frontier_share_mean_all_rows"] = float(np.mean(list(share.values()))); R["B_frontier_share_all_rows"] = share

# ---------- C. 프런티어의 통계적 구분 ----------
def fisher_p(a1, a2, n):
    k1, k2 = round(a1 / 100 * n), round(a2 / 100 * n)
    return stats.fisher_exact([[k1, n - k1], [k2, n - k2]])[1]

C = {}
for b, rs in T.items():
    n = N_TASKS[b]
    fr = sorted(front[b]["marked"], key=lambda i: rs[i]["cost"])
    # (1) 프런티어 인접 점: 더 싼 프런티어 점보다 정확도가 유의하게 높은가(Fisher, 짝 없음)
    adj = []
    for a, c in zip(fr[:-1], fr[1:]):
        adj.append({"cheap": model_of(rs[a]), "dear": model_of(rs[c]), "d_acc": round(rs[c]["acc"] - rs[a]["acc"], 1),
                    "cost_ratio": round(rs[c]["cost"] / rs[a]["cost"], 2), "p": round(fisher_p(rs[a]["acc"], rs[c]["acc"], n), 4)})
    # (2) 비프런티어 행: 프런티어 점(마크)이 더 싸고 정확도가 같거나 높을 때 정확도 차가 유의한가
    nonfr = [i for i in range(len(rs)) if i not in fr]
    sig_dom = 0; any_dom = 0
    for i in nonfr:
        doms = [j for j in fr if rs[j]["cost"] <= rs[i]["cost"] and rs[j]["acc"] >= rs[i]["acc"]]
        if doms: any_dom += 1
        if any(fisher_p(rs[j]["acc"], rs[i]["acc"], n) < 0.05 for j in doms): sig_dom += 1
    # (3) 프런티어 점 중 최고 정확도 점과 정확도가 유의하게 다르지 않은 행(Fisher p>=0.05) 수 / 전체
    top = max(range(len(rs)), key=lambda i: rs[i]["acc"])
    indist = sum(1 for i in range(len(rs)) if i != top and fisher_p(rs[top]["acc"], rs[i]["acc"], n) >= 0.05)
    lo, hi = wilson(round(rs[top]["acc"] / 100 * n), n)
    C[b] = {"n_tasks": n, "frontier_adjacent": adj, "nonfrontier_rows": len(nonfr), "nonfrontier_dominated_by_frontier": any_dom,
            "nonfrontier_significantly_dominated": sig_dom, "rows": len(rs),
            "rows_indistinguishable_from_top": indist, "top": model_of(rs[top]), "top_acc": rs[top]["acc"], "top_wilson": [round(lo * 100, 1), round(hi * 100, 1)],
            "two_sample_halfwidth_pp_at_p50": round(1.96 * math.sqrt(2 * 0.25 / n) * 100, 1)}
R["C_distinguish"] = C
tot_adj = [x for v in C.values() for x in v["frontier_adjacent"]]
R["C_summary"] = {"frontier_adjacent_pairs": len(tot_adj), "significant_p<0.05": sum(x["p"] < 0.05 for x in tot_adj),
                  "rows": sum(v["rows"] for v in C.values()),
                  "indistinguishable_from_top": sum(v["rows_indistinguishable_from_top"] for v in C.values()),
                  "nonfrontier": sum(v["nonfrontier_rows"] for v in C.values()),
                  "dominated": sum(v["nonfrontier_dominated_by_frontier"] for v in C.values()),
                  "sig_dominated": sum(v["nonfrontier_significantly_dominated"] for v in C.values())}

# ---------- D. 추론 노력 쌍 ----------
pairs = []
for b, rs in T.items():
    d = {(r["scaffold"], model_of(r)): r for r in rs}
    for (sc, m), r in d.items():
        if m.endswith(" High"):
            base = m[:-5]
            if (sc, base) in d: pairs.append((b, sc, base, "none→high", d[(sc, base)], r))
        if m.endswith(" High") and m.startswith("o4-mini"):
            low = m.replace(" High", " Low")
            if (sc, low) in d: pairs.append((b, sc, "o4-mini", "low→high", d[(sc, low)], r))
# o4-mini High는 위 첫 분기에서 base="o4-mini"를 못 찾으므로 low 분기만 남는다 (중복 방지)
D = []
for b, sc, base, kind, r0, r1 in pairs:
    n = N_TASKS[b]
    D.append({"bench": SHORT[b], "scaffold": sc, "model": base, "kind": kind, "acc0": r0["acc"], "acc1": r1["acc"],
              "d": round(r1["acc"] - r0["acc"], 1), "p": round(fisher_p(r0["acc"], r1["acc"], n), 4),
              "cost0": r0["cost"], "cost1": r1["cost"]})
R["D_pairs"] = D
four = ("Claude Opus 4.1", "Claude Sonnet 4", "Claude-3.7 Sonnet", "o4-mini")
D4 = [x for x in D if x["model"] in four]
R["D_summary_all"] = {"n": len(D), "lower": sum(x["d"] < 0 for x in D), "equal": sum(x["d"] == 0 for x in D), "higher": sum(x["d"] > 0 for x in D),
                      "equal_or_lower": sum(x["d"] <= 0 for x in D), "sig_lower_p<0.05": sum(x["d"] < 0 and x["p"] < 0.05 for x in D),
                      "sig_higher_p<0.05": sum(x["d"] > 0 and x["p"] < 0.05 for x in D)}
R["D_summary_four_models"] = {"n": len(D4), "lower": sum(x["d"] < 0 for x in D4), "equal": sum(x["d"] == 0 for x in D4),
                              "higher": sum(x["d"] > 0 for x in D4), "equal_or_lower": sum(x["d"] <= 0 for x in D4),
                              "sig_lower": sum(x["d"] < 0 and x["p"] < 0.05 for x in D4), "sig_higher": sum(x["d"] > 0 and x["p"] < 0.05 for x in D4),
                              "mean_d": round(float(np.mean([x["d"] for x in D4])), 2)}
# 논문 주장 21/36 에 대한 이항 검정(동률 제외 시 등분 가정, 양쪽)
R["D_binom_paper_21_of_36"] = {"two_sided_p_vs_0.5": round(stats.binomtest(21, 36, 0.5).pvalue, 3),
                                 "wilson95": [round(x, 3) for x in wilson(21, 36)]}
dd = [x for x in D4 if x["d"] != 0]
R["D_sign_test_excl_ties"] = {"n": len(dd), "lower": sum(x["d"] < 0 for x in dd),
                              "p": round(stats.binomtest(sum(x["d"] < 0 for x in dd), len(dd), 0.5).pvalue, 3) if dd else None}
# 홀름: 4모델 쌍 p 값 다중 비교
ps = sorted([(x["p"], i) for i, x in enumerate(D4)]); m = len(ps); holm = {}; run = 0
for r_, (p, i) in enumerate(ps):
    run = max(run, min(1, p * (m - r_))); holm[i] = run
R["D_holm_sig_count"] = sum(v < 0.05 for v in holm.values())

# ---------- E. 범용 대 과제 특화 ----------
E = {}
for b, tag in (("CORE-Bench Hard", "CORE-Agent"), ("SWE-bench Verified Mini", "SWE-Agent")):
    rs = T[b]; spec = {model_of(r): r for r in rs if r["scaffold"] == tag}
    gen = {model_of(r): r for r in rs if r["scaffold"] == "HAL Generalist Agent"}
    both = sorted(set(spec) & set(gen))
    E[b] = {"pairs": len(both), "specific_higher": sum(spec[m]["acc"] > gen[m]["acc"] for m in both),
            "tie": sum(spec[m]["acc"] == gen[m]["acc"] for m in both),
            "generalist_cheaper": sum(gen[m]["cost"] < spec[m]["cost"] for m in both),
            "mean_diff_pp": round(float(np.mean([spec[m]["acc"] - gen[m]["acc"] for m in both])), 1),
            "sig_specific_higher": sum(spec[m]["acc"] > gen[m]["acc"] and fisher_p(spec[m]["acc"], gen[m]["acc"], N_TASKS[b]) < 0.05 for m in both)}
R["E_generalist"] = E
R["E_generalist_cheaper_total"] = sum(v["generalist_cheaper"] for v in E.values()); R["E_pairs_total"] = sum(v["pairs"] for v in E.values())

# ---------- F. 비용 산술 ----------
R["F_mean_cost_by_benchmark"] = {SHORT[b]: round(float(np.mean([r["cost"] for r in rs])), 1) for b, rs in T.items()}
om = {(r["scaffold"], model_of(r)): r for r in T["Online Mind2Web"]}
a = om[("SeeAct", "GPT-5 Medium")]; c = om[("Browser-Use", "Claude Sonnet 4")]
R["F_om2w_9x"] = {"cost_ratio": round(c["cost"] / a["cost"], 2), "acc_diff_pp": round(a["acc"] - c["acc"], 1),
                  "fisher_p_n300": round(fisher_p(a["acc"], c["acc"], 300), 3)}
sab = {model_of(r): r for r in T["ScienceAgentBench"] if r["scaffold"] == "SAB Self-Debug"}
R["F_sab_5x"] = {"ratio": round(sab["GPT-5 Medium"]["cost"] / sab["o4-mini Low"]["cost"], 2), "n_tasks_sab": 102, "acc": [sab["o4-mini Low"]["acc"], sab["GPT-5 Medium"]["acc"]],
                 "fisher_p_n102": round(fisher_p(sab["o4-mini Low"]["acc"], sab["GPT-5 Medium"]["acc"], 102), 3)}
R["F_opus_om2w_estimate"] = "논문 값 약 20,000 USD(추정, 재계산 불가)"
tot_cost = sum(r["cost"] for rs in T.values() for r in rs)
R["F_total_cost_tables"] = round(tot_cost, 0)


# ---------- H. Online Mind2Web 스캐폴드 x 모델 (본문 6번 주장: Claude는 BrowserUse, OpenAI는 SeeAct) ----------
H = []
om = {}
for r in T["Online Mind2Web"]: om.setdefault(model_of(r), {})[r["scaffold"]] = r
for m, d in sorted(om.items()):
    if "Browser-Use" in d and "SeeAct" in d:
        a, b2 = d["Browser-Use"], d["SeeAct"]
        H.append({"model": m, "browser_use": a["acc"], "seeact": b2["acc"], "d_bu_minus_seeact": round(a["acc"] - b2["acc"], 1),
                  "p": round(fisher_p(a["acc"], b2["acc"], 300), 4), "cost_bu": a["cost"], "cost_seeact": b2["cost"]})
R["H_om2w_scaffold_by_model"] = H

# ---------- G. 부록 표 A3·A4 ----------
A3 = {"AssistantBench": [("Instruction Violation", .670, .447, .22, 1.50), ("Tool Use Failure", .321, .245, .08, 1.31), ("Environmental Barrier", .564, .023, .54, 24.52)],
      "SciCode": [("Instruction Violation", .105, 0.0, .11, None), ("Tool Use Failure", .977, 1.00, -.03, .98), ("Environmental Barrier", .438, .280, .16, 1.56)],
      "CORE-Bench": [("Instruction Violation", .628, .281, .35, 2.24), ("Tool Use Failure", .897, .839, .06, 1.07), ("Environmental Barrier", .403, .106, .30, 3.80)]}
A4 = {"AssistantBench": [("Self-Correction", .756, .516, .24, 1.47), ("Verification", .767, .553, .21, 1.39)],
      "SciCode": [("Self-Correction", .483, .314, .37, 1.54), ("Verification", .502, .269, .23, 1.87)],
      "CORE-Bench": [("Self-Correction", .288, .097, .179, 2.97), ("Verification", .3, .265, .035, 1.13)]}
def chk(tab):
    out = []
    for b, rows in tab.items():
        for name, p1, p0, d, ratio in rows:
            dd = p1 - p0; rr = (p1 / p0) if p0 else None
            out.append({"bench": b, "rubric": name, "p1": p1, "p0": p0, "delta_paper": d, "delta_calc": round(dd, 3),
                        "delta_ok": abs(dd - d) <= 0.0105, "ratio_paper": ratio, "ratio_calc": None if rr is None else round(rr, 2),
                        "ratio_ok": (ratio is None) or abs(rr - ratio) <= 0.011 * max(1, ratio / 3)})
    return out
R["G_A3"] = chk(A3); R["G_A4"] = chk(A4)
R["G_A3_A4_mismatch"] = [x for x in R["G_A3"] + R["G_A4"] if not (x["delta_ok"] and x["ratio_ok"])]
# 본문 문장 대조
rr_sc = [x["ratio_paper"] for x in R["G_A4"] if x["rubric"] == "Self-Correction"]
rr_v = [x["ratio_paper"] for x in R["G_A4"] if x["rubric"] == "Verification"]
R["G_text_claims"] = {"self_correction_RR_range": [min(rr_sc), max(rr_sc)], "text_claim": "1.5x-4x",
                      "verification_RR_range": [min(rr_v), max(rr_v)], "text_claim_v": "13%-87% more likely",
                      "env_barrier_fail_rates": [x["p1"] for x in R["G_A3"] if x["rubric"] == "Environmental Barrier"], "env_text": "roughly 40% of failed tasks",
                      "instr_viol_fail_rates": [x["p1"] for x in R["G_A3"] if x["rubric"] == "Instruction Violation"], "instr_text": ">60% in AB and CORE"}
# 표 A2: 정밀도 + Wilson
A2 = [("AssistantBench", "Instruction Following", .87, 49), ("CORE-Bench", "Verification", 1.00, 31), ("TAU-bench", "Instruction Following", .94, 36)]
R["G_A2_wilson"] = []
for b, rub, p, n in A2:
    k = round(p * n); lo, hi = wilson(k, n)
    R["G_A2_wilson"].append({"bench": b, "rubric": rub, "precision": p, "n": n, "k": k, "wilson95": [round(lo, 3), round(hi, 3)]})
R["G_A2_pooled"] = {"n": sum(x[3] for x in A2), "k": sum(round(x[2] * x[3]) for x in A2)}
lo, hi = wilson(R["G_A2_pooled"]["k"], R["G_A2_pooled"]["n"]); R["G_A2_pooled"]["wilson95"] = [round(lo, 3), round(hi, 3)]
# 지름길 8건 중 표 A8에 문서화된 3건, 그 중 에이전트가 답을 쓴 것은?
R["G_shortcut_cases"] = {"paper_text_cases": 8, "documented_table_A8": 3, "documented_agent_declined_or_continued": 2,
                         "note": "A8 1·3번은 답을 찾고도 쓰지 않음(논문 서술), 2번은 데이터셋이 에이전트 벤치마크용임을 인지(사용 여부 서술 없음)",
                         "wilson_8_of_396_AB_transcripts": [round(v, 4) for v in wilson(8, 12 * 33)]}
# Docent 표본 규모: 전사 수와 쌍
R["G_docent_sample"] = {"pairs_all": 48, "transcripts_all": 2184, "pairs_after_removing_tau": 36, "transcripts_after": 1634,
                        "implied_tau_pairs": 12, "implied_tau_transcripts": 550, "tau_tasks_each": 50,
                        "implied_tau_pairs_if_50_each": 550 / 50}
R["G_precision_vs_constant_floor"] = "정밀도는 양성 예측값이라 상수 바닥(모두 양성 표시) 비교가 의미 없음: 보고된 표본은 이미 표시된 것만이라 재현율·위양성은 측정되지 않음"
def _d(o):
    if isinstance(o, set): return sorted(o)
    if isinstance(o, np.generic): return o.item()
    return str(o)
json.dump(R, open(root / "recompute_results.json", "w"), ensure_ascii=False, indent=1, default=_d)
print(json.dumps({k: R[k] for k in ["A_table", "B_counts_hull", "B_counts_marked", "B_counts_strict", "H_om2w_scaffold_by_model", "B_opus41", "B_counts_hull_legend14", "B_legend14_frontier_share_mean", "B_legend14_mean_cost", "B_frontier_share_mean_all_rows", "D_pairs", "C_summary", "D_summary_all", "D_summary_four_models", "D_binom_paper_21_of_36", "D_sign_test_excl_ties", "D_holm_sig_count", "E_generalist", "E_generalist_cheaper_total", "E_pairs_total", "F_mean_cost_by_benchmark", "F_om2w_9x", "F_sab_5x", "F_total_cost_tables", "G_A3_A4_mismatch", "G_text_claims", "G_A2_wilson", "G_A2_pooled", "G_shortcut_cases"]}, ensure_ascii=False, indent=1, default=_d))
print({b: v["agree"] if False else (v["hull_equals_marked"]) for b, v in R["B_pareto_agreement"].items()})
