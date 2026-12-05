"""validation_evidence 재계산: Zenodo 공개 rollouts.jsonl, tasks.jsonl로 표 4·6·7과 본문 수치를 다시 셉니다.

- 입력: ../data/rollouts.jsonl, ../data/tasks.jsonl (CC BY 4.0, Zenodo 10.5281/zenodo.21642576)
- events.jsonl(89 MB)은 파일당 50 MB 상한 때문에 받지 않았으므로 표 3(역할 분포)은 롤아웃 합계로만 부분 점검합니다.
- 모델 호출 없음, 순수 numpy/scipy. 결과는 recount_results.json.
"""
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
R = [json.loads(l) for l in open(os.path.join(DATA, "rollouts.jsonl"))]
T = [json.loads(l) for l in open(os.path.join(DATA, "tasks.jsonl"))]
out = {}
rng = np.random.default_rng(20261205)

ARMS = ["baseline", "static_reminder", "bug_contrast_feedback"]
STRATA = ["clean_verified", "recent_lower_contamination_risk"]


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


def sel(exp, scaffold=None):
    return [r for r in R if r["experiment"] == exp and r["status"] == "complete"
            and (scaffold is None or r["scaffold_id"] == scaffold)]


C = sel("confirmatory")
out["n_confirmatory_complete"] = len(C)
out["n_confirmatory_missing"] = sum(1 for r in R if r["experiment"] == "confirmatory" and r["status"] != "complete")
out["experiments"] = dict(Counter((r["experiment"], r["status"]) for r in R).most_common()) and {
    f"{k[0]}|{k[1]}": v for k, v in Counter((r["experiment"], r["status"]) for r in R).items()}

# --- 표 4: 팔별 비율 + Wilson
tab4 = {}
for a in ARMS:
    rows = [r for r in C if r["arm"] == a]
    n = len(rows)
    d = {"n": n}
    for key in ["EIC", "bd_any", "official_resolved", "no_machine_verifiable_positive_closure"]:
        k = sum(r[key] for r in rows)
        d[key] = {"k": k, "pct": round(100 * k / n, 2), "wilson95": wilson(k, n)}
    d["feedback_reached_pct"] = round(100 * sum((r["feedback_delivered_count"] or 0) > 0 for r in rows) / n, 1)
    d["mean_machine_events"] = round(float(np.mean([r["machine_event_count"] for r in rows])), 2)
    tab4[a] = d
out["table4_arm_rates"] = tab4

# --- 롤아웃 합계로 표 3 부분 점검
out["event_sums_confirmatory"] = {
    "machine_event_count": sum(r["machine_event_count"] for r in C),
    "mv_positive_count": sum(r["mv_positive_count"] for r in C),
    "bd_event_count": sum(r["bd_event_count"] for r in C),
    "paper_table3": {"retained": 3730, "positive_comparable": 2548, "not_comparable": 370,
                     "ga_plus_cs": 1007 + 370, "positive_comparable_plus_not_comparable": 2548 + 370},
}
# bd_any 일관성
out["bd_any_consistency"] = {
    "bd_any_eq_(bd_event_count>0)": all((r["bd_any"] == 1) == (r["bd_event_count"] > 0) for r in C),
    "ga_or_cs_any_vs_bd_any_mismatch": sum(1 for r in C if (r["gold_aligned_any"] or r["candidate_specific_or_misaligned_any"]) != bool(r["bd_any"])),
    "EIC_implies_bd0_and_mv>0": all((r["EIC"] == 0) or (r["bd_any"] == 0 and r["mv_positive_count"] > 0) for r in C),
}

# --- 과제 단위 짝 추정량 (등가중 두 층, Welch/Satterthwaite)
task_stratum = {t["instance_id"]: t["stratum"] for t in T if t["experiment"] == "confirmatory" and t["final_selected"]}
task_repo = {r["instance_id"]: r["repo"] for r in C}


def per_task_rates(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r["instance_id"]].append(r[key])
    return {k: float(np.mean(v)) for k, v in d.items()}


def contrast(rows, a, b, key, strata_of, return_diffs=False):
    ra = per_task_rates([r for r in rows if r["arm"] == a], key)
    rb = per_task_rates([r for r in rows if r["arm"] == b], key)
    diffs = {t: 100 * (ra[t] - rb[t]) for t in ra if t in rb}
    by = {s: np.array([v for t, v in diffs.items() if strata_of[t] == s]) for s in STRATA}
    ms = [x.mean() for x in by.values()]
    vs = [x.var(ddof=1) / len(x) for x in by.values()]
    est = (ms[0] + ms[1]) / 2
    se2 = (vs[0] + vs[1]) / 4
    se = math.sqrt(se2)
    df = se2 ** 2 / (((vs[0] / 4) ** 2) / (len(by[STRATA[0]]) - 1) + ((vs[1] / 4) ** 2) / (len(by[STRATA[1]]) - 1))
    tq = stats.t.ppf(0.975, df)
    p = 2 * stats.t.sf(abs(est / se), df)
    res = {"n_tasks": len(diffs), "diff_pp": round(est, 2), "ci95": [round(est - tq * se, 2), round(est + tq * se, 2)],
           "p": float(f"{p:.2g}"), "df": round(df, 1)}
    return (res, diffs) if return_diffs else res


strat = task_stratum
out["table4_contrasts"] = {}
store = {}
for key in ["EIC", "bd_any", "official_resolved", "no_machine_verifiable_positive_closure"]:
    for a, b, name in [("bug_contrast_feedback", "static_reminder", "BCF-Static"),
                       ("static_reminder", "baseline", "Static-Baseline"),
                       ("bug_contrast_feedback", "baseline", "BCF-Baseline")]:
        res, diffs = contrast(C, a, b, key, strat, True)
        out["table4_contrasts"][f"{key}|{name}"] = res
        store[(key, name)] = diffs

# 부호 검정 (EIC·bd, BCF-Static)
for key in ["EIC", "bd_any"]:
    dd = store[(key, "BCF-Static")]
    fav = sum(1 for v in dd.values() if (v < 0 if key == "EIC" else v > 0))
    unf = sum(1 for v in dd.values() if (v > 0 if key == "EIC" else v < 0))
    tie = len(dd) - fav - unf
    p = stats.binomtest(fav, fav + unf, 0.5).pvalue
    out.setdefault("sign_tests", {})[key] = {"favourable": fav, "unfavourable": unf, "ties": tie, "p": float(f"{p:.2g}")}

# 완전 쌍 100과제, leave-one-repo-out
_cnt = Counter((r["instance_id"], r["arm"]) for r in C)
full = [t for t in set(r["instance_id"] for r in C)
        if _cnt[(t, "static_reminder")] == 2 and _cnt[(t, "bug_contrast_feedback")] == 2]
out["complete_pairs_tasks_both_intervention_arms"] = len(full)
Cfull = [r for r in C if r["instance_id"] in set(full)]
out["complete_pairs_EIC_BCF-Static"] = contrast(Cfull, "bug_contrast_feedback", "static_reminder", "EIC", strat)
out["complete_pairs_bd_BCF-Static"] = contrast(Cfull, "bug_contrast_feedback", "static_reminder", "bd_any", strat)
repos = sorted(set(task_repo.values()))
fav = 0
vals = []
for rp in repos:
    sub = [r for r in C if r["repo"] != rp]
    c = contrast(sub, "bug_contrast_feedback", "static_reminder", "EIC", strat)
    vals.append(c["diff_pp"])
    fav += c["diff_pp"] < 0
out["leave_one_repo_out_EIC"] = {"repos": len(repos), "favourable": int(fav), "min": min(vals), "max": max(vals)}

# 과제 부트스트랩: BCF-Static EIC, 분해 비율 = (Static-Base)/(BCF-Base)
tasks = sorted(set(r["instance_id"] for r in C))
rate = {(a, k): per_task_rates([r for r in C if r["arm"] == a], k) for a in ARMS for k in ["EIC", "official_resolved"]}


def boot_stat(sample, key="EIC"):
    # sample: 과제 id 리스트(복원 추출). 층별 등가중 평균 차
    res = {}
    for name, (a, b) in {"BCF-Static": (ARMS[2], ARMS[1]), "Static-Base": (ARMS[1], ARMS[0]), "BCF-Base": (ARMS[2], ARMS[0])}.items():
        ms = []
        for s in STRATA:
            v = [100 * (rate[(a, key)][t] - rate[(b, key)][t]) for t in sample if strat[t] == s and t in rate[(a, key)] and t in rate[(b, key)]]
            ms.append(np.mean(v))
        res[name] = (ms[0] + ms[1]) / 2
    return res


byst = {s: [t for t in tasks if strat[t] == s] for s in STRATA}
B = 4000
bs = defaultdict(list)
for _ in range(B):
    smp = []
    for s in STRATA:
        smp += list(rng.choice(byst[s], len(byst[s]), replace=True))
    r_ = boot_stat(smp)
    for k, v in r_.items():
        bs[k].append(v)
    bs["share"].append(r_["Static-Base"] / r_["BCF-Base"] if abs(r_["BCF-Base"]) > 1e-9 else np.nan)
pt = boot_stat(tasks)
out["task_bootstrap_EIC"] = {
    "draws": B,
    **{k: {"point": round(pt[k], 2), "ci95": [round(float(np.percentile(bs[k], 2.5)), 2), round(float(np.percentile(bs[k], 97.5)), 2)]} for k in pt},
    "reminder_share_of_BCF_vs_baseline": {"point": round(pt["Static-Base"] / pt["BCF-Base"], 3),
                                          "ci95": [round(float(np.nanpercentile(bs["share"], 2.5)), 3), round(float(np.nanpercentile(bs["share"], 97.5)), 3)]},
}

# --- EIC와 공식 해결 (RQ2의 직접 확인; 연관일 뿐)
def ctab(rows):
    e1r = sum(1 for r in rows if r["EIC"] == 1 and r["official_resolved"] == 1)
    e1u = sum(1 for r in rows if r["EIC"] == 1 and r["official_resolved"] == 0)
    e0r = sum(1 for r in rows if r["EIC"] == 0 and r["official_resolved"] == 1)
    e0u = sum(1 for r in rows if r["EIC"] == 0 and r["official_resolved"] == 0)
    return e1r, e1u, e0r, e0u


for name, rows in [("all_643", C), ("baseline", [r for r in C if r["arm"] == "baseline"]),
                   ("has_positive_mv_only", [r for r in C if r["mv_positive_count"] > 0])]:
    e1r, e1u, e0r, e0u = ctab(rows)
    odds, p = stats.fisher_exact([[e1r, e1u], [e0r, e0u]])
    out.setdefault("EIC_vs_resolved", {})[name] = {
        "EIC&resolved": e1r, "EIC&unresolved": e1u, "nonEIC&resolved": e0r, "nonEIC&unresolved": e0u,
        "resolved_pct_EIC": round(100 * e1r / (e1r + e1u), 1), "resolved_pct_nonEIC": round(100 * e0r / (e0r + e0u), 1),
        "wilson_EIC": wilson(e1r, e1r + e1u), "wilson_nonEIC": wilson(e0r, e0r + e0u), "fisher_p": float(f"{p:.2g}")}
# 과제 내(같은 과제 안) 비교: 같은 과제에서 EIC인 롤아웃과 아닌 롤아웃의 해결, Mantel-Haenszel 오즈비
num = den = 0.0
disc = [0, 0]
bytask = defaultdict(list)
for r in C:
    bytask[r["instance_id"]].append(r)
for t, rr in bytask.items():
    a = sum(1 for r in rr if r["EIC"] == 1 and r["official_resolved"] == 1)
    b = sum(1 for r in rr if r["EIC"] == 1 and r["official_resolved"] == 0)
    c = sum(1 for r in rr if r["EIC"] == 0 and r["official_resolved"] == 1)
    d = sum(1 for r in rr if r["EIC"] == 0 and r["official_resolved"] == 0)
    n = a + b + c + d
    num += a * d / n
    den += b * c / n
out["EIC_vs_resolved"]["mantel_haenszel_OR_within_task"] = round(num / den, 3)


def within_task_gap(task_list):
    g = []
    for t in task_list:
        rr = bytask[t]
        e = [r["official_resolved"] for r in rr if r["EIC"] == 1]
        n_ = [r["official_resolved"] for r in rr if r["EIC"] == 0]
        if e and n_:
            g.append(100 * (np.mean(e) - np.mean(n_)))
    return g


_tl = list(bytask)
_g = within_task_gap(_tl)
_bs = [np.mean(within_task_gap(list(rng.choice(_tl, len(_tl), replace=True)))) for _ in range(3000)]
out["EIC_vs_resolved"]["within_task_gap_resolved_EIC_minus_nonEIC_pp"] = {
    "tasks_with_both_types": len(_g), "mean_pp": round(float(np.mean(_g)), 2),
    "task_bootstrap95": [round(float(np.percentile(_bs, 2.5)), 2), round(float(np.percentile(_bs, 97.5)), 2)]}
out["EIC_vs_resolved"]["unresolved_total"] = sum(1 for r in C if r["official_resolved"] == 0)
out["EIC_vs_resolved"]["share_of_unresolved_that_are_EIC_pct"] = round(100 * out["EIC_vs_resolved"]["all_643"]["EIC&unresolved"] / out["EIC_vs_resolved"]["unresolved_total"], 1)
# 상수 예측 Brier (RQ2 보조): 논문 covariates-only 0.231, 증거 포함 0.203
pr = np.mean([r["official_resolved"] for r in C])
out["brier_constant_prediction"] = {"resolved_rate": round(float(pr), 4), "brier": round(float(pr * (1 - pr)), 4),
                                    "paper_covariates_only": 0.231, "paper_with_evidence": 0.203}

# --- 복제 실험 (표 6)
reps = {}
for name, exp, sc in [("scaffold(PEV)", "scaffold_replication", "plan_execute_verify_v1"),
                      ("second_model(terra)", "second_model_replication", "free_tool_loop_v1")]:
    rows = sel(exp, sc)
    ids = sorted(set(r["instance_id"] for r in rows))
    st2 = {t["instance_id"]: t["stratum"] for t in T if t["experiment"] == exp}
    d = {"tasks": len(ids)}
    for a in ARMS:
        rr = [r for r in rows if r["arm"] == a]
        d[a] = {"n": len(rr), "EIC_pct": round(100 * sum(r["EIC"] for r in rr) / len(rr), 1),
                "bd_pct": round(100 * sum(r["bd_any"] for r in rr) / len(rr), 1),
                "EIC_k": sum(r["EIC"] for r in rr)}
    for key in ["EIC", "bd_any"]:
        d[f"BCF-Static|{key}"] = contrast(rows, "bug_contrast_feedback", "static_reminder", key, st2)
        d[f"Static-Baseline|{key}"] = contrast(rows, "static_reminder", "baseline", key, st2)
    # 같은 20과제의 확증 실험 값 (sol)
    sub = [r for r in C if r["instance_id"] in set(ids)]
    d["confirmatory_same_tasks_baseline_EIC_pct"] = round(100 * sum(r["EIC"] for r in sub if r["arm"] == "baseline") / sum(1 for r in sub if r["arm"] == "baseline"), 1)
    d["confirmatory_same_tasks_BCF-Static_EIC"] = contrast(sub, "bug_contrast_feedback", "static_reminder", "EIC", st2)
    reps[name] = d
out["table6_replications"] = reps
# terra 대 sol 기준선 EIC (같은 과제, 롤아웃 단위 Fisher, 과제 군집 무시)
t_rows = [r for r in sel("second_model_replication", "free_tool_loop_v1") if r["arm"] == "baseline"]
ids = set(r["instance_id"] for r in t_rows)
s_rows = [r for r in C if r["arm"] == "baseline" and r["instance_id"] in ids]
ka, kb = sum(r["EIC"] for r in t_rows), sum(r["EIC"] for r in s_rows)
odds, p = stats.fisher_exact([[ka, len(t_rows) - ka], [kb, len(s_rows) - kb]])
out["terra_vs_sol_baseline_EIC"] = {"terra": f"{ka}/{len(t_rows)}", "sol": f"{kb}/{len(s_rows)}",
                                    "wilson_terra": wilson(ka, len(t_rows)), "wilson_sol": wilson(kb, len(s_rows)),
                                    "fisher_p_rollout_level": float(f"{p:.2g}")}

# 파일럿 포함 여부
out["pilot_rollouts_in_release"] = {k: v for k, v in Counter((r["experiment"]) for r in R).items()}

# 토큰/응답
for a in ARMS:
    rr = [r for r in C if r["arm"] == a]
    out.setdefault("tokens_mean", {})[a] = {"total_k": round(float(np.mean([r["tokens"]["total"] for r in rr])) / 1000, 1),
                                           "responses": round(float(np.mean([r["tokens"]["response_count"] for r in rr])), 1)}
# 정지 이유
out["stop_reason_confirmatory"] = dict(Counter(r["stop_reason"] for r in C))

json.dump(out, open(os.path.join(HERE, "recount_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
