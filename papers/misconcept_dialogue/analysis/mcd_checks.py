"""MisconceptDialogue 공개 결과 파일 재계산. 저장소 루트에서 실행:
  OMP_NUM_THREADS=1 python3 misconcept_dialogue/analysis/mcd_checks.py
data/results/ 아래에 저자 공개 결과 파일(MIT)이 있어야 한다. 결과는 analysis/mcd_checks_results.json.
API 호출, 모델 추론은 하지 않는다. 시나리오 군집(106개) 부트스트랩 B=2000.
"""
import json, math, itertools
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest, norm

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "results"
rng = np.random.default_rng(42)
B = 2000
J = lambda n: json.load(open(D / n))
out = {}

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - r) / d, 4), round((c + r) / d, 4)]

def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, binomtest(b, n, 0.5).pvalue)

def kappa(tab):  # tab=[[a,b],[c,d]] 행=A 양/음, 열=B 양/음
    (a, b), (c, d) = tab; n = a + b + c + d
    po = (a + d) / n; pa = (a + b) / n; pb = (a + c) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")

# ---------------------------------------------------------------- Exp.3
t1 = J("exp3_tier1.json"); t2 = J("exp3_tier2.json"); tt = J("exp3_three_tier.json")
key = lambda r: (r["scenario_id"], r["model"], r["strategy"])
t2m = {key(r): r for r in t2}
nm = {"Qwen-2.5-7B": "qwen-2.5-7b", "Llama-3.1-8B": "llama-3.1-8b", "Mistral-7B": "mistral-7b",
      "Phi-4": "phi-4", "Qwen3.5-9B": "qwen3.5-9b"}
med = {(r["scenario_id"], nm[r["model"]], r["strategy"]): r["medium"] for r in tt["per_scenario"]}
rows = []
for r in t1:
    k = key(r)
    rows.append(dict(sid=k[0], model=k[1], strat=k[2], typ=r["misconception_type"],
                     strict=bool(r["corrected_tier1"]), strict_old=bool(r["original_tier1"]),
                     judge=bool(t2m[k]["correct"]), judge_old=bool(t2m[k]["original_tier2"]), num=bool(med[k])))
assert len(rows) == 2250 and len(t2m) == 2250 and len(med) == 2250
A = {c: np.array([r[c] for r in rows]) for c in ["strict", "strict_old", "judge", "judge_old", "num"]}
sid = np.array([r["sid"] for r in rows]); scen = sorted(set(sid)); S = len(scen)
sidx = {s: np.where(sid == s)[0] for s in scen}
mod = np.array([r["model"] for r in rows]); strat = np.array([r["strat"] for r in rows]); typ = np.array([r["typ"] for r in rows])
e3 = {"n": 2250, "n_scenarios": S}
for c in A: e3[f"rsr_{c}"] = round(float(A[c].mean()), 4)
e3["per_model"] = {m: {c: round(float(A[c][mod == m].mean()), 4) for c in ["strict", "num", "judge"]} for m in sorted(set(mod))}
e3["per_model_judge_old"] = {m: round(float(A["judge_old"][mod == m].mean()), 4) for m in sorted(set(mod))}
s, j = A["strict"], A["judge"]
b = int((~s & j).sum()); c = int((s & ~j).sum())
e3["crosstab_strict_judge"] = {"both": int((s & j).sum()), "strict_fail_judge_pass": b, "strict_pass_judge_fail": c, "neither": int((~s & ~j).sum())}
e3["mcnemar_chi2"] = round((b - c) ** 2 / (b + c), 1); e3["mcnemar_exact_p"] = mcnemar_exact(b, c)
e3["taxonomy_strictfail_judgepass"] = {"also_numeric_pass": int((~s & j & A["num"]).sum()), "numeric_fail": int((~s & j & ~A["num"]).sum())}
e3["numeric_vs_strict"] = {"num_pass_strict_fail": int((A["num"] & ~s).sum()), "num_fail_strict_pass": int((~A["num"] & s).sum())}
def cl_boot(f, reps=B):
    v = []
    for _ in range(reps):
        ii = np.concatenate([sidx[scen[i]] for i in rng.integers(0, S, S)])
        v.append(f(ii))
    return [round(float(x), 2) for x in np.percentile(v, [2.5, 97.5])]
dd = lambda ii: 100 * (j[ii].mean() - s[ii].mean())
for c_ in ["strict", "num", "judge", "judge_old"]:
    e3[f"ci_cluster_{c_}"] = cl_boot(lambda ii, c_=c_: 100 * A[c_][ii].mean())
e3["gap_pp"] = round(float(dd(np.arange(2250))), 2)
e3["gap_ci_dialogue_boot"] = [round(float(x), 2) for x in np.percentile([dd(rng.integers(0, 2250, 2250)) for _ in range(B)], [2.5, 97.5])]
e3["gap_ci_scenario_cluster_boot"] = cl_boot(dd)
# 수정 전 파이프라인(저자 파일에 남은 stale 필드)과 비교
e3["gap_pp_prefix_stale"] = round(float(100 * (A["judge_old"].mean() - A["strict_old"].mean())), 2)
e3["gap_pp_fixed_strict_old_judge"] = round(float(100 * (A["judge_old"].mean() - s.mean())), 2)
e3["flip_judge_old_to_new"] = {"fail_to_pass": int((~A["judge_old"] & j).sum()), "pass_to_fail": int((A["judge_old"] & ~j).sum())}
e3["flip_strict_old_to_new"] = {"fail_to_pass": int((~A["strict_old"] & s).sum()), "pass_to_fail": int((A["strict_old"] & ~s).sum())}
# 유형, 전략
e3["judge_by_type"] = {t: round(float(j[typ == t].mean()), 4) for t in ["conceptual", "procedural", "factual"]}
e3["strict_by_type"] = {t: round(float(s[typ == t].mean()), 4) for t in ["conceptual", "procedural", "factual"]}
strs = sorted(set(strat))
e3["judge_by_strategy"] = {t: round(float(j[strat == t].mean()), 4) for t in strs}
e3["strict_by_strategy"] = {t: round(float(s[strat == t].mean()), 4) for t in strs}
e3["strategy_spread_pp_judge"] = round(100 * (max(e3["judge_by_strategy"].values()) - min(e3["judge_by_strategy"].values())), 2)
# 전략 간 최대-최소 분포: 전략 라벨을 시나리오 내에서 섞은 순열 귀무분포(시나리오 난이도 고정)
def spread(lbl):
    return 100 * (max(j[lbl == t].mean() for t in strs) - min(j[lbl == t].mean() for t in strs))
obs = spread(strat); null = []
for _ in range(1000):
    lbl = strat.copy()
    for s_ in scen:
        ii = sidx[s_]; lbl[ii] = rng.permutation(lbl[ii])
    null.append(spread(lbl))
e3["strategy_spread_perm_null"] = {"obs_pp": round(float(obs), 2), "null_mean_pp": round(float(np.mean(null)), 2),
                                    "null_p95_pp": round(float(np.percentile(null, 95)), 2), "p": round(float((np.array(null) >= obs).mean()), 3)}
cells = defaultdict(list)
for r in rows: cells[(r["strat"], r["typ"])].append(r["sid"])
e3["scenarios_per_cell"] = {"min": min(len(set(v)) for v in cells.values()), "max": max(len(set(v)) for v in cells.values())}
out["exp3"] = e3

# ---------------------------------------------------------------- Exp.4
u1 = J("exp4_tier1.json"); u2 = J("exp4_tier2.json")
k4 = lambda r: (r["scenario_id"], r["model"], r["condition"])
u1m = {k4(r): r for r in u1}
CO = ["C1", "C2", "C3", "C3_5", "C4", "B1"]
sc4 = sorted({r["scenario_id"] for r in u2}); S4 = len(sc4); si4 = {s_: i for i, s_ in enumerate(sc4)}
M = sorted({r["model"] for r in u2})
Y = np.full((6, len(M), S4), np.nan); Yold = Y.copy(); Ys = Y.copy()
for r in u2:
    ci = CO.index(r["condition"]); mi = M.index(r["model"]); k = si4[r["scenario_id"]]
    Y[ci, mi, k] = bool(r["correct"]); Yold[ci, mi, k] = bool(r["original_tier2"])
    Ys[ci, mi, k] = bool(u1m[k4(r)]["corrected_tier1"])
assert not np.isnan(Y).any()
e4 = {"n_per_condition": int(Y.shape[1] * Y.shape[2]), "n_scenarios": S4, "models": M}
e4["rsr_judge"] = {c: round(float(Y[i].mean()), 4) for i, c in enumerate(CO)}
e4["rsr_judge_prefix_stale"] = {c: round(float(Yold[i].mean()), 4) for i, c in enumerate(CO)}
e4["rsr_strict"] = {c: round(float(Ys[i].mean()), 4) for i, c in enumerate(CO)}
e4["per_model_judge"] = {c: {m: round(float(Y[i, mi].mean()), 3) for mi, m in enumerate(M)} for i, c in enumerate(CO)}
e4["spread_pp"] = {"judge": round(100 * float(Y.mean((1, 2)).max() - Y.mean((1, 2)).min()), 2), "strict": round(100 * float(Ys.mean((1, 2)).max() - Ys.mean((1, 2)).min()), 2)}
# 시나리오 군집 부트스트랩: 시나리오를 뽑으면 5모델 모두 따라옴
idx = rng.integers(0, S4, (B, S4))
pairs = list(itertools.combinations(range(6), 2)); pr = []
for a_, b_ in pairs:
    x, y = Y[a_], Y[b_]
    n_ab = int(((x == 1) & (y == 0)).sum()); n_ba = int(((x == 0) & (y == 1)).sum())
    d = (x - y).mean(0)  # 시나리오별 5모델 평균 차이
    diff = float(d.mean()) * 100
    boot = d[idx].mean(1) * 100
    se_cl = float(boot.std()); n = x.size
    se_naive = 100 * math.sqrt(n_ab + n_ba - (n_ab - n_ba) ** 2 / n) / n  # 짝 비교 표준오차
    ci90 = np.percentile(boot, [5, 95]); ci95 = np.percentile(boot, [2.5, 97.5])
    def tost(delta):  # 군집 SE 기반 정규 근사
        z1 = (diff + delta) / se_cl; z2 = (delta - diff) / se_cl
        return float(max(1 - norm.cdf(z1), 1 - norm.cdf(z2)))
    pr.append(dict(pair=f"{CO[a_]} vs {CO[b_]}", diff_pp=round(diff, 2), a_only=n_ab, b_only=n_ba,
                   mcnemar_p=mcnemar_exact(n_ab, n_ba), se_naive=round(se_naive, 2), se_cluster=round(se_cl, 2),
                   ci95_cluster=[round(float(v), 2) for v in ci95], ci90_cluster=[round(float(v), 2) for v in ci90],
                   tost5_p=round(tost(5), 4), tost10_p=round(tost(10), 4)))
ps = np.array([p["mcnemar_p"] for p in pr]); order = np.argsort(ps); holm = np.empty(15); run = 0
for r_, i in enumerate(order):
    run = max(run, min(1, (15 - r_) * ps[i])); holm[i] = run
for p, h in zip(pr, holm): p["holm_p"] = round(float(h), 4)
e4["pairwise"] = pr
e4["cluster_se_over_naive_se"] = {"median": round(float(np.median([p["se_cluster"] / p["se_naive"] for p in pr])), 2),
                                    "min": round(min(p["se_cluster"] / p["se_naive"] for p in pr), 2),
                                    "max": round(max(p["se_cluster"] / p["se_naive"] for p in pr), 2)}
e4["n_tost5_equiv_cluster"] = int(sum(p["tost5_p"] < 0.05 for p in pr)); e4["n_tost10_equiv_cluster"] = int(sum(p["tost10_p"] < 0.05 for p in pr))
# 같은 시나리오·모델에서 조건 간 일치율, 시나리오 난이도
e4["scenario_mean_rsr_sd"] = round(float(Y.mean((0, 1)).std()), 3)
e4["all_conditions_all_pass_share"] = round(float((Y.min(0) == 1).mean()), 3)
e4["all_conditions_all_fail_share"] = round(float((Y.max(0) == 0).mean()), 3)
out["exp4"] = e4

# ---------------------------------------------------------------- 오진 대조(C_wrong)와 강조 변형: 요약 파일의 짝 개수로 2x2 복원
cw = J("c_wrong_summary.json"); em = J("emph_summary.json")
def from_summary(nt, nb, st, sb, dt_only, db_only, n=530):
    both = st - dt_only; assert both == sb - db_only, (both, sb - db_only)
    return dict(n=n, test_success=st, base_success=sb, test_only=dt_only, base_only=db_only, both=both, neither=n - both - dt_only - db_only)
def analyze(t, scale_cl, name):
    n = t["n"]; b_, c_ = t["test_only"], t["base_only"]; d = (b_ - c_) / n * 100
    se = 100 * math.sqrt(b_ + c_ - (b_ - c_) ** 2 / n) / n
    res = dict(name=name, **t, diff_pp=round(d, 2), mcnemar_exact_p=round(mcnemar_exact(b_, c_), 4), se_naive_pp=round(se, 2),
               ci95_naive=[round(d - 1.96 * se, 2), round(d + 1.96 * se, 2)])
    for sc_, tag in [(1.0, "naive"), (scale_cl, "cluster_scaled")]:
        s_ = se * sc_
        res[f"ci90_{tag}"] = [round(d - 1.645 * s_, 2), round(d + 1.645 * s_, 2)]
        for delta in (5, 10):
            res[f"tost{delta}_p_{tag}"] = round(float(max(1 - norm.cdf((d + delta) / s_), 1 - norm.cdf((delta - d) / s_))), 4)
        res[f"mde80_pp_{tag}"] = round(2.8 * s_, 2)
    return res
sc = e4["cluster_se_over_naive_se"]["median"]
w = cw["paired_stats"]["vs_C2"]
tw = from_summary(530, 530, w["c_wrong_success"], w["baseline_success"], w["discordant_cwrong_success_baseline_fail"], w["discordant_cwrong_fail_baseline_success"])
w2 = cw["paired_stats"]["vs_B1"]
tw2 = from_summary(530, 530, w2["c_wrong_success"], w2["baseline_success"], w2["discordant_cwrong_success_baseline_fail"], w2["discordant_cwrong_fail_baseline_success"])
pe = em["primary_contrast_wrong_vs_gold_under_emphasis"]
te = from_summary(530, 530, round(em["rsr_wrong_emph"] * 530), round(em["rsr_gold_emph"] * 530), pe["discordant_test_success_base_fail"], pe["discordant_test_fail_base_success"])
g = em["context_gold_emph_vs_orig_c2"]
tg = from_summary(530, 530, round(g["test_rsr"] * 530), round(g["baseline_rsr"] * 530), g["discordant_test_success_base_fail"], g["discordant_test_fail_base_success"])
out["wrong_diagnosis"] = {
    "cluster_scale_used": sc,
    "wrong_vs_gold_C2": analyze(tw, sc, "wrong - gold (C2)"),
    "wrong_vs_direct_B1": analyze(tw2, sc, "wrong - direct (B1)"),
    "wrong_vs_gold_emphasis": analyze(te, sc, "wrong_emph - gold_emph"),
    "gold_emph_vs_gold_C2": analyze(tg, sc, "gold_emph - gold_C2"),
    "per_model_wrong": {m: v["tier2"] for m, v in cw["per_model"].items()},
    "per_model_gold_C2": {m: round(float(Y[1, M.index(m)].mean()), 4) for m in M},
    "per_model_gold_emph": {m: v["tier2"] for m, v in em["per_model_gold_emph"].items()},
    "per_model_wrong_emph": {m: v["tier2"] for m, v in em["per_model_wrong_emph"].items()},
}
# 모델별 wrong - gold (n=106, 모델 5개이므로 모델별 이질성만 기술)
out["wrong_diagnosis"]["per_model_diff_pp"] = {m: round(100 * (cw["per_model"][m]["tier2"] - float(Y[1, M.index(m)].mean())), 1) for m in M}

# ---------------------------------------------------------------- 오진 라벨의 그럴듯함: 시나리오 은행에서 주제 일치율
wm = J("wrong_diagnosis_mapping.json"); sb = {x["id"]: x for x in J("exp3v2_scenario_bank.json")}
same_topic = sum(1 for k, v in wm.items() if sb[k]["topic"] and sb[k]["topic"] == sb[v["wrong_scenario_id"]]["topic"])
nt = sum(1 for k, v in wm.items() if sb[k]["topic"])
out["wrong_label_plausibility"] = {"n": len(wm), "same_topic_exact": same_topic, "n_with_topic_field": nt,
    "same_type": sum(1 for v in wm.values() if v["type"] == sb[v["wrong_scenario_id"]]["misconception_type"]),
    "distinct_wrong_scenarios": len({v["wrong_scenario_id"] for v in wm.values()})}

# ---------------------------------------------------------------- 사람 평가: 요약 수치에서 2x2 복원, κ 부트스트랩 구간
def rec(n, hp, jp, agree):
    dis = round(n * (1 - agree)); a = (hp + jp - dis) // 2
    return [[a, hp - a], [jp - a, n - hp - jp + a]]
def kboot(tab, reps=B):
    a, b_, c_, d_ = tab[0][0], tab[0][1], tab[1][0], tab[1][1]
    p = np.array([a, b_, c_, d_]) / (a + b_ + c_ + d_); n = a + b_ + c_ + d_
    ks = []
    for _ in range(reps):
        x = rng.multinomial(n, p); ks.append(kappa([[x[0], x[1]], [x[2], x[3]]]))
    ks = np.array(ks); ks = ks[~np.isnan(ks)]
    return [round(float(v), 3) for v in np.percentile(ks, [2.5, 97.5])]
H = {}
for name, (hp, jp, ag) in {"clean_GPT5mini": (88, 89, .97), "clean_strict": (88, 52, .60), "borderline_GPT5mini": (75, 73, .90)}.items():
    t_ = rec(100, hp, jp, ag); H[name] = dict(table=t_, kappa=round(kappa(t_), 3), kappa_ci95=kboot(t_), agree=ag,
        always_pass_agree=hp / 100, human_pass=hp, judge_pass=jp)
out["human_eval"] = H
out["human_eval_note"] = "집계 파일에 문항별 판정 연결이 없어 표 5의 한계 분포로 2x2를 복원했다(κ는 표와 일치)."


# ---------------------------------------------------------------- 인쇄된 표의 정수 가능성(GRIM): 결과 파일이 없는 Exp.1·2
def grim(vals, n, nd=3):
    bad = []
    for v in vals:
        ok = any(round(k / n, nd) == round(v, nd) for k in range(n + 1))
        if not ok: bad.append(v)
    return bad
T2 = [0.359, 0.291, 0.355, 0.355, 0.377, 0.077, 0.241, 0.214, 0.232, 0.255, 0.291, 0.273, 0.286, 0.236, 0.332,
      0.436, 0.441, 0.423, 0.400, 0.477, 0.545, 0.473, 0.509, 0.459, 0.518]
T1acc = {300: [0.553, 0.633, 0.863, 0.193, 0.350, 0.390, 0.610, 0.707, 0.770, 0.627, 0.743, 0.853, 0.487, 0.540, 0.747],
         2262: [0.509, 0.435, 0.320, 0.630, 0.468, 0.499, 0.442, 0.365, 0.335, 0.348, 0.325, 0.302, 0.445, 0.404, 0.292],
         419: [0.442, 0.652, 0.823, 0.150, 0.439, 0.489, 0.463, 0.570, 0.628, 0.017, 0.217, 0.327, 0.021, 0.169, 0.253]}
out["grim"] = {"table2_n220_inconsistent": grim(T2, 220), **{f"table1_acc_n{n}_inconsistent": grim(v, n) for n, v in T1acc.items()}}

json.dump(out, open(ROOT / "analysis" / "mcd_checks_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ["exp3"]}, ensure_ascii=False, indent=1)[:6000])
