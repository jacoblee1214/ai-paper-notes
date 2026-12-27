"""PCRR 공개 결과 파일(HF 아티팩트) 재계산. 저장소 루트에서 실행:
  OMP_NUM_THREADS=1 python3 regression_recovery/analysis/pcrr_checks.py
data/pcrr-artifact/ 아래에 공개 아티팩트가 있어야 한다. 결과는 analysis/pcrr_checks_results.json.
"""
import json, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest, fisher_exact

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "data" / "pcrr-artifact"
rng = np.random.default_rng(42)

q = pd.read_csv(A / "results/recovery_results_67.csv")
g = pd.read_csv(A / "results/gemini_flash_anchored_full67_results.csv")
m = pd.read_csv(A / "results/minimax_m2_5_anchored_results.csv")
man = pd.read_csv(A / "data/pcrr_v1_manifest.csv")
iss = man.set_index("pcrr_id").instance_id

def norm(df, G, EA):
    df = df.copy(); df["arm"] = df.strategy.map({G: "G", EA: "EA"})
    return df.pivot(index="pcrr_id", columns="arm", values="outcome").reindex(man.pcrr_id)
O = {"Qwen": norm(q, "generic", "recovery_v2"), "Gemini": norm(g, "gemini_generic", "gemini_recovery_v2"),
     "MiniMax": norm(m, "minimax_generic", "minimax_recovery_v2")}
CATS = ["SUCCESS", "TARGET_ONLY", "REGRESSION_ONLY", "FAIL", "INVALID"]
res = {"n_states": len(man), "n_issues": int(iss.nunique())}

def metr(o):
    return {"Recovery@1": (o == "SUCCESS"), "TFP": o.isin(["SUCCESS", "TARGET_ONLY"]),
            "RRR": o.isin(["SUCCESS", "REGRESSION_ONLY"]), "Validity": (o != "INVALID")}

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - r) / d, (c + r) / d]

def mcnemar(a, b):  # a,b bool arrays (G, EA)
    n10 = int((a & ~b).sum()); n01 = int((~a & b).sum()); n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, binomtest(n01, n, 0.5).pvalue)
    return {"both": int((a & b).sum()), "G_only": n10, "EA_only": n01, "neither": int((~a & ~b).sum()), "p": p}

def clus_boot(a, b, ids, B=10000):
    # 이슈 군집 부트스트랩: 이슈를 복원추출, 평균 차(EA-G)의 백분위 95% 구간
    u = np.unique(ids); idx = {x: np.where(ids == x)[0] for x in u}
    d = (b.astype(float) - a.astype(float))
    sums = np.array([d[idx[x]].sum() for x in u]); cnt = np.array([len(idx[x]) for x in u])
    s = rng.integers(0, len(u), size=(B, len(u)))
    est = sums[s].sum(1) / cnt[s].sum(1)
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]

ids = iss.reindex(man.pcrr_id).values
res["table"] = {}; res["paired"] = {}
for name, o in O.items():
    for arm in ["G", "EA"]:
        x = o[arm]; ms = metr(x)
        res["table"][f"{name}_{arm}"] = {
            "counts": {c: int((x == c).sum()) for c in CATS},
            **{k: {"k": int(v.sum()), "pct": round(100 * v.mean(), 1), "wilson": [round(100 * t, 1) for t in wilson(int(v.sum()), 67)]} for k, v in ms.items()},
            "Recovery@1_given_valid": round(100 * (x == "SUCCESS").sum() / (x != "INVALID").sum(), 1)}
    mg, me = metr(o["G"]), metr(o["EA"])
    res["paired"][name] = {k: {**mcnemar(mg[k].values, me[k].values), "diff_pp": round(100 * (me[k].mean() - mg[k].mean()), 1),
                               "cluster_ci_pp": [round(100 * t, 1) for t in clus_boot(mg[k].values, me[k].values, ids)]} for k in mg}
# Holm: Recovery@1 세 모델, 그리고 12개 (모델 3 x 지표 4) 전체
def holm(ps):
    order = np.argsort(ps); m_ = len(ps); adj = np.empty(m_); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m_ - r) * ps[i])); adj[i] = run
    return adj
ps = [res["paired"][n]["Recovery@1"]["p"] for n in O]
res["holm_recovery3"] = dict(zip(O, [round(float(x), 4) for x in holm(np.array(ps))]))
keys = [(n, k) for n in O for k in ["Recovery@1", "TFP", "RRR", "Validity"]]
ap = holm(np.array([res["paired"][n][k]["p"] for n, k in keys]))
res["holm_all12"] = {f"{n}/{k}": round(float(a), 4) for (n, k), a in zip(keys, ap)}

# "RRR는 세 모델 모두 증가" 주장: 순증가가 같을 때 가장 유리한 불일치 구성(G만 0건)의 정확 p
res["rrr_best_case_p"] = {n: {"net_states": int(round(67 * res["paired"][n]["RRR"]["diff_pp"] / 100)),
                              "min_p_if_no_reverse": float(2 * 0.5 ** int(round(67 * res["paired"][n]["RRR"]["diff_pp"] / 100)))} for n in O}
res["rrr_observed_discordant"] = {n: {k: res["paired"][n]["RRR"][k] for k in ["G_only", "EA_only", "p"]} for n in O}

# TFP/RRR 비대칭: 유효 편집 조건부와 무편집(그대로 두기) 기준
asym = {}
for name, o in O.items():
    for arm in ["G", "EA"]:
        x = o[arm]; v = x != "INVALID"
        asym[f"{name}_{arm}"] = {"valid": int(v.sum()), "TFP|valid": round(100 * x.isin(['SUCCESS', 'TARGET_ONLY'])[v].mean(), 1),
                                 "RRR|valid": round(100 * x.isin(['SUCCESS', 'REGRESSION_ONLY'])[v].mean(), 1),
                                 "TargetOnly:RegOnly": f"{int((x=='TARGET_ONLY').sum())}:{int((x=='REGRESSION_ONLY').sum())}"}
res["asymmetry"] = asym
# TFP>RRR 부호 검정(상태 단위, 유효 편집만): target-only vs regression-only 개수 비교
res["target_vs_regonly_sign"] = {k: binomtest(int(res['table'][k]['counts']['TARGET_ONLY']), int(res['table'][k]['counts']['TARGET_ONLY'] + res['table'][k]['counts']['REGRESSION_ONLY']), 0.5).pvalue
                                 for k in res["table"]}

# 3 모델 x 2 조건에서 Success가 하나라도 있는 상태 수, 모든 설정에서 Success인 상태
succ = pd.DataFrame({f"{n}_{a}": (O[n][a] == "SUCCESS") for n in O for a in ["G", "EA"]})
res["success_any_state"] = int(succ.any(axis=1).sum()); res["success_all6_state"] = int(succ.all(axis=1).sum())
res["success_per_state_hist"] = {int(k): int(v) for k, v in succ.sum(axis=1).value_counts().sort_index().items()}
res["success_issues_any"] = int(iss.reindex(succ.index[succ.any(axis=1)]).nunique())

# 설계 효과: 이슈 내 군집 (Qwen G Success)
rep = iss.value_counts(); res["states_per_issue"] = {int(k): int(v) for k, v in rep.value_counts().sort_index().items()}
res["max_states_one_issue"] = [rep.idxmax(), int(rep.max())]
res["pairs_per_issue"] = {k: int(v * (v - 1) // 2) for k, v in rep[rep >= 2].items()}

# 출처와 저장소 분포
res["source_type"] = man.source_type.value_counts().to_dict(); res["repo"] = man.repo.value_counts().to_dict()
res["n_source_runs"] = int(man.source_run.nunique())
rr = pd.DataFrame({"repo": man.repo.values, "s": succ.sum(axis=1).values})
res["success_count_by_repo(sum over 6 settings)"] = rr.groupby("repo").s.agg(["sum", "count"]).to_dict("index")

# RQ3: 동일 이슈 상태쌍 발산 vs 다른 이슈 상태쌍 발산(같은 모델·조건)
rq3 = {}
pid = list(man.pcrr_id); n = len(pid)
for name, o in O.items():
    for arm in ["G", "EA"]:
        x = o[arm].values; same = [0, 0]; diff = [0, 0]; same_v = [0, 0]; diff_v = [0, 0]
        for i in range(n):
            for j in range(i + 1, n):
                t = same if ids[i] == ids[j] else diff
                t[1] += 1; t[0] += int(x[i] != x[j])
                if x[i] != "INVALID" and x[j] != "INVALID":
                    tv = same_v if ids[i] == ids[j] else diff_v
                    tv[1] += 1; tv[0] += int(x[i] != x[j])
        rq3[f"{name}_{arm}"] = {"within_issue_pairs": same, "between_issue_pairs": diff,
                                "within_rate": round(same[0] / same[1], 3), "between_rate": round(diff[0] / diff[1], 3),
                                "within_valid_pairs": same_v, "between_valid_pairs": diff_v,
                                "within_valid_rate": round(same_v[0] / max(same_v[1], 1), 3), "between_valid_rate": round(diff_v[0] / max(diff_v[1], 1), 3)}
res["rq3_pair_divergence"] = rq3
# 이슈 단위 발산(논문 정의)과 재계산
iss_div = {}
for name, o in O.items():
    for arm in ["G", "EA"]:
        c = 0; cv = 0; ci = 0
        for I, grp in rep[rep >= 2].items():
            ix = [p for p in pid if iss[p] == I]; x = o[arm].loc[ix]
            c += int(x.nunique() > 1)
            v = x[x != "INVALID"]; cv += int(v.nunique() > 1)
            ci += int(((x == "INVALID").any()) and ((x != "INVALID").any()))
        iss_div[f"{name}_{arm}"] = {"outcome_divergent_of14": c, "validity_divergent_of14": ci, "valid_only_behavioral_divergent_of14": cv}
res["rq3_issue_level"] = iss_div

# 이슈 크기별(상태 수) 발산 이슈 비율: '한 쌍이라도 다르면 발산' 정의는 상태가 많을수록 유리하다
bysize = {}
for name, o in O.items():
    for arm in ["G", "EA"]:
        for sz in sorted(set(rep[rep >= 2])):
            Is = [I for I, c in rep.items() if c == sz]
            d = sum(int(o[arm].loc[[p for p in pid if iss[p] == I]].nunique() > 1) for I in Is)
            bysize.setdefault(f"{name}_{arm}", {})[f"size{sz}(n={len(Is)})"] = d
res["rq3_divergent_by_issue_size"] = bysize
# 늦게 추가된 9상태(Qwen 호출을 따로 생성한 것)의 결과
late = man.pcrr_id[~man.source_type.eq("original_pcrr")]
res["late_added_states"] = {"n": int(len(late)), "success_by_setting": {f"{n}_{a}": int((O[n][a].loc[late] == "SUCCESS").sum()) for n in O for a in ["G", "EA"]},
                           "original58_success_by_setting": {f"{n}_{a}": int((O[n][a].drop(late) == "SUCCESS").sum()) for n in O for a in ["G", "EA"]}}
(ROOT / "analysis/pcrr_checks_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
print(json.dumps({k: res[k] for k in ["table"]}, ensure_ascii=False)[:3000])

# --- 부록 C 표 1 검산: Qwen 성공 대 변경 줄 수의 Spearman (상태 가중, 이슈 균형) ---
from scipy.stats import spearmanr, rankdata
def changed_lines(h):
    t = (A / f"data/patches/{h}.diff").read_text(errors="replace").splitlines()
    return sum(1 for l in t if (l.startswith("+") and not l.startswith("+++")) or (l.startswith("-") and not l.startswith("---")))
man2 = man.assign(lines=[changed_lines(h) for h in man.candidate_patch_hash])
out = {}
for arm in ["G", "EA"]:
    y = (O["Qwen"][arm].reindex(man2.pcrr_id) == "SUCCESS").astype(float).values
    x = man2.lines.values
    rho_s = spearmanr(x, y).statistic
    w = 1.0 / man2.groupby("instance_id").pcrr_id.transform("count").values  # 이슈 균형 가중
    rx = rankdata(x); ry = rankdata(y)
    mx = np.average(rx, weights=w); my = np.average(ry, weights=w)
    rho_w = np.sum(w * (rx - mx) * (ry - my)) / math.sqrt(np.sum(w * (rx - mx) ** 2) * np.sum(w * (ry - my) ** 2))
    out[arm] = {"state_weighted_rho": round(float(rho_s), 2), "issue_weighted_rho(가중 Spearman, 부트스트랩 구간 없음)": round(float(rho_w), 2)}
res["table1_lines_changed_check"] = out

# --- 빈 PASS_TO_PASS 계약 8상태 점검 ---
tc = pd.read_csv(A / "data/task_contracts.csv")
tc["n_p2p"] = tc.pass_to_pass.map(lambda s_: len(json.loads(s_))); tc["n_f2p"] = tc.fail_to_pass.map(lambda s_: len(json.loads(s_)))
empty = list(tc.pcrr_id[tc.n_p2p == 0]); keep = [p_ for p_ in man.pcrr_id if p_ not in empty]
e = {"empty_p2p_states": empty, "n_issues_affected": int(iss.reindex(empty).nunique()),
     "p2p_count_percentiles(min,p25,median,p75,max)": [int(x) for x in np.percentile(tc.n_p2p, [0, 25, 50, 75, 100])],
     "outcomes_on_empty_states": {f"{n}_{a}": {c: int((O[n][a].loc[empty] == c).sum()) for c in CATS if (O[n][a].loc[empty] == c).sum()} for n in O for a in ["G", "EA"]},
     "excluding_empty": {}}
for n in O:
    for a in ["G", "EA"]:
        x = O[n][a].loc[keep]; e["excluding_empty"][f"{n}_{a}"] = {"success": int((x == "SUCCESS").sum()), "n": len(keep), "pct": round(100 * (x == "SUCCESS").mean(), 1)}
    mg_, me_ = metr(O[n]["G"].loc[keep]), metr(O[n]["EA"].loc[keep])
    e.setdefault("paired_excluding_empty", {})[n] = {k: mcnemar(mg_[k].values, me_[k].values) for k in ["Recovery@1"]}
res["empty_p2p_check"] = e
(ROOT / "analysis/pcrr_checks_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
print(out)
