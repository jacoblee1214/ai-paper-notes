"""공개 궤적(swe-bench-submissions S3, 논문이 쓴 8개 중 4개)에서 논문의 RQ1 표를 다시 만들고 길이·난이도를 통제한다.
python3 -I analysis/recompute_trajs.py <data/trajs 경로> <data/results 경로>
출력: analysis/recompute_trajs_results.json
- 오류 추출: 관찰 구간에서 줄 머리(공백 허용, pytest 'E' 접두 허용)가 'XxxError:'인 줄(주 정의).
  논문 설명('Error:'로 끝나는 토큰, 줄 위치 무관)을 그대로 옮긴 느슨한 정규식은 err_loose(민감도)로 둔다.
  주 정의는 저자 파서가 아니라, 논문 표 3의 with-error 궤적 수에 가장 가까운 변형을 골라 쓴 근사다.
"""
import json, math, os, re, sys, collections
import numpy as np
from scipy import stats
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
TR, RS = sys.argv[1], sys.argv[2]
AGENTS = {
    "CodeAct": "20241029_OpenHands-CodeAct-2.1-sonnet-20241022",
    "Engine Labs": "20241125_enginelabs",
    "MarsCode": "20241125_marscode-agent-dev",
    "CodeShell": "20250118_codeshellagent_gemini_2.0_flash_experimental",
}
PAPER_T3 = {"CodeAct": (155, 294, 110, 206), "Engine Labs": (163, 300, 96, 199),
            "MarsCode": (120, 215, 130, 285), "CodeShell": (64, 156, 157, 344)}
LOOSE = re.compile(r"\b((?:[A-Za-z_][A-Za-z0-9_]*\.)*[A-Za-z_][A-Za-z0-9_]*Error):")
STRICT = re.compile(r"(?m)^\s*(?:E\s+)?((?:[A-Za-z_][A-Za-z0-9_]*\.)*[A-Za-z_][A-Za-z0-9_]*Error):")
GENERIC = set()  # 일반형도 뺀 변형은 with-error 수가 논문과 더 멀어져(.scratch 점검) 제외하지 않는다

def obs_texts(agent, msgs):
    out = []
    for m in msgs:
        r = m.get("role"); c = m.get("content")
        if agent == "CodeAct" and r == "tool":
            out.append("".join(x.get("text", "") for x in c) if isinstance(c, list) else str(c))
        elif agent == "Engine Labs" and r == "tool":
            out.append(str(c))
        elif agent == "MarsCode" and r == "user" and isinstance(c, str) and c.lstrip().startswith("### Observation"):
            out.append(c)
        elif agent == "CodeShell" and r == "user" and isinstance(c, str) and c.startswith("OBSERVATION"):
            out.append(c)
    return out

def count_errors(texts, rx):
    c = collections.Counter()
    for t in texts:
        for e in rx.findall(t):
            if e.split(".")[-1] in GENERIC: continue
            c[e] += 1
    return c

def wilson(k, n, z=1.959964):
    if n == 0: return [float("nan")] * 2
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]

BINS = [("0", 0, 0), ("1-2", 1, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11-15", 11, 15), ("16-20", 16, 20), ("20+", 21, 10 ** 9)]
rows = []  # (agent, task, resolved, n_err_loose, n_err_strict, steps, n_obs, repo, types_loose)
for ag, d in AGENTS.items():
    res = json.load(open(os.path.join(RS, d + ".json")))
    resolved = set(res["resolved"])
    for fn in sorted(os.listdir(os.path.join(TR, d))):
        if not fn.endswith(".json"): continue
        task = fn[:-5]
        msgs = json.load(open(os.path.join(TR, d, fn)))
        if not isinstance(msgs, list): continue
        ot = obs_texts(ag, msgs)
        cl = count_errors(ot, LOOSE); cs = count_errors(ot, STRICT)
        steps = sum(1 for m in msgs if m.get("role") == "assistant")
        rows.append(dict(agent=ag, task=task, resolved=int(task in resolved), err=sum(cs.values()), err_loose=sum(cl.values()),
                         steps=steps, n_obs=len(ot), repo=task.split("__")[0], types=dict(cs)))

out = {"n_traj": collections.Counter(r["agent"] for r in rows)}
out["n_traj"] = dict(out["n_traj"])
# 해결 합 대조
out["resolved_check"] = {ag: [sum(r["resolved"] for r in rows if r["agent"] == ag),
                              len(json.load(open(os.path.join(RS, AGENTS[ag] + ".json")))["resolved"])] for ag in AGENTS}
# 표 3 재현
t3 = {}
for ag in AGENTS:
    rr = [r for r in rows if r["agent"] == ag]
    for key in ("err", "err_loose"):
        w = [r for r in rr if r[key] > 0]; wo = [r for r in rr if r[key] == 0]
        t3.setdefault(ag, {})[key] = dict(with_err=[sum(r["resolved"] for r in w), len(w)], without=[sum(r["resolved"] for r in wo), len(wo)],
                                          paper=PAPER_T3[ag])
out["T3_repro"] = t3
# 표 4 재현: 전체 대 오류 있는 궤적만, Pearson과 Spearman
t4 = {}
for ag in AGENTS + ["ALL"] if False else list(AGENTS) + ["ALL"]:
    rr = [r for r in rows if (ag == "ALL" or r["agent"] == ag)]
    e = np.array([r["err"] for r in rr]); s = np.array([r["steps"] for r in rr]); o = np.array([r["n_obs"] for r in rr])
    m = e > 0
    t4[ag] = dict(n_all=len(rr), n_err=int(m.sum()),
                  pearson_all=float(stats.pearsonr(e, s)[0]), pearson_err_only=float(stats.pearsonr(e[m], s[m])[0]),
                  spearman_all=float(stats.spearmanr(e, s)[0]), spearman_err_only=float(stats.spearmanr(e[m], s[m])[0]),
                  # 오류 수와 관찰 수(실행 횟수)의 상관: 기계적 연결
                  pearson_err_obs=float(stats.pearsonr(e, o)[0]),
                  errors_per_obs_mean=float(e.sum() / max(o.sum(), 1)))
out["T4_repro"] = t4
# 그림 2 재현: 구간별 해결률
fig2 = {}
for ag in list(AGENTS) + ["ALL"]:
    rr = [r for r in rows if (ag == "ALL" or r["agent"] == ag)]
    fig2[ag] = {}
    for nm, lo, hi in BINS:
        sub = [r for r in rr if lo <= r["err"] <= hi]; k = sum(r["resolved"] for r in sub)
        fig2[ag][nm] = dict(n=len(sub), resolved=k, pct=round(100 * k / len(sub), 1) if sub else None, wilson=wilson(k, len(sub)) if sub else None)
out["Fig2_repro"] = fig2
# 단순 추세 검정: 오류 구간(순서)에 따른 해결률 Cochran-Armitage 근사(로지스틱 기울기)
def logit_fit(X, y, groups=None):
    X = sm.add_constant(X, has_constant="add")
    if groups is None: m = sm.Logit(y, X).fit(disp=0)
    else: m = sm.Logit(y, X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups})
    return m
y = np.array([r["resolved"] for r in rows]); tasks = np.array([r["task"] for r in rows])
tid = {t: i for i, t in enumerate(sorted(set(tasks)))}; g = np.array([tid[t] for t in tasks])
A = {ag: np.array([1.0 if r["agent"] == ag else 0.0 for r in rows]) for ag in AGENTS}
Afe = np.column_stack([A[a] for a in list(AGENTS)[1:]])
e = np.array([r["err"] for r in rows], float); s = np.array([r["steps"] for r in rows], float)
ls = np.log(s + 1)
anyerr = (e > 0).astype(float)
logerr = np.log1p(e)
def summarize(m, names):
    return {n: dict(coef=float(c), se=float(se), p=float(p), OR=float(math.exp(c))) for n, c, se, p in zip(names, m.params, m.bse, m.pvalues)}
reg = {}
names_fe = ["const"] + list(AGENTS)[1:]
m1 = logit_fit(np.column_stack([anyerr, Afe]), y, g); reg["M1_anyerr+agentFE"] = summarize(m1, ["const", "anyerr"] + list(AGENTS)[1:])
m2 = logit_fit(np.column_stack([logerr, Afe]), y, g); reg["M2_log1p_err+agentFE"] = summarize(m2, ["const", "log1p_err"] + list(AGENTS)[1:])
m3 = logit_fit(np.column_stack([ls, Afe]), y, g); reg["M3_logsteps+agentFE"] = summarize(m3, ["const", "log_steps"] + list(AGENTS)[1:])
m4 = logit_fit(np.column_stack([logerr, ls, Afe]), y, g); reg["M4_log1p_err+logsteps+agentFE"] = summarize(m4, ["const", "log1p_err", "log_steps"] + list(AGENTS)[1:])
m5 = logit_fit(np.column_stack([anyerr, ls, Afe]), y, g); reg["M5_anyerr+logsteps+agentFE"] = summarize(m5, ["const", "anyerr", "log_steps"] + list(AGENTS)[1:])
# 오류율(오류/관찰) 대신 비율: 길이로 나눈 값
nobs = np.array([r["n_obs"] for r in rows], float)
rate = e / np.maximum(nobs, 1)
m6 = logit_fit(np.column_stack([rate, ls, Afe]), y, g); reg["M6_err_per_obs+logsteps+agentFE"] = summarize(m6, ["const", "err_per_obs", "log_steps"] + list(AGENTS)[1:])
out["logit_cluster_by_task"] = reg
# 과제 고정효과(조건부 로짓): 같은 과제를 푼 서로 다른 에이전트 사이에서만 비교
from statsmodels.discrete.conditional_models import ConditionalLogit
try:
    keep_tasks = [t for t in tid if 0 < y[tasks == t].sum() < (tasks == t).sum()]
    msk = np.isin(tasks, keep_tasks)
    cl = {}
    for nm, X in (("anyerr", anyerr[:, None]), ("log1p_err", logerr[:, None]), ("log1p_err+logsteps", np.column_stack([logerr, ls])),
                  ("anyerr+logsteps", np.column_stack([anyerr, ls]))):
        mm = ConditionalLogit(y[msk], X[msk], groups=g[msk]).fit(disp=0)
        cl[nm] = dict(coef=[float(x) for x in mm.params], se=[float(x) for x in mm.bse], p=[float(x) for x in mm.pvalues],
                      OR=[float(math.exp(x)) for x in mm.params], n_tasks_informative=len(keep_tasks), n_obs=int(msk.sum()))
    out["conditional_logit_task_FE"] = cl
except Exception as ex:
    out["conditional_logit_task_FE"] = f"실패: {ex!r}"
# 난이도: 같은 과제의 4개 에이전트 해결 일치(과제 군집 크기)
per_task = collections.defaultdict(list)
for r in rows: per_task[r["task"]].append(r["resolved"])
m4t = [v for v in per_task.values() if len(v) == 4]
out["task_clustering"] = dict(n_tasks_4agents=len(m4t), mean_resolved=float(np.mean([sum(v) for v in m4t])),
                              share_all4=float(np.mean([sum(v) == 4 for v in m4t])), share_none=float(np.mean([sum(v) == 0 for v in m4t])))
# 독립 이항 기대와 비교: 4개 에이전트가 독립이면 sum~Binomial(4,p)
p = float(np.mean([sum(v) / 4 for v in m4t]))
exp_all4 = p ** 4; exp_none = (1 - p) ** 4
out["task_clustering"].update(p=p, exp_all4_indep=exp_all4, exp_none_indep=exp_none)
rho = None
v = np.array([sum(x) for x in m4t])
# ANOVA형 ICC: 과제 간 분산 / 전체
within = np.mean([np.var(x, ddof=1) for x in [np.array(vv) for vv in per_task.values() if len(vv) == 4]])
total = np.var(np.concatenate([np.array(vv) for vv in per_task.values() if len(vv) == 4]), ddof=1)
out["task_clustering"]["icc_approx"] = float(1 - within / total)
# 난이도(해결한 에이전트 수)와 오류 수의 관계
diff = {}
for r in rows:
    r["difficulty"] = 4 - sum(per_task[r["task"]]) if len(per_task[r["task"]]) == 4 else None
d_ = np.array([r["difficulty"] for r in rows if r["difficulty"] is not None], float)
e_ = np.array([r["err"] for r in rows if r["difficulty"] is not None], float)
s_ = np.array([r["steps"] for r in rows if r["difficulty"] is not None], float)
out["difficulty_vs_errors"] = dict(spearman_difficulty_err=float(stats.spearmanr(d_, e_)[0]), p=float(stats.spearmanr(d_, e_)[1]),
                                   spearman_difficulty_steps=float(stats.spearmanr(d_, s_)[0]))
# 길이 층화: 단계 수 사분위 안에서 오류 있음 대 없음의 해결률 (Mantel-Haenszel)
qs = np.quantile(s, [0.25, 0.5, 0.75]); sq = np.digitize(s, qs)
strata = []
for ag in AGENTS:
    for q in range(4):
        idx = [i for i in range(len(rows)) if rows[i]["agent"] == ag and sq[i] == q]
        a = sum(1 for i in idx if anyerr[i] and y[i]); b = sum(1 for i in idx if anyerr[i] and not y[i])
        c = sum(1 for i in idx if not anyerr[i] and y[i]); d2 = sum(1 for i in idx if not anyerr[i] and not y[i])
        strata.append((a, b, c, d2))
num = sum(a * d2 / (a + b + c + d2) for a, b, c, d2 in strata if a + b + c + d2 > 0)
den = sum(b * c / (a + b + c + d2) for a, b, c, d2 in strata if a + b + c + d2 > 0)
out["mh_anyerr_strat_agent_x_steps_quartile"] = dict(common_OR=num / den, n_strata=len(strata))
# 단계 사분위별 오류 있는 비율(길이가 오류 유무를 얼마나 설명하나)
out["err_share_by_steps_quartile"] = {f"Q{q+1}": dict(n=int((sq == q).sum()), share_with_err=round(float(anyerr[sq == q].mean()), 3),
                                                      resolved_pct=round(float(100 * y[sq == q].mean()), 1)) for q in range(4)}

# 꼬리(오류 11개 이상): 0오류와 Fisher, 단계 수 통제 로지스틱(에이전트 고정효과, 과제 군집)
tail = (e >= 11).astype(float)
k_t = int(y[tail == 1].sum()); n_t = int(tail.sum()); k_0 = int(y[e == 0].sum()); n_0 = int((e == 0).sum())
mt = logit_fit(np.column_stack([tail, Afe]), y, g); mt2 = logit_fit(np.column_stack([tail, ls, Afe]), y, g)
out["tail_11plus"] = dict(tail=[k_t, n_t], zero=[k_0, n_0], fisher_p=float(stats.fisher_exact([[k_t, n_t - k_t], [k_0, n_0 - k_0]])[1]),
                          wilson_tail=wilson(k_t, n_t), coef_agentFE=float(mt.params[1]), p_agentFE=float(mt.pvalues[1]),
                          coef_steps_ctrl=float(mt2.params[1]), se_steps_ctrl=float(mt2.bse[1]), p_steps_ctrl=float(mt2.pvalues[1]),
                          mean_steps_tail=float(s[tail == 1].mean()), mean_steps_zero=float(s[e == 0].mean()))
# 오류 유형별 수(헤드라인 유형, 4개 에이전트 합)
tc = collections.Counter()
for r in rows:
    for k, v in r["types"].items(): tc[k] += v
out["top_types_4agents"] = tc.most_common(15)
out["n_types_loose"] = len(tc)
json.dump(out, open(os.path.join(HERE, "recompute_trajs_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("n_traj", "resolved_check", "T3_repro", "T4_repro")}, ensure_ascii=False)[:3500])
print(json.dumps(out["Fig2_repro"]["ALL"]))
for k, v in reg.items(): print(k, {n: (round(d["coef"], 3), round(d["p"], 4)) for n, d in v.items() if n in ("anyerr", "log1p_err", "log_steps", "err_per_obs")})
print(out["conditional_logit_task_FE"])
print(out["task_clustering"], out["difficulty_vs_errors"], out["mh_anyerr_strat_agent_x_steps_quartile"], out["err_share_by_steps_quartile"])
print(out["top_types_4agents"]); print(out["tail_11plus"])
