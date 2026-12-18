"""배가 시간과 지평 수치의 분석 선택 민감도 (모두 공개 runs.jsonl 재적합).

변형: (1) 가중치 방식, (2) SWAA 제외, (3) 길이 분포를 로그 균등으로 재가중, (4) 난이도 정의(사람 시도 시간 집계 방식),
(5) 사람 기준 시간 부트스트랩(성공 시도 재추출), (6) time-horizon-1-1 과제 묶음(228과제)으로 교체.
SOTA 집합은 기준(A=논문 시점, C=전체)에서 점추정으로 정한 모델 목록을 고정해 변형 효과만 본다.
결과: sensitivity_results.json
"""
import json
import numpy as np
import pandas as pd
import th_core as T

dates = T.load_release_dates()
base = T.load_runs()
base = base[base.alias != "human"]
humans = T.load_runs()
humans = humans[humans.alias == "human"].copy()
humans["dur"] = ((humans.completed_at - humans.started_at) / 60000.0).clip(lower=0.01)

doc = json.load(open(T.ROOT / "analysis" / "doubling_results.json"))
A = doc["sota_sets"]["A 논문 시점까지(2019~o3, 2025-04-16)"]
C = doc["sota_sets"]["C 전체(~2025-11, Codex-Max·Opus 4.5 포함)"]
E = doc["sota_sets"]["E 2024-01-01~전체"]
need = sorted(set(A) | set(C) | set(E))


def fit_all(df, wfun, names=need, tcol="human_minutes"):
    out = {}
    for k in names:
        g = df[df.alias == k]
        if len(g) == 0:
            continue
        x = np.log2(g[tcol].to_numpy()); y = g.score_binarized.to_numpy().astype(float)
        w = wfun(g)
        if np.all(y == 0) or np.all(y == 1):
            continue
        out[k] = T.horizons(x, y, w, qs=(0.5,))[2]
    return out


def dbl(p, names):
    nm = [n for n in names if n in p]
    return T.doubling_days([p[n] for n in nm], [dates[n] for n in nm]) if len(nm) >= 3 else None


def row(p, label):
    return dict(label=label, dbl_A=dbl(p, A), dbl_C=dbl(p, C), dbl_E=dbl(p, E),
                p50={k: p.get(k) for k in ["GPT-4o", "o1", "Claude 3.7 Sonnet", "o3", "GPT-5", "Claude Opus 4.5"]},
                n_models=len(p))


res = []
w_inv = lambda g: g.invsqrt_task_weight.to_numpy()
p_base = fit_all(base, w_inv)
res.append(row(p_base, "기준: invsqrt 가중, 170과제"))
res.append(row(fit_all(base, lambda g: g.equal_task_weight.to_numpy()), "가중치: 과제당 동일(가족 보정 없음)"))
res.append(row(fit_all(base, lambda g: np.full(len(g), 1.0 / len(g))), "가중치: 실행당 동일"))

# SWAA 제외 (가중치 다시 정규화) — GPT-4 이전 모델은 적합 불가
ns = base[base.task_source != "SWAA"]
early3 = {"GPT-2", "davinci-002 (GPT-3)", "gpt-3.5-turbo-instruct"}  # HCAST 성공이 0~1%라 SWAA 없이는 적합 불가
res.append(row(fit_all(ns, lambda g: g.invsqrt_task_weight.to_numpy() / g.invsqrt_task_weight.sum(),
                       names=[n for n in need if n not in early3]),
               "SWAA 제외(104과제), 초기 3모델 뺀 집합 -> 기준은 199.1"))

# 길이 로그 균등 재가중: log2 분 구간 8개(너비 같음), 구간 질량 동일, 구간 안은 invsqrt 비율
def loguniform_w(g, nb=8):
    x = np.log2(g.human_minutes.to_numpy())
    edges = np.linspace(np.log2(0.0199), np.log2(1112), nb + 1)
    bi = np.clip(np.digitize(x, edges) - 1, 0, nb - 1)
    w0 = g.invsqrt_task_weight.to_numpy()
    w = np.zeros(len(g))
    used = [b for b in range(nb) if (bi == b).any()]
    for b in used:
        m = bi == b
        w[m] = w0[m] / w0[m].sum() / len(used)
    return w
res.append(row(fit_all(base, loguniform_w), "과제 길이 로그 균등 재가중(8구간)"))

# 난이도 정의 변형 (사람 baseline 시도 시간으로 t_task 대체; RE-Bench·추정 과제는 그대로)
b = humans[humans.human_source == "baseline"]
b_s = b[b.score_binarized == 1]
gm = lambda v: float(np.exp(np.log(v).mean()))
agg = {
    "성공 시도 기하평균(재계산)": b_s.groupby("task_id").dur.apply(gm),
    "전체 시도 기하평균(실패 포함)": b.groupby("task_id").dur.apply(gm),
    "성공 시도 중앙값": b_s.groupby("task_id").dur.median(),
    "성공 시도 산술평균": b_s.groupby("task_id").dur.mean(),
}
nsucc = b_s.groupby("task_id").size()
multi = nsucc[nsucc >= 2].index
agg2 = {
    "성공 시도 중 최단(성공 2건 이상 과제만)": b_s.groupby("task_id").dur.min(),
    "성공 시도 중 최장(성공 2건 이상 과제만)": b_s.groupby("task_id").dur.max(),
}
task_src = base.drop_duplicates("task_id").set_index("task_id").task_source


def with_t(tmap, restrict=None):
    d = base.copy()
    sub = tmap[[t for t in tmap.index if task_src[t] != "RE-Bench"]]
    d["t_alt"] = d.task_id.map(sub).fillna(d.human_minutes)
    if restrict is not None:
        d = d[d.task_id.isin(restrict)]
        w = d.groupby("alias").invsqrt_task_weight.transform("sum")
        d["w2"] = d.invsqrt_task_weight / w
    else:
        d["w2"] = d.invsqrt_task_weight
    return d

for lab, tm in agg.items():
    d = with_t(tm)
    res.append(row(fit_all(d, lambda g: g.w2.to_numpy(), tcol="t_alt"), "난이도: " + lab))
for lab, tm in agg2.items():
    keep = set(multi) | set(base[base.human_source == "estimate"].task_id) | set(task_src[task_src == "RE-Bench"].index)
    keep = keep | set(task_src[task_src == "SWAA"].index)
    d = with_t(tm[tm.index.isin(multi)], restrict=keep)
    res.append(row(fit_all(d, lambda g: g.w2.to_numpy(), tcol="t_alt"), "난이도: " + lab))
out = dict(variants=res)

# (5) 사람 기준 시간 부트스트랩: 성공 시도가 2건 이상인 과제에서 성공 시도를 복원추출해 기하평균 재계산
B = 2000
rng = np.random.default_rng(7)
succ_lists = {t: np.log(v.to_numpy()) for t, v in b_s.groupby("task_id").dur if len(v) >= 2 and task_src[t] != "RE-Bench"}
tids = list(succ_lists)
sub_base = base[base.alias.isin(need)].copy()
by_agent = {k: g for k, g in sub_base.groupby("alias")}
row_task_idx = {k: g.task_id.to_numpy() for k, g in by_agent.items()}
xs = {k: g.human_minutes.to_numpy() for k, g in by_agent.items()}
ys = {k: g.score_binarized.to_numpy().astype(float) for k, g in by_agent.items()}
ws = {k: g.invsqrt_task_weight.to_numpy() for k, g in by_agent.items()}
dbl_A, dbl_C, o3p, opus = [], [], [], []
for _ in range(B):
    mult = {t: np.exp(rng.choice(v, size=len(v), replace=True).mean() - np.log(gm(np.exp(v)))) for t, v in succ_lists.items()}
    # mult: 새 기하평균 / 원래 기하평균 (공개 t에 곱한다)
    p = {}
    for k in need:
        if k not in by_agent:
            continue
        f = np.array([mult.get(t, 1.0) for t in row_task_idx[k]])
        x = np.log2(xs[k] * f)
        if np.all(ys[k] == 0):
            continue
        p[k] = T.horizons(x, ys[k], ws[k], qs=(0.5,))[2]
    a_ = dbl(p, A); c_ = dbl(p, C)
    dbl_A.append(a_); dbl_C.append(c_); o3p.append(p["o3"]); opus.append(p["Claude Opus 4.5"])
out["baseline_time_bootstrap"] = dict(
    B=B, tasks_resampled=len(tids), tasks_not_resampled=int(170 - len(tids)),
    dbl_A_ci95=[float(np.percentile(dbl_A, 2.5)), float(np.percentile(dbl_A, 97.5))], dbl_A_median=float(np.median(dbl_A)),
    dbl_C_ci95=[float(np.percentile(dbl_C, 2.5)), float(np.percentile(dbl_C, 97.5))], dbl_C_median=float(np.median(dbl_C)),
    o3_ci95=[float(np.percentile(o3p, 2.5)), float(np.percentile(o3p, 97.5))],
    opus45_ci95=[float(np.percentile(opus, 2.5)), float(np.percentile(opus, 97.5))],
    note="성공 시도 2건 이상 HCAST·SWAA 과제만 재추출. 성공 1건 과제 21개, 연구자 추정 19개, RE-Bench 7개는 고정(분산 과소)")

# (6) time-horizon-1-1 과제 묶음
n11 = T.load_runs(T.RUNS_11)
n11 = n11[n11.alias != "human"]
n11["base"] = n11.alias.str.replace(r" \(Inspect\)$", "", regex=True)
p11, d11 = {}, {}
for k, g in n11.groupby("alias"):
    x = np.log2(g.human_minutes.to_numpy()); y = g.score_binarized.to_numpy().astype(float)
    if np.all(y == 0) or np.all(y == 1):
        continue
    p11[k] = T.horizons(x, y, g.invsqrt_task_weight.to_numpy(), qs=(0.5,))[2]
cmp11 = {}
for k, v in p11.items():
    kb = k.replace(" (Inspect)", "")
    cmp11[k] = dict(p50_v11=v, p50_v10=p_base.get(kb) if kb in p_base else None, release=str(dates[k].date()) if k in dates else None)
dates11 = {k: dates[k] for k in p11 if k in dates}
sota11 = T.sota_agents({k: p11[k] for k in dates11}, dates11)
sota11_2023 = T.sota_agents({k: p11[k] for k in dates11}, dates11, after="2023-03-13")
t11 = n11.drop_duplicates("task_id")
out["v11"] = dict(
    n_tasks=int(t11.task_id.nunique()), n_families=int(t11.task_family.nunique()),
    by_source=t11.task_source.value_counts().to_dict(), estimate_tasks=int((t11.human_source == "estimate").sum()),
    models=cmp11, sota=sota11, dbl_sota=T.doubling_days([p11[k] for k in sota11], [dates[k] for k in sota11]),
    sota_after_2023_03_13=sota11_2023,
    dbl_sota_after_2023=T.doubling_days([p11[k] for k in sota11_2023], [dates[k] for k in sota11_2023]),
    dbl_all_models=T.doubling_days([p11[k] for k in dates11], [dates[k] for k in dates11]))
(T.ROOT / "analysis" / "sensitivity_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))

print(f"{'변형':44s} {'A':>7s} {'C':>7s} {'E':>7s}   o3   GPT-5  Opus4.5")
for r in res:
    p = r["p50"]
    f = lambda v: f"{v:6.1f}" if v else "   -  "
    print(f"{r['label']:44s} {f(r['dbl_A'])} {f(r['dbl_C'])} {f(r['dbl_E'])}  {f(p['o3'])} {f(p['GPT-5'])} {f(p['Claude Opus 4.5'])}")
print(json.dumps(out["baseline_time_bootstrap"], ensure_ascii=False))
v = out["v11"]
print({k: v[k] for k in ["n_tasks", "n_families", "by_source", "estimate_tasks", "sota", "dbl_sota", "dbl_sota_after_2023", "dbl_all_models"]})
for k, c in cmp11.items():
    print(f"  {k:36s} v1.1 {c['p50_v11']:8.1f}  v1.0 {c['p50_v10'] if c['p50_v10'] is None else round(c['p50_v10'],1)}")
