"""사람 기준 시간(human baseline)의 구성과 측정 방식 점검.

자료: runs.jsonl의 alias == "human" 행(baseline 한 번 = 한 행, 소요 시간 = completed_at - started_at(ms)).
- 몇 명이, 몇 번, 성공/실패 시도가 몇 개인가
- 과제 난이도 t_task = 성공한 시도 시간의 기하평균(논문 C.1.4) 재현
- 성공만 센 편향: 전체 시도로 센 기하평균과의 차이
- 시도 간 산포(로그 표준편차)와 t_task의 표준오차
- 과제 길이 구간별 사람 성공률과 사람 시간 지평(논문: 약 1.5시간)
- 과제 구성(길이 구간별 과제 수, SWAA와 HCAST 사이 빈 구간)
결과: baseline_results.json
"""
import json
import numpy as np
import pandas as pd
import th_core as T

df = T.load_runs()
h = df[df.alias == "human"].copy()
h["dur"] = ((h.completed_at - h.started_at) / 60000.0).clip(lower=0.01)
tasks = df.drop_duplicates("task_id").set_index("task_id")
out = {}

# 1) 구성
b = h[h.human_source == "baseline"]
e = h[h.human_source == "estimate"]
out["rows"] = dict(
    human_rows=len(h), baseline_rows=len(b), estimate_rows=len(e),
    tasks_total=len(tasks), tasks_with_baseline=int(b.task_id.nunique()),
    tasks_estimate_only=int((tasks.human_source == "estimate").sum()),
    estimate_rows_success_rate=float(e.score_binarized.mean()),
    baseline_success_by_source={k: dict(n=int(len(g)), succ=float(g.score_binarized.mean()),
                                        tasks=int(g.task_id.nunique()))
                                for k, g in b.groupby("task_source")},
    estimate_rows_by_source={k: dict(n=int(len(g)), succ=float(g.score_binarized.mean()))
                             for k, g in e.groupby("task_source")},
)
# 2) 과제별 성공 시도 수
g = b.groupby("task_id").agg(n=("dur", "size"), ns=("score_binarized", "sum"),
                             src=("task_source", "first"), t_pub=("human_minutes", "first"))
out["succ_per_task"] = dict(
    tasks_1_success=int((g.ns == 1).sum()), tasks_2plus=int((g.ns >= 2).sum()),
    tasks_0_success=int((g.ns == 0).sum()), tasks_total=len(g),
    median_attempts=float(g.n.median()), max_attempts=int(g.n.max()),
    top_task=g.n.idxmax(), top_task_attempts=int(g.n.max()))
excl = g[g.n < 70]
out["succ_per_task"]["by_source_1success"] = {s: int(((g.src == s) & (g.ns == 1)).sum()) for s in g.src.unique()}

# 3) 기하평균 재현과 편향
s = b[b.score_binarized == 1]
gm_s = s.groupby("task_id").dur.apply(lambda v: float(np.exp(np.log(v).mean())))
gm_all = b.groupby("task_id").dur.apply(lambda v: float(np.exp(np.log(v).mean())))
cmp_ = pd.concat([gm_s.rename("gm_succ"), gm_all.rename("gm_all"), g.t_pub, g.src], axis=1).dropna()
cmp_["r_pub"] = np.log(cmp_.gm_succ / cmp_.t_pub)
cmp_["r_all"] = np.log(cmp_.gm_all / cmp_.gm_succ)
nonre = cmp_[cmp_.src != "RE-Bench"]
out["gm_reproduction"] = dict(
    n=int(len(nonre)), within_2pct=float((nonre.r_pub.abs() < 0.02).mean()),
    within_10pct=float((nonre.r_pub.abs() < 0.10).mean()),
    median_ln_ratio=float(nonre.r_pub.median()), max_abs_ln=float(nonre.r_pub.abs().max()))
out["all_vs_success_gm"] = dict(
    note="전체 시도 기하평균 / 성공 시도 기하평균 (HCAST만, 실패가 하나 이상인 과제)",
    n=int(((cmp_.src == "HCAST") & (g.ns < g.n)).sum()),
    median_ratio=float(np.exp(cmp_[(cmp_.src == "HCAST") & (g.ns < g.n)].r_all.median())),
    mean_ratio=float(np.exp(cmp_[(cmp_.src == "HCAST") & (g.ns < g.n)].r_all.mean())))
# 4) 시도 간 산포
sd = s.groupby("task_id").dur.apply(lambda v: np.log(v).std(ddof=1) if len(v) >= 2 else np.nan).dropna()
nn = s.groupby("task_id").size().reindex(sd.index)
se = sd / np.sqrt(nn)
sdh = sd[[t for t in sd.index if tasks.task_source[t] == "HCAST"]]
out["spread"] = dict(
    n_tasks=int(len(sd)), median_log_sd=float(sd.median()), mean_log_sd=float(sd.mean()),
    median_geom_sd_factor=float(np.exp(sd.median())),
    median_se_ln_tgm=float(se.median()), p90_se=float(se.quantile(0.9)),
    hcast_median_log_sd=float(sdh.median()))
# 5) 길이 구간별 사람 성공률(baseline 시도만, 과제 길이 = 공개 t)
bb = b.copy()
bb["bin"] = pd.cut(bb.human_minutes, [0, 1, 4, 16, 64, 256, 1e9],
                   labels=["<1m", "1-4m", "4-16m", "16-64m", "64-256m", ">256m"])
out["human_success_by_length"] = {str(k): dict(n=int(len(v)), succ=float(v.score_binarized.mean()),
                                               tasks=int(v.task_id.nunique()))
                                  for k, v in bb.groupby("bin", observed=True)}
# 6) 사람 시간 지평: baseline만 / 추정 행 포함. 가중치는 해당 자료에서 다시 계산(invsqrt, 합 1)
def human_fit(rows, label):
    rr = rows.copy()
    nt = rr.groupby("task_id").size()
    fam = rr.groupby("task_id").task_family.first()
    fsize = fam.groupby(fam).transform("size")  # 가족 내 과제 수
    wt = 1.0 / nt.reindex(rr.task_id).to_numpy() / np.sqrt(fsize.reindex(rr.task_id).to_numpy())
    wt = wt / wt.sum()
    x = np.log2(rr.human_minutes.to_numpy()); y = rr.score_binarized.to_numpy().astype(float)
    a, bq, p50, p80 = T.horizons(x, y, wt)
    return dict(label=label, rows=int(len(rr)), p50_min=p50, p80_min=p80, slope=float(bq))
hf = [human_fit(h, "baseline+estimate 행 모두(공개 자료 그대로 가중치 재계산)"),
      human_fit(b, "baseline 시도만"),
      human_fit(b[b.task_source != "SWAA"], "baseline, SWAA 제외"),
      human_fit(b[b.task_id.isin(g[g.n < 70].index)], "baseline, 시도 70회 과제 제외")]
out["human_horizon"] = hf
# 같은 사람 시도로 성공만 센 편향: 시도 시간이 t_task보다 짧은 성공 비율 (성공 시도 시간 / t_task)
ratio = (s.dur / s.human_minutes)
out["success_time_ratio"] = dict(median=float(ratio.median()), p10=float(ratio.quantile(.1)), p90=float(ratio.quantile(.9)))
# 7) 과제 구성
tt = tasks.copy()
bins = [0, 1/6, 0.5, 1, 4, 16, 64, 256, 480.5, 1e9]
lab = ["<10s", "10-30s", "30-60s", "1-4m", "4-16m", "16-64m", "64-256m", "256-480m", ">480m"]
tt["bin"] = pd.cut(tt.human_minutes, bins, labels=lab, right=False)
comp = {}
for k in lab:
    sub = tt[tt.bin == k]
    comp[k] = dict(n=int(len(sub)), SWAA=int((sub.task_source == "SWAA").sum()),
                   HCAST=int((sub.task_source == "HCAST").sum()), RE=int((sub.task_source == "RE-Bench").sum()),
                   estimate=int((sub.human_source == "estimate").sum()))
out["composition"] = comp
# 8) 성공 확률 곡선이 측정되는 구간의 과제 수: 모델 p50 주변 4배 안 과제 수
ref = json.load(open(T.ROOT / "analysis" / "refit_results.json"))["models"]
near = {}
for m in ["GPT-4o", "o1", "Claude 3.7 Sonnet", "o3", "GPT-5", "GPT-5.1-Codex-Max", "Claude Opus 4.5"]:
    p = ref[m]["p50_min"]
    near[m] = dict(p50=p, tasks_within_4x=int(((tt.human_minutes > p / 4) & (tt.human_minutes < p * 4)).sum()),
                   tasks_longer=int((tt.human_minutes > p).sum()),
                   families_within_4x=int(tt[(tt.human_minutes > p / 4) & (tt.human_minutes < p * 4)].task_family.nunique()))
out["tasks_near_horizon"] = near
# 9) 그림 3 오른쪽 근사 재현: 과제별 평균 성공률(논문 시점 12모델 평균)을 log2(분)에 OLS
frontier = ["GPT-2", "davinci-002 (GPT-3)", "gpt-3.5-turbo-instruct", "GPT-4 0314", "GPT-4 1106", "GPT-4o",
            "Claude 3.5 Sonnet (Old)", "o1-preview", "Claude 3.5 Sonnet (New)", "o1", "Claude 3.7 Sonnet", "o3"]
fm = df[df.alias.isin(frontier)].groupby(["alias", "task_id"]).score_binarized.mean().groupby("task_id").mean()
x = np.log2(tasks.human_minutes.reindex(fm.index))
sl, ic = np.polyfit(x, fm.to_numpy(), 1)
r2 = float(np.corrcoef(x, fm)[0, 1] ** 2)
out["fig3_repro"] = dict(slope_per_log2=float(sl), intercept=float(ic), r2=r2, n_tasks=int(len(fm)),
                         paper="y=-0.07x+0.66, R2=0.83 (x의 단위 불명, 논문 그림 3 오른쪽)")
(T.ROOT / "analysis" / "baseline_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
for k, v in out.items():
    print(k, json.dumps(v, ensure_ascii=False, default=str)[:900])
