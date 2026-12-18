"""METR식 계층 부트스트랩(과제 가족 -> 과제 -> 실행)으로 모델별 p50·p80 분포를 만든다.

- 과제 표본(가족, 과제)은 모든 모델이 공유한다. 실행은 (과제, 모델) 묶음마다 따로 복원추출한다.
  METR 코드(bootstrap.py)와 같은 구조다. 가중치는 다시 정규화하지 않는다(두 번 뽑힌 과제는 두 번 센다).
- 뽑힌 횟수를 가중치에 곱해 원자료 행에 대한 가중 로지스틱 적합으로 처리한다(행 복사 없음).
사용법: python3 bootstrap_horizons.py B 시작시드 [저장이름]
출력: ../.scratch/boot_<이름>.npz (p50, p80: B x 모델 수, 모델 이름)
"""
import sys
import time
import numpy as np
import th_core as T

B = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SEED0 = int(sys.argv[2]) if len(sys.argv) > 2 else 42
NAME = sys.argv[3] if len(sys.argv) > 3 else "boot"

df = T.load_runs()
df = df[df.alias != "human"].reset_index(drop=True)
agents = sorted(df.alias.unique())

tasks = sorted(df.task_id.unique())
t_index = {t: i for i, t in enumerate(tasks)}
fam_of = df.drop_duplicates("task_id").set_index("task_id").task_family
families = sorted(fam_of.unique())
tasks_in_fam = [np.array([t_index[t] for t in fam_of.index[fam_of == f]]) for f in families]

row_task = df.task_id.map(t_index).to_numpy()
row_agent = df.alias.map({a: i for i, a in enumerate(agents)}).to_numpy()
x_all = np.log2(df.human_minutes.to_numpy())
y_all = df.score_binarized.to_numpy().astype(float)
w_all = df.invsqrt_task_weight.to_numpy()

# (과제, 모델) 묶음
key = row_task.astype(np.int64) * len(agents) + row_agent
order = np.argsort(key, kind="stable")
x_s, y_s, w_s = x_all[order], y_all[order], w_all[order]
agent_s = row_agent[order]
task_s = row_task[order]
uk, start, cnt = np.unique(key[order], return_index=True, return_counts=True)
grp_task = (uk // len(agents)).astype(int)
G = len(uk)

a_idx = [np.flatnonzero(agent_s == i) for i in range(len(agents))]
p50 = np.full((B, len(agents)), np.nan)
p80 = np.full((B, len(agents)), np.nan)
t0 = time.time()
for b in range(B):
    rng = np.random.default_rng(SEED0 + b)
    fam_draw = rng.integers(0, len(families), size=len(families))
    c_task = np.zeros(len(tasks), dtype=np.int64)
    for f in fam_draw:
        ti = tasks_in_fam[f]
        np.add.at(c_task, ti[rng.integers(0, len(ti), size=len(ti))], 1)
    draws = c_task[grp_task] * cnt  # 묶음별 뽑을 횟수
    g_rep = np.repeat(np.arange(G), draws)
    u = rng.random(len(g_rep))
    idx = start[g_rep] + (u * cnt[g_rep]).astype(np.int64)
    m = np.bincount(idx, minlength=len(x_s)).astype(float)
    w = w_s * m
    for ai in range(len(agents)):
        sel = a_idx[ai]
        ws = w[sel]
        ys = y_s[sel]
        if ws.sum() == 0:
            continue
        yb = np.average(ys, weights=ws)
        if yb <= 0.0 or yb >= 1.0:
            continue
        a, bb = T.fit_logistic(x_s[sel], ys, ws)
        if bb >= 0:
            continue
        p50[b, ai] = T.p_at(a, bb, 0.5)
        p80[b, ai] = T.p_at(a, bb, 0.8)
print(f"B={B} 소요 {time.time()-t0:.1f}s, NaN 비율 {np.isnan(p50).mean():.4f}")
np.savez(T.ROOT / ".scratch" / f"boot_{NAME}.npz", p50=p50, p80=p80, agents=np.array(agents))
