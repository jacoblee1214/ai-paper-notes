"""R2: 보기 표면 특징 조합의 영상 단위 교차검증 조건부 로짓(영상·모델 없음)과 구간별·과제별 길이 효과.
특징: 길이 z·순위 더미, 위치 더미, 질문 겹침, 자카드 중심성, 자막 겹침(자막 있는 영상만), 과제 유형×길이·구간×길이 상호작용.
5겹(같은 videoID는 같은 겹), 분할 시드 5개 평균. numpy, scipy, pandas. 문항·자막 원문은 출력하지 않는다.
입력(gitignore): data/test-00000-of-00001.parquet, data/subtitle.zip. 출력: surface_logit_cv_results.json
"""
import json, math, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
D = HERE.parent / "data"
df = pd.read_parquet(D / "test-00000-of-00001.parquet").reset_index(drop=True)
STOP = set("the and for are was were that this with from have has had not but you your they them their there what which when where who whom how why can could would should will shall may might must into onto over under about after before while during than then also its it's his her she him our out all any each both few more most other some such only own same too very just does did doing being been these those here once again further between through above below off".split())
tk = lambda s: {t for t in re.findall(r"[a-z0-9]+", s.lower()) if len(t) >= 3 and t not in STOP}
zf = zipfile.ZipFile(D / "subtitle.zip")
SUB = {}
for name in zf.namelist():
    if name.endswith(".srt"):
        body = [re.sub(r"<[^>]+>", "", l.strip()) for l in zf.read(name).decode("utf-8", "ignore").splitlines()
                if l.strip() and not l.strip().isdigit() and "-->" not in l]
        SUB[Path(name).stem] = tk(" ".join(body))
strip = lambda o: re.sub(r"^[A-D]\.\s*", "", o)
TASKS = sorted(df.task_type.unique()); DURS = ["short", "medium", "long"]
z = lambda v: (v - v.mean()) / (v.std() + 1e-9)

N = len(df)
F = {k: np.zeros((N, 4)) for k in ("len_z", "longest", "shortest", "words_z", "q_overlap", "jaccard", "sub_overlap")}
POS = np.zeros((N, 4, 4))
for i, r in df.iterrows():
    o = [strip(x) for x in r.options]
    L = np.array([len(x) for x in o], float); W = np.array([len(x.split()) for x in o], float)
    S = [tk(x) for x in o]; qt = tk(r.question)
    F["len_z"][i] = z(L); F["words_z"][i] = z(W)
    F["longest"][i] = (L == L.max()) / max(1, (L == L.max()).sum()); F["shortest"][i] = (L == L.min()) / max(1, (L == L.min()).sum())
    F["jaccard"][i] = z(np.array([np.mean([len(S[a] & S[b]) / max(1, len(S[a] | S[b])) for b in range(4) if b != a]) for a in range(4)]))
    F["q_overlap"][i] = z(np.array([len(S[a] & qt) / max(1, len(S[a])) for a in range(4)]))
    sub = SUB.get(r.videoID)
    if sub is not None:
        F["sub_overlap"][i] = z(np.array([len(S[a] & sub) / max(1, len(S[a])) for a in range(4)]))
    POS[i] = np.eye(4)
y = df.answer.map("ABCD".index).values
vid = df.videoID.values
task_idx = df.task_type.map({t: j for j, t in enumerate(TASKS)}).values
dur_idx = df.duration.map({d: j for j, d in enumerate(DURS)}).values


def build(names, inter):
    cols = [F[n][:, :, None] for n in names if n in F]
    if "pos" in names: cols.append(POS[:, :, :3])
    if inter:  # 길이 z × 과제 유형, 길이 z × 구간
        T = np.eye(len(TASKS))[task_idx]; Du = np.eye(3)[dur_idx]
        cols.append(F["len_z"][:, :, None] * T[:, None, :]); cols.append(F["len_z"][:, :, None] * Du[:, None, :])
    return np.concatenate(cols, 2)


def fit(X, yy, l2=3.0, iters=300):
    w = np.zeros(X.shape[2])
    for _ in range(iters):
        s = X @ w; s -= s.max(1, keepdims=True); p = np.exp(s); p /= p.sum(1, keepdims=True)
        g = -(X[np.arange(len(yy)), yy] - (p[..., None] * X).sum(1)).mean(0) + l2 * w / len(yy)
        w -= 0.5 * g
    return w


def cv(X, seed):
    uv = sorted(set(vid)); rng = np.random.RandomState(seed); rng.shuffle(uv)
    fo = {v: i % 5 for i, v in enumerate(uv)}; f = np.array([fo[v] for v in vid])
    pred = np.zeros(N, int); hit = np.zeros(N)
    for k in range(5):
        tr, te = f != k, f == k
        w = fit(X[tr], y[tr]); s = X[te] @ w
        best = np.isclose(s, s.max(1, keepdims=True))
        hit[te] = [(1.0 / b.sum()) if b[yy] else 0.0 for b, yy in zip(best, y[te])]
    return hit


def wilson(k, n, zz=1.959964):
    p = k / n; d = 1 + zz * zz / n; c = (p + zz * zz / (2 * n)) / d
    h = zz * math.sqrt(p * (1 - p) / n + zz * zz / (4 * n * n)) / d
    return [c - h, c + h]


sets = {
    "position_only": (["pos"], False),
    "length(len_z, longest, shortest)": (["len_z", "longest", "shortest"], False),
    "length+position": (["len_z", "longest", "shortest", "pos"], False),
    "length+position+q_overlap+jaccard": (["len_z", "longest", "shortest", "pos", "q_overlap", "jaccard"], False),
    "all_surface(+sub_overlap)": (["len_z", "longest", "shortest", "pos", "q_overlap", "jaccard", "sub_overlap"], False),
    "all_surface + task/duration x length": (["len_z", "longest", "shortest", "pos", "q_overlap", "jaccard", "sub_overlap"], True),
}
res = {"n": N, "n_videos": len(set(vid)), "folds": 5, "l2": 3.0, "chance": 0.25, "feature_sets": {}}
hits_all = {}
for name, (ns, inter) in sets.items():
    X = build(ns, inter)
    hs = [cv(X, s) for s in range(5)]
    m = float(np.mean([h.mean() for h in hs]))
    res["feature_sets"][name] = {"n_features": X.shape[2], "cv_acc_mean_5_splits": m, "min": float(min(h.mean() for h in hs)),
                                 "max": float(max(h.mean() for h in hs)), "wilson95_at_mean": wilson(round(m * N), N)}
    hits_all[name] = np.mean(hs, 0)
best = hits_all["all_surface + task/duration x length"]
res["by_duration_cv_acc_all_features_with_interactions"] = {d: float(best[df.duration.values == d].mean()) for d in DURS}
res["by_duration_cv_acc_all_surface"] = {d: float(hits_all["all_surface(+sub_overlap)"][df.duration.values == d].mean()) for d in DURS}

# 구간별·과제별 길이 효과(영상이 아니라 보기만): 정답 보기 길이 - 오답 평균 길이의 대응 t와 가장 긴 보기 정확도
rows = []
Ls = np.array([[len(strip(x)) for x in r.options] for _, r in df.iterrows()], float)
dl = Ls[np.arange(N), y] - np.array([np.delete(Ls[i], y[i]).mean() for i in range(N)])
lon = F["longest"][np.arange(N), y]
def effect(mask):
    d = dl[mask]; n = int(mask.sum())
    t = d.mean() / (d.std(ddof=1) / math.sqrt(n)); p = 2 * stats.t.sf(abs(t), n - 1)
    return {"n": n, "mean_diff_chars": float(d.mean()), "t": float(t), "p": float(p), "longest_acc": float(lon[mask].mean()),
            "longest_wilson95": wilson(round(float(lon[mask].sum())), n)}
bd = {d: effect(df.duration.values == d) for d in DURS}
bt = {t: effect(df.task_type.values == t) for t in TASKS}
order = sorted(bt, key=lambda k: bt[k]["p"]); mx = 0
for i, k in enumerate(order):
    mx = max(mx, min(1.0, (len(order) - i) * bt[k]["p"])); bt[k]["p_holm_12"] = mx
res["length_effect_by_duration"] = bd
res["length_effect_by_task_type"] = bt
res["length_effect_all"] = effect(np.ones(N, bool))
res["note"] = ("조건부 로짓(보기 4개 소프트맥스) 5겹, 같은 videoID는 같은 겹, 분할 시드 5개 평균. 과제·구간 상호작용은 특징 수가 늘어 과적합 위험이 있어 홀드아웃 값만 본다. "
               "자막 겹침 특징은 자막 파일이 없는 영상에서 0이다. 길이 효과의 과제별 p는 12개 Holm 보정.")
(HERE / "surface_logit_cv_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps({k: res[k] for k in ("feature_sets", "by_duration_cv_acc_all_surface", "by_duration_cv_acc_all_features_with_interactions", "length_effect_all", "length_effect_by_duration")}, indent=1, ensure_ascii=False))
print({t: (round(v["mean_diff_chars"], 1), round(v["longest_acc"], 3), round(v["p_holm_12"], 4), v["n"]) for t, v in bt.items()})
