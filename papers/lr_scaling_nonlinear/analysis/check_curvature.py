"""표 1 곡률 재계산, 격자 해상도·추정기 민감도 점검. 결과: check_curvature_results.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_data import grid, PARAMS
from lrfit import cubic_min, quad_min_window, quad_coef

HERE = os.path.dirname(os.path.abspath(__file__))
g = grid()
STEP_TOK = 5e5
out = {"notes": {}}


def optima(dim, ks_use=None, est="cubic"):
    steps, ks, V = g[dim]
    rows = []
    for i, s in enumerate(steps):
        k = ks; v = V[i]
        if ks_use is not None:
            sel = np.isin(k, ks_use); k = k[sel]; v = v[sel]
        m = np.isfinite(v)
        if m.sum() < 5:
            continue
        x = -k[m].astype(float)
        if est == "cubic":
            b, se, st = cubic_min(x, v[m])
        elif est == "quad5":
            b, se, st = quad_min_window(x, v[m], 2), np.nan, "ok"
        elif est == "quad3":
            b, se, st = quad_min_window(x, v[m], 1), np.nan, "ok"
        elif est == "argmin":
            b, se, st = float(x[np.argmin(v[m])]), np.nan, "ok"
        rows.append((s, b, se, st, int(m.sum()), float(x[np.argmin(v[m])])))
    return rows

# 1) 격자 점수와 결측
cov = {}
for dim in g:
    steps, ks, V = g[dim]
    cov[PARAMS[dim] / 1e6] = {"n_steps": int(len(steps)), "ks": ks.tolist(),
                              "complete_rows": int(np.isfinite(V).all(1).sum()),
                              "rows_ge5": int((np.isfinite(V).sum(1) >= 5).sum())}
out["coverage"] = cov

# 2) 최적점 표 (3차 적합)
opt = {}
for dim in g:
    rows = optima(dim)
    opt[dim] = rows
    out.setdefault("optima_cubic", {})[str(int(PARAMS[dim]/1e6))] = [
        {"D_B": r[0] * STEP_TOK / 1e9, "log2eta": r[1], "se": r[2], "status": r[3], "npts": r[4], "grid_argmin": r[5]} for r in rows]

# 3) 표 1 재계산: 데이터축 곡률(고정 N, x=log2 D). D 구간 두 가지.
paper_t1_raw = {22: 0.0166, 64: 0.0619, 124: 0.0372, 203: 0.0496, 417: 0.0387, 707: 0.0098}
paper_t1_eff = {22: 0.0055, 64: 0.0057, 124: 0.0029, 203: 0.0179, 417: 0.0015, 707: 0.0065}
t1d = {}
for dim in g:
    N = int(PARAMS[dim] / 1e6)
    r = opt[dim]
    D = np.array([x[0] * STEP_TOK for x in r]); b = np.array([x[1] for x in r]); se = np.array([x[2] for x in r])
    ok = np.isfinite(b)
    res = {}
    for name, lo, hi in [("all_5_100B", 0, 1e12), ("ge10B", 1e10, 1e12), ("20_100B", 2e10, 1e12), ("le50B", 0, 5e10)]:
        s = ok & (D >= lo) & (D <= hi)
        if s.sum() < 5:
            continue
        a, ase, _ = quad_coef(np.log2(D[s]), b[s])
        res[name] = {"a": a, "se_ols": ase, "n": int(s.sum())}
    t1d[N] = res
    t1d[N]["paper_a_raw"] = paper_t1_raw[N]
out["table1_data_axis"] = t1d

# 4) 모델축 곡률 (고정 D). 공통 D가 다섯 개 이상 필요. 1072M은 공개 자료에 없음.
targets = {33.54: 25000, 34.03: 35000, 34.54: 50000, 35.03: 70000, 35.54: 100000, 36.13: 150000}
paper_model_raw = {33.54: 0.0223, 34.03: 0.0309, 34.54: 0.0395, 35.03: 0.0440, 35.54: 0.0440, 36.13: 0.0449}
t1m = {}
for lg, st in targets.items():
    xs, ys = [], []
    for dim in g:
        for x in opt[dim]:
            if x[0] == st and np.isfinite(x[1]):
                xs.append(np.log2(PARAMS[dim])); ys.append(x[1])
    if len(xs) >= 4:
        a, ase, coef = quad_coef(np.array(xs), np.array(ys))
        # 6점 이상이면 추가로 1072M이 없는 점을 감안해 직선 대비 최대 이탈도 적는다
        t1m[lg] = {"a": a, "se_ols": ase, "n_models": len(xs), "paper_a_raw": paper_model_raw[lg],
                   "pts": [[float(p), float(q)] for p, q in zip(xs, ys)]}
out["table1_model_axis"] = t1m

# 5) 곡률이 격자 한 칸보다 얼마나 작은가: 이차식이 코드(chord)에서 벗어나는 최대량 = a (L/2)^2
dev = {}
for dim in g:
    N = int(PARAMS[dim] / 1e6)
    res = t1d[N].get("all_5_100B")
    if res:
        L = np.log2(100 / 5)
        dev[N] = {"a": res["a"], "max_dev_log2eta": res["a"] * (L / 2) ** 2, "span_log2eta": float(np.ptp([x[1] for x in opt[dim] if np.isfinite(x[1])]))}
out["curvature_vs_grid_step"] = dev

# 6) 추정기·격자 민감도: 데이터축 a (전체 D 구간)
sens = {}
for dim in g:
    N = int(PARAMS[dim] / 1e6)
    row = {}
    for label, kw in [("cubic_all", dict(est="cubic")),
                      ("cubic_even_k", dict(est="cubic", ks_use=[8, 10, 12, 14, 16])),
                      ("cubic_odd_k", dict(est="cubic", ks_use=[7, 9, 11, 13, 15])),
                      ("quad5_window", dict(est="quad5")),
                      ("quad3_window", dict(est="quad3")),
                      ("argmin_grid", dict(est="argmin"))]:
        r = optima(dim, **kw)
        D = np.array([x[0] * STEP_TOK for x in r]); b = np.array([x[1] for x in r])
        s = np.isfinite(b)
        if s.sum() >= 5:
            a, ase, coef = quad_coef(np.log2(D[s]), b[s])
            row[label] = {"a": a, "se_ols": ase, "n": int(s.sum()),
                          "slope_lin": float(np.polyfit(np.log2(D[s]), b[s], 1)[0])}
    sens[N] = row
out["sensitivity_data_axis"] = sens

# 7) 외삽: D in [20B,40B] 직선을 100B까지. 예측 - 실측 (log2)
ext = {}
for dim in g:
    N = int(PARAMS[dim] / 1e6)
    r = opt[dim]
    D = np.array([x[0] * STEP_TOK for x in r]); b = np.array([x[1] for x in r])
    fit = np.isfinite(b) & (D >= 2e10) & (D <= 4e10)
    if fit.sum() < 3:
        continue
    c = np.polyfit(np.log2(D[fit]), b[fit], 1)
    e = {}
    for tgt in (5e10, 7.5e10, 1e11):
        i = np.argmin(np.abs(D - tgt))
        if abs(D[i] - tgt) < 1e6 and np.isfinite(b[i]):
            e[f"{tgt/1e9:g}B"] = {"pred": float(np.polyval(c, np.log2(D[i]))), "obs": float(b[i]), "err_log2": float(np.polyval(c, np.log2(D[i])) - b[i]), "n_fit": int(fit.sum())}
    ext[N] = e
out["extrapolation_20_40B"] = ext

json.dump(out, open(os.path.join(HERE, "check_curvature_results.json"), "w"), indent=1, default=float)
print("ok")
