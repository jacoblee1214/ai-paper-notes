"""refit_dc.py 결과(R*_D의 구간이 넓음)를 더 파고드는 점검.

1) R*_D, R*_N의 2차원 손실 지형: 최솟값에서 손실이 얼마 이내(허용 오차)인 영역
2) 기준선 계수(a,b,e,alpha)도 자유롭게 둔 7모수 적합과 그 부트스트랩
3) 세 IsoFLOP 계열(2.8B/55B, 4.2B/84B, 8.7B/178B)에서 Chinchilla식 B, beta만 믿고 실측 유효 데이터 D'/D를 직접 역산
4) 시드 4개 실행(2.8B, 55B)의 시드 간 표준편차와 1에폭 대비 4에폭 손실 차이
입력: data/parametric_fit.ipynb, analysis/runs_182.csv. 출력: analysis/refit_dc_robust_results.json
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import dc_law as dc  # noqa: E402
from refit_dc import huber, r2, fit_rstar  # noqa: E402

RNG = np.random.default_rng(1)
rows = list(csv.DictReader(open(ROOT / "analysis" / "runs_182.csv")))
p = np.array([float(r["params"]) for r in rows]); t = np.array([float(r["total_tokens"]) for r in rows])
u = np.array([float(r["unique_tokens"]) for r in rows]); y = np.array([float(r["val_loss"]) for r in rows])
c = dict(dc.COEF)
out = {}

# 1) 2차원 지형
grid_rd = np.geomspace(1, 1000, 40); grid_rn = np.geomspace(0.05, 100, 40)
land = np.array([[huber(np.log(dc.loss(p, t, u, c, rd_star=a, rn_star=b)) - np.log(y)).sum() for b in grid_rn] for a in grid_rd])
mn = land.min(); i, j = np.unravel_index(land.argmin(), land.shape)
out["landscape"] = dict(min_loss=float(mn), argmin_RD=float(grid_rd[i]), argmin_RN=float(grid_rn[j]),
                        paper_point_loss=float(huber(np.log(dc.loss(p, t, u, c)) - np.log(y)).sum()))
for tol in (1e-4, 5e-4, 1e-3):
    m = land <= mn + tol
    out["landscape"][f"RD_range_within_{tol}"] = [float(grid_rd[m.any(1)].min()), float(grid_rd[m.any(1)].max())]
    out["landscape"][f"RN_range_within_{tol}"] = [float(grid_rn[m.any(0)].min()), float(grid_rn[m.any(0)].max())]
    out["landscape"][f"frac_grid_within_{tol}"] = float(m.mean())
# 상관: 같은 손실 등고선 위에서 R*_D와 R*_N이 함께 움직이는지
out["landscape"]["best_RN_for_each_RD"] = [dict(RD=float(grid_rd[k]), RN=float(grid_rn[land[k].argmin()]), loss=float(land[k].min())) for k in range(0, 40, 4)]


# 2) 7모수 적합
def fit7(idx, starts):
    pp, tt, uu, yy = p[idx], t[idx], u[idx], y[idx]

    def f(q):
        cc = dict(a=q[0], b=q[1], e=q[2], alpha=q[3], beta=q[3], rd_star=np.exp(q[4]), rn_star=np.exp(q[5]))
        return huber(np.log(dc.loss(pp, tt, uu, cc, cc["rd_star"], cc["rn_star"])) - np.log(yy)).sum()
    best = (np.inf, None)
    for s in starts:
        r = minimize(f, s, method="L-BFGS-B", bounds=[(0, 30), (0, 30), (-3, 3), (0.05, 1.5), (-3, 9), (-3, 9)])
        if r.fun < best[0]:
            best = (r.fun, r.x)
    q = best[1]
    cc = dict(a=q[0], b=q[1], e=q[2], alpha=q[3], beta=q[3])
    return best[0], cc, float(np.exp(q[4])), float(np.exp(q[5]))


S7 = [(6.26, 7.30, 0.63, 0.353, np.log(rd), np.log(rn)) for rd in (5, 15, 60) for rn in (1, 5)] + [(5, 6, 0.3, 0.3, np.log(10), np.log(3))]
fl, cc, rd7, rn7 = fit7(np.arange(len(y)), S7)
pr7 = dc.loss(p, t, u, cc, rd7, rn7)
res7 = pr7 - y
out["free_baseline_fit"] = dict(fit_loss=float(fl), R2=float(r2(y, pr7)), mae=float(np.abs(res7).mean()), bias=float(res7.mean()),
                                a=cc["a"], b=cc["b"], e=cc["e"], alpha=cc["alpha"], RD=rd7, RN=rn7)
bs = []
for _ in range(120):
    idx = RNG.integers(0, len(y), len(y))
    _, _, a_, b_ = fit7(idx, S7[:4])
    bs.append((a_, b_))
bs = np.array(bs)
out["free_baseline_fit"]["bootstrap_RD_pct"] = [float(np.percentile(bs[:, 0], q)) for q in (2.5, 50, 97.5)]
out["free_baseline_fit"]["bootstrap_RN_pct"] = [float(np.percentile(bs[:, 1], q)) for q in (2.5, 50, 97.5)]

# 3) 실측 유효 데이터 D'/D (N 고정, 총 토큰 D 고정, 고유 토큰만 변화): L(U)-L(Umax) = B (D'^-beta - D^-beta)
A_, B_, E_, al, be, G = dc.chinchilla_consts(c)
series = {"2.8B/55B": (2.81e9, 55e9), "4.2B/84B": (4.2465e9, 84e9), "8.7B/178B": (8.67e9, 178e9)}
emp = {}
for k, (N, D) in series.items():
    sel = [i for i in range(len(y)) if np.isclose(p[i], N) and np.isclose(t[i], D)]
    sel.sort(key=lambda i: -u[i])
    Lref = y[sel[0]]
    entries = []
    for i in sel:
        ep = D / u[i]
        Dp = ((y[i] - Lref) / B_ + D ** (-be)) ** (-1 / be)
        pred15 = float(dc.effective(u[i], max(ep - 1, 0), 15.387756) / D)
        pred95 = float(dc.effective(u[i], max(ep - 1, 0), 95.5) / D)
        pred6 = float(dc.effective(u[i], max(ep - 1, 0), 6.0) / D)
        entries.append(dict(unique_B=u[i] / 1e9, epochs=float(ep), loss=float(y[i]), emp_Dprime_over_D=float(Dp / D),
                            law_RD15=pred15, law_RD95=pred95, law_RD6=pred6))
    emp[k] = entries
out["empirical_effective_data"] = emp

# 4) 시드와 1에폭 대비 4에폭 차이 (노트북 전체 딕셔너리에서 seed 줄 파싱)
nb = json.loads((ROOT / "data" / "parametric_fit.ipynb").read_text())
allcell = next(''.join(x["source"]) for x in nb["cells"] if x["cell_type"] == "code" and "NAMES_TO_VAL_LOSSES" in ''.join(x["source"]))
allcell = allcell.split("TOKENS_MAP")[0]
seeds = {}
for line in allcell.split("\n"):
    m = re.match(r'\s*"(2b855b(\d+)bc4seed(\d))":\s*([0-9.]+E[+-][0-9]+)', line)
    if m:
        seeds.setdefault(int(m.group(2)), []).append(float(m.group(4)))
out["seed_runs_2.8B_55B"] = {str(k): dict(n=len(v), mean=float(np.mean(v)), sd=float(np.std(v, ddof=1))) for k, v in sorted(seeds.items())}
sd_pool = float(np.sqrt(np.mean([np.var(v, ddof=1) for v in seeds.values() if len(v) > 1])))
out["pooled_seed_sd_loss"] = sd_pool
# 1에폭 대비 4에폭(고유 토큰 = 총/4) 손실 차이, 비율
def get(N, D, U):
    for i in range(len(y)):
        if np.isclose(p[i], N) and np.isclose(t[i], D) and np.isclose(u[i], U):
            return float(y[i])
d4 = {}
for k, (N, D, U1, U4) in {"2.8B": (2.81e9, 55e9, 55e9, 14e9), "4.2B": (4.2465e9, 84e9, 84e9, 21e9), "8.7B": (8.67e9, 178e9, 178e9, 44e9)}.items():
    l1, l4 = get(N, D, U1), get(N, D, U4)
    d4[k] = dict(loss_1ep=l1, loss_4ep=l4, diff=l4 - l1, pct=100 * (l4 - l1) / l1, diff_over_seed_sd=(l4 - l1) / sd_pool)
out["one_vs_four_epochs"] = d4
# 2.8B: 4개 시드 평균의 4에폭(14B) 차이
if 14 in seeds:
    m14 = float(np.mean(seeds[14])); m55 = get(2.81e9, 55e9, 55e9)
    out["one_vs_four_epochs"]["2.8B_seed_mean_14B"] = dict(mean_4ep=m14, loss_1ep=m55, diff=m14 - m55, pct=100 * (m14 - m55) / m55)
Path(ROOT / "analysis" / "refit_dc_robust_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
print(json.dumps(out, indent=1, ensure_ascii=False, default=float))

# 5) 민감도: (a) 자료항 B를 s배 했을 때 4에폭의 실측 D'/D, (b) 두 적합의 효율적 경계(C=9.3e21, U=25B)
sens = {}
for k, (N, D) in series.items():
    sel = sorted([i for i in range(len(y)) if np.isclose(p[i], N) and np.isclose(t[i], D)], key=lambda i: -u[i])
    Lref = y[sel[0]]
    i4 = min(sel, key=lambda i: abs(D / u[i] - 4))
    sens[k] = {f"B x{sc}": float(((y[i4] - Lref) / (B_ * sc) + D ** (-be)) ** (-1 / be) / D) for sc in (0.5, 1, 2, 4)}
out["empirical_Dprime_over_D_at_4epochs_sensitivity_to_B"] = sens
c7 = dict(cc); c7.update(rd_star=rd7, rn_star=rn7)
fr = {}
for name, cx in (("paper_coef_RD15.4_RN5.3", dict(dc.COEF)), ("free_baseline_7param", c7)):
    Nn, Dd, Ll = dc.constrained_opt(9.3e21, 25e9, cx)
    Nc, Dc = dc.chinchilla_opt(9.3e21, cx)
    fr[name] = dict(N_opt=Nn, D_opt=Dd, epochs=Dd / 25e9, N_chinchilla=Nc, D_chinchilla=Dc, N_ratio_vs_chinchilla=Nn / Nc)
out["frontier_C9.3e21_U25B"] = fr
Path(ROOT / "analysis" / "refit_dc_robust_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
print(json.dumps({k: out[k] for k in ("empirical_Dprime_over_D_at_4epochs_sensitivity_to_B", "frontier_C9.3e21_U25B")}, indent=1))

# 6) 같은 N, D에서 고유 토큰만 줄였을 때의 손실 증가(기준: 가장 큰 U): 실측 대 세 가지 법칙
incs = {}
laws = {"paper_RD15.4_RN5.3": (dict(dc.COEF), 15.387756, 5.309743), "fit_RD95.5_RN1.7": (dict(dc.COEF), 95.5, 1.7055),
        "free_baseline_7param": (cc, rd7, rn7)}
for k, (N, D) in series.items():
    sel = sorted([i for i in range(len(y)) if np.isclose(p[i], N) and np.isclose(t[i], D)], key=lambda i: -u[i])
    base = sel[0]
    rowsx = []
    for i in sel[1:]:
        r_ = dict(epochs=float(D / u[i]), measured=float(y[i] - y[base]))
        for nm, (cx, a_, b_) in laws.items():
            r_[nm] = float(dc.loss(p[i], t[i], u[i], cx, a_, b_) - dc.loss(p[base], t[base], u[base], cx, a_, b_))
        rowsx.append(r_)
    incs[k] = rowsx
out["loss_increase_vs_1epoch"] = incs
errs = {nm: float(np.sqrt(np.mean([(r_[nm] - r_["measured"]) ** 2 for v in incs.values() for r_ in v]))) for nm in laws}
out["loss_increase_rmse"] = errs
Path(ROOT / "analysis" / "refit_dc_robust_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
print(json.dumps({k: out[k] for k in ("loss_increase_rmse",)}, indent=1))
for k, v in incs.items():
    for r_ in v:
        print(k, round(r_["epochs"], 1), "meas %.4f" % r_["measured"], " ".join("%s %.4f" % (nm[:8], r_[nm]) for nm in laws))

# 7) 적합에서 뺀 점(노트북 "outliers removed" 셀에서 주석 처리된 실행): 법칙이 얼마나 빗나가는가
from refit_dc import parse_name  # noqa: E402
nb2 = json.loads((ROOT / "data" / "parametric_fit.ipynb").read_text())
cell25 = next(''.join(x["source"]) for x in nb2["cells"] if x["cell_type"] == "code" and "ADDED LATERON" in ''.join(x["source"]) and '#"2b84b4b"' in ''.join(x["source"]))
cell25 = cell25.split("TOKENS_MAP")[0]
excl = []
for line in cell25.split("\n"):
    m = re.match(r'\s*#\s*"([0-9a-z]+)":\s*([0-9.]+E[+-][0-9]+)', line)
    if m and not m.group(1).endswith("dedup"):
        try:
            n_, d_, u_ = parse_name(m.group(1))
        except Exception:
            continue
        if u_ <= d_:
            L_ = float(m.group(2)); pr_ = float(dc.loss(n_, d_, u_, dict(dc.COEF)))
            excl.append(dict(name=m.group(1), params=n_, total=d_, unique=u_, epochs=d_ / u_, measured=L_, law=pr_, law_minus_measured=pr_ - L_))
out["excluded_from_fit"] = excl
print("excluded", len(excl))
for e_ in sorted(excl, key=lambda r: -r["epochs"])[:14]:
    print(e_["name"], round(e_["epochs"], 1), round(e_["measured"], 3), round(e_["law"], 3), round(e_["law_minus_measured"], 3))
Path(ROOT / "analysis" / "refit_dc_robust_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
