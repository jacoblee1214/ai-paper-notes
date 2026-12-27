"""그림 4에서 읽은 점·곡선(analysis/fig4_reads.json)으로 식 3(가중치 정밀도 Pw)의 N_eff 꼴을 다시 시험한다. 표본 추출 없이 최소제곱만 쓴다.
L = A N_eff^-alpha + B D^-alpha + E,  N_eff = N (1 - exp(-(Pw/g - n)))  (오프셋 꼴) 또는 N (1 - exp(-Pw/g)) (오프셋 없는 꼴).
N은 명목값(30, 60, 110, 220M), D는 패널 제목(3.3B, 13.1B, 26.2B)을 쓴다. 표 2의 A, B, E, alpha, g_w, n_w는 부록 K 값이다.

섹션
  G1 표 2 상수 그대로(재적합 없음): 읽은 곡선·점과의 차이, 오프셋 꼴 대 오프셋 없는 꼴
  G2 곡선(논문의 적합선)에서 g_w, n_w 복구: A, B, E, alpha를 표 2로 고정하고 100점 x 10곡선에 최소제곱
  G3 점에서 g_w, n_w 재적합(A, B, E, alpha 고정): 오프셋 꼴 대 오프셋 없는 꼴, 표준오차
  G4 점에서 A, B, E, alpha, g_w, n_w 전부 자유 적합(60점, 모수 6개)
실행(논문 폴더에서): OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 analysis/fig4_refit.py   (numpy, scipy)
결과: analysis/fig4_refit_results.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "fig4_reads.json").read_text())
A, ALPHA, B, E = 4.299e3, 0.4965, 1.806e4, 2.7648
GW, NW = 2.6745, 0.3037
NOM = {"30M": 30e6, "60M": 60e6, "110M": 110e6, "220M": 220e6}
TOKN = {"3.3B": 3.3e9, "13.1B": 13.1e9, "26.2B": 26.2e9}


def collect(kind):
    rows = []
    for t, v in R.items():
        for s, d in v.items():
            for p, y in d[kind]:
                rows.append((NOM[s], TOKN[t], p, y))
    return np.array(rows)


def model(th, X, form, fixed=True):
    N, D, P, _ = X.T
    if fixed:
        a, b, e, al = A, B, E, ALPHA
        g, n = th[0], (th[1] if form == "off" else 0.0)
    else:
        a, b, e, al = th[0], th[1], th[2], th[3]
        g, n = th[4], (th[5] if form == "off" else 0.0)
    f = 1 - np.exp(-(P / g - n))
    ne = N * np.maximum(f, 1e-9)
    return a * ne ** (-al) + b * D ** (-al) + e


def stats(res, X):
    return {"MAE": float(np.abs(res).mean()), "RMSE": float(np.sqrt((res ** 2).mean())), "max_abs": float(np.abs(res).max()), "mean": float(res.mean())}


def fit(X, form, fixed=True, th0=None, bounds=None):
    kw = {"bounds": bounds} if bounds else {}
    r = least_squares(lambda th: model(th, X, form, fixed) - X[:, 3], th0, **kw)
    n, k = len(X), len(r.x)
    s2 = (r.fun ** 2).sum() / (n - k)
    try:
        se = np.sqrt(np.diag(s2 * np.linalg.inv(r.jac.T @ r.jac)))
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    return r, se


OUT = {}
Xp, Xc = collect("points"), collect("curve")
OUT["n_points"], OUT["n_curve_points"] = len(Xp), len(Xc)

# G1
OUT["G1"] = {}
for form, th in [("off", [GW, NW]), ("none", [GW])]:
    OUT["G1"][form] = {"vs_curve": stats(model(th, Xc, form) - Xc[:, 3], Xc), "vs_points": stats(model(th, Xp, form) - Xp[:, 3], Xp)}
# 곡선 대비 점: 읽은 점이 곡선에서 얼마나 떨어지는가
curve_at_pts = []
for t, v in R.items():
    for s, d in v.items():
        cx = np.array([c[0] for c in d["curve"]]); cy = np.array([c[1] for c in d["curve"]])
        for p, y in d["points"]:
            curve_at_pts.append(y - np.interp(p, cx, cy))
OUT["G1"]["points_minus_read_curve"] = stats(np.array(curve_at_pts), None)

# G2
OUT["G2"] = {}
for form, th0 in [("off", [2.5, 0.3]), ("none", [2.5])]:
    r, se = fit(Xc, form, True, th0)
    OUT["G2"][form] = {"theta": r.x.tolist(), "se": se.tolist(), "RMSE": float(np.sqrt((r.fun ** 2).mean())), "max_abs": float(np.abs(r.fun).max())}

# G3
OUT["G3"] = {}
for form, th0 in [("off", [2.5, 0.3]), ("none", [2.5])]:
    r, se = fit(Xp, form, True, th0)
    OUT["G3"][form] = {"theta": r.x.tolist(), "se": se.tolist(), "RMSE": float(np.sqrt((r.fun ** 2).mean())), "max_abs": float(np.abs(r.fun).max()), "SSE": float((r.fun ** 2).sum())}

# G4: 전부 자유(곡선 대 점)
OUT["G4"] = {}
for nm, X in [("points", Xp), ("curve", Xc)]:
    for form, th0 in [("off", [A, B, E, ALPHA, 2.5, 0.3]), ("none", [A, B, E, ALPHA, 2.5])]:
        r, se = fit(X, form, False, th0, bounds=(np.r_[1, 1, 0, 0.05, 0.3, -1][:len(th0)], np.r_[1e6, 1e7, 3.5, 1.5, 20, 3][:len(th0)]))
        OUT["G4"][f"{nm}_{form}"] = {"theta(A,B,E,alpha,g[,n])": [float(x) for x in r.x], "se": [float(x) for x in se], "RMSE": float(np.sqrt((r.fun ** 2).mean())),
                                      "SSE": float((r.fun ** 2).sum())}
# 지수 쪽: 점에서 Pw = 3 -> 8 의 손실 하락 크기(읽은 값)와 두 꼴의 표 2 예측
drop = {}
for t, v in R.items():
    for s, d in v.items():
        pts = dict(d["points"])
        drop[f"{t}/{s}"] = {"읽은 점 L(3)-L(8)": round(pts[3.0] - pts[8.0], 4) if 3.0 in pts and 8.0 in pts else None}
OUT["drop"] = drop
# G5: 곡선에서 복구한 (g, n)과 표 2의 (g, n)이 주는 N_eff/N 곡선의 차이 (g와 n은 서로 보완하므로 값이 아니라 곡선을 비교)
th_c = OUT["G4"]["curve_off"]["theta(A,B,E,alpha,g[,n])"]
OUT["G5"] = {"P": [3, 4, 5, 6, 7, 8], "Neff/N_fig4_curve_fit(g=%.3f, n=%.3f)" % (th_c[4], th_c[5]): [round(float(1 - np.exp(-(p / th_c[4] - th_c[5]))), 4) for p in [3, 4, 5, 6, 7, 8]],
             "Neff/N_table2(g=2.6745, n=0.3037)": [round(float(1 - np.exp(-(p / GW - NW))), 4) for p in [3, 4, 5, 6, 7, 8]]}
(HERE / "fig4_refit_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False))
print(json.dumps({k: OUT[k] for k in ["G1", "G2", "G3", "G4"]}, indent=1)[:6000])
