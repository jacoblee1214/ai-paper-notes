"""R4: 표의 "mean acc" 정의 후보를 표 46개 행(기준선 제외)에서 시험한다. 학습·추론 없음, 표 값만 쓴다.
후보: 산술평균, 속성 하나를 뺀 5개 평균(6가지), 중앙값, 기하평균, 조화평균, 속성 가중 평균(단체 위의 최소제곱, 비음수·합 1),
인물별 정답 수가 속성 사이에서 독립이라는 가정 하의 값(독립 가정은 평균을 바꾸지 않으므로 제외).
출력: analysis/mean_def_results.json
실행(폴더 안): python3 analysis/mean_def_test.py
"""
import json
from pathlib import Path

import numpy as np
from scipy import optimize

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_tables import FIG1A, FIG17, FIG3_LEFT, FIG3_RIGHT

ROOT = Path(__file__).resolve().parents[1]
rows = []
for nm, tab in [("fig3_left", FIG3_LEFT), ("fig3_right", FIG3_RIGHT), ("fig17", FIG17), ("fig1a", FIG1A)]:
    for r, v in tab:
        if r != "baseline":
            rows.append((nm, r, v[0], np.array(v[1:])))
y = np.array([r[2] for r in rows])
X = np.stack([r[3] for r in rows])
ATTR = ["b_date", "b_city", "univ", "major", "c_name", "c_city"]


def stats(pred):
    e = pred - y
    return {"mean_err": round(float(e.mean()), 3), "mae": round(float(np.abs(e).mean()), 3), "max_abs": round(float(np.abs(e).max()), 3),
            "n_within_0.05": int((np.abs(e) <= 0.05 + 1e-9).sum()), "n_within_0.15": int((np.abs(e) <= 0.15 + 1e-9).sum())}


res = {"n_rows": len(rows), "candidates": {}}
res["candidates"]["arith"] = stats(X.mean(1))
for j, a in enumerate(ATTR):
    res["candidates"][f"drop_{a}"] = stats(np.delete(X, j, 1).mean(1))
res["candidates"]["median"] = stats(np.median(X, 1))
res["candidates"]["geometric"] = stats(np.exp(np.log(np.maximum(X, 0.05)).mean(1)))
res["candidates"]["harmonic"] = stats(6 / (1 / np.maximum(X, 0.05)).sum(1))
res["candidates"]["fraction_all_correct_if_independent"] = stats(np.prod(X / 100, 1) * 100)
# 가중 평균: min ||X w - y||, w >= 0, sum w = 1 (SLSQP, 결정적)
f = lambda w: np.sum((X @ w - y) ** 2)
w0 = np.full(6, 1 / 6)
r = optimize.minimize(f, w0, method="SLSQP", bounds=[(0, 1)] * 6, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"maxiter": 500, "ftol": 1e-12})
res["candidates"]["weighted_fit"] = stats(X @ r.x)
res["weighted_fit_weights"] = dict(zip(ATTR, r.x.round(3).tolist()))
# 가중치를 자유(합 제약 없음)로 두면 어떤가
wf, *_ = np.linalg.lstsq(X, y, rcond=None)
res["unconstrained_lstsq_weights"] = dict(zip(ATTR, wf.round(3).tolist()))
res["unconstrained_lstsq_sum"] = round(float(wf.sum()), 3)
res["candidates"]["unconstrained_lstsq"] = stats(X @ wf)
# 속성별 차이와의 관계: 산술평균 - 표 평균 대 각 속성 값의 상관
gap = X.mean(1) - y
res["gap_corr_with_attr"] = {a: round(float(np.corrcoef(gap, X[:, j])[0, 1]), 2) for j, a in enumerate(ATTR)}
res["gap_by_figure"] = {nm: {"n": int(sum(1 for q in rows if q[0] == nm)), "gap_mean": round(float(np.mean([g for q, g in zip(rows, gap) if q[0] == nm])), 3),
                             "gap_min": round(float(min(g for q, g in zip(rows, gap) if q[0] == nm)), 3), "gap_max": round(float(max(g for q, g in zip(rows, gap) if q[0] == nm)), 3)}
                        for nm in ["fig3_left", "fig3_right", "fig17", "fig1a"]}
(ROOT / "analysis" / "mean_def_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
