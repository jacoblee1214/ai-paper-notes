"""METR 시간 지평 재계산용 공통 함수 (numpy/scipy/pandas만 사용).

자료: METR/eval-analysis-public (커밋 52cb829) 의 runs.jsonl.
저장소 루트(이 파일의 두 단계 위)에 `repo/`로 clone 되어 있다고 가정한다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "repo"
RUNS_10 = REPO / "reports/time-horizon-1-0/data/raw/runs.jsonl"
RUNS_11 = REPO / "reports/time-horizon-1-1/data/raw/runs.jsonl"
RELEASE = REPO / "data/external/release_dates.yaml"

C_REG = 1e5  # METR: regularization 1e-5 -> sklearn C = 1e5


def load_runs(path: Path = RUNS_10) -> pd.DataFrame:
    return pd.read_json(path, lines=True, convert_dates=False)


def load_release_dates() -> dict[str, pd.Timestamp]:
    out = {}
    for line in RELEASE.read_text().splitlines()[1:]:
        if ":" not in line:
            continue
        k, v = line.strip().rsplit(": ", 1)
        out[k] = pd.Timestamp(v)
    return out


def fit_logistic(x, y, w, c=C_REG, iters=60):
    """가중 로지스틱 회귀 (sklearn LogisticRegression(C=c)와 같은 목적함수).

    목적: 0.5*b^2 + c * sum_i w_i * [-y_i log p_i - (1-y_i) log(1-p_i)], 절편은 벌점 없음.
    p_i = sigmoid(a + b*x_i). 뉴턴법. 반환: (a, b)
    """
    keep = w > 0
    x, y, w = x[keep], y[keep], w[keep]
    a, b = 0.0, 0.0
    # 시작점: 가중 평균 성공률의 로짓
    ybar = np.clip(np.average(y, weights=w), 1e-3, 1 - 1e-3)
    a = np.log(ybar / (1 - ybar))
    for _ in range(iters):
        z = a + b * x
        p = 1.0 / (1.0 + np.exp(-z))
        r = c * w * (p - y)
        ga = r.sum()
        gb = (r * x).sum() + b
        s = c * w * p * (1 - p)
        haa = s.sum()
        hab = (s * x).sum()
        hbb = (s * x * x).sum() + 1.0
        det = haa * hbb - hab * hab
        da = (hbb * ga - hab * gb) / det
        db = (-hab * ga + haa * gb) / det
        # 스텝 제한(분리 가능한 자료에서 발산 방지)
        m = max(abs(da), abs(db))
        if m > 5:
            da, db = da * 5 / m, db * 5 / m
        a -= da
        b -= db
        if abs(da) < 1e-10 and abs(db) < 1e-10:
            break
    return a, b


def p_at(a, b, q):
    """성공 확률 q가 되는 x(=log2 분)를 분 단위 지평으로 변환."""
    return float(np.exp2((np.log(q / (1 - q)) - a) / b))


def horizons(x, y, w, qs=(0.5, 0.8)):
    a, b = fit_logistic(x, y, w)
    return (a, b) + tuple(p_at(a, b, q) for q in qs)


def sota_agents(p50: dict[str, float], dates: dict[str, pd.Timestamp],
                after=None, before=None, exclude=("human",)):
    """METR get_sota_agents: 같은 날짜까지의 최고 p50 이상인 모델만 남긴다."""
    rows = [(dates[k], k, v) for k, v in p50.items() if k not in exclude and k in dates]
    rows.sort(key=lambda t: (t[0], t[1]))
    if after is not None:
        rows = [r for r in rows if r[0] >= pd.Timestamp(after)]
    if before is not None:
        rows = [r for r in rows if r[0] < pd.Timestamp(before)]
    best = -np.inf
    out = []
    for d in sorted({r[0] for r in rows}):
        same = [r for r in rows if r[0] == d]
        best = max(best, max(r[2] for r in same))
        for r in same:
            if r[2] >= best:
                out.append(r[1])
    return out


def doubling_days(p50s, dts):
    """ln(p50)를 출시일(일)에 OLS 적합한 기울기로부터 배가 시간(일)."""
    t = np.array([(d - pd.Timestamp("2019-01-01")).days for d in dts], dtype=float)
    yv = np.log(np.asarray(p50s, dtype=float))
    slope = np.polyfit(t, yv, 1)[0]
    return float(np.log(2) / slope) if slope > 0 else float("inf")


def agent_arrays(df: pd.DataFrame, wcol="invsqrt_task_weight"):
    out = {}
    for name, g in df.groupby("alias"):
        out[name] = (
            np.log2(g.human_minutes.to_numpy()),
            g.score_binarized.to_numpy().astype(float),
            g[wcol].to_numpy() if wcol else np.full(len(g), 1.0 / len(g)),
        )
    return out
