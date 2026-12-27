"""R2: RedPajama 20개 혼합(7개 도메인 비율)의 30k 스텝 전체 검증 손실로 식 7(M4), M1, 곱 꼴(law_2)을 leave-one-out으로 교차검증한다.
보유 혼합 한 개를 빼고 19개로 적합해 뺀 혼합의 손실을 예측하고, 20개 예측을 모아 오차와 혼합 간 순위 정확도(스피어만, 켄들, 쌍 일치율, 상위 k 적중)를 잰다.
비교 기준: 평균 예측, 비율에 선형 회귀(8계수). 학습·표본 추출 없음(다중 시작은 고정 시드의 결정적 초기값).
계수 수: 식 7 = 9(M+2, 유효 8), M1 = 15, 곱 꼴 = 22 (적합 점 19개보다 많음 -> 보간 가능).
실행: OMP_NUM_THREADS=1 python3 analysis/rp_cv.py <크기>   (크기: 70M 160M 305M 410M, 하나씩 실행 후 합침)
      OMP_NUM_THREADS=1 python3 analysis/rp_cv.py merge
필요: numpy, scipy, repo/data/RedPajama (저자 공개 파일).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import kendalltau, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import importlib.util
spec = importlib.util.spec_from_file_location("mlc", HERE / "mixing_law_checks.py")
mlc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mlc)  # load, ratio_of, glosses, SUBSET, D (import만 하고 main은 실행되지 않음)

M = 7
SIZES = ["70M", "160M", "305M", "410M"]


def data(size):
    runs = {mlc.ratio_of(r): v for r, v in mlc.load(mlc.D / "RedPajama" / f"{size}.txt").items()}
    ratios = [l.strip() for l in (mlc.D / "RedPajama" / "proportions.txt").read_text().split("\n") if l.strip()]
    X = np.array([mlc.vec(r) for r in ratios])
    y = np.array([mlc.glosses(runs[r][30000], mlc.SUBSET)[1] for r in ratios])
    return X, y


# ---- 법칙 (일반 M)
def m1(p, x): return np.exp(p[0]) + np.exp(p[1:1 + M][None, :] + p[1 + M:1 + 2 * M][None, :] * x).sum(1)
def mprod(p, x):
    r = np.ones(len(x))
    for i in range(M):
        r = r * (np.exp(p[1 + 3 * i]) + np.exp(p[2 + 3 * i] + p[3 + 3 * i] * x[:, i]))
    return r + p[0]


def fit_m4(X, y, starts):
    """식 7: c + k exp(t.r). t만 비선형(|t| <= 6 경계), c,k는 닫힌 최소제곱(변수 소거). 경계는 19점에서 지수가 폭주하는 해를 막으려는 것."""
    def lin(t):
        e = np.exp(X @ t)
        A = np.column_stack([np.ones(len(y)), e])
        cf, *_ = np.linalg.lstsq(A, y, rcond=None)
        return A, cf
    best = None
    for t0 in starts:
        try:
            r = least_squares(lambda t: (lambda A_c: A_c[0] @ A_c[1] - y)(lin(t)), t0, bounds=(-6, 6), max_nfev=200)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    A, cf = lin(best.x)
    t = best.x
    return lambda Xn: cf[0] + cf[1] * np.exp(Xn @ t)


def fit_generic(f, X, y, inits):
    best = None
    for p0 in inits:
        try:
            r = least_squares(lambda p: f(p, X) - y, p0, loss="huber", f_scale=0.03, max_nfev=200)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return lambda Xn: f(best.x, Xn)


def inits_m1(y, n):
    rng = np.random.default_rng(1024)
    out = []
    for _ in range(n):
        p = np.concatenate([[np.log(0.5 * y.mean())], np.log(0.5 * y.mean() / M) + 0.3 * rng.standard_normal(M),
                            0.5 * rng.standard_normal(M)])
        out.append(p)
    return out


def inits_prod(y, n):
    rng = np.random.default_rng(2048)
    out = []
    for _ in range(n):
        p = [0.0]
        for i in range(M):  # 각 인자 약 (y^(1/M))
            p += [np.log(0.5 * y.mean() ** (1 / M)) + 0.2 * rng.standard_normal(),
                  np.log(0.5 * y.mean() ** (1 / M)) + 0.2 * rng.standard_normal(), 0.3 * rng.standard_normal()]
        out.append(np.array(p))
    return out


def fit_linear(X, y):
    A = np.column_stack([np.ones(len(y)), X[:, :-1]])  # 비율 합 1이라 마지막 열 제외(식별)
    cf, *_ = np.linalg.lstsq(A, y, rcond=None)
    return lambda Xn: np.column_stack([np.ones(len(Xn)), Xn[:, :-1]]) @ cf


def rank_metrics(pred, obs):
    n = len(obs)
    conc = sum((pred[i] - pred[j]) * (obs[i] - obs[j]) > 0 for i in range(n) for j in range(i + 1, n))
    tot = n * (n - 1) / 2
    ro = np.argsort(np.argsort(obs))  # 0이 최저 손실
    po = np.argsort(pred)
    return {"스피어만": round(float(spearmanr(pred, obs)[0]), 4), "켄들": round(float(kendalltau(pred, obs)[0]), 4),
            "쌍 일치율": round(conc / tot, 4),
            "예측 1위의 실제 순위": int(ro[po[0]]) + 1,
            "예측 상위3 중 실제 상위5 수": int(sum(ro[i] < 5 for i in po[:3]))}


def run(size):
    X, y = data(size)
    n = len(y)
    rng = np.random.default_rng(7)
    t_starts = [0.5 * rng.standard_normal(M) for _ in range(8)]
    preds = {k: np.zeros(n) for k in ["평균", "선형", "식7(M4)", "M1", "곱 꼴(law_2)"]}
    t0 = time.time()
    for i in range(n):
        tr = np.array([j for j in range(n) if j != i])
        Xt, yt, Xe = X[tr], y[tr], X[i:i + 1]
        preds["평균"][i] = yt.mean()
        preds["선형"][i] = fit_linear(Xt, yt)(Xe)[0]
        preds["식7(M4)"][i] = fit_m4(Xt, yt, t_starts)(Xe)[0]
        preds["M1"][i] = fit_generic(m1, Xt, yt, inits_m1(yt, 4))(Xe)[0]
        preds["곱 꼴(law_2)"][i] = fit_generic(mprod, Xt, yt, inits_prod(yt, 3))(Xe)[0]
    res = {"혼합 수": n, "손실 범위": round(float(y.max() - y.min()), 4), "손실 표준편차": round(float(y.std()), 4),
           "경계 혼합(비율 0 포함) 수": int((X == 0).any(1).sum()), "초": round(time.time() - t0, 1)}
    # 표본내 오차(전체 20개로 적합) 참고용
    ins = {"선형": fit_linear(X, y)(X), "식7(M4)": fit_m4(X, y, t_starts)(X), "M1": fit_generic(m1, X, y, inits_m1(y, 4))(X),
           "곱 꼴(law_2)": fit_generic(mprod, X, y, inits_prod(y, 3))(X)}
    res["표본내 MAE(20개 전부로 적합)"] = {k: round(float(np.abs(v - y).mean()), 5) for k, v in ins.items()}
    res["LOO"] = {}
    for k, p in preds.items():
        e = p - y
        d = {"MAE": round(float(np.abs(e).mean()), 5), "RMSE": round(float(np.sqrt((e ** 2).mean())), 5),
             "최대 오차": round(float(np.abs(e).max()), 5),
             "경계 혼합 MAE": round(float(np.abs(e[(X == 0).any(1)]).mean()), 5),
             "내부 혼합 MAE": round(float(np.abs(e[~(X == 0).any(1)]).mean()), 5)}
        if k != "평균":
            d.update(rank_metrics(p, y))
        res["LOO"][k] = d
    return res


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        out = {s: json.loads((HERE.parent / ".scratch" / f"rp_cv_{s}.json").read_text()) for s in SIZES}
        (HERE / "rp_cv_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print("merged")
    else:
        r = run(sys.argv[1])
        (HERE.parent / ".scratch" / f"rp_cv_{sys.argv[1]}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
        print(sys.argv[1], r["초"], "s", {k: (v["MAE"], v.get("스피어만")) for k, v in r["LOO"].items()})
