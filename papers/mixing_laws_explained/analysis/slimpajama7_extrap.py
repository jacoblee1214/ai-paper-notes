"""R5: 7도메인 SlimPajama 공개 자료(repo/data/dmsl_llm_slimpajama.csv)의 122M/10B 혼합 60개로 식 3(K=7, 계수 36개)을 맞추고,
같은 파일의 더 큰 규모(937M 28.2B·31.8B, 1.235B 27.6B·32.3B) 혼합 손실을 예측해 오차를 잰다. JAX·basin-hopping 없이 numpy·scipy 최소제곱(trf)으로 구현.
식 3 (저자 fitting_7domains.py와 같은 꼴): L_i = c_i x_i^-b_i + A_i (D max(h_i,1e-4))^-a_i + E_i,
  x는 sum x = N + (K-1)H, x_i >= H 의 KKT 해(이분법), N은 백만 단위, D는 십억 단위, H는 자유 모수. 적합·평가는 h >= 0.1 항목만.
분할: 저자와 같은 default_rng(11514), 80% 학습(48)/20% 검증(12). 시작점 3개(저자 initial_theta 시드 11514..11516), 학습 MSE가 가장 낮은 것을 고른다(검증 MRE로 고르지 않음).
실행: OMP_NUM_THREADS=1 python3 analysis/slimpajama7_extrap.py <시작점 번호 0|1|2>  (시작점마다 따로, 결과 .scratch/sp7_<번호>.json)
      OMP_NUM_THREADS=1 python3 analysis/slimpajama7_extrap.py merge  (analysis/slimpajama7_extrap_results.json)
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "repo" / "data" / "dmsl_llm_slimpajama.csv"
SCR = ROOT / ".scratch"
K = 7
DOM = ["arxiv", "book", "c4", "github", "commoncrawl", "stackexchange", "wikipedia"]
H_EPS, H_MIN, SEED = 0.1, 1e-4, 11514


def solve(h, b, c, Hm, N):
    cap = N + (K - 1) * Hm
    num = np.maximum(b[None, :] * h * c[None, :], 1e-300)
    ex = 1.0 / (b[None, :] + 1.0)
    ln = np.log(num)
    lo = np.full((h.shape[0], 1), math.log(1e-30))
    hi = np.full((h.shape[0], 1), math.log(1e30))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        x = np.maximum(np.exp(ex * (ln - mid)), Hm)
        over = x.sum(1, keepdims=True) > cap
        lo = np.where(over, mid, lo)
        hi = np.where(~over, mid, hi)
    return np.maximum(np.exp(ex * (ln - hi)), Hm)


def pred(th, h, N, D):
    b, c, A, a, E, Hm = th[:K], th[K:2 * K], th[2 * K:3 * K], th[3 * K:4 * K], th[4 * K:5 * K], th[5 * K]
    x = solve(h, b, c, Hm, N)
    return c * x ** (-b) + A * (D * np.maximum(h, H_MIN)) ** (-a) + E


def load(ms, nt):
    df = pd.read_csv(CSV)
    d = df[(df.model_size == ms) & (df.n_tokens == nt)].reset_index(drop=True)
    return d[[f"weight_{x}" for x in DOM]].values.astype(float), d[[f"{x}_loss" for x in DOM]].values.astype(float), ms / 1e6, nt / 1e9


def init_theta(N, seed):
    rng = np.random.default_rng(seed)
    b = rng.uniform(0.10, 0.60, K); c = rng.uniform(1.0, 8.0, K); A = rng.uniform(1.0, 8.0, K)
    a = rng.uniform(0.10, 0.60, K); E = rng.uniform(0.10, 1.0, K)
    return np.concatenate([b, c, A, a, E, [N / (10.0 * K)]])


def metrics(P, L, h):
    act = h >= H_EPS
    err = (P - L)[act]
    rel = np.abs(err) / np.abs(L[act])
    return {"MRE_pct": round(100 * float(rel.mean()), 4), "MAE": round(float(np.abs(err).mean()), 5),
            "bias(예측-관측)": round(float(err.mean()), 5), "항목 수": int(act.sum())}


def fit(start_idx):
    h, L, N, D = load(122e6, 9.998e9)
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(h))
    ntr = int(len(h) * 0.8)
    tr, va = idx[:ntr], idx[ntr:]
    th0 = init_theta(N, SEED + start_idx)
    lo = np.full(5 * K + 1, 1e-5)
    act = h[tr] >= H_EPS
    t0 = time.time()
    r = optimize.least_squares(lambda th: (pred(th, h[tr], N, D) - L[tr])[act], th0, bounds=(lo, np.full(5 * K + 1, np.inf)),
                               method="trf", max_nfev=400, x_scale="jac")
    return r, (h, L, N, D, tr, va), time.time() - t0


def run(start_idx):
    r, (h, L, N, D, tr, va), sec = fit(start_idx)
    out = {"start": start_idx, "seconds": round(sec, 1), "nfev": int(r.nfev), "status": int(r.status),
           "train_MSE": float(np.mean(r.fun ** 2)), "theta": r.x.tolist()}
    out["same_scale"] = {"train": metrics(pred(r.x, h[tr], N, D), L[tr], h[tr]), "val": metrics(pred(r.x, h[va], N, D), L[va], h[va])}
    ext = {}
    for ms, ntl in [(937e6, [2.8222e10, 3.175e10]), (1.235e9, [2.7646e10, 3.2254e10])]:
        for nt in ntl:
            hh, LL, NN, DD = load(ms, nt)
            if len(hh) == 0:
                continue
            P = pred(r.x, hh, NN, DD)
            m = metrics(P, LL, hh)
            a = hh >= H_EPS
            # 도메인 평균 편향을 뺀 오차(혼합 간 차이를 맞추는지) 와 혼합 간 순위 (도메인 평균 손실 기준)
            e = (P - LL)
            # 항목별 활성만 쓰는 도메인별 편향 제거
            e_clean = []
            for j in range(K):
                m_j = a[:, j]
                if m_j.sum() > 1:
                    ej = e[m_j, j]
                    e_clean.append(ej - ej.mean())
            e_clean = np.concatenate(e_clean)
            m["도메인 편향 제거 후 MAE"] = round(float(np.abs(e_clean).mean()), 5)
            rho = [spearmanr(P[a[:, j], j], LL[a[:, j], j])[0] for j in range(K) if a[:, j].sum() > 3]
            m["도메인별 혼합 간 스피어만 평균"] = round(float(np.mean(rho)), 3)
            m["혼합 수"] = len(hh)
            m["관측 손실 범위(도메인 평균)"] = round(float(np.mean([LL[a[:, j], j].max() - LL[a[:, j], j].min() for j in range(K) if a[:, j].sum() > 3])), 4)
            m["외삽 배율(N, D)"] = [round(NN / N, 2), round(DD / D, 2)]
            ext[f"{ms/1e6:.0f}M/{nt/1e9:.1f}B"] = m
    out["extrapolation"] = ext
    SCR.mkdir(exist_ok=True)
    (SCR / f"sp7_{start_idx}.json").write_text(json.dumps(out))
    print(start_idx, round(sec, 1), "s train_MSE", out["train_MSE"], out["same_scale"]["val"]["MRE_pct"], {k: v["MRE_pct"] for k, v in ext.items()})


def merge():
    runs = [json.loads((SCR / f"sp7_{i}.json").read_text()) for i in range(3) if (SCR / f"sp7_{i}.json").exists()]
    best = min(runs, key=lambda d: d["train_MSE"])
    res = {"시작점별": [{k: d[k] for k in ("start", "train_MSE", "nfev", "status", "seconds")} | {"val_MRE_pct": d["same_scale"]["val"]["MRE_pct"],
            "외삽 MRE_pct": {k: v["MRE_pct"] for k, v in d["extrapolation"].items()}} for d in runs],
           "선택(학습 MSE 최소)": best["start"], "same_scale": best["same_scale"], "extrapolation": best["extrapolation"]}
    (ROOT / "analysis" / "slimpajama7_extrap_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    merge() if sys.argv[1] == "merge" else run(int(sys.argv[1]))
