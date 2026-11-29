"""A1: 유한 점 집합의 정확한 denoiser(EmpiricalDenoiser, 폭 0인 GMM)로 f_t 곡선과 기억(memorization) 붕괴를 본다. 학습 없음, CPU, float64.

데이터: 7차원, 2·3·4모드 가우시안 혼합(합성 다봉 행동 분포의 대리, 좌표별 분산 1로 표준화)에서 N점을 뽑아 학습점으로 둔다.
 (a) f_t = E tr Var(x_0|x_t) / (D (1 - abar_t)) 곡선: 경험적 분포 대 기저 혼합(N -> inf). sigma*^2 = beta~ + c0^2 m_t / D 의 위치(`03` 3.1).
 (b) 표본이 학습점으로 붕괴하는가: 알고리즘 2를 정확한 경험적 denoiser로 돌려, 표본의 최근접 학습점 거리 대
     기저 분포에서 새로 뽑은 점(held-out)의 최근접 학습점 거리의 중앙값 비 rho. rho << 1이면 기억.
실행(저장소 루트):  _orch/.scratch/memguard.sh 4096 .venv/bin/python ddpm/analysis/empirical_a1.py
"""
import json
import math
import time
from pathlib import Path

import torch

from minimal_impl import DT, EmpiricalDenoiser, GMM, Schedule, bootstrap_ci, sample, standardized_mixture

HERE = Path(__file__).resolve().parent
D = 7
KS = [2, 3, 4]
NS = [4, 16, 64, 256, 1024]
SAMPLER_STEPS = [10, 50, 250, 1000]
SEEDS, N_GEN = 5, 500
T_GRID = sorted({int(round(v)) for v in torch.logspace(0, 3, 36).tolist()})


def underlying(K, seed=0):
    """K모드 7차원 혼합: 모드 중심은 반지름 약 2.5의 임의 방향, 성분은 좌표별 표준편차 0.2-0.5의 대각 공분산, 가중치는 0.5-1.5 균일 후 정규화."""
    g = torch.Generator().manual_seed(100 + seed * 10 + K)
    mu = torch.randn(K, D, generator=g, dtype=DT)
    mu = 2.5 * mu / mu.norm(dim=1, keepdim=True)
    sd = 0.2 + 0.3 * torch.rand(K, D, generator=g, dtype=DT)
    cov = torch.diag_embed(sd ** 2)
    w = torch.rand(K, generator=g, dtype=DT) + 0.5
    return standardized_mixture(w / w.sum(), mu, cov)


def f_curve(den, n, gen, ts=T_GRID):
    full = Schedule.linear()
    out = []
    for t in ts:
        ab = full.abar[t - 1]
        x0 = den.sample(n, gen)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * torch.randn(n, D, generator=gen, dtype=DT)
        m = den.cond_var_trace(xt, ab)
        out.append(float(m.mean()) / (D * float(1 - ab)))
    return out


def nn_dist(x, train, chunk=2000):
    return torch.cat([torch.cdist(x[s:s + chunk], train).min(1).values for s in range(0, x.shape[0], chunk)])


def main():
    res = {"D": D, "t_grid": T_GRID, "Ns": NS, "samplerS": SAMPLER_STEPS, "seeds": SEEDS, "n_gen": N_GEN, "K": {}}
    full = Schedule.linear()
    t0 = time.time()
    for K in KS:
        base = underlying(K)
        gen = torch.Generator().manual_seed(1)
        f_true = f_curve(base, 4000, gen)
        kres = {"f_true": f_true, "N": {}}
        heldout = base.sample(2000, torch.Generator().manual_seed(999))
        for N in NS:
            pts = base.sample(N, torch.Generator().manual_seed(2000 + K))
            mu_n, sd_n = pts.mean(0), pts.std(0, unbiased=False)  # 학습 전처리: 학습 점 기준 좌표별 표준화(held-out에도 같은 변환)
            pts, held = (pts - mu_n) / sd_n, (heldout - mu_n) / sd_n
            den = EmpiricalDenoiser(pts)
            f_emp = f_curve(den, 4000, torch.Generator().manual_seed(2))
            ratio = [a / b for a, b in zip(f_emp, f_true)]
            # 붕괴 시각: 비 f_emp/f_true < 0.5인 가장 큰 t (그리드 위)
            below = [t for t, r in zip(T_GRID, ratio) if r < 0.5]
            nres = {"f_emp": f_emp, "ratio": ratio, "t_collapse_half": max(below) if below else None}
            # held-out의 최근접 학습점 거리(중앙값)
            ref = float(nn_dist(held, pts).median())
            nres["heldout_nn_median"] = ref
            nres["sampler"] = {}
            for S in SAMPLER_STEPS:
                sch = full.respace(sorted({int(round(v)) for v in torch.linspace(1, 1000, S).tolist()}))
                for mode in ("beta", "beta_tilde"):
                    rho, copy, dabs = [], [], []
                    for sd in range(SEEDS):
                        x = sample(den.eps_star, sch, N_GEN, D, mode, torch.Generator().manual_seed(sd))
                        d = nn_dist(x, pts)
                        rho.append(float(d.median()) / ref)
                        dabs.append(float(d.median()))
                        copy.append(float((d < 0.05 * ref).double().mean()))
                    nres["sampler"]["%s_S%d" % (mode, S)] = {
                        "rho": dict(zip(("mean", "lo", "hi"), bootstrap_ci(rho))), "rho_raw": rho, "d_median_abs": dabs,
                        "copy_frac_lt_0.05ref": dict(zip(("mean", "lo", "hi"), bootstrap_ci(copy)))}
            kres["N"][str(N)] = nres
            print("A1 K", K, "N", N, "%.0fs" % (time.time() - t0), flush=True)
        res["K"][str(K)] = kres
    json.dump(res, open(HERE / "empirical_a1_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
