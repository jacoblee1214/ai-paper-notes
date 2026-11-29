"""학습 없는 대리 실험 (정확한 GMM eps* + 가정한 오차 모형). 학습은 하지 않는다. CPU, float64.

R1 대리 (`r1`): eps_theta = eps* + delta. delta는 위치·시간에 매끄럽게 변하는 무작위 장이고, t별 크기 c(t)(ε-MSE 초과분)를
    상수 / 작은 t에 집중 / 큰 t에 집중 세 가지 프로파일로 둔다. sigma^2 = beta_t 대 beta~_t의 슬라이스 W1 순위를 S = 10..1000에서 본다.
R2 대리 (`r2`): L_hybrid가 배우는 Sigma의 대리로 Analytic-DPM(Bao et al. 2022, arXiv:2201.06503)의 최적 역분산을 쓴다.
    sigma*_n^2 = lam_n^2 + (sqrt(bbar_n/alpha_n) - sqrt(bbar_{n-1} - lam_n^2))^2 (1 - bbar_n Gamma_n), lam_n^2 = beta~_n,
    bbar_n Gamma_n = E||eps*(x_n)||^2 / D 를 GMM에서 몬테카를로로 구한다. beta, beta~, sigma*의 식 (16) 하한 간격과 슬라이스 W1을 비교한다.
`check`: 닫힌 식 검산(sigma* = Var(x_{t-1}|x_t) 평균, 오차장의 실현 크기).
`merge`: 부분 결과를 gmm_proxy_results.json으로 합치고 Holm 보정을 한다.

실행(저장소 루트):  _orch/.scratch/memguard.sh 4096 .venv/bin/python ddpm/analysis/gmm_proxy.py r1 broad const
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from scipy import stats

from minimal_impl import (DT, LOG2PI, Schedule, bootstrap_ci, random_directions, sample, sliced_w1, toy_mixture_2d,
                          toy_mixture_2d_tight)

HERE = Path(__file__).resolve().parent
PARTS = HERE.parent / ".scratch" / "proxy_parts"
STEPS = [10, 20, 50, 100, 250, 1000]
DATASETS = {"broad": toy_mixture_2d, "tight": toy_mixture_2d_tight}
MAGS = [0.01, 0.03, 0.1, 0.3]  # t 평균 ε-MSE 초과분(2차원 합). 바닥(평균 ε-MSE)은 넓은 혼합 0.41
PROFILES = ["const", "small_t", "large_t"]
TAU = 100.0  # 집중 프로파일의 지수 척도(스텝)
N_SAMPLES, SEEDS = 4000, 6
ELL, ELL_T, M_FEAT = 1.0, 0.2, 48


def steps_for(T, S):
    return sorted({int(round(v)) for v in torch.linspace(1, T, S).tolist()})


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, run = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = run
    return adj


# ---------- 오차 모형 ----------
def profile_weights(name, T=1000):
    """t = 1..T별 상대 크기. 평균이 1이 되게 정규화(그래서 크기 a는 t 평균 ε-MSE 초과분)."""
    t = torch.arange(1, T + 1, dtype=DT)
    if name == "const":
        p = torch.ones(T, dtype=DT)
    elif name == "small_t":
        p = torch.exp(-t / TAU)
    elif name == "large_t":
        p = torch.exp(-(T - t) / TAU)
    else:
        raise ValueError(name)
    return p / p.mean()


class SmoothField:
    """무작위 푸리에 특징 M개의 매끄러운 벡터장 g(x, tau). 좌표별로 분산 1(장의 추첨에 대해). 위치 상관 길이 ell, 시간(tau = t/T) 상관 길이 ell_t."""

    def __init__(self, D, gen, ell=ELL, ell_t=ELL_T, M=M_FEAT):
        self.W = torch.randn(M, D, generator=gen, dtype=DT) / ell
        self.wt = torch.randn(M, generator=gen, dtype=DT) / ell_t
        self.ph = torch.rand(M, generator=gen, dtype=DT) * 2 * math.pi
        self.A = torch.randn(M, D, generator=gen, dtype=DT)
        self.M = M

    def __call__(self, x, tau):
        return math.sqrt(2.0 / self.M) * torch.cos(x @ self.W.T + self.wt * tau + self.ph) @ self.A


def noisy_eps_fn(data, field, prof, full_abar, mag, T=1000):
    """eps_theta(x, t) = eps*(x, t) + sqrt(mag p(t) / D) g(x, t/T). mag = 0이면 정확한 eps*."""
    D = data.D
    if mag == 0:
        return data.eps_star

    def fn(x, ab):
        t = int(torch.argmin((full_abar - ab).abs())) + 1
        return data.eps_star(x, ab) + math.sqrt(mag * float(prof[t - 1]) / D) * field(x, t / T)
    return fn


# ---------- R1 ----------
def run_r1(dataset, profile, mags, ell, n=N_SAMPLES, seeds=SEEDS, P=64):
    data = DATASETS[dataset]()
    full = Schedule.linear()
    prof = profile_weights(profile)
    proj = random_directions(2, P, torch.Generator().manual_seed(7))
    out = {"dataset": dataset, "profile": profile, "ell": ell, "n_per_seed": n, "seeds": seeds, "P_directions": P, "mags": {}}
    null_sw = [sliced_w1(data.sample(n, torch.Generator().manual_seed(1000 + sd)),
                         data.sample(n, torch.Generator().manual_seed(2000 + sd)), proj) for sd in range(seeds)]
    out["null_sw_data_vs_data"] = dict(zip(("mean", "lo", "hi"), bootstrap_ci(null_sw)))
    refs = [data.sample(n, torch.Generator().manual_seed(1000 + sd)) for sd in range(seeds)]
    for mag in mags:
        raw = {}
        t0 = time.time()
        for S in STEPS:
            sch = full.respace(steps_for(1000, S))
            raw[S] = {}
            for mode in ("beta", "beta_tilde"):
                sws = []
                for sd in range(seeds):
                    field = SmoothField(2, torch.Generator().manual_seed(5000 + sd), ell=ell)  # 같은 시드의 두 모드는 같은 장, 같은 x_T와 z
                    fn = noisy_eps_fn(data, field, prof, full.abar, mag)
                    x = sample(fn, sch, n, 2, mode, torch.Generator().manual_seed(sd))
                    sws.append(sliced_w1(x, refs[sd], proj))
                raw[S][mode] = sws
        ps, rows = [], []
        for S in STEPS:
            b, bt = raw[S]["beta"], raw[S]["beta_tilde"]
            d = [x - y for x, y in zip(b, bt)]
            ps.append(float(stats.ttest_rel(b, bt).pvalue))
            rows.append({"diff_beta_minus_tilde": dict(zip(("mean", "lo", "hi"), bootstrap_ci(d))),
                         "sw_beta": dict(zip(("mean", "lo", "hi"), bootstrap_ci(b))),
                         "sw_beta_tilde": dict(zip(("mean", "lo", "hi"), bootstrap_ci(bt)))})
        adj = holm(ps)
        out["mags"][str(mag)] = {str(S): {**rows[i], "p": ps[i], "p_holm": adj[i], "raw_beta": raw[S]["beta"],
                                           "raw_beta_tilde": raw[S]["beta_tilde"]} for i, S in enumerate(STEPS)}
        print("r1", dataset, profile, "ell", ell, "mag", mag, "%.0fs" % (time.time() - t0), flush=True)
    return out


# ---------- R2 ----------
@torch.no_grad()
def sigma_star(data, sched, n, gen):
    """Analytic-DPM의 최적 역분산 (스텝마다, x에 무관한 등방 값). bbar*Gamma = E||eps*(x_t)||^2/D를 MC로 구한다.
    sigma*^2 = lam^2 + (sqrt(bbar/alpha) - sqrt(bbar_prev - lam^2))^2 (1 - bbar*Gamma), lam^2 = beta~. 인덱스 0은 beta~ = 0."""
    out = torch.zeros(sched.T, dtype=DT)
    bg = torch.zeros(sched.T, dtype=DT)
    for i in range(sched.T):
        ab, abp, a = float(sched.abar[i]), float(sched.abar_prev[i]), float(sched.alphas[i])
        x0 = data.sample(n, gen)
        xt = math.sqrt(ab) * x0 + math.sqrt(1 - ab) * torch.randn(n, data.D, generator=gen, dtype=DT)
        g = float((data.eps_star(xt, sched.abar[i]) ** 2).sum(-1).mean()) / data.D
        lam2 = float(sched.beta_tilde[i])
        coef = (math.sqrt((1 - ab) / a) - math.sqrt(max((1 - abp) - lam2, 0.0))) ** 2
        out[i] = lam2 + coef * max(1.0 - g, 0.0)
        bg[i] = g
    return out, bg


@torch.no_grad()
def sigma_star_closed(data, sched, n, gen):
    """같은 값을 Rao-Blackwell로: sigma*^2 = beta~ + c0^2 m_t / D, m_t = E tr Var(x_0|x_t), c0 = sqrt(abar_prev) beta/(1-abar) (`03` 3.1)."""
    out = torch.zeros(sched.T, dtype=DT)
    for i in range(sched.T):
        ab = sched.abar[i]
        x0 = data.sample(n, gen)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * torch.randn(n, data.D, generator=gen, dtype=DT)
        m = float(data.cond_var_trace(xt, ab).mean())
        c0 = float(sched.abar_prev[i].sqrt() * sched.betas[i] / (1 - ab))
        out[i] = float(sched.beta_tilde[i]) + c0 * c0 * m / data.D
    return out


@torch.no_grad()
def marginal_kl_multi(data, sched, s2s, n, gen):
    """식 (16)의 항을 같은 표본으로 여러 분산에 대해 구한다(짝 비교). s2s: {이름: 길이 T 분산}. 정확한 eps*.
    반환: 모드별 항 평균·표준오차, KL_T, 그리고 첫 모드 대비 짝 차이의 합과 표준오차."""
    D, T = data.D, sched.T
    names = list(s2s)
    terms = {k: torch.zeros(T, dtype=DT) for k in names}
    se = {k: torch.zeros(T, dtype=DT) for k in names}
    pair = {k: torch.zeros(T, dtype=DT) for k in names}
    pair_se = {k: torch.zeros(T, dtype=DT) for k in names}
    for i in range(T):
        ab, abp, a, b = (float(v[i]) for v in (sched.abar, sched.abar_prev, sched.alphas, sched.betas))
        x0 = data.sample(n, gen)
        xprev = math.sqrt(abp) * x0 + math.sqrt(1 - abp) * torch.randn(n, D, generator=gen, dtype=DT)
        xt = math.sqrt(a) * xprev + math.sqrt(b) * torch.randn(n, D, generator=gen, dtype=DT)
        q_prev = data if i == 0 else data.at(abp)
        log_trans = -0.5 * D * math.log(2 * math.pi * b) - ((xt - math.sqrt(a) * xprev) ** 2).sum(-1) / (2 * b)
        logq = q_prev.log_prob(xprev) + log_trans - data.at(ab).log_prob(xt)
        e = data.eps_star(xt, sched.abar[i])
        mu = (xt - b / math.sqrt(1 - ab) * e) / math.sqrt(a)
        sq = ((xprev - mu) ** 2).sum(-1)
        kls = {}
        for k in names:
            v = float(s2s[k][i])
            kls[k] = logq + 0.5 * D * math.log(2 * math.pi * v) + sq / (2 * v)
            terms[k][i], se[k][i] = kls[k].mean(), kls[k].std() / math.sqrt(n)
        for k in names:
            dk = kls[k] - kls[names[0]]
            pair[k][i], pair_se[k][i] = dk.mean(), dk.std() / math.sqrt(n)
    abT = float(sched.abar[-1])
    x0 = data.sample(n, gen)
    xT = math.sqrt(abT) * x0 + math.sqrt(1 - abT) * torch.randn(n, D, generator=gen, dtype=DT)
    klT = data.at(abT).log_prob(xT) + 0.5 * D * LOG2PI + 0.5 * (xT ** 2).sum(-1)
    res = {"KL_T": float(klT.mean()), "se_T": float(klT.std() / math.sqrt(n))}
    for k in names:
        res[k] = {"gap": float(terms[k].sum()) + res["KL_T"],
                  "se": float((se[k].pow(2).sum() + res["se_T"] ** 2).sqrt()),
                  "pair_diff_vs_" + names[0]: float(pair[k].sum()),
                  "pair_se": float(pair_se[k].pow(2).sum().sqrt())}
    return res


def analytic_excess(s2_star, s2, D):
    """E KL(q(x_{t-1}|x_t) || N(mu*, s2 I)) - (같은 항, s2*) 의 합 = sum (D/2)(r - 1 - ln r), r = s2*/s2. 정확한 eps*에서 닫힌 식."""
    r = s2_star / s2
    return float((0.5 * D * (r - 1 - r.log())).sum())


def run_r2(dataset, n_kl=40000, seeds=SEEDS, n=N_SAMPLES, P=64):
    data = DATASETS[dataset]()
    full = Schedule.linear()
    D = data.D
    proj = random_directions(2, P, torch.Generator().manual_seed(7))
    refs = [data.sample(n, torch.Generator().manual_seed(1000 + sd)) for sd in range(seeds)]
    out = {"dataset": dataset, "n_kl": n_kl, "n_per_seed": n, "seeds": seeds, "steps": {}}
    sw_tests, sw_keys = [], []
    for S in STEPS:
        t0 = time.time()
        sch = full.respace(steps_for(1000, S))
        sstar, bg = sigma_star(data, sch, 20000, torch.Generator().manual_seed(300 + S))
        s2s = {"sigma_star": sstar, "beta": sch.sigma2("beta"), "beta_tilde": sch.sigma2("beta_tilde")}
        # 마지막 항(i=0)의 beta~ 관례(beta~_2)가 sigma*와 다를 수 있으므로 항 단위 비교는 그대로 둔다.
        kl = marginal_kl_multi(data, sch, s2s, n_kl, torch.Generator().manual_seed(400 + S))
        row = {"sigma_star_bounds": {"min": float(sstar.min()), "max": float(sstar.max())},
               "kl": {k: kl[k] for k in s2s}, "KL_T": kl["KL_T"], "se_T": kl["se_T"],
               "analytic_excess_vs_sigma_star": {k: analytic_excess(sstar, s2s[k], D) for k in ("beta", "beta_tilde")}}
        for k in ("beta", "beta_tilde", "sigma_star"):
            row["kl"][k]["gap_bits_per_dim"] = row["kl"][k]["gap"] / (D * math.log(2))
        sw = {}
        for mode, s2 in (("beta", "beta"), ("beta_tilde", "beta_tilde"), ("sigma_star", sstar)):
            sw[mode] = []
            for sd in range(seeds):
                x = sample(data.eps_star, sch, n, D, s2, torch.Generator().manual_seed(sd))
                sw[mode].append(sliced_w1(x, refs[sd], proj))
        row["sw"] = {k: dict(zip(("mean", "lo", "hi"), bootstrap_ci(v))) for k, v in sw.items()}
        row["sw_raw"] = sw
        for other in ("beta", "beta_tilde"):
            d = [x - y for x, y in zip(sw["sigma_star"], sw[other])]
            row["paired_sigma_star_minus_" + other] = {"diff": dict(zip(("mean", "lo", "hi"), bootstrap_ci(d))),
                                                       "p": float(stats.ttest_rel(sw["sigma_star"], sw[other]).pvalue)}
            sw_tests.append(row["paired_sigma_star_minus_" + other]["p"])
            sw_keys.append((S, other))
        db = [x - y for x, y in zip(sw["beta"], sw["beta_tilde"])]
        row["paired_beta_minus_tilde"] = {"diff": dict(zip(("mean", "lo", "hi"), bootstrap_ci(db))),
                                          "p": float(stats.ttest_rel(sw["beta"], sw["beta_tilde"]).pvalue)}
        sw_tests.append(row["paired_beta_minus_tilde"]["p"])
        sw_keys.append((S, "beta_vs_tilde"))
        out["steps"][str(S)] = row
        print("r2", dataset, "S", S, "%.0fs" % (time.time() - t0), flush=True)
    adj = holm(sw_tests)
    for (S, other), p in zip(sw_keys, adj):
        key = "paired_beta_minus_tilde" if other == "beta_vs_tilde" else "paired_sigma_star_minus_" + other
        out["steps"][str(S)][key]["p_holm"] = p
    return out


# ---------- 검산 ----------
def run_check():
    full = Schedule.linear()
    out = {}
    for ds in DATASETS:
        data = DATASETS[ds]()
        sch = full.respace(steps_for(1000, 100))
        a, bg = sigma_star(data, sch, 40000, torch.Generator().manual_seed(11))
        b = sigma_star_closed(data, sch, 4000, torch.Generator().manual_seed(12))
        rel = ((a - b).abs() / b)
        out[ds] = {"analytic_dpm_vs_closed_form_max_rel": float(rel.max()), "median_rel": float(rel.median()),
                   "between_beta_tilde_and_beta": bool(((a >= sch.beta_tilde - 1e-9) & (a <= sch.betas + 1e-9)).all())}
    # 오차장의 실현 크기: t별 E||delta||^2 (q_t 표본) 대 명목 c(t)
    data = DATASETS["broad"]()
    rows = {}
    for pr in PROFILES:
        prof = profile_weights(pr)
        ratios = []
        for sd in range(6):
            field = SmoothField(2, torch.Generator().manual_seed(5000 + sd))
            g = torch.Generator().manual_seed(77 + sd)
            r = []
            for t in (1, 10, 50, 100, 250, 500, 900, 1000):
                ab = full.abar[t - 1]
                xt = ab.sqrt() * data.sample(20000, g) + (1 - ab).sqrt() * torch.randn(20000, 2, generator=g, dtype=DT)
                dl = math.sqrt(1.0 * float(prof[t - 1]) / 2) * field(xt, t / 1000)
                r.append(float((dl ** 2).sum(-1).mean()) / float(prof[t - 1]))
            ratios.append(r)
        rt = torch.tensor(ratios)
        rows[pr] = {"t": [1, 10, 50, 100, 250, 500, 900, 1000], "realized_over_nominal_mean": rt.mean(0).tolist(),
                    "min": rt.min(0).values.tolist(), "max": rt.max(0).values.tolist()}
    out["field_realized_over_nominal"] = rows
    out["profile_c_over_a"] = {pr: {str(t): float(profile_weights(pr)[t - 1]) for t in (1, 10, 100, 500, 900, 1000)} for pr in PROFILES}
    return out


# ---------- 합치기 ----------
def merge():
    res = {"r1": {}, "r2": {}}
    allp = []
    for f in sorted(PARTS.glob("r1_*.json")):
        d = json.load(open(f))
        slot = res["r1"].setdefault(d["dataset"], {}).setdefault(d["profile"], {})
        if "ell%g" % d["ell"] in slot:  # 같은 조건에서 크기만 다른 부분 결과는 합친다
            slot["ell%g" % d["ell"]]["mags"].update(d["mags"])
        else:
            slot["ell%g" % d["ell"]] = d
        for m, rows in d["mags"].items():
            for S, r in rows.items():
                allp.append((d["dataset"], d["profile"], d["ell"], m, S, r["p"]))
    adj = holm([x[-1] for x in allp])
    for x, a in zip(allp, adj):
        res["r1"][x[0]][x[1]]["ell%g" % x[2]]["mags"][x[3]][x[4]]["p_holm_global"] = a
    res["r1_n_tests_global_holm"] = len(allp)
    for f in sorted(PARTS.glob("r2_*.json")):
        d = json.load(open(f))
        res["r2"][d["dataset"]] = d
    ck = PARTS / "check.json"
    if ck.exists():
        res["check"] = json.load(open(ck))
    json.dump(res, open(HERE / "gmm_proxy_results.json", "w"), indent=1)
    print("merged", len(allp), "r1 tests")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["r1", "r2", "check", "merge"])
    ap.add_argument("dataset", nargs="?")
    ap.add_argument("profile", nargs="?")
    ap.add_argument("--ell", type=float, default=ELL)
    ap.add_argument("--mags", type=str, default=None)
    ap.add_argument("--n", type=int, default=N_SAMPLES)  # 표본 수(검정력 확인용으로 늘릴 때)
    a = ap.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    if a.cmd == "r1":
        mags = [float(x) for x in a.mags.split(",")] if a.mags else ([0.0] if a.profile == "none" else MAGS)
        prof = "const" if a.profile == "none" else a.profile
        out = run_r1(a.dataset, prof, mags, a.ell, n=a.n)
        suffix = "" if a.n == N_SAMPLES else "_n%d" % a.n
        out["profile"] = ("none" if a.profile == "none" else prof) + suffix
        name = "r1_%s_%s%s_ell%g%s.json" % (a.dataset, a.profile, suffix, a.ell, "_m" + a.mags if a.mags else "")
        json.dump(out, open(PARTS / name, "w"))
    elif a.cmd == "r2":
        json.dump(run_r2(a.dataset), open(PARTS / ("r2_%s.json" % a.dataset), "w"))
    elif a.cmd == "check":
        out = run_check()
        json.dump(out, open(PARTS / "check.json", "w"), indent=1)
        print(json.dumps(out, indent=1))
    else:
        merge()


if __name__ == "__main__":
    sys.exit(main())
