"""Bridging Compute- and Data-Optimal Pretraining (arXiv:2607.25271) 재계산.

논문 저자는 356개 실행의 원자료(손실 표)를 공개하지 않았다. 그래서 세 부분으로 나눈다.
 A. 논문 표·그림에 인쇄된 수치끼리의 검산 (표 1, 2, 5, 그림 8)
 B. 논문 계수로 만든 식의 함의 (계산 최적 배분, 손실 격차와 RMSE 비교)
 C. 공개된 다른 점(data_constrained의 182개 C4 실행 + Chinchilla C4 54점)에서 CD 식(식 3, 5)과
    상수 R* 식(Muennighoff)을 같은 점에서 다시 적합하고 비교
입력: analysis/points_dc182.csv (Muennighoff 외 공개 노트북의 182개 실행, Apache-2.0),
      data/chinchilla_{1e19,1e20,6e20,1e21}_c4.csv (있으면 54점 추가. 라이선스 표기가 없어 게시본에는 넣지 않음. README의 curl 명령으로 받음)
실행: python3 -I analysis/recompute.py   (numpy, scipy 필요. 약 30초, 60 MB)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = HERE / "recompute_results.json"
rng = np.random.default_rng(0)
res = {}

# ------------------------------------------------------------------ A. 인쇄된 수치 검산
T1 = dict(E=1.35, A=205.0, B=16597.0, alpha=0.283, beta=0.435)           # 표 1
T1_REP = dict(logK=10.93, rho=-0.42, sigma=-0.41)
T1_PAR = dict(logK=30.50, rho=-1.52, sigma=-1.30)
T1_CI = dict(rep=dict(logK=(9.7, 13.5), rho=(-0.71, -0.15), sigma=(-0.55, -0.35)),
             par=dict(logK=(30.4, 30.8), rho=(-1.71, -1.22), sigma=(-1.35, -1.26)))
# 표 2 (k, n_kept, beta, logK_rep, sig_rep, logK_par, sig_par, rmse1, rmse_rep, rmse_par)
T2 = [(0, 356, .298, 15.92, -.63, 31.57, -1.34, .076, .046, .027), (5, 351, .371, 11.85, -.44, 31.29, -1.32, .062, .042, .024),
      (10, 346, .420, 11.15, -.41, 31.08, -1.31, .052, .038, .023), (15, 341, .437, 10.96, -.41, 31.02, -1.33, .043, .035, .024),
      (20, 336, .456, 10.82, -.42, 31.02, -1.34, .039, .031, .024), (25, 331, .472, 10.71, -.42, 31.03, -1.35, .035, .029, .022),
      (30, 326, .482, 10.64, -.42, 31.03, -1.36, .030, .027, .020)]
# 표 5 (Nmax, nfit, nheld, beta, in-sample, held-out)
T5 = [(30, 103, 204, .34, .048, .079), (60, 173, 134, .35, .047, .049), (100, 180, 127, .35, .046, .050), (190, 235, 72, .49, .054, .057)]
# 그림 8 (그림 글꼴이 깨진 텍스트 층에서 복원): 행 TPP, 열 N
TPPS = [160, 80, 40, 20, 10, 5, 3]
NS = np.array([30e6, 60e6, 190e6, 370e6, 600e6, 1e9, 3e9, 7e9])
F8_REP = np.array([[4.9, 3.7, 2.3, 1.7, 1.4, 1.1, .71, .50], [6.6, 4.9, 3.0, 2.3, 1.9, 1.5, .96, .67], [8.8, 6.6, 4.1, 3.1, 2.5, 2.0, 1.3, .90],
                   [12, 8.8, 5.4, 4.1, 3.4, 2.7, 1.7, 1.2], [16, 12, 7.3, 5.5, 4.5, 3.6, 2.3, 1.6], [21, 16, 9.8, 7.4, 6.0, 4.9, 3.1, 2.1],
                   [26, 20, 12, 9.1, 7.5, 6.0, 3.8, 2.7]])
F8_PAR = np.array([[1.4, .54, .12, .05, .03, .01, 0, 0], [3.9, 1.6, .34, .14, .07, .04, .01, 0], [11, 4.6, .99, .41, .21, .11, .03, .01],
                   [33, 13, 2.9, 1.2, .62, .31, .07, .02], [97, 39, 8.3, 3.4, 1.8, .92, .21, .07], [282, 112, 24, 10.0, 5.3, 2.7, .62, .20],
                   [620, 247, 53, 22, 12, 5.8, 1.4, .44]])
F8_EP = np.array([[12, 10, 6, 5, 4, 4, 3, 2], [16, 12, 8, 6, 5, 4, 3, 3], [21, 16, 10, 8, 7, 6, 4, 3], [28, 21, 14, 10, 9, 7, 5, 4],
                  [37, 28, 18, 14, 11, 9, 6, 5], [50, 37, 23, 18, 15, 12, 8, 6], [61, 46, 29, 22, 18, 15, 10, 7]])


def rstar(par, tpp, n):
    return np.exp(par["logK"] + par["rho"] * np.log(tpp) + par["sigma"] * np.log(n))


def a_checks():
    out = {}
    # A1 표 1 vs 표 2(k=15)
    row = next(r for r in T2 if r[0] == 15)
    out["table1_vs_table2_k15"] = {
        "beta": (T1["beta"], row[2]), "logK_rep": (T1_REP["logK"], row[3]), "sigma_rep": (T1_REP["sigma"], row[4]),
        "logK_par": (T1_PAR["logK"], row[5], "CI", T1_CI["par"]["logK"]), "sigma_par": (T1_PAR["sigma"], row[6], "CI", T1_CI["par"]["sigma"]),
        "logK_par_outside_CI": not (T1_CI["par"]["logK"][0] <= row[5] <= T1_CI["par"]["logK"][1])}
    # A2 표 5: 본문 "Nmax>=60M이면 beta가 전체 값과 0.03 이내"
    full_beta = T1["beta"]
    out["table5_beta_claim"] = {f"Nmax{r[0]}M": dict(beta=r[3], abs_diff_to_full=round(abs(r[3] - full_beta), 3)) for r in T5}
    out["table5_n"] = {f"Nmax{r[0]}M": r[1] + r[2] for r in T5}
    out["table2_n_kept_k15"] = row[1]
    out["heldout_over_insample_30M"] = round(T5[0][5] / T5[0][4], 2)
    # A3 trimming 민감도: R* 를 (N, TPP=20)에서 표 2의 (logK, sigma)와 표 1의 rho로 계산
    sens = {}
    for N_ in (600e6, 3e9, 7e9):
        rr, pp = [], []
        for r in T2:
            rr.append(float(rstar(dict(logK=r[3], rho=T1_REP["rho"], sigma=r[4]), 20, N_)))
            pp.append(float(rstar(dict(logK=r[5], rho=T1_PAR["rho"], sigma=r[6]), 20, N_)))
        sens[f"N={N_:.0e}"] = dict(rep=[round(x, 3) for x in rr], par=[round(x, 4) for x in pp])
    out["trim_sensitivity_Rstar_TPP20"] = sens
    out["trim_sensitivity_note"] = "rho는 표 2에 없어 표 1 값으로 고정. k별 rho 변화는 알 수 없음."
    # A4 그림 8 격자를 식 5로: ln R* ~ lnK + rho ln TPP + sigma ln N 최소제곱
    X = np.array([[1, np.log(t), np.log(n)] for t in TPPS for n in NS])
    fits = {}
    for name, G, par in (("rep", F8_REP, T1_REP), ("par", F8_PAR, T1_PAR)):
        y = np.log(np.maximum(G, 0.005).ravel())
        ok = G.ravel() >= 0.1                     # 0.0x 로 반올림된 칸은 상대 오차가 커서 뺀다
        beta_, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
        pred = X @ beta_
        pt = np.array([par["logK"], par["rho"], par["sigma"]])
        pred_t1 = X @ pt
        fits[name] = dict(n_cells=int(ok.sum()), refit=dict(logK=beta_[0], rho=beta_[1], sigma=beta_[2]),
                          table1=par, resid_sd_refit=float(np.std(y[ok] - pred[ok])),
                          max_abs_dlogR_table1=float(np.max(np.abs(y[ok] - pred_t1[ok]))),
                          ratio_figure_over_table1_at_cells={"N=30M,TPP=20": float(F8_REP[3, 0] / rstar(par, 20, 30e6)) if name == "rep" else float(F8_PAR[3, 0] / rstar(par, 20, 30e6)),
                                                              "N=7B,TPP=20": float(G[3, 7] / rstar(par, 20, 7e9)) if G[3, 7] >= .1 else None})
    out["fig8_refit"] = fits
    # A5 90% 에폭 칸: 1 + R* ln 10 반올림과 비교
    pred_ep = np.round(1 + F8_REP * np.log(10))
    out["fig8_epochs_check"] = dict(max_abs_diff=float(np.max(np.abs(pred_ep - F8_EP))), n_diff=int((pred_ep != F8_EP).sum()), n=int(F8_EP.size))
    # A6 4에폭 규칙 칸: TPP=20 행의 총 에폭
    out["fig8_epochs_TPP20"] = dict(zip(["30M", "60M", "190M", "370M", "600M", "1B", "3B", "7B"], F8_EP[3].tolist()))
    # A7 모수 CI 폭: R* 의 불확실성 상한을 독립 가정으로 계산하면 얼마나 커지나(공분산이 없어서 보수적 참고만)
    ci = T1_CI["rep"]
    half = {k: (v[1] - v[0]) / 2 for k, v in ci.items()}
    n_, t_ = 7e9, 20
    out["rep_CI_halfwidths"] = half
    out["indep_halfwidth_lnR_at_7B_TPP20"] = float(np.sqrt(half["logK"] ** 2 + (np.log(t_) * half["rho"]) ** 2 + (np.log(n_) * half["sigma"]) ** 2))
    return out


res["A_printed_numbers"] = a_checks()


# ------------------------------------------------------------------ B. 논문 계수의 함의
def b_checks():
    out = {}
    E, A, B, al, be = (T1[k] for k in ("E", "A", "B", "alpha", "beta"))
    a_exp = be / (al + be)
    G = (al * A / (be * B)) ** (1 / (al + be))
    out["compute_optimal_exponent_N"] = a_exp
    out["compute_optimal_exponent_D"] = al / (al + be)
    rows = []
    for C in (1e17, 1e18, 1e19, 1e20, 1e21, 1e22, 1e23, 1e24):
        Nopt = G * (C / 6) ** a_exp
        Dopt = (C / 6) / Nopt
        rows.append(dict(C=C, N_opt=Nopt, D_opt=Dopt, TPP_opt=Dopt / Nopt))
    out["opt_by_compute"] = rows
    # 논문이 "1x Chinchilla"로 쓰는 TPP=20 이 이 적합의 최적과 같은가. N 고정에서 TPP_opt: N=G (C/6)^a => C/6 = (N/G)^(1/a); D = C/6/N
    tpp = {}
    for N_ in (30e6, 100e6, 600e6, 3e9, 7e9):
        C6 = (N_ / G) ** (1 / a_exp)
        tpp[f"{N_:.0e}"] = C6 / N_ / N_
    out["TPP_opt_at_N"] = tpp

    def L(N, D, Deff=None):
        Deff = D if Deff is None else Deff
        return E + A / N ** al + B / Deff ** be
    gap = {}
    for name, par in (("rep", T1_REP), ("par", T1_PAR)):
        for N_, t_ in ((370e6, 20), (600e6, 20), (3e9, 20), (7e9, 20), (7e9, 4), (30e6, 20)):
            D = t_ * N_
            R = float(rstar(par, t_, N_))
            L1, Ld = L(N_, D), L(N_, D, D * (1 + R))
            gap[f"{name}_N{N_:.0e}_TPP{t_}"] = dict(R_star=R, L_chin=L1, L_data_opt=Ld, gap=L1 - Ld, gap_rel=(L1 - Ld) / L1, gap_over_rmse_logL=(np.log(L1) - np.log(Ld)) / 0.079)
    out["gap"] = gap
    out["heldout_rmse_logL_30M_cutoff"] = 0.079
    out["heldout_rmse_logL_190M_cutoff"] = 0.057
    return out


res["B_paper_coefficients"] = b_checks()


# ------------------------------------------------------------------ C. 공개 점에서 같은 점 비교
def load_points():
    runs = list(csv.DictReader(open(HERE / "points_dc182.csv")))
    N = [float(r["params"]) for r in runs]
    Tt = [float(r["total_tokens"]) for r in runs]
    U = [float(r["unique_tokens"]) for r in runs]
    L = [float(r["val_loss"]) for r in runs]
    src = ["dc182"] * len(runs)
    for c in ("1e19", "1e20", "6e20", "1e21"):
        fp = DATA / f"chinchilla_{c}_c4.csv"
        if not fp.exists():
            continue
        for r in csv.DictReader(open(fp)):
            n = float(r["x"]) * 1e9
            d = float(c) / 6 / n
            N.append(n); Tt.append(d); U.append(d); L.append(float(r[" y"])); src.append("chin54")
    return np.array(N), np.array(Tt), np.array(U), np.array(L), np.array(src)


def huber(r, d=0.1):
    a = np.abs(r)
    return np.where(a <= d, 0.5 * r * r, d * (a - 0.5 * d))


def model_logL(q, kind, N, T, U):
    e, a, b, al, be = q[:5]
    r = np.maximum(T / U - 1, 0)
    if kind == "none":
        Deff = U
    else:
        if kind == "const":
            lnR = np.full_like(N, q[5])
        elif kind == "cd":
            lnR = q[5] + q[6] * np.log(U / N) + q[7] * np.log(N)
        elif kind == "cd_rho":
            lnR = q[5] + q[6] * np.log(U / N)
        elif kind == "cd_sigma":
            lnR = q[5] + q[6] * np.log(N)
        lnR = np.clip(lnR, -6, 14)
        R = np.exp(lnR)
        Deff = U * (1 + R * (1 - np.exp(-r / R)))
    return np.logaddexp(np.logaddexp(e, a - al * np.log(N)), b - be * np.log(Deff))


NP = dict(none=5, const=6, cd=8, cd_rho=7, cd_sigma=7)


def fit(kind, N, T, U, L, starts):
    y = np.log(L)

    def f(q):
        return huber(model_logL(q, kind, N, T, U) - y).sum()
    best = (np.inf, None)
    for s in starts:
        r = minimize(f, s, method="L-BFGS-B", options=dict(maxiter=400))
        if r.fun < best[0]:
            best = (r.fun, r.x)
    return best


def start_grid(kind, n=24):
    out = []
    for _ in range(n):
        base = [rng.uniform(-0.5, 0.8), rng.uniform(3, 8), rng.uniform(3, 10), rng.uniform(0.15, 0.5), rng.uniform(0.15, 0.5)]
        ext = dict(none=[], const=[rng.uniform(0, 5)], cd=[rng.uniform(0, 8), rng.uniform(-0.6, 0), rng.uniform(-0.4, 0)],
                   cd_rho=[rng.uniform(0, 5), rng.uniform(-0.6, 0)], cd_sigma=[rng.uniform(0, 8), rng.uniform(-0.4, 0)])[kind]
        out.append(np.array(base + ext))
    return out


def c_checks():
    N, T, U, L, src = load_points()
    y = np.log(L)
    out = {"n_points": int(len(L)), "n_dc182": int((src == "dc182").sum()), "n_chin54": int((src == "chin54").sum())}
    ep = T / U
    out["epoch_hist"] = dict(zip(["<=1", "1-2", "2-5", "5-10", "10-16", "16-25", "25-50", ">50"], np.histogram(ep, [0, 1.01, 2, 5, 10, 16, 25, 50, 1e12])[0].tolist()))
    has54 = bool((src == "chin54").any())
    subsets = {"dc182_only": src == "dc182"}
    if has54:
        subsets.update({"all": np.ones(len(L), bool), "epochs<=16": ep <= 16.5})
    out["subsets"] = {}
    for sname, m in subsets.items():
        Ns, Ts, Us, Ls = N[m], T[m], U[m], L[m]
        sub = {"n": int(m.sum())}
        fits = {}
        for kind in ("none", "const", "cd", "cd_rho", "cd_sigma"):
            fun, q = fit(kind, Ns, Ts, Us, Ls, start_grid(kind))
            rm = float(np.sqrt(np.mean((model_logL(q, kind, Ns, Ts, Us) - np.log(Ls)) ** 2)))
            fits[kind] = dict(q=q.tolist(), huber=float(fun), rmse_logL=rm, k=NP[kind])
        sub["fits"] = fits
        # 10-fold CV(3회 반복), 최적점에서 시작(따뜻한 시작)
        cv = {}
        idx = np.arange(m.sum())
        for kind in ("none", "const", "cd"):
            errs = []
            for rep in range(3):
                perm = rng.permutation(idx)
                folds = np.array_split(perm, 10)
                for f_ in folds:
                    tr = np.setdiff1d(idx, f_)
                    _, qq = fit(kind, Ns[tr], Ts[tr], Us[tr], Ls[tr], [np.array(fits[kind]["q"])])
                    errs.append(((model_logL(qq, kind, Ns[f_], Ts[f_], Us[f_]) - np.log(Ls[f_])) ** 2))
            cv[kind] = float(np.sqrt(np.mean(np.concatenate(errs))))
        sub["cv10_rmse_logL"] = cv
        # N 외삽: N<=cut 로 적합하고 N>cut 예측
        ex = {}
        for cut in (3e8, 1.2e9):
            tr, te = Ns <= cut, Ns > cut
            if te.sum() < 5:
                continue
            e_ = {"n_train": int(tr.sum()), "n_test": int(te.sum())}
            for kind in ("none", "const", "cd"):
                _, qq = fit(kind, Ns[tr], Ts[tr], Us[tr], Ls[tr], start_grid(kind, 16) + [np.array(fits[kind]["q"])])
                e_[kind] = dict(train_rmse=float(np.sqrt(np.mean((model_logL(qq, kind, Ns[tr], Ts[tr], Us[tr]) - np.log(Ls[tr])) ** 2))),
                                test_rmse=float(np.sqrt(np.mean((model_logL(qq, kind, Ns[te], Ts[te], Us[te]) - np.log(Ls[te])) ** 2))),
                                test_bias=float(np.mean(model_logL(qq, kind, Ns[te], Ts[te], Us[te]) - np.log(Ls[te]))))
            ex[f"N<={cut:.1e}"] = e_
        sub["extrapolate_in_N"] = ex
        # 점 단위 부트스트랩 (200회, 따뜻한 시작)
        B = 200
        bs = {k: [] for k in ("const", "cd")}
        for _ in range(B):
            ii = rng.integers(0, m.sum(), m.sum())
            for kind in ("const", "cd"):
                _, qq = fit(kind, Ns[ii], Ts[ii], Us[ii], Ls[ii], [np.array(fits[kind]["q"])])
                bs[kind].append(qq)
        bs = {k: np.array(v) for k, v in bs.items()}
        ci = {}
        qc = bs["cd"]
        for j, nm in ((5, "logK"), (6, "rho"), (7, "sigma")):
            ci[nm] = dict(point=fits["cd"]["q"][j], lo=float(np.percentile(qc[:, j], 2.5)), hi=float(np.percentile(qc[:, j], 97.5)))
        ci["rho_neg_frac"] = float((qc[:, 6] < 0).mean())
        ci["sigma_neg_frac"] = float((qc[:, 7] < 0).mean())
        ci["alpha"] = dict(point=fits["cd"]["q"][3], lo=float(np.percentile(qc[:, 3], 2.5)), hi=float(np.percentile(qc[:, 3], 97.5)))
        ci["beta"] = dict(point=fits["cd"]["q"][4], lo=float(np.percentile(qc[:, 4], 2.5)), hi=float(np.percentile(qc[:, 4], 97.5)))
        Rc = np.exp(bs["const"][:, 5])
        ci["R_const"] = dict(point=float(np.exp(fits["const"]["q"][5])), lo=float(np.percentile(Rc, 2.5)), hi=float(np.percentile(Rc, 97.5)))
        # CD 식이 주는 R* (N, TPP=20) 구간
        Rg = {}
        for N_ in (30e6, 600e6, 3e9, 7e9):
            vals = np.exp(np.clip(qc[:, 5] + qc[:, 6] * np.log(20) + qc[:, 7] * np.log(N_), -6, 14))
            q0 = fits["cd"]["q"]
            pt = float(np.exp(np.clip(q0[5] + q0[6] * np.log(20) + q0[7] * np.log(N_), -6, 14)))
            Rg[f"N={N_:.0e}"] = dict(point=pt, lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)))
        ci["R_star_TPP20"] = Rg
        # 모수 상관 (logK, sigma)
        ci["corr_logK_sigma"] = float(np.corrcoef(qc[:, 5], qc[:, 7])[0, 1])
        sub["bootstrap_cd"] = ci
        out["subsets"][sname] = sub
    return out


res["C_public_points_refit"] = c_checks()
OUT.write_text(json.dumps(res, indent=1, default=float))
print("done", OUT)
