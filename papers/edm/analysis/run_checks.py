"""EDM 검산 스크립트: 전처리 식, 손실 여유, 샘플러 오차, 확률적 샘플러 분산, 논문 표 산술.

학습, 모델 추론, 몬테카를로는 하지 않는다. 데이터는 1차원 가우시안 혼합의 닫힌 식 잡음 제거기이고,
초기점은 분위수 격자(최대 1024점), 기댓값은 가우스-에르미트 구적법이다. CPU만 쓴다.
결과는 이 파일 옆 run_checks_results.json에 저장한다. 실행: python run_checks.py
"""
import json
import math
import time
from pathlib import Path

import torch

from minimal_impl import (
    DT, GMM1D, T, Counting, EDMSchedule, VESchedule, VPSchedule, c_noise_edm, edm_precond, edm_sigmas,
    expected_min_normals, expected_weighted_loss, expected_over_y_n, heun_sample, iddpm_sigmas, initial_points,
    linear_sampler_output_variance, local_truncation_error, lognormal_cdf, lognormal_quantile, mmse, nfe_heun,
    normal_quantiles, quantile_grid, reference_flow, rk4_flow, ve_precond, ve_sigma_train_cdf, vp_precond, vp_sigma_train_cdf,
)

HERE = Path(__file__).parent
OUT = HERE / "run_checks_results.json"
t_start = time.time()
R = {}

# 장난감 데이터. A: 두 봉우리(±0.5, 폭 0.1). B: 폭과 무게가 다른 세 봉우리.
TOY_A = GMM1D([0.5, 0.5], [-0.5, 0.5], [0.1, 0.1])
TOY_B = GMM1D([0.6, 0.3, 0.1], [-0.4, 0.3, 0.9], [0.15, 0.05, 0.3])
TOYS = {"A": TOY_A, "B": TOY_B}
SIGMAS = torch.exp(torch.linspace(math.log(1e-3), math.log(1e3), 25, dtype=DT))


def sd_of(g):
    return float(g.second_moment().sqrt())


# ---------------------------------------------------------------------------
# E1. 표 1의 전처리 식 (부록 B.6, 식 114-151)
# ---------------------------------------------------------------------------
def e1():
    out = {}
    g = TOY_A
    sdat = sd_of(g)
    pc = edm_precond(sdat)
    rows = []
    for s in SIGMAS:
        cin, cout, cskip, lam = pc.c_in(s), pc.c_out(s), pc.c_skip(s), pc.lam(s)
        in_var = expected_over_y_n(lambda y, n: (cin * (y + n)) ** 2, g, s)
        ft = expected_over_y_n(lambda y, n: pc.f_target(y, n, s) ** 2, g, s)
        F0 = lambda x, sig: pc.c_skip(sig) * x
        loss0 = expected_weighted_loss(g, s, F0, lam)
        rows.append({
            "sigma": float(s), "in_second_moment": float(in_var), "ftarget_second_moment": float(ft),
            "loss_F0": float(loss0), "eff_weight": float(pc.effective_weight(s)),
        })
    out["EDM_table"] = rows
    out["max_dev_in"] = max(abs(r["in_second_moment"] - 1) for r in rows)
    out["max_dev_ftarget"] = max(abs(r["ftarget_second_moment"] - 1) for r in rows)
    out["max_dev_loss0"] = max(abs(r["loss_F0"] - 1) for r in rows)
    out["max_dev_weight"] = max(abs(r["eff_weight"] - 1) for r in rows)
    out["sigma_data_toyA"] = sdat

    # c_skip가 c_out^2을 최소로 한다 (식 124-131): 촘촘한 격자로 확인
    cs_grid = torch.linspace(0, 1, 100001, dtype=DT)
    worst = 0.0
    for s in SIGMAS:
        cout2 = (1 - cs_grid) ** 2 * sdat ** 2 + cs_grid ** 2 * s ** 2
        worst = max(worst, abs(float(cs_grid[cout2.argmin()]) - float(pc.c_skip(s))))
    out["cskip_argmin_max_gap"] = worst

    # 입력 분산과 오차 증폭: 세 전처리 비교 (sigma_data = 0.5099)
    vp, ve = vp_precond(), ve_precond()
    cmp = []
    for s in [0.002, 0.02, 0.2, 2.0, 20.0, 80.0]:
        s = T(s)
        row = {"sigma": float(s)}
        for nm, p in (("EDM", pc), ("VP", vp), ("VE", ve)):
            row[nm] = {
                "input_second_moment": float((p.c_in(s) ** 2 * (sdat ** 2 + s ** 2))),
                "c_out_abs": float(p.c_out(s).abs()),
                "c_skip": float(p.c_skip(s)),
            }
        cmp.append(row)
    out["precond_compare"] = cmp

    # sigma_data가 실제 데이터와 다를 때 (0.5 고정 대 실제 0.51, 잘못 잡은 0.25와 1.0)
    mism = []
    for sd_assumed in [0.25, 0.5, 0.5099, 1.0]:
        p = edm_precond(sd_assumed)
        row = {"sigma_data_assumed": sd_assumed}
        for s in [0.05, 0.5, 5.0]:
            s = T(s)
            v_in = expected_over_y_n(lambda y, n: (p.c_in(s) * (y + n)) ** 2, g, s)
            ft = expected_over_y_n(lambda y, n: p.f_target(y, n, s) ** 2, g, s)
            row[f"in_var@{float(s)}"] = float(v_in)
            row[f"ftarget_var@{float(s)}"] = float(ft)
        mism.append(row)
    out["sigma_data_mismatch"] = mism

    # 평균이 0이 아닌 데이터: 식 116의 Var(y)가 2차 모멘트여야 한다 (평균 0 가정)
    gm = GMM1D([1.0], [1.0], [0.3])  # 평균 1, 표준편차 0.3
    s = T(1.0)
    e2 = float(gm.second_moment())
    res = {}
    for label, sd in (("std", float(gm.var().sqrt())), ("rms", math.sqrt(e2))):
        p = edm_precond(sd)
        res[label] = {"sigma_data": sd, "in_second_moment": float(expected_over_y_n(lambda y, n: (p.c_in(s) * (y + n)) ** 2, gm, s)),
                      "in_variance": float(expected_over_y_n(lambda y, n: (p.c_in(s) * (y + n)) ** 2, gm, s)
                                           - (p.c_in(s) * gm.mean()) ** 2)}
    out["nonzero_mean_case"] = res
    out["c_noise_examples"] = {str(s): float(c_noise_edm(s)) for s in (0.002, 0.3, 1.0, 80.0)}
    return out


R["E1_preconditioning"] = e1()
print("E1 done", round(time.time() - t_start, 1))


# ---------------------------------------------------------------------------
# E2. 손실 여유와 학습 잡음 분포 (5절, 그림 5a)
# ---------------------------------------------------------------------------
def e2():
    out = {}
    grid = torch.exp(torch.linspace(math.log(1e-3), math.log(1e2), 101, dtype=DT))
    edges = torch.cat([T([0.0]), torch.sqrt(grid[1:] * grid[:-1]), T([float("inf")])])
    dists = {
        "EDM 로그정규": lambda s: lognormal_cdf(s),
        "VP 균등 t": lambda s: vp_sigma_train_cdf(s),
        "VE 로그균등": lambda s: ve_sigma_train_cdf(s),
    }
    for name, g in TOYS.items():
        pc = edm_precond(sd_of(g))
        head = []
        for s in grid:
            head.append(1.0 - float(pc.lam(s) * mmse(g, s)))
        head = torch.tensor(head, dtype=DT)
        hmax = float(head.max())
        band = head >= 0.5 * hmax
        res = {"sigma_data": sd_of(g), "headroom_max": hmax, "sigma_at_max": float(grid[head.argmax()]),
               "band_lo": float(grid[band][0]), "band_hi": float(grid[band][-1]),
               "curve": {"sigma": [float(s) for s in grid[::5]], "headroom": [float(h) for h in head[::5]]}}
        for dn, cdf in dists.items():
            mass = cdf(edges[1:]) - cdf(edges[:-1])
            res[dn] = {
                "mass_in_band": float(mass[band].sum()),
                "expected_headroom": float((mass * head).sum()),
                "mass_below_1e-3_or_above_1e2": float(1 - mass.sum()),
            }
        out[name] = res
    out["lognormal"] = {
        "median_sigma": float(lognormal_quantile(0.5)),
        "central90": [float(lognormal_quantile(0.05)), float(lognormal_quantile(0.95))],
        "P_below_0.002": float(lognormal_cdf(0.002)), "P_above_80": float(1 - lognormal_cdf(80.0)),
        "P_0.05_to_5": float(lognormal_cdf(5.0) - lognormal_cdf(0.05)),
    }
    return out


R["E2_loss_headroom"] = e2()
print("E2 done", round(time.time() - t_start, 1))


# ---------------------------------------------------------------------------
# E3. 결정적 샘플러 (3절, 부록 D.1): NFE별 오차
# ---------------------------------------------------------------------------
N_GRID = 1024
NS = [8, 16, 32, 64, 128, 256, 512]


def rmse(a, b):
    return float(((a - b) ** 2).mean().sqrt())


def sample_error(D, sch, N, order, ref_cache, rho=None):
    ts = sch.t_steps(N)
    x0, xh0 = initial_points(sch, ts, N_GRID)
    key = (sch.name, float(ts[0]))
    if key not in ref_cache:
        ref_cache[key] = reference_flow(D, xh0, float(sch.sigma(ts[0])), n=1500)
    cnt = Counting(D)
    x = heun_sample(cnt, sch, ts, x0, order)
    return rmse(x, ref_cache[key]), cnt.n


def slope(ns, errs):
    x = torch.log(T(ns))
    y = torch.log(T(errs))
    xm, ym = x.mean(), y.mean()
    return float(((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum())


def nfe_to_reach(nfes, errs, target):
    """오차가 target 이하가 되는 최소 NFE를 로그-로그 선형보간으로 구한다. 닿지 않으면 None."""
    for i in range(len(errs)):
        if errs[i] <= target:
            if i == 0:
                return nfes[0]
            x0, x1 = math.log(nfes[i - 1]), math.log(nfes[i])
            y0, y1 = math.log(errs[i - 1]), math.log(errs[i])
            return math.exp(x0 + (math.log(target) - y0) * (x1 - x0) / (y1 - y0))
    return None


def e3():
    out = {}
    # (a) 기준 해 자체의 검증: 가우시안에서 닫힌 식과 RK4
    s2 = 0.26
    Dg = lambda x, sig: s2 / (s2 + T(sig) ** 2) * x
    z = normal_quantiles(N_GRID)
    xh0 = 80.0 * z
    exact = xh0 * math.sqrt(s2 / (s2 + 80.0 ** 2))
    out["reference_vs_closed_form_gauss"] = rmse(reference_flow(Dg, xh0, 80.0, n=1500), exact)
    # GMM: 단계 수 1500 대 3000
    ref1 = reference_flow(TOY_A.denoise, xh0, 80.0, n=1500)
    ref2 = reference_flow(TOY_A.denoise, xh0, 80.0, n=3000)
    out["reference_1500_vs_3000_gmm"] = rmse(ref1, ref2)
    # 가우시안에서 헌과 오일러의 전역 오차 차수
    cache = {}
    table = {}
    for data_name, D in (("gauss", Dg), ("toyA", TOY_A.denoise), ("toyB", TOY_B.denoise)):
        cache = {}
        if data_name == "gauss":
            # 닫힌 식 기준
            def err_gauss(sch, N, order):
                ts = sch.t_steps(N)
                x0, xh0_ = initial_points(sch, ts, N_GRID)
                x = heun_sample(Dg, sch, ts, x0, order)
                ex = xh0_ * torch.sqrt(T(s2) / (s2 + sch.sigma(ts[0]) ** 2))
                return rmse(x, ex)
            errf = err_gauss
        else:
            def errf(sch, N, order, D=D, cache=cache):
                return sample_error(D, sch, N, order, cache)[0]
        rows = {}
        for sname, sch in (("EDM rho=7", EDMSchedule()), ("EDM rho=3", EDMSchedule(rho=3)), ("VP", VPSchedule()), ("VE", VESchedule())):
            for order, solver in ((1, "euler"), (2, "heun")):
                errs = [errf(sch, N, order) for N in NS]
                nfes = [N if order == 1 else nfe_heun(N) for N in NS]
                rows[f"{sname} {solver}"] = {"N": NS, "nfe": nfes, "rmse": errs, "slope_N32_512": slope(NS[2:], errs[2:])}
        table[data_name] = rows
    out["error_vs_nfe"] = table
    # NFE 도달량: 오차 0.01 이하
    reach = {}
    for dn in ("toyA", "toyB"):
        reach[dn] = {}
        for tgt in (0.02, 0.005):
            reach[dn][str(tgt)] = {k: nfe_to_reach(v["nfe"], v["rmse"], tgt) for k, v in table[dn].items()}
    out["nfe_to_reach"] = reach
    # (b) rho 스윕 (NFE 35와 79, 즉 N = 18, 40)
    sweep = {}
    for dn, D in (("toyA", TOY_A.denoise), ("toyB", TOY_B.denoise)):
        cache = {}
        sweep[dn] = {}
        for N in (18, 40):
            sweep[dn][str(N)] = {str(r): sample_error(D, EDMSchedule(rho=r), N, 2, cache)[0] for r in (1, 2, 3, 4, 5, 7, 10, 14)}
    out["rho_sweep_heun"] = sweep
    # (c) 마지막 한 스텝은 D를 돌려준다 (sigma = t일 때 단 한 번의 오일러 스텝으로 D)
    x = T([0.3, -0.7, 1.9])
    d = (x - TOY_A.denoise(x, T(0.8))) / T(0.8)
    out["single_euler_step_to_zero_equals_D"] = float((x + (0.0 - 0.8) * d - TOY_A.denoise(x, T(0.8))).abs().max())
    return out


R["E3_samplers"] = e3()
print("E3 done", round(time.time() - t_start, 1))


# ---------------------------------------------------------------------------
# E4. 국소 절단 오차 (부록 D.1, 그림 13a, b)
# ---------------------------------------------------------------------------
def e4():
    out = {}
    N = 64
    for dn, g in (("toyA", TOY_A), ("toyB", TOY_B)):
        res = {}
        q = quantile_grid(192)
        for rho in (1, 2, 3, 5, 7, 10):
            sig = edm_sigmas(N, rho=rho)
            rows = []
            for i in range(1, N):
                sa, sb = float(sig[i - 1]), float(sig[i])
                xa = g.noisy_quantile(q, sa)
                d = (xa - g.denoise(xa, T(sa))) / sa
                # 기준 해는 한 번만 계산한다
                ref = rk4_flow(g.denoise, xa, sa, sb, 64)
                h = sb - sa
                xe = xa + h * d
                d2 = (xe - g.denoise(xe, T(sb))) / sb
                xh = xa + h * (0.5 * d + 0.5 * d2)
                rows.append({"sigma_i": sb, "h": h, "euler": rmse(xe, ref), "heun": rmse(xh, ref)})
            rng = [r for r in rows if 0.01 <= r["sigma_i"] <= 30]
            res[str(rho)] = {
                "max_euler": max(r["euler"] for r in rows), "max_heun": max(r["heun"] for r in rows),
                "sigma_at_max_heun": max(rows, key=lambda r: r["heun"])["sigma_i"],
                "heun_max_over_min_in_0.01_30": max(r["heun"] for r in rng) / min(r["heun"] for r in rng),
                "euler_max_over_min_in_0.01_30": max(r["euler"] for r in rng) / min(r["euler"] for r in rng),
                "curve": {"sigma": [r["sigma_i"] for r in rows], "euler": [r["euler"] for r in rows], "heun": [r["heun"] for r in rows]},
            }
        out[dn] = res
    # 국소 오차의 차수: 같은 구간 [sa, sb]를 k개로 나눠 스텝 폭 절반 때 오차 비 (오일러 4배, 헌 8배)
    g = TOY_A
    sa, sb0 = 1.0, 0.0
    orders = {}
    q = quantile_grid(192)
    xa = g.noisy_quantile(q, sa)
    for method in ("euler", "heun"):
        errs = []
        hs = [0.4, 0.2, 0.1, 0.05]
        for h in hs:
            tau = local_truncation_error(g.denoise, xa, sa, sa - h, method, n_ref=64)
            errs.append(rmse(tau, torch.zeros_like(tau)))
        orders[method] = {"h": hs, "err": errs, "ratio_per_halving": [errs[i] / errs[i + 1] for i in range(len(hs) - 1)]}
    out["local_order"] = orders
    return out


R["E4_local_truncation"] = e4()
print("E4 done", round(time.time() - t_start, 1))


# ---------------------------------------------------------------------------
# E5. 확률적 샘플러 (4절, 알고리즘 2): 선형 잡음 제거기에서 출력 분산을 정확히 계산
# ---------------------------------------------------------------------------
def e5():
    out = {}
    s2 = 0.26
    D = lambda x, sig: s2 / (s2 + T(sig) ** 2) * x
    cfg = {
        "deterministic": dict(S_churn=0),
        "churn40 (0.05-50)": dict(S_churn=40, S_tmin=0.05, S_tmax=50),
        "churn40 전 구간": dict(S_churn=40),
        "churn40 S_noise=1.007": dict(S_churn=40, S_tmin=0.05, S_tmax=50, S_noise=1.007),
    }
    rows = {}
    for N in (8, 18, 32, 64, 128):
        ts = edm_sigmas(N)
        sd0 = float(torch.sqrt(s2 + ts[0] ** 2))
        rows[str(N)] = {k: float(linear_sampler_output_variance(D, ts, sd0, **kw)) / s2 - 1 for k, kw in cfg.items()}
    out["exact_denoiser_var_rel_err"] = rows
    # 오일러 한 스텝짜리 두 변형: 논문 방식(증가한 잡음 수준에서 D 평가) 대 오일러-마루야마식(x_i, t_i에서 평가)
    cmp = {}
    for N in (8, 18, 32, 64, 128):
        ts = edm_sigmas(N)
        sd0 = float(torch.sqrt(s2 + ts[0] ** 2))
        common = dict(S_churn=40, S_tmin=0.05, S_tmax=50)
        cmp[str(N)] = {
            "euler_deterministic": float(linear_sampler_output_variance(D, ts, sd0, heun=False, S_churn=0)) / s2 - 1,
            "ours_euler": float(linear_sampler_output_variance(D, ts, sd0, heun=False, **common)) / s2 - 1,
            "em_like_euler": float(linear_sampler_output_variance(D, ts, sd0, eval_at_initial_state=True, **common)) / s2 - 1,
        }
    out["ours_vs_em_like"] = cmp
    # 교정 효과: 초기 표준편차가 10% 틀렸을 때 (분산 21% 과대) 확률성이 오차를 줄이는가
    corr = {}
    for N in (32, 64, 128):
        ts = edm_sigmas(N)
        sd0 = float(torch.sqrt(s2 + ts[0] ** 2)) * 1.1
        corr[str(N)] = {str(sc): float(linear_sampler_output_variance(D, ts, sd0, S_churn=sc, S_tmin=0.0, S_tmax=float("inf"))) / s2 - 1
                        for sc in (0, 10, 20, 40, 80, 160)}
    out["corrects_bad_start_var_rel_err"] = corr
    # 감마 상한: 새 잡음이 이미 있는 잡음보다 많지 않다
    ts = edm_sigmas(18)
    N = 18
    gam = min(40 / N, math.sqrt(2) - 1)
    out["gamma_clamp"] = {"gamma": gam, "added_var_over_t2": (1 + gam) ** 2 - 1, "S_churn_over_N": 40 / N}
    # 주변분포 보존: 정확한 가우시안 흐름 + 잡음 주입이 분산을 보존하는가 (한 스텝, 정확한 ODE 스텝)
    return out


R["E5_stochastic"] = e5()
print("E5 done", round(time.time() - t_start, 1))


# ---------------------------------------------------------------------------
# E6. 논문 표와 본문 수치 산술
# ---------------------------------------------------------------------------
def e6():
    out = {}
    out["nfe"] = {str(N): nfe_heun(N) for N in (18, 40, 256)}
    out["train_iterations"] = {
        "200Mimg_batch512": 200e6 / 512, "2500Mimg_batch4096": 2500e6 / 4096, "batch_per_gpu_4096_over_32": 4096 / 32,
    }
    # 가속 배수: 그림 2의 강조 점 NFE (35, 27, 79)과 본문 7.3x, 300x, 3.2x에서 원본 NFE를 역산
    out["speedup_implied_original_nfe"] = {"VP": 7.3 * 35, "VE": 300 * 27, "DDIM": 3.2 * 79,
                                           "VP_if_256": 256 / 35, "VE_if_8192": 8192 / 27, "DDIM_if_256": 256 / 79}
    t2 = {  # 표 2 (CIFAR-10 cond VP/VE, uncond VP/VE, FFHQ VP/VE, AFHQv2 VP/VE)
        "A": [2.48, 3.11, 3.01, 3.77, 3.39, 25.95, 2.58, 18.52],
        "B": [2.18, 2.48, 2.51, 2.94, 3.13, 22.53, 2.43, 23.12],
        "C": [2.08, 2.52, 2.31, 2.83, 2.78, 41.62, 2.54, 15.04],
        "D": [2.09, 2.64, 2.29, 3.10, 2.94, 3.39, 2.79, 3.81],
        "E": [1.88, 1.86, 2.05, 1.99, 2.60, 2.81, 2.29, 2.28],
        "F": [1.79, 1.79, 1.97, 1.98, 2.39, 2.53, 1.96, 2.16],
    }
    cols = ["C10c-VP", "C10c-VE", "C10u-VP", "C10u-VE", "FFHQ-VP", "FFHQ-VE", "AFHQ-VP", "AFHQ-VE"]
    steps = "ABCDEF"
    rel = {}
    for a, b in zip(steps[:-1], steps[1:]):
        rel[f"{a}->{b}"] = {c: (t2[b][i] - t2[a][i]) / t2[a][i] * 100 for i, c in enumerate(cols)}
    out["table2_rel_change_pct"] = rel
    out["table2_A_to_F_pct"] = {c: (t2["F"][i] - t2["A"][i]) / t2["A"][i] * 100 for i, c in enumerate(cols)}
    within2 = {k: [c for c, v in r.items() if abs(v) <= 2.0] for k, r in rel.items()}
    out["table2_steps_within_2pct"] = within2
    worse = {k: [c for c, v in r.items() if v > 0] for k, r in rel.items()}
    out["table2_steps_that_got_worse"] = worse
    # 최솟값 고르기 편향
    e_min3 = expected_min_normals(3)
    out["min_of_3"] = {"E_min_std_units": e_min3, "closed_form_3_over_2sqrtpi": 3 / (2 * math.sqrt(math.pi))}
    cmpv = {}
    for label, fid, ref in (("CIFAR-10 cond 1.79 대 StyleGAN-XL 1.85", 1.79, 1.85), ("CIFAR-10 uncond 1.97 대 2.10", 1.97, 2.10),
                            ("ImageNet-64 1.36 대 1.48", 1.36, 1.48)):
        gap_pct = (ref - fid) / ref * 100
        row = {"gap_pct": gap_pct}
        for sd_pct in (1.0, 2.0):  # FID 반복 계산의 표준편차(상대, %)를 1%와 2%로 가정
            bias_pct = e_min3 * sd_pct  # 세 번 중 최솟값은 평균보다 0.846 sd 낮다(음수)
            mean_fid = fid / (1 + bias_pct / 100)
            row[f"bias_pct_sd{sd_pct}"] = bias_pct
            row[f"mean_fid_sd{sd_pct}"] = mean_fid
            row[f"gap_vs_mean_fid_pct_sd{sd_pct}"] = (ref - mean_fid) / ref * 100
        cmpv[label] = row
    out["min_of_3_vs_records"] = cmpv
    # iDDPM 격자: 표 1의 j0 = 8과 sigma 범위
    u = iddpm_sigmas()
    out["iddpm"] = {"u_0": float(u[0]), "u_8": float(u[8]), "u_M-1": float(u[999]), "u_M": float(u[1000]),
                    "n_u_in_0.0064_80.2": int(((u >= 0.0064) & (u <= 80.21)).sum())}
    # 표 1의 잡음 분포에서 실제 학습에 쓰이는 sigma 범위
    out["cost"] = {"project_MWh": 250, "per_Mimg_note": "논문 본문: 프로젝트 전체 약 250 MWh"}
    return out


R["E6_arithmetic"] = e6()
print("E6 done", round(time.time() - t_start, 1))

R["elapsed_sec"] = time.time() - t_start
OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
print("saved", OUT, round(R["elapsed_sec"], 1), "s")
