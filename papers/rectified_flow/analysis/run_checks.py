"""Rectified flow 검산 스크립트: 닫힌 식 속도장으로 식, 정리, 보간 곡선 비교, 논문 표 산술을 확인한다.

학습, 모델 추론, 몬테카를로는 하지 않는다. 데이터는 1차원 가우시안 혼합과 다차원 가우시안 결합의 닫힌 식 속도장이고,
초기점은 분위수 격자나 에르미트 구적법 격자(결정적, 4096점 이하), 적분은 심프슨·가우스-르장드르·에르미트 구적법이다. CPU만 쓴다.
결과는 이 파일 옆 run_checks_results.json에 저장한다. 실행: python run_checks.py
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from minimal_impl import (
    DT, GaussCoupling, Mix1D, T, bures_w2sq, coupling_cost, coupling_interp_straightness, euler_path, extrapolation_error, flow, gauss,
    hermite_grid, indep_cost, marginal, nw_velocity, pushforward_w2, quantile_grid, rectify_gaussian, rf_interp,
    straightness, subvp_interp, theorem_37_bound, V_indep, ve_interp, velocity, velocity_eq4, vp_alpha_beta,
    vp_const_speed_interp, vp_interp, _vp_alpha,
)

HERE = Path(__file__).parent
OUT = HERE / "run_checks_results.json"
t_start = time.time()
R = {}

# 장난감 분포. 모두 독립 결합 pi0 x pi1.
TOYS = {
    "GAUSS": (gauss(0.0, 1.0), gauss(2.0, 0.5)),                                                   # 가우시안 대 가우시안
    "BIMODAL": (gauss(0.0, 1.0), Mix1D([0.5, 0.5], [-1.0, 1.0], [0.1, 0.1])),                      # 그림 4·5와 같은 꼴: 낮은 분산 두 봉우리
    "MIXMIX": (Mix1D([0.5, 0.5], [-1.0, 1.0], [0.3, 0.3]), Mix1D([0.5, 0.3, 0.2], [-2.0, 0.0, 2.5], [0.2, 0.2, 0.2])),
}
CONVEX_COSTS = {
    "abs": lambda x: x.abs(),
    "sq": lambda x: x ** 2,
    "abs1.5": lambda x: x.abs() ** 1.5,
    "abs3": lambda x: x.abs() ** 3,
    "huber": lambda x: torch.where(x.abs() < 1, 0.5 * x ** 2, x.abs() - 0.5),
    "exp": lambda x: torch.exp(0.5 * x),
}


def monotone_map(z0, pi0, pi1):
    """1차원에서 pi0를 pi1로 옮기는 유일한 단조 사상 Q1(F0(z)) (정리 3.10)."""
    return pi1.quantile(pi0.cdf(z0))


# ---------------------------------------------------------------------------
# E1. 가우시안 대 가우시안: S, V, 식 (13)의 닫힌 식
# ---------------------------------------------------------------------------
def e1():
    out = {}
    for (m0, s0, m1, s1) in [(0.0, 1.0, 2.0, 0.5), (1.0, 0.3, -1.0, 2.0), (0.0, 1.0, 0.0, 1.0)]:
        pi0, pi1 = gauss(m0, s0), gauss(m1, s1)
        ip = rf_interp()
        xs, ws = hermite_grid(pi0, 64)
        vf = lambda z, t: velocity(z, t, pi0, pi1, ip)
        P = flow(xs, pi0, pi1, ip, 200)
        S = straightness(P, ws, vf)
        V = V_indep(pi0, pi1)
        # 닫힌 식: S = int sigma_dot^2 - (s1 - s0)^2, V = s0^2 + s1^2 - int sigma_dot^2, sigma_t^2 = t^2 s1^2 + (1-t)^2 s0^2
        ts = torch.linspace(0, 1, 20001, dtype=DT)
        sig = torch.sqrt(ts ** 2 * s1 ** 2 + (1 - ts) ** 2 * s0 ** 2)
        sd = torch.gradient(sig, spacing=(ts,))[0]
        int_sd2 = float(torch.trapezoid(sd ** 2, ts))
        T_exact = m1 + s1 / s0 * (xs - m0)
        out[f"N({m0},{s0})->N({m1},{s1})"] = {
            "S_numeric": S, "S_closed": int_sd2 - (s1 - s0) ** 2, "V_numeric": V, "V_closed": s0 ** 2 + s1 ** 2 - int_sd2,
            "S_plus_V": S + V, "two_s0_s1": 2 * s0 * s1,
            "max_err_flow_map": float((P[-1] - T_exact).abs().max()),
            "cost_indep": indep_cost(pi0, pi1, lambda x: x ** 2), "cost_Z": coupling_cost(xs, P[-1], ws, lambda x: x ** 2),
            "cost_gap_closed": (m1 - m0) ** 2 + s0 ** 2 + s1 ** 2 - ((m1 - m0) ** 2 + (s1 - s0) ** 2),
        }
    return out


# ---------------------------------------------------------------------------
# E2. 식 (4)와 식 (5), 시간 대칭, 가역성
# ---------------------------------------------------------------------------
def e2():
    out = {}
    xg = torch.linspace(-3, 3, 241, dtype=DT)
    eq4 = {}
    for name, (pi0, pi1) in TOYS.items():
        if len(pi0.w) != 1:
            continue
        errs = []
        for t in (0.05, 0.3, 0.6, 0.8):
            a = velocity(xg, t, pi0, pi1, rf_interp())
            b = velocity_eq4(xg, t, pi0, pi1)
            errs.append(float((a - b).abs().max()))
        eq4[name] = {"max_abs_diff_over_t": max(errs)}
    out["eq4_vs_closed_form"] = eq4
    out["eq4_t_grid"] = [0.05, 0.3, 0.6, 0.8]
    # 식 (5)의 커널 추정량: h -> 0에서 v^X로 수렴하는 속도 (BIMODAL, t = 0.4, 구간 [-2, 2])
    pi0, pi1 = TOYS["BIMODAL"]
    zg = torch.linspace(-2, 2, 161, dtype=DT)
    exact = velocity(zg, 0.4, pi0, pi1, rf_interp())
    rows = []
    for h in (0.4, 0.2, 0.1, 0.05, 0.025, 0.0125):
        e = nw_velocity(zg, 0.4, h, pi0, pi1) - exact
        rows.append({"h": h, "max_err": float(e.abs().max()), "rms_err": float(torch.sqrt((e ** 2).mean()))})
    out["nw_estimator_vs_h"] = rows
    out["nw_log_slope_rms"] = float(np.polyfit(np.log([r["h"] for r in rows[2:]]), np.log([r["rms_err"] for r in rows[2:]]), 1)[0])
    # 시간 대칭: 두 분포를 바꾸면 v~(x, t) = -v(x, 1 - t)
    sym = {}
    for name, (pi0, pi1) in TOYS.items():
        e = 0.0
        for t in (0.1, 0.5, 0.8):
            a = velocity(xg, t, pi1, pi0, rf_interp())
            b = -velocity(xg, 1 - t, pi0, pi1, rf_interp())
            e = max(e, float((a - b).abs().max()))
        sym[name] = e
    out["time_symmetry_max_abs_diff"] = sym
    # 역방향 적분이 Z_0를 되돌림 (5.3절의 주기 일관성)
    rev = {}
    for name, (pi0, pi1) in TOYS.items():
        x0, w0, _ = quantile_grid(pi0, 512)
        ip = rf_interp()
        P = flow(x0, pi0, pi1, ip, 400)
        back = flow_back(P[-1], pi0, pi1, ip, 400)
        rev[name] = float((back - x0).abs().max())
    out["reverse_flow_recovers_z0_max_err"] = rev
    return out


def flow_back(z1, pi0, pi1, ip, n):
    """dX~/dt = -v(X~, 1 - t), X~_0 = z1을 RK4로 적분해 X~_1 = Z_0를 얻는다."""
    h = 1.0 / n
    z = z1.clone()
    f = lambda z, t: -velocity(z, 1 - t, pi0, pi1, ip)
    for i in range(n):
        t = i * h
        k1 = f(z, t); k2 = f(z + 0.5 * h * k1, t + 0.5 * h); k3 = f(z + 0.5 * h * k2, t + 0.5 * h); k4 = f(z + h * k3, t + h)
        z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return z


# ---------------------------------------------------------------------------
# E3. 주변분포 보존 (정리 3.3), 단조성 (보조정리 3.9), 볼록 비용 (정리 3.5), 식 (13)
# ---------------------------------------------------------------------------
def e3():
    out = {}
    for name, (pi0, pi1) in TOYS.items():
        ip = rf_interp()
        res = {}
        # 정리 3.3: cdf_{X_t}(Z_t) = u_i 를 모든 t에서
        x0, w0, u = quantile_grid(pi0, 1024)
        P = flow(x0, pi0, pi1, ip, 200)
        dev = 0.0
        for i in range(0, 201, 20):
            t = i / 200
            dev = max(dev, float((marginal(t, pi0, pi1, ip).cdf(P[i]) - u).abs().max()))
        res["thm33_max_cdf_deviation"] = dev
        # 보조정리 3.9 / 정리 3.10: 흐름의 종점 사상이 단조 사상 Q1 F0 와 같고 엄격 증가
        Tq = monotone_map(x0, pi0, pi1)
        res["flow_map_vs_monotone_map_max_err"] = float((P[-1] - Tq).abs().max())
        res["flow_map_strictly_increasing"] = bool((P[-1][1:] > P[-1][:-1]).all())
        res["min_gap_z1"] = float((P[-1][1:] - P[-1][:-1]).min())
        # 경로 비교차: 모든 t에서 Z_t가 순서를 보존
        res["paths_never_cross"] = bool(all((P[i][1:] > P[i][:-1]).all() for i in range(P.shape[0])))
        # 정리 3.5: 모든 볼록 비용에서 E c(Z1-Z0) <= E c(X1-X0). 흐름 종점 사상이 계단에 가까워 분위수 격자 4096점을 쓴다
        # (에르미트 64점은 계단 폭 0.1을 풀지 못해 식 (13) 잔차가 0.02-0.1이 된다)
        xs, ws, _ = quantile_grid(pi0, 4096)
        Ph = flow(xs, pi0, pi1, ip, 200)
        Th = monotone_map(xs, pi0, pi1)
        costs = {}
        for cn, c in CONVEX_COSTS.items():
            ci = indep_cost(pi0, pi1, c)
            cz = coupling_cost(xs, Ph[-1], ws, c)
            cm = coupling_cost(xs, Th, ws, c)
            costs[cn] = {"indep": ci, "rect": cz, "monotone": cm, "ratio_rect_over_indep": cz / ci, "rect_le_indep": cz <= ci + 1e-12}
        res["convex_costs"] = costs
        # 식 (13): E|X1-X0|^2 - E|Z1-Z0|^2 = S(Z) + V(X)
        vf = lambda z, t: velocity(z, t, pi0, pi1, ip)
        S = straightness(Ph, ws, vf)
        V = V_indep(pi0, pi1)
        gap = costs["sq"]["indep"] - costs["sq"]["rect"]
        res["eq13"] = {"S": S, "V": V, "S_plus_V": S + V, "cost_gap": gap, "residual": S + V - gap}
        # 2차 reflow: 종점 결합이 단조이므로 V = 0이고 (Z0, Z1)은 Rectify의 고정점(정리 3.6). 보간 직선이 서로 안 만남을 확인
        ts = torch.linspace(0, 1, 101, dtype=DT)
        lines = (1 - ts)[:, None] * x0[None, :] + ts[:, None] * P[-1][None, :]
        res["second_stage_lines_noncrossing"] = bool((lines[:, 1:] > lines[:, :-1]).all())
        out[name] = res
    return out


# ---------------------------------------------------------------------------
# E4. 보간 곡선 비교 (그림 4, 5, 10, 명제 3.11): BIMODAL
# ---------------------------------------------------------------------------
def e4():
    pi0, pi1 = TOYS["BIMODAL"]
    out = {"interps": {}}
    ips = {"RF": rf_interp(), "VP": vp_interp(), "subVP": subvp_interp(), "VP_const_speed": vp_const_speed_interp(),
           "VE(sigma_max=3)": ve_interp(0.01, 3.0)}
    for nm, ip in ips.items():
        m0 = marginal(0.0, pi0, pi1, ip)
        x0, w0, _ = quantile_grid(m0, 2048)
        vf = lambda z, t: velocity(z, t, pi0, pi1, ip)
        P = flow(x0, pi0, pi1, ip, 400)
        S = straightness(P, w0, vf)
        mid = int(round(0.5 * 400))
        prog_half = float((w0 * (P[mid] - P[0]).abs()).sum() / (w0 * (P[-1] - P[0]).abs()).sum())
        d2 = float((w0 * (P[-1] - P[0]) ** 2).sum())
        rec = {"S": S, "S_over_E_dist2": S / d2, "pi0_std": float(m0.var ** 0.5), "w2_full_flow": pushforward_w2(P[-1], w0, pi1), "progress_at_t_half": prog_half}
        # 오일러 N스텝의 W2(정확한 1차원 분위수 결합)
        rec["euler_w2"] = {}
        for N in (1, 2, 3, 5, 10, 20, 100):
            rec["euler_w2"][str(N)] = pushforward_w2(euler_path(vf, x0, N)[-1], w0, pi1)
        # 그림 10: z_hat_1^t = z_t + (1-t) v(z_t, t) 와 Z_1의 RMS 차이를 pi1의 표준편차로 정규화
        std1 = pi1.var ** 0.5
        ex = extrapolation_error(P, vf, [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.6, 0.8])
        rec["extrapolation_rms_over_std1"] = {str(t): float(torch.sqrt((w0 * e ** 2).sum()) / std1)
                                              for t, e in zip([0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.6, 0.8], ex)}
        out["interps"][nm] = rec
    # 2-rectified flow(= RF의 고정점): 종점 결합이 단조 직선이므로 같은 격자에서 오일러 N스텝이 정확
    x0, w0, _ = quantile_grid(pi0, 2048)
    P1 = flow(x0, pi0, pi1, rf_interp(), 400)
    z0s, z1s = x0, P1[-1]

    def v2(x, t):
        g = (1 - t) * z0s + t * z1s
        d = z1s - z0s
        return torch.as_tensor(np.interp(x.numpy(), g.numpy(), d.numpy()), dtype=DT)

    rec = {"euler_w2": {}}
    for N in (1, 2, 5, 100):
        rec["euler_w2"][str(N)] = pushforward_w2(euler_path(v2, x0, N)[-1], w0, pi1)
    # 노드 사이의 점(중점)에서 시작해도 직선: S(Z^2)
    xm = 0.5 * (z0s[1:] + z0s[:-1])
    Pm = euler_path(v2, xm, 1)  # 오일러 1스텝
    Pm_fine = flow_generic(v2, xm, 400)
    rec["midpoint_one_step_vs_400_step_max_diff"] = float((Pm[-1] - Pm_fine[-1]).abs().max())
    rec["S"] = straightness(Pm_fine, torch.full((xm.numel(),), 1.0 / xm.numel(), dtype=DT), v2)
    out["RF2"] = rec
    # 같은 단조 결합 (z0, z1)을 선형 보간과 sub-VP 보간으로 다시 이으면: 선형은 S = 0, sub-VP는 S > 0이고 결합이 고정이라 더 줄지 않는다
    wq = torch.full((z0s.numel(),), 1.0 / z0s.numel(), dtype=DT)
    out["reflow_with_same_interp_S"] = {"RF": coupling_interp_straightness(z0s, z1s, wq, rf_interp()),
                                        "subVP": coupling_interp_straightness(z0s, z1s, wq, subvp_interp()),
                                        "subVP_first_stage": out["interps"]["subVP"]["S"]}
    # 1 스텝 오일러는 v(z, 0) = E[X1] - z 라서 모든 z에서 E[X1]에 도착한다 (그림 5의 주장)
    one = {}
    for name, (p0, p1) in TOYS.items():
        x0_, _, _ = quantile_grid(p0, 512)
        z1 = x0_ + velocity(x0_, 0.0, p0, p1, rf_interp())
        one[name] = {"max_abs_dev_from_mean_pi1": float((z1 - p1.mean).abs().max()), "mean_pi1": p1.mean}
    out["one_euler_step_from_1RF_is_the_mean"] = one
    # 명제 3.11: VP 기본 (a, b) 에서 eta, sigma, (16)의 항등식
    ts = torch.linspace(0.0, 1.0, 2001, dtype=DT)
    al, dal = _vp_alpha(ts)
    be = torch.sqrt(1 - al ** 2)
    eta = -dal / al
    sig2 = 2 * al ** -1 * dal  # VP: sigma^2 = 2 alpha'/alpha
    bdot = -al * dal / be
    sig2_general = 2 * be ** 2 * (dal / al - bdot / be)
    out["prop311_vp"] = {
        "alpha0": float(al[0]), "beta0": float(be[0]), "alpha0_over_beta0": float(al[0] / be[0]),
        "max_dev_sigma2_general_vs_vp": float((sig2_general[:-1] - sig2[:-1]).abs().max()),
        "max_dev_eta_vs_minus_half_sigma2": float((eta[:-1] + 0.5 * sig2[:-1]).abs().max()),
        "sigma2_equals_a_1mt_plus_b_max_dev": float((sig2 - (19.9 * (1 - ts) + 0.1)).abs().max()),
        "eq16_beta2_vs_integral_max_dev": eq16_dev(ts, al, be),
    }
    return out


def flow_generic(vfun, x0, n):
    from minimal_impl import rk4_path
    return rk4_path(vfun, x0, n)


def eq16_dev(ts, al, be):
    """식 (16): beta_t^2 = int_t^1 exp(2 int_t^s eta_r dr) sigma_s^2 ds. VP에서 eta = -sigma^2/2이면 exp(2 int eta) = alpha_t^2/alpha_s^2 ... 직접 누적 적분으로 비교."""
    a2 = al ** 2
    sig2 = 19.9 * (1 - ts) + 0.1
    # exp(2 int_t^s eta_r dr) = (alpha_s/alpha_t)^(-2)?  eta = -alpha'/alpha -> int_t^s eta = -ln(alpha_s/alpha_t) -> exp(2 int) = (alpha_t/alpha_s)^2
    dev = 0.0
    for i in range(0, ts.numel() - 1, 200):
        integrand = a2[i] / a2[i:] * sig2[i:]
        val = float(torch.trapezoid(integrand, ts[i:]))
        dev = max(dev, abs(val - float(be[i] ** 2)))
    return dev


# ---------------------------------------------------------------------------
# E5. 다차원 가우시안 결합의 reflow
# ---------------------------------------------------------------------------
def e5():
    out = {}

    def rot(th):
        return T([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])

    cases = {
        "2D_noncommuting": (T([0.0, 0.0]), T([1.0, 0.5]), T([[1.0, 0.0], [0.0, 0.05]]), rot(0.9) @ T([[1.0, 0.0], [0.0, 0.05]]) @ rot(0.9).T),
        "2D_commuting": (T([0.0, 0.0]), T([1.0, 0.5]), T([[1.0, 0.0], [0.0, 0.05]]), T([[0.2, 0.0], [0.0, 1.5]])),
        "3D_noncommuting": (T([0.0, 0.0, 0.0]), T([1.0, -0.5, 0.3]), torch.diag(T([1.0, 0.3, 0.05])),
                            (lambda R: R @ torch.diag(T([1.2, 0.05, 0.4])) @ R.T)(rot3(0.7, 0.5))),
    }
    for name, (m0, m1, S0, S1) in cases.items():
        gc = GaussCoupling.independent(m0, m1, S0, S1)
        e2 = gc.mean_cost2()
        w2 = bures_w2sq(m0, m1, S0, S1)
        rows = []
        cur = gc
        for k in range(1, 5):
            r = rectify_gaussian(cur)
            cost_prev = cur.mean_cost2()
            Tm = r["T"]
            rows.append({
                "k": k, "S(Z^k)": r["S"], "V(Z^{k-1})": r["V"], "cost_Zk": r["cost"], "cost_prev": cost_prev,
                "eq13_residual": (cost_prev - r["cost"]) - (r["S"] + r["V"]),
                "marginal_S1_err": float((r["coupling"].S1 - S1).abs().max()),
                "T_asymmetry": float((Tm - Tm.T).norm()),
                "min_real_eig_T": float(torch.linalg.eigvals(Tm).real.min()),
            })
            cur = r["coupling"]
        out[name] = {"E_cost_indep": e2, "W2_sq": w2, "rows": rows,
                     "gap_fixed_point_over_W2sq": rows[-1]["cost_Zk"] / w2 - 1,
                     "thm37_sum_S_plus_V": sum(r["S(Z^k)"] + r["V(Z^{k-1})"] for r in rows),
                     "thm37_bound_E_cost": e2}
    return out


def rot3(a, b):
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    Rz = T([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    Rx = T([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])
    return Rz @ Rx


# ---------------------------------------------------------------------------
# E6. 논문 표 산술
# ---------------------------------------------------------------------------
def e6():
    out = {}
    # 표 1(a)의 한 스텝 행 (FID, 재현율): 증류 없음 / 증류
    t1 = {
        "1-RF": {"nfe": 1, "fid": 378.0, "fid_distill": 6.18, "recall": 0.0, "recall_distill": 0.45},
        "2-RF": {"nfe": 1, "fid": 12.21, "fid_distill": 4.85, "recall": 0.34, "recall_distill": 0.50},
        "3-RF": {"nfe": 1, "fid": 8.15, "fid_distill": 5.21, "recall": 0.41, "recall_distill": 0.51},
    }
    out["table1a_one_step"] = t1
    out["intro_claim_fid_recall"] = {"claimed": (4.85, 0.51), "table_2RF_distill": (4.85, 0.50), "table_3RF_distill": (5.21, 0.51),
                                     "any_row_has_both": any(abs(r["fid_distill"] - 4.85) < 1e-9 and abs(r["recall_distill"] - 0.51) < 1e-9 for r in t1.values())}
    # 전체 시뮬레이션: FID가 reflow마다 나빠지고 NFE는 줄어든다
    full = {"1-RF": (127, 2.58, 0.57), "2-RF": (110, 3.36, 0.54), "3-RF": (104, 3.96, 0.53), "VP ODE": (140, 3.93, 0.51), "sub-VP ODE": (146, 3.16, 0.55)}
    out["table1a_full_rk45"] = full
    out["fid_increase_per_reflow_pct"] = {"1->2": (3.36 / 2.58 - 1) * 100, "2->3": (3.96 / 3.36 - 1) * 100}
    out["nfe_decrease_per_reflow_pct"] = {"1->2": (110 / 127 - 1) * 100, "2->3": (104 / 110 - 1) * 100}
    out["distill_fid_nonmonotone_in_k"] = [6.18, 4.85, 5.21]
    # 표 2: 도메인 적응. ±를 표준오차로 보고 (논문이 시행 수를 적지 않아 가정) 상대 대비의 z
    t2 = {"OfficeHome": {"ERM": (66.5, 0.3), "IRM": (64.3, 2.2), "ARM": (64.8, 0.3), "Mixup": (68.1, 0.3), "MLDG": (66.8, 0.6), "CORAL": (68.7, 0.3), "Ours": (69.2, 0.5)},
          "DomainNet": {"ERM": (40.9, 0.1), "IRM": (33.9, 2.8), "ARM": (35.5, 0.2), "Mixup": (39.2, 0.1), "MLDG": (41.2, 0.1), "CORAL": (41.5, 0.2), "Ours": (41.4, 0.1)}}
    z = {}
    for ds, rows in t2.items():
        mo, so = rows["Ours"]
        z[ds] = {k: {"diff": mo - m, "z_if_pm_is_se": (mo - m) / math.hypot(so, s)} for k, (m, s) in rows.items() if k != "Ours"}
    out["table2_ours_minus_baseline"] = z
    out["table2_ours_rank"] = {ds: sorted(rows, key=lambda k: -rows[k][0]).index("Ours") + 1 for ds, rows in t2.items()}
    # 부록 산술: 재흐름 데이터 4M쌍, 300k 스텝
    out["reflow_pairs_and_steps"] = {"pairs": 4_000_000, "steps": 300_000, "note": "배치 크기는 논문에 없어 에폭 수는 계산하지 않음"}
    out["thm37_bound_examples"] = {str(K): theorem_37_bound(K, 1.0) for K in (1, 2, 5, 10)}
    out["vp_default_alpha0_beta0"] = vp_alpha_beta(0.0)
    return out


if __name__ == "__main__":
    for key, fn in [("E1_gaussian_closed_form", e1), ("E2_eq4_eq5_symmetry", e2), ("E3_theorems_1d", e3),
                    ("E4_interpolation_curves", e4), ("E5_gaussian_reflow", e5), ("E6_table_arithmetic", e6)]:
        t0 = time.time()
        R[key] = fn()
        print(f"{key}: {time.time() - t0:.1f}s", flush=True)
    R["elapsed_sec"] = time.time() - t_start
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("saved", OUT, f"{R['elapsed_sec']:.1f}s")
