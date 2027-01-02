"""Consistency Models 검산 E1-E8. 결과는 run_checks_results.json(이 스크립트와 같은 폴더)에 저장한다.
학습 없음, 몬테카를로 없음(구적법, 분위수 격자, 결정적 이분법만). 실행: python3 run_checks.py (약 1-2분, 메모리 1 GB 미만)."""
import json
import math
import time
from pathlib import Path

import torch

from minimal_impl import (
    DT, EPS, GMM1D, T, T_MAX, CDFixedPoint, TabFixedPoint, TinyNet, cd_loss, cd_pair_loss, cm_param, cm_time_grid,
    consistency_from_F, ct_mu_code, ct_mu_paper, ct_pair_loss, ct_scales_code, ct_scales_paper, ct_variance_term,
    exact_consistency, expected_over_y_n, gauss_consistency, hard_switch, lipschitz_on_grid, multistep_law,
    normal_quantiles, oracle_F, pf_velocity, quantile_grid, rk4_flow, solver_step, theorem1_step, w2_to_gmm,
)

HERE = Path(__file__).parent
T0 = time.time()
R = {}

TOY_A = GMM1D([0.5, 0.5], [-0.5, 0.5], [0.1, 0.1])
TOY_B = GMM1D([0.6, 0.3, 0.1], [-0.4, 0.3, 0.9], [0.15, 0.05, 0.3])
TOY_G = GMM1D([1.0], [0.3], [0.4])
TOYS = {"A": TOY_A, "B": TOY_B, "G": TOY_G}


def fl(x):
    return float(x)


def slope(ns, vals):
    """마지막 두 점의 log2 기울기(N이 두 배일 때 값이 2^slope 배)."""
    return math.log2(vals[-1] / vals[-2]) / math.log2(ns[-1] / ns[-2])


def noisy_pdf(g, x, sigma):
    v = g.s ** 2 + T(sigma) ** 2
    return (g.w * torch.exp(-0.5 * (T(x)[..., None] - g.m) ** 2 / v) / torch.sqrt(2 * math.pi * v)).sum(-1)


# ---------------------------------------------------------------------------
# E1. 정확한 일관성 함수, 보조정리 1
# ---------------------------------------------------------------------------
def e1():
    out = {}
    # 보조정리 1: 점수 = -E[(x_t - x)/t^2 | x_t]를 x에 대한 조밀한 격자 적분으로(닫힌 식 D와 독립) 확인
    lem = {}
    for nm in ("A", "B"):
        g = TOYS[nm]
        xs = torch.linspace(-6.0, 7.0, 400001, dtype=DT)
        pd = (g.w * torch.exp(-0.5 * ((xs[:, None] - g.m) / g.s) ** 2) / (g.s * math.sqrt(2 * math.pi))).sum(-1)
        worst = 0.0
        for t in (0.05, 0.3, 1.0, 5.0):
            for xt in (-1.2, -0.3, 0.0, 0.4, 1.1):
                lik = torch.exp(-0.5 * ((xt - xs) / t) ** 2)
                num = torch.trapezoid(pd * lik * (xt - xs) / t ** 2, xs)
                den = torch.trapezoid(pd * lik, xs)
                score_int = -num / den
                worst = max(worst, abs(fl(score_int - g.score(T(xt), t))) / max(1.0, abs(fl(g.score(T(xt), t)))))
        lem[nm] = worst
    out["lemma1_max_rel_err"] = lem

    # 가우시안: 분위수 사상 대 닫힌 식, 경계 조건, 단조 사상의 유일성 근거로 RK4와 대조
    gauss_err = 0.0
    for t in (0.01, 0.5, 5.0, 80.0):
        sd = math.sqrt(0.16 + t ** 2)
        xs = 0.3 + sd * normal_quantiles(65)[3:-3]
        gauss_err = max(gauss_err, fl((exact_consistency(TOY_G, xs, t) - gauss_consistency(xs, t, 0.3, 0.4)).abs().max()))
    out["quantile_map_vs_gaussian_closed_form_max_err"] = gauss_err

    rk = {}
    for nm in ("A", "B"):
        g = TOYS[nm]
        rows = {}
        for t in (80.0, 5.0, 0.5):
            x = g.noisy_quantile(quantile_grid(17), t)
            ref = rk4_flow(g, x, t, EPS, 3000)
            rows[str(t)] = fl((ref - exact_consistency(g, x, t)).abs().max())
        rk[nm] = rows
    out["rk4_vs_quantile_map_max_err"] = rk

    sg = {}
    for nm in ("A", "B"):
        g = TOYS[nm]
        x = g.noisy_quantile(quantile_grid(17), 5.0)
        xm = rk4_flow(g, x, 5.0, 0.5, 1500)
        sg[nm] = fl((exact_consistency(g, x, 5.0) - exact_consistency(g, xm, 0.5)).abs().max())
    out["self_consistency_t5_to_t0.5_max_err"] = sg

    bd = {}
    for nm in ("A", "B", "G"):
        g = TOYS[nm]
        x = g.noisy_quantile(quantile_grid(257), EPS)
        bd[nm] = fl((exact_consistency(g, x, EPS) - x).abs().max())
    out["boundary_condition_max_err"] = bd

    # f*의 도함수 = p_t(x) / p_eps(f*(x)) (변수 변환). 중심 차분으로 검증하고, 다봉 데이터에서 립시츠 상수 L*(p_t의 중심 99.8 % 질량 위의 최댓값)를 잰다.
    lip = {}
    for nm in ("A", "B", "G"):
        g = TOYS[nm]
        rows = {}
        for t in (0.05, 0.3, 1.0, 10.0, 80.0):
            q = g.noisy_quantile(T([0.001, 0.999]), t)
            xs = torch.linspace(float(q[0]), float(q[1]), 200001, dtype=DT)   # x에 대해 균등한 격자(갭을 해상)
            fx = exact_consistency(g, xs, t)
            dfx = noisy_pdf(g, xs, t) / noisy_pdf(g, fx, EPS)
            idx = torch.arange(0, 200001, 20000)
            xi, di = xs[idx], dfx[idx]
            h = torch.clamp(1e-3 / di, max=1e-5 * float(xs.abs().max()))
            fd = (exact_consistency(g, xi + h, t) - exact_consistency(g, xi - h, t)) / (2 * h)
            rows[str(t)] = {"L_star_central_99.8pct": fl(dfx.max()), "formula_vs_central_difference_max_rel_err": fl(((fd - di).abs() / di.abs()).max())}
        lip[nm] = rows
    out["lipschitz_of_exact_consistency"] = lip
    return out


# ---------------------------------------------------------------------------
# E2. 매개화: 경계 조건, 미분 가능성, F 목표의 크기
# ---------------------------------------------------------------------------
def e2():
    out = {}
    net = TinyNet(8, 32, seed=1)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(4, 8, generator=gen, dtype=DT)
    bd = {}
    for v in ("paper", "full_shift", "edm"):
        p = cm_param(v, 0.5)
        bd[v] = fl((consistency_from_F(p, net, x, T(EPS)) - x).abs().max())
    out["boundary_violation_random_net_dim8_batch4"] = bd

    # 식 4(경계에서 스위치)는 t -> eps에서 불연속, 식 5는 연속
    p = cm_param("paper", 0.5)
    d = 1e-6
    sw = hard_switch(net, x, T(EPS + d))
    out["eq4_jump_at_eps_plus_1e-6"] = fl((sw - x).abs().max())
    out["eq5_gap_at_eps_plus_1e-6"] = fl((consistency_from_F(p, net, x, T(EPS + d)) - x).abs().max())

    # 식 5의 t-도함수: d f / d t (eps) = c_out'(eps) F(c_in x, eps) (c_skip'(eps) = 0). 자동미분으로 확인
    t = T(EPS).clone().requires_grad_(True)
    y = consistency_from_F(p, net, x, t)
    (dft,) = torch.autograd.grad(y.sum(), t)
    c_out_prime = 0.5 / math.sqrt(0.25 + EPS ** 2)  # d/dt [sd (t - eps) / sqrt(sd^2 + t^2)] at t = eps
    manual = (c_out_prime * net(p.c_in(T(EPS)) * x, T(EPS))).sum()
    out["d_f_d_t_at_eps_autograd_vs_c_out_prime_times_F"] = {"autograd": fl(dft), "manual": fl(manual)}

    # 정확한 f*의 경계 도함수: d f* / d t (x, eps) = -v(x, eps)  (f*(x(t), t) 일정, d f*/d x (eps) = 1)
    g = TOY_G
    tt = T(EPS).clone().requires_grad_(True)
    xg = T([0.0, 0.3, 0.7])
    fg = gauss_consistency(xg, tt, 0.3, 0.4)
    (dtf,) = torch.autograd.grad(fg.sum(), tt)
    out["exact_boundary_time_derivative_gaussian"] = {"autograd": fl(dtf), "minus_velocity": fl(-pf_velocity(g, xg, EPS).sum())}

    # c_out의 인쇄된 분모(논문 부록 C)와 (t - eps) 분모의 차이
    ts = torch.exp(torch.linspace(math.log(EPS * 1.0001), math.log(80.0), 2000, dtype=DT))
    a, b = cm_param("paper", 0.5).c_out(ts), cm_param("full_shift", 0.5).c_out(ts)
    out["c_out_paper_vs_full_shift_max_rel_diff"] = fl(((a - b).abs() / b.abs()).max())

    # F 목표의 2차 모멘트 E[F*^2]와 입력의 2차 모멘트 E[(c_in x_t)^2] (x_t ~ p_t). EDM의 잡음 제거기 목표는 1이다.
    mom = {}
    for nm in ("A", "B", "G"):
        g = TOYS[nm]
        sd = math.sqrt(fl(g.second_moment()))
        rows = {}
        for v in ("paper", "edm"):
            p = cm_param(v, sd)
            vals = {}
            for t in (0.003, 0.01, 0.1, 0.5, 2.0, 10.0, 80.0):
                tt = T(t)
                m_in = expected_over_y_n(lambda y, n: (p.c_in(tt) * (y + n)) ** 2, g, tt, 32)
                m_F = expected_over_y_n(lambda y, n: oracle_F(p, g, y + n, tt) ** 2, g, tt, 32)
                vals[str(t)] = {"input_2nd_moment": fl(m_in), "target_F_2nd_moment": fl(m_F)}
            rows[v] = vals
        mom[nm] = {"sigma_data_rms": sd, **rows}
    out["moments"] = mom
    return out


# ---------------------------------------------------------------------------
# E3. 증류 손실, 정리 1
# ---------------------------------------------------------------------------
def e3():
    out = {}
    ns = [10, 20, 40, 80, 160]
    lf = {}
    for nm in ("A", "G"):
        g = TOYS[nm]
        fs = lambda x, t, g=g: exact_consistency(g, x, t)
        rows = {}
        for order in (1, 2):
            vals = [fl(cd_loss(fs, g, cm_time_grid(N), order, n_nodes=24)) for N in ns]
            rows[f"order{order}"] = {"N": ns, "loss": vals, "log2_slope_last_doubling": slope(ns, vals)}
        lf[nm] = rows
    out["cd_loss_at_exact_f_l2"] = lf

    # 고정점: L_CD = 0, 오차는 N에 대해 오일러 1차, 헌 2차
    fp0 = {}
    A = TOY_A
    for order in (1, 2):
        for N in (8, 16):
            ts = cm_time_grid(N)
            fp0[f"order{order}_N{N}"] = fl(cd_loss(CDFixedPoint(A, ts, order), A, ts, order, n_nodes=24))
    out["cd_loss_at_fixed_point"] = fp0

    ns2 = [8, 16, 32, 64, 128]
    errs = {}
    for nm in ("G", "A", "B"):
        g = TOYS[nm]
        rows = {}
        for order in (1, 2):
            sup, rms = [], []
            for N in ns2:
                ts = cm_time_grid(N)
                xT = g.noisy_quantile(quantile_grid(513), ts[-1])
                e = CDFixedPoint(g, ts, order)(xT, ts[-1]) - exact_consistency(g, xT, ts[-1])
                sup.append(fl(e.abs().max()))
                rms.append(fl(torch.sqrt((e ** 2).mean())))
            rows[f"order{order}"] = {"N": ns2, "sup_err": sup, "rms_err": rms,
                                     "log2_slope_sup_last_doubling": slope(ns2, sup), "log2_slope_rms_last_doubling": slope(ns2, rms)}
        errs[nm] = rows
    out["theorem1_fixed_point_error_vs_N"] = errs

    # 정리 1 증명의 걸음: e_{n+1} <= e_n + L |x_hat - x|
    rec = {}
    for nm, order, N in (("A", 2, 12), ("A", 1, 12), ("B", 2, 12)):
        g = TOYS[nm]
        ts = cm_time_grid(N)
        fp = CDFixedPoint(g, ts, order)
        worst_slack, worst_id = -1e9, 0.0
        for n in range(1, N):
            t_hi, t_lo = ts[n], ts[n - 1]
            x_hi = g.noisy_quantile(quantile_grid(129), t_hi)
            x_lo, x_hat, e_hi, e_lo = theorem1_step(g, fp, t_hi, t_lo, x_hi, order)
            lo = fl(torch.minimum(x_lo, x_hat).min()) - 1e-3
            hi = fl(torch.maximum(x_lo, x_hat).max()) + 1e-3
            L = lipschitz_on_grid(lambda z: fp.at_index(z, n - 1), lo, hi)
            bound = e_lo.abs() + L * (x_hat - x_lo).abs()
            worst_slack = max(worst_slack, fl((e_hi.abs() - bound).max()))
            ident = (e_hi - (fp.at_index(x_hat, n - 1) - exact_consistency(g, x_lo, t_lo) ))
            worst_id = max(worst_id, fl(ident.abs().max()))
        rec[f"{nm}_order{order}_N{N}"] = {"max(|e_{n+1}| - (|e_n| + L|x_hat - x|))": worst_slack, "identity_residual": worst_id}
    out["theorem1_recursion"] = rec

    # CD 고정점의 한 번 평가 = 격자 위 교사 표집기의 출력 (알고리즘 1 스타일의 독립 전사)
    ts = cm_time_grid(9)
    x = 80.0 * normal_quantiles(33)
    for order in (1, 2):
        y = x.clone()
        for k in range(len(ts) - 1, 0, -1):
            t, tn = ts[k], ts[k - 1]
            d = (y - TOY_A.denoise(y, t)) / t
            yn = y + (tn - t) * d
            if order == 2:
                d2 = (yn - TOY_A.denoise(yn, tn)) / tn
                yn = y + (tn - t) * (0.5 * d + 0.5 * d2)
            y = yn
        out[f"one_eval_equals_teacher_rollout_order{order}_max_diff"] = fl((CDFixedPoint(TOY_A, ts, order)(x, ts[-1]) - y).abs().max())
    return out


# ---------------------------------------------------------------------------
# E4. 일관성 학습 손실과 정리 2, CT 고정점
# ---------------------------------------------------------------------------
def model_1d(seed):
    net = TinyNet(1, 16, seed=seed)
    p = cm_param("paper", 0.5)

    def f(x, t):
        sh = x.shape
        return consistency_from_F(p, net, x.reshape(-1, 1), t).reshape(sh)

    def fdx(x, t):
        xx = x.reshape(-1).clone().requires_grad_(True)
        (d,) = torch.autograd.grad(f(xx, t).sum(), xx)
        return d.reshape(x.shape)
    return f, fdx


def e4():
    out = {}
    # (a) L_CT - L_CD(오일러, 정확한 점수)의 2차 계수 = E[(df/dx)^2 Var(z | x_t)]
    f, fdx = model_1d(3)
    rows = {}
    for nm in ("A", "G"):
        g = TOYS[nm]
        for t in (0.3, 1.0, 5.0):
            pred = fl(ct_variance_term(fdx, g, t))
            vals = {}
            for h in (1e-1, 1e-2, 1e-3):
                tl = t * (1 - h)
                dt = t - tl
                lct = fl(ct_pair_loss(f, g, T(t), T(tl)))
                lcd = fl(cd_pair_loss(f, g, T(t), T(tl), 1))
                vals[str(h)] = {"L_CT": lct, "L_CD": lcd, "(L_CT-L_CD)/dt^2": (lct - lcd) / dt ** 2, "ratio_to_prediction": (lct - lcd) / dt ** 2 / pred}
            rows[f"{nm}_t{t}"] = {"predicted_E[(f_x)^2 Var(z|x_t)]": pred, **vals}
    out["variance_term_second_order"] = rows

    # (a2) 정리 2를 비자명한 경우(theta^- != theta)에서: 두 손실은 O(1)이고 차이는 O(dt^2)
    fm, _ = model_1d(4)
    rows2 = {}
    for nm in ("A", "G"):
        g = TOYS[nm]
        for t in (0.5, 2.0):
            vals = {}
            for h in (0.1, 0.05, 0.025, 0.0125):
                tl = t * (1 - h)
                dt = t - tl
                lct = fl(ct_pair_loss(f, g, T(t), T(tl), n_nodes=64, f_target=fm))
                lcd = fl(cd_pair_loss(f, g, T(t), T(tl), 1, n_nodes=64, f_target=fm))
                vals[str(h)] = {"L_CT": lct, "L_CD": lcd, "(L_CT-L_CD)/dt": (lct - lcd) / dt, "(L_CT-L_CD)/dt^2": (lct - lcd) / dt ** 2}
            rows2[f"{nm}_t{t}"] = vals
    out["theorem2_with_target_network_different_from_online"] = rows2

    # (b) 정확한 f*에서 한 쌍의 손실의 h 의존성: CT는 l2에서 h^2, l1에서 h. CD는 오일러 h^4 (l1은 h^2), 헌 h^6 (l1은 h^3) (가우시안 데이터, t = 1)
    g = TOY_G
    fs = lambda x, t: exact_consistency(g, x, t)
    hs = [0.2, 0.1, 0.05, 0.025, 0.0125]
    t = 1.0
    res = {}
    for label, metric in (("l2", lambda a, b: (a - b) ** 2), ("l1", lambda a, b: (a - b).abs())):
        ct, cd1, cd2 = [], [], []
        for h in hs:
            tl = t * (1 - h)
            ct.append(fl(ct_pair_loss(fs, g, T(t), T(tl), metric, 64)))
            cd1.append(fl(cd_pair_loss(fs, g, T(t), T(tl), 1, metric, 64)))
            cd2.append(fl(cd_pair_loss(fs, g, T(t), T(tl), 2, metric, 64)))
        sl = lambda v: math.log2(v[-1] / v[-2])
        res[label] = {"h": hs, "CT": ct, "CD_euler": cd1, "CD_heun": cd2,
                      "log2_slope_CT": sl(ct), "log2_slope_CD_euler": sl(cd1), "log2_slope_CD_heun": sl(cd2)}
    out["pair_losses_at_exact_f_gaussian_t1"] = res

    # (c) CT 고정점 대 CD 고정점: 한 번 평가의 오차 (p_T의 분위수 격자)
    ns = [4, 8, 16, 32, 64, 128, 256]
    fpres = {}
    for nm in ("A", "B", "G"):
        g = TOYS[nm]
        rows = {"N": ns, "cd_euler_rms": [], "cd_heun_rms": [], "ct_rms": [], "ct_minus_cd_euler_rms": []}
        for N in ns:
            ts = cm_time_grid(N)
            xT = g.noisy_quantile(quantile_grid(257), ts[-1])
            ref = exact_consistency(g, xT, ts[-1])
            c1 = CDFixedPoint(g, ts, 1)(xT, ts[-1])
            c2 = CDFixedPoint(g, ts, 2)(xT, ts[-1])
            ct = TabFixedPoint(g, ts, "ct", M=6001)(xT, ts[-1])
            rms = lambda e: fl(torch.sqrt((e ** 2).mean()))
            rows["cd_euler_rms"].append(rms(c1 - ref))
            rows["cd_heun_rms"].append(rms(c2 - ref))
            rows["ct_rms"].append(rms(ct - ref))
            rows["ct_minus_cd_euler_rms"].append(rms(ct - c1))
        for key in ("cd_euler_rms", "cd_heun_rms", "ct_rms"):
            rows["log2_slope_last_doubling_" + key] = slope(ns, rows[key])
        fpres[nm] = rows
    out["fixed_point_one_step_error"] = fpres

    # (d) 표 보간 검증: TabFixedPoint(cd2)가 롤아웃과 일치
    ts = cm_time_grid(16)
    z = T_MAX * normal_quantiles(65)
    out["tab_interpolation_check_cd2_N16_max_diff"] = fl((TabFixedPoint(TOY_A, ts, "cd2", M=6001)(z, ts[-1]) - CDFixedPoint(TOY_A, ts, 2)(z, ts[-1])).abs().max())
    return out


# ---------------------------------------------------------------------------
# E5. 다단계 표집 (알고리즘 1)
# ---------------------------------------------------------------------------
def greedy_taus(f, g, ts, k_extra, n_atoms=512):
    """알고리즘 1의 시각을 탐욕적으로 고른다(논문은 FID의 삼진 탐색, 여기서는 W2를 격자 위 전수 탐색)."""
    chosen = []
    for _ in range(k_extra):
        best = None
        for i in range(1, len(ts) - 1):
            cand = T(ts[i])
            if any(abs(float(cand) - float(c)) < 1e-12 for c in chosen):
                continue
            taus = sorted(chosen + [cand], key=lambda v: -float(v))
            w = w2_to_gmm(multistep_law(f, taus, n_atoms=n_atoms), g)
            if best is None or w < best[0]:
                best = (w, cand)
        chosen = sorted(chosen + [best[1]], key=lambda v: -float(v))
    return chosen


def e5():
    out = {}
    A = TOY_A
    fstar = lambda x, t: exact_consistency(A, x, t)
    out["exact_f_star_w2_floor"] = {
        "1step": w2_to_gmm(multistep_law(fstar, []), A),
        "2step_tau1.0": w2_to_gmm(multistep_law(fstar, [T(1.0)]), A),
        "3step_5_1_0.2": w2_to_gmm(multistep_law(fstar, [T(5.0), T(1.0), T(0.2)]), A),
    }
    # 평균이 0이 아닌 데이터의 초기 분포 불일치: N(0, T^2) 대 p_T. 정확한 f*로도 남는 오차의 닫힌 식
    m, s = 0.3, 0.4
    fG = lambda x, t: exact_consistency(TOY_G, x, t)
    rT = math.sqrt((s ** 2 + EPS ** 2) / (s ** 2 + T_MAX ** 2))
    pred1 = math.sqrt((m * rT) ** 2 + (rT * T_MAX - math.sqrt(s ** 2 + EPS ** 2)) ** 2)
    tau = 1.0
    r_tau = math.sqrt((s ** 2 + EPS ** 2) / (s ** 2 + tau ** 2))
    mean2 = m * (1 - rT * r_tau)
    sd2 = r_tau * math.sqrt((rT * T_MAX) ** 2 + tau ** 2 - EPS ** 2)
    pred2 = math.sqrt((mean2 - m) ** 2 + (sd2 - math.sqrt(s ** 2 + EPS ** 2)) ** 2)
    out["prior_mismatch_nonzero_mean_gaussian"] = {
        "1step_numeric": w2_to_gmm(multistep_law(fG, []), TOY_G), "1step_closed_form": pred1,
        "2step_tau1_numeric": w2_to_gmm(multistep_law(fG, [T(1.0)]), TOY_G), "2step_tau1_closed_form": pred2,
        "mean_shift_1step_m*rT": m * rT,
    }

    # CD 고정점(불완전한 일관성 모델)의 1, 2, 3단계 표집
    res = {}
    for N in (6, 12, 24):
        ts = cm_time_grid(N)
        for order in (1, 2):
            f = CDFixedPoint(A, ts, order)
            one = w2_to_gmm(multistep_law(f, []), A)
            ch2 = greedy_taus(f, A, ts, 1)
            two = w2_to_gmm(multistep_law(f, ch2), A)
            ch3 = greedy_taus(f, A, ts, 2) if N <= 12 else None
            three = w2_to_gmm(multistep_law(f, ch3), A) if ch3 else None
            res[f"N{N}_order{order}"] = {
                "w2_1step": one, "w2_2step": two, "tau_2step": [fl(c) for c in ch2],
                "w2_3step": three, "taus_3step": [fl(c) for c in ch3] if ch3 else None,
                "teacher_rollout_nfe_per_sample": (N - 1) * order,
            }
    out["cd_fixed_point_multistep"] = res
    return out


# ---------------------------------------------------------------------------
# E6. 연속 시간
# ---------------------------------------------------------------------------
def e6():
    out = {}
    # 정확한 f*에서 g = d f / d t - t s d f / d x = d f / d t + (d f / d x) * v = 0 (가우시안은 torch.func.jvp, 혼합은 중심 차분)
    from torch.func import jvp
    xg = T([-0.4, 0.0, 0.3, 0.9, 2.0])
    worst = 0.0
    for t in (0.01, 0.3, 2.0, 40.0):
        fn = lambda x, tt: gauss_consistency(x, tt, 0.3, 0.4)
        v = pf_velocity(TOY_G, xg * (1 + t), t)
        _, gg = jvp(fn, (xg * (1 + t), T(t)), (v, T(1.0)))
        worst = max(worst, fl(gg.abs().max()))
    out["jvp_residual_gaussian_exact_f"] = worst
    res = {}
    for nm in ("A", "B"):
        g = TOYS[nm]
        w = 0.0
        for t in (0.05, 0.5, 5.0):
            x = g.noisy_quantile(quantile_grid(9), t)
            h = 1e-5
            ft = (exact_consistency(g, x, t + h) - exact_consistency(g, x, t - h)) / (2 * h)
            fx = (exact_consistency(g, x + h, t) - exact_consistency(g, x - h, t)) / (2 * h)
            w = max(w, fl((ft + fx * pf_velocity(g, x, t)).abs().max()))
        res[nm] = w
    out["central_difference_residual_mixture_exact_f"] = res
    # 무작위 모델에서는 g != 0 (논문 식 18의 연속 시간 손실이 0이 아님)
    f, _ = model_1d(5)
    x = T([-0.4, 0.0, 0.3, 0.9])
    t = 0.5
    _, gg = jvp(f, (x, T(t)), (pf_velocity(TOY_A, x, t), T(1.0)))
    out["jvp_residual_random_model_rms"] = fl(torch.sqrt((gg ** 2).mean()))
    return out


# ---------------------------------------------------------------------------
# E7. 산술: 일정, 표, 비용
# ---------------------------------------------------------------------------
TABLE1 = {  # 논문 표 1 (CIFAR-10): (NFE, FID)
    "PD 1": (1, 8.34), "CD 1": (1, 3.55), "PD 2": (2, 5.58), "CD 2": (2, 2.93), "CT 1": (1, 8.70), "CT 2": (2, 5.83),
    "DFNO 1": (1, 4.12), "KD 1": (1, 9.36), "EDM 35": (35, 2.04), "DDIM 50": (50, 4.67), "StyleGAN-XL": (1, 1.85),
}
TABLE2 = {  # 논문 표 2: 데이터셋 -> 행 -> FID
    "ImageNet64": {"PD1": 15.39, "CD1": 6.20, "PD2": 8.95, "CD2": 4.70, "CT1": 13.0, "CT2": 11.1, "EDM79": 2.44, "BigGAN-deep": 4.06},
    "Bedroom": {"PD1": 16.92, "CD1": 7.80, "PD2": 8.47, "CD2": 5.22, "CT1": 16.0, "CT2": 7.85, "EDM79": 3.57, "StyleGAN2": 2.35},
    "Cat": {"PD1": 29.6, "CD1": 11.0, "PD2": 15.5, "CD2": 8.84, "CT1": 20.7, "CT2": 11.7, "EDM79": 6.69, "StyleGAN2": 7.25},
}


def e7():
    out = {}
    sched = {}
    for name, K, s0, s1, mu0 in (("CIFAR-10 CT", 800_000, 2, 150, 0.9), ("ImageNet64 CT", 800_000, 2, 200, 0.95), ("Bedroom CT", 1_000_000, 2, 150, 0.95)):
        rows = {}
        for frac in (0.0, 0.25, 0.5, 1.0):
            k = int(frac * K)
            rows[str(frac)] = {
                "N_paper": ct_scales_paper(k, K, s0, s1), "N_code_points": ct_scales_code(k, K, s0, s1),
                "mu_paper": ct_mu_paper(k, K, s0, s1, mu0), "mu_code": ct_mu_code(k, K, s0, s1, mu0),
            }
        sched[name] = rows
    out["ct_schedules_paper_vs_official_code"] = sched

    t1 = {k: {"nfe": v[0], "fid": v[1]} for k, v in TABLE1.items()}
    rel = {}
    for ds, rows in {"CIFAR-10": {"PD1": 8.34, "CD1": 3.55, "PD2": 5.58, "CD2": 2.93, "CT1": 8.70, "CT2": 5.83}, **TABLE2}.items():
        rel[ds] = {
            "CD_vs_PD_1step_pct": 100 * (rows["CD1"] / rows["PD1"] - 1), "CD_vs_PD_2step_pct": 100 * (rows["CD2"] / rows["PD2"] - 1),
            "CD_2step_vs_1step_pct": 100 * (rows["CD2"] / rows["CD1"] - 1), "CT_2step_vs_1step_pct": 100 * (rows["CT2"] / rows["CT1"] - 1),
            "CT_vs_PD_1step_pct": 100 * (rows["CT1"] / rows["PD1"] - 1), "CT_1step_over_CD_1step": rows["CT1"] / rows["CD1"],
        }
    out["table_relative_changes"] = rel
    out["table1_rows"] = t1
    out["nfe_of_heun_N_steps"] = {"N18": 2 * 18 - 1, "N40": 2 * 40 - 1, "N256": 2 * 256 - 1}
    # 증류 한 걸음의 교사 NFE: 오일러 1, 헌 2 (마지막 스텝 예외 없음: t_n >= eps > 0)
    out["teacher_nfe_per_cd_step"] = {"euler": 1, "heun": 2}
    # 공식 실행 스크립트(launch.sh)와 표 3 (사람이 옮긴 값): 불일치만 기록
    out["launch_sh_vs_table3"] = {
        "CT ImageNet64 lr": {"launch.sh": 1e-4, "table3": 8e-6, "ratio": 1e-4 / 8e-6},
        "CT Bedroom lr": {"launch.sh": 5e-5, "table3": 1e-5, "ratio": 5e-5 / 1e-5},
        "CD Bedroom batch": {"launch.sh": 256, "table3": 2048},
        "CT Bedroom batch": {"launch.sh": 256, "table3": 2048},
        "GPUs (mpiexec -n)": {"launch.sh": 8, "table3": 64},
        "CT CIFAR-10 lr (JAX config cifar10_ve_ct_adaptive.py)": {"config": 2e-4, "table3": 4e-4, "ratio": 2e-4 / 4e-4},
    }
    return out


# ---------------------------------------------------------------------------
for name, fn in (("E1_exact_consistency_function", e1), ("E2_parameterization", e2), ("E3_distillation_theorem1", e3),
                 ("E4_consistency_training_theorem2", e4), ("E5_multistep_sampling", e5), ("E6_continuous_time", e6), ("E7_arithmetic", e7)):
    t = time.time()
    R[name] = fn()
    R[name]["_seconds"] = round(time.time() - t, 1)
    print(f"{name}: {time.time() - t:.1f}s", flush=True)

R["_total_seconds"] = round(time.time() - T0, 1)
(HERE / "run_checks_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
print("saved", HERE / "run_checks_results.json", f"total {time.time() - T0:.1f}s")
