"""Kosson 외 (arXiv:2510.19093) 식 검산. 학습 없음: 닫힌 식, 재귀 산술, 결정적 구적법, 한 스텝 무작위 텐서.

§1 AdamW 평형: 식 (28)-(31), (34), (35) 재귀 대 닫힌 식, 식 (7)/(8) 스케일링의 평형 크기
§2 AdamW 한 스텝: 알고리즘 1 대 torch.optim.AdamW(10스텝), 첫 스텝 상대 갱신 = eta/rho0, 규모 불변 함수의 상대 갱신 ~ 1/kappa
§3 모멘텀과 "갱신 RMS = 1" 가정: 충격 응답 합 = 1, 순간 갱신 RMS = sqrt((1-b1)/(1+b1))
§4 정렬: 식 (2), (4) 항등식, 초기화 시점 가중치 정렬 ~ 1/sqrt(C), 한 스텝 SGD의 갱신 정렬 대 식 (25), (26)
§5 식 (22e), (23g), (24f), (25)를 가우스-에르미트 구적법(결정적)으로 정확히 확인, 식 (26) 근사 오차
§6 식 (11)/(37), (13), (32): 닫힌 식 대 재귀, 그림 5 설정(LLaMA 폭 2048, m = 16)에서 모델 대 그림에서 읽은 s_t
실행: OMP_NUM_THREADS=1 ... python -I analysis/wd_checks.py  (numpy, torch; 수 초-1분, 메모리 < 500 MB)
"""
import itertools
import json
import math
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}


# ---------------------------------------------------------------- §1
def rho2_recurrence(eta_sched, lam, rho0, steps=None):
    """식 (28): rho_{t+1}^2 = a_t^2 rho_t^2 + eta_t^2, a_t = 1 - eta_t lam. 반환: rho^2 배열(길이 T+1)."""
    T = len(eta_sched)
    r2 = np.empty(T + 1)
    r2[0] = rho0 ** 2
    for t in range(T):
        a = 1 - eta_sched[t] * lam
        r2[t + 1] = a * a * r2[t] + eta_sched[t] ** 2
    return r2


def sec1():
    out = {}
    cases = [(4e-3, 0.1), (2.5e-4, 1.6), (6.4e-2, 0.1), (1e-3, 0.01), (1e-2, 1.0)]
    rows = []
    for eta, lam in cases:
        a = 1 - eta * lam
        rho0 = 1 / math.sqrt(2048)
        T = 20000
        r2 = rho2_recurrence(np.full(T, eta), lam, rho0)
        t = np.arange(T + 1)
        closed = rho0 ** 2 * a ** (2 * t) + eta ** 2 * (1 - a ** (2 * t)) / (1 - a ** 2)   # 식 (30)
        rho_inf2_exact = eta ** 2 / (1 - a ** 2)                                         # 식 (31)
        rho_inf2_approx = eta / (2 * lam)
        rel_closed = math.sqrt(2 * eta * lam - (eta * lam) ** 2)                          # 식 (34)
        rel_rec = eta / math.sqrt(r2[-1])
        rows.append({
            "eta": eta, "lambda": lam, "eta_lambda": eta * lam,
            "max_abs_diff_closed_vs_recurrence_rel": float(np.max(np.abs(closed - r2) / closed)),
            "rho_inf_exact": math.sqrt(rho_inf2_exact), "rho_inf_paper_sqrt(eta/2lam)": math.sqrt(rho_inf2_approx),
            "rho_inf_ratio_approx_over_exact": math.sqrt(rho_inf2_approx / rho_inf2_exact),
            "rel_update_eq34_exact": rel_closed, "rel_update_sqrt(2 eta lam)": math.sqrt(2 * eta * lam),
            "rel_update_recurrence_T20000": rel_rec,
            "rho_T20000": math.sqrt(r2[-1]), "rho0": rho0, "rho0_over_rho_inf": rho0 / math.sqrt(rho_inf2_exact),
        })
    out["equilibrium_cases"] = rows

    # 식 (35): lambda = 0
    eta = 4e-3
    T = 20000
    r2 = rho2_recurrence(np.full(T, eta), 0.0, 1 / math.sqrt(2048))
    t = np.arange(T + 1)
    out["eq35_no_wd_max_rel_diff"] = float(np.max(np.abs(r2 - ((1 / 2048) + t * eta ** 2)) / r2))
    out["eq35_rel_update_t_exponent"] = float(np.polyfit(np.log(t[5000:]), np.log(eta / np.sqrt(r2[5000:])), 1)[0])  # -> -0.5

    # 식 (7), (8): 폭 m배일 때 평형 상대 갱신과 평형 RMS의 지수 (m = 1, 2, ..., 16)
    ms = np.array([1, 2, 4, 8, 16.0])
    eta0, lam0 = 4e-3, 0.1
    scal = {}
    for name, f in {
        "standard (eta/m, lam)": lambda m: (eta0 / m, lam0),
        "independent (eta/m, m lam)": lambda m: (eta0 / m, m * lam0),
        "sqrt (eta/sqrt(m), sqrt(m) lam)": lambda m: (eta0 / math.sqrt(m), math.sqrt(m) * lam0),
    }.items():
        rel, rinf = [], []
        for m in ms:
            e, l = f(m)
            rel.append(math.sqrt(2 * e * l - (e * l) ** 2))
            rinf.append(e / math.sqrt(1 - (1 - e * l) ** 2))
        scal[name] = {
            "rel_update_exponent_in_m": float(np.polyfit(np.log(ms), np.log(rel), 1)[0]),
            "rho_inf_exponent_in_m": float(np.polyfit(np.log(ms), np.log(rinf), 1)[0]),
            "rel_update_at_m16_over_m1": rel[-1] / rel[0],
        }
    out["eq7_eq8_scaling"] = scal
    # 식 (6): mu P가 말하는 Adam 상대 갱신 ||dW||/||W|| ~ eta sqrt(C): eta = eta_base/m, C -> mC 이면 m^(-1/2)
    out["eq6_relative_update_exponent_mu_p"] = float(math.log(1 / 16 * math.sqrt(16)) / math.log(16))  # = -0.5
    return out


# ---------------------------------------------------------------- §2
def adamw_alg1(theta, grads, eta, lam, b1=0.9, b2=0.95, eps=1e-8):
    """논문 알고리즘 1(PyTorch 변형): theta <- (1 - eta lam) theta - eta m_hat/(sqrt(v_hat) + eps)."""
    th = theta.clone()
    m = torch.zeros_like(th)
    v = torch.zeros_like(th)
    for t, g in enumerate(grads, 1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh = m / (1 - b1 ** t)
        vh = v / (1 - b2 ** t)
        th = (1 - eta * lam) * th - eta * mh / (vh.sqrt() + eps)
    return th


def sec2():
    out = {}
    torch.manual_seed(0)
    K, C, steps = 16, 64, 10
    th0 = torch.randn(K, C, dtype=torch.float64) / math.sqrt(C)
    grads = [torch.randn(K, C, dtype=torch.float64) for _ in range(steps)]
    eta, lam = 4e-3, 0.1
    mine = adamw_alg1(th0, grads, eta, lam)
    p = torch.nn.Parameter(th0.clone())
    opt = torch.optim.AdamW([p], lr=eta, weight_decay=lam, betas=(0.9, 0.95), eps=1e-8)
    for g in grads:
        p.grad = g.clone()
        opt.step()
    out["alg1_vs_torch_adamw_10_steps_max_abs_diff"] = float((mine - p.detach()).abs().max())
    # 독립 스케일링 (eta/m, m lam)이 eta*lam을 보존하는 것과 첫 스텝 상대 갱신 비 = 1/m
    m_ = 16
    rho0 = th0.norm() / math.sqrt(K * C)
    first = adamw_alg1(th0, grads[:1], eta, 0.0) - th0
    first_s = adamw_alg1(th0, grads[:1], eta / m_, 0.0) - th0
    out["first_step_dW_norm_over_(eta*sqrt(KC))"] = float(first.norm() / (eta * math.sqrt(K * C)))   # 1.0 (부호 갱신)
    out["first_step_rel_update_times_rho0_over_eta"] = float(first.norm() / th0.norm() * rho0 / eta)   # 1.0
    out["first_step_rel_update_ratio_scaled_over_base"] = float(first_s.norm() / first.norm())          # 1/16
    # 규모 불변 함수: f(W) = sum_b ||normalize(W x_b)||-기반 손실. W -> kappa W 에서 갱신 절대 크기는 같고 상대 갱신은 1/kappa
    X = torch.randn(C, 32, dtype=torch.float64)
    tgt = torch.randn(K, 32, dtype=torch.float64)

    def grad_scale_inv(W):
        W = W.clone().requires_grad_(True)
        Y = W @ X
        Yn = Y / Y.pow(2).mean(0, keepdim=True).sqrt()       # 열별 RMS 정규화(출력 규모 불변)
        loss = ((Yn - tgt) ** 2).mean()
        loss.backward()
        return W.grad

    res = {}
    for kappa in (1.0, 2.0, 10.0):
        W = kappa * th0
        g = grad_scale_inv(W)
        d = adamw_alg1(W, [g], eta, 0.0, eps=1e-30) - W
        res[str(kappa)] = {"abs_update_norm": float(d.norm()), "rel_update": float(d.norm() / W.norm()),
                           "grad_norm": float(g.norm())}
    out["scale_invariant_layer"] = res
    return out


# ---------------------------------------------------------------- §3
def sec3():
    out = {}
    b1 = 0.9
    k = np.arange(2000)
    h = (1 - b1) * b1 ** k
    out["momentum_impulse_response_sum"] = float(h.sum())
    out["instant_update_rms_iid_noise_sqrt((1-b1)/(1+b1))"] = math.sqrt((1 - b1) / (1 + b1))
    out["instant_update_rms_from_filter_sum_h2"] = math.sqrt(float((h ** 2).sum()))
    # 편향 보정 포함: 변위 W_T - W_0 = -eta sum_s c_{T,s} g_s, c_{T,s} = 1 - b1^(T-s+1) (v_hat = 1 가정). 분산/T -> eta^2 * 1
    T = 4000
    s = np.arange(1, T + 1)
    c = 1 - b1 ** (T - s + 1)
    out["random_walk_var_per_step_over_eta2_T4000"] = float((c ** 2).sum() / T)
    # 에서 mu 항 유무: 같은 T에서 모멘텀 없는 경우는 정확히 1
    return out


# ---------------------------------------------------------------- §4
def sec4():
    out = {}
    rng = np.random.default_rng(0)
    K, C, B = 32, 256, 48
    W = rng.standard_normal((K, C)); dW = rng.standard_normal((K, C)); X = rng.standard_normal((C, B))
    Y = W @ X
    dY = dW @ X
    # 식 (2): alpha_dW = ||dW X||/(||dW|| ||X||) = sqrt(sum_{k,b} ||dw_k||^2 ||x_b||^2 /(||dW||^2 ||X||^2) cos^2)
    lhs = np.linalg.norm(dY) / (np.linalg.norm(dW) * np.linalg.norm(X))
    cos = (dW @ X) / (np.linalg.norm(dW, axis=1)[:, None] * np.linalg.norm(X, axis=0)[None, :])
    wts = (np.linalg.norm(dW, axis=1)[:, None] ** 2 * np.linalg.norm(X, axis=0)[None, :] ** 2) / (np.linalg.norm(dW) ** 2 * np.linalg.norm(X) ** 2)
    rhs = math.sqrt((wts * cos ** 2).sum())
    out["eq2_identity_abs_diff"] = float(abs(lhs - rhs))
    aW = np.linalg.norm(Y) / (np.linalg.norm(W) * np.linalg.norm(X))
    out["eq4_identity_abs_diff"] = float(abs(np.linalg.norm(dY) / np.linalg.norm(Y) - (lhs / aW) * np.linalg.norm(dW) / np.linalg.norm(W)))
    # 식 (5): 초기화 시점 weight alignment ~ 1/sqrt(C) (한 번 뽑은 무작위 텐서, 시드 0)
    wa = {}
    for C_ in (128, 512, 2048):
        W = rng.standard_normal((64, C_)) / math.sqrt(C_)
        X = rng.standard_normal((C_, 256))
        a = np.linalg.norm(W @ X) / (np.linalg.norm(W) * np.linalg.norm(X))
        wa[str(C_)] = {"alpha_W": float(a), "1/sqrt(C)": 1 / math.sqrt(C_), "ratio": float(a * math.sqrt(C_))}
    out["init_weight_alignment"] = wa
    # 한 스텝 SGD, 뉴런 하나(K=1), phi = 0: 측정 alpha_dW 대 식 (25), (26) (시드 3개 평균, 한 스텝)
    cells = []
    for C_ in (256, 2048):
        for B_ in (1, 4, 16, 64, 256, 1024, 4096, 16384):
            if C_ * B_ > 2e7:
                continue
            vals, vals_sign = [], []
            for sd in range(3):
                g = np.random.default_rng(100 + sd)
                X = g.standard_normal((C_, B_), dtype=np.float32)
                yp = g.choice([-1.0, 1.0], size=B_).astype(np.float32)
                dw = -(X @ yp) / B_
                a = np.linalg.norm(dw @ X) / (np.linalg.norm(dw) * np.linalg.norm(X))
                vals.append(float(a))
                ds = -np.sign(dw)                               # Adam 첫 스텝(편향 보정 후 m/sqrt(v) = sign(g))
                vals_sign.append(float(np.linalg.norm(ds @ X) / (np.linalg.norm(ds) * np.linalg.norm(X))))
            cells.append({"C": C_, "B": B_, "adam_first_step_sign_update_alignment_mean": float(np.mean(vals_sign)),
                          "measured_mean": float(np.mean(vals)), "measured_min": min(vals), "measured_max": max(vals),
                          "eq25": alpha_eq25(C_, B_, 0.0), "eq26": alpha_eq26(C_, B_, 0.0)})
    out["one_step_sgd_alignment_phi0"] = cells
    return out


def alpha_eq25(C, B, phi):
    """식 (25): E[alpha_dW] ~ sqrt(num / ((1 + B phi)(1 + phi) C B)), num은 C로 나눈 분자."""
    num = (C + 2) + (B - 1) + (1 + B) ** 2 * phi + phi * (B - 1) + B ** 2 * phi ** 2 * (C + 2) + 2 * B * phi * C
    return math.sqrt(num / ((1 + B * phi) * (1 + phi) * C * B))


def alpha_eq26(C, B, phi):
    return math.sqrt(1 / C + 1 / B + phi / (1 + phi))


# ---------------------------------------------------------------- §5
def gh_expect(C, B, phi, nodes=4):
    """x~_b (B x C), s (C) ~ N(0, I), y'_b = +-1 에 대한 E||X||^2, E||dw||^2 (eta=1), E||dw^T X||^2를 가우스-에르미트로 계산(결정적).
    피적분 차수 <= 4, 4절점이면 차수 7까지 정확."""
    z, wz = np.polynomial.hermite_e.hermegauss(nodes)
    wz = wz / wz.sum()
    dim = B * C + C
    sg = list(itertools.product([-1.0, 1.0], repeat=B))
    tot = {"X2": 0.0, "dw2": 0.0, "dwX2": 0.0}
    chunk_axes = list(itertools.product(range(nodes), repeat=dim))
    idx = np.array(chunk_axes)                        # (nodes^dim, dim)
    pts = z[idx]
    w = np.prod(wz[idx], axis=1)
    xt = pts[:, : B * C].reshape(-1, B, C)
    s = pts[:, B * C:]
    for y in sg:
        y = np.array(y)
        x = (xt + math.sqrt(phi) * s[:, None, :] * y[None, :, None]) / math.sqrt(1 + phi)  # 식 (17): x_b = (x~_b + sqrt(phi) s / y'_b)/sqrt(1+phi), 1/y' = y'
        g = (y[None, :, None] * x).mean(axis=1)           # 식 (15): g = (1/B) sum y'_b x_b
        dw = -g
        py = 0.5 ** B
        tot["X2"] += py * (w * (x ** 2).sum(axis=(1, 2))).sum()
        tot["dw2"] += py * (w * (dw ** 2).sum(axis=1)).sum()
        tot["dwX2"] += py * (w * ((x * dw[:, None, :]).sum(axis=2) ** 2).sum(axis=1)).sum()
    return tot


def sec5():
    out = {}
    rows = []
    for C, B in ((2, 1), (3, 1), (2, 2), (2, 3)):
        for phi in (0.0, 0.5, 2.0):
            t = gh_expect(C, B, phi)
            f_X2 = B * C                                                       # 식 (22e)
            f_dw2 = C * (1 + B * phi) / (B * (1 + phi))                        # 식 (23g), eta = 1
            num24f = (C * (C + 2) + (B - 1) * C + (1 + B) ** 2 * phi * C + phi * (B - 1) * C + B ** 2 * phi ** 2 * C * (C + 2) + 2 * B * phi * C ** 2) / ((1 + phi) ** 2 * B)
            num24f_literal = (C * (C + 2) + (B - 1) * C + (1 + B) ** 2 * phi * C + phi * (B - 1) * C + B ** 2 * phi ** 2 * C * (C + 2) + 2 * B * phi * C) / ((1 + phi) ** 2 * B)
            a2_quad = t["dwX2"] / (t["dw2"] * t["X2"])
            rows.append({
                "C": C, "B": B, "phi": phi,
                "E||X||^2 quadrature": t["X2"], "eq22e": f_X2,
                "E||dw||^2 quadrature": t["dw2"], "eq23g": f_dw2,
                "E||dw^T X||^2 quadrature": t["dwX2"], "eq24f_with_2*B*phi*C^2": num24f, "eq24f_literal_2*B*phi*C": num24f_literal,
                "alpha_sq quadrature (ratio of expectations, eq21)": a2_quad, "eq25_sq": alpha_eq25(C, B, phi) ** 2,
            })
    out["quadrature_cells"] = rows
    out["quadrature_max_rel_err_22e_23g_24f(C^2)_25"] = max(
        max(abs(r["E||X||^2 quadrature"] / r["eq22e"] - 1), abs(r["E||dw||^2 quadrature"] / r["eq23g"] - 1),
            abs(r["E||dw^T X||^2 quadrature"] / r["eq24f_with_2*B*phi*C^2"] - 1),
            abs(r["alpha_sq quadrature (ratio of expectations, eq21)"] / r["eq25_sq"] - 1)) for r in rows)
    out["eq24f_literal_misses_in_cells_with_phi>0_and_B>=1"] = [
        {"C": r["C"], "B": r["B"], "phi": r["phi"], "rel_err": r["E||dw^T X||^2 quadrature"] / r["eq24f_literal_2*B*phi*C"] - 1}
        for r in rows if r["phi"] > 0][:4]
    # 식 (26) 근사의 식 (25) 대비 오차 (격자)
    errs = []
    worst = None
    for C in (2 ** k for k in range(4, 15)):
        for B in (2 ** k for k in range(0, 21)):
            for phi in (0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0):
                e25, e26 = alpha_eq25(C, B, phi), alpha_eq26(C, B, phi)
                r = e26 / e25
                errs.append(r)
                if worst is None or abs(r - 1) > abs(worst[0] - 1):
                    worst = (r, C, B, phi)
    errs = np.array(errs)
    out["eq26_over_eq25"] = {"min": float(errs.min()), "max": float(errs.max()), "median": float(np.median(errs)),
                             "worst": {"ratio": worst[0], "C": worst[1], "B": worst[2], "phi": worst[3]}, "n_cells": int(len(errs))}
    # 극한: phi = 0 이면 alpha^2 = 1/B + 1/C + 1/(BC)
    out["phi0_closed_form_max_rel_diff"] = max(abs(alpha_eq25(C, B, 0.0) ** 2 / (1 / B + 1 / C + 1 / (B * C)) - 1)
                                               for C in (16, 256, 4096) for B in (1, 16, 4096, 2 ** 20))
    # 임계 배치 크기: 큰 B에서 alpha^2 -> phi/(1+phi) + 1/C 근처 (B >> 1/phi)
    out["large_B_limit"] = {str(phi): {"alpha_eq25_B=2^20": alpha_eq25(256, 2 ** 20, phi), "sqrt(phi/(1+phi))": math.sqrt(phi / (1 + phi))} for phi in (0.01, 0.1, 1.0)}
    return out


# ---------------------------------------------------------------- §6
def s_ratio_const(m, rho0_over_rinf, a2t):
    """식 (37d)."""
    q = rho0_over_rinf ** 2
    return np.sqrt((1 + (q - 1) * a2t) / (1 + (m * m * q - 1) * a2t))


def sec6():
    out = {}
    # (a) 일정 학습률: 식 (37d) 대 직접 재귀(식 28을 두 설정에 각각)
    rows = []
    for m, q in ((16, 0.156), (16, 1.0), (4, 2.5), (16, 5.0)):
        eta, lam = 4e-3, 0.1
        a = 1 - eta * lam
        rinf = eta / math.sqrt(1 - a * a)
        rho0 = q * rinf   # q = rho0/rho_inf
        T = 8000
        r_b = rho2_recurrence(np.full(T, eta), lam, rho0)
        r_o = rho2_recurrence(np.full(T, eta / m), m * lam, rho0)
        t = np.arange(T + 1)
        s_rec = (eta / m / np.sqrt(r_o)) / (eta / np.sqrt(r_b))
        s_cf = s_ratio_const(m, q, a ** (2 * t))
        rows.append({"m": m, "rho0_over_rho_inf": q, "max_abs_diff_eq37d_vs_recurrence": float(np.max(np.abs(s_rec - s_cf))),
                     "s_0": float(s_rec[0]), "1/m": 1 / m, "s_T8000": float(s_rec[-1])})
    out["eq37d_vs_recurrence"] = rows
    # 식 (11) 특수형 (rho0 = rho_inf): 1/sqrt(1 + (m^2 - 1) a^(2t))
    m, eta, lam = 16, 4e-3, 0.1
    a = 1 - eta * lam
    t = np.arange(0, 8000)
    out["eq11_special_max_abs_diff"] = float(np.max(np.abs(s_ratio_const(m, 1.0, a ** (2 * t)) - 1 / np.sqrt(1 + (m * m - 1) * a ** (2 * t)))))

    # (b) 식 (32) T_EQ: 재귀로 구한 도달 시간 대 식 (32) 두 해석 (RMS가 인자 sqrt2 안 / rho^2가 인자 sqrt2 안)
    teq = []
    for eta, lam in ((4e-3, 0.1), (2.5e-4, 1.6)):
        a = 1 - eta * lam
        rinf = eta / math.sqrt(1 - a * a)
        for q in (0.1, 0.4, 3.0, 5.0):
            rho0 = q * rinf
            T = 60000
            r2 = rho2_recurrence(np.full(T, eta), lam, rho0)
            ratio = np.sqrt(r2) / rinf
            ok_rms = (ratio >= 1 / math.sqrt(2)) & (ratio <= math.sqrt(2))            # RMS가 평형의 1/sqrt2 .. sqrt2배 안
            ok_sq = (ratio ** 2 >= 1 / math.sqrt(2)) & (ratio ** 2 <= math.sqrt(2))    # rho^2가 인자 sqrt2 안 (식 32의 로그 인자와 일치)
            first = lambda ok: int(np.argmax(ok)) if ok.any() else None
            # 식 (32) 그대로(문서 서술의 임계값 rho0 < rinf/sqrt2, > sqrt2 rinf; 로그 인자 1-1/sqrt2, sqrt2-1)
            if q < 1 / math.sqrt(2):
                f32 = 1 / (2 * eta * lam) * math.log((1 - q * q) / (1 - 1 / math.sqrt(2)))
            elif q > math.sqrt(2):
                f32 = 1 / (2 * eta * lam) * math.log((q * q - 1) / (math.sqrt(2) - 1))
            else:
                f32 = 0.0
            # RMS 해석으로 고친 식: ln(2(1 - q^2)) (q^2 < 1/2), ln(q^2 - 1) (q^2 > 2)
            if q * q < 0.5:
                fix = 1 / (2 * eta * lam) * math.log(2 * (1 - q * q))
            elif q * q > 2:
                fix = 1 / (2 * eta * lam) * math.log(q * q - 1)
            else:
                fix = 0.0
            teq.append({"eta": eta, "lam": lam, "rho0/rho_inf": q, "first_step_rms_within_sqrt2": first(ok_rms),
                        "first_step_rho2_within_sqrt2": first(ok_sq), "eq32_as_printed": f32, "eq32_rms_interpretation": fix,
                        "printed_threshold_case_applies_to_q": ("<1/sqrt2" if q < 1 / math.sqrt(2) else ">sqrt2" if q > math.sqrt(2) else "middle")})
    out["eq32_teq"] = teq

    # (c) 그림 5 설정: LLaMA, 폭 2048(C = 2048), eta = 4e-3, lambda = 0.1, 10% 선형 warmup(2000스텝) 후 선형 감쇠, m = 16
    T = 20000
    tt = np.arange(T)
    warm = 2000
    sched = np.where(tt < warm, tt / warm, (T - tt) / (T - warm))   # 0..1
    eta, lam, m = 4e-3, 0.1, 16
    rho0 = 1 / math.sqrt(2048)
    etab = eta * sched
    etao = eta / m * sched
    rb = rho2_recurrence(etab, lam, rho0)
    ro = rho2_recurrence(etao, m * lam, rho0)
    relb = etab / np.sqrt(rb[:-1])
    relo = etao / np.sqrt(ro[:-1])
    s_model = np.where(relb > 0, relo / np.where(relb > 0, relb, 1), np.nan)
    # 식 (13) decay-away: s_hat_t = (1 + (m^2 - 1) prod_{tau<t} (1 - eta_tau lam)^2)^(-1/2) (기본 설정의 eta_tau 사용)
    logprod = np.concatenate([[0.0], np.cumsum(2 * np.log(1 - etab * lam))])[:-1]
    s13 = 1 / np.sqrt(1 + (m * m - 1) * np.exp(logprod))
    # 그림에서 읽은 s_t
    fig = json.load(open(os.path.join(HERE, "fig_reads.json")))["fig5"]
    st = np.array(fig["s_t"])
    st = st[st[:, 0] > 50]

    def first_cross(x, y, level):
        i = np.argmax(y >= level)
        return float(x[i])

    levels = (0.125, 0.25, 0.5, 0.75, 0.9)
    obs = {str(l): first_cross(st[:, 0], st[:, 1], l) for l in levels}
    mod = {str(l): first_cross(tt[warm // 10:], s_model[warm // 10:], l) for l in levels}
    mod13 = {str(l): first_cross(tt[warm // 10:], s13[warm // 10:], l) for l in levels}
    sm_at = lambda step: float(s_model[step])
    out["fig5_setup"] = {
        "rho0": rho0, "rho_inf_base_at_peak_lr": math.sqrt(eta / (2 * lam)), "rho_inf_scaled_at_peak_lr": math.sqrt(eta / m / (2 * m * lam)),
        "rho0_over_rho_inf_base": rho0 / math.sqrt(eta / (2 * lam)), "rho0_over_rho_inf_scaled": rho0 / math.sqrt(eta / m / (2 * m * lam)),
        "s_model_at_step_10": sm_at(10), "s_model_at_step_100": sm_at(100), "s_model_at_step_1000": sm_at(1000), "s_model_at_step_2000": sm_at(2000),
        "s_model_at_step_5000": sm_at(5000), "s_model_at_step_10000": sm_at(10000),
        "observed_first_step_reaching_level": obs, "model_eq28_first_step_reaching_level": mod, "eq13_first_step_reaching_level": mod13,
        "observed_s_at_start": float(st[0, 1]), "observed_s_t_step_range": [float(st[0, 0]), float(st[-1, 0])],
        "model_peak_relative_update_base": float(relb.max()), "model_peak_relative_update_scaled": float(relo.max()),
        "model_step_of_base_peak": int(relb.argmax()), "observed_peak_relative_update_base": 0.01194, "observed_step_of_base_peak": 1060,
        "observed_peak_relative_update_scaled": 0.005447, "observed_step_of_scaled_peak": 6182,
        "model_relative_update_scaled_at_step_6000": float(relo[6000]), "model_relative_update_base_at_step_6000": float(relb[6000]),
    }
    # 절대 크기: 그림 5 왼쪽 패널에서 읽은 상대 갱신 대 모델 (모델은 "총 기여", 측정은 스텝당 갱신)
    ob = np.array(fig["rel_update_base"]); oo = np.array(fig["rel_update_indep_scaled"])
    rms_iid = math.sqrt((1 - 0.9) / (1 + 0.9))
    cmp_rows = []
    for step in (1000, 2000, 5000, 10000, 15000):
        vb = float(np.interp(step, ob[:, 0], ob[:, 1])); vo = float(np.interp(step, oo[:, 0], oo[:, 1]))
        cmp_rows.append({"step": step, "observed_base": vb, "model_base": float(relb[step]), "obs_over_model_base": vb / float(relb[step]),
                         "observed_scaled": vo, "model_scaled": float(relo[step]), "obs_over_model_scaled": vo / float(relo[step]),
                         "observed_s": vo / vb, "model_s": float(s_model[step])})
    out["fig5_abs_level_comparison"] = {"rows": cmp_rows, "iid_noise_instant_rms_sqrt((1-b1)/(1+b1))": rms_iid,
                                        "model_step_of_scaled_peak": int(relo.argmax())}
    # 모델이 말하는 weight RMS 대 시간
    out["fig5_model_rho_over_rho0"] = {"base_step_2000": math.sqrt(rb[2000]) / rho0, "base_step_10000": math.sqrt(rb[10000]) / rho0,
                                      "scaled_step_2000": math.sqrt(ro[2000]) / rho0, "scaled_step_10000": math.sqrt(ro[10000]) / rho0}
    return out


def sec7():
    """폭별 파라미터 수와 토큰/파라미터 (F.3: 블록 20개, 어텐션 4 d^2, MLP 3배 확장 SwiGLU 3 x 3 d^2, 임베딩 제외), 한 번 실행 비용."""
    out = {}
    D = 20000 * 1048576
    rows = []
    for d in (128, 256, 512, 1024, 2048):
        n = 20 * (4 * d * d + 9 * d * d)
        rows.append({"d_emb": d, "non_embedding_params": n, "tokens": D, "tokens_per_param": D / n, "train_flops_6ND": 6 * n * D})
    out["rows"] = rows
    out["width2048_gpu_hours_reported"] = 14 * 8
    out["runs_in_fig1_width2048_if_8_lr_x_3_variants"] = 24
    out["gpu_hours_fig1_width2048_only"] = 24 * 14 * 8
    out["width_2048_params_vs_paper_1B"] = rows[-1]["non_embedding_params"] / 1e9
    return out


def main():
    R["sec1_equilibrium"] = sec1()
    R["sec2_adamw_step"] = sec2()
    R["sec3_momentum"] = sec3()
    R["sec4_alignment"] = sec4()
    R["sec5_quadrature"] = sec5()
    R["sec6_warmup_effect"] = sec6()
    R["sec7_scale_arithmetic"] = sec7()
    json.dump(R, open(os.path.join(HERE, "wd_checks_results.json"), "w"), indent=1, ensure_ascii=False)
    print("saved wd_checks_results.json")


if __name__ == "__main__":
    main()
