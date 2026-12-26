"""Semidiscrete FM (arXiv:2509.25519) 식 검산. 표본 추출(몬테카를로)과 학습은 없고, 닫힌 식·구적·정확한 열거만 쓴다.

S1  명제 3(일반화된 Tweedie 식): 1차원·2차원에서 ε>0은 닫힌 식 밀도(sympy 미분)로, ε=0은 셀 구조로
    논문에 인쇄된 식 (t v - x + (1-t) δ)/(1-t)^2 와 증명이 내놓는 식 (t v - x + δ)/(1-t) 를 비교한다.
S2  ε=0일 때 T1 = ∇φ (φ는 볼록)이므로 임의의 g에서 경로가 교차하지 않는다(단조성, 격자 확인).
    생성 분포는 m(g)이고 TV(m, b) <= (1/2) sqrt(χ²).
S3  χ² 추정량 식 3.5의 불편성(정확한 열거), 보조정리 7(∇F = b - m, χ² = N|∇F|²), 보조정리 8, 식 A.7,
    보조정리 10(헤시안 상한 1/ε)을 유한 상태 잡음에서 정확히 확인한다.
S4  정리 2의 K 하한 산술(상수 LΔ를 1로 둔 규모), 명제 4·5의 곱 전문가 항등식(sympy), 가중 적분의 t→1 거동.
S5  δ_ε 의 ε→0 감쇠율.

실행: cd analysis && python3 -I derivation_check.py   (numpy, scipy, sympy)  -> derivation_results.json
"""
import itertools
import warnings
import json
import math
import os

import numpy as np
import sympy as sp
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}
warnings.filterwarnings("ignore")


def softmax(z, logb=None):
    z = np.asarray(z, float)
    if logb is not None:
        z = z + logb
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------- S1
def lse(a, axis=-1):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


class SDPath:
    """ρ0=N(0,I_d), 데이터 y_j(균등 b), 포텐셜 g, 비용 c=-x·y, 정규화 ε>0 의 결합 π_{ε,g} 에서 만든 선형 보간 경로.
    X_t=(1-t)X0+tX1 의 밀도·속도·δ 를 닫힌 식(합과 softmax)으로 계산한다. 로그합지수로 안정화, 표본 추출 없음."""

    def __init__(self, y, g, eps):
        self.y = np.asarray(y, float); self.g = np.asarray(g, float); self.eps = eps
        self.N, self.d = self.y.shape

    def comps(self, x, t):
        # x: (d,) -> 성분 j 의 (log w_j, x0_j, s_j(x0_j) 로 만든 m(x0_j))
        x0 = (x[None, :] - t * self.y) / (1 - t)                        # (N, d)  각 j 의 X0
        logits = (self.g[None, :] + x0 @ self.y.T) / self.eps           # (N, N)  [j, k]
        logs = logits - lse(logits)[:, None]                            # log s_k(x0_j)
        logphi = -0.5 * (x0**2).sum(1) - 0.5 * self.d * math.log(2 * math.pi)
        logw = logphi + logs[np.arange(self.N), np.arange(self.N)] - self.d * math.log(1 - t)
        m = np.exp(logs) @ self.y                                       # m(x0_j) = E[X1|X0=x0_j]
        return logw, x0, m

    def logrho(self, x, t):
        logw, _, _ = self.comps(np.asarray(x, float), t)
        return float(lse(logw))

    def v_delta(self, x, t):
        logw, x0, m = self.comps(np.asarray(x, float), t)
        p = np.exp(logw - lse(logw))
        v = (p[:, None] * (self.y - x0)).sum(0)
        delta = (p[:, None] * (self.y - m)).sum(0) / self.eps
        return v, delta

    def score(self, x, t, h=1e-4):
        x = np.asarray(x, float); gr = np.zeros(self.d)
        for i in range(self.d):
            e = np.zeros(self.d); e[i] = 1.0
            f = lambda s: self.logrho(x + s * e, t)
            gr[i] = (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)
        return gr


def s1_prop3():
    out = {}
    y1 = np.array([[-1.0], [0.7], [2.0]]); g1 = np.array([0.3, -0.1, 0.0])
    xs = np.linspace(-3.5, 3.5, 29)
    res = []
    for eps in (0.15, 0.3, 1.0, 5.0):
        P = SDPath(y1, g1, eps)
        for t in (0.1, 0.3, 0.5, 0.8):
            rA, rB, rC, dm, sm = [], [], [], [], []
            for x in xs:
                sc = P.score([x], t)[0]; v, dl = P.v_delta([x], t); v, dl = v[0], dl[0]
                A = (t * v - x + dl) / (1 - t)                      # 증명이 내놓는 식
                B = (t * v - x + (1 - t) * dl) / (1 - t) ** 2       # 인쇄된 명제 3
                C = (t * v - x) / (1 - t)                            # 식 4.1 (δ 없음)
                rA.append(abs(sc - A)); rB.append(abs(sc - B)); rC.append(abs(sc - C)); dm.append(abs(dl)); sm.append(abs(sc))
            res.append({"eps": eps, "t": t, "max_score": float(max(sm)), "resid_A_derived": float(max(rA)),
                        "resid_B_printed_max": float(max(rB)), "resid_B_printed_median": float(np.median(rB)),
                        "resid_C_no_delta_max": float(max(rC)), "max_abs_delta": float(max(dm))})
    out["1d_eps_pos"] = res
    out["1d_eps_pos_summary"] = {"n_cells": len(res) * len(xs),
                                  "max_resid_A_derived": max(r["resid_A_derived"] for r in res),
                                  "min_of_median_resid_B_printed": min(r["resid_B_printed_median"] for r in res),
                                  "max_resid_B_printed": max(r["resid_B_printed_max"] for r in res),
                                  "max_resid_C_no_delta": max(r["resid_C_no_delta_max"] for r in res)}
    # ---- 1차원, ε=0 : 셀 구조. v 는 정의 E[X1-X0|Xt]에서 직접(결정적), 점수는 정확한 역함수로 중심 차분
    yv = y1[:, 0]; gv = g1
    cell = lambda x0: int(np.argmax(gv + x0 * yv))
    res0 = []
    for t in (0.1, 0.3, 0.5, 0.8):
        x0g = np.linspace(-4, 4, 80001)
        j = np.array([cell(a) for a in x0g[::100]])           # 셀 구조 확인용 성긴 격자
        xt_s = (1 - t) * x0g[::100] + t * yv[j]
        assert np.all(np.diff(xt_s) > 0), "T_t 가 단조 증가가 아님"
        for x0p, jj in ((-2.5, 0), (-1.0, 0), (0.9, 2), (1.8, 2), (3.0, 2)):
            assert cell(x0p) == jj
            xp = (1 - t) * x0p + t * yv[jj]
            inv = lambda xx: (xx - t * yv[jj]) / (1 - t)
            h = 1e-5
            sc = ((-(inv(xp + h)) ** 2 / 2) - (-(inv(xp - h)) ** 2 / 2)) / (2 * h)
            vv = yv[jj] - x0p
            res0.append({"t": t, "score_fd": float(sc), "A": float((t * vv - xp) / (1 - t)), "B": float((t * vv - xp) / (1 - t) ** 2)})
    out["1d_eps0"] = {"n_points": len(res0),
                      "max_resid_A": max(abs(r["score_fd"] - r["A"]) for r in res0),
                      "max_resid_B": max(abs(r["score_fd"] - r["B"]) for r in res0),
                      "median_resid_B": float(np.median([abs(r["score_fd"] - r["B"]) for r in res0]))}
    # ---- 2차원, ε>0
    y2 = np.array([[1.0, 0.0], [-0.5, 0.87], [-0.5, -0.87]]); g2 = np.array([0.1, -0.2, 0.05])
    P2 = SDPath(y2, g2, 1 / 3); tt = 0.4
    rA, rB = [], []
    for xa, xb in itertools.product(np.linspace(-1.5, 1.5, 7), np.linspace(-1.5, 1.5, 7)):
        x = np.array([xa, xb]); sc = P2.score(x, tt); v, dl = P2.v_delta(x, tt)
        A = (tt * v - x + dl) / (1 - tt); B = (tt * v - x + (1 - tt) * dl) / (1 - tt) ** 2
        rA.append(np.abs(sc - A).max()); rB.append(np.abs(sc - B).max())
    out["2d_eps_pos"] = {"eps": 1 / 3, "t": tt, "n_points": 49, "max_resid_A_derived": float(max(rA)),
                         "median_resid_B_printed": float(np.median(rB)), "max_resid_B_printed": float(max(rB))}
    # ---- ε→∞ (독립 결합) 에서 식 4.1: 1차원 가우시안 X1~N(m,s^2) 닫힌 식
    t, x, m, s = sp.symbols("t x m s", positive=True)
    var_t = (1 - t) ** 2 + t**2 * s**2
    rho_t = sp.exp(-(x - t * m) ** 2 / (2 * var_t))
    score = sp.diff(sp.log(rho_t), x)
    Ex1 = m + t * s**2 * (x - t * m) / var_t   # E[X1|X_t=x]
    vt = (Ex1 - x) / (1 - t)
    out["eq41_independent_gaussian_residual"] = str(sp.simplify(score - (t * vt - x) / (1 - t)))
    return out


# ---------------------------------------------------------------- S2
def s2_monotone():
    out = {}
    rng = np.random.default_rng(0)  # 점 배치만 고정(표본 평균을 쓰지 않음)
    d, N = 2, 6
    y = rng.normal(size=(N, d)); g = rng.normal(size=N) * 0.5
    T = lambda x: y[np.argmax(g[None, :] + x @ y.T, axis=1)]
    gx = np.stack(np.meshgrid(np.linspace(-3, 3, 61), np.linspace(-3, 3, 61)), -1).reshape(-1, 2)
    Tx = T(gx)
    # 단조성 <T(x)-T(x'), x-x'> >= 0 을 격자 쌍(각 점과 그 오른쪽 이웃 10개)에서 확인
    viol = 0; n = 0; minq = 1e9
    for k in range(1, 11):
        dx = gx[k:] - gx[:-k]; dT = Tx[k:] - Tx[:-k]
        q = (dx * dT).sum(1)
        viol += int((q < -1e-12).sum()); n += len(q); minq = min(minq, q.min())
    out["monotone_pairs_checked"] = n
    out["monotone_violations"] = viol
    out["min_inner_product"] = float(minq)
    # 경로 단사성: x -> (1-t)x + tT(x) 가 격자에서 단사(중복 상 없음)
    inj = {}
    for t in (0.2, 0.5, 0.9):
        img = (1 - t) * gx + t * Tx
        key = np.round(img, 9)
        inj[str(t)] = int(len(np.unique(key, axis=0)) == len(key))
    out["injective_on_grid"] = inj
    # TV <= 0.5 sqrt(chi2)
    worst = 0.0
    for _ in range(1000):
        b = rng.dirichlet(np.ones(7) * 2); m = rng.dirichlet(np.ones(7) * 2)
        chi2 = ((m**2) / b).sum() - 1; tv = 0.5 * np.abs(m - b).sum()
        worst = max(worst, tv - 0.5 * math.sqrt(chi2))
    out["tv_minus_half_sqrt_chi2_max"] = float(worst)
    out["tv_bound_table"] = {str(c): 0.5 * math.sqrt(c) for c in (1.0, 0.2, 0.05, 0.03, 0.015, 1e-3)}
    return out


# ---------------------------------------------------------------- S3
def s3_chi2_lemmas():
    out = {}
    rng = np.random.default_rng(1)
    K, N, d = 5, 4, 2
    px = rng.dirichlet(np.ones(K) * 3)            # 유한 상태 잡음 (정확한 열거용)
    xk = rng.normal(size=(K, d))
    y = rng.normal(size=(N, d))
    b = rng.dirichlet(np.ones(N) * 3)
    g = rng.normal(size=N) * 0.7
    cost = -xk @ y.T                               # c(x,y) = -x^T y

    def s_mat(g, eps):
        z = g[None, :] - cost
        if eps > 0:
            return softmax(z / eps, np.log(b)[None, :])
        s = np.zeros_like(z); s[np.arange(K), z.argmax(1)] = 1.0
        return s

    def F(g, eps):
        z = g[None, :] - cost
        if eps > 0:
            f = -eps * np.log((b[None, :] * np.exp((z - z.max(1, keepdims=True)) / eps)).sum(1)) + z.max(1)*(-1) * 0  # 아래에서 수치 안정화
            zmax = z.max(1, keepdims=True)
            f = -eps * (np.log((b[None, :] * np.exp((z - zmax) / eps)).sum(1)) + zmax[:, 0] / eps)
        else:
            f = -z.max(1)
        return float(b @ g + (px * f).sum())

    res = {}
    for eps in (0.0, 0.3):
        s = s_mat(g, eps)
        m = px @ s
        chi2 = float((m**2 / b).sum() - 1)
        # 식 3.5 추정량의 정확한 기댓값: B=3 개 i.i.d. 를 전부 열거
        B = 3
        Eest = 0.0
        for idx in itertools.product(range(K), repeat=B):
            pr = np.prod(px[list(idx)])
            S = s[list(idx)]                                       # B x N
            est = ((S.sum(0) ** 2 - (S**2).sum(0)) / b).sum() / (B * (B - 1)) - 1
            Eest += pr * est
        # 보조정리 7: ∇F = b - m (중심 차분)
        h = 1e-6
        gradF = np.array([(F(g + h * np.eye(N)[j], eps) - F(g - h * np.eye(N)[j], eps)) / (2 * h) for j in range(N)])
        # 보조정리 7의 χ² = Σ (∂F)²/b
        chi2_from_grad = float((gradF**2 / b).sum())
        # 균등 b 에서 χ² = N |∇F|²
        # 보조정리 8과 식 A.7 (ε=0): C(π_g) <= C* + |g||∇F|,  F(g) = C(π_g) + <g, ∇F>
        cpi = float((px[:, None] * s * cost).sum()) + (eps * float((px[:, None] * s * np.log(np.maximum(s, 1e-300) / b[None, :])).sum()) if eps > 0 else 0.0)
        # 최적 비용: 이산-이산 LP (ε=0) 로 C*
        r = {"chi2_exact": chi2, "E_estimator_B3_enumerated": float(Eest), "chi2_from_gradF": chi2_from_grad,
             "max_abs_gradF_minus_(b-m)": float(np.abs(gradF - (b - m)).max()),
             "F_minus_[C+<g,gradF>]": float(F(g, eps) - (cpi + g @ gradF))}
        if eps == 0.0:
            # P: 변수 π_kj >= 0, Σ_j π_kj = px_k, Σ_k π_kj = b_j, 최소화 Σ π c
            Aeq = []; beq = []
            for k in range(K):
                row = np.zeros((K, N)); row[k, :] = 1; Aeq.append(row.ravel()); beq.append(px[k])
            for j in range(N):
                row = np.zeros((K, N)); row[:, j] = 1; Aeq.append(row.ravel()); beq.append(b[j])
            lp = linprog(cost.ravel(), A_eq=np.array(Aeq), b_eq=np.array(beq), bounds=(0, None), method="highs")
            cstar = float(lp.fun)
            r["C_star_LP"] = cstar
            r["C_pi_g"] = cpi
            r["lemma8_lhs_minus_rhs(<=0)"] = float(cpi - (cstar + np.linalg.norm(g) * np.linalg.norm(gradF)))
            # 최적 g* 근처(쌍대): F(g) <= C* (약한 쌍대성)
            r["F_minus_Cstar(<=0)"] = float(F(g, eps) - cstar)
        res[f"eps={eps}"] = r
    # 균등 b 에서 χ² = N |∇F|²
    b_save = b.copy()
    b = np.ones(N) / N
    s = softmax((g[None, :] - cost) / 0.3, np.log(b)[None, :]); m = px @ s
    h = 1e-6
    gradF = np.array([(F(g + h * np.eye(N)[j], 0.3) - F(g - h * np.eye(N)[j], 0.3)) / (2 * h) for j in range(N)])
    res["uniform_b"] = {"chi2": float((m**2 / b).sum() - 1), "N_times_norm_gradF_sq": float(N * (gradF**2).sum())}
    # 보조정리 10: ε>0 에서 ‖∇²F‖_op <= 1/ε  (해석적 헤시안 -(1/ε) E[diag(s)-ss^T])
    b = b_save
    hess = {}
    for eps in (0.05, 0.3, 2.0):
        s = s_mat(g, eps)
        H = -(1 / eps) * sum(px[k] * (np.diag(s[k]) - np.outer(s[k], s[k])) for k in range(K))
        # 유한 차분 검증
        Hn = np.zeros((N, N)); h = 1e-4
        for i in range(N):
            gp = g + h * np.eye(N)[i]; gm = g - h * np.eye(N)[i]
            sp_, sm_ = s_mat(gp, eps), s_mat(gm, eps)
            Hn[:, i] = -((px @ sp_) - (px @ sm_)) / (2 * h)
        hess[str(eps)] = {"op_norm": float(np.linalg.norm(H, 2)), "bound_1_over_eps": 1 / eps,
                          "analytic_vs_fd_maxabs": float(np.abs(H - Hn).max())}
    res["lemma10"] = hess
    out.update(res)
    return out


# ---------------------------------------------------------------- S4
def s4_theorem2_and_prop4():
    out = {}
    N = 2.56e6
    tau = 0.05
    out["thm2_K_lower_bound_over_LDelta"] = {"N": N, "tau": tau,
                                              "K_ge_9N^2/tau^2 * (L*Delta)": 9 * N**2 / tau**2}
    out["thm2_actual_steps"] = 300_000
    out["thm2_ratio_bound_over_actual_steps_if_LDelta_is_1"] = 9 * N**2 / tau**2 / 300_000
    out["Cmu_max_gaussian_d3072"] = 4 * 3072 ** 0.25
    out["Cmu_max_gaussian_d12288"] = 4 * 12288 ** 0.25
    # 명제 4/5의 항등식(1차원, sympy): ∂t ρ̃ = -∂x(ρ̃ v^γ) + γ(γ-1) ρ̃ (v1-v2)(∂x log ρ1 - ∂x log ρ2)
    t, x, gam = sp.symbols("t x gamma", real=True)
    r1 = sp.Function("r1")(t, x); r2 = sp.Function("r2")(t, x)
    v1 = sp.Function("v1")(t, x); v2 = sp.Function("v2")(t, x)
    rt = r1**gam * r2 ** (1 - gam)
    # ∂t r_i = -∂x(r_i v_i)
    dt_rt = gam * r1 ** (gam - 1) * r2 ** (1 - gam) * (-sp.diff(r1 * v1, x)) + (1 - gam) * r1**gam * r2 ** (-gam) * (-sp.diff(r2 * v2, x))
    vg = gam * v1 + (1 - gam) * v2
    rhs = -sp.diff(rt * vg, x) + gam * (gam - 1) * rt * (v1 - v2) * (sp.diff(sp.log(r1), x) - sp.diff(sp.log(r2), x))
    out["prop5_product_identity_residual_1d"] = str(sp.simplify(sp.expand(dt_rt - rhs).rewrite(sp.exp)))
    # ε=0에서 w = γ(γ-1) ∫ t/(1-t) |Δv|² dt : t→1 에서 Δv 가 0 이 아니면 로그 발산
    ts = np.array([0.5, 0.9, 0.99, 0.999, 0.9999])
    out["weight_integrand_t_over_1mt"] = {str(a): float(a / (1 - a)) for a in ts}
    out["weight_integral_of_t_over_1mt_0_to_T"] = {str(T): float(-T - math.log(1 - T)) for T in (0.75, 0.9, 0.99, 0.999999)}
    return out


# ---------------------------------------------------------------- S5
def s5_delta_decay():
    """δ_ε 의 ε→0 거동. 1차원, t=0.5. 점별 |δ| 와 ρ_t 가중 평균 ∫ρ_t|δ|dx (사다리꼴 구적)."""
    y = np.array([[-1.0], [0.7], [2.0]]); g = np.array([0.3, -0.1, 0.0]); t = 0.5
    rows = []
    for eps in (0.4, 0.2, 0.1, 0.05, 0.025):
        P = SDPath(y, g, eps)
        row = {"eps": eps}
        for xv in (-1.0, 0.0, 1.5):
            _, dl = P.v_delta([xv], t)
            row[f"abs_delta_at_x={xv}"] = float(abs(dl[0]))
        xs = np.linspace(-6, 8, 14001)
        lr = np.array([P.logrho([x], t) for x in xs]); rho = np.exp(lr)
        vd = [P.v_delta([x], t) for x in xs]
        dd = np.array([abs(a[1][0]) for a in vd])
        sc_nodelta = np.array([abs((t * a[0][0] - x) / (1 - t)) for a, x in zip(vd, xs)])
        row["rho_mass"] = float(np.trapz(rho, xs))
        row["rho_weighted_mean_abs_delta"] = float(np.trapz(rho * dd, xs))
        row["rho_weighted_mean_abs_(tv-x)/(1-t)"] = float(np.trapz(rho * sc_nodelta, xs))
        row["max_abs_delta_on_grid"] = float(dd.max())
        # 경계층: |δ|>1 인 x 구간의 ρ 질량
        row["rho_mass_where_abs_delta_gt_1"] = float(np.trapz(rho * (dd > 1), xs))
        rows.append(row)
    fits = {}
    for key in ("abs_delta_at_x=-1.0", "abs_delta_at_x=0.0", "abs_delta_at_x=1.5", "rho_weighted_mean_abs_delta"):
        pts = [(1 / r["eps"], math.log(max(r[key], 1e-300) * r["eps"])) for r in rows]
        A = np.array([[p[0], 1] for p in pts]); yv = np.array([p[1] for p in pts])
        sl = np.linalg.lstsq(A, yv, rcond=None)[0]
        fits[key] = {"slope_of_log(eps*value)_vs_1/eps": float(sl[0])}
    return {"rows": rows, "fits": fits,
            "note": "x=0, t=0.5 는 ε=0 지지의 틈(어느 성분도 자기 셀에 있지 않은 점)이라 δ 가 1/ε 로 자란다"}


if __name__ == "__main__":
    R["S1_prop3"] = s1_prop3()
    R["S2_monotone_marginal"] = s2_monotone()
    R["S3_chi2_lemmas"] = s3_chi2_lemmas()
    R["S4_thm2_prop4"] = s4_theorem2_and_prop4()
    R["S5_delta_decay"] = s5_delta_decay()
    with open(os.path.join(HERE, "derivation_results.json"), "w") as fh:
        json.dump(R, fh, indent=1, ensure_ascii=False)
    s1 = R["S1_prop3"]
    print("S1 1D eps>0", json.dumps(s1["1d_eps_pos_summary"]))
    print("S1 1D eps=0", json.dumps(s1["1d_eps0"]))
    print("S1 2D", json.dumps(s1["2d_eps_pos"]))
    print("eq4.1 residual:", s1["eq41_independent_gaussian_residual"])
    print("S2", R["S2_monotone_marginal"]["monotone_violations"], R["S2_monotone_marginal"]["injective_on_grid"])
    print("S3", json.dumps(R["S3_chi2_lemmas"])[:1800])
    print("S4 prop5 residual:", R["S4_thm2_prop4"]["prop5_product_identity_residual_1d"])
    print("S5", R["S5_delta_decay"]["fits"]); print([ (r["eps"], r["rho_weighted_mean_abs_delta"], r["abs_delta_at_x=0.0"]) for r in R["S5_delta_decay"]["rows"]])
