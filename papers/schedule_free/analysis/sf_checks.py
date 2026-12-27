"""Schedule-Free(arXiv:2405.15682 v4) 식 검산과 공개 수치 재계산. 모델 학습도 표본 추출 시뮬레이션도 없다.

모든 계산은 (a) 닫힌 식 함수에 갱신식을 그대로 적용한 결정적 수열 산술, (b) 논문 그림 범례와 AlgoPerf 표에서 옮긴 수치의 재계산이다.
고정 시드의 무작위 텐서는 식의 항등식을 확인하는 입력으로만 쓴다(몬테카를로 추정 아님).
실행: OMP_NUM_THREADS=1 python3 analysis/sf_checks.py   (numpy, scipy 필요, 수 초, 수십 MB)
결과: analysis/sf_checks_results.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).with_name("sf_checks_results.json")
rng = np.random.RandomState(0)
R = {}


# ---------------------------------------------------------------- 공통 함수
def sf_run(grad, x1, gam, w, beta, T):
    """Theorem 2 형태: y_t = b_t x_t + (1-b_t) z_t, z_{t+1} = z_t - gam*g_t, x_{t+1}은 가중 평균.
    w: 길이 T+1(w[1..T+1] 사용, 0번 자리는 버림), beta: 길이 T+1. 반환: dict of arrays (t=1..T+1)."""
    d = len(x1)
    X = np.zeros((T + 2, d)); Y = np.zeros((T + 2, d)); Z = np.zeros((T + 2, d)); G = np.zeros((T + 2, d))
    Z[1] = x1; X[1] = x1
    wsum = w[1]
    for t in range(1, T + 1):
        Y[t] = beta[t] * X[t] + (1 - beta[t]) * Z[t]
        G[t] = grad(Y[t])
        Z[t + 1] = Z[t] - gam * G[t]
        wsum += w[t + 1]
        c = w[t + 1] / wsum
        X[t + 1] = (1 - c) * X[t] + c * Z[t + 1]
    Y[T + 1] = beta[T + 1] * X[T + 1] + (1 - beta[T + 1]) * Z[T + 1]
    return dict(X=X, Y=Y, Z=Z, G=G)


def const(v, T):
    a = np.full(T + 2, float(v)); a[0] = 0.0
    return a


# 시험 함수: 매끄러운 볼록(로지스틱 + L2), 비매끄러운 볼록(L1 + 힌지)
A = rng.randn(40, 5); b = np.sign(rng.randn(40)); LAM = 0.05


def F_s(x):
    return float(np.mean(np.logaddexp(0, -b * (A @ x))) + 0.5 * LAM * x @ x)


def g_s(x):
    p = 1 / (1 + np.exp(b * (A @ x)))
    return -(A.T @ (b * p)) / len(b) + LAM * x


a_h = rng.randn(5)


def F_n(x):
    return float(np.sum(np.abs(x)) + max(0.0, 1 - a_h @ x))


def g_n(x):
    return np.sign(x) + (-a_h if 1 - a_h @ x > 0 else 0.0)


# ---------------------------------------------------------------- V1 환원: beta=0, beta=1, c=1/t
T = 200; gam = 0.3; x1 = rng.randn(5)
w1 = const(1, T)
sf0 = sf_run(g_s, x1, gam, w1, const(0.0, T), T)
sf1 = sf_run(g_s, x1, gam, w1, const(1.0, T), T)
# 독립 구현: PR 평균(식 1-2)과 원시 평균화(식 6-7)
z = x1.copy(); x = x1.copy(); XP = [x.copy()]; ZP = [z.copy()]
for t in range(1, T + 1):
    z = z - gam * g_s(z); c = 1 / (t + 1); x = (1 - c) * x + c * z; XP.append(x.copy()); ZP.append(z.copy())
XP = np.array(XP)
z = x1.copy(); x = x1.copy(); XQ = [x.copy()]
for t in range(1, T + 1):
    z = z - gam * g_s(x); c = 1 / (t + 1); x = (1 - c) * x + c * z; XQ.append(x.copy())
XQ = np.array(XQ)
R["V1_reduction"] = {
    "beta0_vs_PR_max_abs_diff": float(np.abs(sf0["X"][1 : T + 2] - XP).max()),
    "beta1_vs_primal_max_abs_diff": float(np.abs(sf1["X"][1 : T + 2] - XQ).max()),
    "x_is_running_mean_of_z_max_abs_diff(beta=0.9)": None,
}
sf9 = sf_run(g_s, x1, gam, w1, const(0.9, T), T)
runmean = np.cumsum(sf9["Z"][1 : T + 2], 0) / np.arange(1, T + 2)[:, None]
R["V1_reduction"]["x_is_running_mean_of_z_max_abs_diff(beta=0.9)"] = float(np.abs(sf9["X"][1 : T + 2] - runmean).max())
# beta=0.9 인 SF는 beta=0, 1과 다른 궤적임을 확인(환원이 자명하지 않음)
R["V1_reduction"]["beta0.9_vs_beta0_final_x_dist"] = float(np.linalg.norm(sf9["X"][T] - sf0["X"][T]))
R["V1_reduction"]["beta0.9_vs_beta1_final_x_dist"] = float(np.linalg.norm(sf9["X"][T] - sf1["X"][T]))

# ---------------------------------------------------------------- V2 Theorem 2 부등식(24)과 Theorem 5 항등식(28)
def breg(F, g, a, bb):
    return F(a) - F(bb) - g(bb) @ (a - bb)


def check_identity(Fs, gs, T=60, trials=20, nonsmooth=False):
    worst_res = 0.0; worst_slack = np.inf
    for _ in range(trials):
        w = np.concatenate([[0.0], rng.uniform(0.2, 1.0, T + 1)])
        beta = np.concatenate([[0.0], rng.uniform(0.0, 0.95, T + 1)])
        # z는 임의 수열(식의 성질은 z가 무엇이든 성립해야 한다)
        Z = np.cumsum(rng.randn(T + 2, 5) * 0.3, 0) + rng.randn(5)
        xs = rng.randn(5)
        X = np.zeros_like(Z); X[1] = Z[1]; ws = w[1]
        Y = np.zeros_like(Z)
        for t in range(1, T + 1):
            if t > 1:
                ws += w[t]
                c = w[t] / ws
                X[t] = (1 - c) * X[t - 1] + c * Z[t]
            Y[t] = beta[t] * X[t] + (1 - beta[t]) * Z[t]
        ws_prev = 0.0
        for t in range(1, T + 1):
            wt = w[t]; w1t = ws_prev + wt
            lhs = w1t * Fs(X[t]) - (ws_prev * Fs(X[t - 1]) if t > 1 else 0.0) - wt * Fs(xs)
            gy = gs(Y[t])
            ineq_rhs = wt * gy @ (Z[t] - xs)
            worst_slack = min(worst_slack, ineq_rhs - lhs)
            if not nonsmooth:
                al = 1 - beta[t]
                rhs = (ineq_rhs
                       - wt / al * breg(Fs, gs, Y[t], X[t])
                       - wt * (1 - al) / al * breg(Fs, gs, X[t], Y[t])
                       - (ws_prev * breg(Fs, gs, X[t - 1], X[t]) if t > 1 else 0.0)
                       - wt * breg(Fs, gs, xs, Y[t]))
                worst_res = max(worst_res, abs(lhs - rhs))
            ws_prev = w1t
    return worst_res, worst_slack


res_s, slack_s = check_identity(F_s, g_s)
_, slack_n = check_identity(F_n, g_n, nonsmooth=True)
R["V2_theorem2_5"] = {
    "eq28_identity_max_abs_residual_smooth": res_s,
    "ineq24_min_slack_smooth(>=0 means holds)": slack_s,
    "ineq24_min_slack_nonsmooth_L1_hinge": slack_n,
    "trials": "20 sequences x 60 steps each, random w_t in [0.2,1], beta_t in [0,0.95], z arbitrary random walk, x* arbitrary",
}

# ---------------------------------------------------------------- V3 Theorem 1 경계
d = 4; G = math.sqrt(d)
rows = []
for Tn in (10, 100, 1000, 10000):
    x1_ = np.array([1.0, -2.0, 0.5, 3.0]); D = float(np.linalg.norm(x1_))
    gm = D / (G * math.sqrt(Tn))
    for beta in (0.0, 0.5, 0.9, 0.98, 1.0):
        r = sf_run(lambda y: np.sign(y), x1_, gm, const(1, Tn), const(beta, Tn), Tn)
        gap = float(np.sum(np.abs(r["X"][Tn])))
        rows.append({"T": Tn, "beta": beta, "F_xT_minus_Fstar": gap, "bound_DG_over_sqrtT": D * G / math.sqrt(Tn), "ratio": gap / (D * G / math.sqrt(Tn))})
R["V3_theorem1_bound_L1"] = {"rows": rows, "max_ratio": max(r_["ratio"] for r_ in rows), "note": "F=||x||_1, G=sqrt(d), 결정적 부분기울기 sign(y). 확률항 없음"}

# ---------------------------------------------------------------- V4 Theorem 4(모멘텀 꼴)과 부록 B.1(선형 감쇠)
T = 40
w = np.concatenate([[0.0], rng.uniform(0.3, 1.0, T + 2)]); beta = np.concatenate([[0.0], rng.uniform(0.05, 0.95, T + 2)])
Z = np.cumsum(rng.randn(T + 3, 3), 0)
X = np.zeros_like(Z); X[1] = Z[1]; ws = np.cumsum(w)
for t in range(2, T + 3):
    c = w[t] / ws[t]; X[t] = (1 - c) * X[t - 1] + c * Z[t]
Y = beta[:, None] * X + (1 - beta[:, None]) * Z
err_m = 0.0; err_u = 0.0
for t in range(1, T + 1):
    D_t = Z[t + 1] - Z[t]; m_t = X[t + 1] - X[t]
    prev = (w[t + 1] * ws[t - 1]) / (w[t] * ws[t + 1]) * (X[t] - X[t - 1]) if t > 1 else 0.0
    m_pred = prev + w[t + 1] / ws[t + 1] * D_t
    err_m = max(err_m, float(np.abs(m_t - m_pred).max()))
    u_t = Y[t + 1] - Y[t]
    u_pred = (beta[t] + (beta[t] - beta[t + 1]) * ws[t] / w[t + 1]) * m_t + (1 - beta[t]) * D_t
    err_u = max(err_u, float(np.abs(u_t - u_pred).max()))
# 선형 감쇠: w=1, beta_t = t/T -> alpha_t=(T-t)/T, y_{t+1}-y_t = alpha_t * Delta_t
Tl = 50; gam = 0.2
wl = const(1, Tl); bl = np.array([0.0] + [t / Tl for t in range(1, Tl + 2)])
x1_ = rng.randn(5)
r = sf_run(g_s, x1_, gam, wl, bl, Tl)
# y 위에서 선형 감쇠 SGD: y_{t+1} = y_t - gam*(1-t/Tl)*g(y_t)
yy = r["Y"][1].copy(); err_ld = 0.0
for t in range(1, Tl):
    yy = yy - gam * (1 - t / Tl) * g_s(yy)
    err_ld = max(err_ld, float(np.abs(yy - r["Y"][t + 1]).max()))
# 점화식 alpha_{t+1} = ((t+1) alpha_t - 1)/t
al = [(Tl - t) / Tl for t in range(1, Tl + 1)]
err_rec = max(abs(al[t] - ((t + 1) * al[t - 1] - 1) / t) for t in range(1, Tl))
# 일반 가중치: alpha_t = w_{t+1:T}/w_{1:T}가 1 - a_t + (a_{t+1}-a_t) w_{1:t}/w_{t+1} = 0 을 만족
wr = rng.uniform(0.3, 1.0, Tl + 1); csum = np.cumsum(wr)  # wr[0..Tl-1] = w_1..w_T
alw = [(csum[-1] - csum[t - 1]) / csum[-1] for t in range(1, Tl + 1)]
err_gen = max(abs(1 - alw[t - 1] + (alw[t] - alw[t - 1]) * csum[t - 1] / wr[t]) for t in range(1, Tl - 1))
R["V4_thm4_and_B1"] = {
    "thm4_m_recursion_max_abs_err": err_m, "thm4_u_formula_max_abs_err": err_u,
    "B1_linear_decay_y_equals_SGD_on_y_max_abs_diff": err_ld,
    "B1_alpha_recursion_max_abs_err(alpha_t=(T-t)/T)": err_rec,
    "B1_general_w_alpha=w_{t+1:T}/w_{1:T}_recursion_max_abs_err": err_gen,
    "y_T_equals_x_T_when_alpha_T=0_max_abs_diff": float(np.abs(r["Y"][Tl] - r["X"][Tl]).max()),
    "note": "linear decay 동치는 beta_t=t/T(T를 알아야 함)일 때다. 상수 beta의 SF는 이 동치가 아니다",
}

# ---------------------------------------------------------------- V5 그림 4: 기울기 기여 가중치의 닫힌 식
T = 60; gam = 1.0
gseq = rng.randn(T + 2, 1)  # 임의 기울기 수열(위치와 무관하게 선형 가중치만 본다)
out5 = {}
for beta in (0.0, 0.6, 1.0):
    ws_ = const(1, T); z = np.zeros(1); x = np.zeros(1)
    Zs = [z.copy()]; Xs = [x.copy()]
    for t in range(1, T + 1):
        z = z - gam * gseq[t]; c = 1 / (t + 1); x = (1 - c) * x + c * z; Zs.append(z.copy()); Xs.append(x.copy())
    # x_t, z_t(인덱스 t=1..): z_{t}=z_1 - gam*sum_{s<t} g_s, x_t=mean(z_1..z_t)
    t_end = 41
    zt = Zs[t_end - 1]; xt = Xs[t_end - 1]
    yt = (1 - beta) * zt + beta * xt
    # 닫힌 식: g_s 의 y_t 기여 = gam*[(1-beta) + beta*(t-s)/t]
    pred = -gam * sum(gseq[s] * ((1 - beta) + beta * (t_end - s) / t_end) for s in range(1, t_end))
    out5[f"beta{beta}"] = {"y_t_recursion": float(yt[0]), "y_t_closed_form": float(pred[0]), "abs_diff": float(abs(yt[0] - pred[0])),
                            "weight_of_newest_gradient_in_y": (1 - beta) + beta * 1 / t_end, "weight_of_oldest_in_y": (1 - beta) + beta * (t_end - 1) / t_end,
                            "weight_of_newest_gradient_in_x": 1 / t_end}
R["V5_fig4_contribution_weights"] = out5

# ---------------------------------------------------------------- V6 Theorem 3/7: 항등식 (33)(34)와 조건 (15)
def thm7_check(gseq, gam, zstar, D):
    T = len(gseq)
    s = np.vstack([np.zeros(gseq.shape[1]), np.cumsum(gam * gseq, 0)])  # s[t] = sum_{i<=t} gam g_i
    z1 = np.zeros(gseq.shape[1]); Z = z1 - s  # z_{t+1} = z1 - s_t
    lhs33 = sum(gam * gseq[t] @ (Z[t] - z1) for t in range(T))  # <g_t, z_t - z_1>, z_t = Z[t-1]
    rhs33 = 0.5 * gam**2 * np.sum(gseq**2) - 0.5 * s[T] @ s[T]
    sq = math.sqrt(np.sum(gseq**2))
    cond_lhs = sum(gseq[t] @ (Z[t] - z1) for t in range(T))
    cond_holds = bool(cond_lhs <= D * sq)
    regret = sum(gseq[t] @ (Z[t] - zstar) for t in range(T))
    return {"identity33_abs_err": float(abs(lhs33 - rhs33)), "condition15_holds": cond_holds, "cond_lhs": float(cond_lhs), "cond_rhs": float(D * sq),
            "regret": float(regret), "bound_4D_sqrt_sum_g2": float(4 * D * sq),
            "cond_equiv_||s||^2>=gam^2*sum||g||^2-2*gam*D*sqrt(sum||g||^2)": bool(s[T] @ s[T] >= gam**2 * np.sum(gseq**2) - 2 * gam * D * sq)}


out7 = {}
d = 20; Tn = 400
zstar = np.zeros(d); D = 5.0
# (i) 잡음형: 단위 크기 무작위 방향의 기울기(서로 거의 상관 없음)
gs_noise = rng.randn(Tn, d); gs_noise /= np.linalg.norm(gs_noise, axis=1, keepdims=True)
Gm = 1.0
out7["noise_like_unit_gradients"] = thm7_check(gs_noise, D / Gm, zstar, D)
# (ii) 결정적: z가 원점을 향해 가는 L1 함수의 부분기울기(SF beta=0.9, 큰 보폭 gam=D/G)
x1_ = np.full(d, D / math.sqrt(d)); Gl = math.sqrt(d)
r = sf_run(lambda y: np.sign(y), x1_, D / Gl, const(1, Tn), const(0.9, Tn), Tn)
out7["L1_SF_beta0.9_large_step"] = thm7_check(r["G"][1 : Tn + 1], D / Gl, zstar, D)
# (i-b) 같은 잡음형인데 차원만 2000으로 키움: 조건 (15)의 좌변 요동이 sqrt(2T(T-1)/d)(gam/2)로 줄어 조건이 성립해야 한다
d2 = 2000
gs_hd = rng.randn(Tn, d2); gs_hd /= np.linalg.norm(gs_hd, axis=1, keepdims=True)
u = rng.randn(d2); u /= np.linalg.norm(u); zstar2 = D * u  # 기준점은 z_1=0에서 거리 D
out7["noise_like_unit_gradients_d2000"] = thm7_check(gs_hd, D / Gm, zstar2, D)
# 단위 무작위 방향(서로 직교에 가까움) 기울기에서 조건 좌변의 정확한 평균과 표준편차(표본 추출 없이 닫힌 식):
# LHS = -(gam/2) sum_{i!=j} g_i.g_j, E[LHS]=0, Var = (gam/2)^2 * 2T(T-1)/d  (구면 위 균등 단위벡터의 쌍 내적 분산 1/d)
def lhs_std(gam, T, d): return (gam / 2) * math.sqrt(2 * T * (T - 1) / d)
out7["closed_form_condition15_lhs_std_for_uniform_unit_gradients"] = {
    "gam=D/G=5,T=400,d=20": {"mean": 0.0, "std": lhs_std(5.0, 400, 20), "rhs_D*sqrt(sum g^2)": 100.0, "approx_P(cond fails)_gaussian": float(stats.norm.sf(100.0 / lhs_std(5.0, 400, 20)))},
    "gam=5,T=400,d=2000": {"mean": 0.0, "std": lhs_std(5.0, 400, 2000), "rhs": 100.0, "approx_P(cond fails)_gaussian": float(stats.norm.sf(100.0 / lhs_std(5.0, 400, 2000)))},
    "gam=5,T=400,d=124e6": {"mean": 0.0, "std": lhs_std(5.0, 400, 124e6), "rhs": 100.0, "approx_P(cond fails)_gaussian": float(stats.norm.sf(100.0 / lhs_std(5.0, 400, 124e6)))},
}
# (iii) 조건을 깨는 수열: 기울기가 직전 기울기를 되돌리는 진동(+g, -g, ...)
gs_osc = np.zeros((Tn, d)); gs_osc[:, 0] = [(-1) ** t for t in range(Tn)]
out7["oscillating_gradients_(condition_may_fail)"] = thm7_check(gs_osc, D / 1.0, zstar, D)
R["V6_thm3_7_condition"] = out7

# ---------------------------------------------------------------- V7 큰 학습률 안정 구간(스칼라 이차함수 f=lam x^2/2, 결정적)
def sf_scalar_diverges(gam, beta, lam, T=20000):
    z = 1.0; x = 1.0
    for t in range(1, T + 1):
        y = (1 - beta) * z + beta * x
        z = z - gam * lam * y
        c = 1.0 / (t + 1)
        x = (1 - c) * x + c * z
        if abs(z) > 1e8 or not math.isfinite(z):
            return True
    return abs(x) > 1.0 or abs(z) > 10.0


def crit_gamma(beta, lam, lo=1e-3, hi=1e4):
    # 발산 여부가 gam에 대해 단조라고 가정하고 이분법. 비단조일 수 있어 아래에서 격자로도 확인
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        if sf_scalar_diverges(mid, beta, lam): hi = mid
        else: lo = mid
    return lo


rows = []
for beta in (0.0, 0.5, 0.7, 0.9, 0.95):
    gc = crit_gamma(beta, 1.0)
    rows.append({"beta": beta, "gamma_crit_measured(lam=1,T=20000)": gc, "pred_2/(lam(1-beta))": 2 / (1 - beta), "ratio": gc / (2 / (1 - beta))})
# 격자 확인(단조성): 임계값 아래 gam 여러 개가 모두 안정이고 위는 모두 발산인지
mono = {}
for beta in (0.7, 0.9):
    gc = [r_["gamma_crit_measured(lam=1,T=20000)"] for r_ in rows if r_["beta"] == beta][0]
    below = [not sf_scalar_diverges(gc * f, beta, 1.0) for f in (0.2, 0.5, 0.9)]
    above = [sf_scalar_diverges(gc * f, beta, 1.0) for f in (1.1, 2.0, 5.0)]
    mono[str(beta)] = {"stable_below": below, "diverge_above": above}
R["V7_large_lr_stability"] = {"rows": rows, "monotonic_check": mono,
                              "note": "c_t->0이면 x가 거의 고정이라 z의 안정 조건은 |1-gam*lam*(1-beta)|<1, 즉 gam<2/(lam(1-beta))"}

# ---------------------------------------------------------------- V8 그림 범례 수치 재계산
def welch(m1, s1, n1, m2, s2, n2):
    # s: 표준오차(SE). 보고된 SE가 소수 자리에서 잘린 경우 0.005 단위 하한은 쓰지 않고 그대로 계산
    se = math.sqrt(s1**2 + s2**2)
    if se == 0:
        return None, None, None
    z = (m1 - m2) / se
    df = se**4 / (s1**4 / (n1 - 1) + s2**4 / (n2 - 1)) if s1 > 0 and s2 > 0 else float("inf")
    p = 2 * stats.t.sf(abs(z), df) if math.isfinite(df) else 2 * stats.norm.sf(abs(z))
    return z, df, p


# (이름, SF 평균, SF SE, 비교 평균, 비교 SE, 시드 수, 비교 대상, 높을수록 좋음, 시드 수 출처)
FIG5 = [
    ("CIFAR-10", 96.03, 0.04, 95.73, 0.04, 10, "cosine", True, "G.2"),
    ("CIFAR-10(step)", 96.03, 0.04, 95.59, 0.03, 10, "step", True, "G.2"),
    ("CIFAR-100", 78.71, 0.06, 77.41, 0.09, 10, "cosine", True, "G.3"),
    ("CIFAR-100(step)", 78.71, 0.06, 76.41, 0.14, 10, "step", True, "G.3"),
    ("SVHN", 98.40, 0.01, 98.27, 0.02, 10, "cosine", True, "G.4"),
    ("ImageNet RN50 100ep", 76.90, 0.03, 76.90, 0.06, 5, "cosine", True, "G.5"),
    ("IWSLT14 LSTM (test loss)", 4.18, 0.001, 4.23, 0.003, 10, "cosine(그림 2)/LD(G.6)", False, "G.6"),
    ("fastMRI (SSIM)", 0.9112, 0.00012, 0.9110, 0.00016, 5, "범례 'Cosine', 부록 G.10은 'Linear Decay'", True, "G.10"),
    ("Criteo DLRM", 0.7915, 0.00003, 0.7906, 0.00006, 5, "LD", True, "G.9"),
    ("MAE finetune", 83.54, 0.03, 83.52, 0.02, None, "cosine", True, "표에 시드 수 없음"),
    ("NanoGPT (test loss)", 2.831, 0.008, 2.853, 0.004, 5, "cosine", False, "G.7"),
]
rows = []
for name, m1, s1, m2, s2, n, base, hib, src in FIG5:
    nn = n if n else 5  # 시드 수가 없는 MAE는 5로 가정(df 계산용)
    z, df, p = welch(m1, s1, nn, m2, s2, nn)
    diff = m1 - m2
    rows.append({"problem": name, "SF": m1, "SE_SF": s1, "baseline": m2, "SE_base": s2, "baseline_kind": base, "n_seeds": n, "n_source": src,
                 "diff_SF_minus_base": round(diff, 6), "SF_better": (diff > 0) == hib, "z": None if z is None else round(z, 2),
                 "welch_df": None if df is None else round(df, 1), "p_two_sided": None if p is None else float(f"{p:.3g}"),
                 "significant_p<0.05": None if p is None else bool(p < 0.05)})
R["V8_fig5_SF_vs_baseline"] = rows

# 그림 8(로지스틱 회귀, 10 시드, 마지막 훈련 정확도): SF 대 LD
FIG8 = [("Sensorless", 89.7, 0.00, 89.2, 0.01), ("Aloi", 97.2, 0.01, 95.8, 0.00), ("DNA", 100.0, 0.00, 100.0, 0.00), ("Glass", 72.1, 0.14, 70.3, 0.14),
        ("Iris", 98.6, 0.00, 98.6, 0.00), ("Letter", 77.8, 0.00, 77.8, 0.01), ("Pendigits", 96.0, 0.01, 96.0, 0.02), ("smallNORB", 98.1, 0.00, 96.5, 0.01),
        ("USPS", 99.5, 0.00, 98.9, 0.01), ("Vehicle", 83.4, 0.04, 83.2, 0.14), ("Vowel", 77.5, 0.03, 77.6, 0.10), ("Wine", 100.0, 0.00, 100.0, 0.00)]
rows = []
for name, m1, s1, m2, s2 in FIG8:
    se = math.sqrt(s1**2 + s2**2)
    diff = round(m1 - m2, 3)
    z = None if se == 0 else round(diff / se, 2)
    # SE가 0.00으로 표기된 칸은 0.005 미만이라 z가 하한이다
    rows.append({"problem": name, "SF": m1, "LD": m2, "diff": diff, "z_by_reported_SE": z, "SE_printed_zero": s1 == 0 or s2 == 0})
n_higher = sum(1 for r_ in rows if r_["diff"] > 0)
n_tie = sum(1 for r_ in rows if r_["diff"] == 0)
n_lower = sum(1 for r_ in rows if r_["diff"] < 0)
sig_higher = [r_["problem"] for r_ in rows if r_["diff"] > 0 and (r_["z_by_reported_SE"] is None or r_["z_by_reported_SE"] > 1.96)]
R["V8_fig8_logistic"] = {"rows": rows, "SF_higher": n_higher, "tie": n_tie, "SF_lower": n_lower, "higher_with_z>1.96_or_SE_zero": sig_higher,
                         "paper_claim": "12개 중 6개에서 정확도가 높고 나머지는 동률(절 4.3)"}

# 그림 10(ImageNet 200 에폭 학습률 스윕): 격자 가장자리 여부
sf_lr = {0.5: 76.17, 1.0: 77.42, 1.5: 77.83, 3.0: 77.39, 5.0: 76.27}
sgd_lr = {0.5: 76.42, 0.3: 77.05, 0.15: 77.57, 0.1: 77.68, 0.05: 77.69}
R["V8_fig10_lr_sweep"] = {
    "SF_best_lr": max(sf_lr, key=sf_lr.get), "SF_best": max(sf_lr.values()), "SF_grid": sorted(sf_lr), "SF_best_is_interior": max(sf_lr, key=sf_lr.get) not in (min(sf_lr), max(sf_lr)),
    "SGD_cosine_best_lr": max(sgd_lr, key=sgd_lr.get), "SGD_best": max(sgd_lr.values()), "SGD_grid": sorted(sgd_lr), "SGD_best_is_grid_edge(lowest)": max(sgd_lr, key=sgd_lr.get) == min(sgd_lr),
    "diff_best_SF_minus_best_SGD": round(max(sf_lr.values()) - max(sgd_lr.values()), 3),
    "z_diff(SE: SF 0.03, SGD 0.04~0.02)": round((77.83 - 77.69) / math.sqrt(0.03**2 + 0.04**2), 2),
    "note": "그림 10은 200 에폭 실행. 그림 5의 100 에폭 ImageNet은 동률",
}

# ---------------------------------------------------------------- V9 AlgoPerf 자체 조정 트랙(2502.15015 표 1b, 정규화 실행 시간)과 논문 4.2절 서술 대조
base = {"Criteo": 0.75, "fastMRI": 0.22, "ResNet": None, "ViT": 0.95, "Conformer": 0.94, "DeepSpeech": 0.65, "OGBG": 0.46, "WMT": 0.84}
sfa = {"Criteo": 0.75, "fastMRI": 0.15, "ResNet": None, "ViT": 0.68, "Conformer": 0.97, "DeepSpeech": 0.88, "OGBG": 0.32, "WMT": 0.94}
BUDGET = 3.0  # 자체 조정 예산은 외부 조정의 3배(정규화 단위). 도달 못한 칸(ResNet)은 예산으로 대체
ratios = {k: (sfa[k] if sfa[k] is not None else BUDGET) / (base[k] if base[k] is not None else BUDGET) for k in base}
gm = math.exp(np.mean([math.log(v) for v in ratios.values()]))
paper_text = {"WMT": "outperform", "ViT": "outperform", "fastMRI": "outperform", "OGBG": "outperform", "Conformer": "tie", "Criteo": "tie", "DeepSpeech": "marginally under"}
R["V9_algoperf_self_tuning"] = {
    "SF_over_baseline_runtime_ratio(<1 means SF faster)": {k: round(v, 3) for k, v in ratios.items()},
    "geometric_mean_ratio": round(gm, 4), "speedup_if_1/gm-1": round(1 / gm - 1, 4), "speedup_if_1-gm": round(1 - gm, 4),
    "reported_speedup_Table6": 0.0776, "reported_score_SF": 0.8542, "reported_score_baseline": 0.8194,
    "paper_sec4.2_claim_vs_competition_table": {k: {"paper": paper_text[k], "competition_ratio": round(ratios[k], 3)} for k in paper_text},
    "workloads_where_SF_slower_by_>5%": [k for k, v in ratios.items() if v > 1.05],
    "note": "표 1은 소수 둘째 자리 반올림이라 비는 ±0.01/0.15 정도(작은 값에서 ±3%) 오차. 논문 그림 7의 기준선은 'NAdamW'로만 적혀 있어 자체 조정 기준선인지 확인할 수 없다",
}

# ---------------------------------------------------------------- V10 코드 형태(제자리 갱신)와 식의 동치, 평균 가중치(r) 점검
def sf_sgd_theory(grad, x1, lr, beta, wd, T):
    z = x1.copy(); x = x1.copy(); wsum = 0.0; xs = []
    # 논문 Algorithm 1 인덱스(c_{t+1} = w_t / w_{1:t}, 한 칸 밀림): 첫 스텝에서 c=1
    for t in range(1, T + 1):
        y = (1 - beta) * z + beta * x
        g = grad(y) + wd * y
        z = z - lr * g
        wsum += 1.0
        c = 1.0 / wsum
        x = (1 - c) * x + c * z
        xs.append(x.copy())
    return np.array(xs)


def sf_sgd_code(grad, x1, lr, beta, wd, T):
    # 공식 sgd_schedulefree.py의 제자리 갱신을 그대로 옮김(y를 p에 저장, z는 따로)
    y = x1.copy(); z = x1.copy(); wsum = 0.0; xs = []
    for k in range(T):
        g = grad(y) + wd * y
        wsum += 1.0; ckp1 = 1.0 / wsum
        y = (1 - ckp1) * y + ckp1 * z                 # y.lerp_(z, ckp1)
        y = y + lr * (beta * (1 - ckp1) - 1) * g      # y.add_(g, alpha=lr*(beta*(1-ckp1)-1))
        z = z - lr * g                                # z.sub_(g, alpha=lr)
        x = (y - (1 - beta) * z) / beta               # eval(): x = y + (1-1/beta)(z-y)
        xs.append(x.copy())
    return np.array(xs)


x1_ = rng.randn(5)
Xt = sf_sgd_theory(g_s, x1_, 0.4, 0.9, 0.01, 300)
Xc = sf_sgd_code(g_s, x1_, 0.4, 0.9, 0.01, 300)
# 식 (5)의 c_{t+1}=1/(t+1) 인덱싱(Theorem 1)과 Algorithm 1 인덱싱(c_{t+1}=1/t)의 차이: x_t가 z_1을 포함하는가
zz = x1_.copy(); xx = x1_.copy(); Zs = [zz.copy()]
for t in range(1, 6):
    y = 0.1 * zz + 0.9 * xx; zz = zz - 0.4 * g_s(y); c = 1 / (t + 1); xx = (1 - c) * xx + c * zz; Zs.append(zz.copy())
R["V10_code_equivalence"] = {
    "inplace_form_vs_definition_max_abs_diff(SGD, wd at y, 300 steps)": float(np.abs(Xt - Xc).max()),
    "indexing_note": "Algorithm 1과 코드는 첫 스텝에서 c=1이라 x_2 = z_2(z_1은 평균에 들어가지 않음). 식 (5)의 c_{t+1}=1/(t+1)이면 x_2=(z_1+z_2)/2. 논문 본문이 '한 칸 밀림'이라고 밝힘",
    "x2_eq5_minus_z2_norm(eq5 indexing: x2 != z2)": float(np.linalg.norm(Zs[2] * 0 + 0.5 * (Zs[1] + Zs[2]) - Zs[2])),
}
# 평균 가중치: factorial power(식 20)와 코드의 일반 거듭제곱 (k+1)^r 비교
def c_factorial(r, N):
    # w_i = Gamma(i+r)/Gamma(i) (상승 계승), c_n = w_n / sum_{i<=n} w_i = (r+1)/(n+r)
    return np.array([(r + 1) / (n + r) for n in range(1, N + 1)])


def c_plain(r, N):
    w = np.arange(1, N + 1, dtype=float) ** r
    return w / np.cumsum(w)


from math import lgamma
chk = []
for r in (0.0, 0.75, 1.0):
    n = 50
    w = np.array([math.exp(lgamma(i + r) - lgamma(i)) for i in range(1, n + 1)])
    c_num = w / np.cumsum(w)
    chk.append(float(np.abs(c_num - c_factorial(r, n)).max()))
R["V11_polynomial_average"] = {
    "eq20_c=(r+1)/(n+r)_vs_rising_factorial_weights_max_abs_err(r=0,0.75,1)": chk,
    "r=1_gives_Nesterov_AC-SA_c=2/(t+2)": "(r+1)/(t+r+1)=2/(t+2) when r=1",
    "plain_power_vs_factorial_max_rel_diff_r=0.75_n=1..10^5": float(np.max(np.abs(c_plain(0.75, 100000) / c_factorial(0.75, 100000) - 1))),
    "plain_power_vs_factorial_rel_diff_at_n=1000_r=0.75": float(c_plain(0.75, 1000)[-1] / c_factorial(0.75, 1000)[-1] - 1),
    "note": "공식 코드와 AlgoPerf 제출은 (k+1)^r(일반 거듭제곱)이고 논문 식 20은 계승 거듭제곱이다. 둘은 근사적으로만 같다",
}

# ---------------------------------------------------------------- V12 메모리 산술과 train/eval 전환의 반올림 누적
N = 124e6  # GPT-2 124M
def gb(n_buf, bytes_=4): return n_buf * N * bytes_ / 1e9
R["V12_memory_and_roundtrip"] = {
    "buffers_AdamW(theta,m,v)": 3, "buffers_SF-AdamW(p=y|x, z, v)": 3, "buffers_SF-AdamW_with_inner_momentum(ScheduleFree+; official code option)": 4,
    "buffers_SF-AdamWReference(x,y,z,v)": 4,
    "fp32_GB_for_124M_params_3buffers": round(gb(3), 3), "fp32_GB_4buffers": round(gb(4), 3),
}
# train()/eval() 왕복: y -> x -> y 를 1000번 반복했을 때 fp32, fp16에서 y의 누적 오차(z는 고정)
def roundtrip(dtype, beta=0.9, n=1000, size=100000):
    r_ = np.random.RandomState(1)
    z = r_.randn(size).astype(dtype); y0 = (z + 0.1 * r_.randn(size)).astype(dtype); y = y0.copy()
    for _ in range(n):
        x = y + dtype(1 - 1 / beta) * (z - y)       # eval(): lerp weight 1-1/beta
        y = x + dtype(1 - beta) * (z - x)           # train(): lerp weight 1-beta
    return float(np.abs(y.astype(np.float64) - y0.astype(np.float64)).max())


R["V12_memory_and_roundtrip"]["roundtrip_1000x_max_abs_drift_float32"] = roundtrip(np.float32)
R["V12_memory_and_roundtrip"]["roundtrip_1000x_max_abs_drift_float16"] = roundtrip(np.float16)
R["V12_memory_and_roundtrip"]["roundtrip_note"] = "체크포인트 저장과 평가마다 y<->x를 바꾸므로 저정밀 매개변수 버퍼에서는 반올림이 쌓일 수 있다(공식 README도 fp16 캐시를 경고). 여기서는 z 고정, 1000회 왕복"

# ---------------------------------------------------------------- V13 NanoGPT 표(G.7)의 토큰 산술
seq_per_step = 12 * 40 * 16  # 장치당 배치 12 x GPU 40 x 갱신 빈도 16
R["V13_nanogpt_table_arithmetic"] = {
    "sequences_per_step_if_product(12 x 40 x 16)": seq_per_step,
    "tokens_per_step_block1024": seq_per_step * 1024, "tokens_per_step_512": seq_per_step * 512,
    "nanoGPT_default_sequences_per_step(12 x 40 accum)": 480, "nanoGPT_default_tokens_per_step": 480 * 1024,
    "tokens_total_if_600k_iters_default": 480 * 1024 * 600000, "tokens_total_if_product_block1024": seq_per_step * 1024 * 600000,
    "tokens_per_param_default(124M)": round(480 * 1024 * 600000 / 124e6, 0), "tokens_per_param_product(124M)": round(seq_per_step * 1024 * 600000 / 124e6, 0),
    "note": "표 G.7의 배치 관련 행(장치당 12, GPU 40, 갱신 빈도 16, 토큰/샘플 512, 블록 1024)에서 실제 스텝당 토큰을 확정할 수 없다. 'Max Iters 600,000'과 손실 2.85는 nanoGPT 기본 설정과 같다",
}

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
print("wrote", OUT)
for k, v in R.items():
    print(k)
