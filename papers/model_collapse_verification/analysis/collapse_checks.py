"""논문 정리 3.1·4.1(1차원 가우시안 도구 A.1·A.2)을 결정적 수치로 검산한다.

몬테카를로 없음. 사용하는 것은 절단 정규 모멘트의 닫힌 식, 에르미트 구적, 격자 위 밀도 전파뿐이다.
표기: 오차 e = (추정값 - 참값)/sigma, 필터 구간은 y-공간에서 [delta-w, delta+w],
delta = v_j^T(theta_c - theta*)/sigma(검증기 편향의 j축 성분), w = (r + sigma_c)/sigma.
"""
import json, sys, os
import numpy as np
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tn import moments, gh

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "collapse_checks_results.json")
res = {}
XQ, WQ = gh(120)


def one_step_mse(delta, w, n0, n1):
    """식 15의 정확한 값(구적). 방향 하나, sigma=1. e1 ~ N(0, 1/n0)."""
    e = XQ / np.sqrt(n0)
    m1, m2, _ = moments(delta - w - e, delta + w - e)
    syn = np.sum(WQ * m2) / n1
    ver = np.sum(WQ * (m1 + e) ** 2)
    return syn + ver, syn, ver


def one_step_approx(delta, w, n0, n1):
    """식 13의 선도항 m2/n1 + m1^2 + (m2^2 + m1 m3)/n0."""
    m1, m2, m3 = moments(delta - w, delta + w)
    return m2 / n1 + m1**2 + (m2**2 + m1 * m3) / n0


# ---- A. 식 13 근사의 정확도 (n0 = 100) ----
rows = []
for w in (0.5, 1.0, 1.5):
    for delta in (0.0, 0.05, 0.1, 0.2, 0.3):
        for n1 in (100, 800, 10**6):
            ex, syn, ver = one_step_mse(delta, w, 100, n1)
            ap = one_step_approx(delta, w, 100, n1)
            rows.append(dict(w=w, delta=delta, n1=n1, exact=ex, approx=ap, rel_err=(ap - ex) / ex,
                             mse0=1 / 100, ratio_exact=ex * 100))
res["A_one_step_accuracy"] = rows
res["A_max_abs_rel_err"] = float(max(abs(r["rel_err"]) for r in rows))
res["A_max_abs_rel_err_n0_100_w_ge_1"] = float(max(abs(r["rel_err"]) for r in rows if r["w"] >= 1.0))

# ---- B. 수축 상수 rho: sup_x v(x) = Var(Z | |Z| < (beta-alpha)/2), 논문 인쇄 식은 |(alpha+beta)/2| ----
ws = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
rb = []
xs = np.linspace(-6, 6, 4001)
for w in ws:
    _, v, _ = moments(w * 0 - w - xs + 0, w - xs + 0)   # delta=0, 구간 [-w-x, w-x]
    rho_num = float(np.max(v))
    rho_formula = float(moments(-w, w)[1])
    rb.append(dict(w=w, accept_rate_at_center=float(norm.cdf(w) - norm.cdf(-w)), rho_grid_max=rho_num, rho_halfwidth_formula=rho_formula,
                   argmax_x=float(xs[int(np.argmax(v))]), one_minus_rho2=1 - rho_formula**2,
                   plateau_const=rho_formula / (1 - rho_formula**2)))
res["B_rho"] = rb
# 인쇄 식 |(alpha+beta)/2| 를 그대로 쓰면: 구간이 원점 대칭(alpha+beta=0)일 때 0이라 상수가 될 수 없다
res["B_printed_rho_symmetric_interval"] = "Var(Z | |Z|<0)=0 (alpha+beta=0이면 정의 불가)"

# ---- C. 반복 재귀: 격자 밀도 전파 (e' ~ N(T(e), v(e)/n), 평균의 정규 근사) ----
G = np.linspace(-4, 4, 1601)
dG = G[1] - G[0]


def build_kernel(delta, w, n):
    m1, m2, _ = moments(delta - w - G, delta + w - G)
    T = G + m1
    sd = np.sqrt(m2 / n)
    K = norm.pdf((G[None, :] - T[:, None]) / sd[:, None]) / sd[:, None]
    K *= dG
    K /= K.sum(axis=1, keepdims=True)
    return K, m2


def run(delta, w, n0, nsched):
    p = norm.pdf(G * np.sqrt(n0)) * np.sqrt(n0)
    p = p / p.sum()
    mse = [float(np.sum(p * G**2))]
    dist_c = [float(np.sum(p * (G - delta) ** 2))]
    for n in nsched:
        K, _ = build_kernel(delta, w, n)
        p = p @ K
        p /= p.sum()
        mse.append(float(np.sum(p * G**2)))
        dist_c.append(float(np.sum(p * (G - delta) ** 2)))
    return np.array(mse), np.array(dist_c)


def bound7(rho, V0, nsched):
    out = [V0]
    for k in range(1, len(nsched) + 1):
        # 식 7: 합은 j = 0..k-1, 항은 rho^(2(k-j)-1) / n_j (nsched[j]는 j번째 합성 라운드의 남은 표본 수)
        out.append(rho ** (2 * k) * V0 + sum(rho ** (2 * (k - j) - 1) / nsched[j] for j in range(0, k)))
    return np.array(out)


K = 60
n0 = 100
traj = {}
for name, nsched in (("n_const_100", [100] * K), ("n_const_800", [800] * K),
                     ("n_linear_100_5500", list(np.linspace(100, 5500, K).astype(int)))):
    for w in (0.5, 1.0, 1.5):
        rho = float(moments(-w, w)[1])
        for delta in (0.0, 0.05, 0.1, 0.2, 0.5):
            mse, dc = run(delta, w, n0, nsched)
            b = bound7(rho, dc[0], nsched)
            traj[f"{name}|w={w}|delta={delta}"] = dict(
                mse_k=[float(x) for x in mse[::5]] + [float(mse[-1])], mse_all=[float(x) for x in mse],
                dist_c_final=float(dc[-1]), mse_final=float(mse[-1]), mse_min=float(mse.min()),
                k_at_min=int(mse.argmin()), mse0=1 / n0, delta_sq=delta**2,
                bound7_holds_all_k=bool(np.all(dc <= b + 1e-12)),
                bound7_final=float(b[-1]), rho=rho,
                tightness_final=float(dc[-1] / b[-1]))
res["C_iterative"] = traj
# 비필터 기준선: 랜덤워크 정확해 E e_k^2 = 1/n0 + sum 1/n_j
res["C_unfiltered_exact"] = {name: float(1 / n0 + np.sum(1 / np.array(ns)))
                             for name, ns in (("n_const_100", [100] * K), ("n_const_800", [800] * K),
                                               ("n_linear_100_5500", list(np.linspace(100, 5500, K).astype(int))))}

# ---- D. 장기 개선 조건: delta^2 < 1/n0 (방향별), p차원은 Delta^2 < p/n0 ----
res["D_long_run_improvement_threshold"] = dict(per_direction_delta=1 / np.sqrt(n0),
                                               p8_total_Delta=float(np.sqrt(8 / n0)))

# ---- E. 한 단계 개선 영역(그림 3a 대응): p=8, n0=100, n1=800, Delta 총 편향을 8축에 균등 분배 ----
p, n0f = 8, 100
Ds = np.round(np.arange(0.0, 0.701, 0.05), 3)
Rs = [0.1, 0.2, 0.3, 0.4, 0.5]
land = {}
for sc in (0.0, float(np.sqrt(2 / np.pi))):
    for mode in ("n1_retained_800", "n1_generated_800"):
        grid = []
        for r in Rs:
            w = r + sc
            row = []
            for D in Ds:
                d = D / np.sqrt(p)
                if mode == "n1_retained_800":
                    n1 = 800
                else:
                    acc = norm.cdf(d + w) - norm.cdf(d - w)
                    n1 = 800 * acc
                mse1 = p * one_step_mse(d, w, n0f, n1)[0]
                row.append(float(-0.5 * np.log(mse1 / (p / n0f))))  # 논문 그림 3a와 같은 부호: log(||e0||/||e1||), 양수가 개선
            grid.append(row)
        # 손익분기 Delta (log ratio = 0 부호 변화)
        be = []
        for r, row in zip(Rs, grid):
            a = np.array(row)
            idx = np.where(a < 0)[0]
            be.append(None if len(idx) == 0 else float(np.interp(0, [a[idx[0]], a[idx[0] - 1]], [Ds[idx[0]], Ds[idx[0] - 1]])) if idx[0] > 0 else 0.0)
        land[f"sigma_c={sc:.3f}|{mode}"] = dict(rs=Rs, deltas=[float(x) for x in Ds], log_ratio=grid, breakeven_Delta=be)
res["E_one_step_landscape"] = land

# ---- F. 무한 표본(n1->inf)에서 한 단계 이득 인자: m2^2 (편향 0). 반복 k단계는 m2^(2k) ----
res["F_one_step_factor_unbiased"] = {str(w): dict(m2=float(moments(-w, w)[1]), factor_one_step=float(moments(-w, w)[1] ** 2)) for w in (0.25, 0.5, 1, 1.5, 2)}

json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
print("saved", OUT)
