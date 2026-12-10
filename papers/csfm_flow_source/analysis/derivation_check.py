"""CSFM (arXiv:2602.05951) 식 검산. 정수·유리수 산술, sympy 기호 계산, 고정 격자 구적법만 쓴다(시뮬레이션·학습 없음).

검사
  D1  식 6·18(근사 오차 + 내재 분산) 분해를 유한 결합에서 유리수로 정확히 확인
  D2  C를 조건으로 한 내재 분산 E[Var(Δ|X_t,C)]는 원천의 평균 이동 μ(c)에 대해 정확히 불변,
      C를 조건으로 하지 않은 E[Var(Δ|X_t)](식 6, 그림 7의 추정량)은 변한다
  D3  가우시안 쌍: E[Var(Δ|X_t,C)] = σ²s²/((1-t)²σ²+t²s²), t~U(0,1)에서 (π/2)σs, 연속 방정식·주변 속도장
  D4  σ→0 붕괴: 내재 분산 → 0, 그러나 속도장 기울기 1/t, 흐름 지도 야코비안 s/σ → ∞
  D5  식 9(VarReg) = ½(σ²-1-ln σ²), μ 기울기 0 / 표준 KL의 μ 기울기 = μ, 이상화된 균형 σ*
실행: python3 -I analysis/derivation_check.py  -> derivation_results.json
"""
import json
import math
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import numpy as np
import sympy as sp

OUT = Path(__file__).resolve().parent / "derivation_results.json"
res = {}


# ---------------------------------------------------------------- D1, D2: 유한 결합, 정확한 유리수
def build(shifts, t=F(1, 2)):
    """조건 c in {a,b} 균등. X0|c = base0 + shift[c] (균등 두 점), X1|c 는 서로 다른 두 점(균등), X0 ⊥ X1 | c."""
    base0 = [F(0), F(2)]
    x1 = {"a": [F(0), F(2)], "b": [F(4), F(6)]}
    atoms = []  # (c, x0, x1, weight)
    for c in ("a", "b"):
        for a0, b1 in product(base0, x1[c]):
            atoms.append((c, a0 + shifts[c], b1, F(1, 2) * F(1, 2) * F(1, 2)))
    rows = []
    for c, a0, b1, w in atoms:
        rows.append((c, (1 - t) * a0 + t * b1, b1 - a0, w))  # (c, Xt, Δ, w)
    return rows


def cond_moments(rows, key):
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    out = {}
    for k, g in groups.items():
        W = sum(r[3] for r in g)
        m = sum(r[3] * r[2] for r in g) / W
        v = sum(r[3] * (r[2] - m) ** 2 for r in g) / W
        out[k] = (W, m, v)
    return out


def intrinsic(rows, key):
    mom = cond_moments(rows, key)
    return sum(W * v for W, m, v in mom.values())


def fm_loss(rows, vfun):
    return sum(r[3] * (vfun(r) - r[2]) ** 2 for r in rows)


rows0 = build({"a": F(0), "b": F(0)})  # 고정 원천 (두 조건이 같은 원천)
rows1 = build({"a": F(0), "b": F(4)})  # 조건별 평균 이동(원천이 X1 쪽으로)
d1 = {}
for name, rows in (("fixed_source", rows0), ("shifted_source", rows1)):
    mom_x = cond_moments(rows, lambda r: r[1])  # Xt만 조건
    mom_xc = cond_moments(rows, lambda r: (r[0], r[1]))  # (C, Xt) 조건
    u_x = {k: v[1] for k, v in mom_x.items()}
    u_xc = {k: v[1] for k, v in mom_xc.items()}
    # 임의의 속도장 v(x) (유리수 표): Xt 값마다 정해진 값
    xs = sorted(u_x)
    vtab = {x: F(i * 3 - 5, 7) for i, x in enumerate(xs)}
    L = fm_loss(rows, lambda r: vtab[r[1]])
    approx = sum(r[3] * (vtab[r[1]] - u_x[r[1]]) ** 2 for r in rows)
    iv = intrinsic(rows, lambda r: r[1])
    # 조건부 버전: v(x, c) 임의 표
    keys = sorted(u_xc)
    vtab2 = {k: F(i * 5 - 9, 11) for i, k in enumerate(keys)}
    L2 = fm_loss(rows, lambda r: vtab2[(r[0], r[1])])
    approx2 = sum(r[3] * (vtab2[(r[0], r[1])] - u_xc[(r[0], r[1])]) ** 2 for r in rows)
    iv2 = intrinsic(rows, lambda r: (r[0], r[1]))
    d1[name] = {
        "n_distinct_Xt": len(xs),
        "L_FM": str(L), "approx_plus_intrinsic": str(approx + iv), "exact_equal": L == approx + iv,
        "intrinsic_Var(Δ|Xt)": str(iv), "intrinsic_float": float(iv),
        "cond_L_FM": str(L2), "cond_approx_plus_intrinsic": str(approx2 + iv2), "cond_exact_equal": L2 == approx2 + iv2,
        "intrinsic_Var(Δ|Xt,C)": str(iv2), "intrinsic_cond_float": float(iv2),
    }
res["D1_decomposition"] = d1
res["D2_shift_invariance"] = {
    "Var(Δ|Xt,C) fixed vs shifted": [str(intrinsic(rows0, lambda r: (r[0], r[1]))), str(intrinsic(rows1, lambda r: (r[0], r[1])))],
    "Var(Δ|Xt,C) invariant": intrinsic(rows0, lambda r: (r[0], r[1])) == intrinsic(rows1, lambda r: (r[0], r[1])),
    "Var(Δ|Xt) fixed vs shifted": [str(intrinsic(rows0, lambda r: r[1])), str(intrinsic(rows1, lambda r: r[1]))],
    "Var(Δ|Xt) changes": intrinsic(rows0, lambda r: r[1]) != intrinsic(rows1, lambda r: r[1]),
    "note": "t=1/2, 조건 2개, 원천 2점, X1 2점(a:{0,2}, b:{4,6}). 이동 shift_b=4는 X0|b를 {4,6}으로 옮긴다.",
}

# ---------------------------------------------------------------- D3: 가우시안 쌍(기호)
sg, s_, t, x, mu, m = sp.symbols("sigma s t x mu m", positive=True)
a = 1 - t
V = a**2 * sg**2 + t**2 * s_**2
mean_t = a * mu + t * m
cov = t * s_**2 - a * sg**2  # Cov(Δ, X_t)
iv_expr = sp.simplify((sg**2 + s_**2) - cov**2 / V)
target = sg**2 * s_**2 / V
d3 = {"intrinsic_closed_form_ok": sp.simplify(iv_expr - target) == 0}
# 주변 속도장 u_t(x) = (m-mu) + (cov/V)(x-mean_t) 와 연속 방정식
u = (m - mu) + cov / V * (x - mean_t)
p = sp.exp(-(x - mean_t) ** 2 / (2 * V)) / sp.sqrt(2 * sp.pi * V)
cont = sp.simplify(sp.diff(p, t) + sp.diff(p * u, x))
d3["continuity_residual"] = str(cont)
d3["u_equals_dlogsd"] = sp.simplify(cov / V - sp.diff(V, t) / (2 * V)) == 0
d3["p_t0_is_source"] = sp.simplify(V.subs(t, 0) - sg**2) == 0 and sp.simplify(mean_t.subs(t, 0) - mu) == 0
d3["p_t1_is_target"] = sp.simplify(V.subs(t, 1) - s_**2) == 0 and sp.simplify(mean_t.subs(t, 1) - m) == 0
# 균등 t 평균
try:
    integ = sp.integrate(target.subs({sg: 1, s_: sp.Rational(3, 10)}), (t, 0, 1))
    d3["sympy_integral_sigma1_s0.3"] = float(sp.N(integ))
except Exception as e:  # pragma: no cover
    d3["sympy_integral_sigma1_s0.3"] = f"failed: {e}"
xg, wg = np.polynomial.legendre.leggauss(400)
tg = 0.5 * (xg + 1)
wg = 0.5 * wg
grid = []
for sig, s in [(1.0, 0.3), (1.0, 1.0), (0.5, 0.3), (0.1, 0.3), (0.01, 0.3), (2.0, 0.5)]:
    iv_t = sig**2 * s**2 / ((1 - tg) ** 2 * sig**2 + tg**2 * s**2)
    val = float(np.sum(wg * iv_t))
    grid.append({"sigma": sig, "s": s, "E_t_intrinsic": val, "pi_over_2_sigma_s": math.pi / 2 * sig * s,
                 "abs_err": abs(val - math.pi / 2 * sig * s)})
d3["uniform_t_average_grid"] = grid
res["D3_gaussian_pair"] = d3

# ---------------------------------------------------------------- D4: 붕괴
tab = []
s0 = 0.3
for sig in (1.0, 0.5, 0.1, 0.01, 0.001):
    row = {"sigma": sig, "E_t_intrinsic": math.pi / 2 * sig * s0}
    for tt in (0.01, 0.1, 0.5):
        k = (tt * s0**2 - (1 - tt) * sig**2) / ((1 - tt) ** 2 * sig**2 + tt**2 * s0**2)
        row[f"slope_k(t={tt})"] = k
    row["flow_map_jacobian_t1"] = s0 / sig  # sqrt(Var_1)/sigma
    row["1/t_at_0.01"] = 100.0
    tab.append(row)
res["D4_collapse"] = {"s": s0, "rows": tab,
                      "note": "σ→0이면 손실의 내재 항은 0으로 가지만 t→0 근방 기울기 k(t)→1/t, 흐름 지도 야코비안 s/σ→∞라 ODE가 점질량에서 출발하지 못한다."}

# ---------------------------------------------------------------- D5: VarReg
sgp = sp.symbols("sigma", positive=True)
mu_s = sp.symbols("mu", real=True)
kl_var = sp.Rational(1, 2) * (sgp**2 - 1 - sp.log(sgp**2))  # KL(N(mu,σ²) || N(mu,1))
kl_std = sp.Rational(1, 2) * (sgp**2 + mu_s**2 - 1 - sp.log(sgp**2))  # KL(N(mu,σ²) || N(0,1))
# 해석적 KL 정의에서 직접 유도: ∫ N(x;mu,σ²)[ln N(x;mu,σ²) - ln N(x;m2,1)]
x_ = sp.symbols("x", real=True)
m2 = sp.symbols("m2", real=True)
ln_ratio = (-(x_ - mu_s) ** 2 / (2 * sgp**2) - sp.log(sgp)) - (-(x_ - m2) ** 2 / 2)
kl_gen = sp.simplify(sp.integrate(ln_ratio * sp.exp(-(x_ - mu_s) ** 2 / (2 * sgp**2)) / (sp.sqrt(2 * sp.pi) * sgp),
                                  (x_, -sp.oo, sp.oo), conds="none"))
d5 = {
    "KL_var_formula_ok": sp.simplify(kl_gen.subs(m2, mu_s) - kl_var) == 0,
    "KL_std_formula_ok": sp.simplify(kl_gen.subs(m2, 0) - kl_std) == 0,
    "dKLvar_dmu": str(sp.diff(kl_var, mu_s)),
    "dKLstd_dmu": str(sp.diff(kl_std, mu_s)),
    "dKL_dsigma": str(sp.simplify(sp.diff(kl_var, sgp))),
}
# 이상화된 균형: 원소 평균 FM 내재 항 (π/2)sσ (근사 오차 0 가정) + λ·½(σ²-1-lnσ²) 의 σ 극소점
lam = 5.0
eq = []
for s in (0.1, 0.3, 0.5, 1.0, 2.0, 3.0):
    b = math.pi * s / (2 * lam)
    sig_star = (-b + math.sqrt(b * b + 4)) / 2
    # 수치 확인: 목적 함수의 격자 최솟값
    grid_s = np.linspace(0.05, 2.0, 3901)
    obj = math.pi / 2 * s * grid_s + lam * 0.5 * (grid_s**2 - 1 - np.log(grid_s**2))
    eq.append({"s": s, "lambda": lam, "sigma_star_closed": sig_star, "sigma_star_grid": float(grid_s[np.argmin(obj)])})
d5["idealized_equilibrium"] = eq
d5["assumptions"] = "i) 속도망이 완벽(근사 오차 0), ii) X1|c가 등방 가우시안 표준편차 s, X0|c 등방 σ, iii) t~U(0,1)(코드 config는 시간 이동을 쓰므로 가중이 다름), iv) FM·KL 모두 원소 평균(코드 reduction=mean)."
res["D5_varreg"] = d5

# ---------------------------------------------------------------- D6: 공식 config의 시간 이동(논문 본문에는 없음)
alpha = math.sqrt(196608 / 4096)  # train_t2i.py: sqrt(shift_dim/shift_base), 768*16*16 = 196608
tau = tg
t_shift = alpha * tau / (1 + (alpha - 1) * tau)
d6 = {"alpha": alpha, "rows": []}
for sig, s in [(1.0, 0.3), (0.5, 0.3), (0.1, 0.3), (1.0, 1.0)]:
    g = lambda tt: sig**2 * s**2 / ((1 - tt) ** 2 * sig**2 + tt**2 * s**2)
    d6["rows"].append({"sigma": sig, "s": s, "E_uniform_t": float(np.sum(wg * g(tg))), "E_shifted_t": float(np.sum(wg * g(t_shift))),
                       "ratio_shifted_over_uniform": float(np.sum(wg * g(t_shift)) / np.sum(wg * g(tg)))})
d6["note"] = "코드는 t' = α t/(1+(α-1)t), α≥1(t=0이 원천, t=1이 데이터)을 학습·샘플링에 쓴다. 질량이 데이터 쪽(t→1)으로 몰려 내재 분산이 σ²에 가까운 구간의 가중이 커진다."
res["D6_time_shift"] = d6

OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print("D1 exact:", d1["fixed_source"]["exact_equal"], d1["fixed_source"]["cond_exact_equal"],
      d1["shifted_source"]["exact_equal"], d1["shifted_source"]["cond_exact_equal"])
print("D2:", res["D2_shift_invariance"])
print("D3 closed form:", d3["intrinsic_closed_form_ok"], "continuity:", d3["continuity_residual"],
      "max grid err:", max(g["abs_err"] for g in grid))
print("D5:", {k: d5[k] for k in ("KL_var_formula_ok", "KL_std_formula_ok", "dKLvar_dmu", "dKLstd_dmu")})
print("D6:", [(r["sigma"], r["s"], round(r["ratio_shifted_over_uniform"],2)) for r in d6["rows"]], "alpha", round(alpha,3))
print("wrote", OUT)
