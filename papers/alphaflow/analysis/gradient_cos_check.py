"""그림 2a의 '궤적 FM 항과 궤적 일관성 항의 기울기 음의 상관'을 닫힌 식 장에서 구적(quadrature)으로 확인.

1차원 가우시안 자료 x~N(m,s^2), 잡음 e~N(0,1), 경로 z_t=(1-t)x+t e. 이때 주변 속도 v(z,t), 평균 속도 u(z,r,t),
D = d/dt u = v u_z + u_t 가 모두 닫힌 식이다. 함수 공간(표 형태 모델)의 기울기는 점별 a = u_th - v, b = (t-r) D(u_th) 이고
(TFM 기울기 ∝ a, TCc 기울기 ∝ b, 같은 J), cos = <a,b>_p / (|a|_p |b|_p).
측도 p: (t,r)은 로짓정규(-0.4,1.0) 두 뽑기의 (max,min), z는 N((1-t)m, sigma_t^2).
구적은 격자 + Gauss-Hermite이고 무작위 표본이 없다(몬테카를로 아님).
"""
import json
import numpy as np
import sympy as sp

m, s = 0.7, 0.4
z, r, t = sp.symbols("z r t", real=True)
mu_t = (1 - t) * m
sig2 = lambda tt: (1 - tt) ** 2 * s ** 2 + tt ** 2
sig_t, sig_r = sp.sqrt(sig2(t)), sp.sqrt(sig2(r))
v = -m + (t - (1 - t) * s ** 2) / sig2(t) * (z - mu_t)           # E[e - x | z_t = z]
z_r = (1 - r) * m + sig_r / sig_t * (z - mu_t)                    # 정확한 흐름 사상
u = (z - z_r) / (t - r)
D = sp.diff(u, t) + v * sp.diff(u, z)                             # 식 8 (접선 (v,0,1))
Dv = sp.diff(v, t) + v * sp.diff(v, z)                            # v 자체의 전미분 (r 무관)

# 항등식 u = v - (t-r) D 를 격자에서 확인
f_u, f_v, f_D, f_Dv = (sp.lambdify((z, r, t), e, "numpy") for e in (u, v, D, Dv))
res = {}
rng_pts = [(0.3, 0.1, 0.8), (-0.5, 0.0, 0.5), (1.1, 0.4, 0.9), (0.2, 0.7, 0.75)]
res["identity_u_eq_v_minus_tauD_max_abs"] = float(max(abs(f_u(a, b, c) - (f_v(a, b, c) - (c - b) * f_D(a, b, c))) for a, b, c in rng_pts))

# ---- 측도 p(r<t)와 z의 Gauss-Hermite
def logitnorm_pdf(x, loc=-0.4, sc=1.0):
    lx = np.log(x / (1 - x))
    return np.exp(-0.5 * ((lx - loc) / sc) ** 2) / (sc * np.sqrt(2 * np.pi)) / (x * (1 - x))

n = 160
g = (np.arange(n) + 0.5) / n                       # 중점 격자
Tt, Rr = np.meshgrid(g, g, indexing="ij")
mask = Rr < Tt - 1e-9
w_tr = 2 * logitnorm_pdf(Tt) * logitnorm_pdf(Rr) * mask / n ** 2     # (max,min)의 밀도 2 f(t) f(r), r<t
w_tr = w_tr / w_tr.sum()
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(40)
gh_w = gh_w / gh_w.sum()

T = Tt[mask]; Rv = Rr[mask]; W = w_tr[mask]
sd = np.sqrt(sig2(T))
mean_z = (1 - T) * m

def moments(blend=None, scale=None):
    """u_th = (1-lam) u* + lam v  (blend=lam)  또는  u_th = scale * u*."""
    A2 = B2 = AB = 0.0
    for xk, wk in zip(gh_x, gh_w):
        Z = mean_z + sd * xk
        us, vv, Ds, Dvv = f_u(Z, Rv, T), f_v(Z, Rv, T), f_D(Z, Rv, T), f_Dv(Z, Rv, T)
        tau = T - Rv
        if blend is not None:
            u_th = (1 - blend) * us + blend * vv
            D_th = (1 - blend) * Ds + blend * Dvv
        else:
            u_th = scale * us
            D_th = scale * Ds
        a = u_th - vv
        b = tau * D_th
        A2 += wk * np.sum(W * a * a); B2 += wk * np.sum(W * b * b); AB += wk * np.sum(W * a * b)
    return AB / np.sqrt(A2 * B2) if A2 > 0 and B2 > 0 else float("nan"), np.sqrt(A2), np.sqrt(B2)

out = {"blend_lambda": [], "scale_mu": []}
for lam in (0.0, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
    c, na, nb = moments(blend=lam)
    out["blend_lambda"].append({"lambda": lam, "cos": float(c), "norm_a": float(na), "norm_b": float(nb)})
for mu in (0.5, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5):
    c, na, nb = moments(scale=mu)
    out["scale_mu"].append({"mu": mu, "cos": float(c), "norm_a": float(na), "norm_b": float(nb)})
res.update(out)
res["setup"] = {"m": m, "s": s, "t_r_measure": "logitnorm(-0.4,1.0) max/min, r<t only", "grid": n, "gauss_hermite_nodes": 40}
res["note"] = ("u_th=u*(μ=1,λ=0)에서 cos=-1 (정확히 a=-b). 최적 근방의 양쪽(μ=0.9,1.1)에서도 강한 음수. "
               "블렌드 λ가 커져 u_th가 v에 가까워질수록 a→0이라 cos의 부호는 D*와 Dv의 정렬에 따른다. "
               "여기의 cos는 평균 기울기(표 형태 모델, 배치 잡음 없음)이고, 실제 배치 기울기는 v_t 의 조건부 분산 때문에 0쪽으로 희석된다.")
json.dump(res, open("gradient_cos_results.json", "w"), indent=1)
print(json.dumps(res, indent=1)[:2500])
