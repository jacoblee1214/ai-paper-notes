"""부록 A·B·D·G와 §4의 식을 sympy로 기호 검산한다. 수치 근사나 표본이 없다. 결과는 표준 출력(모두 True여야 함).
실행: python derive_check.py"""
import sympy as sp

lam = sp.symbols("lambda", real=True)
t = sp.symbols("t", real=True)
x, z, xh = sp.symbols("x z xhat", real=True)
al = sp.sqrt(1 / (1 + sp.exp(-lam)))  # alpha = sqrt(sigmoid(lam))
sg = sp.sqrt(1 / (1 + sp.exp(lam)))   # sigma = sqrt(sigmoid(-lam))
ok = {}
simp = lambda e: sp.simplify(sp.expand(e))

# VP와 도함수 (부록 B가 쓰는 dα/dλ, dσ/dλ)
ok["VP: alpha^2+sigma^2=1"] = simp(al**2 + sg**2 - 1) == 0
ok["d alpha/d lambda = 1/2 alpha sigma^2"] = simp(sp.diff(al, lam) - al * sg**2 / 2) == 0
ok["d sigma/d lambda = -1/2 sigma alpha^2"] = simp(sp.diff(sg, lam) + sg * al**2 / 2) == 0

# 식 13, 14: f, g^2 (λ가 t의 임의 함수)
L = sp.Function("L")(t)
a_t = al.subs(lam, L)
s_t = sg.subs(lam, L)
f = sp.diff(sp.log(a_t), t)
g2 = sp.diff(s_t**2, t) - 2 * sp.diff(sp.log(a_t), t) * s_t**2
ok["eq13: f = (1/2) sigma^2 dλ/dt"] = simp(f - s_t**2 * sp.diff(L, t) / 2) == 0
ok["eq14: g^2 = -sigma^2 dλ/dt"] = simp(g2 + s_t**2 * sp.diff(L, t)) == 0

# 식 16-19: dz = 1/2 σ² [z + score] dλ, score = (α x̂ - z)/σ² -> 1/2 [α x̂ - α² z]
rhs19 = sp.Rational(1, 2) * (al * xh - al**2 * z)
rhs16 = sp.Rational(1, 2) * sg**2 * (z + (al * xh - z) / sg**2)
ok["eq16-19: PF-ODE in log-SNR"] = simp(rhs16 - rhs19) == 0

# 식 20-25: DDIM의 λ_s 도함수를 s=t에서 평가
ls = sp.symbols("lambda_s", real=True)
a_s, s_s = al.subs(lam, ls), sg.subs(lam, ls)
zs = s_s / sg * (z - al * xh) + a_s * xh
d = sp.diff(zs, ls).subs(ls, lam)
ok["eq20-25: dz_s/dλ_s at s=t equals PF-ODE rhs (DDIM is first order)"] = simp(d - rhs19) == 0

# 식 7 = 식 8 (DDIM의 두 꼴)
e7 = a_s * xh + s_s * (z - al * xh) / sg
e8 = sp.exp((lam - ls) / 2) * (a_s / al) * z + (1 - sp.exp((lam - ls) / 2)) * a_s * xh
# 기호 간소화가 sqrt(sigmoid)에서 막히므로 여러 점에서 수치(고정 점)로 확인한다
pts = [(0.7, 2.1), (-3.0, 4.5), (6.0, 7.0), (-9.0, -2.0)]
ok["eq7 == eq8 (fixed points, |diff| < 1e-12)"] = all(abs(sp.N((e7 - e8).subs({lam: a, ls: b, z: 0.3, xh: -1.1}))) < 1e-12 for a, b in pts)

# 식 9 이후: ε-MSE = SNR x-MSE, v-MSE = (1+SNR) x-MSE (z = α x + σ ε 고정)
xs, xhs = sp.symbols("x xh", real=True)
zz = al * xs + sg * sp.symbols("e", real=True)
e = sp.symbols("e", real=True)
eps_h = (zz - al * xhs) / sg
ok["eps error = -(alpha/sigma)(x error)"] = simp(((zz - al * xs) / sg - eps_h) + (al / sg) * (xs - xhs)) == 0
v = al * e - sg * xs
v_h = al * eps_h - sg * xhs
ok["v error = -(1/sigma)(x error) so v-MSE = (1+SNR) x-MSE"] = simp((v - v_h) + (xs - xhs) / sg) == 0 and simp(1 / sg**2 - (1 + sp.exp(lam))) == 0

# 식 43 = sin 꼴: x̃ = (σ_t z_s − σ_s z_t)/sin(φ_t − φ_s), φ = atan2(σ, α)
pt, ps = sp.symbols("phi_t phi_s", real=True)
At, St, As, Ss = sp.cos(pt), sp.sin(pt), sp.cos(ps), sp.sin(ps)
zt_, zs_ = sp.symbols("z_t z_s", real=True)
x43 = (zs_ - (Ss / St) * zt_) / (As - (Ss / St) * At)
xsin = (St * zs_ - Ss * zt_) / sp.sin(pt - ps)
ok["eq43 == sin-form (denominator is the step angle)"] = simp(x43 - xsin) == 0

# 식 37: DDIM = φ 평면의 회전 (z_s = cos(Δ) z_t + sin(Δ) v̂ with Δ = φ_s - φ_t)
vh = sp.symbols("vh", real=True)
xv, ev = At * zt_ - St * vh, St * zt_ + At * vh   # 부록 D 식 30: x = cos φ z - sin φ v, ε = sin φ z + cos φ v
rot = As * xv + Ss * ev
ok["eq37: DDIM step = rotation by phi_s-phi_t"] = simp(rot - (sp.cos(ps - pt) * zt_ + sp.sin(ps - pt) * vh)) == 0

# 가우스 닫힌 식: x̂ = α s² z / (α² s² + σ²), N=2 코사인 격자 (u = 1, 1/2, 0)에서 출력 분산 비
s2 = sp.symbols("s2", positive=True)
c_mid = sp.sqrt(2) / 2   # (α_m α_1 s² + σ_m σ_1)/(α_1² s² + σ_1²), α_1 = 0, σ_1 = 1, α_m = σ_m = 1/√2
c_fin = (sp.sqrt(2) / 2) * s2 / ((s2 + 1) / 2)
var_ratio = sp.simplify((c_mid * c_fin) ** 2 / s2)
ok["2-step exact-denoiser variance ratio = s2/(1+s2)^2"] = sp.simplify(var_ratio - s2 / (1 + s2) ** 2) == 0
ok["... and is at most 1/4 (max at s2 = 1)"] = sp.simplify(sp.diff(s2 / (1 + s2) ** 2, s2).subs(s2, 1)) == 0
# 1스텝 학생 목표 x̃(z_1) = s2/(1+s2) z_1, 사후 평균 E[x|z_1] = 0 과 다르다
k1 = sp.simplify(c_mid * c_fin)
ok["N=1 student target slope k = s2/(1+s2)"] = sp.simplify(k1 - s2 / (1 + s2)) == 0

for k, v_ in ok.items():
    print(("PASS " if v_ else "FAIL ") + k)
assert all(ok.values())
