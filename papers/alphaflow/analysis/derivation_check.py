"""AlphaFlow 식 유도 검산 (sympy + 작은 산술). 학습·시뮬레이션 없음.

S1 분해 식 6/10/11, S2 Theorem 1(세 항목 + CT 식 14), S3 z_s 부호, S4 적응 가중치 유도,
S5 시그모이드 스케줄의 실효 구간(알고리즘 2 대 공식 코드 get_ratio).
결과는 derivation_results.json.
"""
import json, math
import sympy as sp

R = {}

# ---------------------------------------------------------------- S1 분해 (식 6, 10, 11)
d = 3
u = sp.symbols("u0:3"); v = sp.symbols("v0:3"); D = sp.symbols("D0:3")
tau = sp.symbols("tau", positive=True)  # t - r
dot = lambda a, b: sum(x * y for x, y in zip(a, b))
L_MF = sum((u[i] - v[i] + tau * D[i]) ** 2 for i in range(d))
L_TFM = sum((u[i] - v[i]) ** 2 for i in range(d))
L_TCc = 2 * tau * dot(u, D)
C = -2 * tau * dot(v, D) + tau ** 2 * dot(D, D)
R["S1_identity_residual"] = str(sp.simplify(sp.expand(L_MF - (L_TFM + L_TCc + C))))
# 기울기(u에 대한, D는 stop-gradient): 상수 C는 사라진다
g_mf = [sp.diff(L_MF, u[i]) for i in range(d)]
g_sum = [sp.diff(L_TFM + L_TCc, u[i]) for i in range(d)]
R["S1_gradient_residual"] = [str(sp.simplify(a - b)) for a, b in zip(g_mf, g_sum)]
# 정류점: 기울기 0이면 두 항의 기울기는 정확히 반대 방향 (a = u - v, b = tau D)
a_vec = [u[i] - v[i] for i in range(d)]
b_vec = [tau * D[i] for i in range(d)]
stationary = {u[i]: v[i] - tau * D[i] for i in range(d)}
R["S1_at_stationary_a_plus_b"] = [str(sp.simplify((a_vec[i] + b_vec[i]).subs(stationary))) for i in range(d)]
R["S1_note"] = ("정류점(u = v - tau D)에서 TFM 기울기 2 J^T a 와 TCc 기울기 2 J^T b 는 a = -b 라서 같은 J에 대해 "
                "정확히 반대 방향(cos = -1). 음의 상관은 MeanFlow 정류점 근처의 항등식 결과이기도 하다.")

# ---------------------------------------------------------------- S2 Theorem 1
a_, t_, r_ = sp.symbols("alpha t r", positive=True)
ut, vt, Dt, Hh = sp.symbols("u_t v_t D_t H")  # u^-(z_t,r,t), v_t, du/dt, 2차 도함수 항
tauv = t_ - r_
# u^-(z_s, r, s), s = t - alpha*(t-r), z_s = z_t - (t-s) v : 테일러 전개 (D = v u_z + u_t)
Us = ut - a_ * tauv * Dt + sp.Rational(1, 2) * (a_ * tauv) ** 2 * Hh
target = a_ * vt + (1 - a_) * Us
res = ut - target                      # u = u^- 에서의 잔차
# (i) alpha = 1: 목표가 v_t
R["T1_alpha1_target_minus_v"] = str(sp.simplify(target.subs(a_, 1) - vt))
# (ii) alpha = 1/2 (shortcut): 가중 1/alpha = 2 이므로 L_SC = L_alpha / 2
R["T1_shortcut_weight"] = "L_alpha = (1/alpha)||.||^2 = 2||.||^2 at alpha=1/2, so L_SC = L_alpha/2"
# (iii) alpha -> 0: 값 L_alpha/alpha -> L_MF 이고 기울기 극한이 ∇L_MF
L_alpha = sp.expand(res ** 2 / a_)
R["T1_L_alpha_series"] = str(sp.simplify(sp.series(L_alpha, a_, 0, 2).removeO()))
# u 를 변수 U 로 두고(u^- 는 상수 취급) 기울기: d/dU (1/alpha)(U - target)^2
U = sp.symbols("U")
Lg = (U - target) ** 2 / a_
grad = sp.diff(Lg, U).subs(U, ut)  # = (2/alpha) * res
R["T1_grad_limit"] = str(sp.simplify(sp.limit(sp.simplify(grad), a_, 0)))
R["T1_grad_limit_expected_2(u-v+tau*D)"] = str(sp.simplify(2 * (ut - vt + tauv * Dt)))
R["T1_grad_first_order_correction"] = str(sp.simplify(sp.series(sp.simplify(grad), a_, 0, 2).removeO()))

# (iv) 식 14: 이산 CT. r=0, u(z,0,t)=(z-f)/t, alpha=Dt/t, v 는 같은 직선 경로의 조건부 속도
z_t, f_t, f_s, dtt, tt = sp.symbols("z_t f_t f_s Delta t", positive=True)
alpha_ct = dtt / tt
s_ = tt - dtt
z_s = z_t - dtt * vt
res_ct = (z_t - f_t) / tt - alpha_ct * vt - (1 - alpha_ct) * (z_s - f_s) / s_
R["T1_CT_residual"] = str(sp.simplify(res_ct))                         # (f_s - f_t)/t
R["T1_CT_weight"] = str(sp.simplify(res_ct ** 2 / alpha_ct * tt * dtt))  # (f_s-f_t)^2 * (t*Delta*..)
# 위 마지막 항 = ||f - f^-||^2 면 L_alpha = ||f-f^-||^2/(t*Delta)
R["T1_CT_note"] = ("정확히 L_alpha = ||f - f^-||^2/(t*Delta) (식 14). 정리 1의 'L_CTd = L_{alpha=delta}'는 가중치 1/(t Delta)와 "
                   "alpha = Delta/t 를 생략한 서술이다(증명 D.2는 둘 다 적음).")

# ---------------------------------------------------------------- S3 z_s 부호
x_, e_, ss = sp.symbols("x eps s")
zt_expr = (1 - t_) * x_ + t_ * e_
v_expr = e_ - x_
path_s = (1 - ss) * x_ + ss * e_
R["S3_minus_sign_on_path"] = str(sp.simplify((zt_expr - (t_ - ss) * v_expr) - path_s))
R["S3_plus_sign_on_path_residual"] = str(sp.simplify((zt_expr + (t_ - ss) * v_expr) - path_s))
R["S3_note"] = "정의 1의 z_s = z_t + (t-s) v 는 경로 위가 아니다. 알고리즘 1의 z_s = z_t - (t-s) v 가 맞다(부호 오탈자)."

# ---------------------------------------------------------------- S4 적응 가중치 (부록 G.2)
c = 1e-3
rows = []
for al in (1.0, 0.5, 0.1, 0.005):
    for L in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        exact = al / (L + al * c)           # 1/(L/alpha + c)
        paper = al / (L + c)                # 논문이 쓰는 근사
        rows.append({"alpha": al, "L_alpha": L, "ratio_paper_over_exact": paper / exact})
R["S4_exact_vs_paper_weight"] = rows
R["S4_note"] = ("1/(L_alpha/alpha + c) = alpha/(L_alpha + alpha*c) 이다. 논문의 alpha/(L+c)는 c를 alpha배 키운 것과 같아 "
                "L_alpha >> c 일 때만 같다.")
# 코드의 가중: 이산 표본에서 alpha / (mean((u-tgt)^2) + 1e-3), mean((u-tgt)^2) ~ alpha^2 * R2 (R2: MF 잔차의 원소 평균 제곱)
regime = []
for al in (1.0, 0.5, 0.1, 0.03, 0.005):
    for R2 in (0.01, 0.1, 1.0):
        regime.append({"alpha": al, "R2_assumed": R2, "alpha2_R2": al * al * R2,
                       "c_dominates(alpha2R2<c)": al * al * R2 < c})
R["S4_code_regime(assumption R2)"] = regime
R["S4_code_regime_note"] = ("공식 코드는 (u-tgt)^2 의 원소 평균(4x32x32=4096 평균)을 쓰고 이산 표본의 목표에는 1/alpha 가 없다. "
                            "이 크기는 약 alpha^2 R2 이므로 alpha<=0.03 근처에서는 c=1e-3 이 분모를 지배해 가중이 거의 alpha/c 로 고정될 수 있다"
                            "(R2는 로그가 없어 가정값, 정적 읽기 추정).")

# ---------------------------------------------------------------- S5 스케줄 (알고리즘 2 대 코드 get_ratio)
def alg2(k, ks, ke, gamma=25.0, eta=5e-3):
    if ke == ks:
        return 1.0 if k < ks else 0.0
    scale = 1.0 / (ke - ks)
    offset = -(ks + ke) / 2.0 / (ke - ks)
    x = (scale * k + offset) * gamma
    a = 1.0 - 1.0 / (1.0 + math.exp(-x))
    return 1.0 if a > 1 - eta else (0.0 if a < eta else a)

def code_ratio(k, ks, ke, gamma=25.0, eta=5e-3, init=1.0, end=0.0):
    if k < ks:
        cur = init
    elif k > ke:
        cur = end
    else:
        mid = ks + (ke - ks) / 2
        prog = (k - mid) / (ke - ks)
        cur = init + (end - init) * (1 / (1 + math.exp(-prog * gamma)))
    if cur < eta:
        cur = 0.0
    elif cur > 1 - eta:
        cur = 1.0
    return cur

max_diff = 0.0
for ks, ke in ((0, 400_000), (150_000, 250_000), (600_000, 1_000_000)):
    for k in range(0, 1_200_001, 5_000):
        if ke > ks:
            max_diff = max(max_diff, abs(alg2(k, ks, ke) - code_ratio(k, ks, ke)))
R["S5_alg2_vs_code_max_abs_diff"] = max_diff

half = math.log((1 - 5e-3) / 5e-3) / 25.0   # |progress| 가 이 값보다 작을 때 alpha 가 (eta, 1-eta)
R["S5_effective_half_width_fraction"] = half   # [ks,ke] 길이에 대한 비율의 절반
sched = []
rows_t2a = [("Sigmoid0K->100K", 0, 100_000, 400_000), ("Sigmoid50K->150K", 50_000, 150_000, 400_000),
            ("Sigmoid100K->200K", 100_000, 200_000, 400_000), ("Sigmoid150K->250K", 150_000, 250_000, 400_000),
            ("Sigmoid200K->200K", 200_000, 200_000, 400_000), ("Sigmoid0K->400K", 0, 400_000, 400_000),
            ("XL/2 (600K->1M, 총 1.2M)", 600_000, 1_000_000, 1_200_000),
            ("B/2 cfg (0->1.2M, 총 1.2M)", 0, 1_200_000, 1_200_000)]
for name, ks, ke, total in rows_t2a:
    w = (ke - ks) * half
    mid = (ks + ke) / 2
    lo, hi = mid - w, mid + w
    # 실제 단계 수로 확인: alpha==1 인 마지막 단계, alpha==0 인 첫 단계
    step = 1000
    last1 = max(k for k in range(0, total + 1, step) if code_ratio(k, ks, ke) == 1.0) if ks != ke else ks
    first0 = min(k for k in range(0, total + 1, step) if code_ratio(k, ks, ke) == 0.0) if ks != ke else ke
    sched.append({"name": name, "ks": ks, "ke": ke, "total": total,
                  "alpha1_until(step)": last1 if ks != ke else ks, "alpha0_from(step)": first0 if ks != ke else ke,
                  "transition_width(step)": (first0 - last1) if ks != ke else 0,
                  "frac_alpha1": last1 / total, "frac_transition": ((first0 - last1) / total) if ks != ke else 0.0,
                  "frac_alpha0": (total - first0) / total})
R["S5_effective_windows"] = sched
R["S5_note"] = ("γ=25, η=5e-3 이면 α가 (η, 1-η)에 있는 구간은 [ks,ke] 길이의 약 42%(±0.212)뿐이다. "
                "표 2a의 'Sigmoid150K→250K'는 실제로 약 179K–221K에서만 전환한다.")

json.dump(R, open("derivation_results.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: R[k] for k in R if k.startswith(("S1_ident", "S1_grad", "S1_at", "T1_", "S3_", "S5_alg2", "S5_eff"))}, indent=1, ensure_ascii=False)[:3500])
