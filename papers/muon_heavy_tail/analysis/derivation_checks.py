"""식 유도 검산(sympy 정확 산술 + 고정 행렬의 결정적 수치). 결과는 derivation_results.json.
표집(몬테카를로)과 학습은 하지 않는다."""
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp

import minimal_impl as mi

OUT = {}
p, T, D, L, sig, m_, e = sp.symbols("p T Delta L sigma mu epsilon", positive=True)  # mu = min{m,n}

# ---- 1. 정리 3.5 세 항의 균형: beta 선택에서 세 항이 모두 U 꼴(T^{-(p-1)/(3p-2)})로 모인다
kap = m_ ** ((p - 1) / p) * sig                       # rho*sigma*S, S=1, rho=min^{(p-1)/p}
u = (D * L / (kap ** 2 * T)) ** (p / (3 * p - 2))      # 1-beta (첫 항 분기)
U = (D * L * kap ** (p / (p - 1)) / T) ** ((p - 1) / (3 * p - 2))
term1 = sp.sqrt(D * L / (T * u))
term3 = kap * u ** ((p - 1) / p)
chk = {}
for name, val in (("term1", term1), ("term3", term3)):
    for pv in (sp.Rational(11, 10), sp.Rational(3, 2), 2):
        num = (val / U).subs({p: pv, T: 7, D: 3, L: 5, sig: 2, m_: 11})
        assert abs(float(sp.N(num)) - 1.0) < 1e-12, (name, pv, num)
OUT["thm35_balance_ratio_to_U"] = "term1/U = term3/U = 1 (p=1.1, 1.5, 2에서 |차이| < 1e-12, 기호 간단화는 실패해 수치로 확인)"

# ---- 2. 지수 대수: kappa^{p/(p-1)} = min, (3p-2)/(p-1) = 2 + p/(p-1), 식 (5)와 정리 3.5의 비
assert sp.simplify(kap.subs(sig, 1) ** (p / (p - 1)) - m_) == 0
assert sp.simplify((3 * p - 2) / (p - 1) - 2 - p / (p - 1)) == 0
ratio5 = sp.simplify(m_ ** ((3 * p - 2) / (2 * (p - 1))) / m_)
assert sp.simplify(ratio5 - m_ ** (p / (2 * (p - 1)))) == 0
# 식 (5) 유도: Frobenius eps' = eps/sqrt(min), 복잡도 DL/eps'^2 (sigma_F/eps')^{p/(p-1)}
eps_f = e / sp.sqrt(m_)
euc = D * L / eps_f ** 2 * (sig * 1 / eps_f) ** (p / (p - 1))
assert sp.simplify(euc / (D * L / e ** 2 * (sig / e) ** (p / (p - 1))) - m_ ** ((3 * p - 2) / (2 * (p - 1)))) == 0
OUT["eq5_derivation"] = "Frobenius eps/sqrt(min) 환산 = min^{(3p-2)/(2(p-1))}: sympy 일치"
OUT["ratio_eq5_over_thm35_p15_min1e4"] = float(ratio5.subs({p: sp.Rational(3, 2), m_: 10 ** 4}))
OUT["eq5_factor_p15_min1e4"] = float((m_ ** ((3 * p - 2) / (2 * (p - 1)))).subs({p: sp.Rational(3, 2), m_: 10 ** 4}))
OUT["thm35_factor_p15_min1e4"] = 1e4

# ---- 3. 따름정리 3.2의 r=p/(p-1) 보정 인자 rho^{(3p-2)/(p-1)} (논문: Schatten 약 1e4, l 약 1e7)
pv = 1.5
r = pv / (pv - 1)
exp_ = (3 * pv - 2) / (pv - 1)
rho_exp = (r - 2) / (2 * r)
OUT["corr32_exponent_per_log10_dim"] = rho_exp * exp_      # = 5/6
OUT["corr32_schatten_min1e4"] = 10 ** (4 * rho_exp * exp_)
OUT["corr32_schatten_min18432"] = 18432 ** (rho_exp * exp_)  # PaLM-540B d_model
OUT["corr32_dim_needed_for_1e4"] = 10 ** (4 / (rho_exp * exp_))
OUT["corr32_dim_needed_for_1e7_ell"] = 10 ** (7 / (rho_exp * exp_))

# ---- 4. 상한/하한 상수비: 차원, eps, sigma, DL이 모두 소거되는지
c = 1 / 300
up = (14 / e) ** ((3 * p - 2) / (p - 1)) * D * L * m_ * sig ** (p / (p - 1))     # 14U <= eps를 T로 풂
lo = c ** 2 * m_ * D * L / e ** 2 * (c * sig / e) ** (p / (p - 1))
rat = sp.simplify(sp.powsimp(sp.expand_power_base(up / lo, force=True), force=True))
assert not rat.has(m_) and not rat.has(e) and not rat.has(sig) and not rat.has(D) and not rat.has(L), rat
OUT["upper_over_lower_constant_p"] = {str(pv_): float(rat.subs(p, pv_)) for pv_ in (1.1, 1.5, 2)}
OUT["upper_over_lower_symbolic"] = str(rat)

# ---- 5. 정리 3.7 하한 구성의 정확한 열거 검산 (kappa = 3..8, 고정 행렬)
rng = np.random.default_rng(7)
lb = []
for kk in (3, 4, 6, 8):
    for pp in (1.25, 1.5, 2.0):
        sigma, eps, Lc = 1.0, 0.05, 2.0
        inst = mi.lb_instance(kk, Lc, eps, sigma, pp)
        s = rng.choice([-1.0, 1.0], size=kk)
        x = rng.standard_normal((kk, kk)) * 0.1
        mean, true, mom = mi.lb_exact_moments(inst, x, s)
        # 매끄러움: ||grad(x)-grad(y)||_S1 <= L ||x-y||_S∞ (rank<=kappa에서 L/k * S1 <= L/k * k * S∞)
        y = rng.standard_normal((kk, kk)) * 0.1
        lhs = mi.schatten_norm(mi.lb_grad_mean(inst, x, s) - mi.lb_grad_mean(inst, y, s), 1.0)
        rhs = Lc * mi.schatten_norm(x - y, math.inf)
        lb.append(dict(kappa=kk, p=pp, q=inst["q"], unbias_err=float(np.abs(mean - true).max()),
                       moment=mom, sigma_p=sigma ** pp, smooth_lhs=lhs, smooth_rhs=rhs,
                       grad_norm_at0=mi.schatten_norm(mi.lb_grad_mean(inst, np.zeros((kk, kk)), s), 1.0),
                       coupon_over_k_over_q=mi.lb_coupon_expected_time(inst) / (kk / inst["q"])))
OUT["lower_bound_instance"] = lb

# ---- 6. Table 1(r별 퍼플렉서티)와 이론 인자 (Pythia-70m 행렬의 min{m,n}=512, p=1.5)
tab = {"1": (88.89, .48), "8/7": (86.50, .91), "4/3": (67.61, 5.98), "3/2": (60.57, 4.48), "2": (40.18, .09),
       "3": (34.51, .13), "4": (33.54, .04), "8": (33.02, .01), "inf": (33.34, .02)}
rs = {"1": 1.0, "8/7": 8 / 7, "4/3": 4 / 3, "3/2": 1.5, "2": 2.0, "3": 3.0, "4": 4.0, "8": 8.0, "inf": math.inf}
OUT["table1_with_theory_factor"] = {
    k: dict(ppl=tab[k][0], pm=tab[k][1], dim_factor=mi.schatten_r_factor(512, 512, 1.5, rs[k])) for k in tab}
OUT["table1_diffs"] = {"r8_minus_rinf": tab["8"][0] - tab["inf"][0], "r4_minus_r8": tab["4"][0] - tab["8"][0],
                       "r3_minus_r4": tab["3"][0] - tab["4"][0], "rinf_minus_r2": tab["inf"][0] - tab["2"][0]}
OUT["worst_case_ratio_sqrt512"] = math.sqrt(512)
OUT["thm35_vs_eq5_pythia70m_p15"] = 512 ** 1.5

Path(__file__).with_name("derivation_results.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False))
print(json.dumps({k: OUT[k] for k in OUT if k not in ("lower_bound_instance", "table1_with_theory_factor")}, indent=1, ensure_ascii=False))
for row in lb[:3]:
    print(row)
for k, v in OUT["table1_with_theory_factor"].items():
    print(k, v)

# ---- 7. 5차 NS의 안전 영역: 정규화(Frobenius) 뒤 특잇값 s0가 k번 반복 뒤 0.6을 넘는 최소값 (이분법, 결정적)
OUT2 = {}
for k in (3, 5, 8, 10):
    lo, hi = 1e-9, 1.0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        s = np.array([mid])
        for _ in range(k):
            s = mi.ns_scalar_map(s, mi.MUON_QUINTIC)
        if s[0] > 0.6:
            hi = mid
        else:
            lo = mid
    OUT2[str(k)] = hi
OUT["quintic_min_s0_to_exceed_0p6"] = OUT2
OUT["quintic_slope_at_0"] = mi.MUON_QUINTIC[0]
Path(__file__).with_name("derivation_results.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False))
print("quintic min s0:", OUT2)

# ---- 8. 부록 F 그림 4(평균 ± 시드 3개 표준편차)로 표 1의 인접 r 비교 (Welch t, 자유도 Welch-Satterthwaite)
from scipy import stats as _st

def welch(m1, s1, m2, s2, n=3):
    v1, v2 = s1 ** 2 / n, s2 ** 2 / n
    t = (m1 - m2) / math.sqrt(v1 + v2)
    dof = (v1 + v2) ** 2 / (v1 ** 2 / (n - 1) + v2 ** 2 / (n - 1))
    return dict(diff=m1 - m2, t=t, dof=dof, p_two_sided=float(2 * _st.t.sf(abs(t), dof)))

OUT["welch_table1"] = {
    "r3_vs_r4": welch(34.51, .13, 33.54, .04), "r4_vs_r8": welch(33.54, .04, 33.02, .01),
    "rinf_vs_r8": welch(33.34, .02, 33.02, .01), "r2_vs_r3": welch(40.18, .09, 34.51, .13)}
# 격자(그림 4)에서 r마다 최적 학습률과 그 인접 값
OUT["fig4_best_lr"] = {"1": 0.0075, "8/7": 0.0075, "4/3": 0.015, "3/2": 0.0125, "2": 0.015, "3": 0.03, "4": 0.03, "8": 0.015, "inf": 0.015}
# 갱신 크기: ||d||_Sr = 1인 갱신의 프로베니우스 크기 (정사각 512): r=inf -> sqrt(512), r=2 -> 1
OUT["update_frobenius_ratio_inf_over_2_n512"] = math.sqrt(512)
Path(__file__).with_name("derivation_results.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False))
print(OUT["welch_table1"])
