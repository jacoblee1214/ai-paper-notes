"""N개 중 최고 공개(best-of-N) 부풀림의 결정적 수치 적분 검산. 시뮬레이션 없음.
- 정규 순서통계량의 기대 최댓값 E[max_N] = ∫ x N phi(x) Phi(x)^(N-1) dx 를 scipy.integrate.quad로 계산
- 논문 부록 I 식 (5)(6)(7)의 근사 sqrt(2 ln N)과 비교
- 부록 I의 수치 예, 그림 7 읽은 값 적합, 잡음/실력 분해, 동일 체크포인트 실험의 잡음 검정
실행: python3 -I analysis/best_of_n.py
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import integrate, stats

HERE = Path(__file__).resolve().parent
out = {}


def emax(N):
    """표준정규 N개의 기대 최댓값(정확한 1차원 적분)."""
    f = lambda x: x * N * stats.norm.pdf(x) * stats.norm.cdf(x) ** (N - 1)
    return integrate.quad(f, -12, 12, epsabs=1e-12, epsrel=1e-12)[0]


# 1) 정리 1(부록 C): E[max]-E[X] = ∫ (F - F^N) dx. 표준정규에서 두 쪽이 같은지
thm = {}
for N in (2, 3, 10, 50):
    lhs = emax(N)
    rhs = integrate.quad(lambda x: stats.norm.cdf(x) - stats.norm.cdf(x) ** N, -12, 12, epsabs=1e-12)[0]
    thm[N] = {"E_max": lhs, "int_F_minus_FN": rhs, "diff": lhs - rhs}
out["theorem1_identity"] = thm
# 균등분포 U(0,1): E max = N/(N+1), 평균 1/2 -> 차이 (N-1)/(2(N+1))
out["theorem1_uniform_N10"] = {
    "int": integrate.quad(lambda x: x - x**10, 0, 1)[0], "closed": 9 / 22}

# 2) 정확한 값 대 sqrt(2 ln N)
tab = {}
for N in (1, 2, 3, 5, 10, 20, 27, 30, 40, 50):
    z = emax(N)
    a = math.sqrt(2 * math.log(N))
    tab[N] = {"z_exact": z, "sqrt2lnN": a, "ratio_approx_over_exact": (a / z if z > 1e-9 else None)}
out["z_table"] = tab

# 3) 부록 I 수치 예
c = 400 / math.log(10)  # Elo 척도 계수
sig_elo = lambda n: c * 2 / math.sqrt(n)  # 식 (5): 1/sqrt(n*0.25)
n0 = 3000
s_noise = sig_elo(n0)
ex = {"c_400_over_ln10": c, "sigma_elo_coef": c * 2, "sigma_noise_n3000": s_noise}
ex["identical_N50"] = {"paper": 17.7, "formula_sigma_sqrt2lnN": s_noise * math.sqrt(2 * math.log(50)),
                       "exact": s_noise * emax(50)}
st = 20.0
tot = math.sqrt(st**2 + s_noise**2)
ex["hetero_sigtrue20_N50"] = {"paper": 56, "formula_eq7": tot * math.sqrt(2 * math.log(50)),
                              "exact": tot * emax(50), "sigma_total": tot}
# 가우스 공동 정규에서 분해: E[eps_sel] = (s_n^2/s_tot) z, E[delta_sel] = (s_t^2/s_tot) z
z50 = emax(50)
ex["decomposition_sigtrue20_N50"] = {
    "noise_part_winners_curse": s_noise**2 / tot * z50,
    "skill_part_real_quality": st**2 / tot * z50,
    "noise_fraction": s_noise**2 / tot**2,
}
ex["identical_N27_meta"] = {"exact": s_noise * emax(27), "formula": s_noise * math.sqrt(2 * math.log(27))}
# 3b) LMArena 반박문이 말한 +11 Elo (N=50, n=3000)과 비교: 그 값이 되려면 sigma_noise는?
ex["implied_sigma_noise_for_+11_at_N50"] = 11 / z50
ex["implied_n_for_that_sigma"] = (c * 2 / (11 / z50)) ** 2
out["appendix_I_examples"] = ex

# 4) 새 표를 더한 뒤 줄어드는 몫: 비공개 n표 + 공개 후 m표를 같은 가중으로 합치면 잡음 항이 n/(n+m)배(잡음만)
shrink = {}
for m in (0, 3000, 10000, 30000):
    shrink[m] = {"factor_n_over_n_plus_m": n0 / (n0 + m),
                 "identical_N50_bias_elo": s_noise * z50 * n0 / (n0 + m)}
out["fresh_votes_shrink_assumes_pooling"] = shrink

# 5) 그림 7 읽은 값(눈금 읽기, +-3 정도)에 정규 순서통계 적합
fig7 = {10: 32, 20: 48, 30: 52, 40: 52, 50: 60}
Ns = np.array(sorted(fig7))
y = np.array([fig7[n] for n in Ns], float)
z = np.array([emax(int(n)) for n in Ns])
sig_fit = float((z * y).sum() / (z * z).sum())
fit = {"readings_elo_above_1200": fig7, "z": dict(zip(map(int, Ns), z)), "sigma_total_fit": sig_fit,
       "pred": dict(zip(map(int, Ns), (sig_fit * z))),
       "resid": dict(zip(map(int, Ns), (y - sig_fit * z)))}
fit["implied_sigma_per_point"] = {int(n): float(v / zz) for n, v, zz in zip(Ns, y, z)}
fit["claim_10_variants_100_points_needs_sigma"] = 100 / emax(10)
fit["claim_20_variants_50_points_needs_sigma"] = 50 / emax(20)
fit["assuming_sigma_noise_6.34_noise_fraction"] = s_noise**2 / sig_fit**2
fit["winners_curse_at_N20_elo"] = s_noise**2 / sig_fit * emax(20)
out["fig7_fit"] = fit

# 6) 동일 체크포인트 실험(Aya-Vision-8B): 1052 (-21/+22)? 논문 표기 "±21/22", 1069 "±19/23"
se1 = (21 + 22) / 2 / 1.96
se2 = (19 + 23) / 2 / 1.96
d = 1069 - 1052
sed = math.hypot(se1, se2)
zz = d / sed
aya8 = {"se1": se1, "se2": se2, "diff": d, "se_diff": sed, "z": zz, "p_two_sided": 2 * stats.norm.sf(zz)}
sig = (se1 + se2) / 2
aya8["expected_abs_diff_two_iid"] = 2 * sig / math.sqrt(math.pi)  # E|X1-X2| = 2 sigma/sqrt(pi)
aya8["expected_best_of_2_gain"] = sig / math.sqrt(math.pi)
aya8["quad_check_E_max2"] = emax(2) * sig
aya8["implied_n_battles"] = (c * 2 / sig) ** 2
# 두 점추정이 신뢰구간 안에서 겹치는지
aya8["cis_overlap"] = (1052 + 22) > (1069 - 19)
out["aya_vision_8b_identical"] = aya8
se3 = (29 + 25) / 2 / 1.96
se4 = (18 + 23) / 2 / 1.96
d2 = 1097 - 1059
z2 = d2 / math.hypot(se3, se4)
out["aya_vision_32b_variants"] = {"se1": se3, "se2": se4, "diff": d2, "z": z2, "p_two_sided": 2 * stats.norm.sf(z2),
                                  "note": "서로 다른 체크포인트이고 '양 끝 값'을 골라 보였으므로 선택 효과와 실력 차를 분리할 수 없음"}

(HERE / "best_of_n_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps({k: out[k] for k in ("appendix_I_examples", "fig7_fit", "aya_vision_8b_identical", "aya_vision_32b_variants")}, ensure_ascii=False, indent=1)[:6000])
print({N: round(t["z_exact"], 4) for N, t in tab.items()})
