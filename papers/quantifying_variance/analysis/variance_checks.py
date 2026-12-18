"""논문 표 1·2·3·4·7의 재계산과 작은 통계 검정(공개된 표 수치만 사용, 시뮬레이션 없음).
실행: python3 -I analysis/variance_checks.py  -> analysis/variance_checks_results.json
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy import stats

from paper_tables import CHOICES, T1, T2, T3, T4, T7

out = {}

# 1. 표 1 분석적 95% CI(논문 식)와 표의 CI. 정확도형 지표(비율)만.
rows = []
for k, (n, ch, mu, E, ci, md, mc) in T1.items():
    p = mu / 100
    se = 100 * math.sqrt(p * (1 - p) / n)
    rows.append(dict(bench=k, N=n, mu=mu, E=E, ci_table=ci, ci_analytic=round(1.96 * se, 3),
                     ratio_table_over_analytic=round(ci / (1.96 * se), 3),
                     se_binom=round(se, 3), E_over_se=round(E / se, 3), E_over_ci=round(E / ci, 3)))
out["t1_ci"] = rows

# 2. 시드 표준편차의 불확실성: n=10 시드, 카이제곱 95% 구간 배율
lo = math.sqrt(9 / stats.chi2.ppf(0.975, 9)); hi = math.sqrt(9 / stats.chi2.ppf(0.025, 9))
out["std_ci_factor_n10"] = [round(lo, 3), round(hi, 3)]

# 3. 시드 두 설정 비교의 최소 검출 차이(MDE), 설정당 시드 10개, 양측 5%, 검정력 80%, 표준편차는 E로 가정
df = 18
tcrit = stats.t.ppf(0.975, df); tpow = stats.t.ppf(0.8, df)
mde_factor = (tcrit + tpow) * math.sqrt(2 / 10)
out["mde_factor"] = round(mde_factor, 3)
for r in rows:
    r["mde_10v10"] = round(mde_factor * r["E"], 3)

# 4. 표 2 SNR 재계산과 칸 일치, 그리고 하한(우연 수준) 보정 SNR
snr = []
for k, (md, sd, sn_d, mc, sc, sn_c) in T2.items():
    ch = T1[k][1]
    d = dict(bench=k, snr_disc_table=sn_d, snr_disc_calc=round(md / sd, 2), snr_cont_table=sn_c, snr_cont_calc=round(mc / sc, 2))
    d["disc_rel_err"] = round(d["snr_disc_calc"] / sn_d - 1, 3)
    d["cont_rel_err"] = round(d["snr_cont_calc"] / sn_c - 1, 3)
    if ch > 0:
        d["snr_disc_chance_adj"] = round((md - ch) / sd, 2)
    if k in CHOICES:
        d["snr_cont_chance_adj"] = round((mc - 1 / CHOICES[k]) / sc, 2)
    snr.append(d)
out["t2_snr"] = snr

# 5. 표 1 문구 "mon_cont > mon_disc for all benchmarks" 점검
viol = []
for k, v in T1.items():
    md, mc = v[5], v[6]
    if mc is not None and not mc > md:
        viol.append(dict(bench=k, mondisc=md, moncont=mc, relation="tie" if mc == md else "disc>cont"))
out["mon_claim_violations"] = viol
out["mon_pairs_n"] = sum(1 for v in T1.values() if v[6] is not None)

# 6. 단조성: 체크포인트 21개 켄달 τ의 영가설 표준편차와 시드 10개 평균의 표준오차(독립 가정)
n = 21
sd_tau = math.sqrt(2 * (2 * n + 5) / (9 * n * (n - 1)))
out["tau_null_sd"] = round(sd_tau, 4)
out["tau_mean10_null_se"] = round(sd_tau / math.sqrt(10), 4)
out["mon_z_vs_null"] = {k: dict(disc=round(v[5] / (sd_tau / math.sqrt(10)), 1),
                                 cont=None if v[6] is None else round(v[6] / (sd_tau / math.sqrt(10)), 1))
                        for k, v in T1.items()}

# 7. 표 3: IRT 부분집합의 분산 증가(F 검정, 시드 10개 대 10개), 평균 편향
t3 = []
for k, (fm, im, ipm, fe, ie, ipe) in T3.items():
    for name, e, m in (("IRT", ie, im), ("IRT++", ipe, ipm)):
        F = (e / fe) ** 2
        p = 2 * min(stats.f.sf(F, 9, 9), stats.f.cdf(F, 9, 9))
        t3.append(dict(bench=k, method=name, var_ratio=round(F, 2), p_two_sided=float(f"{p:.3g}"),
                       mean_bias_pp=round(m - fm, 2), bias_in_full_seed_std=round((m - fm) / fe, 1),
                       E_ratio=round(e / fe, 2)))
out["t3_irt"] = t3

# 8. 표 4 대 표 3 일관성(단조성 감소 방향)
out["t4_drops"] = {k: dict(disc=[round(a - b, 2) for a, b in zip(v[0], v[0][:1] * 3)],
                           cont=[round(a - b, 2) for a, b in zip(v[1], v[1][:1] * 3)]) for k, v in T4.items()}

# 9. 표 7: 뒤집힘 비율과 켄달 τ의 관계(동점 없으면 flips=(1-τ)/2), 70모델 2415쌍, 상위 14모델 91쌍
t7 = []
for k, (ti, tp, pi_, pp_, pit, ppt) in T7.items():
    t7.append(dict(bench=k, flip_from_tau_irt=round(100 * (1 - ti) / 2, 2), table_irt=pi_,
                   flip_from_tau_irtpp=round(100 * (1 - tp) / 2, 2), table_irtpp=pp_,
                   int_pairs_irt=round(pi_ / 100 * 2415, 1), int_pairs_irtpp=round(pp_ / 100 * 2415, 1),
                   top14_pairs_irt=round(pit / 100 * 91, 2), top14_pairs_irtpp=round(ppt / 100 * 91, 2)))
out["t7_flips"] = t7
# 상위 14 모델: 뒤집힘 4/91, 14/91 같은 작은 수의 이항 Wilson 구간
def wilson(x, m, z=1.96):
    p = x / m; d = 1 + z * z / m
    c = (p + z * z / (2 * m)) / d; h = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]
out["top14_wilson"] = {f"{k}_{m}": dict(x=x, ci=wilson(x, 91)) for k, m, x in
                       (("ARC-C", "irt", 4), ("ARC-C", "irtpp", 5), ("GSM8k", "irt", 10),
                        ("Hellaswag", "irt", 14), ("Hellaswag", "irtpp", 28))}
# 쌍은 모델을 공유해 독립이 아니므로 Wilson은 하한 폭의 근사임

# 10. E(21개 체크포인트 평균)와 최종 체크포인트 std(표 2 Disc Std)의 비
out["E_vs_final_std"] = {k: round(T1[k][3] / T2[k][1], 2) for k in T2}

Path(__file__).with_name("variance_checks_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps({k: out[k] for k in ("std_ci_factor_n10", "mde_factor", "mon_claim_violations", "tau_null_sd")}, ensure_ascii=False))
for r in rows: print(r["bench"], r["ci_table"], r["ci_analytic"], r["E_over_se"], r["E_over_ci"], r["mde_10v10"])
for r in snr: print(r)
for r in t3: print(r)
for r in t7: print(r)
print(out["mon_z_vs_null"]); print(out["top14_wilson"]); print(out["E_vs_final_std"])

# 11. 그림 3·6 텍스트에서 읽은 문항 판별력 상관(훈련-시험 모델 분할): 난이도 분할 대 무작위 분할
# 순서: GSM8k, ARC-C, Hellaswag, PIQA, SIQA, TriviaQA, NQ, HumanEval (논문 그림 3, 6의 r 값)
rd = [-0.30, 0.29, 0.17, 0.19, -0.08, 0.28, 0.46, -0.13]
rr = [0.58, 0.52, 0.31, 0.33, 0.52, 0.37, 0.66, 0.67]
k = sum(a < b for a, b in zip(rd, rr))
res = dict(r_difficulty=rd, r_random=rr, n_random_greater=k, sign_test_p=float(2 * stats.binom.sf(k - 1, 8, 0.5)),
           median_diff=float(np.median(rd)), median_rand=float(np.median(rr)))
out["item_disc_r"] = res
Path(__file__).with_name("variance_checks_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(res)
