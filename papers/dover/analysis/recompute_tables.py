"""DoVer 표 1-4 재계산: 정수성 점검, Wilson 구간, Fisher 검정(Holm 보정), 개입 없는 재실행 기준선과의 대비.
입력은 논문 표 값을 옮겨 적은 것(아래 상수)뿐이다. 모델 호출 없음.
출력: recompute_results.json
실행: python3 -I analysis/recompute_tables.py
"""
import json, os
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** .5) / d
    return [round(c - h, 4), round(c + h, 4)]

def fisher2(a, b, c, d):
    n1, n2, k = a + b, c + d, a + c
    tot = comb(n1 + n2, k); p0 = comb(n1, a) * comb(n2, c) / tot; p = 0
    for x in range(max(0, k - n2), min(n1, k) + 1):
        px = comb(n1, x) * comb(n2, k - x) / tot
        if px <= p0 + 1e-12: p += px
    return min(1.0, p)

def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i]); out = [0] * len(ps); run = 0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); out[i] = run
    return out

def ks_matching(pct, n, dec=1):
    """보고된 비율(소수 dec자리)로 반올림되는 정수 k 목록"""
    return [k for k in range(n + 1) if round(100 * k / n, dec) == pct]

# ---- 표 1 ----
T1 = {"WW-AB": dict(total=28, failed=26, ic=23, it=72, tpc=3.1),
      "WW-GAIA": dict(total=29, failed=26, ic=25, it=99, tpc=4.0),
      "GAIA-L1": dict(total=45, failed=26, ic=25, it=63, tpc=2.5),
      "GSMPlus": dict(total=2400, failed=214, ic=141, it=198, tpc=1.4)}
# 표 2(시도 단위 성공률, 진행도), 표 3(검증 결과)
T2 = {"WW-AB": 17.6, "WW-GAIA": 17.6, "GAIA-L1": 27.5, "GSMPlus": 49.0}
T3 = {"WW-AB": dict(V=11, I=48, P=3, R=10), "WW-GAIA": dict(V=16, I=57, P=5, R=21), "GAIA-L1": dict(V=22, I=18, P=8, R=15)}
R = {}

R["table1"] = {k: dict(trials_per_case=round(v["it"] / v["ic"], 2), reported=v["tpc"],
                       failed_share=round(v["failed"] / v["total"], 3), wilson_failed=wilson(v["failed"], v["total"]),
                       intervened_of_failed=f'{v["ic"]}/{v["failed"]}') for k, v in T1.items()}

# ---- 표 2: 성공률이 3회 실행 x 시도 수(분모 3n)의 k/(3n)인가 ----
R["table2_integrality"] = {}
for k, v in T2.items():
    n = T1[k]["it"]
    R["table2_integrality"][k] = dict(runs_denominator=3 * n, k_matching_reported=ks_matching(v, 3 * n),
                                      trial_denominator_k=ks_matching(v, n))
# 표 4
T4 = {"Qwen3-8B 0shot": (77, 11.3), "Qwen3-8B 3shot": (77, 14.3), "Qwen3-32B 0shot": (87, 16.9), "GPT-4o 0shot": (99, 17.6)}
R["table4_integrality"] = {k: dict(n_trials=n, runs_den=3 * n, k_matching=ks_matching(v, 3 * n)) for k, (n, v) in T4.items()}
# 본문 "WW 전체 17.6%": AB와 GAIA를 합친 값이 17.6%가 되는 k 조합
ab_k = ks_matching(17.6, 216)
pool = []
for ka in ab_k:
    for kg in range(0, 298):
        if round(100 * (ka + kg) / 513, 1) == 17.6: pool.append((ka, kg))
R["ww_pooled_17.6"] = dict(ab_k=ab_k, gaia_k_consistent_pairs=pool[:10], gaia_k_nearest_to_17_6=[(k, round(100 * k / 297, 2)) for k in (51, 52, 53)])

# ---- 표 5(WW 귀인 재현): 평균이 k/(3N)인가. 손수 만든 58건, 알고리즘 생성 126건, 3회 실행 ----
T5 = {"Baseline(GPT-4o)": (55.17, 6.04, 55.16, 15.28), "+StepIndex": (52.30, 20.69, 58.73, 40.47),
      "+Guidance(GPT-4o)": (59.19, 23.56, 57.41, 35.45), "+Guidance(GPT-5)": (59.19, 23.56, 62.43, 45.77)}
R["table5_integrality"] = {}
for row, vals in T5.items():
    out = {}
    for lab, v, n in zip(("HC_agent", "HC_step", "AG_agent", "AG_step"), vals, (174, 174, 378, 378)):
        ks = [k for k in range(n + 1) if abs(100 * k / n - v) < 0.0101 and (round(100 * k / n, 2) == v or int(10000 * k / n) / 100 == v)]  # 반올림 또는 내림 표기를 모두 허용
        out[lab] = dict(reported=v, k_over=n, k_matching=ks)
    R["table5_integrality"][row] = out
R["table5_identical_rows"] = "'+Guidance (GPT-4o)'와 '+Guidance (GPT-5)'의 손수 만든 에이전트 수준 값이 59.19±1.99로 소수점 둘째 자리까지 같고, 단계 수준 평균도 23.56으로 같다(표준편차만 4.98 대 1.00)."

# ---- 표 3 ----
R["table3"] = {}
for k, d in T3.items():
    n = sum(d.values())
    assert n == T1[k]["it"], (k, n)
    sc = ks_matching(T2[k], 3 * n) or [round(T2[k] / 100 * 3 * n)]   # WW-GAIA 17.6%는 k/297로 표현되지 않아 가장 가까운 k=52를 쓴다
    lo = 2 * d["V"]; hi_k = 3 * d["V"] + (n - d["V"])
    R["table3"][k] = dict(n=n, shares={c: round(v / n, 4) for c, v in d.items()},
                          wilson={c: wilson(v, n) for c, v in d.items()},
                          validated_or_refuted=round((d["V"] + d["R"]) / n, 3),
                          k_range_implied_by_validated=[lo, hi_k], k_reported=sc,
                          feasible=any(lo <= x <= hi_k for x in sc))
# 데이터셋 간 비교: Validated 비율(시도 단위, 군집 무시, 서로 다른 사례라 짝지음 없음)
pairs = [("WW-AB", "GAIA-L1"), ("WW-GAIA", "GAIA-L1"), ("WW-AB", "WW-GAIA")]
ps = []
for a, b in pairs:
    da, db = T3[a], T3[b]; na, nb = sum(da.values()), sum(db.values())
    ps.append(fisher2(da["V"], na - da["V"], db["V"], nb - db["V"]))
hp = holm(ps)
R["validated_pairwise_fisher_holm"] = [dict(pair=p, p=round(x, 4), holm=round(h, 4)) for p, x, h in zip(pairs, ps, hp)]
# 시도 수준 성공률(실행 단위) 비교: 군집을 무시한 낙관적 값
tsr_k = {"WW-AB": 38, "WW-GAIA": 52, "GAIA-L1": 52}
ps2 = []
for a, b in pairs:
    na, nb = 3 * T1[a]["it"], 3 * T1[b]["it"]
    ps2.append(fisher2(tsr_k[a], na - tsr_k[a], tsr_k[b], nb - tsr_k[b]))
hp2 = holm(ps2)
R["tsr_runs_pairwise_fisher_holm_ignoring_clustering"] = [dict(pair=p, p=round(x, 4), holm=round(h, 4)) for p, x, h in zip(pairs, ps2, hp2)]
R["tsr_wilson_runs"] = {k: wilson(v, 3 * T1[k]["it"]) for k, v in tsr_k.items()}
R["tsr_wilson_if_trials_as_units(best case: runs perfectly correlated)"] = {k: wilson(round(T2[k] / 100 * T1[k]["it"]), T1[k]["it"]) for k in tsr_k}

# ---- 표 4 비교 (시도 수가 달라 같은 시도 집합이 아님: 짝지음 불가, 비짝 Fisher) ----
k4 = {"Qwen3-8B 0shot": 26, "Qwen3-8B 3shot": 33, "Qwen3-32B 0shot": 44, "GPT-4o 0shot": 52}
comp = [("Qwen3-8B 0shot", "GPT-4o 0shot"), ("Qwen3-8B 3shot", "GPT-4o 0shot"), ("Qwen3-32B 0shot", "GPT-4o 0shot"), ("Qwen3-8B 0shot", "Qwen3-8B 3shot")]
ps4 = [fisher2(k4[a], 3 * T4[a][0] - k4[a], k4[b], 3 * T4[b][0] - k4[b]) for a, b in comp]
R["table4_pairwise_fisher_holm_ignoring_clustering"] = [dict(pair=c, p=round(p, 4), holm=round(h, 4)) for c, p, h in zip(comp, ps4, holm(ps4))]
R["table4_wilson"] = {k: wilson(v, 3 * T4[k][0]) for k, v in k4.items()}

# ---- 개입 없는 재실행 기준선(표 1에서 읽는 값) ----
# WW 손수 만든 사례는 원 Who&When에서 모두 실패였다. DoVer가 처음부터 다시 돌린 결과 AB 2/28, GAIA 3/29가 성공했다(표 1: 실패 26, 26).
null_k, null_n = (28 - 26) + (29 - 26), 28 + 29
m0 = null_k / null_n
R["null_rerun_reference"] = dict(source="표 1: 전체 - 실패 사례 수(WW 사례는 원 로그가 모두 실패)", k=null_k, n=null_n, rate=round(m0, 4), wilson=wilson(null_k, null_n),
                                 ab=dict(k=2, n=28, wilson=wilson(2, 28)), gaia=dict(k=3, n=29, wilson=wilson(3, 29)))
R["null_rerun_reference"]["note"] = "처음부터 다시 돌린 값이다. 개입 시점 이후만 다시 도는 DoVer 재실행과 같은 조건이 아니므로 짝지은 대조군이 아니라 참고값이다."
# 다수결(3회 중 2회 이상) 성공의 상한: 사례별 성공 확률 p의 분포가 임의여도 E[f(p)] <= 1.125*E[p] (f(p)=3p^2-2p^3, E[p]<=0.75)
R["validated_upper_bound_under_null"] = {"ratio": 1.125, "formula": "sup E[3p^2-2p^3] subject to E[p]=m is 1.125*m for m<=0.75 (p=0.75 and p=0 mixture)"}
R["validated_vs_null_bound"] = {k: dict(validated_share=round(T3[k]["V"] / sum(T3[k].values()), 3),
                                        null_bound_at_point=round(1.125 * m0, 3),
                                        null_bound_at_wilson_upper=round(1.125 * wilson(null_k, null_n)[1], 3)) for k in ("WW-AB", "WW-GAIA")}
# 호출당 기대: 사례당 실행 수
R["runs_per_intervened_case"] = {k: round(3 * T1[k]["it"] / T1[k]["ic"], 2) for k in ("WW-AB", "WW-GAIA", "GAIA-L1", "GSMPlus")}
R["observed_successful_runs_per_case"] = {"WW-AB": round(38 / 23, 2), "WW-GAIA": round(52 / 25, 2), "GAIA-L1": round(52 / 25, 2)}
R["null_expected_successes_per_case_at_8.8pct"] = {k: round(m0 * v, 2) for k, v in R["runs_per_intervened_case"].items() if k != "GSMPlus"}
R["observed_over_null_ratio_pooled_WW"] = round((38 + 52) / 513 / m0, 2)

# GAIA L1의 기준선: 개입 없는 재실행의 성공률. 45건 중 26건 실패, 19건 성공(42.2%).
# 실패로 뽑힌 사례의 재실행 성공률 = m*kappa/(kappa+1) (Beta(m*kappa,(1-m)*kappa) 가정), kappa=사례 난이도 이질성의 역수
m = 19 / 45
R["gaia_l1_null_sensitivity"] = {"pass_rate_of_first_run_nonWW_L1": round(m, 4),
                                 "E[p|failed first run] by kappa": {str(kp): round(m * kp / (kp + 1), 3) for kp in (0.5, 1, 2, 4, 8, 1e9)},
                                 "reported_TSR": 0.275}

def binom_sf(k, n, p):
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))
for k in ("WW-AB", "WW-GAIA"):
    n = sum(T3[k].values())
    R["validated_vs_null_bound"][k]["binom_tail_P(X>=V)_at_bound_point"] = round(binom_sf(T3[k]["V"], n, 1.125 * m0), 4)
    R["validated_vs_null_bound"][k]["binom_tail_P(X>=V)_at_bound_wilson_upper"] = round(binom_sf(T3[k]["V"], n, 1.125 * wilson(null_k, null_n)[1]), 4)

# ---- 여러 시도가 각각 성공한 사례(초록 주장)의 우연 기대치 ----
def binom_ge2(t, q):
    return 1 - (1 - q) ** t - t * q * (1 - q) ** (t - 1)
mult = {}
for k, kk in (("WW-AB", 38), ("WW-GAIA", 52), ("GAIA-L1", 52)):
    t = T1[k]["it"] / T1[k]["ic"]; tsr = kk / (3 * T1[k]["it"])
    q_lo, q_hi = tsr, 1 - (1 - tsr) ** 3          # 시도 안의 3회가 완전 상관 / 독립
    ex = lambda q: T1[k]["ic"] * (0.5 * binom_ge2(int(t), q) + 0.5 * binom_ge2(int(t) + 1, q))
    mult[k] = dict(trials_per_case=round(t, 2), q_trial_any_success=[round(q_lo, 3), round(q_hi, 3)],
                   expected_cases_with_ge2_successful_trials_if_trials_independent=[round(ex(q_lo), 2), round(ex(q_hi), 2)], n_cases=T1[k]["ic"])
for k in ("WW-AB", "WW-GAIA", "GAIA-L1"):
    n = sum(T3[k].values()); v = T3[k]["V"] / n; t = T1[k]["it"] / T1[k]["ic"]
    mult[k]["expected_cases_with_ge2_VALIDATED_trials_if_independent"] = round(T1[k]["ic"] * (0.5 * binom_ge2(int(t), v) + 0.5 * binom_ge2(int(t) + 1, v)), 2)
R["multi_trial_recovery_by_chance"] = mult
json.dump(R, open(os.path.join(HERE, "recompute_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(R, indent=1, ensure_ascii=False))
