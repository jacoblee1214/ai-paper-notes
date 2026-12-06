"""인쇄된 표(표 2-10, 그림 2 본문 수치)의 산술 재계산과 통계 검정. 외부 입력 없음.
python3 -I analysis/recompute_tables.py  ->  analysis/recompute_tables_results.json
"""
import json, math, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
AG = ["W&B Programmer", "Blackbox AI", "Devlo", "CodeAct", "Engine Labs", "MarsCode", "Tools", "CodeShell"]
# 표 3: (오류 있음 해결, 오류 있음 n, 오류 없음 해결, 오류 없음 n)
T3 = {"W&B Programmer": (68, 107, 255, 393), "Blackbox AI": (190, 309, 124, 171), "Devlo": (191, 336, 100, 164),
      "CodeAct": (155, 294, 110, 206), "Engine Labs": (163, 300, 96, 199), "MarsCode": (120, 215, 130, 285),
      "Tools": (133, 268, 112, 230), "CodeShell": (64, 156, 157, 344)}
T2_TRAJ = [500, 480, 500, 500, 499, 500, 498, 500]
T2_LOG = [499, 480, 500, 493, 492, 498, 483, 486]
T1_PCT = [64.6, 62.8, 58.2, 53.0, 51.8, 50.0, 49.0, 44.2]  # 표 1 해결률(500문항 기준)
T4_R = [0.69898, 0.53433, 0.40917, 0.55893, 0.37422, 0.94036, 0.79235, 0.48887]
T4_P = [5.66e-17, 3.28e-24, 5.40e-15, 1.48e-25, 2.09e-11, 1.04e-101, 5.00e-59, 9.48e-11]
T4_R_ALL, T4_P_ALL = 0.59423, 8.21e-190
# 표 6 (오류 유형 순서는 표 6의 순위 순)
T6_NAMES = ["OSError", "django.db.utils.IntegrityError", "IndentationError", "sqlite3.IntegrityError",
            "django.core.exceptions.FieldError", "SyntaxError", "IndexError", "sqlite3.OperationalError",
            "django.db.utils.OperationalError", "KeyError", "UnicodeEncodeError", "ImportError", "TypeError",
            "ValueError", "NameError", "ModuleNotFoundError", "AttributeError"]
T6_UEI = [7, 26, 18, 18, 60, 61, 58, 302, 323, 146, 32, 337, 513, 300, 176, 785, 611]
T6_REI = [5, 15, 9, 9, 23, 21, 16, 81, 86, 31, 6, 62, 93, 49, 28, 110, 84]
T6_RR = [71.43, 57.69, 50.00, 50.00, 38.33, 34.43, 27.59, 26.82, 26.63, 21.23, 18.75, 18.40, 18.13, 16.33, 15.91, 14.01, 13.75]
T6_AT = [3, 7, 7, 6, 14, 21, 8, 49, 52, 17, 3, 55, 66, 30, 22, 80, 63]
# 표 7 (표 7의 순위 순)
T7_NAMES = ["OSError", "sqlite3.IntegrityError", "IndentationError", "django.db.utils.IntegrityError", "KeyError",
            "django.db.utils.OperationalError", "NameError", "sqlite3.OperationalError", "AttributeError", "ValueError",
            "TypeError", "ModuleNotFoundError", "SyntaxError", "django.core.exceptions.FieldError", "ImportError",
            "UnicodeEncodeError", "IndexError"]
T7_TOT = [5, 9, 7, 10, 24, 78, 24, 74, 78, 46, 85, 104, 21, 20, 55, 5, 15]
T7_FAIL = [4, 7, 5, 7, 16, 48, 14, 43, 45, 26, 47, 55, 11, 10, 23, 2, 3]
T7_RATE = [80.00, 77.78, 71.43, 70.00, 66.67, 61.54, 58.33, 58.11, 57.69, 56.52, 55.29, 52.88, 52.38, 50.00, 41.82, 40.00, 20.00]
# 표 5의 Task Prev (표 7과 비교용)
T5_TASKPREV = {"OSError": 6, "django.db.utils.IntegrityError": 14, "IndentationError": 20, "sqlite3.IntegrityError": 14,
               "django.core.exceptions.FieldError": 24, "SyntaxError": 67, "IndexError": 25,
               "sqlite3.OperationalError": 94, "django.db.utils.OperationalError": 99, "KeyError": 63,
               "UnicodeEncodeError": 19, "ImportError": 183, "TypeError": 217, "ValueError": 113, "NameError": 105,
               "ModuleNotFoundError": 267, "AttributeError": 233}
T5_TOTOCC = [1053, 992, 841, 528, 503, 462, 436, 256, 209, 168, 166, 163, 119, 107, 93, 88, 79, 40, 36, 32, 32, 30, 29, 29, 29, 25, 22, 20, 13, 12, 9, 6]
# 표 8
T8 = {"W&B Programmer": (177, 1, 2, 0, 147, 21, 6), "Blackbox AI": (186, 20, 1, 0, 146, 15, 4),
      "Devlo": (209, 0, 0, 0, 182, 24, 3), "CodeAct": (235, 6, 0, 1, 199, 24, 5), "Engine Labs": (241, 8, 0, 0, 191, 22, 20),
      "MarsCode": (250, 2, 0, 0, 216, 27, 5), "Tools": (255, 14, 0, 3, 203, 29, 6), "CodeShell": (279, 13, 0, 1, 237, 21, 7)}
T9_PAIRS = [10, 9, 6, 6, 6, 5, 4, 1, 1, 1, 1, 1]
# 본문: 그림 2 수치(%)
FIG2 = {"0": 54.4, "1-2": 58.6, "3-5": 54.9, "6-10": 52.1, "11-15": 37.2, "16-20": 28.0, "20+": 22.6}

def wilson(k, n, z=1.959964):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)

def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); rej = [False] * len(ps)
    for r, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - r): rej[i] = True
        else: break
    return rej

def fisher(a, b, c, d):
    return float(stats.fisher_exact([[a, b], [c, d]])[1])

def corr_p(r, n):
    t = r * math.sqrt(n - 2) / math.sqrt(1 - r * r)
    return float(2 * stats.t.sf(abs(t), n - 2))

out = {}
# --- 표 2
out["T2"] = {"traj_sum": sum(T2_TRAJ), "log_sum": sum(T2_LOG), "paper": [3977, 3931]}

# --- 표 3
rows = []; ps = []
for a in AG:
    k1, n1, k0, n0 = T3[a]
    p1, p0 = k1 / n1, k0 / n0
    pf = fisher(k1, n1 - k1, k0, n0 - k0)
    # 차이의 Newcombe 구간 (Wilson 기반)
    l1, u1 = wilson(k1, n1); l0, u0 = wilson(k0, n0)
    dlo = (p1 - p0) - math.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2)
    dhi = (p1 - p0) + math.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)
    rows.append(dict(agent=a, with_err=f"{k1}/{n1}", rate_with=round(100 * p1, 2), without=f"{k0}/{n0}",
                     rate_without=round(100 * p0, 2), diff_pp=round(100 * (p1 - p0), 2),
                     newcombe_pp=[round(100 * dlo, 1), round(100 * dhi, 1)], fisher_p=pf,
                     err_share=round(100 * n1 / (n1 + n0), 1)))
    ps.append(pf)
rej = holm(ps)
for r, x in zip(rows, rej): r["holm_reject"] = x
K1 = sum(T3[a][0] for a in AG); N1 = sum(T3[a][1] for a in AG); K0 = sum(T3[a][2] for a in AG); N0 = sum(T3[a][3] for a in AG)
pooled_p = fisher(K1, N1 - K1, K0, N0 - K0)
# Mantel-Haenszel (에이전트 층화), 공통 오즈비
num = den = 0.0; Vnum = 0.0; Vden = 0.0
exp_sum = 0.0; var_sum = 0.0; obs_sum = 0
R_num = R_den = 0.0
for a in AG:
    k1, n1, k0, n0 = T3[a]; N = n1 + n0
    A = k1; B = n1 - k1; C = k0; D = n0 - k0
    R_num += A * D / N; R_den += B * C / N
    obs_sum += A; exp_sum += n1 * (k1 + k0) / N
    var_sum += n1 * n0 * (k1 + k0) * ((n1 - k1) + (n0 - k0)) / (N * N * (N - 1))
chi2_mh = (abs(obs_sum - exp_sum) - 0.5) ** 2 / var_sum
or_mh = R_num / R_den
# Robins-Breslow-Greenland 분산
S1 = S2 = S3 = S4 = S5 = 0.0
for a in AG:
    k1, n1, k0, n0 = T3[a]; N = n1 + n0
    A = k1; B = n1 - k1; C = k0; D = n0 - k0
    P = (A + D) / N; Q = (B + C) / N; Rr = A * D / N; Ss = B * C / N
    S1 += P * Rr; S2 += P * Ss + Q * Rr; S3 += Q * Ss; S4 += Rr; S5 += Ss
var_log = S1 / (2 * S4 ** 2) + S2 / (2 * S4 * S5) + S3 / (2 * S5 ** 2)
or_ci = [math.exp(math.log(or_mh) - 1.96 * math.sqrt(var_log)), math.exp(math.log(or_mh) + 1.96 * math.sqrt(var_log))]
# 이질성(Breslow-Day 대신 Woolf): 층별 로그 오즈비
lor = []; w = []
for a in AG:
    k1, n1, k0, n0 = T3[a]
    A, B, C, D = k1, n1 - k1, k0, n0 - k0
    l = math.log(A * D / (B * C)); v = 1 / A + 1 / B + 1 / C + 1 / D
    lor.append(l); w.append(1 / v)
lbar = sum(x * y for x, y in zip(lor, w)) / sum(w)
Q_woolf = sum(wi * (li - lbar) ** 2 for wi, li in zip(w, lor))
out["T3"] = dict(rows=rows, pooled=dict(with_err=f"{K1}/{N1}", rate_with=round(100 * K1 / N1, 2), without=f"{K0}/{N0}",
                                         rate_without=round(100 * K0 / N0, 2), diff_pp=round(100 * (K1 / N1 - K0 / N0), 2),
                                         fisher_p_naive=pooled_p),
                 mh=dict(common_or=or_mh, or_ci95=or_ci, chi2=chi2_mh, p=float(stats.chi2.sf(chi2_mh, 1))),
                 heterogeneity_woolf=dict(Q=Q_woolf, df=7, p=float(stats.chi2.sf(Q_woolf, 7)), per_agent_log_or=[round(x, 3) for x in lor]),
                 resolved_sum=[K1 + K0, round(100 * (K1 + K0) / 3977, 2)])
# 표 3 분모와 표 1(500문항) 비교
den_rows = []
for a, t, pct in zip(AG, T2_TRAJ, T1_PCT):
    k = T3[a][0] + T3[a][2]; n = T3[a][1] + T3[a][3]
    den_rows.append(dict(agent=a, resolved=k, n_table3=n, rate_table3=round(100 * k / n, 2), rate_500=round(100 * k / 500, 2),
                         table1_pct=pct, match_500=abs(100 * k / 500 - pct) < 0.05, n_equals_traj=(n == t)))
out["T3_denominator"] = den_rows

# --- 표 4: 보고된 p에서 n 역추정
n_by_with_err = [T3[a][1] for a in AG]
n_all_traj = T2_TRAJ
t4 = []
for a, r, p, nw, nt in zip(AG, T4_R, T4_P, n_by_with_err, n_all_traj):
    t4.append(dict(agent=a, r=r, p_reported=p, p_if_n_with_error=corr_p(r, nw), n_with_error=nw, p_if_n_all=corr_p(r, nt), n_all=nt))
t4.append(dict(agent="Overall", r=T4_R_ALL, p_reported=T4_P_ALL, p_if_n_with_error=corr_p(T4_R_ALL, 1985), n_with_error=1985,
               p_if_n_all=corr_p(T4_R_ALL, 3977), n_all=3977))
# log10 p 비교(보고값 대 두 후보)
for r_ in t4:
    r_["log10p_reported"] = round(math.log10(r_["p_reported"]), 1)
    r_["log10p_if_with_error"] = round(math.log10(r_["p_if_n_with_error"]) if r_["p_if_n_with_error"] > 0 else -400, 1)
    r_["log10p_if_all"] = round(math.log10(r_["p_if_n_all"]) if r_["p_if_n_all"] > 0 else -400, 1)
out["T4"] = t4

# --- 표 5: 총 발생
out["T5"] = dict(n_types=len(T5_TOTOCC), total_occ_32=sum(T5_TOTOCC))

# --- 표 6 비율 재계산 + Wilson
t6 = []
for nm, u, r, rr, at in zip(T6_NAMES, T6_UEI, T6_REI, T6_RR, T6_AT):
    lo, hi = wilson(r, u)
    t6.append(dict(name=nm, uei=u, rei=r, rr_paper=rr, rr_calc=round(100 * r / u, 2), match=abs(100 * r / u - rr) < 0.006,
                   wilson_pct=[round(100 * lo, 1), round(100 * hi, 1)], affected_tasks=at))
out["T6"] = t6
# 반복비는 크기와 독립인가: UEI와 RR의 순위 상관
rho = stats.spearmanr(T6_UEI, T6_RR)
out["T6_rr_vs_uei_spearman"] = dict(rho=float(rho[0]), p=float(rho[1]))

# --- 표 7: 비율 재계산, 기준선 대비 Fisher
BASE_FAIL = 1 - (K1 + K0) / 3977  # 전체 미해결률
BASE_FAIL_WITHERR = 1 - K1 / N1
t7 = []; ps7 = []
for nm, tot, f, rt in zip(T7_NAMES, T7_TOT, T7_FAIL, T7_RATE):
    lo, hi = wilson(f, tot)
    # 기준선은 정확 이항 검정(p0 = 전체 미해결률 45.5%)
    pb = float(stats.binomtest(f, tot, BASE_FAIL).pvalue)
    t7.append(dict(name=nm, tot=tot, fail=f, rate_paper=rt, rate_calc=round(100 * f / tot, 2), match=abs(100 * f / tot - rt) < 0.006,
                   wilson_pct=[round(100 * lo, 1), round(100 * hi, 1)], binom_p_vs_base=pb,
                   table5_task_prev=T5_TASKPREV.get(nm), pairs_lt_task_prev=(tot < T5_TASKPREV.get(nm, 0))))
    ps7.append(pb)
rej7 = holm(ps7)
for r_, x in zip(t7, rej7): r_["holm_reject_vs_base"] = x
out["T7"] = dict(rows=t7, base_fail_all=round(100 * BASE_FAIL, 2), base_fail_with_error=round(100 * BASE_FAIL_WITHERR, 2),
                 n_pairs_lt_task_prev=sum(1 for r_ in t7 if r_["pairs_lt_task_prev"]), n_rows=len(t7))
# 표 7을 모두 합쳐 (agent,task) 쌍 풀링: 중복 쌍이 있어 독립 아님. 참고용 합계
tot_pairs = sum(T7_TOT); tot_fail = sum(T7_FAIL)
out["T7"]["pooled_17"] = dict(pairs=tot_pairs, fail=tot_fail, rate=round(100 * tot_fail / tot_pairs, 2),
                              wilson_pct=[round(100 * x, 1) for x in wilson(tot_fail, tot_pairs)],
                              note="한 쌍이 여러 유형에 들어갈 수 있어 합산은 독립 표본이 아님(참고)")
# 가장 큰 칸 두 개(ModuleNotFound, TypeError)는 기준선과 구분되나
# --- 표 8 합
t8 = []
for a in AG:
    v = T8[a]; s = sum(v[1:])
    t8.append(dict(agent=a, unresolved=v[0], sum_cols=s, ok=(s == v[0]), resolved_from_t3=T3[a][0] + T3[a][2],
                   total_500=v[0] + T3[a][0] + T3[a][2]))
out["T8"] = dict(rows=t8, unresolved_total=sum(T8[a][0] for a in AG), parse_runtime_total=sum(T8[a][4] for a in AG),
                 assert_only_total=sum(T8[a][5] for a in AG), no_explicit_total=sum(T8[a][6] for a in AG),
                 no_patch_total=sum(T8[a][1] for a in AG))
out["T8"]["parse_runtime_share_pct"] = round(100 * out["T8"]["parse_runtime_total"] / out["T8"]["unresolved_total"], 1)
out["T8"]["parse_runtime_wilson"] = [round(100 * x, 1) for x in wilson(out["T8"]["parse_runtime_total"], out["T8"]["unresolved_total"])]
# --- 표 9/10
out["T9"] = dict(pairs_sum=sum(T9_PAIRS), unresolved_total=out["T8"]["unresolved_total"],
                 share_pct=round(100 * sum(T9_PAIRS) / out["T8"]["unresolved_total"], 2),
                 wilson_pct=[round(100 * x, 2) for x in wilson(sum(T9_PAIRS), out["T8"]["unresolved_total"])])
out["T10"] = dict(sum=34 + 22, parts=[18, 16, 10, 11, 1], ok=(18 + 16 + 10 + 11 + 1 == 56))
# 3개 SWE-bench 버그 8 에이전트: 8*3 = 24 쌍 중 표 10의 설명 가능 몫
out["T10"]["bug_cases_upper"] = 24
# --- 그림 2 가능 영역: 구간 크기의 정수 계획. 0오류 n=1992(해결 1084), 오류 있음 n=1985(해결 1084)
# 6개 구간 n_i >=1, sum=1985, round(rate_i * n_i) 합이 1084 (반올림 허용)를 만족하는 구간 크기 범위
rates = [FIG2[k] for k in ["1-2", "3-5", "6-10", "11-15", "16-20", "20+"]]
from scipy.optimize import linprog
def bounds_for(idx, sense):
    # 변수 n_1..n_6 연속. 제약: sum n = 1985, sum (r_i/100) n_i = 1084 (오차 +-0.5%p/100 * n_i 허용)
    c = [0] * 6; c[idx] = sense
    Aeq = [[1] * 6]; beq = [1985]
    # 해결 합: 1084 = sum r_i n_i/100 with r_i in [r-0.05, r+0.05]
    Aub = []; bub = []
    lo = [(r - 0.05) / 100 for r in rates]; hi = [(r + 0.05) / 100 for r in rates]
    Aub.append(lo); bub.append(1084.0)
    Aub.append([-x for x in hi]); bub.append(-1084.0)
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=[(1, 1985)] * 6, method="highs")
    return res.x[idx] if res.status == 0 else None
lab = ["1-2", "3-5", "6-10", "11-15", "16-20", "20+"]
fig2 = {}
for i, l in enumerate(lab):
    fig2[l] = dict(n_min=round(bounds_for(i, 1), 1), n_max=round(bounds_for(i, -1), 1))
# 상위 세 구간(11+) 합의 범위
def tail_bounds(sense):
    c = [0, 0, 0, sense, sense, sense]
    Aeq = [[1] * 6]; beq = [1985]
    lo = [(r - 0.05) / 100 for r in rates]; hi = [(r + 0.05) / 100 for r in rates]
    res = linprog(c, A_ub=[lo, [-x for x in hi]], b_ub=[1084.0, -1084.0], A_eq=Aeq, b_eq=beq, bounds=[(1, 1985)] * 6, method="highs")
    return res.fun
fig2["tail_11plus_n_min"] = round(tail_bounds(1), 1)
fig2["tail_11plus_n_max"] = round(-tail_bounds(-1), 1)
out["Fig2_feasible_bins"] = fig2
# 대표 시나리오: 꼬리 구간 크기가 최대일 때 11-15 구간의 Wilson 폭
def wilson_halfwidth(p, n):
    lo, hi = wilson(round(p * n), n); return round(100 * (hi - lo) / 2, 1)
out["Fig2_wilson_halfwidth_pp"] = {f"n={n}": wilson_halfwidth(0.372, n) for n in (20, 50, 100, 200)}
# 0오류 대 11+ 구간(합쳐서)의 차이를 검정하려면 n_tail이 필요. 꼬리 평균 해결률 약 (37.2/28/22.6 가중) 가정 시 최소 n
out["Fig2_note"] = "구간별 n은 논문에 없음. 선형계획으로 제약만 계산"

json.dump(out, open(os.path.join(HERE, "recompute_tables_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("T2", "T3_denominator")}, ensure_ascii=False, indent=0)[:1500])
print("MH", out["T3"]["mh"], "Woolf", out["T3"]["heterogeneity_woolf"])
print("pooled", out["T3"]["pooled"])
for r in out["T3"]["rows"]: print(r["agent"], r["diff_pp"], r["newcombe_pp"], round(r["fisher_p"], 4), r["holm_reject"])
for r in t4: print(r["agent"], r["log10p_reported"], r["log10p_if_with_error"], r["log10p_if_all"])
print("T6 match", all(r["match"] for r in t6), "T7 match", all(r["match"] for r in t7), "pairs<taskprev", out["T7"]["n_pairs_lt_task_prev"], "/", len(t7))
print("T7 base", out["T7"]["base_fail_all"], out["T7"]["base_fail_with_error"])
for r in t7: print(r["name"], r["tot"], r["rate_calc"], r["wilson_pct"], round(r["binom_p_vs_base"], 4), r["holm_reject_vs_base"], r["table5_task_prev"])
print(out["T8"]); print(out["T9"]); print(out["Fig2_feasible_bins"]); print(out["Fig2_wilson_halfwidth_pp"]); print(out["T6_rr_vs_uei_spearman"])
