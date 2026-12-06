"""PROBE 논문(arXiv:2605.08717 v2, ASE 2026 산업 쇼케이스)의 인쇄된 표를 다시 계산한다.

공식 저장소(익명 4open.science)는 핵심 패키지와 벤치마크당 대표 사례 1건만 담고 있어
케이스별 결과 파일이 없다. 그래서 표 2·3과 본문에 인쇄된 수치만으로 정합 점검, 구간,
겹침을 모르는 상태에서의 짝지은 검정 범위, 상수 기준선 비교를 한다.
입력은 아래 상수(논문 표에서 옮긴 값)뿐이고 파일을 읽지 않는다.
출력: recompute_results.json
실행: python3 -I recompute.py   (numpy, scipy. 수 초, 메모리 수십 MB)
모델 호출, 에이전트 실행은 없다.
"""
import json
from math import sqrt
from pathlib import Path

from scipy.stats import binomtest, pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
OUT = {}

# ---------------------------------------------------------------- 논문 표 2 (재시도 성공률 %, Top-1 %)
SETTINGS = ["SWE-bench", "EnterpriseOps-Gym", "AIOpsLab"]
N = {"SWE-bench": 102, "EnterpriseOps-Gym": 106, "AIOpsLab": 49}
T2 = {
    # 팔: {설정: (rate, top1)}  Outcome Only는 Top-1 없음
    "OutcomeOnly": {"SWE-bench": (1.96, None), "EnterpriseOps-Gym": (0.00, None), "AIOpsLab": (8.16, None), "Total": (2.33, None)},
    "AgentOps": {"SWE-bench": (12.74, 12.75), "EnterpriseOps-Gym": (5.66, 3.77), "AIOpsLab": (10.20, 42.86), "Total": (9.34, 14.79)},
    "LangSmith": {"SWE-bench": (14.71, 29.41), "EnterpriseOps-Gym": (2.83, 3.77), "AIOpsLab": (16.33, 44.90), "Total": (9.34, 21.79)},
    "PROBE": {"SWE-bench": (28.43, 83.33), "EnterpriseOps-Gym": (11.32, 57.55), "AIOpsLab": (30.61, 44.90), "Total": (21.79, 65.37)},
}
# 논문 표 3 (PROBE 전체 파이프라인, 검토된 실패 원인별)
T3 = [
    ("Insufficient validation", 83, 81, 21),
    ("Tool/subprocess failure handling", 47, 20, 3),
    ("State/workflow error", 42, 35, 6),
    ("Patch/submission workflow", 35, 12, 15),
    ("Retry/no-progress loop", 26, 6, 5),
    ("Runtime/environment handling", 24, 14, 6),
]
NT = 257


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, 100 * (c - h)), 2), round(100 * (c + h), 2)]


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [None] * m
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(min(b, c), n, 0.5).pvalue)


def ints(pct, n):
    """pct(소수 2자리 %)가 되는 정수 k 후보(반올림과 내림 둘 다 허용해 구분해서 반환)."""
    rnd = [k for k in range(n + 1) if round(100 * k / n + 1e-9, 2) == pct]
    trunc = [k for k in range(n + 1) if int(100 * k / n * 100 + 1e-9) / 100 == pct]
    return rnd, trunc


# ---------------------------------------------------------------- T1 표 2가 k/n 정수인가, 합이 총계와 맞는가
t1 = {}
K = {arm: {} for arm in T2}
for arm, rows in T2.items():
    for kind, idx in (("rate", 0), ("top1", 1)):
        sums = 0
        ok = True
        cells = {}
        for s in SETTINGS:
            v = rows[s][idx]
            if v is None:
                ok = False
                continue
            rnd, trunc = ints(v, N[s])
            cells[s] = {"printed": v, "k_round": rnd, "k_trunc": trunc}
            k = rnd[0] if rnd else (trunc[0] if trunc else None)
            K[arm][(kind, s)] = k
            sums += k if k is not None else 0
        if not cells:
            continue
        tot = rows["Total"][idx]
        sum_pct = round(100 * sums / NT, 2)
        t1[f"{arm}.{kind}"] = {
            "cells": cells,
            "sum_k": sums,
            "sum_pct": sum_pct,
            "printed_total": tot,
            "total_matches_sum": abs(sum_pct - tot) < 0.006,
        }
OUT["T1_table2_integers"] = t1

# 합이 맞지 않는 칸(LangSmith 재시도 성공률)과 파급
ls_sum = sum(K["LangSmith"][("rate", s)] for s in SETTINGS)
ao_sum = sum(K["AgentOps"][("rate", s)] for s in SETTINGS)
probe_sum = sum(K["PROBE"][("rate", s)] for s in SETTINGS)
oo_sum = sum(K["OutcomeOnly"][("rate", s)] for s in SETTINGS)
OUT["T2_headline"] = {
    "recovered_k": {"OutcomeOnly": oo_sum, "AgentOps": ao_sum, "LangSmith_from_cells": ls_sum, "PROBE": probe_sum},
    "LangSmith_total_printed_pct": 9.34,
    "LangSmith_total_from_cells_pct": round(100 * ls_sum / NT, 2),
    "paper_gap_recovery_pp": round(21.79 - 9.34, 2),
    "gap_recovery_with_cell_sum_pp": round(100 * probe_sum / NT - 100 * ls_sum / NT, 2),
    "paper_gap_top1_pp": round(65.37 - 21.79, 2),
    "text_says_baselines_recover": "본문 4.2절은 요약 기준선 둘이 합쳐 '24 tasks overall'을 회복했다고 쓰고 표 총계는 둘 다 9.34%이지만, LangSmith의 설정별 세 칸(15, 3, 8)의 합은 26(10.12%)이다",
}

# ---------------------------------------------------------------- T3 Wilson 구간
t3 = {}
for arm in T2:
    t3[arm] = {}
    for s in SETTINGS:
        k = K[arm][("rate", s)]
        t3[arm][s] = {"k": k, "n": N[s], "pct": round(100 * k / N[s], 2), "wilson95": wilson(k, N[s])}
    ktot = sum(K[arm][("rate", s)] for s in SETTINGS)
    t3[arm]["Total"] = {"k": ktot, "n": NT, "pct": round(100 * ktot / NT, 2), "wilson95": wilson(ktot, NT)}
OUT["T3_wilson_recovery"] = t3
t3b = {}
for arm in ("AgentOps", "LangSmith", "PROBE"):
    t3b[arm] = {}
    for s in SETTINGS:
        k = K[arm][("top1", s)]
        t3b[arm][s] = {"k": k, "n": N[s], "pct": round(100 * k / N[s], 2), "wilson95": wilson(k, N[s])}
    ktot = sum(K[arm][("top1", s)] for s in SETTINGS)
    t3b[arm]["Total"] = {"k": ktot, "n": NT, "pct": round(100 * ktot / NT, 2), "wilson95": wilson(ktot, NT)}
OUT["T3b_wilson_top1"] = t3b

# ---------------------------------------------------------------- T4 겹침을 모르는 짝지은 McNemar의 범위
# 같은 257개 첫 시도 실패 위에서 팔끼리 짝지어 비교할 수 있다. 그러나 케이스별 결과가 없어
# 두 팔이 함께 해결한 수(o)를 모른다. kP, kB가 정해지면 b = kP-o, c = kB-o, o는 max(0,kP+kB-n)..min(kP,kB).
def mcnemar_range(kP, kB, n):
    lo_o = max(0, kP + kB - n)
    hi_o = min(kP, kB)
    ps = []
    for o in range(lo_o, hi_o + 1):
        b, c = kP - o, kB - o
        ps.append((mcnemar_exact(b, c), o, b, c))
    pmin = min(ps)
    pmax = max(ps)
    return {"kP": kP, "kB": kB, "n": n, "p_best_case": pmin[0], "overlap_at_best": pmin[1], "p_worst_case": pmax[0], "overlap_at_worst": pmax[1], "b_c_at_worst": [pmax[2], pmax[3]]}


t4 = []
labels = []
for arm in ("OutcomeOnly", "AgentOps", "LangSmith"):
    for s in SETTINGS:
        r = mcnemar_range(K["PROBE"][("rate", s)], K[arm][("rate", s)], N[s])
        r.update({"arm": arm, "setting": s})
        t4.append(r)
    r = mcnemar_range(probe_sum, {"OutcomeOnly": oo_sum, "AgentOps": ao_sum, "LangSmith": ls_sum}[arm], NT)
    r.update({"arm": arm, "setting": "Total"})
    t4.append(r)
# Holm(전체 12비교, 가장 불리한 겹침으로): 가장 보수적인 판정
worst = [r["p_worst_case"] for r in t4]
best = [r["p_best_case"] for r in t4]
hw = holm(worst)
hb = holm(best)
for r, a, b in zip(t4, hw, hb):
    r["holm12_worst"] = a
    r["holm12_best"] = b
    r["significant_whatever_overlap"] = a < 0.05
OUT["T4_probe_vs_arms_mcnemar_overlap_bounds"] = t4

# 가장 강한 기준선(설정별)과 PROBE: 논문이 "가장 강한 기준선"으로 부른 비교
strong = {"SWE-bench": "LangSmith", "EnterpriseOps-Gym": "AgentOps", "AIOpsLab": "LangSmith"}
t4b = []
for s in SETTINGS:
    arm = strong[s]
    r = mcnemar_range(K["PROBE"][("rate", s)], K[arm][("rate", s)], N[s])
    r.update({"arm": arm, "setting": s})
    t4b.append(r)
OUT["T4b_probe_vs_strongest_by_setting"] = t4b

# ---------------------------------------------------------------- T5 Top-1: 상수·무작위 기준선
catN = {name: n for name, n, a, rcv in T3}
const_pct = round(100 * max(catN.values()) / NT, 2)
OUT["T5_top1_floor"] = {
    "six_way_uniform_chance_pct": round(100 / 6, 2),
    "majority_class_constant_pct": const_pct,
    "majority_class": max(catN, key=catN.get),
    "AgentOps_top1": 14.79,
    "LangSmith_top1": 21.79,
    "PROBE_top1": 65.37,
    "note": "검토된 원인 6범주 중 최빈 범주를 항상 예측하면 32.30%로 두 요약 기준선의 Top-1보다 높다. 요약 기준선의 Top-1 판정 절차(요약문을 어떻게 범주에 대응시켰는지)는 논문에 없다.",
}

# ---------------------------------------------------------------- T6 표 3 정합과 진단-회복 관계의 범위
cats = []
sA = sR = sC = 0
lo_both = hi_both = lo_rm = hi_rm = 0
for name, n, a, rcv in T3:
    sC += n
    sA += a
    sR += rcv
    # recovered(rcv)와 aligned(a)가 n 안에서 겹치는 수 범위
    both_lo = max(0, rcv + a - n)
    both_hi = min(rcv, a)
    lo_both += both_lo
    hi_both += both_hi
    rm_lo = rcv - both_hi  # 회복했는데 진단이 어긋난 수의 하한
    rm_hi = rcv - both_lo
    lo_rm += rm_lo
    hi_rm += rm_hi
    cats.append({
        "cat": name, "cases": n, "aligned": a, "recovered": rcv,
        "aligned_pct": round(100 * a / n, 2), "recovered_pct": round(100 * rcv / n, 2),
        "recovered_and_aligned_range": [both_lo, both_hi],
        "recovered_but_misaligned_range": [rm_lo, rm_hi],
        "recovered_exceeds_aligned": rcv > a,
    })
mis = NT - sA
OUT["T6_table3"] = {
    "categories": cats,
    "sums": {"cases": sC, "aligned": sA, "recovered": sR},
    "sums_match_printed": sC == 257 and sA == 168 and sR == 56,
    "P_recover_given_aligned_range_pct": [round(100 * lo_both / sA, 1), round(100 * hi_both / sA, 1)],
    "P_recover_given_misaligned_range_pct": [round(100 * lo_rm / mis, 1), round(100 * hi_rm / mis, 1)],
    "recovered_but_misaligned_lower_bound": lo_rm,
    "n_misaligned": mis,
    "category_corr_aligned_vs_recovered": {
        "pearson_r": round(float(pearsonr([c["aligned_pct"] for c in cats], [c["recovered_pct"] for c in cats])[0]), 3),
        "spearman_rho": round(float(spearmanr([c["aligned_pct"] for c in cats], [c["recovered_pct"] for c in cats])[0]), 3),
        "n_categories": 6,
    },
    "note": "표 3은 범주별 주변 빈도만 주므로 회복과 진단 일치의 교차표를 알 수 없다. 패치·제출 범주는 회복(15)이 일치(12)보다 커서 진단이 어긋난 채 회복한 케이스가 3건 이상 있다.",
}
# 검토된 원인 범주 상위 3개 합
OUT["T6_table1_top3"] = {"sum": 83 + 47 + 42, "pct": round(100 * 172 / NT, 2), "printed": 66.93}

# ---------------------------------------------------------------- T7 정확도 총계와 본문 차이 재계산
OUT["T7_text_deltas"] = {
    "swe_top1_gap": round(83.33 - 29.41, 2), "swe_rate_gap": round(28.43 - 14.71, 2),
    "eog_top1_gap": round(57.55 - 3.77, 2), "eog_rate_gap": round(11.32 - 5.66, 2),
    "aiops_top1_gap": round(44.90 - 44.90, 2), "aiops_rate_gap": round(30.61 - 16.33, 2),
    "printed": {"swe": [53.92, 13.72], "eog": [53.78, 5.66], "aiops": [0.0, "30.61 vs 16.33"]},
}

# ---------------------------------------------------------------- T8 검정력: 짝 비교에서 검출 가능한 최소 차이(정확 이항, 겹침이 없을 때 b+c가 최대)
def mde_unpaired(n, p0, power=0.8):
    """겹침 없음(b+c=k1+k0)으로 가정한 보수적 정확 McNemar의 검출 가능한 기준선 대비 차이(근사)."""
    from scipy.stats import binom
    import numpy as np
    best = None
    for d in range(1, n):
        k0 = round(p0 * n)
        k1 = k0 + d
        if k1 > n:
            break
        # 불일치 쌍이 b+c = k0+k1(최대)라 b ~ Bin(b+c, k1/(k0+k1))
        m = k0 + k1
        q = k1 / m
        crit = None
        # 양측 정확 검정의 기각역: b >= u 이고 p<0.05
        for u in range(m // 2 + 1, m + 1):
            if 2 * (1 - binom.cdf(u - 1, m, 0.5)) < 0.05:
                crit = u
                break
        if crit is None:
            continue
        pw = 1 - binom.cdf(crit - 1, m, q)
        if pw >= power:
            best = (d, round(100 * d / n, 1), round(float(pw), 3))
            break
    return best


OUT["T8_mde_pp_for_80pct_power"] = {
    "AIOpsLab_n49_base16pct": mde_unpaired(49, 0.16),
    "SWE_n102_base15pct": mde_unpaired(102, 0.15),
    "EOG_n106_base5pct": mde_unpaired(106, 0.05),
    "note": "겹침이 없다고 가정한 보수적 값(두 팔이 같은 케이스를 거의 안 겹쳐 푼다고 가정). 겹침이 크면 더 작은 차이도 검출된다.",
}

# ---------------------------------------------------------------- T9 단순 재시도 바닥
oo = {s: K["OutcomeOnly"][("rate", s)] for s in SETTINGS}
OUT["T9_retry_floor"] = {
    "OutcomeOnly_recovered": oo_sum,
    "OutcomeOnly_pct_total": round(100 * oo_sum / NT, 2),
    "OutcomeOnly_by_setting": oo,
    "PROBE_over_floor_pp": round(100 * (probe_sum - oo_sum) / NT, 2),
    "note": "Outcome Only는 평가기 피드백만 주고 다시 시도한 팔이라 '그냥 한 번 더'에 가장 가깝지만 피드백 없는 순수 재시도(pass@2)는 없다. 첫 시도 성공 수(전체 과제 수)가 없어 시스템 수준 이득은 계산할 수 없다.",
}

(HERE / "recompute_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote recompute_results.json")
