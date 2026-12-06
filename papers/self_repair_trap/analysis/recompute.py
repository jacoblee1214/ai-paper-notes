"""Escaping the Self-Repair Trap (arXiv:2608.05917) 인쇄된 표 재계산.

입력은 논문 표 1-11과 본문(5.2, 4.4)에서 옮긴 값이다. 문항별 결과가 없으므로 모든 짝 비교는
'합이 주어진 두 통과 수의 가능한 겹침 전체'에 대한 정확 McNemar 범위로 낸다.
실행: python3 -I recompute.py  (numpy, scipy) -> recompute_results.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binom, norm

OUT = {}
N500 = 500
N362 = 362

# ---------------------------------------------------------------- 표 1 (Pass, KG, RE, TF, EO)
T1 = {
    "TOGA/CodeBERT": (23.00, 14.54, 1.00, 12.60, 63.40),
    "TOGLL/CodeGen-350M": (26.20, 18.37, 35.60, 24.00, 14.20),
    "TOGLL/CodeParrot-110M": (22.60, 16.13, 40.80, 23.80, 12.80),
    "LLM-AG/CodeT5": (8.80, 8.75, 73.80, 16.40, 1.00),
    "TECO/CodeT5": (25.60, 24.19, 24.00, 21.20, 29.20),
    "Direct/Qwen": (55.00, 50.76, 21.60, 23.40, 0.00),
    "Direct/GPT-5-mini": (61.40, 54.58, 21.40, 17.20, 0.00),
    "ChatAssert/Qwen": (68.40, 59.00, 28.40, 0.80, 2.40),
    "ChatAssert/GPT-5-mini": (73.20, 61.56, 25.40, 0.20, 1.20),
    "DCAware/Qwen": (80.80, 73.20, 7.40, 11.80, 0.00),
    "DCAware/GPT-5-mini": (88.20, 78.17, 4.20, 7.60, 0.00),
}
# 표 3, 5, 9 (Pass, KG, RE, TF, EO)
T3 = {
    "Qwen/w/o Test Class": (68.00, 59.36, 12.80, 19.20, 0.00),
    "Qwen/w/o Focal Class": (65.60, 58.57, 11.40, 23.00, 0.00),
    "Qwen/w/o Callees": (70.20, 62.00, 7.00, 22.80, 0.00),
    "Qwen/Full": (72.40, 65.92, 6.00, 21.60, 0.00),
    "GPT/w/o Test Class": (76.60, 66.18, 9.00, 14.20, 0.20),
    "GPT/w/o Focal Class": (74.20, 65.41, 13.00, 12.80, 0.00),
    "GPT/w/o Callees": (78.00, 69.22, 6.80, 15.00, 0.20),
    "GPT/Full": (80.40, 70.23, 5.80, 13.60, 0.20),
}
T5 = {
    "Qwen/None": (72.40, 65.92, 6.00, 21.60, 0.00),
    "Qwen/Locals": (72.40, 66.05, 5.40, 22.00, 0.20),
    "Qwen/DCAware": (80.80, 73.20, 7.40, 11.80, 0.00),
    "GPT/None": (80.40, 70.23, 5.80, 13.60, 0.20),
    "GPT/Locals": (84.40, 71.64, 4.80, 10.60, 0.20),
    "GPT/DCAware": (88.20, 78.17, 4.20, 7.60, 0.00),
}
T9 = {
    "Qwen/w/o Static": (64.00, 59.81, 21.60, 14.40, 0.00),
    "Qwen/w/o Dynamic": (72.40, 65.92, 6.00, 21.60, 0.00),
    "Qwen/DCAware": (80.80, 73.20, 7.40, 11.80, 0.00),
    "GPT/w/o Static": (77.40, 68.82, 18.20, 4.40, 0.00),
    "GPT/w/o Dynamic": (80.40, 70.23, 5.80, 13.60, 0.20),
    "GPT/DCAware": (88.20, 78.17, 4.20, 7.60, 0.00),
}


def check_rows():
    res = {}
    for name, tab in [("T1", T1), ("T3", T3), ("T5", T5), ("T9", T9)]:
        for k, v in tab.items():
            s = round(v[0] + v[2] + v[3] + v[4], 2)
            # Pass, RE, TF, EO 는 500개 중 개수의 비율이어야 한다
            kint = [abs(x * N500 / 100 - round(x * N500 / 100)) < 1e-6 for x in (v[0], v[2], v[3], v[4])]
            res[f"{name}/{k}"] = {"sum": s, "sum_is_100": abs(s - 100) < 1e-6, "all_k_over_500": all(kint)}
    return res


OUT["T1_row_sums"] = check_rows()
OUT["T1_all_ok"] = all(r["sum_is_100"] and r["all_k_over_500"] for r in OUT["T1_row_sums"].values())

# 표 사이 일치: Full = None = w/o Dynamic, DCAware = 표 1 = 표 5 = 표 9
cons = {}
for m, t1k in (("Qwen", "DCAware/Qwen"), ("GPT", "DCAware/GPT-5-mini")):
    cons[f"{m} DCAware 표1=표5=표9"] = (T1[t1k] == T5[f"{m}/DCAware"] == T9[f"{m}/DCAware"])
    cons[f"{m} Full=None=w/o Dynamic"] = (T3[f"{m}/Full"][:2] == T5[f"{m}/None"][:2] == T9[f"{m}/w/o Dynamic"][:2])
OUT["T2_cross_table"] = cons


# ---------------------------------------------------------------- Wilson
def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


OUT["T3_wilson_pass"] = {
    k: {"k": round(v[0] * 5), "pct": v[0], "lo": round(100 * wilson(round(v[0] * 5), N500)[0], 2),
        "hi": round(100 * wilson(round(v[0] * 5), N500)[1], 2)}
    for k, v in T1.items()
}


# ---------------------------------------------------------------- 정확 McNemar 범위
def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * binom.cdf(min(b, c), n, 0.5))


def mcn_range(ka, kb, n=N500):
    """A가 ka개, B가 kb개를 통과, 둘 다 통과한 수 n11 의 가능한 범위 전체에서 p 의 최소·최대"""
    lo = max(0, ka + kb - n)
    hi = min(ka, kb)
    ps = []
    for n11 in range(lo, hi + 1):
        ps.append((mcnemar_p(ka - n11, kb - n11), n11))
    pmin = min(ps)
    pmax = max(ps)
    return {"ka": ka, "kb": kb, "diff": ka - kb, "p_best": pmin[0], "n11_best": pmin[1], "p_worst": pmax[0],
            "n11_worst": pmax[1], "b_worst": ka - pmax[1], "c_worst": kb - pmax[1]}


def k(v):
    return round(v[0] * 5)


COMP = []


def add(label, a, b):
    r = mcn_range(k(a), k(b))
    r["label"] = label
    COMP.append(r)


for m, s in (("Qwen", "Qwen"), ("GPT-5-mini", "GPT-5-mini")):
    d, c, dc = T1[f"Direct/{m}"], T1[f"ChatAssert/{m}"], T1[f"DCAware/{m}"]
    add(f"{m}: ChatAssert 대 Direct", c, d)
    add(f"{m}: DCAware 대 Direct", dc, d)
    add(f"{m}: DCAware 대 ChatAssert", dc, c)
for m in ("Qwen", "GPT"):
    for v in ("w/o Test Class", "w/o Focal Class", "w/o Callees"):
        add(f"{m}: Full 대 {v}", T3[f"{m}/Full"], T3[f"{m}/{v}"])
    add(f"{m}: Locals 대 None", T5[f"{m}/Locals"], T5[f"{m}/None"])
    add(f"{m}: DCAware 대 None", T5[f"{m}/DCAware"], T5[f"{m}/None"])
    add(f"{m}: DCAware 대 Locals", T5[f"{m}/DCAware"], T5[f"{m}/Locals"])
    add(f"{m}: DCAware 대 w/o Static", T9[f"{m}/DCAware"], T9[f"{m}/w/o Static"])
    add(f"{m}: w/o Dynamic 대 w/o Static", T9[f"{m}/w/o Dynamic"], T9[f"{m}/w/o Static"])
# 4.4절 GPT-5 (92.20/82.17, 61.60/53.46, 73.80/59.61)
for lab, a, b in (("GPT-5: DCAware 대 Direct", 92.20, 61.60), ("GPT-5: DCAware 대 ChatAssert", 92.20, 73.80),
                  ("GPT-5: ChatAssert 대 Direct", 73.80, 61.60)):
    r = mcn_range(round(a * 5), round(b * 5))
    r["label"] = lab
    COMP.append(r)


def holm(ps, alpha=0.05):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [None] * m
    running = 0.0
    for rank, i in enumerate(order):
        a = min(1.0, (m - rank) * ps[i])
        running = max(running, a)
        adj[i] = running
    return adj


adj = holm([c["p_worst"] for c in COMP])
for c, a in zip(COMP, adj):
    c["holm_worst"] = a
    c["verdict"] = ("모든 겹침에서 유의(Holm 후)" if a < 0.05 else
                    ("겹침에 따라 갈림" if c["p_best"] < 0.05 else "모든 겹침에서 유의하지 않음"))
OUT["T4_mcnemar_ranges"] = COMP
OUT["T4_family_size_m"] = len(COMP)

# ---------------------------------------------------------------- Shared KG: 바닥 위 닫힘, 손익분기 SD
SH = [
    # (라벨, n, 방법별 Shared KG, Trivial)
    ("표2a Qwen", 152, {"Direct": 92.77, "ChatAssert": 87.54, "DCAware": 93.72}, 39.83),
    ("표2b GPT", 183, {"Direct": 91.65, "ChatAssert": 86.31, "DCAware": 92.83}, 41.88),
    ("표4a Qwen", 176, {"w/o Test Class": 92.56, "w/o Focal Class": 93.34, "w/o Callees": 91.72, "Full": 92.83}, 36.73),
    ("표4b GPT", 213, {"w/o Test Class": 90.25, "w/o Focal Class": 91.05, "w/o Callees": 92.28, "Full": 92.01}, 38.10),
    ("표6a Qwen", 223, {"None": 92.66, "Locals": 93.13, "DCAware": 95.58}, 35.68),
    ("표6b GPT", 263, {"None": 90.87, "Locals": 88.66, "DCAware": 92.32}, 37.35),
    ("표10a Qwen", 178, {"w/o Static": 93.90, "w/o Dynamic": 92.78, "DCAware": 96.15}, 40.92),
    ("표10b GPT", 215, {"w/o Static": 91.83, "w/o Dynamic": 92.08, "DCAware": 92.07}, 41.31),
    ("표11", 273, {"Qwen DCAware": 92.17, "GPT DCAware": 90.14}, 36.47),
]
PAIRS = [
    ("표2a Qwen", "ChatAssert", "Direct"), ("표2a Qwen", "DCAware", "Direct"), ("표2a Qwen", "DCAware", "ChatAssert"),
    ("표2b GPT", "ChatAssert", "Direct"), ("표2b GPT", "DCAware", "Direct"), ("표2b GPT", "DCAware", "ChatAssert"),
    ("표4a Qwen", "Full", "w/o Focal Class"), ("표4b GPT", "Full", "w/o Callees"),
    ("표6a Qwen", "DCAware", "None"), ("표6a Qwen", "DCAware", "Locals"),
    ("표6b GPT", "Locals", "None"), ("표6b GPT", "DCAware", "None"),
    ("표10a Qwen", "DCAware", "w/o Dynamic"), ("표10a Qwen", "DCAware", "w/o Static"),
    ("표10b GPT", "DCAware", "w/o Dynamic"), ("표11", "Qwen DCAware", "GPT DCAware"),
]
shd = {lab: (n, d, t) for lab, n, d, t in SH}
sg = []
for lab, a, b in PAIRS:
    n, d, t = shd[lab]
    delta = (d[a] - d[b]) / 100
    clos_a = (d[a] - t) / (100 - t)
    clos_b = (d[b] - t) / (100 - t)
    be = abs(delta) * math.sqrt(n) / 1.959964  # 짝 차이의 문항별 SD 가 이보다 작아야 95% 유의
    row = {"table": lab, "n": n, "A": a, "B": b, "delta_pp": round(100 * delta, 2),
           "closure_A": round(clos_a, 4), "closure_B": round(clos_b, 4),
           "breakeven_sd_d": round(be, 3)}
    for sd in (0.05, 0.10, 0.20, 0.30):
        z = delta / (sd / math.sqrt(n))
        row[f"p_if_sd_{sd}"] = float(2 * (1 - norm.cdf(abs(z))))
    sg.append(row)
OUT["T5_shared_kg"] = sg

# ---------------------------------------------------------------- KG / Pass 분해(근사: 분모 500 대 362)
dec = {}
for m, nm in (("Qwen", "Qwen"), ("GPT-5-mini", "GPT-5-mini")):
    for meth in ("Direct", "ChatAssert", "DCAware"):
        p, kg = T1[f"{meth}/{m}"][0], T1[f"{meth}/{m}"][1]
        dec[f"{meth}/{m}"] = {"pass": p, "KG": kg, "KG_over_pass": round(kg / p, 4)}
for m in ("Qwen", "GPT-5-mini"):
    dd = dec[f"Direct/{m}"]
    for meth in ("ChatAssert", "DCAware"):
        x = dec[f"{meth}/{m}"]
        dKG = x["KG"] - dd["KG"]
        dP = x["pass"] - dd["pass"]
        expl = dP * dd["KG_over_pass"]  # 통과 증가분이 Direct 와 같은 강도를 가졌다면 얻을 KG
        dec[f"{meth}-Direct/{m}"] = {"dKG": round(dKG, 2), "dPass": round(dP, 2),
                                    "KG_gain_if_same_strength": round(expl, 2),
                                    "pass_share_of_KG_gain": round(expl / dKG, 3)}
# 4.4절 GPT-5
g5 = {"Direct": (61.60, 53.46), "ChatAssert": (73.80, 59.61), "DCAware": (92.20, 82.17)}
for kx, (p, kg) in g5.items():
    dec[f"{kx}/GPT-5"] = {"pass": p, "KG": kg, "KG_over_pass": round(kg / p, 4)}
OUT["T6_kg_pass_decomposition"] = dec

# ---------------------------------------------------------------- 그림 4 (픽셀에서 읽은 값, +-1%p)
F4 = {
    "Qwen": {"cum": [49.1, 66.0, 68.4], "kg": [87.5, 77.7, 59.2]},
    "GPT": {"cum": [65.5, 72.3, 73.2], "kg": [82.4, 71.6, 43.0]},
}
f4 = {}
for m, d in F4.items():
    cum = d["cum"]
    cnt = [cum[0], cum[1] - cum[0], cum[2] - cum[1]]
    n_all = [round(c * N500 / 100) for c in cnt]
    n_valid = [round(c * N362 / 100) for c in cnt]  # 변이 유효 362 가 500과 같은 비율이라는 근사
    n_all_lo = [max(0, round((c - 1.0) * N500 / 100)) for c in cnt]
    n_all_hi = [round((c + 1.0) * N500 / 100) for c in cnt]
    f4[m] = {"cum_read": cum, "newly_kg_read": d["kg"], "newly_pass_pct": [round(c, 1) for c in cnt],
             "approx_problems_of_500": n_all, "approx_problems_mutation_valid": n_valid}
    # 구간별 KG 평균의 표준오차: 문항별 SD 를 0.2, 0.3 으로 가정
    for sd in (0.2, 0.3):
        f4[m][f"se_pp_if_sd_{sd}"] = [round(100 * sd / math.sqrt(max(1, v)), 1) for v in n_valid]
OUT["F4_stage_groups"] = f4

# ---------------------------------------------------------------- 비용·시간 검산
T7 = {"Qwen": {"Direct": (349.14, 18.21, 19.15, 0.20), "ChatAssert": (8881.96, 3156.73, 1474.63, 18.08),
               "DCAware": (6796.23, 3369.95, 148.16, 5.73)},
      "GPT": {"Direct": (349.10, 0.00, 30.75, 4.21), "ChatAssert": (10271.60, 840.03, 1941.51, 51.06),
              "DCAware": (6816.10, 1296.90, 163.74, 11.78)}}
cost = {}
for meth, (pr, ca, co, sec) in T7["GPT"].items():
    c = ((pr - ca) * 0.25 + ca * 0.025 + co * 2.00) / 1e6 * 500
    cost[meth] = round(c, 3)
OUT["T7_cost_usd_gpt5mini_recomputed"] = cost  # 표 8: 0.07, 3.13, 0.87
OUT["T7_ratios"] = {
    "DCAware/ChatAssert cost": round(cost["DCAware"] / cost["ChatAssert"], 3),
    "DCAware/Direct cost": round(cost["DCAware"] / cost["Direct"], 2),
    "time reduction vs ChatAssert Qwen": round(1 - 5.73 / 18.08, 3),
    "time reduction vs ChatAssert GPT": round(1 - 11.78 / 51.06, 3),
    "DCAware/Direct time Qwen": round(5.73 / 0.20, 1),
    "DCAware/Direct time GPT": round(11.78 / 4.21, 2),
    "completion DCAware/ChatAssert GPT": round(163.74 / 1941.51, 3),
}

# ---------------------------------------------------------------- 5.2절 가드레일 통제
GR = {"Qwen Direct": ((55.00, 50.76), (54.40, 49.48)), "Qwen ChatAssert": ((68.40, 59.00), (68.20, 58.12)),
      "GPT Direct": ((61.40, 54.58), (59.60, 53.39)), "GPT ChatAssert": ((73.20, 61.56), (73.40, 56.87))}
OUT["T8_guardrail_control"] = {k2: {"dPass": round(b[0] - a[0], 2), "dKG": round(b[1] - a[1], 2)} for k2, (a, b) in GR.items()}

# ---------------------------------------------------------------- 바닥
floors = {}
for lab, n, d, t in SH[:2]:
    floors[lab] = {"trivial": t, "range_above_floor_pp": round(100 - t, 2)}
OUT["T9_floors"] = floors
# 변이 유효 비율
OUT["T10_mutation_valid"] = {"valid": N362, "of": N500, "excluded": N500 - N362, "excluded_pct": round(100 * (N500 - N362) / N500, 1)}


# ---------------------------------------------------------------- RE 주장(RQ2): 짝 없는 Fisher 정확 검정(겹침을 모르므로 짝 검정 대신 보수적 참고)
from scipy.stats import fisher_exact
re_cmp = {}
for m, (full, a, b) in {"Qwen": (T3["Qwen/Full"], T3["Qwen/w/o Test Class"], T3["Qwen/w/o Focal Class"]),
                        "GPT": (T3["GPT/Full"], T3["GPT/w/o Test Class"], T3["GPT/w/o Focal Class"])}.items():
    for lab, x in (("w/o Test Class", a), ("w/o Focal Class", b)):
        kf, kx = round(full[2] * 5), round(x[2] * 5)
        _, pv = fisher_exact([[kf, N500 - kf], [kx, N500 - kx]])
        re_cmp[f"{m}: RE Full {kf}/500 대 {lab} {kx}/500"] = pv
OUT["T11_RE_unpaired_fisher"] = re_cmp
print(re_cmp)

# 그림 4 단계 간 차이의 z (문항별 SD 0.2/0.3 가정, 독립 두 집단 근사)
f4z = {}
for m, d in OUT["F4_stage_groups"].items():
    kgv = d["newly_kg_read"]
    for sd in (0.2, 0.3):
        se = d[f"se_pp_if_sd_{sd}"]
        f4z[f"{m} sd{sd} 단계1-단계2~5"] = round((kgv[0] - kgv[1]) / math.hypot(se[0], se[1]), 2)
        f4z[f"{m} sd{sd} 단계1-단계>5"] = round((kgv[0] - kgv[2]) / math.hypot(se[0], se[2]), 2)
OUT["F4_stage_z"] = f4z
print(f4z)

Path(__file__).with_name("recompute_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
print("T1 all ok:", OUT["T1_all_ok"], OUT["T2_cross_table"])
for c in COMP:
    print(f"{c['label']:34s} {c['ka']:3d} vs {c['kb']:3d} best {c['p_best']:.2e} worst {c['p_worst']:.2e} holm {c['holm_worst']:.3f} {c['verdict']}")
for r in sg:
    print(r["table"], r["A"], "vs", r["B"], "d", r["delta_pp"], "breakeven", r["breakeven_sd_d"], "clos", r["closure_A"], r["closure_B"])
print(json.dumps(dec, ensure_ascii=False))
print(json.dumps(f4, ensure_ascii=False))
print(OUT["T7_cost_usd_gpt5mini_recomputed"], OUT["T7_ratios"], OUT["T8_guardrail_control"])
