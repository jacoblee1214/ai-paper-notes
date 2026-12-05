"""Confidence Dichotomy (arXiv:2601.07264, ACL 2026 판) 표 재계산. 인쇄된 표만 입력으로 쓴다(문항별 결과 없음).

실행: python3 -I analysis/recompute.py  -> analysis/recompute_results.json (numpy, scipy)
"""
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "recompute_results.json"
R = {}

# ---------------- 표 1 (Qwen2.5-3B 예비 연구), 표 5 (72B) ----------------
# (데이터셋, 설정) -> (acc %, MCIP)
T1 = {
    "NQ": {"direct": (15.5, .879), "prompt": (34.3, .901), "rl": (43.1, .948)},
    "HotpotQA": {"direct": (18.7, .859), "prompt": (22.4, .911), "rl": (27.4, .967)},
    "AIME2024": {"direct": (12.2, .968), "prompt": (4.4, .915), "rl": (18.2, .868)},
    "AIME2025": {"direct": (15.7, .968), "prompt": (5.8, .904), "rl": (19.8, .879)},
    "MATH-500": {"direct": (63.4, .971), "prompt": (48.6, .913), "rl": (77.0, .890)},
}
T5 = {  # 72B, direct/prompt만
    "NQ": {"direct": (30.0, .908), "prompt": (37.2, .914)},
    "HotpotQA": {"direct": (30.6, .846), "prompt": (43.1, .863)},
    "AIME2024": {"direct": (12.0, .943), "prompt": (12.0, .918)},
    "AIME2025": {"direct": (12.0, .956), "prompt": (8.0, .910)},
    "MATH-500": {"direct": (73.6, .962), "prompt": (64.9, .944)},
}
SEARCH = ["NQ", "HotpotQA"]
CODE = ["AIME2024", "AIME2025", "MATH-500"]


def deltas(T):
    out = {}
    for d, v in T.items():
        o = {"prompt_minus_direct": round(v["prompt"][1] - v["direct"][1], 3),
             "acc_change_prompt": round(v["prompt"][0] - v["direct"][0], 1)}
        if "rl" in v:
            o["rl_minus_direct"] = round(v["rl"][1] - v["direct"][1], 3)
            o["rl_minus_prompt"] = round(v["rl"][1] - v["prompt"][1], 3)
            o["acc_change_rl"] = round(v["rl"][0] - v["direct"][0], 1)
        out[d] = o
    return out


R["t1_deltas_3B"] = deltas(T1)
R["t5_deltas_72B"] = deltas(T5)
pm = [T1[d]["prompt"][1] for d in T1]
R["t1_prompted_mcip"] = {"values": pm, "mean": round(float(np.mean(pm)), 4), "sd": round(float(np.std(pm, ddof=1)), 4),
                         "range": [min(pm), max(pm)]}
for s in ("direct", "prompt", "rl"):
    R[f"t1_mean_mcip_{s}"] = {"search": round(float(np.mean([T1[d][s][1] for d in SEARCH])), 4),
                              "code": round(float(np.mean([T1[d][s][1] for d in CODE])), 4)}
# 부호 패턴: 3B 10칸(데이터셋 x {prompt, rl}), 72B 5칸
sign3 = {d: (np.sign(T1[d]["prompt"][1] - T1[d]["direct"][1]), np.sign(T1[d]["rl"][1] - T1[d]["direct"][1])) for d in T1}
R["t1_sign_pattern"] = {d: [int(a), int(b)] for d, (a, b) in sign3.items()}
# 차이의 차이 (DiD): 탐색 평균 변화 - 코드 평균 변화
for s in ("prompt", "rl"):
    ds = np.mean([T1[d][s][1] - T1[d]["direct"][1] for d in SEARCH])
    dc = np.mean([T1[d][s][1] - T1[d]["direct"][1] for d in CODE])
    R[f"t1_did_{s}"] = {"search_mean_delta": round(float(ds), 4), "code_mean_delta": round(float(dc), 4), "did": round(float(ds - dc), 4)}
ds = np.mean([T5[d]["prompt"][1] - T5[d]["direct"][1] for d in SEARCH])
dc = np.mean([T5[d]["prompt"][1] - T5[d]["direct"][1] for d in CODE])
R["t5_did_prompt"] = {"search_mean_delta": round(float(ds), 4), "code_mean_delta": round(float(dc), 4), "did": round(float(ds - dc), 4)}
# 정확도 변화와 MCIP 변화의 상관 (프롬프트 도구 사용, 3B+72B 10점)
xs = [T1[d]["prompt"][0] - T1[d]["direct"][0] for d in T1] + [T5[d]["prompt"][0] - T5[d]["direct"][0] for d in T5]
ys = [T1[d]["prompt"][1] - T1[d]["direct"][1] for d in T1] + [T5[d]["prompt"][1] - T5[d]["direct"][1] for d in T5]
rho, p = stats.spearmanr(xs, ys)
R["t1t5_prompt_acc_change_vs_mcip_change_spearman"] = {"rho": round(float(rho), 3), "p": round(float(p), 4), "n_points": len(xs)}

# MCIP 차이의 검출에 필요한 오답 수(두 집단 독립 근사, z=1.96): n = 2 (z s / delta)^2 per group
need = {}
for d, v in T1.items():
    for a, b in (("direct", "prompt"), ("direct", "rl")):
        dl = abs(v[b][1] - v[a][1])
        need[f"{d}:{a}->{b}"] = {"delta": round(dl, 3), **{f"n_wrong_needed_sd{int(s*100):02d}": int(math.ceil(2 * (1.96 * s / dl) ** 2)) for s in (0.10, 0.15)}}
R["mcip_required_n_wrong"] = need
# 72B AIME: 25문항으로 정수 정합
def n_for(percs, nmax):
    return [n for n in range(1, nmax + 1) if all(any(round(100 * k / n, 1) == p for k in range(n + 1)) for p in percs)]
R["t5_aime_implied_n_le30"] = {"AIME2025_72B_[12.0,8.0]": n_for([12.0, 8.0], 30), "AIME2024_72B_[12.0]": n_for([12.0], 30)}

# ---------------- 표 2 (검색 에이전트 주 결과) ----------------
# 모델 -> 방법 -> [NQ(acc,ece,brier,auroc), Hotpot, SimpleQA]
def row(*v):
    return [tuple(v[i:i + 4]) for i in (0, 4, 8)]
T2 = {
    "Qwen2.5-3B": {
        "vanilla": row(43.1, .528, .519, .600, 27.4, .699, .686, .599, 34.8, .610, .587, .702),
        "temp": row(43.1, .500, .489, .600, 27.4, .674, .651, .599, 34.8, .583, .549, .702),
        "mash": row(43.4, .479, .470, .612, 28.9, .656, .631, .598, 35.1, .589, .560, .696),
        "brier1": row(22.3, .091, .091, .941, 24.3, .148, .148, .902, 21.2, .027, .027, .983),
        "brier13": row(44.5, .307, .313, .677, 28.5, .329, .329, .651, 35.8, .203, .203, .740),
        "mscr": row(45.5, .303, .303, .699, 29.2, .286, .289, .688, 36.6, .192, .191, .763)},
    "Qwen2.5-7B": {
        "vanilla": row(61.1, .363, .367, .563, 54.8, .424, .423, .551, 40.7, .441, .398, .776),
        "temp": row(61.1, .311, .330, .563, 54.8, .371, .380, .551, 40.7, .385, .347, .776),
        "mash": row(67.0, .309, .315, .543, 55.6, .421, .422, .521, 41.5, .465, .420, .775),
        "brier1": row(65.2, .221, .242, .693, 48.7, .330, .358, .583, 24.4, .050, .053, .940),
        "brier13": row(67.7, .281, .293, .629, 52.8, .368, .379, .600, 40.5, .177, .176, .798),
        "mscr": row(69.3, .238, .255, .637, 56.8, .326, .348, .641, 40.9, .150, .156, .837)},
    "Qwen3-4B": {
        "vanilla": row(45.7, .452, .438, .634, 46.6, .408, .391, .671, 42.2, .287, .210, .874),
        "temp": row(45.7, .380, .377, .634, 46.6, .343, .340, .671, 42.2, .254, .198, .874),
        "mash": row(36.3, .543, .514, .645, 35.5, .498, .457, .695, 37.4, .299, .213, .859),
        "brier1": row(28.5, .115, .120, .918, 36.6, .184, .186, .856, 33.1, .036, .033, .973),
        "brier13": row(44.2, .274, .274, .718, 45.0, .281, .281, .727, 40.1, .127, .127, .912),
        "mscr": row(45.5, .272, .272, .724, 45.9, .269, .270, .740, 41.8, .106, .106, .929)},
}
DS = ["NQ", "HotpotQA", "SimpleQA-verified"]
N_ASSUMED = {"NQ": 3610, "HotpotQA": 7405, "SimpleQA-verified": 1000}  # 논문 미보고. Search-R1 표준 검증/시험 크기(가정), SimpleQA-verified는 논문 §4.1.3

# 본문 주장 검산: ECE 상대 감소 최대치, AUROC 상대 개선 최대치
best_ece, best_auc = (0, None), (0, None)
rel = {}
for m, mm in T2.items():
    for j, d in enumerate(DS):
        v, c = mm["vanilla"][j], mm["mscr"][j]
        re_ = (v[1] - c[1]) / v[1]
        ra = (c[3] - v[3]) / v[3]
        rel[f"{m}:{d}"] = {"ece_rel_reduction": round(re_, 4), "auroc_rel_gain": round(ra, 4), "acc_change": round(c[0] - v[0], 1)}
        if re_ > best_ece[0]: best_ece = (re_, f"{m}:{d}")
        if ra > best_auc[0]: best_auc = (ra, f"{m}:{d}")
R["t2_mscr_vs_vanilla"] = rel
R["claim_ece_up_to_68pct"] = {"max_rel_reduction": round(best_ece[0], 4), "where": best_ece[1]}
R["claim_auroc_up_to_17pct"] = {"max_rel_gain": round(best_auc[0], 4), "where": best_auc[1]}

# 부호 검정: MSCR이 weighted Brier(1/3)보다 정확도와 ECE 둘 다 나은 칸
cnt = 0
cells = []
for m, mm in T2.items():
    for j, d in enumerate(DS):
        a, b = mm["mscr"][j], mm["brier13"][j]
        ok = a[0] >= b[0] and a[1] <= b[1]
        cnt += ok
        cells.append({"cell": f"{m}:{d}", "mscr_acc_ge": a[0] >= b[0], "mscr_ece_le": a[1] <= b[1], "d_acc": round(a[0] - b[0], 1), "d_ece": round(a[1] - b[1], 3)})
R["mscr_vs_brier13"] = {"cells_better_in_both": cnt, "of": 9, "two_sided_sign_p_cells": round(float(stats.binomtest(cnt, 9, .5).pvalue), 4),
                        "two_sided_sign_p_if_3_independent_runs": round(float(stats.binomtest(3, 3, .5).pvalue), 3), "cells": cells}

# 정확도 차이(MSCR - vanilla)의 z: 독립 두 비율 근사(짝지으면 더 작은 SE, 따라서 보수적), 가정한 n. Holm 9칸
zs = []
for m, mm in T2.items():
    for j, d in enumerate(DS):
        n = N_ASSUMED[d]
        p1, p2 = mm["vanilla"][j][0] / 100, mm["mscr"][j][0] / 100
        se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
        z = (p2 - p1) / se
        zs.append((f"{m}:{d}", round(100 * (p2 - p1), 1), round(z, 2), 2 * (1 - stats.norm.cdf(abs(z)))))
order = sorted(range(len(zs)), key=lambda i: zs[i][3])
holm = {}
mx = 0
for r, i in enumerate(order):
    adj = min(1.0, (len(zs) - r) * zs[i][3])
    mx = max(mx, adj)
    holm[zs[i][0]] = mx
R["acc_mscr_vs_vanilla_assumed_n_unpaired"] = [{"cell": c, "d_acc_pts": da, "z": z, "p": round(p, 4), "p_holm": round(holm[c], 4)} for c, da, z, p in zs]

# ---------------- ECE는 거의 '확신 수준과 정확도의 격차' ----------------
def bss_const(acc, ece, brier):
    """확신이 한 값(c = acc+ece, 전 구간 과신 가정의 상한)으로 고정일 때의 Brier와 비교."""
    c = min(1.0, acc + ece)
    bconst = acc * (1 - c) ** 2 + (1 - acc) * c ** 2
    base = acc * (1 - acc)  # 정확도만 말하는 기준 예측기의 Brier
    return {"acc": round(acc, 3), "c_upper": round(c, 3), "brier_reported": brier, "brier_const_c": round(bconst, 3),
            "brier_base_rate": round(base, 3), "bss_vs_base_rate": round(1 - brier / base, 3)}

rows = []
for m, mm in T2.items():
    for meth, vals in mm.items():
        for j, d in enumerate(DS):
            a, e, b, au = vals[j]
            rows.append({"table": "2", "model": m, "method": meth, "data": d, "auroc": au, "ece": e, **bss_const(a / 100, e, b)})
T4 = {  # SimpleTIR vs CAR(MSCR), 3B. Acc@32 평균. (acc, ece, brier, auroc)
    "AIME2024": {"vanilla": (18.2, .692, .630, .489), "mscr": (20.8, .573, .485, .548)},
    "AIME2025": {"vanilla": (19.8, .687, .632, .498), "mscr": (21.1, .519, .410, .695)},
    "MATH-500": {"vanilla": (77.0, .151, .193, .622), "mscr": (76.9, .057, .168, .636)},
    "AIME2026": {"vanilla": (11.2, .756, .676, .499), "mscr": (18.2, .550, .432, .749)},
    "OlympiadBench": {"vanilla": (45.6, .437, .435, .514), "mscr": (47.1, .327, .351, .658)},
}
for d, mm in T4.items():
    for meth, (a, e, b, au) in mm.items():
        rows.append({"table": "4/11", "model": "Qwen2.5-3B(TIR)", "method": meth, "data": d, "auroc": au, "ece": e, **bss_const(a / 100, e, b)})
T3 = {  # Serper: (acc, ece, brier, auroc) vanilla / mscr
    "Qwen2.5-3B": {"vanilla": (76.18, .213, .219, .659), "mscr": (76.18, .175, .175, .823)},
    "Qwen2.5-7B": {"vanilla": (70.28, .204, .204, .831), "mscr": (71.01, .176, .180, .790)},
    "Qwen3-4B": {"vanilla": (85.27, .140, .140, .825), "mscr": (84.97, .034, .073, .765)},
    "Qwen2.5-14B(T10)": {"vanilla": (82.0, .107, .150, .732), "mscr": (83.6, .070, .121, .803)},
}
for m, mm in T3.items():
    for meth, (a, e, b, au) in mm.items():
        rows.append({"table": "3/10", "model": m, "method": meth, "data": "SimpleQA-verified(Serper)", "auroc": au, "ece": e, **bss_const(a / 100, e, b)})
R["level_gap_rows"] = rows
# 바닐라(에이전트가 거의 상수 확신): brier_reported / brier_const 비
van = [r for r in rows if r["method"] == "vanilla"]
R["vanilla_brier_ratio_to_const"] = {"mean": round(float(np.mean([r["brier_reported"] / r["brier_const_c"] for r in van])), 3),
                                     "min": round(min(r["brier_reported"] / r["brier_const_c"] for r in van), 3),
                                     "max": round(max(r["brier_reported"] / r["brier_const_c"] for r in van), 3), "n_rows": len(van)}
mscr_rows = [r for r in rows if r["method"] == "mscr"]
R["mscr_bss_vs_base_rate"] = {"n_rows": len(mscr_rows), "n_negative": sum(r["bss_vs_base_rate"] < 0 for r in mscr_rows),
                              "values": {f"{r['model']}:{r['data']}": r["bss_vs_base_rate"] for r in mscr_rows}}
R["vanilla_bss_vs_base_rate"] = {"n_rows": len(van), "n_negative": sum(r["bss_vs_base_rate"] < 0 for r in van),
                                 "values": {f"{r['model']}:{r['data']}": r["bss_vs_base_rate"] for r in van}}
# 바닐라 ECE와 정확도의 관계: ECE ~ c - acc (c 고정 ~0.9-0.97) -> ECE 대 acc 직선
xs = np.array([r["acc"] for r in van if r["table"] == "2" or r["table"] == "4/11"])
ys = np.array([r["ece"] for r in van if r["table"] == "2" or r["table"] == "4/11"])
sl, ic, rr, pp, se = stats.linregress(xs, ys)
R["vanilla_ece_vs_acc_regression"] = {"n": int(len(xs)), "slope": round(float(sl), 3), "intercept": round(float(ic), 3), "r2": round(float(rr ** 2), 3)}
# 위 직선에서 검색 행과 코드 행이 따로 떨어지는가: 도구 유형 더미 추가
isc = np.array([1.0 if r["table"] == "4/11" else 0.0 for r in van if r["table"] in ("2", "4/11")])
X = np.column_stack([np.ones_like(xs), xs, isc])
beta, res, *_ = np.linalg.lstsq(X, ys, rcond=None)
resid = ys - X @ beta
s2 = resid @ resid / (len(ys) - 3)
cov = s2 * np.linalg.inv(X.T @ X)
R["vanilla_ece_vs_acc_with_tooltype_dummy"] = {"beta_const": round(float(beta[0]), 3), "beta_acc": round(float(beta[1]), 3), "beta_code_dummy": round(float(beta[2]), 3),
                                               "se_dummy": round(float(math.sqrt(cov[2, 2])), 3), "n": int(len(ys)),
                                               "note": "행들이 같은 모델·같은 데이터에서 반복되어 독립이 아님. 점추정 참고용"}

# ---------------- 표 3: 정수 정합으로 유효 표본 수 역산 ----------------
imp = {}
for m, vals in (("Qwen2.5-3B", [76.18, 76.18]), ("Qwen2.5-7B", [70.28, 71.01]), ("Qwen3-4B", [85.27, 84.97])):
    imp[m] = [n for n in range(1, 1001) if all(any(abs(100 * k / n - p) < 0.005 for k in range(n + 1)) for p in vals)]
R["t3_implied_effective_n_le1000"] = imp

# Table 3: ECE / AUROC 방향
R["t3_directions"] = {m: {"d_ece": round(v["mscr"][1] - v["vanilla"][1], 3), "d_auroc": round(v["mscr"][3] - v["vanilla"][3], 3), "d_acc": round(v["mscr"][0] - v["vanilla"][0], 2)} for m, v in T3.items()}

# ---------------- 표 8: MSCR 계수 변화에 따른 정확도 산포 ----------------
T8 = {"vanilla": (43.1, 27.4, 34.8), "brier1": (22.3, 24.3, 21.2), "brier13": (44.5, 28.5, 35.8), "mscr_main(.5,.5)": (45.5, 29.2, 36.6),
      "(.5,1)": (44.2, 36.5, 36.5), "(1,.5)": (44.5, 33.7, 36.5), "(.75,.25)": (45.2, 32.3, 36.0), "(.25,.75)": (44.0, 38.5, 36.6)}
mscr6 = [v for k, v in T8.items() if k.startswith("mscr") or k.startswith("(")]
R["t8_mscr_variants_acc_spread"] = {ds_: {"values": [v[i] for v in mscr6], "min": min(v[i] for v in mscr6), "max": max(v[i] for v in mscr6),
                                          "sd": round(float(np.std([v[i] for v in mscr6], ddof=1)), 2)} for i, ds_ in enumerate(["NQ", "HotpotQA", "SimpleQA-verified"])}
R["t8_main_config_rank_in_hotpot_acc"] = sorted([v[1] for v in mscr6], reverse=True).index(29.2) + 1

# ---------------- 표 4 정합: 본문 인용 퍼센트 ----------------
R["t11_text_claims"] = {"aime2026_ece_rel": round((.756 - .550) / .756, 3), "olympiad_ece_rel": round((.437 - .327) / .437, 3)}

# ---------------- ECE 추정기 잡음 ----------------
def e_abs_dev(n, p):
    """정확히 보정된 한 구간(표본 n, 참 정확도 p)에서 E|k/n - p|."""
    k = np.arange(n + 1)
    w = stats.binom.pmf(k, n, p)
    return float(np.sum(w * np.abs(k / n - p)))

floor = {}
for n in (30, 100, 500, 1000, 3610, 7405):
    for nb in (1, 3, 5, 10):
        nm = max(1, n // nb)
        floor[f"n={n},bins={nb}"] = round(e_abs_dev(nm, 0.5), 4)
R["ece_noise_floor_calibrated_p0.5"] = floor
# 과신 에이전트(확신 c 한 구간): ECE = c - acc 의 표준오차 = sqrt(acc(1-acc)/n)
se_tab = {}
for d, n in N_ASSUMED.items():
    se_tab[d] = {"n_assumed": n, **{f"se_at_acc{int(a*100)}": round(math.sqrt(a * (1 - a) / n), 4) for a in (0.2, 0.43, 0.7)}}
se_tab["AIME(30문항, 군집 SE 상한)"] = {"n_assumed": 30, **{f"se_at_acc{int(a*100)}": round(math.sqrt(a * (1 - a) / 30), 4) for a in (0.2, 0.43, 0.7)}}
R["ece_se_single_bin"] = se_tab
# 32회 반복 표본의 설계 효과 (군집 내 상관 rho)
R["design_effect_32_samples"] = {f"rho={r}": round(1 + 31 * r, 1) for r in (0.1, 0.3, 0.5, 0.8)}
R["effective_n_from_960_samples"] = {f"rho={r}": round(960 / (1 + 31 * r), 1) for r in (0.1, 0.3, 0.5, 0.8)}

# ---------------- 사후 재보정 가능성(이분 정규 가정, 가정 명시) ----------------
def binormal_posthoc_brier(acc, auroc):
    """정답/오답의 점수가 같은 분산의 정규분포이고 d'가 AUROC로 정해진다고 가정할 때,
    점수 단조 변환으로(ECE=0) 달성 가능한 최소 Brier = E[p(1-p)] (p = 사후확률)."""
    d = math.sqrt(2) * stats.norm.ppf(auroc)
    xs_ = np.linspace(-8, 8 + d, 20001)
    f1 = stats.norm.pdf(xs_, d, 1) * acc       # 정답
    f0 = stats.norm.pdf(xs_, 0, 1) * (1 - acc)  # 오답
    tot = f1 + f0
    post = np.where(tot > 0, f1 / np.maximum(tot, 1e-300), 0)
    return float(np.trapz(tot * post * (1 - post), xs_))

pr = {}
for m, mm in T2.items():
    for j, d in enumerate(DS):
        for meth in ("vanilla", "mscr"):
            a, e, b, au = mm[meth][j]
            pr[f"{m}:{d}:{meth}"] = {"brier_reported": b, "brier_posthoc_min_binormal": round(binormal_posthoc_brier(a / 100, au), 3), "auroc": au}
R["posthoc_recalibration_floor_binormal"] = pr
R["posthoc_note"] = "이분 정규 가정에서 같은 점수 순서를 단조 변환해 얻는 Brier 하한. 실제 분포가 다르면 달라지는 민감도 값이며 재현 결과가 아님"


# ---------------- 보상 식 검산 (식 1, 2) ----------------
def r_brier(c, q, lam):
    return c - lam * (q - c) ** 2

def r_mscr(c, q, b1, b2):
    return c * (1 + b1 * (1 - (1 - q) ** 2)) - (1 - c) * b2 * q ** 2

qs = np.linspace(0, 1, 101)
ratio = [r_mscr(c, q, .5, .5) / r_brier(c, q, 1 / 3) for c in (0, 1) for q in qs if abs(r_brier(c, q, 1 / 3)) > 1e-9]
R["mscr_05_05_vs_brier_1_3"] = {"ratio_min": round(min(ratio), 9), "ratio_max": round(max(ratio), 9),
    "note": "R_MSCR(b,b) = (1+b) c - b (q-c)^2 = (1+b) * R_Brier(lambda=b/(1+b)). b=.5 -> lambda=1/3, 배율 1.5. GRPO 이점 (r-mu)/(sigma+eps)는 양의 배율에 불변"}
# 최적 확신(참 정확도 p가 주어졌을 때 기대 보상을 최대화하는 q)
def qstar_mscr(p, b1, b2):
    qq = np.linspace(0, 1, 100001)
    e = p * (1 + b1 * (1 - (1 - qq) ** 2)) - (1 - p) * b2 * qq ** 2
    return float(qq[np.argmax(e)])
qt = {}
for b in [(.5, .5), (.5, 1.0), (1.0, .5), (.75, .25), (.25, .75)]:
    qt[str(b)] = {f"p={p}": {"numeric": round(qstar_mscr(p, *b), 3), "closed_form": round(p * b[0] / (p * b[0] + (1 - p) * b[1]), 3)} for p in (.2, .4, .6, .8)}
R["mscr_optimal_confidence_q_star"] = qt

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, len(R), "keys")
