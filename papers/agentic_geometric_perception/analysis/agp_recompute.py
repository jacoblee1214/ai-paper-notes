"""Agentic Geometric Perception (arXiv:2612.06322v1) 표 재계산과 통계 점검.

입력은 논문의 인쇄된 표와 그림 주석(표 1, 3, 4, 5, S2, S3, S9, S14, 그림 S2·S3·6)을 옮겨 적은 것이다.
난수, 재표집, 학습 반복, 모델 추론은 없다(구간은 이항·t 분포의 해석식, 부호 뒤집기 검정은 2^7 = 128가지 전수).
결과는 agp_results.json 에 쓴다.

실행: python3 -I analysis/agp_recompute.py
"""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = {}


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


# ---------------------------------------------------------------- 표 1
# (이름, 방향 +1 높을수록 좋음 / -1 낮을수록 좋음, 최강 기존, [GPT-6 Astra, Claude Opus 5.5, Gemini 4 Argon, Kimi K3.1], 인쇄된 변화)
T1 = [
    ("상대 회전 MegaUnScene MRE", -1, 11.99, [7.78, 8.53, 7.03, 10.31], [-35, -29, -41, -14], "pct"),
    ("내부 파라미터 InFlux fx recall", +1, 41.3, [68.3, 56.1, 43.6, 30.4], [65, 36, 6, -26], "pct"),
    ("시각 오도메트리 Princeton365 ATE", -1, 22.8, [13.5, 16.3, 14.2, 20.5], [-41, -29, -38, -10], "pct"),
    ("3D 점 추적 TAPVid-3D 3D-AJ", +1, 26.4, [36.0, 30.9, 30.8, 25.2], [36, 17, 17, -5], "pct"),
    ("2D 점 추적 EgoPoints d_avg", +1, 58.9, [69.6, 65.0, 66.7, 64.6], [18, 10, 13, 10], "pct"),
    ("2D 점 추적 ITTO-MOSE AJ", +1, 43.0, [49.2, 44.9, 47.5, 41.8], [14, 4, 10, -3], "pct"),
    ("6D 자세 EgoXtreme 박스 있음", +1, 61.3, [79.2, 73.6, 75.9, 59.9], [29, 20, 24, -2], "pct"),
    ("6D 자세 EgoXtreme 박스 없음", +1, 34.4, [70.8, 65.1, 65.1, 44.3], [106, 89, 89, 29], "pct"),
    ("사람 동작 EMDB-2 W-MPJPE", -1, 171.6, [132.4, 139.0, 138.0, 172.4], [-23, -19, -20, 0], "pct"),
    ("절대 깊이 HAMMER d1", +1, 71.4, [68.6, 74.3, 66.4, 68.9], [-4, 4, -7, -4], "pct"),
    ("절대 깊이 DIODE d1", +1, 74.8, [76.6, 79.4, 79.1, 77.2], [2, 6, 6, 3], "pct"),
    ("스테레오 LayeredFlow EPE", -1, 4.29, [0.87, 1.27, 1.36, 6.97], [-80, -70, -68, 62], "pct"),
    ("광학 흐름 LayeredFlow EPE", -1, 12.77, [2.21, 6.03, 6.02, 17.86], [-83, -53, -53, 40], "pct"),
    ("동적 NVS NVIDIA Dynamic PSNR", +1, 27.21, [28.03, 27.60, 27.13, 26.29], [0.82, 0.39, -0.08, -0.92], "db"),
    ("정적 NVS Mip-NeRF360 12뷰 PSNR", +1, 20.51, [21.66, 21.61, 20.96, 19.51], [1.15, 1.10, 0.45, -1.00], "db"),
    ("정적 NVS Mip-NeRF360 24뷰 PSNR", +1, 24.25, [25.22, 25.17, 24.77, 22.81], [0.97, 0.92, 0.52, -1.44], "db"),
]
agents = ["GPT-6 Astra", "Claude Opus 5.5", "Gemini 4 Argon", "Kimi K3.1"]
t1 = {"settings": [], "wins": {}, "printed_mismatch": []}
wins = [0] * 4
for name, d, prior, vals, printed, kind in T1:
    row = {"name": name, "prior_best": prior, "agent": vals, "better": [], "recomputed_change": [], "printed_change": printed}
    for a, v in enumerate(vals):
        better = (v - prior) * d > 0
        row["better"].append(bool(better))
        wins[a] += int(better)
        if kind == "pct":
            ch = round(100 * (v / prior - 1))
        else:
            ch = round(v - prior, 2)
        row["recomputed_change"].append(ch)
        tol = 1 if kind == "pct" else 0.011
        if abs(ch - printed[a]) > tol:
            t1["printed_mismatch"].append({"setting": name, "agent": agents[a], "printed": printed[a], "recomputed": ch})
    # 논문 숫자 요인: 낮을수록 좋음 prior/x, 높을수록 좋음 x/prior (GPT-6)
    row["factor_gpt"] = round(prior / vals[0] if d < 0 else vals[0] / prior, 3)
    t1["settings"].append(row)
t1["wins"] = {agents[a]: wins[a] for a in range(4)}
OUT["table1"] = t1

# ---------------------------------------------------------------- 표 3: 오라클, 고정 프로그램
# (이름, 방향, 표 1의 최강, 표 3의 최강, 오라클, 고정 프로그램, 에이전트, 오라클이 실제 선택인가)
T3 = [
    ("상대 회전", -1, 11.99, 11.99, 7.13, 13.37, 7.78, True),
    ("내부 파라미터", +1, 41.3, 41.3, 47.9, 47.2, 68.3, True),
    ("시각 오도메트리", -1, 22.8, 22.8, 19.1, 20.2, 13.5, True),
    ("3D 점 추적", +1, 26.4, 26.4, 29.0, 25.3, 36.0, True),
    ("2D 추적 EgoPoints", +1, 58.9, 58.9, 61.7, 62.1, 69.6, True),
    ("2D 추적 ITTO", +1, 43.0, 43.0, 44.0, 45.3, 49.2, True),
    ("6D 자세 박스", +1, 61.3, 61.3, 69.3, 65.3, 79.2, True),
    ("6D 자세 박스 없음", +1, 34.4, 34.4, 39.2, 53.8, 70.8, True),
    ("절대 깊이 HAMMER", +1, 71.4, 71.4, 86.4, 51.2, 68.6, True),
    ("절대 깊이 DIODE", +1, 74.8, 74.8, 90.9, 83.1, 76.6, True),
    ("스테레오", -1, 4.29, 4.29, 3.40, 3.19, 0.87, True),
    ("광학 흐름", -1, 12.77, 12.77, 10.50, 12.58, 2.21, True),
    ("동적 NVS", +1, 27.21, 27.21, 27.22, 26.75, 28.03, False),
    ("정적 NVS 12뷰", +1, 20.51, 19.49, 19.49, 21.58, 21.66, False),
    ("정적 NVS 24뷰", +1, 24.25, 24.02, 24.02, 25.32, 25.22, False),
]
t3 = {"rows": []}
cnt = dict(agent_gt_oracle=0, agent_gt_fixed=0, fixed_gt_prior=0, oracle_gt_prior=0, agent_gt_oracle_real=0, real_n=0)
for name, d, p1, p3, orc, fix, ag, real in T3:
    r = dict(name=name, prior_t1=p1, prior_t3=p3, oracle=orc, fixed=fix, agent=ag, oracle_is_selection=real)
    r["agent_gt_oracle"] = bool((ag - orc) * d > 0)
    r["agent_gt_fixed"] = bool((ag - fix) * d > 0)
    r["fixed_gt_prior"] = bool((fix - p3) * d > 0)
    r["oracle_gt_prior"] = bool((orc - p3) * d > 0)
    cnt["agent_gt_oracle"] += r["agent_gt_oracle"]
    cnt["agent_gt_fixed"] += r["agent_gt_fixed"]
    cnt["fixed_gt_prior"] += r["fixed_gt_prior"]
    cnt["oracle_gt_prior"] += r["oracle_gt_prior"]
    if real:
        cnt["real_n"] += 1
        cnt["agent_gt_oracle_real"] += r["agent_gt_oracle"]
    # 점수 회수 비율: (오라클 - 최강)/(에이전트 - 최강)
    gain_agent = (ag - p3) * d
    r["oracle_share_of_agent_gain"] = round(((orc - p3) * d) / gain_agent, 3) if gain_agent > 0 else None
    r["fixed_share_of_agent_gain"] = round(((fix - p3) * d) / gain_agent, 3) if gain_agent > 0 else None
    t3["rows"].append(r)
t3["counts"] = cnt
# 동적 NVS: 표 S14의 장면별 점수로 상위 세 방법의 장면별 최선(오라클)을 다시 만든다
spline = np.array([24.43, 28.37, 25.50, 24.19, 33.72, 28.66, 25.61])
dynpoint = np.array([22.77, 27.63, 24.69, 25.37, 31.34, 29.30, 24.59])
mosca = np.array([23.27, 27.30, 24.65, 24.28, 33.38, 27.62, 25.07])
t3["dvs_oracle_from_S14"] = round(float(np.max([spline, dynpoint, mosca], axis=0).mean()), 2)
t3["dvs_oracle_printed"] = 27.22
OUT["table3"] = t3

# ---------------------------------------------------------------- 표 4: 도구 분해
# (이름, 방향, 최강, 직접, 모델 도구 없음, 있음)
T4 = [
    ("상대 회전", -1, 11.99, 12.89, 8.78, 7.78),
    ("내부 파라미터", +1, 41.3, 23.9, 66.1, 68.3),
    ("시각 오도메트리", -1, 22.8, None, 14.7, 13.5),
    ("3D 점 추적", +1, 26.4, 11.9, 29.8, 36.0),
    ("2D EgoPoints", +1, 58.9, 44.4, 62.4, 69.6),
    ("2D ITTO", +1, 43.0, 25.1, 44.0, 49.2),
    ("6D 박스", +1, 61.3, 59.9, 75.5, 79.2),
    ("6D 박스 없음", +1, 34.4, 46.7, 65.1, 70.8),
    ("사람 동작", -1, 171.6, None, 401.8, 132.4),
    ("HAMMER", +1, 71.4, None, 75.1, 68.6),
    ("DIODE", +1, 74.8, None, 75.5, 76.6),
    ("스테레오", -1, 4.29, None, 1.56, 0.87),
    ("광학 흐름", -1, 12.77, None, 2.10, 2.21),
    ("동적 NVS", +1, 27.21, None, 27.39, 28.03),
    ("정적 NVS 12뷰", +1, 20.51, None, 19.96, 21.66),
    ("정적 NVS 24뷰", +1, 24.25, None, 24.16, 25.22),
]
t4 = {"rows": [], "direct_worse_than_prior": 0, "direct_n": 0, "notools_beats_prior": 0, "notools_fails": [], "tools_worse_than_notools": []}
shares = []
for name, d, prior, direct, wo, wi in T4:
    r = dict(name=name, prior=prior, direct=direct, no_models=wo, with_models=wi)
    if direct is not None:
        t4["direct_n"] += 1
        t4["direct_worse_than_prior"] += int((direct - prior) * d < 0)
        r["agent_gt_direct"] = bool((wi - direct) * d > 0)
    r["no_models_beats_prior"] = bool((wo - prior) * d > 0)
    if not r["no_models_beats_prior"]:
        t4["notools_fails"].append(name)
    t4["notools_beats_prior"] += int(r["no_models_beats_prior"])
    if (wo - wi) * d > 0:
        t4["tools_worse_than_notools"].append(name)
    full = (wi - prior) * d
    if full > 0 and wo is not None:
        s = ((wo - prior) * d) / full
        r["share_of_gain_without_models"] = round(float(s), 3)
        shares.append(s)
    t4["rows"].append(r)
sh = [x for x in shares if x is not None]
t4["share_without_models_median_clipped"] = round(float(np.median(np.clip(sh, -5, 5))), 3)
t4["share_without_models_list"] = [round(float(x), 3) for x in sh]
OUT["table4"] = t4

# ---------------------------------------------------------------- 표 5: 추론 노력
# (이름, 방향, 최강, [낮음, 중간, 최고], [분 낮음, 중간, 최고])
T5 = [
    ("상대 회전", -1, 11.99, [10.54, 8.60, 7.78], [1.7, 3.2, 7.4]),
    ("내부 파라미터", +1, 41.3, [56.6, 64.2, 68.3], [14, 24, 43]),
    ("시각 오도메트리", -1, 22.8, [14.0, 15.4, 13.5], [21, 24, 35]),
    ("3D 점 추적", +1, 26.4, [28.1, 33.4, 36.0], [5.4, 14, 26]),
    ("2D EgoPoints", +1, 58.9, [66.1, 68.5, 69.6], [3.9, 6.7, 14]),
    ("2D ITTO", +1, 43.0, [45.4, 46.4, 49.2], [2.2, 6.5, 16]),
    ("6D 박스", +1, 61.3, [76.4, 75.5, 79.2], [5.5, 12, 21]),
    ("6D 박스 없음", +1, 34.4, [61.8, 67.0, 70.8], [7.1, 15, 26]),
    ("사람 동작", -1, 171.6, [169.9, 133.8, 132.4], [19, 19, 24]),
    ("HAMMER", +1, 71.4, [64.6, 62.7, 68.6], [1.3, 2.5, 9.2]),
    ("DIODE", +1, 74.8, [79.9, 81.0, 76.6], [1.5, 2.5, 8.2]),
    ("스테레오", -1, 4.29, [1.82, 1.67, 0.87], [1.6, 3.7, 11]),
    ("광학 흐름", -1, 12.77, [5.29, 2.53, 2.21], [2.6, 7.8, 18]),
    ("동적 NVS", +1, 27.21, [27.30, 27.83, 28.03], [6.3, 11, 17]),
    ("정적 NVS 12뷰", +1, 20.51, [21.23, 21.61, 21.66], [19, 24, 25]),
    ("정적 NVS 24뷰", +1, 24.25, [24.92, 25.23, 25.22], [20, 31, 33]),
]
t5 = {"rows": [], "low_beats_prior": 0, "nonmonotone": [], "best_not_highest": []}
for name, d, prior, acc, mins in T5:
    low_b = (acc[0] - prior) * d > 0
    t5["low_beats_prior"] += int(low_b)
    sc = [a * d for a in acc]
    mono = sc[0] <= sc[1] <= sc[2]
    if not mono:
        t5["nonmonotone"].append(name)
    if int(np.argmax(sc)) != 2:
        t5["best_not_highest"].append(name)
    t5["rows"].append(dict(name=name, prior=prior, acc=acc, minutes=mins, low_beats_prior=bool(low_b),
                           minutes_ratio_high_over_low=round(mins[2] / mins[0], 1)))
OUT["table5"] = t5

# ---------------------------------------------------------------- 그림 S2: 가장 어려운 30%
S2 = [("상대 회전", 9, 30), ("내부 파라미터", 16, 30), ("시각 오도메트리", 13, 20), ("3D 점 추적", 38, 45),
      ("2D EgoPoints", 28, 30), ("2D ITTO", 11, 13), ("6D 박스", 13, 39), ("6D 박스 없음", 20, 43),
      ("HAMMER", 6, 30), ("DIODE", 5, 30), ("스테레오", 23, 30), ("광학 흐름", 28, 30)]
k = sum(a for _, a, _ in S2)
n = sum(b for _, _, b in S2)
OUT["fig_s2_hardest30"] = {
    "pooled": [k, n, round(100 * k / n, 1)],
    "mean_of_benchmark_fractions": round(100 * float(np.mean([a / b for _, a, b in S2])), 1),
    "per_benchmark": {nm: round(100 * a / b, 1) for nm, a, b in S2},
    "wilson_pooled_naive": wilson(k, n),
    "note": "논문 본문 57%, 부록 51-58%. 표본이 겹치지 않는 이항이 아니라(6D 자세는 이미지 안 인스턴스) 구간은 참고용",
}

# ---------------------------------------------------------------- 그림 6: 에이전트가 제거한 오차와 더한 오차(그림에 적힌 값)
F6 = [("광학 흐름", 0.1, 92), ("스테레오", 0.2, 87), ("내부 파라미터", 0.3, 81), ("시각 오도메트리", 8, 59),
      ("2D EgoPoints", 0.1, 47), ("3D 점 추적", 0.1, 46), ("2D ITTO", 0.1, 23), ("상대 회전", 13, 28),
      ("DIODE", 24, 31), ("HAMMER", 38, 16)]
OUT["fig6_net"] = [dict(name=a, added=b, removed=c, net=round(c - b, 1)) for a, b, c in F6]

# ---------------------------------------------------------------- 표 S9: EgoXtreme 조건별
# 조건 10개: n, [FoundPose, GigaPose, PicoPose, MegaPose, PicoPose+refiner, GPT, Opus, Gemini, Kimi] 회수율
S9n = [10, 11, 27, 30, 30, 29, 17, 18, 21, 19]
S9_box = [
    [20.0, 30.0, 50.0, 40.0, 50.0, 70.0, 70.0, 70.0, 60.0],
    [27.3, 18.2, 27.3, 27.3, 27.3, 63.6, 63.6, 63.6, 45.5],
    [51.9, 63.0, 88.9, 81.5, 92.6, 96.3, 92.6, 88.9, 85.2],
    [16.7, 46.7, 76.7, 60.0, 76.7, 96.7, 80.0, 80.0, 76.7],
    [43.3, 53.3, 73.3, 66.7, 76.7, 93.3, 93.3, 93.3, 86.7],
    [44.8, 44.8, 55.2, 65.5, 58.6, 100.0, 89.7, 89.7, 79.3],
    [70.6, 52.9, 70.6, 70.6, 70.6, 76.5, 70.6, 82.4, 29.4],
    [16.7, 5.6, 11.1, 33.3, 16.7, 27.8, 16.7, 44.4, 11.1],
    [42.9, 33.3, 61.9, 57.1, 66.7, 76.2, 76.2, 71.4, 52.4],
    [5.3, 15.8, 21.1, 15.8, 26.3, 42.1, 42.1, 42.1, 15.8],
]
S9_nob = [
    [20.0, 30.0, 30.0, 30.0, 30.0, 70.0, 80.0, 70.0, 60.0],
    [0.0, 9.1, 18.2, 9.1, 18.2, 72.7, 63.6, 72.7, 54.5],
    [44.4, 40.7, 44.4, 40.7, 51.9, 96.3, 92.6, 70.4, 81.5],
    [33.3, 26.7, 33.3, 26.7, 36.7, 96.7, 76.7, 76.7, 63.3],
    [36.7, 40.0, 60.0, 40.0, 63.3, 86.7, 86.7, 80.0, 66.7],
    [13.8, 24.1, 17.2, 13.8, 17.2, 69.0, 62.1, 75.9, 41.4],
    [52.9, 47.1, 47.1, 47.1, 47.1, 76.5, 64.7, 70.6, 23.5],
    [5.6, 5.6, 5.6, 5.6, 5.6, 22.2, 22.2, 22.2, 5.6],
    [47.6, 23.8, 47.6, 42.9, 47.6, 61.9, 57.1, 61.9, 19.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 21.1, 21.1, 31.6, 0.0],
]
names9 = ["FoundPose+refiner", "GigaPose+refiner", "PicoPose", "MegaPose", "PicoPose+refiner", "GPT-6 Astra", "Claude Opus 5.5", "Gemini 4 Argon", "Kimi K3.1"]
s9 = {"n_total": sum(S9n), "cells": 10}
for tag, tab in (("boxes", S9_box), ("noboxes", S9_nob)):
    arr = np.array(tab)
    ks = np.rint(arr / 100 * np.array(S9n)[:, None]).astype(int)
    rec_err = float(np.abs(ks / np.array(S9n)[:, None] * 100 - arr).max())
    totals = ks.sum(axis=0)
    agg = (totals / sum(S9n) * 100).round(1)
    d = {"counts_per_method": dict(zip(names9, totals.tolist())),
         "aggregate_recomputed": dict(zip(names9, agg.tolist())),
         "max_rounding_error_pp": round(rec_err, 2)}
    pico = ks[:, 4]
    for a in (5, 6, 7, 8):
        diff_cells = (ks[:, a] / np.array(S9n) - pico / np.array(S9n)) * 100
        wins_c = int((diff_cells > 0).sum())
        ties = int((diff_cells == 0).sum())
        # 셀 단위 부호 뒤집기 전수 검정(2^10)
        d_obs = diff_cells.sum()
        cnt_ge = 0
        tot = 0
        for signs in itertools.product([1, -1], repeat=10):
            tot += 1
            if abs(float(np.dot(signs, diff_cells))) >= abs(d_obs) - 1e-9:
                cnt_ge += 1
        # 인스턴스 단위 McNemar 구간(짝 정보 없음): 양쪽 성공 수 x가 가능한 범위에서 p의 최소·최대
        kA, kB, N = int(totals[a]), int(totals[4]), sum(S9n)
        ps = []
        for x in range(max(0, kA + kB - N), min(kA, kB) + 1):
            b, c = kA - x, kB - x
            if b + c > 0:
                ps.append(stats.binomtest(b, b + c, 0.5).pvalue)
        d[names9[a]] = {
            "cells_agent_better": wins_c, "cells_tied": ties,
            "cell_signflip_p": round(cnt_ge / tot, 4),
            "mean_cell_diff_pp": round(float(diff_cells.mean()), 1),
            "instance_mcnemar_p_range": [float(f"{min(ps):.3g}"), float(f"{max(ps):.3g}")],
            "agent_wilson": wilson(kA, N), "pico_refiner_wilson": wilson(kB, N),
        }
    s9[tag] = d
OUT["tableS9_egoxtreme"] = s9

# ---------------------------------------------------------------- 표 S3: 상대 회전 RA15, RA30 (n = 100쌍)
S3 = {"VGGT-Omega": (56, 72), "GPT-6 직접": (54, 72), "GPT-6 Astra(Codex)": (67, 76), "Claude Opus 5.5": (62, 77),
      "Gemini 4 Argon": (73, 84), "Kimi K3.1": (59, 69)}
s3 = {"n": 100, "wilson": {}, "mcnemar_p_range_vs_VGGT-Omega": {}}
for nm, (a15, a30) in S3.items():
    s3["wilson"][nm] = {"RA15": [a15, wilson(a15, 100)], "RA30": [a30, wilson(a30, 100)]}
for nm in ("GPT-6 Astra(Codex)", "Claude Opus 5.5", "Gemini 4 Argon", "Kimi K3.1", "GPT-6 직접"):
    res = {}
    for j, tag in enumerate(("RA15", "RA30")):
        kA, kB, N = S3[nm][j], S3["VGGT-Omega"][j], 100
        ps = []
        for x in range(max(0, kA + kB - N), min(kA, kB) + 1):
            b, c = kA - x, kB - x
            if b + c > 0:
                ps.append(stats.binomtest(b, b + c, 0.5).pvalue)
        res[tag] = [float(f"{min(ps):.3g}"), float(f"{max(ps):.3g}")]
    s3["mcnemar_p_range_vs_VGGT-Omega"][nm] = res
OUT["tableS3_relrot"] = s3

# ---------------------------------------------------------------- 표 S14: 동적 NVS 장면 7개, 짝지은 비교
agents_dvs = {
    "GPT-6 Astra": [23.28, 28.61, 27.16, 25.57, 36.25, 29.88, 25.49],
    "Claude Opus 5.5": [23.63, 27.75, 26.90, 26.00, 36.01, 29.18, 23.74],
    "Gemini 4 Argon": [22.46, 28.12, 26.43, 24.24, 34.18, 29.56, 24.91],
    "Kimi K3.1": [21.89, 27.99, 26.94, 25.54, 30.74, 26.31, 24.64],
}
refs = {"SplineGS(논문 값)": spline, "MoSca(저자 재평가)": mosca}
dvs = {"mean_check": {"SplineGS": round(float(spline.mean()), 2), "MoSca": round(float(mosca.mean()), 2),
                      **{a: round(float(np.mean(v)), 2) for a, v in agents_dvs.items()}}, "tests": []}
plist = []
for rn, rv in refs.items():
    for an, av in agents_dvs.items():
        dd = np.array(av) - rv
        m, s = dd.mean(), dd.std(ddof=1)
        t = m / (s / np.sqrt(7))
        p_t = 2 * stats.t.sf(abs(t), 6)
        half = stats.t.ppf(0.975, 6) * s / np.sqrt(7)
        obs = abs(dd.sum())
        flip = sum(abs(float(np.dot(sg, dd))) >= obs - 1e-9 for sg in itertools.product([1, -1], repeat=7)) / 128
        dvs["tests"].append({"ref": rn, "agent": an, "mean_diff": round(float(m), 2),
                             "ci95": [round(float(m - half), 2), round(float(m + half), 2)],
                             "scenes_better": int((dd > 0).sum()), "t_p": round(float(p_t), 3), "signflip_p": round(flip, 3),
                             "per_scene_diff": [round(float(x), 2) for x in dd]})
        plist.append(p_t)
adj = holm(np.array(plist))
for t_, a_ in zip(dvs["tests"], adj):
    t_["holm8_t_p"] = round(a_, 3)
OUT["tableS14_dvs"] = dvs

# ---------------------------------------------------------------- 표 S11: 절대 깊이 보조 지표(Rel)
rel = {"HAMMER": {"agent": [33.3, 28.8, 31.2, 32.8], "best_existing": ("Depth Anything 3 (nested)", 23.6),
                  "MoGe-3 L": 27.1, "MoGe-2": 29.3, "UniK3D": 34.9},
       "DIODE": {"agent": [14.0, 13.5, 13.8, 14.1], "best_existing": ("MoGe-2", 15.9)}}
for k_, v in rel.items():
    v["agents_better_than_best_existing_Rel"] = [x < v["best_existing"][1] for x in v["agent"]]
OUT["tableS11_rel"] = rel

# ---------------------------------------------------------------- 표 S2: 비용 산술
T_S2 = [
    # 이름, n 표본, 기존 최강 초, GPT 분, Opus 분, GPT 입력 토큰(M, 중앙값)
    ("상대 회전", 100, 13, 7, 9, 0.8), ("내부 파라미터", 100, 6.4, 43, 33, 8.1), ("시각 오도메트리", 66, 29, 35, 51, 6.4),
    ("3D 점 추적", 150, 5.2, 26, 29, 4.2), ("2D EgoPoints", 100, 12, 14, 11, 2.2), ("2D ITTO", 44, 9.0, 16, 9, 3.4),
    ("6D 박스", 100, 0.26, 21, 12, 2.5), ("6D 박스 없음", 100, 0.34, 26, 11, 2.7), ("사람 동작", 25, None, 24, 52, 4.3),
    ("HAMMER", 100, 0.06, 9, 10, 0.8), ("DIODE", 100, 0.45, 8, 10, 0.7), ("스테레오", 100, 0.09, 11, 9, 0.9),
    ("광학 흐름", 100, 0.09, 18, 10, 2.2), ("동적 NVS", 7, 2781, 17, 22, 2.1), ("정적 NVS 12뷰", 7, 109, 25, 106, 6.2),
    ("정적 NVS 24뷰", 7, 207, 33, 104, 8.7),
]
cost = {"rows": []}
tot_n = tot_min_g = tot_min_o = tot_tok = 0.0
for nm, n_, base, g, o, tok in T_S2:
    r = dict(name=nm, n=n_, baseline_s=base, gpt_min=g, opus_min=o, gpt_tokens_M=tok)
    if base:
        r["gpt_over_baseline_x"] = round(g * 60 / base, 1)
    tot_n += n_
    tot_min_g += n_ * g
    tot_min_o += n_ * o
    tot_tok += n_ * tok
    cost["rows"].append(r)
ratios = [r["gpt_over_baseline_x"] for r in cost["rows"] if "gpt_over_baseline_x" in r]
cost["totals"] = {
    "sessions_per_agent": int(tot_n),
    "gpt_wallclock_hours_median_based": round(tot_min_g / 60, 1),
    "opus_wallclock_hours_median_based": round(tot_min_o / 60, 1),
    "gpt_input_tokens_M_median_based": round(tot_tok, 0),
    "main_plus_ablation_sessions_lower_bound": int(tot_n) * 7,
    "ratio_min": min(ratios), "ratio_max": max(ratios), "ratio_median": float(np.median(ratios)),
    "settings_agent_faster_than_baseline": [r["name"] for r in cost["rows"] if r.get("gpt_over_baseline_x", 9) < 1],
}
cost["note"] = "중앙값 x 표본 수는 총합이 아니라 규모 추정. 입력 토큰만(출력, 캐시 구분 없음), 달러 비용은 가격표가 없어 계산하지 않음"
OUT["tableS2_cost"] = cost

# ---------------------------------------------------------------- 표 S10: 사람 동작 보조 지표
OUT["tableS10_secondary"] = {
    "W-MPJPE": {"agent_gpt": 132.4, "best": ("DuoMo", 171.6)},
    "WA-MPJPE": {"agent_gpt": 52.4, "best": ("DuoMo", 67.6)},
    "RTE": {"agent_gpt": 0.91, "best": ("GENMO", 1.2)},
    "Jitter": {"agent_gpt": 7.5, "best": ("GVHMR+HTD-Refine", 7.2), "agent_worse": True},
    "FS": {"agent_gpt": 4.9, "best": ("GVHMR", 3.5), "agent_worse": True},
    "note": "발 미끄러짐과 떨림은 최강 기존보다 나쁘다. 주 지표만 개선",
}

(HERE / "agp_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
print("wins per agent", t1["wins"], "mismatches", len(t1["printed_mismatch"]))
print("table3", t3["counts"], "dvs oracle", t3["dvs_oracle_from_S14"])
print("table4", t4["direct_worse_than_prior"], "/", t4["direct_n"], "no-model beats", t4["notools_beats_prior"], t4["notools_fails"])
print("table5 low beats", t5["low_beats_prior"], "nonmono", t5["nonmonotone"], "best not highest", t5["best_not_highest"])
print("hardest30", OUT["fig_s2_hardest30"]["pooled"], OUT["fig_s2_hardest30"]["mean_of_benchmark_fractions"])
print("S9 total", s9["n_total"], s9["boxes"]["aggregate_recomputed"], s9["noboxes"]["aggregate_recomputed"])
print("cost", cost["totals"])
