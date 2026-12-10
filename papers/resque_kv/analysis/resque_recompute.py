"""ReSQue (arXiv:2611.41446v1) 인쇄된 표 재계산, 식 유도 검산, KV 바이트·FLOPs 세기.

입력은 논문 표(13, 14, 15, 16, 1, 17, 4, 6, 7, 8, 12, 18)를 아래에 옮겨 적은 것이다. 난수, 시뮬레이션, 모델 호출은 쓰지 않는다.
유도 검산은 고정된 작은 배열에서 결정적으로 한다(전수 열거와 sympy 기호 계산).
결과는 resque_recompute_results.json 에 저장한다.

실행: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -I analysis/resque_recompute.py
(numpy, scipy, sympy 필요. 수 초, 메모리 100 MB 이하)
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "resque_recompute_results.json"
R = {}

BACKBONES = ["Qwen2.5-VL-7B", "Qwen3-VL-8B", "LLaVA-OV-7B"]
BUDGETS = ["6K", "3K", "1K"]
BENCH = ["MLVU", "Video-MME", "LongVideoBench"]
METHODS = ["SWA", "InfiniPot-V", "CoRDS", "KeyDiff", "StreamMem", "HERMES", "Expected Attention", "TriAttention", "ReSQue"]

# ---------------------------------------------------------------- 표 13 (MLVU / Video-MME / LongVideoBench / Overall, 예산 6K/3K/1K)
T13_FULL = {  # Full KV: MLVU, Video-MME, LVB, Overall
    "Qwen2.5-VL-7B": (54.0, 59.4, 63.9, 59.1),
    "Qwen3-VL-8B": (62.4, 65.2, 64.5, 64.0),
    "LLaVA-OV-7B": (47.6, 50.6, 58.8, 52.3),
}
T13 = {
    "Qwen2.5-VL-7B": {
        "SWA": [(45.9, 39.9, 40.8), (50.9, 48.8, 47.0), (60.0, 57.6, 57.3), (52.3, 48.8, 48.4)],
        "InfiniPot-V": [(50.3, 47.7, 43.4), (56.9, 54.6, 52.3), (62.0, 60.3, 58.2), (56.4, 54.2, 51.3)],
        "CoRDS": [(48.6, 47.4, 42.4), (54.6, 52.8, 49.4), (61.9, 59.2, 57.9), (55.0, 53.1, 49.9)],
        "KeyDiff": [(52.3, 48.6, 42.4), (55.3, 52.8, 50.8), (62.0, 60.7, 58.4), (56.6, 54.0, 50.5)],
        "StreamMem": [(49.7, 45.2, 44.3), (56.5, 54.2, 49.8), (60.3, 58.0, 58.3), (55.5, 52.5, 50.8)],
        "HERMES": [(53.0, 49.7, 42.9), (57.2, 55.1, 51.8), (60.6, 59.5, 58.7), (56.9, 54.7, 51.1)],
        "Expected Attention": [(48.4, 48.9, 44.9), (56.6, 54.5, 51.6), (61.9, 59.5, 58.0), (55.6, 54.3, 51.5)],
        "TriAttention": [(53.2, 50.8, 49.4), (58.2, 55.8, 53.7), (62.3, 60.4, 59.3), (57.9, 55.6, 54.2)],
        "ReSQue": [(55.9, 52.9, 50.2), (59.1, 57.2, 54.4), (62.4, 60.7, 59.4), (59.1, 56.9, 54.7)],
    },
    "Qwen3-VL-8B": {
        "SWA": [(41.4, 39.9, 38.1), (52.4, 50.3, 47.5), (56.5, 54.8, 52.0), (50.1, 48.4, 45.9)],
        "InfiniPot-V": [(54.6, 48.0, 43.1), (61.4, 58.7, 53.1), (60.9, 58.7, 54.8), (58.9, 55.1, 50.4)],
        "CoRDS": [(51.9, 50.1, 43.1), (57.8, 54.3, 49.6), (60.5, 58.7, 53.1), (56.7, 54.4, 48.6)],
        "KeyDiff": [(48.2, 45.5, 39.3), (54.9, 53.2, 47.6), (58.8, 55.5, 49.6), (54.0, 51.4, 45.5)],
        "StreamMem": [(50.0, 46.0, 39.7), (59.1, 55.0, 49.1), (59.6, 57.3, 54.3), (56.3, 52.8, 47.7)],
        "HERMES": [(48.6, 44.1, 41.2), (57.6, 55.3, 50.1), (59.1, 58.0, 55.5), (55.1, 52.5, 48.9)],
        "Expected Attention": [(50.8, 46.1, 43.2), (60.7, 57.5, 53.9), (60.9, 58.3, 54.9), (57.5, 54.0, 50.7)],
        "TriAttention": [(54.2, 51.0, 46.3), (62.0, 58.1, 53.6), (60.7, 59.3, 55.1), (59.0, 56.1, 51.7)],
        "ReSQue": [(58.1, 55.1, 47.8), (62.9, 60.2, 57.9), (62.6, 61.1, 58.6), (61.2, 58.8, 54.7)],
    },
    "LLaVA-OV-7B": {
        "SWA": [(40.3, 38.6, 36.7), (48.2, 46.0, 45.0), (57.3, 56.5, 56.0), (48.6, 47.0, 45.9)],
        "InfiniPot-V": [(42.7, 40.3, 38.6), (49.4, 47.9, 46.7), (58.2, 57.2, 57.2), (50.1, 48.5, 47.5)],
        "CoRDS": [(42.8, 40.8, 37.3), (49.5, 47.1, 45.2), (57.6, 56.7, 55.5), (50.0, 48.2, 46.0)],
        "KeyDiff": [(44.8, 42.6, 40.0), (48.1, 47.7, 46.1), (58.2, 57.6, 55.7), (50.4, 49.3, 47.3)],
        "StreamMem": [(43.1, 42.3, 38.5), (48.8, 48.1, 47.2), (57.3, 56.9, 55.8), (49.7, 49.1, 47.2)],
        "HERMES": [(41.0, 39.3, 37.0), (48.3, 47.3, 44.9), (57.1, 56.9, 56.2), (48.8, 47.8, 46.1)],
        "Expected Attention": [(43.6, 41.7, 38.5), (49.1, 47.7, 46.5), (57.9, 57.0, 54.9), (50.2, 48.8, 46.6)],
        "TriAttention": [(45.2, 44.8, 41.6), (49.4, 48.0, 46.8), (57.9, 57.0, 55.7), (50.8, 49.9, 48.0)],
        "ReSQue": [(45.9, 44.0, 41.8), (50.2, 48.9, 47.9), (57.8, 57.9, 57.2), (51.3, 50.3, 49.0)],
    },
}
# 표 14-16: MLVU (Single, Multi, Holistic), Video-MME (Medium, Long). 예산별.
# 각 항목: [method] = {예산: (single, multi, holistic, medium, long)}
T14_16 = {
    "Qwen2.5-VL-7B": {
        "SWA": {"6K": (36.3, 35.4, 66.0, 52.4, 49.3), "3K": (30.2, 25.7, 63.8, 50.0, 47.6), "1K": (29.8, 30.1, 62.4, 48.0, 46.0)},
        "InfiniPot-V": {"6K": (45.6, 33.6, 71.6, 60.9, 53.0), "3K": (40.7, 33.6, 68.8, 58.7, 50.6), "1K": (34.3, 29.2, 66.7, 55.1, 49.4)},
        "CoRDS": {"6K": (41.1, 33.6, 70.9, 57.6, 51.6), "3K": (39.5, 31.9, 70.9, 55.8, 49.8), "1K": (28.6, 31.9, 66.7, 51.3, 47.4)},
        "KeyDiff": {"6K": (42.3, 38.1, 76.6, 58.3, 52.3), "3K": (37.1, 32.7, 75.9, 56.1, 49.4), "1K": (27.0, 32.7, 67.4, 53.2, 48.4)},
        "StreamMem": {"6K": (42.3, 33.6, 73.0, 60.0, 53.0), "3K": (35.9, 31.0, 68.8, 56.1, 52.3), "1K": (33.1, 31.0, 68.8, 51.2, 48.4)},
        "HERMES": {"6K": (44.0, 43.4, 71.6, 58.9, 55.4), "3K": (37.5, 39.8, 71.6, 55.8, 54.3), "1K": (34.7, 27.4, 66.7, 53.7, 49.9)},
        "Expected Attention": {"6K": (44.0, 31.9, 69.5, 59.8, 53.3), "3K": (42.7, 34.5, 69.5, 56.9, 52.1), "1K": (35.1, 30.1, 69.5, 53.2, 50.0)},
        "TriAttention": {"6K": (47.6, 38.9, 73.0, 62.6, 53.8), "3K": (42.7, 37.2, 72.3, 59.6, 52.0), "1K": (37.1, 38.1, 73.0, 56.3, 51.1)},
        "ReSQue": {"6K": (49.2, 42.5, 75.9, 61.7, 56.4), "3K": (44.4, 39.8, 74.5, 60.8, 53.7), "1K": (39.5, 38.1, 73.0, 56.9, 51.9)},
    },
    "Qwen3-VL-8B": {
        "SWA": {"6K": (32.3, 31.0, 61.0, 53.0, 51.8), "3K": (29.0, 31.9, 58.9, 50.0, 50.7), "1K": (25.4, 32.7, 56.0, 48.0, 47.0)},
        "InfiniPot-V": {"6K": (50.0, 44.2, 69.5, 65.7, 57.1), "3K": (44.0, 35.4, 64.5, 61.3, 56.1), "1K": (33.9, 34.5, 61.0, 54.6, 51.7)},
        "CoRDS": {"6K": (47.2, 39.8, 68.8, 61.8, 53.9), "3K": (46.4, 40.7, 63.1, 56.8, 51.9), "1K": (36.3, 29.2, 63.8, 50.2, 48.9)},
        "KeyDiff": {"6K": (43.1, 35.4, 66.0, 57.3, 52.6), "3K": (36.3, 36.3, 63.8, 54.0, 52.3), "1K": (27.8, 32.7, 57.4, 48.3, 46.9)},
        "StreamMem": {"6K": (45.6, 33.6, 70.9, 62.3, 55.9), "3K": (39.5, 35.4, 63.1, 55.4, 54.6), "1K": (31.5, 31.0, 56.7, 47.8, 50.3)},
        "HERMES": {"6K": (39.9, 39.8, 66.0, 58.9, 56.3), "3K": (35.9, 31.9, 64.5, 56.3, 54.2), "1K": (33.5, 32.7, 57.4, 49.6, 50.6)},
        "Expected Attention": {"6K": (45.2, 36.3, 70.9, 64.2, 57.1), "3K": (38.3, 32.7, 67.4, 58.9, 56.1), "1K": (33.9, 32.7, 63.1, 54.7, 53.2)},
        "TriAttention": {"6K": (50.0, 38.9, 73.8, 65.0, 59.0), "3K": (46.4, 37.2, 69.5, 60.7, 55.4), "1K": (35.1, 37.2, 66.7, 54.3, 52.9)},
        "ReSQue": {"6K": (52.8, 43.4, 78.0, 65.9, 60.0), "3K": (49.2, 41.6, 74.5, 62.9, 57.4), "1K": (40.3, 36.3, 66.7, 59.9, 55.9)},
    },
    "LLaVA-OV-7B": {
        "SWA": {"6K": (33.5, 22.1, 65.2, 51.7, 44.8), "3K": (33.5, 21.2, 61.0, 49.0, 43.0), "1K": (30.6, 18.6, 61.0, 47.0, 43.0)},
        "InfiniPot-V": {"6K": (35.1, 22.1, 70.9, 51.6, 47.3), "3K": (33.1, 21.2, 66.7, 50.1, 45.8), "1K": (31.9, 19.5, 64.5, 48.2, 45.1)},
        "CoRDS": {"6K": (36.3, 24.8, 67.4, 52.2, 46.8), "3K": (34.3, 23.0, 65.2, 50.0, 44.2), "1K": (31.5, 19.5, 61.0, 47.4, 42.9)},
        "KeyDiff": {"6K": (38.3, 23.9, 72.3, 50.7, 45.4), "3K": (35.1, 23.9, 68.8, 50.2, 45.2), "1K": (31.9, 22.1, 66.0, 48.1, 44.1)},
        "StreamMem": {"6K": (37.1, 21.2, 70.9, 52.6, 45.0), "3K": (33.5, 24.8, 68.8, 51.9, 44.3), "1K": (30.2, 22.1, 63.1, 51.4, 43.0)},
        "HERMES": {"6K": (33.1, 24.8, 65.2, 51.2, 45.3), "3K": (35.1, 20.4, 62.4, 49.2, 45.4), "1K": (31.0, 20.4, 59.6, 46.9, 43.0)},
        "Expected Attention": {"6K": (35.1, 24.8, 70.9, 52.3, 45.8), "3K": (31.9, 26.5, 66.7, 50.7, 44.8), "1K": (34.3, 20.4, 61.0, 48.7, 44.3)},
        "TriAttention": {"6K": (39.5, 23.0, 73.0, 52.6, 46.2), "3K": (40.3, 23.9, 70.2, 51.2, 44.8), "1K": (34.3, 23.9, 66.7, 50.2, 43.3)},
        "ReSQue": {"6K": (39.1, 24.8, 73.8, 54.0, 46.4), "3K": (37.1, 23.9, 70.9, 51.8, 46.0), "1K": (34.7, 24.8, 66.0, 50.7, 45.2)},
    },
}

# ---------------------------------------------------------------- 1. 표 내부 산술
def mean(xs):
    return sum(xs) / len(xs)


dev_mlvu, dev_vmme, dev_overall = [], [], []
for bb in BACKBONES:
    for m in METHODS:
        for bi, b in enumerate(BUDGETS):
            s, mu, h, med, lng = T14_16[bb][m][b]
            mlvu, vmme, lvb, overall = (T13[bb][m][k][bi] for k in range(4))
            dev_mlvu.append(abs(mean([s, mu, h]) - mlvu))
            dev_vmme.append(abs(mean([med, lng]) - vmme))
            dev_overall.append(abs(mean([mlvu, vmme, lvb]) - overall))
R["table_arithmetic"] = {
    "MLVU=mean(Single,Multi,Holistic) 최대 오차": round(max(dev_mlvu), 3),
    "Video-MME=mean(Medium,Long) 최대 오차": round(max(dev_vmme), 3),
    "Overall=mean(3 benchmarks) 최대 오차": round(max(dev_overall), 3),
    "셀 수": len(dev_mlvu),
    "반올림 허용(±0.05 + 입력 반올림 0.05)을 넘는 셀": {
        "MLVU": int(sum(d > 0.1 for d in dev_mlvu)),
        "Video-MME": int(sum(d > 0.1 for d in dev_vmme)),
        "Overall": int(sum(d > 0.1 for d in dev_overall)),
    },
}


# ---------------------------------------------------------------- 2. GRIM형 표본 수 추론: 값이 k/n 의 반올림으로 설명되는 n
def grim_ok(values, n):
    for v in values:
        lo = math.ceil((v - 0.05) * n / 100 - 1e-9)
        hi = math.floor((v + 0.05) * n / 100 + 1e-9)
        if lo > hi:
            return False
    return True


def collect(idx):
    vals = []
    for bb in BACKBONES:
        for m in METHODS:
            for b in BUDGETS:
                vals.append(T14_16[bb][m][b][idx])
    return vals


for bb, row in T13_FULL.items():
    pass
full_groups = {  # Full KV 표 14 값
    "Qwen2.5-VL-7B": (48.0, 38.1, 75.9, 64.7, 54.2),
    "Qwen3-VL-8B": (55.6, 51.3, 80.1, 69.2, 61.1),
    "LLaVA-OV-7B": (43.1, 23.0, 76.6, 54.7, 46.6),
}
group_names = ["MLVU Single", "MLVU Multi", "MLVU Holistic", "VideoMME Medium", "VideoMME Long"]
grim = {}
for idx, name in enumerate(group_names):
    vals = collect(idx) + [full_groups[bb][idx] for bb in BACKBONES]
    cands = [n for n in range(40, 1500) if grim_ok(vals, n)]
    grim[name] = {"n 후보 개수": len(cands), "n 후보 앞 10개": cands[:10]}
R["grim_group_sizes"] = grim
N_SINGLE, N_MULTI, N_HOLI = 248, 113, 141  # 502 = 248 + 113 + 141, 위 GRIM 결과로 확인(n=248, 113, 141이 각각 모든 값을 설명)
R["grim_group_sizes"]["확정 가정"] = {
    "MLVU Single": N_SINGLE, "Multi": N_MULTI, "Holistic": N_HOLI, "합": N_SINGLE + N_MULTI + N_HOLI,
    "각 n이 모든 값을 설명": {
        "Single": grim_ok(collect(0), N_SINGLE), "Multi": grim_ok(collect(1), N_MULTI), "Holistic": grim_ok(collect(2), N_HOLI),
        "VideoMME Medium(900)": grim_ok(collect(3), 900), "VideoMME Long(900)": grim_ok(collect(4), 900),
    },
}

# ---------------------------------------------------------------- 3. 25/27 승수와 간격
rows = []
for bb in BACKBONES:
    for bi, b in enumerate(BUDGETS):
        for ki, bn in enumerate(BENCH):
            res = T13[bb]["ReSQue"][ki][bi]
            others = {m: T13[bb][m][ki][bi] for m in METHODS if m != "ReSQue"}
            best_m = max(others, key=others.get)
            best = others[best_m]
            rows.append({"bb": bb, "budget": b, "bench": bn, "resque": res, "best_other": best_m, "best_other_acc": best,
                         "margin": round(res - best, 2), "win": res > best, "tie": res == best, "loss": res < best})
wins = sum(r["win"] for r in rows)
ties = sum(r["tie"] for r in rows)
losses = [r for r in rows if r["loss"]]
R["win_count"] = {
    "셀 수": len(rows), "엄격한 승": wins, "동률": ties, "패": len(losses),
    "best_or_tied": wins + ties,
    "패한 셀": [{k: r[k] for k in ("bb", "budget", "bench", "resque", "best_other", "best_other_acc")} for r in losses],
    "동률 셀": [{k: r[k] for k in ("bb", "budget", "bench", "resque", "best_other")} for r in rows if r["tie"]],
}
by_bench = {}
for bn in BENCH:
    sub = [r for r in rows if r["bench"] == bn]
    by_bench[bn] = {"승": sum(r["win"] for r in sub), "동률": sum(r["tie"] for r in sub), "패": sum(r["loss"] for r in sub),
                    "평균 간격": round(mean([r["margin"] for r in sub]), 2), "중앙값 간격": round(float(np.median([r["margin"] for r in sub])), 2)}
R["win_by_benchmark"] = by_bench
R["margins_over_best_baseline"] = {"전체 중앙값": round(float(np.median([r["margin"] for r in rows])), 2),
                                   "전체 평균": round(mean([r["margin"] for r in rows]), 2),
                                   "0.5점 이하인 셀 수": int(sum(abs(r["margin"]) <= 0.5 for r in rows)),
                                   "1.0점 이하인 셀 수": int(sum(abs(r["margin"]) <= 1.0 for r in rows)),
                                   "2.0점 이하인 셀 수": int(sum(abs(r["margin"]) <= 2.0 for r in rows))}

# Overall: TriAttention 대비 간격, SWA 대비 간격, SWA 최하위 횟수
overall_gap, swa_gap, swa_last, swa_last_list = {}, {}, 0, []
for bb in BACKBONES:
    for bi, b in enumerate(BUDGETS):
        res = T13[bb]["ReSQue"][3][bi]
        overall_gap[f"{bb} {b}"] = round(res - T13[bb]["TriAttention"][3][bi], 2)
        swa_gap[f"{bb} {b}"] = round(res - T13[bb]["SWA"][3][bi], 2)
        base = {m: T13[bb][m][3][bi] for m in METHODS if m != "ReSQue"}
        if min(base, key=base.get) == "SWA":
            swa_last += 1
        else:
            swa_last_list.append((bb, b, min(base, key=base.get)))
R["overall_gaps"] = {"vs TriAttention": overall_gap, "vs SWA(6K)": {k: v for k, v in swa_gap.items() if k.endswith("6K")},
                     "SWA가 기준선 중 최하위인 Overall 설정 수": swa_last, "아닌 설정": swa_last_list,
                     "TriAttention이 모든 설정에서 최고 기준선": all(
                         max((m for m in METHODS if m != "ReSQue"), key=lambda m: T13[bb][m][3][bi]) == "TriAttention"
                         for bb in BACKBONES for bi in range(3))}
R["vs_full_kv_6K"] = {bb: round(T13_FULL[bb][3] - T13[bb]["ReSQue"][3][0], 2) for bb in BACKBONES}


# ---------------------------------------------------------------- 4. 표본 오차 (인쇄된 표에서). 쌍 정보가 없어 비짝 z 와 쌍 상관 r 민감도
def se_macro(ps, ns, ws):
    return math.sqrt(sum((w ** 2) * p * (1 - p) / n for p, n, w in zip(ps, ns, ws)))


def se_bench(bench, acc_pct, group_vals=None):
    """acc_pct: 퍼센트. MLVU는 군집(Single/Multi/Holistic) 가중 3등분, Video-MME는 900+900 2등분, LVB는 n=1337 단일 근사."""
    p = acc_pct / 100
    if bench == "MLVU":
        return se_macro([p] * 3, [N_SINGLE, N_MULTI, N_HOLI], [1 / 3] * 3)
    if bench == "Video-MME":
        return se_macro([p] * 2, [900, 900], [0.5] * 2)
    return math.sqrt(p * (1 - p) / 1337)


def se_overall(vals):
    # Overall = 세 벤치마크 평균. 벤치마크는 서로 다른 문항이라 독립
    ses = [se_bench(b, v) for b, v in zip(BENCH, vals)]
    return math.sqrt(sum(s ** 2 for s in ses)) / 3


sig_rows = []
for r in rows:
    bb, b, bn = r["bb"], r["budget"], r["bench"]
    bi = BUDGETS.index(b)
    se1 = se_bench(bn, r["resque"] / 100 * 100)
    se2 = se_bench(bn, r["best_other_acc"])
    se_unp = math.sqrt(se1 ** 2 + se2 ** 2) * 100
    z = r["margin"] / se_unp
    p_unp = 2 * (1 - stats.norm.cdf(abs(z)))
    # 쌍 상관 r=0.5, r=0.7 가정: Var(diff)=s1²+s2²-2r s1 s2
    sens = {}
    for rho in (0.5, 0.7):
        se_p = math.sqrt(max(se1 ** 2 + se2 ** 2 - 2 * rho * se1 * se2, 1e-12)) * 100
        sens[f"p_rho{rho}"] = 2 * (1 - stats.norm.cdf(abs(r["margin"] / se_p)))
    sig_rows.append({**{k: r[k] for k in ("bb", "budget", "bench", "resque", "best_other", "best_other_acc", "margin")},
                     "se_unpaired_pt": round(se_unp, 2), "z_unpaired": round(z, 2), "p_unpaired": p_unp, **sens})
# Holm (비짝, 27개, 승·동률 중 margin>0 인 것만 단측 의미로 사용하지 않고 양측)
ps = np.array([s["p_unpaired"] for s in sig_rows])
order = np.argsort(ps)
holm = np.empty(len(ps))
running = 0.0
for rank, idx in enumerate(order):
    adj = min(1.0, (len(ps) - rank) * ps[idx])
    running = max(running, adj)
    holm[idx] = running
for s, h in zip(sig_rows, holm):
    s["p_holm_unpaired"] = float(h)
R["significance_vs_best_baseline"] = {
    "방법": "MLVU 3군집 가중(248/113/141), Video-MME 900+900, LongVideoBench n=1337 단일 근사. 문항 단위 결과가 없어 비짝 z와 쌍 상관 r 가정만 가능",
    "셀": sig_rows,
    "비짝 p<0.05 셀 수": int(sum(s["p_unpaired"] < 0.05 for s in sig_rows)),
    "Holm 후 p<0.05 셀 수": int(sum(s["p_holm_unpaired"] < 0.05 for s in sig_rows)),
    "r=0.5 가정 p<0.05 셀 수": int(sum(s["p_rho0.5"] < 0.05 for s in sig_rows)),
    "r=0.7 가정 p<0.05 셀 수": int(sum(s["p_rho0.7"] < 0.05 for s in sig_rows)),
    "벤치마크별 비짝 p<0.05": {bn: int(sum(s["p_unpaired"] < 0.05 for s in sig_rows if s["bench"] == bn)) for bn in BENCH},
}
# Overall 열 (벤치마크 3개 평균)
ov_rows = []
for bb in BACKBONES:
    for bi, b in enumerate(BUDGETS):
        res = T13[bb]["ReSQue"][3][bi]
        tri = T13[bb]["TriAttention"][3][bi]
        res_b = [T13[bb]["ReSQue"][k][bi] for k in range(3)]
        tri_b = [T13[bb]["TriAttention"][k][bi] for k in range(3)]
        se_d = math.sqrt(se_overall(res_b) ** 2 + se_overall(tri_b) ** 2) * 100
        z = (res - tri) / se_d
        ov_rows.append({"bb": bb, "budget": b, "gap": round(res - tri, 2), "se_unpaired": round(se_d, 2), "z": round(z, 2),
                        "p": 2 * (1 - stats.norm.cdf(abs(z)))})
R["overall_vs_triattention"] = ov_rows


# 단일 벤치마크 정확도의 SE (참고)
R["accuracy_se_pt"] = {
    "MLVU(p=0.55)": round(se_bench("MLVU", 55) * 100, 2),
    "MLVU(p=0.45)": round(se_bench("MLVU", 45) * 100, 2),
    "Video-MME(p=0.55)": round(se_bench("Video-MME", 55) * 100, 2),
    "LongVideoBench(p=0.60)": round(se_bench("LongVideoBench", 60) * 100, 2),
}

# ---------------------------------------------------------------- 5. VStream-QA 표 1과 17
T1 = {
    "Qwen2.5-VL-7B": {"SWA": (61.9, 46.0, 52.9), "InfiniPot-V": (60.4, 49.1, 54.0), "CoRDS": (62.6, 48.1, 54.4), "KeyDiff": (59.3, 49.1, 53.5),
                      "StreamMem": (58.0, 47.8, 52.2), "HERMES": (59.5, 48.2, 53.1), "Expected Attention": (60.1, 48.5, 53.6),
                      "TriAttention": (59.7, 48.0, 53.1), "ReSQue": (60.4, 50.6, 54.9)},
    "Qwen3-VL-8B": {"SWA": (66.6, 52.1, 58.4), "InfiniPot-V": (65.6, 53.3, 58.6), "CoRDS": (65.6, 54.0, 59.0), "KeyDiff": (65.1, 50.9, 57.1),
                    "StreamMem": (65.6, 52.9, 58.4), "HERMES": (66.5, 53.4, 59.1), "Expected Attention": (65.7, 53.3, 58.7),
                    "TriAttention": (65.4, 55.4, 59.7), "ReSQue": (66.0, 54.9, 59.7)},
    "LLaVA-OV-7B": {"SWA": (61.0, 41.4, 49.9), "InfiniPot-V": (60.1, 41.2, 49.4), "CoRDS": (60.5, 41.9, 50.0), "KeyDiff": (59.0, 42.5, 49.7),
                    "StreamMem": (59.7, 42.6, 50.1), "HERMES": (60.7, 41.4, 49.8), "Expected Attention": (59.5, 41.9, 49.5),
                    "TriAttention": (59.2, 41.9, 49.4), "ReSQue": (61.3, 46.0, 52.6)},
}
T17_COUNTS = {"Scene sum.": 734, "Action cap.": 600, "Event order": 614, "Order (Y/N)": 724, "Happened (Y/N)": 698}
T17 = {  # All 열 (표 1 All과 같아야 함) 과 유형별
    "Qwen2.5-VL-7B": {"ReSQue": (62.1, 59.2, 30.8, 49.7, 70.1, 54.9), "SWA": (59.4, 49.8, 33.2, 48.2, 70.9, 52.9),
                      "TriAttention": (59.0, 54.2, 28.5, 52.1, 68.5, 53.1), "CoRDS": (59.3, 54.8, 33.9, 49.2, 72.5, 54.4)},
    "Qwen3-VL-8B": {"ReSQue": (68.5, 63.5, 31.9, 61.6, 69.6, 59.7), "SWA": (62.5, 58.8, 35.2, 61.7, 70.6, 58.4),
                    "TriAttention": (66.8, 60.8, 34.0, 63.5, 70.1, 59.7), "CoRDS": (65.5, 59.0, 31.6, 62.8, 72.3, 59.0)},
    "LLaVA-OV-7B": {"ReSQue": (55.0, 48.8, 18.9, 67.0, 68.2, 52.6), "SWA": (50.4, 41.2, 16.4, 66.7, 69.1, 49.9),
                    "TriAttention": (49.0, 41.3, 16.9, 66.2, 67.6, 49.3), "CoRDS": (48.2, 42.8, 16.4, 65.7, 71.3, 50.0)},
}
n_tot = sum(T17_COUNTS.values())
cnts = np.array(list(T17_COUNTS.values()), dtype=float)
t17_dev = []
for bb in T17:
    for m, vals in T17[bb].items():
        wmean = float(np.dot(cnts, vals[:5]) / n_tot)
        t17_dev.append(abs(wmean - vals[5]))
# 표 1: All = w*Ego + (1-w)*Mov 의 w (ego 비중) 추정
ws = []
for bb in T1:
    for m, (e, mv, a) in T1[bb].items():
        if abs(e - mv) > 3:
            ws.append((a - mv) / (e - mv))
R["vstream"] = {
    "질문 수 합(표 17)": n_tot, "논문 서술 3,370과 일치": n_tot == 3370,
    "표 17 가중평균 대 표 1 All 최대 오차": round(max(t17_dev), 3),
    "표 1에서 암시되는 Ego 비중 w (All=w*Ego+(1-w)*Mov), 행 수": len(ws),
    "w 평균": round(float(np.mean(ws)), 3), "w 최소": round(min(ws), 3), "w 최대": round(max(ws), 3),
    "해석": "w가 모든 행에서 비슷하면 표 1 행들이 같은 두 분할 크기를 공유한다는 뜻. Ego 질문 비중은 약 w",
}
# 표 1 에서 ReSQue 와 다른 방법 차이의 SE (n=3370 질문, p~0.55)
p = 0.55
se_all = math.sqrt(p * (1 - p) / 3370) * 100
vs_rows = []
for bb in T1:
    res_all = T1[bb]["ReSQue"][2]
    other = max((v[2], m) for m, v in T1[bb].items() if m != "ReSQue")
    d = res_all - other[0]
    z = d / (math.sqrt(2) * se_all)
    vs_rows.append({"bb": bb, "ReSQue All": res_all, "best other": other[1], "best other All": other[0], "gap": round(d, 2),
                    "z_unpaired": round(z, 2), "p_unpaired": 2 * (1 - stats.norm.cdf(abs(z)))})
R["vstream"]["ReSQue All 대 최고 기준선"] = vs_rows
R["vstream"]["All 한 값의 SE(pt, n=3370, p=0.55)"] = round(se_all, 2)
# SWA 대비 Ego 분할 (n≈ w*3370)
w_est = float(np.mean(ws))
n_ego = w_est * 3370
n_mov = 3370 - n_ego
R["vstream"]["추정 질문 수 Ego/Movie"] = [round(n_ego), round(n_mov)]
ego_rows = []
for bb in T1:
    d = T1[bb]["ReSQue"][0] - T1[bb]["SWA"][0]
    se_d = math.sqrt(2 * 0.65 * 0.35 / n_ego) * 100
    ego_rows.append({"bb": bb, "ReSQue Ego": T1[bb]["ReSQue"][0], "SWA Ego": T1[bb]["SWA"][0], "gap": round(d, 2), "se_unpaired": round(se_d, 2)})
R["vstream"]["Ego 분할 ReSQue-SWA"] = ego_rows

# ---------------------------------------------------------------- 6. 표 6: KL 대 정확도 스피어만, 순열 p
T6 = {  # (KL, Single, Stream, Acc), 정렬: Recent, Chat, DESCRIBE, ExpAtt, TriAtt, ReSQue
    "Qwen2.5-VL": {"KL": [1.82, 1.28, 0.71, 1.21, 0.62, 0.41], "Single": [0.630, 0.674, 0.703, 0.637, 0.701, 0.730],
                   "Stream": [0.559, 0.638, 0.655, 0.538, 0.560, 0.659], "Acc": [49.4, 49.0, 51.1, 50.3, 53.2, 55.9]},
    "Qwen3-VL": {"KL": [1.81, 1.01, 0.57, 1.55, 0.57, 0.35], "Single": [0.724, 0.802, 0.826, 0.728, 0.828, 0.847],
                 "Stream": [0.690, 0.756, 0.780, 0.625, 0.700, 0.786], "Acc": [49.2, 53.5, 53.3, 52.6, 54.2, 58.1]},
    "LLaVA-OV": {"KL": [1.72, 1.17, 0.91, 1.22, 0.79, 0.34], "Single": [0.851, 0.869, 0.885, 0.853, 0.896, 0.914],
                 "Stream": [0.754, 0.770, 0.783, 0.749, 0.788, 0.800], "Acc": [43.6, 42.6, 42.2, 42.5, 45.2, 45.9]},
}
REPORTED = {"Qwen2.5-VL": (0.94, 0.77, 0.49), "Qwen3-VL": (0.94, 0.94, 0.71), "LLaVA-OV": (0.49, 0.49, 0.60)}


def spearman_exact(x, y):
    n = len(x)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    cnt = 0
    tot = 0
    for perm in itertools.permutations(range(n)):
        r = np.corrcoef(rx, ry[list(perm)])[0, 1]
        tot += 1
        if abs(r) >= abs(rho) - 1e-12:
            cnt += 1
    return rho, cnt / tot


t6 = {}
for bb, d in T6.items():
    negkl = [-v for v in d["KL"]]
    rho_kl, p_kl = spearman_exact(negkl, d["Acc"])
    rho_s, p_s = spearman_exact(d["Single"], d["Acc"])
    rho_st, p_st = spearman_exact(d["Stream"], d["Acc"])
    # ReSQue 을 빼고 5개 (정확 순열 p)
    rho5, p5 = spearman_exact(negkl[:5], d["Acc"][:5])
    t6[bb] = {"rho(-KL,Acc)": round(rho_kl, 2), "p_exact": round(p_kl, 4), "rho(Single,Acc)": round(rho_s, 2), "p_Single": round(p_s, 4),
              "rho(Stream,Acc)": round(rho_st, 2), "p_Stream": round(p_st, 4), "논문 보고(KL,Single,Stream)": REPORTED[bb],
              "ReSQue 제외 5개 rho(-KL,Acc)": round(rho5, 2), "ReSQue 제외 p_exact": round(p5, 4)}
R["table6_spearman"] = t6
# 표 7/8: 적합한 매개화 안에서 KL 대 정확도
T7 = [(0.685, 54.3, 114), (0.542, 54.7, 116), (0.451, 54.5, 115), (0.369, 54.3, 119), (0.313, 54.9, 124), (0.315, 55.4, 133)]
T8 = [(0.414, 54.7, 301), (0.418, 54.3, 329), (0.554, 54.3, 298), (0.660, 53.6, 299)]
RES = (0.409, 55.9, 93)
fam = T7 + T8 + [RES]
rho_f, p_f = stats.spearmanr([-k for k, _, _ in fam], [a for _, a, _ in fam])
rho_soft, p_soft = stats.spearmanr([-k for k, _, _ in T7 + [RES]], [a for _, a, _ in T7 + [RES]])
R["fitted_family_kl_vs_acc"] = {
    "표 7+8+ReSQue 11점 Spearman(-KL, Acc)": [round(float(rho_f), 2), round(float(p_f), 3)],
    "표 7(soft)+ReSQue 7점": [round(float(rho_soft), 2), round(float(p_soft), 3)],
    "soft token n=8,16,32 는 KL이 ReSQue(0.409)보다 낮음": [k for k, _, _ in T7 if k < 0.409],
    "그 정확도": [a for k, a, _ in T7 if k < 0.409],
    "ReSQue 정확도 우위(pt) vs soft n=32": round(55.9 - 55.4, 2),
    "ReSQue 정확도 우위(pt) vs soft n=8": round(55.9 - 54.3, 2),
    "MLVU 정확도 SE(pt, p=0.55)": round(se_bench("MLVU", 55) * 100, 2),
    "지연 비 soft n=32 / ReSQue": round(133 / 93, 2), "지연 비 MLP / ReSQue": round(301 / 93, 2),
}

# 표 6 보존량 비와 부호 검정
R["table6_retention"] = {
    "ReSQue Stream / Question-known Stream (논문 0.92, 0.96, 0.98)": [round(0.659 / 0.715, 3), round(0.786 / 0.821, 3), round(0.800 / 0.818, 3)],
    "Stream - Single (ReSQue, 논문 0.06-0.11)": [round(0.659 - 0.730, 3), round(0.786 - 0.847, 3), round(0.800 - 0.914, 3)],
    "ReSQue Acc - Question known Acc(pt)": [round(55.9 - 56.5, 1), round(58.1 - 59.0, 1), round(45.9 - 47.5, 1)],
    "ReSQue Acc - Video questions known Acc(pt)": [round(55.9 - 56.4, 1), round(58.1 - 59.9, 1), round(45.9 - 47.2, 1)],
    "ReSQue Acc - qV 비디오별 적합 Acc(pt)": [round(55.9 - 56.7, 1), round(58.1 - 59.6, 1), round(45.9 - 46.0, 1)],
}
n_cells = 27
k_ = 25
R["sign_test_25_of_27"] = {"독립·p=0.5 가정 단측 이항 p": float(sum(math.comb(n_cells, j) for j in range(k_, n_cells + 1)) / 2 ** n_cells),
                           "주의": "셀은 같은 문항과 비슷한 기준선을 공유해 독립이 아니다. 기술적 참고값일 뿐 증거로 쓰지 않는다."}

# ---------------------------------------------------------------- 7. 표 12: max 대 mean
T12 = {  # (max, mean) 예산 6K/3K/1K, 순서 MLVU, VMME, LVB
    "Qwen2.5-VL": [(55.9, 55.3), (52.9, 52.3), (50.2, 48.2), (59.1, 57.9), (57.2, 56.9), (54.4, 53.8), (62.4, 61.7), (60.7, 60.8), (59.4, 58.7)],
    "Qwen3-VL": [(58.1, 56.9), (55.1, 54.3), (47.8, 47.3), (62.9, 62.4), (60.2, 60.5), (57.9, 57.7), (62.6, 62.1), (61.1, 60.5), (58.6, 58.2)],
    "LLaVA-OV": [(45.9, 45.1), (44.0, 44.8), (41.8, 41.6), (50.2, 50.2), (48.9, 48.9), (47.9, 47.5), (57.8, 57.8), (57.9, 57.2), (57.2, 55.5)],
}
lower = sum(m < mx for rows_ in T12.values() for mx, m in rows_)
tie12 = sum(m == mx for rows_ in T12.values() for mx, m in rows_)
higher = sum(m > mx for rows_ in T12.values() for mx, m in rows_)
diffs = [mx - m for rows_ in T12.values() for mx, m in rows_]
# max 열이 표 13 ReSQue 와 같은지
match13 = all(
    T12[bb][ki * 3 + bi][0] == T13[bb2]["ReSQue"][ki][bi]
    for bb, bb2 in zip(T12, BACKBONES) for ki in range(3) for bi in range(3)
)
R["table12_max_vs_mean"] = {"mean이 더 낮은 셀": lower, "동률": tie12, "mean이 더 높음": higher, "논문 서술 21/27": lower == 21,
                            "max-mean 평균(pt)": round(mean(diffs), 2), "최대(pt)": round(max(diffs), 2), "표 13 ReSQue와 max 열 일치": match13,
                            "해석": "max 대 mean 선택은 표 13의 같은 벤치마크로 고른 설계 선택이다. 차이는 대부분 MLVU 표본 오차(약 2pt) 안이다."}

# ---------------------------------------------------------------- 8. 계산·메모리 세기
ARCH = {  # 층, 쿼리 헤드, KV 헤드, 헤드 차원, 프레임당 토큰, 6K 예산 프레임 수, 50K 토큰 (논문 부록 B.1)
    "Qwen2.5-VL-7B": dict(L=28, H=28, Hkv=4, d=128, tok_per_frame=140, frames_6k=42, params_b=7.6),
    "Qwen3-VL-8B": dict(L=36, H=32, Hkv=8, d=128, tok_per_frame=140, frames_6k=42, params_b=8.8),
    "LLaVA-OV-7B": dict(L=28, H=28, Hkv=4, d=128, tok_per_frame=196, frames_6k=30, params_b=8.0),
}
S = 8
kv = {}
for bb, a in ARCH.items():
    bytes_per_tok = a["L"] * 2 * a["Hkv"] * a["d"] * 2  # K와 V, bf16
    tok6k = a["tok_per_frame"] * a["frames_6k"]
    qparams = a["L"] * a["H"] * S * a["d"]
    kv[bb] = {
        "KV 바이트/토큰(전체 층, bf16)": bytes_per_tok,
        "6K 예산 토큰 수(프레임x토큰)": tok6k,
        "6K 캐시 GiB": round(bytes_per_tok * tok6k / 2 ** 30, 3),
        "3K 캐시 GiB(절반)": round(bytes_per_tok * tok6k / 2 / 2 ** 30, 3),
        "1K 캐시 GiB(1/6)": round(bytes_per_tok * tok6k / 6 / 2 ** 30, 3),
        "50K 토큰 캐시 GiB": round(bytes_per_tok * 50000 / 2 ** 30, 3),
        "ReSQue 파라미터 L*H*S*d": qparams,
        "ReSQue 파라미터 바이트(bf16, KiB)": round(qparams * 2 / 1024, 1),
        # 한 라운드 점수 계산: 층마다 쿼리 헤드마다 S개 벡터가 |C|개 키와 내적(MAC)
        "라운드당 점수 MAC(6K)": a["L"] * a["H"] * S * tok6k * a["d"],
        "라운드당 점수 GFLOPs(2 MAC)": round(2 * a["L"] * a["H"] * S * tok6k * a["d"] / 1e9, 1),
        "점수에 읽는 키 바이트(MiB, 6K)": round(a["L"] * a["Hkv"] * tok6k * a["d"] * 2 / 2 ** 20, 1),
    }
    chunk_tok = 6 * a["tok_per_frame"]
    fwd = 2 * a["params_b"] * 1e9 * chunk_tok  # 청크 순전파 대략 2*파라미터*토큰 (attention 제외)
    kv[bb]["청크(6프레임) 순전파 대략 TFLOPs(2*N*tokens)"] = round(fwd / 1e12, 1)
    kv[bb]["점수 FLOPs / 청크 순전파 FLOPs"] = round(kv[bb]["라운드당 점수 GFLOPs(2 MAC)"] * 1e9 / fwd, 4)
R["kv_and_flops"] = kv
R["kv_and_flops"]["_가정"] = ("층·헤드·KV헤드·d는 공개 config.json(HF)에서 확인한 값. 프레임당 토큰, 6K 예산 프레임 수는 논문 표 2. "
                              "파라미터 수는 근사(7.6/8.8/8.0B). 라운드 순전파는 2*N*tokens 로 근사하고 attention 항은 뺐다.")

# 논문 서술과 대조: Full KV 50K 캐시 2.7~6.9 GB, 6K 캐시 0.3~0.8 GB
R["paper_memory_claims"] = {
    "논문: 6K 캐시 0.3-0.8 GB": [kv[b]["6K 캐시 GiB"] for b in BACKBONES],
    "논문: 50K 캐시 2.7-6.9 GB": [kv[b]["50K 토큰 캐시 GiB"] for b in BACKBONES],
}

# 표 4 산술
T4_LAT = {  # 6K 지연(s), FPS(논문)
    "SWA": [(0.090, 67.0), (0.098, 61.4), (0.102, 58.8)],
    "InfiniPot-V": [(0.101, 59.3), (0.121, 49.5), (0.117, 51.1)],
    "KeyDiff": [(0.143, 41.9), (0.217, 27.7), (0.144, 41.8)],
    "CoRDS": [(0.546, 11.0), (1.192, 5.0), (0.481, 12.5)],
    "StreamMem": [(0.128, 46.8), (0.154, 38.8), (0.139, 43.1)],
    "HERMES(6-fr.)": [(0.150, 39.9), (0.178, 33.7), (0.161, 37.3)],
    "Expected Attention": [(0.141, 42.6), (0.239, 25.1), (0.158, 38.1)],
    "TriAttention": [(0.109, 55.1), (0.122, 49.3), (0.125, 48.1)],
    "ReSQue": [(0.093, 64.8), (0.104, 57.7), (0.104, 57.9)],
}
fps_dev = []
for m, lst in T4_LAT.items():
    for lat, fps in lst:
        fps_dev.append(abs(6 / lat - fps))
R["table4"] = {
    "FPS=6/지연 최대 오차": round(max(fps_dev), 2),
    "ReSQue FPS / SWA FPS(백본별)": [round(T4_LAT["ReSQue"][i][1] / T4_LAT["SWA"][i][1], 3) for i in range(3)],
    "평균 비": round(mean([T4_LAT["ReSQue"][i][1] / T4_LAT["SWA"][i][1] for i in range(3)]), 3),
    "ReSQue 지연 - SWA 지연(ms)": [round((T4_LAT["ReSQue"][i][0] - T4_LAT["SWA"][i][0]) * 1000, 1) for i in range(3)],
    "ReSQue 지연의 FPS 최소": round(min(f for _, f in T4_LAT["ReSQue"]), 1),
    "본문 '58+ FPS on every backbone' 와 Qwen3 57.7": True,
    "ReSQue 대 TriAttention 지연 비(백본별)": [round(T4_LAT["TriAttention"][i][0] / T4_LAT["ReSQue"][i][0], 2) for i in range(3)],
    "ReSQue 대 최악 기준선 지연 비(Qwen2.5, CoRDS)": round(0.546 / 0.093, 2),
    "라운드 구성(Qwen2.5 6K): 인코딩+순전파 84 ms + 점수 8 ms": 84 + 8,
    "라운드 구성 합 대 보고 지연 93 ms 차(ms)": 93 - (84 + 8),
    "fused vs per-head 단축 %": [round((1 - 0.093 / 0.148) * 100, 1), round((1 - 0.104 / 0.217) * 100, 1), round((1 - 0.104 / 0.166) * 100, 1)],
}
full_mem = {"Qwen2.5-VL-7B": (26.0, 16.7, 6.563, 0.038), "Qwen3-VL-8B": (31.0, 18.4, 6.340, 0.049), "LLaVA-OV-7B": (29.8, 15.8, 4.997, 0.039)}
R["table4"]["메모리 감소 %(논문 36-47)"] = {bb: round((1 - v[1] / v[0]) * 100, 1) for bb, v in full_mem.items()}
R["table4"]["답변 시간 비(논문 130-170배)"] = {bb: round(v[2] / v[3], 1) for bb, v in full_mem.items()}
weights = {"Qwen2.5-VL-7B": 15.5, "Qwen3-VL-8B": 16.3, "LLaVA-OV-7B": 15.0}
R["table4"]["피크 메모리 - 가중치 = 캐시 등(GB), Full KV / ReSQue 6K"] = {
    bb: [round(full_mem[bb][0] - weights[bb], 1), round(full_mem[bb][1] - weights[bb], 1)] for bb in full_mem}

# ---------------------------------------------------------------- 9. 식 유도 검산 (고정된 작은 배열, 결정적)
d = {}
# (a) 기대 보존량 = a*의 부분합, top-B 가 최대 (전수 열거). 고정 배열: 질문 4개의 어텐션 분포(각 합 1)
A = np.array([[0.40, 0.25, 0.15, 0.10, 0.06, 0.04],
              [0.05, 0.10, 0.45, 0.20, 0.10, 0.10],
              [0.30, 0.05, 0.10, 0.35, 0.10, 0.10],
              [0.12, 0.38, 0.08, 0.12, 0.20, 0.10]])
a_star = A.mean(axis=0)
B = 3
best_val, best_set = -1, None
exp_ret_by_set = {}
for subset in itertools.combinations(range(6), B):
    val_each = [A[q, list(subset)].sum() for q in range(A.shape[0])]  # 질문별 보존량
    val = float(np.mean(val_each))
    assert abs(val - a_star[list(subset)].sum()) < 1e-12  # 선형성: E[sum]=sum(E)
    exp_ret_by_set[str(subset)] = round(val, 4)
    if val > best_val:
        best_val, best_set = val, subset
top_b = tuple(sorted(np.argsort(-a_star)[:B].tolist()))
d["a_star_top_B가_전수열거_최대와_일치"] = {"a*": [round(float(x), 4) for x in a_star], "전수 열거 최대 집합": list(best_set), "top-B(a*)": list(top_b),
                                          "일치": tuple(best_set) == top_b, "최대 기대 보존량": round(best_val, 4),
                                          "질문별 개별 최적 집합의 평균 보존량(질문 지식 있는 상한)": round(float(np.mean([np.sort(A[q])[::-1][:B].sum() for q in range(4)])), 4)}
# (b) 토큰에만 의존하는 고정 점수에서 라운드별 top-B 반복 = 전체 top-B (논문 C.1)
rng_scores = np.array([0.31, 0.12, 0.55, 0.27, 0.44, 0.08, 0.63, 0.19, 0.38, 0.50, 0.22, 0.71])
kept = []
B2 = 4
for start in range(0, len(rng_scores), 3):  # 3 토큰씩 청크
    cand = kept + list(range(start, min(start + 3, len(rng_scores))))
    kept = sorted(sorted(cand, key=lambda i: -rng_scores[i])[:B2])
glob = sorted(np.argsort(-rng_scores)[:B2].tolist())
d["고정 토큰 점수에서 스트리밍 top-B = 전체 top-B"] = {"스트리밍 결과": kept, "전체 top-B": glob, "일치": kept == glob}

# (c) 점수가 라운드마다 바뀌는 경우: S개 소프트맥스의 평균은 캐시를 솎으면 순위가 바뀔 수 있다 (정수 격자 전수 탐색, 결정적)
def avg_softmax(logit_rows, idx):
    out = np.zeros(len(idx))
    for row in logit_rows:
        e = np.exp(np.array([row[i] for i in idx]))
        out += e / e.sum()
    return out / len(logit_rows)


found = None
for l1 in itertools.product(range(0, 5), repeat=3):
    for l2 in itertools.product(range(0, 5), repeat=3):
        rows_ = [l1, l2]
        full = avg_softmax(rows_, [0, 1, 2])
        thin = avg_softmax(rows_, [0, 1])  # 토큰 2 제거
        if (full[0] > full[1]) != (thin[0] > thin[1]) and abs(full[0] - full[1]) > 0.01 and abs(thin[0] - thin[1]) > 0.01:
            found = (l1, l2, full.round(4).tolist(), thin.round(4).tolist())
            break
    if found:
        break
# S=1 이면 순위 불변 (단조)
mono = True
for l1 in itertools.product(range(0, 5), repeat=3):
    full = avg_softmax([l1], [0, 1, 2])
    thin = avg_softmax([l1], [0, 1])
    if (full[0] > full[1]) != (thin[0] > thin[1]) and l1[0] != l1[1]:
        mono = False
d["S=1 소프트맥스는 캐시를 솎아도 두 토큰의 순위가 불변"] = mono
d["S=2 평균 소프트맥스는 순위가 뒤집히는 예가 있음(논문 C.1 '정규화' 항목)"] = {
    "로짓(벡터1)": list(found[0]), "로짓(벡터2)": list(found[1]), "전체 캐시 점수": found[2], "토큰 2 제거 후 점수(토큰 0,1)": found[3],
    "해석": "토큰 0 과 1 의 순위가 토큰 2 의 유무로 뒤집힘",
}

# (d) KL 이 낮아도 top-B 보존량이 낮을 수 있음 (분포 전체를 맞추지 순위를 맞추는 것이 아님). 고정 예
tgt = np.array([0.30, 0.28, 0.02, 0.02, 0.02, 0.02, 0.17, 0.17])
cand_x = np.array([0.20, 0.20, 0.02, 0.02, 0.02, 0.02, 0.26, 0.26])   # 6,7 쪽으로 질량을 옮김: top-2 가 {6,7}
cand_y = np.array([0.50, 0.30, 0.05, 0.05, 0.04, 0.02, 0.02, 0.02])   # top-2 는 정확하나 6,7 질량을 잃음


def kl(p, q):
    return float(np.sum(p * (np.log(p) - np.log(q))))


def retention(score, B_):
    sel = np.argsort(-score)[:B_]
    return float(tgt[sel].sum())


d["KL 과 top-2 보존량"] = {
    "oracle top-2 보존량": round(retention(tgt, 2), 3),
    "후보 X KL": round(kl(tgt, cand_x), 4), "후보 X top-2 보존량": round(retention(cand_x, 2), 3),
    "후보 Y KL": round(kl(tgt, cand_y), 4), "후보 Y top-2 보존량": round(retention(cand_y, 2), 3),
    "X의 KL이 더 작은데 보존량은 더 작음": kl(tgt, cand_x) < kl(tgt, cand_y) and retention(cand_x, 2) < retention(cand_y, 2),
}

# (e) GQA 에서 max 대 합: 그룹 내 두 쿼리 헤드의 점수
ha = np.array([0.50, 0.30, 0.10, 0.10])
hb = np.array([0.05, 0.35, 0.50, 0.10])
d["GQA 집계(두 쿼리 헤드, B=1)"] = {"max 로 고른 토큰": int(np.argmax(np.maximum(ha, hb))), "합(기대 보존량)으로 고른 토큰": int(np.argmax(ha + hb)),
                                    "두 선택이 다름": int(np.argmax(np.maximum(ha, hb))) != int(np.argmax(ha + hb))}
R["derivation_checks"] = d

# sympy: 선형성(기대값 교환)과 softmax 평균의 일반 형태, 강볼록 KL 최소점
q1, q2, q3 = sp.symbols("q1 q2 q3", positive=True)
a1, a2, a3 = sp.symbols("a1 a2 a3", positive=True)
lam = sp.symbols("lam")
a3e = 1 - a1 - a2
KLexpr = a1 * sp.log(a1 / q1) + a2 * sp.log(a2 / q2) + a3e * sp.log(a3e / (1 - q1 - q2))
grad = [sp.simplify(sp.diff(KLexpr, v)) for v in (q1, q2)]
sol = sp.solve(grad, [q1, q2], dict=True)
R["sympy_forward_KL_minimizer"] = {"식": "KL(a||q) = sum a_i log(a_i/q_i), q3=1-q1-q2 (a1+a2+a3=1 아래 정상점)",
                                   "정상점": str(sol), "해석": "a1+a2+a3=1 이면 정상점은 q=a (Gibbs 부등식, 강볼록). 즉 분포를 맞추면 순위도 맞음(파라미터화가 표현할 수 있을 때)"}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
print("wrote", OUT)
for k in ("table_arithmetic", "win_count", "win_by_benchmark", "margins_over_best_baseline"):
    print(k, json.dumps(R[k], ensure_ascii=False)[:600])
