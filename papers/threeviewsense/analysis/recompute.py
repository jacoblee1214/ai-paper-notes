"""3ViewSense (arXiv:2603.07751 v3) 표 재계산과 표본 오차 점검.

논문 표의 숫자를 그대로 옮겨 (1) 표 사이 정합, (2) 보고 값이 문항 수와 맞는지(GRIM),
(3) Wilson 구간, (4) 기준선 대비 차이의 z 검정(비짝지음)과 Holm, (5) 짝지음 McNemar가
유의해지기 위한 최대 불일치율을 계산한다. 모델 추론·학습 없음, 표준 라이브러리 + numpy.
실행: tools/memguard.sh 1024 python -I analysis/recompute.py
"""
import json
import math
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recompute_results.json")

# ---- 표 9: 평가 문항 수 ----
N_ID = {"BC": 500, "BCa": 2202, "OC": 300, "OP": 300, "OCa": 500, "OPa": 500}
N_OOD = {"BC": 235, "BCa": 235, "OC": 108, "OP": 109}
N_EXT = {"MindCube": 1040, "CVBench2D": 1438, "OmniSpatial": 102, "SPBench": 306, "ViewSpatial": 2769}

# ---- 표 1 (ID), 열 순서 BC, BCa, OC, OP, OCa, OPa ----
T1 = {
    "GPT-4o": [15.8, 53.2, 68.3, 39.3, 71.2, 47.2],
    "Gemini-2.0-Flash": [18.2, 54.0, 69.7, 62.7, 86.4, 62.6],
    "GPT-5": [15.8, 50.7, 64.0, 60.3, 77.6, 66.0],
    "Gemini-3-pro": [13.8, 80.2, 83.3, 71.6, 93.2, 93.6],
    "Claude-Sonnet-4.5": [19.0, 63.4, 26.7, 54.3, 61.8, 73.4],
    "SpatialLadder-3B": [8.4, 27.4, 39.6, 25.3, 49.2, 25.6],
    "Spatial-MLLM-4B": [1.8, 24.8, 37.7, None, 24.4, None],
    "SpaceOm-4B": [10.4, 47.2, 63.6, 17.6, 60.2, 25.4],
    "SpaceQwen2.5-VL-3B": [10.6, 48.6, 55.0, 16.0, 63.0, 13.4],
    "XiaoMiMo-VL-7B-RL": [18.2, 59.2, 64.3, 44.3, 77.4, 59.2],
    "GLM4.1V-9B": [15.0, 42.5, 46.6, 39.0, 68.6, 46.2],
    "InternVL3.5-4B": [10.6, 53.2, 51.6, 40.0, 68.2, 50.8],
    "InternVL3.5-8B": [15.6, 54.5, 55.3, 41.0, 73.2, 55.8],
    "Qwen2.5-VL-7B": [9.2, 42.1, 63.3, 23.6, 70.0, 36.4],
    "Qwen2.5-VL-3B": [10.4, 47.4, 58.3, 16.6, 60.0, 16.6],
    "Qwen3-VL-8B": [10.6, 43.8, 62.0, 47.6, 76.6, 60.2],
    "Qwen3-VL-4B": [6.2, 43.4, 59.0, 41.0, 74.8, 45.6],
    "3VS-4B-sft": [33.4, 63.1, 97.0, 91.0, 95.4, 91.8],
    "3VS-4B-rl-strict": [95.0, 88.2, 98.7, 93.3, 97.4, 93.2],
    "3VS-4B-rl-slack": [94.4, 88.6, 98.7, 92.3, 98.4, 93.4],
}
T1_COLS = ["BC", "BCa", "OC", "OP", "OCa", "OPa"]

# ---- 표 2 (OOD 4열 + 외부 5열) ----
T2_COLS = ["BC", "BCa", "OC", "OP", "MindCube", "CVBench2D", "OmniSpatial", "SPBench", "ViewSpatial"]
T2 = {
    "SpatialLadder-3B": [19.6, 43.0, 22.2, 15.6, 38.5, 68.6, 67.6, 30.8, 36.2],
    "SpaceOm-4B": [23.4, 61.7, 46.2, 19.2, 35.5, 68.8, 67.6, 29.7, 34.8],
    "SpaceQwen2.5-VL-3B": [21.2, 62.5, 51.8, 16.5, 36.4, 66.1, 58.8, 28.1, 30.1],
    "InternVL3.5-4B": [33.1, 65.9, 54.6, 34.8, 14.4, 79.4, 67.7, 28.4, 34.1],
    "Qwen2.5-VL-3B": [26.8, 58.7, 47.2, 20.1, 36.1, 68.7, 61.7, 27.1, 33.4],
    "Qwen3-VL-4B": [21.2, 57.8, 50.9, 46.7, 27.2, 77.9, 58.1, 22.2, 35.5],
    "Qwen3-VL-8B": [25.5, 64.7, 56.5, 55.0, 36.2, 81.1, 73.5, 22.8, 38.7],
    "3VS-4B-sft": [31.1, 62.1, 32.4, 72.5, 34.9, 74.3, 56.7, 20.6, 34.4],
    "3VS-4B-rl-strict": [33.2, 71.1, 49.1, 74.3, 36.7, 78.1, 59.1, 23.2, 36.6],
    "3VS-4B-rl-slack": [38.7, 70.2, 50.9, 76.1, 38.9, 79.9, 62.8, 25.4, 37.1],
}
# 표 2에 인쇄된 상대 변화(%) (기준 Qwen3-VL-4B 대비). None은 인쇄되지 않음.
T2_REL_PRINTED = {
    "3VS-4B-sft": [46.7, 7.4, -36.3, 55.2, 28.3, -4.6, -2.4, -7.2, -3.1],
    "3VS-4B-rl-strict": [56.6, 23.0, -3.5, 59.1, 34.9, 0.3, 1.7, 4.5, 3.1],
    "3VS-4B-rl-slack": [82.5, 21.5, 0.0, 63.0, 43.0, 2.6, 8.1, 14.4, 4.5],
}

# ---- 표 11 ----
T11 = {  # model: (BC base, BC desc, Obj base, Obj desc)
    "GPT-5": (15.8, 28.6, 68.2, 88.9),
    "Gemini-3-pro": (13.8, 43.8, 87.4, 98.0),
    "Claude-Sonnet-4.5": (19.0, 46.0, 57.4, 93.8),
    "XiaoMiMo-VL-7B-RL": (18.2, 35.6, 63.1, 60.1),
    "GLM4.1V-9B": (15.0, 10.8, 51.9, 57.1),
    "InternVL3.5-4B": (10.6, 12.2, 54.4, 57.6),
    "InternVL3.5-8B": (15.6, 16.8, 58.4, 61.2),
    "Qwen2.5-VL-7B": (9.2, 10.8, 49.6, 54.1),
    "Qwen3-VL-4B": (6.2, 15.2, 56.4, 69.7),
    "Qwen3-VL-8B": (10.6, 16.4, 63.3, 67.3),
}
T11_REL_PRINTED = {  # (BC rel, Obj rel)
    "GPT-5": (81.0, 30.4), "Gemini-3-pro": (217.4, 12.1), "Claude-Sonnet-4.5": (142.1, 63.4),
    "XiaoMiMo-VL-7B-RL": (95.6, -4.7), "GLM4.1V-9B": (-28.0, 10.0), "InternVL3.5-4B": (15.1, 5.9),
    "InternVL3.5-8B": (7.7, 4.8), "Qwen2.5-VL-7B": (17.4, 9.1), "Qwen3-VL-4B": (145.2, 23.6),
    "Qwen3-VL-8B": (54.7, 6.3),
}
OBJ_W = [N_ID["OC"], N_ID["OP"], N_ID["OCa"], N_ID["OPa"]]  # 300,300,500,500

# ---- 표 4, 5 ----
T4 = {"Direct QA": (80.3, 49.8, 1.3, 7.2), "3ViewSense Reasoning": (70.3, 46.6, 21.2, 34.1)}  # ID, OOD, SPBench, ViewSpatial
T5 = {"OMS-SFT": (48.7, 41.3, 29.6, 33.4), "VGR-SFT": (70.3, 46.6, 32.4, 34.1), "OMS->VGR": (78.6, 49.5, 34.9, 34.4)}  # ID, OOD, MindCube, ViewSpatial


# ---- arXiv v1 표 2의 외부 벤치마크 열 (CLeVR, CV-Bench 2D, OmniSpatial, SPBench-SI, ViewSpatial) ----
V1_EXT_COLS = ["CLeVR", "CVBench2D", "OmniSpatial", "SPBench", "ViewSpatial"]
V1_EXT = {
    "SpatialLadder-3B": [73.2, 68.6, 67.6, 40.8, 36.2],
    "SpaceOm-4B": [28.6, 43.1, 23.5, None, 21.4],
    "SpaceQwen2.5-VL-3B": [96.9, 68.8, 69.6, 29.7, 34.8],
    "InternVL3.5-4B": [80.9, 66.1, 59.8, 28.1, 30.1],
    "Qwen2.5-VL-3B": [76.1, 94.0, 77.5, 43.5, 60.9],
    "Qwen3-VL-4B": [88.6, 68.8, 61.8, 27.1, 33.5],
    "Qwen3-VL-8B": [85.8, 84.7, 79.4, 37.6, 54.7],
    "3VS-4B-sft": [65.5, 80.0, 66.7, 52.6, 71.9],
    "3VS-4B-rl-strict": [74.9, 83.3, 65.7, 52.0, 72.2],
    "3VS-4B-rl-slack": [76.5, 85.1, 67.6, 54.2, 72.9],
}
# v1 표 4 (SFT 단계 절제): (ID, OOD, SPBench, ViewSpatial)
V1_T4 = {"OMS-SFT": (48.7, 41.3, 26.5, 36.4), "VGR-SFT": (70.3, 46.6, 50.2, 68.8), "OMS->VGR": (71.0, 48.5, 52.6, 71.9)}


def wilson(p, n, z=1.959964):
    ph = p / 100.0
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def two_prop(p1, p2, n1, n2):
    """비짝지음 두 비율 z 검정 (합동 분산), 양측 p."""
    a, b = p1 / 100.0, p2 / 100.0
    pp = (a * n1 + b * n2) / (n1 + n2)
    se = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    z = (b - a) / se if se > 0 else float("inf")
    return z, 2 * norm_sf(abs(z))


def max_discordant_frac(delta_pts, n):
    """짝지음 McNemar(연속성 보정 없음)가 z>=1.96이 되려면 불일치 쌍 b+c가
    (b-c)^2/3.8416 이하여야 한다. 그때 b+c를 n으로 나눈 값(최대 불일치율)."""
    diff = abs(delta_pts) / 100.0 * n  # b-c
    return (diff ** 2 / 3.8416) / n


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [None] * m
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def grim_ok(v, n):
    """보고 값 v(소수 1자리)가 어떤 정수 k/n의 (반올림, 내림) 값인지. (round_ok, trunc_ok)"""
    k0 = round(v * n / 100)
    r_ok = t_ok = False
    for k in (k0 - 1, k0, k0 + 1):
        if not 0 <= k <= n:
            continue
        x = 100.0 * k / n
        if abs(x - v) <= 0.05 + 1e-9 and abs(round(x, 1) - v) < 1e-9:
            r_ok = True
        if abs(math.floor(x * 10 + 1e-9) / 10.0 - v) < 1e-9:
            t_ok = True
    return r_ok, t_ok


def main():
    res = {}

    # 1) 표 11 '–'열이 표 1과 같은지, 객체 추론 전체가 표 1의 가중 평균인지
    t11 = {}
    for m, (bc0, bc1, ob0, ob1) in T11.items():
        key = {"Qwen3-VL-4B": "Qwen3-VL-4B", "Qwen3-VL-8B": "Qwen3-VL-8B", "Qwen2.5-VL-7B": "Qwen2.5-VL-7B"}.get(m, m)
        row = T1[key]
        w = sum(row[2 + i] * OBJ_W[i] for i in range(4)) / sum(OBJ_W)
        rel_bc = 100 * (bc1 - bc0) / bc0
        rel_ob = 100 * (ob1 - ob0) / ob0
        t11[m] = {
            "T1_BC": row[0], "T11_BC": bc0, "BC_match": abs(row[0] - bc0) < 1e-9,
            "T1_obj_weighted": round(w, 2), "T11_obj": ob0, "obj_match": abs(w - ob0) <= 0.051,
            "rel_BC_calc": round(rel_bc, 1), "rel_BC_printed": T11_REL_PRINTED[m][0],
            "rel_obj_calc": round(rel_ob, 1), "rel_obj_printed": T11_REL_PRINTED[m][1],
        }
    res["table11_vs_table1"] = t11

    # 2) 표 2 상대 변화 인쇄값 재계산
    base = T2["Qwen3-VL-4B"]
    rel = {}
    for m, printed in T2_REL_PRINTED.items():
        calc = [round(100 * (T2[m][i] - base[i]) / base[i], 1) for i in range(9)]
        rel[m] = {"calc": calc, "printed": printed, "diff": [round(c - p, 1) for c, p in zip(calc, printed)]}
    res["table2_relative"] = rel

    # 3) 표 4, 5 평균 재계산
    avg = {}
    for m in ("3VS-4B-sft", "3VS-4B-rl-strict", "3VS-4B-rl-slack"):
        id_mean = sum(T1[m]) / 6
        ood_mean = sum(T2[m][:4]) / 4
        id_w = sum(T1[m][i] * N_ID[c] for i, c in enumerate(T1_COLS)) / sum(N_ID.values())
        ood_w = sum(T2[m][i] * N_OOD[c] for i, c in enumerate(["BC", "BCa", "OC", "OP"])) / sum(N_OOD.values())
        avg[m] = {"ID_unweighted_6col": round(id_mean, 2), "ID_weighted_by_n": round(id_w, 2),
                  "OOD_unweighted_4col": round(ood_mean, 2), "OOD_weighted_by_n": round(ood_w, 2)}
    res["table45_averages"] = avg
    res["table45_printed"] = {"T4": T4, "T5": T5}

    # 4) GRIM: 보고 값이 표 9·C.1의 문항 수로 만들어지는가
    grim_bad = []
    grim_trunc_only = []
    grim_stats = {"round": 0, "trunc": 0, "either": 0}
    grim_total = 0
    for m, row in T1.items():
        for i, v in enumerate(row):
            if v is None:
                continue
            grim_total += 1
            n = N_ID[T1_COLS[i]]
            ro, to = grim_ok(v, n)
            grim_stats["round"] += ro
            grim_stats["trunc"] += to
            grim_stats["either"] += (ro or to)
            if not (ro or to):
                grim_bad.append({"table": 1, "model": m, "col": T1_COLS[i], "n": n, "value": v})
            elif not ro:
                grim_trunc_only.append({"table": 1, "model": m, "col": T1_COLS[i], "n": n, "value": v})
    for m, row in T2.items():
        for i, v in enumerate(row):
            grim_total += 1
            c = T2_COLS[i]
            n = N_OOD.get(c) or N_EXT[c]
            ro, to = grim_ok(v, n)
            grim_stats["round"] += ro
            grim_stats["trunc"] += to
            grim_stats["either"] += (ro or to)
            if not (ro or to):
                grim_bad.append({"table": 2, "model": m, "col": c, "n": n, "value": v})
            elif not ro:
                grim_trunc_only.append({"table": 2, "model": m, "col": c, "n": n, "value": v})
    res["grim"] = {"cells_checked": grim_total, "consistent_with": grim_stats, "only_truncation_consistent": len(grim_trunc_only), "inconsistent_under_both": grim_bad}

    # 5) 기준선 대비 차이 (표 2, Qwen3-VL-4B 기준) z 검정 + Holm, 짝지음 한계
    cmp = {}
    for m in ("3VS-4B-sft", "3VS-4B-rl-strict", "3VS-4B-rl-slack"):
        rows = []
        for i, c in enumerate(T2_COLS):
            n = N_OOD.get(c) or N_EXT[c]
            z, p = two_prop(base[i], T2[m][i], n, n)
            lo, hi = wilson(T2[m][i], n)
            blo, bhi = wilson(base[i], n)
            d = T2[m][i] - base[i]
            rows.append({"col": c, "n": n, "base": base[i], "model": T2[m][i], "delta": round(d, 1),
                         "wilson_model": [round(lo, 1), round(hi, 1)], "wilson_base": [round(blo, 1), round(bhi, 1)],
                         "z_unpaired": round(z, 2), "p": p,
                         "max_discordant_frac_for_paired_sig": round(max_discordant_frac(d, n), 3) if d != 0 else None})
        adj = holm([r["p"] for r in rows])
        for r, a in zip(rows, adj):
            r["p_holm"] = a
            r["p"] = round(r["p"], 4)
            r["p_holm"] = round(a, 4)
        cmp[m] = rows
    res["table2_vs_base"] = cmp

    # 6) 같은 표 안의 다른 비교
    other = []

    def add(name, a, b, n, note=""):
        z, p = two_prop(a, b, n, n)
        other.append({"cmp": name, "a": a, "b": b, "n": n, "delta": round(b - a, 1), "z_unpaired": round(z, 2),
                      "p": round(p, 4), "max_discordant_frac": round(max_discordant_frac(b - a, n), 3), "note": note})

    for i, c in enumerate(T2_COLS):
        n = N_OOD.get(c) or N_EXT[c]
        add(f"strict->slack {c}", T2["3VS-4B-rl-strict"][i], T2["3VS-4B-rl-slack"][i], n, "표 2")
    add("VGR-only -> two-stage MindCube", 32.4, 34.9, 1040, "표 5")
    add("VGR-only -> two-stage ViewSpatial", 34.1, 34.4, 2769, "표 5")
    add("two-stage SFT -> rl-slack MindCube", 34.9, 38.9, 1040, "표 2")
    add("4B-slack vs Qwen3-VL-8B OmniSpatial", 73.5, 62.8, 102, "표 2 (8B가 높음)")
    add("4B-slack vs Qwen3-VL-8B CV-Bench", 81.1, 79.9, 1438, "표 2")
    add("4B-slack vs Qwen3-VL-8B ViewSpatial", 38.7, 37.1, 2769, "표 2")
    add("Direct-QA vs VGR SPBench (표 4)", 1.3, 21.2, 306, "Direct QA는 기준(22.2)보다도 낮아 형식 실패 의심")
    res["other_comparisons"] = other

    # 7) 표 11: 3-view 설명 주입 효과 (BC n=500, Obj n=1600)
    t11s = []
    for m, (bc0, bc1, ob0, ob1) in T11.items():
        z1, p1 = two_prop(bc0, bc1, 500, 500)
        z2, p2 = two_prop(ob0, ob1, 1600, 1600)
        t11s.append({"model": m, "BC": [bc0, bc1], "BC_z": round(z1, 2), "BC_p": round(p1, 4),
                     "Obj": [ob0, ob1], "Obj_z": round(z2, 2), "Obj_p": round(p2, 4)})
    ps = [x["BC_p"] for x in t11s] + [x["Obj_p"] for x in t11s]
    adj = holm(ps)
    for i, x in enumerate(t11s):
        x["BC_p_holm"] = round(adj[i], 4)
        x["Obj_p_holm"] = round(adj[len(t11s) + i], 4)
    res["table11_tests"] = t11s

    # 8) 대표 Wilson 구간 (표 1)
    heads = {}
    for m in ("Qwen3-VL-4B", "Gemini-3-pro", "3VS-4B-sft", "3VS-4B-rl-strict", "3VS-4B-rl-slack"):
        heads[m] = {c: [T1[m][i], [round(x, 1) for x in wilson(T1[m][i], N_ID[c])]] for i, c in enumerate(T1_COLS)}
    res["table1_wilson"] = heads

    # 9) Table 3 평균 토큰 vs max_tokens 상한 (산술)
    res["table3_cap_check"] = {"base_BC_mean_tokens": 10218.9,
                               "run_spatial_eval_sh_default_max_tokens": 4096,
                               "eval_vlm_with_vllm_sh_default_max_tokens": 16384,
                               "mean_exceeds_4096": 10218.9 > 4096,
                               "mean_over_16384": round(10218.9 / 16384, 3)}

    # 10) 그림 1 / 서론 "30% 절대 향상"
    res["gemini3pro_gain_points"] = round(43.8 - 13.8, 1)


    # 11) v1 -> v3 외부 벤치마크 값 변화 (같은 벤치마크, 같은 문항 수)
    v1v3 = {}
    common = ["CVBench2D", "OmniSpatial", "SPBench", "ViewSpatial"]
    for m in V1_EXT:
        if m not in T2:
            continue
        row = {}
        for c in common:
            a = V1_EXT[m][V1_EXT_COLS.index(c)]
            b = T2[m][T2_COLS.index(c)]
            row[c] = {"v1": a, "v3": b, "diff": None if a is None else round(b - a, 1)}
        v1v3[m] = row
    gain = {}
    for c in common:
        a0, a1 = V1_EXT["Qwen3-VL-4B"][V1_EXT_COLS.index(c)], V1_EXT["3VS-4B-rl-slack"][V1_EXT_COLS.index(c)]
        b0, b1 = T2["Qwen3-VL-4B"][T2_COLS.index(c)], T2["3VS-4B-rl-slack"][T2_COLS.index(c)]
        gain[c] = {"v1_base": a0, "v1_slack": a1, "v1_gain": round(a1 - a0, 1), "v3_base": b0, "v3_slack": b1, "v3_gain": round(b1 - b0, 1)}
    res["v1_vs_v3"] = {"per_model": v1v3, "slack_minus_base": gain,
                       "table4_v1": V1_T4, "table5_v3_external": {"VGR-SFT": (32.4, 34.1), "OMS->VGR": (34.9, 34.4)}}
    # v1 행 이름 어긋남 흔적: v3의 다른 행과 4칸 중 3칸 이상 같은 v1 행
    shift = []
    for m1, r1 in V1_EXT.items():
        if m1 in ("Qwen3-VL-4B", "Qwen3-VL-8B") or m1.startswith("3VS"):
            continue
        for m3, r3 in T2.items():
            if m3 == m1:
                continue
            same = sum(1 for c in common if V1_EXT[m1][V1_EXT_COLS.index(c)] == T2[m3][T2_COLS.index(c)])
            if same >= 3:
                shift.append({"v1_row": m1, "matches_v3_row": m3, "equal_cells_of_4": same})
    res["v1_vs_v3"]["row_shift_hints"] = shift

    # 12) 최소 검출 효과 MDE = 2.80*sqrt(q/n) (짝지음 가정, 양측 5%, 검정력 80%; q = 두 모델이 다르게 답하는 문항 비율,
    #     cambrian1/prismatic_vlms 분석과 같은 규약)
    mde = {}
    for name, n in list(N_ID.items()) + list(N_OOD.items()) + list(N_EXT.items()):
        mde[name] = {"n": n, **{f"q={q}": round(280 * math.sqrt(q / n), 1) for q in (0.1, 0.2, 0.3)}}
    res["mde_points"] = mde

    with open(OUT, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
