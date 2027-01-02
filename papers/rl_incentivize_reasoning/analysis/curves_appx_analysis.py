"""부록 곡선(digitize_appx_results.json)의 교차 k, 끝 격차의 문항 수 환산, 쌍 비교 정확 검정 범위를 계산한다. 난수 없음, 모델 추론 없음.

  V1  검증: 그림 17(T=0.6)과 그림 18(기반 T=0.6, RL T=0.6)은 그림 2·10과 같은 모델·벤치마크의 곡선이어야 한다.
      같은 k에서의 값 차이(그림 18은 k 격자가 달라 log k 선형 보간)와, 그림 16의 GRPO(n=8, 450단계)·기반 곡선이 표 4(그림 8 아래 줄)의 값과 맞는지 본다.
  R1a 그림 17: 온도별(0.6, 1.0, 1.2) 기반 대 RL의 교차 k와 끝 격차.
  R1b 그림 18: 엔트로피를 맞춘 RL(T를 올림) 대 기반, RL(T=0.6) 대 맞춘 RL(온도의 효과).
  R1c 그림 12·13: LiveCodeBench(N 복원), 필터링한 AIME24(N = 18).
  R1d 그림 16: n=32(220단계), +KL(450단계), GRPO(n=8, 450단계), 기반의 쌍별 격차.

문항 수 N: AIME24 30, AMC23 40, MATH500 500, Minerva 272, Olympiad 675, GSM8K 1319, 필터링 AIME24 18(본문 부록 C.2), Omni-MATH-Train 2000,
Omni-MATH-Test 821(표 4), LiveCodeBench 2024.8-2025.1은 끝값 복원으로 279(아래 snap), 2023.5-2025.1은 880으로 가정(확인하지 못함).
쌍 비교 p 범위(최선 = 불일치가 모두 한쪽, 중간 = 반대쪽이 N의 1%, 최악 = 집합 크기로 가능한 최대)는 03 §4의 정의와 같다.
결과는 curves_appx_analysis_results.json. 실행: python -I analysis/curves_appx_analysis.py (numpy, scipy)
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).parent
A = json.load(open(HERE / "digitize_appx_results.json"))
F2 = json.load(open(HERE / "digitize_fig2_results.json"))
EX = json.load(open(HERE / "digitize_extra_results.json"))
F8 = json.load(open(HERE / "digitize_fig8_results.json"))
N_OF = {"AIME24": 30, "AMC23": 40, "MATH500": 500, "Minerva": 272, "Olympiad": 675, "GSM8K": 1319}


def sign_p(b, c):
    n = b + c
    return 1.0 if n == 0 else float(binomtest(min(b, c), n, 0.5).pvalue)


def crossing(k, hi, lo):
    """'hi' 곡선이 처음 'lo' 이상이 되는 k(로그 보간)와, 그 뒤 끝까지 hi >= lo 인 가장 작은 k."""
    k = np.asarray(k, float)
    d = np.asarray(hi) - np.asarray(lo)
    lk = np.log2(k)
    first = None
    for i in range(len(d)):
        if d[i] >= 0:
            first = float(k[0]) if i == 0 else float(2 ** (lk[i - 1] + (-d[i - 1] / (d[i] - d[i - 1])) * (lk[i] - lk[i - 1])))
            break
    neg = np.where(d < 0)[0]
    if len(neg) == 0:
        persist = float(k[0])
    elif neg[-1] == len(d) - 1:
        persist = None
    else:
        i = neg[-1]
        persist = float(2 ** (lk[i] + (-d[i] / (d[i + 1] - d[i])) * (lk[i + 1] - lk[i])))
    return first, persist


def pair_stats(name, k, hi, lo, N, who=("기반", "RL")):
    """hi = '먼저 쓴 곡선'(기반 등), lo = 비교 곡선. 끝 격차 = hi - lo 를 문항 수로 환산한다."""
    k = np.asarray(k, float)
    hi = np.asarray(hi, float)
    lo = np.asarray(lo, float)
    first, persist = crossing(k, hi, lo)
    out = {
        "name": name, "N": N, "who": list(who), "k_max": float(k[-1]), "k1_hi": round(float(hi[0]), 4), "k1_lo": round(float(lo[0]), 4),
        "last_hi": round(float(hi[-1]), 4), "last_lo": round(float(lo[-1]), 4), "last_gap_points": round(float((hi[-1] - lo[-1]) * 100), 2),
        "max_lo_advantage_points": round(float(np.max(lo - hi)) * 100, 2), "k_at_max_lo_advantage": float(k[int(np.argmax(lo - hi))]),
        "first_cross_k": None if first is None else round(first, 1), "persistent_cross_k": None if persist is None else round(persist, 1),
    }
    if N:
        B, R = round(hi[-1] * N), round(lo[-1] * N)
        d = B - R
        out.update({"problems_hi": B, "problems_lo": R, "gap_problems": d})
        if d != 0:
            big, small = (B, R) if d > 0 else (R, B)
            dd = abs(d)
            cmax = min(small, N - big)
            cmid = min(cmax, round(0.01 * N))
            out["sign_p_best"] = float(f"{sign_p(dd, 0):.3g}")
            out["sign_p_mid"] = float(f"{sign_p(cmid + dd, cmid):.3g}")
            out["sign_p_worst"] = float(f"{sign_p(cmax + dd, cmax):.3g}")
        else:
            out["sign_p_best"] = out["sign_p_mid"] = out["sign_p_worst"] = 1.0
        out["snap_residual_last"] = [round(abs(hi[-1] * N - B), 3), round(abs(lo[-1] * N - R), 3)]
    return out


def interp(k_to, k_from, v_from):
    return np.interp(np.log2(k_to), np.log2(k_from), v_from)


res = {}

# ---- V1 검증
v1 = {}
for bench in ("AIME24", "MATH500"):
    f2 = F2[f"{bench}|Qwen2.5-7B"]
    a = A[f"Fig17 {bench} T=0.6"]
    k17 = np.array(a["base"]["k"])
    k2 = np.array(f2["k"])
    d = [float(np.max(np.abs(interp(k2, k17, a["base"]["v"]) - np.array(f2["base"])))), float(np.max(np.abs(interp(k2, k17, a["rl"]["v"]) - np.array(f2["rl"]))))]
    v1[f"Fig17 T=0.6 대 그림 2 {bench} Qwen-7B"] = {"n_points": [len(k17), len(k2)], "max_abs_diff_base_rl_points": [round(x * 100, 2) for x in d]}
for bench in ("AIME24", "MATH500", "Minerva", "Olympiad", "AMC23", "GSM8K"):
    a = A[f"Fig18 {bench}"]
    k18 = np.array(a["base"]["k"])
    if f"{bench}|Qwen2.5-7B" in F2:
        f = F2[f"{bench}|Qwen2.5-7B"]
        k2, b2, r2 = np.array(f["k"]), np.array(f["base"]), np.array(f["rl"])
    else:
        f = EX[f"Fig10 {bench} Qwen2.5-7B"]
        k2, b2, r2 = np.array(f["base"]["k"]), np.array(f["base"]["v"]), np.array(f["rl"]["v"])
    kk = k2[k2 <= k18[-1] * 1.001]
    d = [float(np.max(np.abs(interp(kk, k18, a["base"]["v"]) - b2[: len(kk)]))), float(np.max(np.abs(interp(kk, k18, a["rl"]["v"]) - r2[: len(kk)])))]
    v1[f"Fig18 대 그림 2/10 {bench} Qwen-7B"] = {"n_points": [len(k18), len(k2)], "max_abs_diff_base_rl_points": [round(x * 100, 2) for x in d]}
for panel, tab in (("Omni-MATH-Train", "bottom|Omni-MATH-Train|GRPO-step450"), ("Omni-MATH-Test", "bottom|Omni-MATH-Test|GRPO-step450"), ("MATH500", "bottom|MATH500|GRPO-step450")):
    a = A[f"Fig16 {panel}"]
    t = F8[tab]
    tb = F8[tab.replace("GRPO-step450", "Qwen2.5-7B")]
    v1[f"Fig16 {panel} GRPO(n=8) 대 표 4 step450"] = {"k1_fig16": a["base"]["v"][0], "k1_table": t["table_pass1"] / 100, "k256_fig16": a["base"]["v"][-1], "k256_table": t["table_pass256"] / 100}
    v1[f"Fig16 {panel} 기반(회색) 대 표 4"] = {"k256_fig16": a["gray"]["v"][-1], "k256_table": tb["table_pass256"] / 100}
res["V1"] = v1
res["V1_max_abs_diff_points_curves"] = max(max(x["max_abs_diff_base_rl_points"]) for x in v1.values() if "max_abs_diff_base_rl_points" in x)

# ---- R1a 그림 17
r1a = []
for bench in ("AIME24", "MATH500"):
    for T in ("0.6", "1.0", "1.2"):
        a = A[f"Fig17 {bench} T={T}"]
        s = pair_stats(f"그림 17 {bench} T={T}", a["base"]["k"], a["base"]["v"], a["rl"]["v"], N_OF[bench])
        r1a.append(s)
res["R1a_fig17"] = r1a

# ---- R1b 그림 18
r1b = []
for bench in ("AIME24", "AMC23", "GSM8K", "MATH500", "Minerva", "Olympiad"):
    a = A[f"Fig18 {bench}"]
    N = N_OF[bench]
    s_m = pair_stats(f"그림 18 {bench}: 기반(T=0.6) 대 엔트로피를 맞춘 RL", a["base"]["k"], a["base"]["v"], a["rl_matched"]["v"], N)
    s_r = pair_stats(f"그림 18 {bench}: 기반(T=0.6) 대 RL(T=0.6)", a["base"]["k"], a["base"]["v"], a["rl"]["v"], N)
    temp_gain_end = round((a["rl_matched"]["v"][-1] - a["rl"]["v"][-1]) * 100, 2)
    temp_gain_k1 = round((a["rl_matched"]["v"][0] - a["rl"]["v"][0]) * 100, 2)
    r1b.append({"bench": bench, "matched": s_m, "rl_t06": s_r, "temp_gain_at_end_points": temp_gain_end, "temp_gain_at_k1_points": temp_gain_k1,
                "temp_gain_at_end_problems": round(temp_gain_end / 100 * N, 1)})
res["R1b_fig18"] = r1b

# ---- R1c 그림 12, 13
# LiveCodeBench N 복원: 두 곡선의 끝값이 1/N 의 정수배에 가장 가까운 N (읽기 오차 0.0007 x N 을 허용)
snap = {}
for key in ("Fig12 LiveCodeBench 2024.8-2025.1", "Fig12 LiveCodeBench 2023.5-2025.1"):
    ends = [A[key]["base"]["v"][-1], A[key]["rl"]["v"][-1]]
    cand = [N for N in range(10, 1100) if max(abs(e * N - round(e * N)) for e in ends) < 0.12]
    snap[key] = {"end_values": ends, "n_candidates_in_10_1100": len(cand), "resid_at_279": [round(abs(e * 279 - round(e * 279)), 3) for e in ends], "resid_at_880": [round(abs(e * 880 - round(e * 880)), 3) for e in ends]}
res["R1c_lcb_snap"] = snap
res["R1c_fig12"] = [
    pair_stats("그림 12 LiveCodeBench 2024.8-2025.1 (N=279 복원)", A["Fig12 LiveCodeBench 2024.8-2025.1"]["base"]["k"], A["Fig12 LiveCodeBench 2024.8-2025.1"]["base"]["v"], A["Fig12 LiveCodeBench 2024.8-2025.1"]["rl"]["v"], 279, ("Instruct-1M", "Coder-R1")),
    pair_stats("그림 12 LiveCodeBench 2023.5-2025.1 (N=880 가정)", A["Fig12 LiveCodeBench 2023.5-2025.1"]["base"]["k"], A["Fig12 LiveCodeBench 2023.5-2025.1"]["base"]["v"], A["Fig12 LiveCodeBench 2023.5-2025.1"]["rl"]["v"], 880, ("Instruct-1M", "Coder-R1")),
]
a = A["Fig13 AIME24 filtered"]
s13 = pair_stats("그림 13 필터링한 AIME24(N=18)", a["base"]["k"], a["base"]["v"], a["rl"]["v"], 18)
f2 = F2["AIME24|Qwen2.5-7B"]
B_all, R_all = round(f2["base"][-1] * 30), round(f2["rl"][-1] * 30)
s13["unfiltered"] = {"base": B_all, "rl": R_all, "removed_12_base": B_all - s13["problems_hi"], "removed_12_rl": R_all - s13["problems_lo"]}
res["R1c_fig13"] = s13

# ---- R1d 그림 16
NOM = {"Omni-MATH-Train": 2000, "Omni-MATH-Test": 821, "MATH500": 500}
r1d = []
for panel, N in NOM.items():
    a = A[f"Fig16 {panel}"]

    def al(r1, r2):
        k1, v1_ = np.array(a[r1]["k"]), np.array(a[r1]["v"])
        k2, v2_ = np.array(a[r2]["k"]), np.array(a[r2]["v"])
        ks = [x for x in k1 if x in set(k2)]
        return np.array(ks), np.array([v1_[list(k1).index(x)] for x in ks]), np.array([v2_[list(k2).index(x)] for x in ks])

    pairs = [
        ("n=32(220단계) 대 GRPO n=8(450단계)", "black", "base"),
        ("+KL(450단계) 대 GRPO n=8(450단계)", "orange", "base"),
        ("Qwen2.5-7B 기반 대 GRPO n=8(450단계)", "gray", "base"),
        ("Qwen2.5-7B 기반 대 n=32(220단계)", "gray", "black"),
    ]
    for label, x, y in pairs:
        k, vx, vy = al(x, y)
        s = pair_stats(f"그림 16 {panel}: {label}", k, vx, vy, N, (x, y))
        r1d.append(s)
res["R1d_fig16"] = r1d

json.dump(res, open(HERE / "curves_appx_analysis_results.json", "w"), ensure_ascii=False, indent=1)


def line(s):
    return (s["name"], "N", s["N"], "kmax", s["k_max"], "k1", s["k1_hi"], s["k1_lo"], "end", s["last_hi"], s["last_lo"], "gap_pts", s["last_gap_points"], "gap_prob", s.get("gap_problems"),
            "cross", s["first_cross_k"], s["persistent_cross_k"], "p", s.get("sign_p_best"), s.get("sign_p_mid"), s.get("sign_p_worst"), "snap", s.get("snap_residual_last"))


print("V1", json.dumps(res["V1"], ensure_ascii=False))
print("V1 max diff (points)", res["V1_max_abs_diff_points_curves"])
for s in res["R1a_fig17"]:
    print(line(s))
for r in res["R1b_fig18"]:
    print("MATCHED", line(r["matched"]))
    print("  RL06", line(r["rl_t06"]), "temp gain end/k1 pts", r["temp_gain_at_end_points"], r["temp_gain_at_k1_points"], "problems", r["temp_gain_at_end_problems"])
print(json.dumps(res["R1c_lcb_snap"]))
for s in res["R1c_fig12"] + [res["R1c_fig13"]]:
    print(line(s))
print(res["R1c_fig13"]["unfiltered"])
for s in res["R1d_fig16"]:
    print(line(s))
