"""인쇄 수치 재계산과 토이 결과. 실행: python3 recompute.py (저장소 루트에서 memguard로 감싸 1 GB 미만, 수 초).

1. 논문 4절·부록의 인쇄 수치 산술 (충실도 13%, 불완전성 87%, 최소성 표 26행의 반올림 구간, 부분집합 수)
2. 공개 결과 파일(공식 저장소 pts/*.pt, 불완전성 그림 6의 점)의 통계. repo/가 없으면 건너뜀. weights_only=True로만 읽는다.
3. 고정 시드 attention-only 토이에서 경로 패칭 간선 분해와 세 기준의 전수 검사 (난수 표집 없음)
"""
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import minimal_impl as mi  # noqa: E402

torch.set_num_threads(1)
OUT = {}


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


# ---------------------------------------------------------------- 1. 인쇄 수치
FM = 3.56
paper = {
    "faithfulness_gap": 0.46,
    "gap_over_FM": 0.46 / FM,
    "F_C_over_FM": 1 - 0.46 / FM,
    "greedy_incompleteness_text": 3.09,
    "greedy_incompleteness_over_FM": 3.09 / FM,
    "n_subsets_circuit_26": 2 ** 26,
    "n_subsets_circuit_26_text": "2^26 = 67,108,864",
}
# 그림 20의 (v, F(C \ (K u {v})), F(C \ K)) 26행. 논문 PDF 텍스트에서 옮김(소수 둘째 자리 반올림 값).
FIG20 = [
    ("9.9", 2.26, 2.62), ("10.0", 1.91, 2.26), ("9.6", 2.11, 1.91), ("10.7", 4.07, 3.13), ("11.10", 4.07, 3.27),
    ("8.10", 0.24, 1.01), ("7.9", 0.24, 0.92), ("8.6", 0.24, 0.86), ("7.3", 0.24, 0.43), ("5.5", 0.97, 2.12),
    ("5.9", 3.33, 4.07), ("6.9", 0.97, 1.46), ("5.8", 3.83, 4.07), ("0.1", 0.60, 1.90), ("0.10", 0.60, 1.66),
    ("3.0", 0.60, 1.05), ("4.11", 1.31, 2.28), ("2.2", 1.31, 1.75), ("11.2", 0.95, 1.37), ("10.6", 1.65, 1.88),
    ("10.10", 1.88, 2.11), ("10.2", 1.49, 1.65), ("9.7", 0.81, 0.95), ("10.1", 1.37, 1.49), ("11.9", 0.41, 0.45),
    ("9.0", 0.41, 0.45),
]
rows = []
for v, a, b in FIG20:
    sc = abs(a - b)
    lo, hi = max(sc - 0.01, 0.0), sc + 0.01  # 두 값 각각 +-0.005 반올림
    rows.append({"v": v, "score": round(sc, 2), "pct_of_FM": round(100 * sc / FM, 2),
                 "pct_lo": round(100 * lo / FM, 2), "pct_hi": round(100 * hi / FM, 2)})
paper["fig20_n_rows"] = len(rows)
paper["fig20_min_pct"] = min(r["pct_of_FM"] for r in rows)
paper["fig20_rows_below_1pct_nominal"] = [r["v"] for r in rows if r["pct_of_FM"] < 1.0]
paper["fig20_rows_whose_rounding_interval_includes_below_1pct"] = [r["v"] for r in rows if r["pct_lo"] < 1.0]
paper["fig20_smallest_three"] = sorted(rows, key=lambda r: r["score"])[:3]
paper["fig20_removal_raises_F"] = [v for v, a, b in FIG20 if a > b]
# 그림 8: 적대 예시의 S > IO 비율 23.4%, 대조 0.4%, pIOI 0.7%. 표본 수는 본문에 없다. 저장소 advex.py의 N=500을 가정한 구간
paper["adversarial_assuming_N500"] = {
    "k_for_23.4pct": 117, "wilson95": wilson(117, 500),
    "k_for_0.4pct": 2, "wilson95_ctrl": wilson(2, 500),
    "note": "N은 본문에 없고 advex.py의 N=500, 150 중 하나를 가정한 값. 가정이 틀리면 구간이 달라짐",
}
paper["F_M_text_vs_fig8"] = {"text_3.56": 3.56, "fig8_pIOI": 3.55}

# 그림 9: S-Inhibition 헤드 출력을 신호별 데이터셋에서 가져와 패칭한 뒤의 logit 차이(논문 PDF 텍스트에서 옮김).
# 행 = 이름(토큰) 신호 [원래, 무작위, S와 IO 뒤바꿈], 열 = 위치 신호 [원래, 뒤집음]. "두 효과의 합으로 분해된다"를 차분의 차로 점검.
FIG9 = {"orig_pos": [3.55, 2.45, 1.77], "inv_pos": [-0.99, -1.96, -3.16]}
tok_eff_orig = [FIG9["orig_pos"][i] - FIG9["orig_pos"][0] for i in (1, 2)]
tok_eff_inv = [FIG9["inv_pos"][i] - FIG9["inv_pos"][0] for i in (1, 2)]
pos_eff = [FIG9["inv_pos"][i] - FIG9["orig_pos"][i] for i in range(3)]
paper["fig9_additivity"] = {
    "token_effect_at_original_position": tok_eff_orig,
    "token_effect_at_inverted_position": tok_eff_inv,
    "interaction_random_token": tok_eff_inv[0] - tok_eff_orig[0],
    "interaction_swapped_token": tok_eff_inv[1] - tok_eff_orig[1],
    "position_effect_by_token_row": pos_eff,
    "interaction_over_token_effect": [(tok_eff_inv[i] - tok_eff_orig[i]) / tok_eff_orig[i] for i in (0, 1)],
    "note": "각 칸의 표본 수와 구간은 본문에 없음. 상호작용 항 0.13과 -0.39가 표본 오차 안인지는 판단 불가",
}
OUT["paper_arithmetic"] = paper

# ---------------------------------------------------------------- 2. 공개 결과 파일
pts = os.path.join(HERE, "..", "repo", "pts")
if os.path.isdir(pts):
    L = lambda n: torch.load(os.path.join(pts, n + ".pt"), weights_only=True, map_location="cpu")
    res = {}
    for mode in ["complete", "naive"]:
        gx, gy = [float(v) for v in L(mode + "_xs")], [float(v) for v in L(mode + "_ys")]
        rx, ry = [float(v) for v in L(mode + "_random_xs")], [float(v) for v in L(mode + "_random_ys")]
        gd = [abs(a - b) for a, b in zip(gx, gy)]
        rd = [abs(a - b) for a, b in zip(rx, ry)]
        res[mode] = {
            "greedy_points": len(gd), "greedy_max": max(gd), "greedy_max_over_FM": max(gd) / FM,
            "greedy_mean": sum(gd) / len(gd), "greedy_min": min(gd),
            "random_points": len(rd), "random_max": max(rd), "random_mean": sum(rd) / len(rd),
            "random_mean_over_FM": sum(rd) / len(rd) / FM,
            "random_n_above_1.0": sum(d > 1.0 for d in rd),
        }
    OUT["official_pts_fig6_points"] = res
    OUT["official_pts_note"] = ("repo/pts는 공식 저장소(HEAD ea15315)의 파일. 논문 그림 6 캡션은 무작위 K 10개, 탐욕 K 10개, "
                                "부록 M은 탐욕 5개 집합이라고 쓰는데 파일은 무작위 100점, 탐욕 26점(complete)이다.")

# ---------------------------------------------------------------- 3. 토이
G, TO = 6, 7
SI = [(0, 1), (2, 3), (4, 5), (1, 2)]
ABC = [(3, 4, 5), (4, 5, 0), (5, 0, 1), (3, 0, 4)]
X = torch.tensor([[s, io, G, s, TO] for s, io in SI])
XN = torch.tensor([[a, b, G, c, TO] for a, b, c in ABC])
IO = torch.tensor([io for _, io in SI])
S = torch.tensor([s for s, _ in SI])
M = mi.AttnOnly(seed=0)
base, _ = M.forward(X)
ld0 = float(mi.logit_diff(base, IO, S).mean())


def dld(logits):
    return float(mi.logit_diff(logits, IO, S).mean()) - ld0


toy = {"F_M": ld0, "senders": {}}
for snd in M.heads:
    recv = mi.all_receivers(M, snd)
    tot = dld(mi.activation_patch(M, X, XN, snd))
    d = {"total_act_patch": tot, "direct": dld(mi.path_patch_edges(M, X, XN, snd, ["final"]))}
    # 주의 패턴 고정 시 간선 효과 합
    tot_f = dld(mi.activation_patch(M, X, XN, snd, freeze_patterns=True))
    sm_f = sum(dld(mi.path_patch_edges(M, X, XN, snd, [r], freeze_patterns=True)) for r in recv)
    d["total_frozen"] = tot_f
    d["sum_edges_frozen"] = sm_f
    d["additivity_gap_frozen"] = abs(tot_f - sm_f)
    # 패턴을 고정하지 않으면: 간선 효과 합(final + 각 q,k,v)과 전체의 차
    sm = sum(dld(mi.path_patch_edges(M, X, XN, snd, [r])) for r in recv)
    d["sum_edges_unfrozen"] = sm
    d["additivity_gap_unfrozen"] = abs(tot - sm)
    d["max_logit_diff_gap_alg1_vs_edges_final"] = float(
        (mi.path_patch_alg1(M, X, XN, snd, ["final"]) - mi.path_patch_edges(M, X, XN, snd, ["final"])).abs().max())
    toy["senders"][f"{snd[0]}.{snd[1]}"] = d

# 세 기준 전수 검사 (6개 헤드, 부분집합 64개)
F = mi.make_F(M, X, IO, S, ref_x=XN, mode="mean")
Mset = frozenset(M.heads)
fm = F(Mset)
crit = []
for C in mi.subsets(M.heads):
    if len(C) in (0, len(Mset)):
        continue
    gap = mi.faithfulness_gap(F, Mset, C)
    inc, argk = mi.max_incompleteness(F, Mset, C)
    crit.append({"C": sorted(f"{l}.{h}" for l, h in C), "faith_gap": gap, "max_incompleteness": inc,
                 "argmax_K": sorted(f"{l}.{h}" for l, h in argk)})
crit.sort(key=lambda r: r["faith_gap"])
toy["F_M_mean_ablation"] = fm
toy["n_proper_circuits"] = len(crit)
toy["most_faithful_five"] = crit[:5]
tol = 0.13 * abs(fm)
faithful = [r for r in crit if r["faith_gap"] <= tol]
toy["faithful_within_13pct"] = {
    "n": len(faithful),
    "n_with_max_incompleteness_over_50pct_of_FM": sum(r["max_incompleteness"] >= 0.5 * abs(fm) for r in faithful),
    "max_incompleteness_logit_units_range": [min((r["max_incompleteness"] for r in faithful), default=None),
                                             max((r["max_incompleteness"] for r in faithful), default=None)],
    "max_incompleteness_over_abs_FM_range": [min((r["max_incompleteness"] for r in faithful), default=0) / abs(fm),
                                             max((r["max_incompleteness"] for r in faithful), default=0) / abs(fm)],
}
toy["note"] = "무작위 가중치 모형이라 IOI 회로가 없다. 충실도 틈이 작은 C의 존재와 그 C의 불완전성이 서로 독립일 수 있음을 보이는 전수 계산이다."
OUT["toy"] = toy

with open(os.path.join(HERE, "recompute_results.json"), "w", encoding="utf-8") as f:
    json.dump(OUT, f, ensure_ascii=False, indent=1)
print(json.dumps({"paper": {k: OUT["paper_arithmetic"][k] for k in
                            ["gap_over_FM", "F_C_over_FM", "greedy_incompleteness_over_FM", "fig20_min_pct",
                             "fig20_rows_below_1pct_nominal", "fig20_rows_whose_rounding_interval_includes_below_1pct"]},
                  "pts": OUT.get("official_pts_fig6_points"),
                  "toy_summary": {k: toy[k] for k in ["F_M", "F_M_mean_ablation", "n_proper_circuits",
                                                      "faithful_within_13pct"]}}, ensure_ascii=False, indent=1))
for k, v in toy["senders"].items():
    print(k, {a: round(b, 6) for a, b in v.items()})
