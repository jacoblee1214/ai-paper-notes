"""WAFT 검산: 논문 표 재계산(E1–E5), 해상도별 메모리·계산 산술(E6), 포착 범위 토이(E7). 결과는 run_checks_results.json.

학습 없음. 표 수치는 논문 PDF(arXiv:2506.21526v3)의 표 1–6에서 옮겼다.
실행: OMP_NUM_THREADS=1 python3 run_checks.py   (수 초, 메모리 수백 MB 이하)
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import minimal_impl as M  # noqa: E402

out = {}

# ------------------------------------------------------------ E1: 표 6(Sintel 시퀀스별) 평균 재계산
# 형식 "final (clean)". 열 순서: WAFT-Twins-a2, DPFlow, Flowformer++, FlowDiffuser, DDVM, SAMFlow
methods = ["WAFT-Twins-a2", "DPFlow", "Flowformer++", "FlowDiffuser", "DDVM", "SAMFlow"]
seqs = {
    "Perturbed Market 3": [(0.893, 0.460), (0.892, 0.423), (0.958, 0.511), (0.897, 0.490), (0.787, 0.372), (0.932, 0.493)],
    "Perturbed Shaman 1": [(0.174, 0.163), (0.213, 0.201), (0.251, 0.236), (0.267, 0.255), (0.219, 0.196), (0.241, 0.219)],
    "Ambush 1": [(20.561, 2.526), (8.366, 2.970), (6.610, 2.605), (7.224, 2.583), (29.33, 14.07), (10.586, 2.733)],
    "Ambush 3": [(3.173, 2.048), (3.019, 1.729), (2.939, 1.816), (3.148, 1.828), (2.855, 3.016), (3.411, 1.779)],
    "Bamboo 3": [(0.460, 0.423), (0.486, 0.438), (0.546, 0.513), (0.594, 0.508), (0.415, 0.380), (0.522, 0.473)],
    "Cave 3": [(2.199, 1.567), (2.341, 1.631), (2.344, 1.477), (2.464, 1.433), (2.042, 1.658), (2.475, 1.445)],
    "Market 1": [(0.851, 0.384), (0.890, 0.491), (1.073, 0.550), (1.238, 0.517), (0.719, 0.467), (1.060, 0.491)],
    "Market 4": [(7.513, 3.933), (7.939, 3.834), (8.086, 4.450), (8.024, 4.027), (5.517, 3.971), (6.636, 3.680)],
    "Mountain 2": [(0.366, 0.087), (0.177, 0.078), (0.288, 0.118), (0.409, 0.101), (0.176, 0.095), (0.500, 0.217)],
    "Temple 1": [(0.511, 0.297), (0.511, 0.302), (0.657, 0.359), (0.789, 0.340), (0.452, 0.284), (0.853, 0.340)],
    "Tiger": [(0.463, 0.333), (0.571, 0.411), (0.595, 0.430), (0.636, 0.391), (0.413, 0.344), (0.573, 0.392)],
    "Wall": [(1.708, 0.979), (2.011, 1.231), (1.727, 0.793), (1.692, 0.734), (1.639, 3.210), (2.105, 0.780)],
}
reported_avg = [(2.393, 1.015), (1.975, 1.046), (1.943, 1.073), (2.026, 1.016), (2.475, 1.754), (0.995, 2.080)]
reported_wo = [(1.639, 0.952), (1.710, 0.966), (1.750, 1.010), (1.810, 0.951), (1.360, 1.242), (1.727, 0.923)]
table2_sintel = {  # 표 2의 (Clean, Final)
    "WAFT-Twins-a2": (1.02, 2.39), "DPFlow": (1.04, 1.97), "Flowformer++": (1.07, 1.94),
    "FlowDiffuser": (1.02, 2.03), "DDVM": (1.75, 2.48), "SAMFlow": (1.00, 2.08)}
e1 = {}
for i, m in enumerate(methods):
    fin = [v[i][0] for v in seqs.values()]
    cln = [v[i][1] for v in seqs.values()]
    fin_wo = [v[i][0] for k, v in seqs.items() if k != "Ambush 1"]
    cln_wo = [v[i][1] for k, v in seqs.items() if k != "Ambush 1"]
    e1[m] = {
        "unweighted_mean_final_clean": [round(sum(fin) / 12, 3), round(sum(cln) / 12, 3)],
        "reported_avg_final_clean": list(reported_avg[i]),
        "unweighted_mean_wo_ambush1_final_clean": [round(sum(fin_wo) / 11, 3), round(sum(cln_wo) / 11, 3)],
        "reported_wo_ambush1_final_clean": list(reported_wo[i]),
        "table2_clean_final": list(table2_sintel[m]),
        "ambush1_share_of_unweighted_final_sum": round(seqs["Ambush 1"][i][0] / sum(fin), 3),
        "wins_final_over_12_seq_vs_others": sum(
            1 for v in seqs.values() if v[i][0] == min(x[0] for x in v)),
    }
e1["_wo_ambush1_final_ranking"] = sorted(((reported_wo[i][0], m) for i, m in enumerate(methods)))
out["E1_table6"] = e1

# ------------------------------------------------------------ E2: 서술 속 감소율 주장 재계산
flownet2 = {"sintel_clean": 4.16, "sintel_final": 5.74, "kitti_fl": 10.41, "spring_epe": 1.040, "spring_fl": 2.823, "spring_1px": 6.710}
spynet = {"sintel_clean": 6.64, "sintel_final": 8.36, "kitti_fl": 35.07, "spring_epe": 4.162, "spring_fl": 12.866, "spring_1px": 29.963}
waft_t2 = {"WAFT-DAv2-a1": (1.09, 2.34, 3.42), "WAFT-Twins-a2": (1.02, 2.39, 3.53), "WAFT-DAv2-a2": (0.95, 2.33, 3.31), "WAFT-DINOv3-a2": (0.94, 2.02, 3.56)}
waft_spring = {  # 1px, EPE, Fl
    "DAv2-a1-540p": (3.418, 0.340, 1.280), "DAv2-a1-1080p": (3.347, 0.337, 1.222), "Twins-a2": (3.268, 0.331, 1.282),
    "DAv2-a2": (3.298, 0.304, 1.197), "DINOv3-a2": (3.182, 0.325, 1.246)}


def red(base, x):
    return round(100 * (1 - x / base), 1)


e2 = {"claim": "5.3절: 워핑 기반 기존 방법 대비 EPE 감소 Sintel 64% 이상, Spring 70% 이상, Fl 감소 KITTI 68% 이상, Spring 57% 이상, Spring 1px 52%"}
e2["sintel_clean_vs_flownet2"] = {k: red(flownet2["sintel_clean"], v[0]) for k, v in waft_t2.items()}
e2["sintel_final_vs_flownet2"] = {k: red(flownet2["sintel_final"], v[1]) for k, v in waft_t2.items()}
e2["kitti_fl_vs_flownet2"] = {k: red(flownet2["kitti_fl"], v[2]) for k, v in waft_t2.items()}
e2["spring_epe_vs_flownet2"] = {k: red(flownet2["spring_epe"], v[1]) for k, v in waft_spring.items()}
e2["spring_fl_vs_flownet2"] = {k: red(flownet2["spring_fl"], v[2]) for k, v in waft_spring.items()}
e2["spring_1px_vs_flownet2"] = {k: red(flownet2["spring_1px"], v[0]) for k, v in waft_spring.items()}
out["E2_reduction_claims"] = e2

# 표 4 영점(zero-shot) 서술: "FlowNet2 대비 31% 이상", "KITTI 오류 11% 감소"
t4_flownet2 = {"sintel_clean": 2.02, "sintel_final": 3.14, "kitti_epe": 10.1, "kitti_fl": 30.4}
t4_waft = {"DAv2-a1": (1.00, 2.15, 3.10, 10.3), "Twins-a2": (1.02, 2.46, 2.98, 9.9), "DAv2-a2": (1.01, 2.49, 3.28, 10.9), "DINOv3-a2": (1.28, 2.56, 3.49, 12.9)}
e3 = {"vs_flownet2_reduction_pct": {k: [red(t4_flownet2[n], x) for n, x in zip(t4_flownet2, v)] for k, v in t4_waft.items()},
      "columns": list(t4_flownet2),
      "kitti_epe_3.37_to_2.98_pct": red(3.37, 2.98), "kitti_fl_11.1_to_9.9_pct": red(11.1, 9.9)}
# 표 4에서 각 열의 최고(최소)와 WAFT 변형 순위
t4_best_other = {"sintel_clean": ("FlowDiffuser", 0.86), "sintel_final": ("SAMFlow", 2.11), "kitti_epe": ("DPFlow", 3.37), "kitti_fl": ("DPFlow", 11.1)}
e3["best_non_waft_per_column"] = t4_best_other
e3["waft_variants_beating_best_non_waft"] = {
    k: [bool(x < t4_best_other[n][1]) for n, x in zip(t4_flownet2, v)] for k, v in t4_waft.items()}
out["E3_table4_zero_shot"] = e3

# ------------------------------------------------------------ E4: 표 2 속도·정확도, 서술 "1.3–4.1배 빠름"
t2 = {  # (clean, final, kitti_all, kitti_nonocc, MACs G, latency ms)
    "RAFT": (1.61, 2.86, 5.10, 3.07, 938, 141), "FlowFormer": (1.20, 2.12, 4.68, 2.69, 1715, 336),
    "CCMR+": (1.07, 2.10, 3.86, 2.07, 12653, 999), "Flowformer++": (1.07, 1.94, 4.52, None, 1713, 374),
    "SEA-RAFT(L)": (1.31, 2.60, 4.30, None, 655, 108), "FlowDiffuser": (1.02, 2.03, 4.17, 2.82, 2466, 599),
    "SAMFlow": (1.00, 2.08, 4.49, None, 9717, 1757), "DPFlow": (1.04, 1.97, 3.56, 2.12, 414, 131),
    "DDVM": (1.75, 2.48, 3.26, 2.24, None, None), "CroCoFlow": (1.09, 2.44, 3.64, 2.40, 57343, 6422),
    "WAFT-DAv2-a1": (1.09, 2.34, 3.42, 2.04, 853, 240), "WAFT-Twins-a2": (1.02, 2.39, 3.53, 2.12, 1020, 290),
    "WAFT-DAv2-a2": (0.95, 2.33, 3.31, 2.03, 807, 240), "WAFT-DINOv3-a2": (0.94, 2.02, 3.56, 2.13, 732, 212)}
e4 = {}
for wname in ("WAFT-Twins-a2", "WAFT-DAv2-a2", "WAFT-DINOv3-a2"):
    w = t2[wname]
    e4[wname] = {
        "latency_ratio_vs": {k: round(v[5] / w[5], 2) for k, v in t2.items() if v[5] and not k.startswith("WAFT")},
        "macs_ratio_vs": {k: round(v[4] / w[4], 2) for k, v in t2.items() if v[4] and not k.startswith("WAFT")},
    }
e4["faster_than_waft_dav2_a2"] = [k for k, v in t2.items() if v[5] and v[5] < 240 and not k.startswith("WAFT")]
e4["fewer_macs_than_waft_dav2_a2"] = [k for k, v in t2.items() if v[4] and v[4] < 807 and not k.startswith("WAFT")]
# 열별 순위(표 2에 실린 방법 14개 안)
cols = ["sintel_clean", "sintel_final", "kitti_all", "kitti_nonocc"]
rank = {}
for ci, c in enumerate(cols):
    vals = sorted((v[ci], k) for k, v in t2.items() if v[ci] is not None)
    rank[c] = [(k, v) for v, k in vals[:4]]
e4["top4_in_this_subset_per_column"] = rank
e4["note"] = "표 2 전체 25행 중 14행만 옮김(FlowFormer++, DPFlow, DDVM, CCMR+, SEA-RAFT, SAMFlow 등 경쟁 방법 포함). 순위는 이 부분집합 기준"
out["E4_table2_speed_accuracy"] = e4

# ------------------------------------------------------------ E5: 표 1, 표 5 재계산
t1 = {"SEA-RAFT": (14.1, 25.8, None), "Flowformer": (26.1, None, None), "CCMR+": (36.0, None, None), "WAFT-Twins-a2": (7.0, 7.6, 9.2)}
e5 = {
    "table1_memory_ratio_vs_waft_1_8": {k: round(v[0] / 7.0, 2) for k, v in t1.items()},
    "table1_waft_growth_1_8_to_1_2": round(9.2 / 7.0, 3),
    "table1_waft_gib_per_extra_pixel_ratio": "해상도 1/8→1/2에서 화소 16배, 메모리 1.31배",
    "table1_searaft_growth_1_8_to_1_4": round(25.8 / 14.1, 3),
    "text_cv_vs_warp_gib": [21.2, 9.5, round(21.2 / 9.5, 2), round(21.2 - 9.5, 1)],
    "table1_searaft_gap_1_4_minus_1_8": round(25.8 - 14.1, 1),
}
t5 = {  # 행: (Sintel clean, final, Spring EPE, 1px, MACs G)
    "WAFT-DAv2-a1 (기준, 1/2 워핑)": (1.18, 2.33, 0.27, 1.43, 858),
    "1/8 워핑": (1.15, 2.31, 0.32, 1.82, 859), "1/8 상관(r=4)": (1.10, 2.45, 0.33, 1.74, 883),
    "이미지 공간 워핑": (1.28, 2.50, 0.27, 1.37, 1902), "워핑 없이 정제": (2.04, 3.42, 0.58, 9.44, 858),
    "문맥 인코더 추가": (1.22, 2.32, 0.29, 1.70, 1005)}
base = t5["WAFT-DAv2-a1 (기준, 1/2 워핑)"]
e5["table5_relative_to_base_pct"] = {k: [round(100 * (v[i] / base[i] - 1), 1) for i in range(5)] for k, v in t5.items()}
e5["table5_columns"] = ["Sintel clean", "Sintel final", "Spring EPE", "Spring 1px", "MACs"]
e5["table5_hi_res_vs_low_res_warp_pct"] = [round(100 * (base[i] / t5["1/8 워핑"][i] - 1), 1) for i in range(5)]
e5["table5_warp_vs_corr_at_1_8_pct"] = [round(100 * (t5["1/8 워핑"][i] / t5["1/8 상관(r=4)"][i] - 1), 1) for i in range(5)]
out["E5_tables_1_5"] = e5

# ------------------------------------------------------------ E6: 해상도별 메모리·계산 산술
gib = 2 ** 30
e6 = {"input": "544x960 (540p를 32의 배수로 올림), fp32, 상관 4레벨, r=4, WAFT d=64 (ViT-S의 features), RAFT d=256"}
rows = []
for stride in (8, 4, 2):
    waft = M.resolution_stats(544, 960, stride, 64)
    raft = M.resolution_stats(544, 960, stride, 256)
    rows.append({
        "stride": stride, "pixels": waft["n_pixels"],
        "full_volume_gib": round(waft["full_bytes"] / gib, 3),
        "full_volume_with_pyramid_gib": round(waft["full_pyramid_bytes"] / gib, 3),
        "full_volume_gmacs_d256": round(raft["full_macs"] / 1e9, 1),
        "unfold_gib_per_level_iter_d256": round(raft["unfold_bytes"] / gib, 3),
        "unfold_gib_5iter_4level_pyr_d256": round(raft["unfold_bytes"] * 5 * M.pyramid_factor(4) / gib, 2),
        "lookup_channels": raft["lookup_channels"],
        "lookup_out_mib_per_iter": round(waft["lookup_out_bytes"] / 2 ** 20, 2),
        "lookup_gmacs_per_iter_d256": round(raft["lookup_macs"] / 1e9, 3),
        "warp_channels": waft["warp_channels"],
        "warp_out_mib_per_iter": round(waft["warp_out_bytes"] / 2 ** 20, 2),
        "warp_gmacs_per_iter_d64": round(waft["warp_macs"] / 1e9, 4),
    })
e6["rows"] = rows
e6["partial_channels_r4"] = M.partial_channels(4)
e6["paper_notation_r_squared"] = 4 ** 2
e6["vit_tokens_patch8_on_half_res"] = M.vit_tokens(544, 960, 2, 8)
e6["vit_tokens_patch2_on_half_res"] = M.vit_tokens(544, 960, 2, 2)
e6["table5_cv_gap_gib_vs_full_volume_1_8_with_pyramid_gib"] = [11.7, rows[0]["full_volume_with_pyramid_gib"]]
# 갱신 모듈(ViT-S: 12층, 6헤드, 임베딩 384)의 전역 어텐션: 토큰 쌍 수와 MAC (반복 1회)
n_tok = M.vit_tokens(544, 960, 2, 8)[0]
layers, heads, emb = 12, 6, 384
e6["update_module_attention"] = {
    "tokens": n_tok, "pairs_per_head_layer": n_tok * n_tok,
    "score_entries_per_iter": n_tok * n_tok * heads * layers,
    "score_gib_fp32_if_materialized_per_iter": round(n_tok * n_tok * heads * layers * 4 / gib, 3),
    "qk_plus_av_gmacs_per_iter": round(2 * n_tok * n_tok * emb * layers / 1e9, 1),
    "pairs_ratio_vs_stride8_full_volume": round(n_tok * n_tok / rows[0]["pixels"] ** 2, 4),
}
out["E6_memory_compute_arithmetic"] = e6

# ------------------------------------------------------------ E7: 포착 범위 토이
import torch.nn.functional as F  # noqa: E402

e7 = {"setup": "채널 8, 48x48, 고정 시드 0, 가우스 흐림 sigma, 상수 변위 D=(D,0). 워핑: 5회 Gauss-Newton(창 9). 상관: 흐름 0에서 반지름 r 부분 볼륨 argmax. 지표는 안쪽 화소의 중앙 오차(워핑)와 정확히 맞춘 비율(상관)"}
grid = []
for sigma in (0.0, 1.5, 3.0):
    for D in (1, 2, 3, 4, 5, 6, 8):
        f1, f2 = M.shifted_pair(0, 8, 48, sigma, D, 0)
        ok = M.interior_mask(48, D, 0, 8)
        flow = M.iterate_warp_flow(f1, f2, iters=5)
        err = (flow[0] - torch.tensor([float(D), 0.0]).view(2, 1, 1)).norm(dim=0)[ok]
        row = {"sigma": sigma, "D": D, "warp_median_err_px": round(err.median().item(), 3),
               "warp_frac_err_lt_0.1": round((err < 0.1).float().mean().item(), 3)}
        for r in (4, 8):
            am = M.cost_volume_argmax_flow(f1, f2, r)
            ex = ((am[0] - torch.tensor([float(D), 0.0]).view(2, 1, 1)).abs().sum(0) == 0)[ok].float().mean().item()
            row[f"corr_r{r}_exact_frac"] = round(ex, 3)
        grid.append(row)
e7["grid"] = grid
out["E7_capture_range_toy"] = e7

with open(os.path.join(HERE, "run_checks_results.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print(json.dumps({k: (v if k in ("E6_memory_compute_arithmetic",) else "ok") for k, v in out.items()}, ensure_ascii=False, indent=1)[:3000])
