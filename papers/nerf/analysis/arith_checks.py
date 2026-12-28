"""NeRF 논문의 산술 주장 재계산: 파라미터·저장량·광선당 계산량·학습 계산량, 표 1·2의 차이, 위치 부호화의 나이퀴스트 산술.
표준 라이브러리와 minimal_impl 만 쓴다(학습·추론 없음). 결과는 arith_results.json."""
import json
from pathlib import Path

import torch

from minimal_impl import NeRFMLP, count_params

out = {}

# ---- 1. 파라미터 수와 저장량
variants = {
    "official_63in_skip": NeRFMLP(include_input=True),
    "no_include_input_skip": NeRFMLP(include_input=False),
}
out["params_one_net"] = {k: count_params(v) for k, v in variants.items()}
p = out["params_one_net"]["official_63in_skip"]
out["params_coarse_plus_fine"] = 2 * p
out["storage_MB_float32_two_nets"] = 2 * p * 4 / 1e6
out["storage_MiB_float32_two_nets"] = 2 * p * 4 / 2 ** 20
out["paper_claim_MB"] = 5
out["compression_vs_llff_15GB"] = 15e9 / 5e6  # 논문 6.3절 "3000x"
out["mipnerf_table2_nerf_params_K"] = 1191  # mip-NeRF 표 2의 NeRF 파라미터(K)
out["ours_vs_mipnerf_K"] = 2 * p / 1e3

# ---- 2. 광선당 MAC(곱셈-덧셈): 표본 한 점의 순전파 MAC ≈ 가중치 수(편향 제외)
def macs_per_point(m):
    return sum(l.weight.numel() for l in m.modules() if isinstance(l, torch.nn.Linear))

mac_pt = macs_per_point(variants["official_63in_skip"])
out["MAC_per_point"] = mac_pt
Nc, Nf = 64, 128
evals_per_ray = Nc + (Nc + Nf)  # 거친 망 64 + 정밀 망 192
out["net_evals_per_ray"] = evals_per_ray
out["MAC_per_ray"] = mac_pt * evals_per_ray
for name, (H, W) in {"800x800": (800, 800), "1008x756": (1008, 756)}.items():
    out[f"MAC_per_image_{name}_TMAC"] = mac_pt * evals_per_ray * H * W / 1e12
    out[f"net_evals_per_image_{name}_M"] = evals_per_ray * H * W / 1e6
# 학습: 광선 4096, 순전파 + 역전파(순전파의 약 3배)
for iters in (100_000, 200_000, 300_000, 500_000):
    macs = 4096 * evals_per_ray * mac_pt * 3 * iters
    out[f"train_total_MAC_{iters}"] = macs
    # V100 fp32 정점 15.7 TFLOPS = 7.85 TMAC/s
    out[f"train_hours_at_peak_V100_{iters}"] = macs / 7.85e12 / 3600
    out[f"train_hours_at_30pct_V100_{iters}"] = macs / (0.3 * 7.85e12) / 3600
out["train_rays_seen_200k"] = 4096 * 200_000
out["pixels_in_100_views_800sq"] = 100 * 800 * 800
out["epochs_of_rays_200k_iters_100views"] = 4096 * 200_000 / (100 * 800 * 800)

# ---- 3. 표 1, 2 재계산 (논문 표 값 그대로 입력)
T1 = {  # (PSNR, SSIM, LPIPS) 순서로 세 데이터셋
    "SRN": [(33.20, .963, .073), (22.26, .846, .170), (22.84, .668, .378)],
    "NV": [(29.62, .929, .099), (26.05, .893, .160), None],
    "LLFF": [(34.38, .985, .048), (24.88, .911, .114), (24.13, .798, .212)],
    "NeRF": [(40.15, .991, .023), (31.01, .947, .081), (26.50, .811, .250)],
}
names = ["diffuse360", "realistic360", "forward"]
wins = {}
margins = {}
for di, dn in enumerate(names):
    for mi, mn in enumerate(["PSNR", "SSIM", "LPIPS"]):
        ours = T1["NeRF"][di][mi]
        others = {k: v[di][mi] for k, v in T1.items() if k != "NeRF" and v[di] is not None}
        best = (min if mn == "LPIPS" else max)(others.values())
        better = ours < best if mn == "LPIPS" else ours > best
        wins[f"{dn}_{mn}"] = bool(better)
        margins[f"{dn}_{mn}"] = round(ours - best, 4)
out["table1_nerf_wins"] = wins
out["table1_margin_vs_best_baseline"] = margins
out["table1_nine_metrics_won"] = sum(wins.values())

T2 = {1: (26.67, .906, .136), 2: (28.77, .924, .108), 3: (27.66, .925, .117), 4: (30.06, .938, .109),
      5: (27.78, .925, .107), 6: (29.79, .940, .096), 7: (30.59, .944, .088), 8: (30.81, .946, .096), 9: (31.01, .947, .081)}
full = T2[9]
out["table2_drop_from_full_PSNR"] = {
    "no_PE": round(full[0] - T2[2][0], 2), "no_VD": round(full[0] - T2[3][0], 2), "no_H": round(full[0] - T2[4][0], 2),
    "25_images": round(full[0] - T2[5][0], 2), "50_images": round(full[0] - T2[6][0], 2),
    "L5": round(full[0] - T2[7][0], 2), "L15": round(full[0] - T2[8][0], 2), "none_of_three": round(full[0] - T2[1][0], 2)}
out["table2_sum_of_three_single_drops_PSNR"] = round(sum(full[0] - T2[i][0] for i in (2, 3, 4)), 2)
out["table2_drop_all_three_PSNR"] = round(full[0] - T2[1][0], 2)
out["table2_row9_equals_table1_realistic"] = T2[9] == T1["NeRF"][1]
# 25장 NeRF가 100장을 받은 베이스라인을 모든 지표에서 이기는가(6.4절 서술)
r5 = T2[5]
out["table2_25img_beats_baselines_100img"] = {
    k: bool(r5[0] > v[1][0] and r5[1] > v[1][1] and r5[2] < v[1][2]) for k, v in T1.items() if k != "NeRF"}
out["table2_L_psnr_gain_5_to_10_vs_10_to_15"] = (round(T2[9][0] - T2[7][0], 2), round(T2[8][0] - T2[9][0], 2))
out["table2_L15_lpips_worse_than_L10"] = T2[8][2] > T2[9][2]
# 평가 규모: 합성 8장면 x 200 시점 x 800^2
out["realistic_test_pixels"] = 8 * 200 * 800 * 800
out["llff_test_images_estimate_1_8_holdout_of_20_62"] = (20 // 8, 62 // 8)

# ---- 4. 위치 부호화의 나이퀴스트 산술
# 입력 좌표 [-1,1] (길이 2). γ 의 최고 주파수 항 sin(2^{L-1} π p) 의 주기 = 2/2^{L-1}.
for L in (5, 10, 15):
    period = 2.0 / 2 ** (L - 1)
    out[f"PE_L{L}_top_period_units"] = period
    out[f"PE_L{L}_top_period_px_if_scene_spans_800px"] = period / 2.0 * 800  # 장면 폭 2단위가 800픽셀
    out[f"PE_L{L}_cycles_across_scene"] = 2 ** (L - 1)
out["PE_dims_x_L10"] = 3 * 2 * 10
out["PE_dims_d_L4"] = 3 * 2 * 4
out["PE_dims_official_with_input"] = (3 * (2 * 10 + 1), 3 * (2 * 4 + 1))

Path("arith_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for k, v in out.items():
    print(k, v)
