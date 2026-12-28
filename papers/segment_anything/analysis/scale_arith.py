"""SAM ViT-H 인코더 대 마스크 디코더 MAC·파라미터 산술과 SA-1B 규모 집계. 모델 실행 없이 닫힌 식과 논문 수치만 쓴다.

실행: python scale_arith.py  -> scale_arith_results.json
  - MAC은 곱셈 횟수(FLOPs = 2 x MAC). 닫힌 식은 minimal_impl.py의 테스트에서 FlopCounterMode와 정확히 일치함을 확인했다.
  - 파라미터 수는 디코더·프롬프트 인코더를 실제 크기(dim 256)로 만들어 세고(순전파 없음), 인코더는 닫힌 식으로 센다.
"""
import json
from pathlib import Path

import minimal_impl as mi

OUT = Path(__file__).with_name("scale_arith_results.json")
G = 1e9

# 논문 부록 A, 공식 코드 build_sam.py의 ViT-H 설정
H = dict(img=1024, patch=16, dim=1280, depth=32, heads=16, window=14, global_idx=(7, 15, 23, 31), out_dim=256)

res = {}

# ---- 1. 인코더 -------------------------------------------------------------------------------
enc = mi.vit_encoder_macs(H["img"], H["patch"], H["dim"], H["depth"], H["window"], H["global_idx"], H["out_dim"])
enc_params = mi.vit_encoder_params(H["img"], H["patch"], H["dim"], H["depth"], H["heads"], H["window"], H["global_idx"], H["out_dim"])
# 신경 목(1x1, 3x3 합성곱 + LayerNorm)을 뺀 백본 파라미터, 그리고 ViT-B, ViT-L(공식 build_sam.py 설정)
neck_params = H["dim"] * 256 + 2 * 256 + 256 * 256 * 9 + 2 * 256
res["encoder_params_without_neck"] = enc_params - neck_params
res["encoder_params_by_size"] = {}
for name, dim, depth, heads, gidx in [("ViT-B", 768, 12, 12, (2, 5, 8, 11)), ("ViT-L", 1024, 24, 16, (5, 11, 17, 23)), ("ViT-H", 1280, 32, 16, (7, 15, 23, 31))]:
    p = mi.vit_encoder_params(1024, 16, dim, depth, heads, 14, gidx, 256)
    nk = dim * 256 + 2 * 256 + 256 * 256 * 9 + 2 * 256
    res["encoder_params_by_size"][name] = dict(total_with_neck=p, without_neck=p - nk,
                                               gmacs=mi.vit_encoder_macs(1024, 16, dim, depth, 14, gidx, 256)["total"] / G)
res["encoder_macs"] = {k: v for k, v in enc.items()}
res["encoder_gmacs"] = enc["total"] / G
res["encoder_params"] = enc_params
# 창 패딩이 없다고 가정했을 때(64x64 격자에 14x14 창 -> 70x70 패딩)
H_nopad = dict(H, window=16)
res["encoder_gmacs_if_window16"] = mi.vit_encoder_macs(H["img"], H["patch"], H["dim"], H["depth"], 16, H["global_idx"], H["out_dim"])["total"] / G
res["window_padding_overhead_tokens"] = (70 * 70) / (64 * 64) - 1
# 창 패딩(64 -> 70)이 더하는 MAC: 창 블록 28개에서 qkv·proj는 토큰 수에, 어텐션은 창 안 쌍 수에 비례
n_tok, n_pad = 64 * 64, 70 * 70
n_window_blocks = H["depth"] - len(H["global_idx"])
pad_lin = n_window_blocks * (n_pad - n_tok) * 4 * H["dim"] ** 2
pad_att = n_window_blocks * (n_pad - n_tok) * 14 * 14 * 2 * H["dim"]
res["window_padding_extra_gmacs"] = (pad_lin + pad_att) / G
res["window_padding_extra_fraction"] = (pad_lin + pad_att) / enc["total"]
# 모두 전역 어텐션이었다면
res["encoder_gmacs_if_all_global"] = mi.vit_encoder_macs(H["img"], H["patch"], H["dim"], H["depth"], H["window"], tuple(range(32)), H["out_dim"])["total"] / G

# ---- 2. 디코더·프롬프트 인코더 -------------------------------------------------------------
S = 64 * 64
dec_mod = mi.MaskDecoder(256, depth=2, heads=8, mlp_dim=2048, iou_hidden=256)
pe_mod = mi.PromptEncoder(256, (64, 64), (1024, 1024))
res["decoder_params"] = mi.count_params(dec_mod)
res["prompt_encoder_params"] = mi.count_params(pe_mod)
res["total_params"] = enc_params + res["decoder_params"] + res["prompt_encoder_params"]
res["paper_vit_h_params_fig13"] = 636e6

prompts = {"점 1개": 1 + 1, "점 2개": 2 + 1, "점 9개": 9 + 1, "상자": 2, "점 1개와 상자": 1 + 2}  # 프롬프트 토큰 수(점이면 빈 점 포함)
res["decoder_by_prompt"] = {}
for name, n in prompts.items():
    d = mi.decoder_macs(256, S, 5 + n, depth=2, mlp_dim=2048, iou_hidden=256)
    res["decoder_by_prompt"][name] = dict(tokens=5 + n, gmacs=d["total"] / G, ratio_to_encoder=d["total"] / enc["total"],
                                         parts={k: v / G for k, v in d.items() if k != "total"})
d1 = mi.decoder_macs(256, S, 7, depth=2, mlp_dim=2048, iou_hidden=256)["total"]
res["decoder_gmacs_one_point"] = d1 / G
res["decoder_over_encoder_one_point"] = d1 / enc["total"]
res["break_even_prompts_per_encode"] = enc["total"] / d1  # 디코더 합이 인코더 한 번과 같아지는 프롬프트 수
# 프롬프트 수에 따른 디코더 누적 / 인코더 한 번
xs = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
res["curve_prompts"] = xs
res["curve_ratio"] = [x * d1 / enc["total"] for x in xs]

# ---- 3. 자동 마스크 생성(SA-1B 마지막 단계, 부록 B) ----------------------------------------------
crops = 1 + 4 + 16  # 전체 + 2x2 + 4x4
prompts_per_image = 32 * 32 + 4 * 16 * 16 + 16 * 8 * 8
auto_dec = prompts_per_image * d1
auto_enc = crops * enc["total"]
res["auto"] = dict(
    encoder_runs_per_image=crops, prompts_per_image=prompts_per_image,
    candidate_masks_per_image_multimask3=3 * prompts_per_image,
    encoder_gmacs_per_image=auto_enc / G, decoder_gmacs_per_image=auto_dec / G,
    decoder_over_encoder=auto_dec / auto_enc,
    decoder_over_one_encode=auto_dec / enc["total"],
    kept_fraction=(1129e6 / 11e6) / (3 * prompts_per_image),
)

# ---- 4. SA-1B 규모 -------------------------------------------------------------------------------
images, masks = 11e6, 1129e6
other = {"COCO": (0.123e6, 0.9e6), "LVIS v1": (0.120e6, 1.5e6), "ADE20K": (0.028e6, 0.7e6), "Open Images": (1e6, 2.7e6)}
sa = dict(images=images, masks=masks, masks_per_image=masks / images)
sa["vs_others"] = {k: dict(images_ratio=images / v[0], masks_ratio=masks / v[1], per_image_ratio=(masks / images) / (v[1] / v[0])) for k, v in other.items()}
sa["manual_masks_stage1_stage2"] = 4.3e6 + 5.9e6
sa["auto_fraction_from_stage_counts"] = 1 - (4.3e6 + 5.9e6) / masks
sa["paper_auto_fraction"] = 0.991
raw_px = 3300 * 4950
rel_px = 1500 * 2250  # 짧은 변 1500, 종횡비 2:3 가정
enc_px = 1024 * 1024
sa["pixels"] = dict(raw=raw_px, released=rel_px, encoder_input=enc_px, raw_over_encoder_input=raw_px / enc_px,
                    released_over_raw=rel_px / raw_px, encoder_input_pixels_per_image_auto=crops * enc_px,
                    auto_encoder_input_over_raw=crops * enc_px / raw_px)
sa["generation"] = dict(
    encoder_runs=images * crops,
    total_encoder_pmacs=images * auto_enc / 1e15,
    total_decoder_pmacs=images * auto_dec / 1e15,
    total_pflops=2 * images * (auto_enc + auto_dec) / 1e15,
    a100_bf16_peak_hours_lower_bound=2 * images * (auto_enc + auto_dec) / 312e12 / 3600,
    sam2_table_fps_vit_h=21.7,
    a100_hours_at_sam2_table_fps=images * crops / 21.7 / 3600,
)
iters, batch = 90_000, 256
sa["training"] = dict(
    iterations=iters, batch=batch, image_passes=iters * batch, epochs=iters * batch / images,
    encoder_fwd_bwd_pmacs=iters * batch * 3 * enc["total"] / 1e15,
    generation_encoder_pmacs=images * auto_enc / 1e15,
    generation_over_training_encoder=(images * auto_enc) / (iters * batch * 3 * enc["total"]),
)
# 학습 한 영상당 디코더: 마스크 64개 x 반복 11번(논문 부록 A), 토큰은 6-14개 사이
per_img_dec = {}
for t in (6, 10, 14):
    dd = mi.decoder_macs(256, S, t, depth=2, mlp_dim=2048, iou_hidden=256)["total"]
    per_img_dec[t] = dict(decoder_gmacs=64 * 11 * dd / G, over_encoder=64 * 11 * dd / enc["total"])
sa["training_decoder_per_image"] = per_img_dec
res["sa1b"] = sa


# ---- 5. 논문 수치의 불확실성(Wilson 구간) -------------------------------------------------------
from math import sqrt


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]


res["wilson"] = dict(
    sam_beats_ritm_16_of_23=dict(p=16 / 23, ci=wilson(16, 23)),
    quality_94pct_n50000_masks=dict(p=0.94, ci=wilson(47000, 50000)),
    quality_94pct_n500_images_as_clusters=dict(p=0.94, ci=wilson(470, 500)),
    quality_97pct_75iou_n500=dict(p=0.97, ci=wilson(485, 500)),
)

OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))

print(json.dumps(res["encoder_params_by_size"]), res["encoder_params_without_neck"])
print("pad", res["window_padding_extra_gmacs"], res["window_padding_extra_fraction"])
print(f"encoder {res['encoder_gmacs']:.1f} GMACs, params {enc_params/1e6:.1f} M")
print(f"decoder one point {res['decoder_gmacs_one_point']:.3f} GMACs ({res['decoder_over_encoder_one_point']*100:.3f}% of encoder)")
print(f"decoder params {res['decoder_params']/1e6:.2f} M, prompt encoder {res['prompt_encoder_params']/1e3:.1f} K, total {res['total_params']/1e6:.1f} M")
print(f"break-even prompts per encode {res['break_even_prompts_per_encode']:.0f}")
print(f"auto: dec/enc {res['auto']['decoder_over_encoder']*100:.1f}%  kept fraction {res['auto']['kept_fraction']*100:.2f}%")
print(json.dumps(res["wilson"]))
print(json.dumps(sa["vs_others"], indent=1))
print(json.dumps(sa["generation"], indent=1))
print(json.dumps(sa["training"], indent=1))
print(json.dumps(sa["training_decoder_per_image"], indent=1))
print("window16", res["encoder_gmacs_if_window16"], "all global", res["encoder_gmacs_if_all_global"])
print(json.dumps(res["encoder_macs"]))
