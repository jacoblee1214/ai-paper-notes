"""MAE 수치 확인: 연산량·파라미터 닫힌 식, 마스킹 비율 곡선, 표 사이 정합, 표본 오차. results.json을 쓴다.

학습 없음. torch는 작은 무작위 모듈의 순전파에만 쓴다(차원 64, 배치 2).
실행: python run_checks.py   (CPU, 수 초)
"""
import json
import math
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

import minimal_impl as M

OUT = Path(__file__).with_name("results.json")
R = {}

# ---------------------------------------------------------------- 1. 원문 설정의 연산량
CFG = {
    "ViT-B/16": dict(L=196, p=16, d=768, depth=12),
    "ViT-L/16": dict(L=196, p=16, d=1024, depth=24),
    "ViT-H/14": dict(L=256, p=14, d=1280, depth=32),
}
DEC = {"dec8x512": dict(dd=512, ddepth=8), "dec1x512": dict(dd=512, ddepth=1)}

flops = {}
for name, c in CFG.items():
    for dn, dc in DEC.items():
        vis = M.mae_macs(mask_ratio=0.75, **c, **dc)
        allt = M.mae_macs(mask_ratio=0.75, enc_all_tokens=True, **c, **dc)
        enc_vis_only = vis["encoder"]
        flops[f"{name}|{dn}"] = dict(
            macs_visible_G=vis["total"] / 1e9,
            macs_with_mask_tokens_G=allt["total"] / 1e9,
            ratio_total=allt["total"] / vis["total"],
            ratio_encoder_only=allt["encoder"] / enc_vis_only,
            decoder_share_of_mae=(vis["decoder"] + vis["dec_embed"] + vis["dec_pred"]) / vis["total"],
            n_enc_tokens_visible=vis["n_enc_tokens"], n_enc_tokens_all=allt["n_enc_tokens"],
        )
R["flops_75"] = flops

# 토큰당 연산량 비교(논문 §4.1 "디코더는 ViT-L의 토큰당 FLOPs의 9%")
tok = {}
for with_attn in (False, True):
    n = 197
    dec = 8 * (M.block_macs(n, 512) if with_attn else n * 12 * 512 ** 2) / n
    enc = 24 * (M.block_macs(n, 1024) if with_attn else n * 12 * 1024 ** 2) / n
    tok["with_attention" if with_attn else "linear_only"] = dec / enc
R["decoder_per_token_vs_vitl"] = tok

# 마스킹 비율 곡선 (ViT-L/16, 디코더 8x512)
curve = []
c = CFG["ViT-L/16"]
base_enc = M.mae_macs(mask_ratio=0.0, **c, **DEC["dec8x512"])
base_tot = base_enc["total"]
for r in [0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9]:
    m = M.mae_macs(mask_ratio=r, **c, **DEC["dec8x512"])
    curve.append(dict(mask_ratio=r, n_enc_tokens=m["n_enc_tokens"],
                      encoder_G=m["encoder"] / 1e9, total_G=m["total"] / 1e9,
                      encoder_speedup_vs_all=base_enc["encoder"] / m["encoder"],
                      total_speedup_vs_all=base_tot / m["total"],
                      linear_token_ratio=197 / m["n_enc_tokens"]))
R["mask_ratio_curve_vitl"] = curve

# 원문 표 2의 벽시계 가속과 FLOPs 비율 대조
paper_t2 = {"ViT-L|dec8": 2.8, "ViT-L|dec1": 3.7, "ViT-H|dec8": 3.5, "ViT-H|dec1": 4.1}
mine = {"ViT-L|dec8": flops["ViT-L/16|dec8x512"]["ratio_total"], "ViT-L|dec1": flops["ViT-L/16|dec1x512"]["ratio_total"],
        "ViT-H|dec8": flops["ViT-H/14|dec8x512"]["ratio_total"], "ViT-H|dec1": flops["ViT-H/14|dec1x512"]["ratio_total"]}
R["table2_vs_flops"] = {k: dict(paper_speedup=paper_t2[k], our_flops_ratio=mine[k], paper_over_ours=paper_t2[k] / mine[k]) for k in paper_t2}
# 훈련 시간 시간표에서 되돌려 읽은 값(원문 표 2의 시간)
hours = {"ViT-L|w/[M]": 42.4, "ViT-L|dec8": 15.4, "ViT-L|dec1": 11.6, "ViT-H|w/[M]": 119.6, "ViT-H|dec8": 34.5, "ViT-H|dec1": 29.3}
R["table2_hours_ratio"] = {"ViT-L|dec8": hours["ViT-L|w/[M]"] / hours["ViT-L|dec8"], "ViT-L|dec1": hours["ViT-L|w/[M]"] / hours["ViT-L|dec1"],
                           "ViT-H|dec8": hours["ViT-H|w/[M]"] / hours["ViT-H|dec8"], "ViT-H|dec1": hours["ViT-H|w/[M]"] / hours["ViT-H|dec1"]}
# 1600에폭 31시간 대 MoCo v3 300에폭 36시간(§4.2): 에폭당 시간
R["epoch_time_hours"] = {"MAE_vitl_1600ep_31h": 31 / 1600, "MoCoV3_vitl_300ep_36h": 36 / 300, "ratio": (36 / 300) / (31 / 1600)}

# ---------------------------------------------------------------- 2. 파라미터 수 (원문 표 12)
R["params_M"] = {
    "ViT-B": M.vit_params_with_head(16, 768, 12) / 1e6,
    "ViT-L": M.vit_params_with_head(16, 1024, 24) / 1e6,
    "ViT-H": M.vit_params_with_head(14, 1280, 32) / 1e6,
    "MAE_total_ViT-L_dec8x512": M.mae_params(16, 1024, 24, 512, 8)["total"] / 1e6,
    "MAE_decoder_ViT-L_dec8x512": M.mae_params(16, 1024, 24, 512, 8)["decoder"] / 1e6,
}
R["params_paper_M"] = {"ViT-B": 86, "ViT-L": 304, "ViT-H": 632}

# ---------------------------------------------------------------- 3. 작은 모듈로 확인한 값
torch.manual_seed(0)
m = M.TinyMAE(img_size=32, patch=4, dim=64, depth=2, heads=4, dec_dim=32, dec_depth=2).eval()
x = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(1))
g = lambda: torch.Generator().manual_seed(5)
lat1, mask, ids_restore, ids_keep = m.forward_encoder(x, 0.75, g())
p = M.patchify(x, 4)
p2 = p.clone()
p2[mask.bool()] = torch.randn_like(p2[mask.bool()])
lat2, _, _, _ = m.forward_encoder(M.unpatchify(p2, 4), 0.75, g())
with FlopCounterMode(display=False) as fc:
    m(x[:1], 0.75, g())
mac = M.mae_macs(L=64, p=4, d=64, depth=2, dd=32, ddepth=2, mask_ratio=0.75)
R["toy"] = dict(
    masked_fraction_per_image=mask.mean(1).tolist(),
    encoder_invariance_max_abs_diff=(lat1 - lat2).abs().max().item(),
    flopcounter_flops=fc.get_total_flops(), formula_flops=2 * mac["total"],
    param_count_module=sum(q.numel() for q in m.parameters()),
    param_count_formula=M.mae_params(4, 64, 2, 32, 2)["total"],
)
# 정규화 목표
t = torch.randn(1000, 48) * 3 + 1
R["norm_target"] = dict(unbiased_var=M.normalize_patches(t).var(-1).mean().item(),
                        population_var=M.normalize_patches(t).var(-1, unbiased=False).mean().item(),
                        expected_population=47 / 48)
# 공식 int 절단 목록
def bad(L, step):
    return [r / 100 for r in range(step, 100, step) if M.len_keep_official(L, r / 100) != math.floor(L * (1 - r / 100) + 1e-9)]
R["len_keep_quirk"] = {str(L): bad(L, 5) for L in (49, 64, 100, 144, 196, 256, 400, 576, 1024)}
R["len_keep_quirk"]["196_step1"] = bad(196, 1)
R["len_keep_quirk"]["256_step1"] = bad(256, 1)

# ---------------------------------------------------------------- 4. 표 사이 정합
R["consistency"] = {
    "table1_baseline_vs_fig5_75": dict(table1=(84.9, 73.5), fig5=(84.9, 73.5)),
    "table1_vs_fig9_0_and_24_blocks": dict(lin_table1=73.5, lin_fig9=73.5, ft_table1=84.9, ft_fig9_24blocks=84.9),
    "fig7_1600ep_vs_table7_unnorm_L": dict(fig7=(85.1, 75.1), table7_ft=85.1),
    "table3_vs_table7_norm": dict(table3=(83.6, 85.9, 86.9), table7=(83.6, 85.9, 86.9)),
    "table12_lin_L_norm_1600ep": 75.8, "fig7_lin_L_unnorm_1600ep": 75.1, "table1d_norm_minus_unnorm_lin_800ep": 73.9 - 73.5,
    "table1d_norm_minus_unnorm_ft_800ep": 85.4 - 84.9, "table7_norm_minus_unnorm_ft_L_1600ep": 85.9 - 85.1,
}

# ---------------------------------------------------------------- 5. 표본 오차 (ImageNet val 50,000장)
N = 50000
def se(p):
    return math.sqrt(p * (1 - p) / N) * 100
SEED_SD = 0.09  # 공식 README 미세조정 시드 4개의 표본 표준편차: ViT-B 0.094, ViT-L 0.079 (사전학습 시드는 고정)
T_SEED = 2 * math.sqrt(2) * SEED_SD
T_SAMPLE_UNPAIRED = 2 * math.sqrt(2) * se(0.85)
def t_paired(d):  # 두 모델이 서로 다르게 맞히는 비율 d일 때 쌍체 차이의 표준오차(근사) x 2
    return 2 * math.sqrt(d / N) * 100

diffs = [  # (이름, 비교 두 값, 지표 p(0-1) 근사)
    ("T1a depth 8 vs 1 (ft)", 84.9, 84.8, 0.85), ("T1a depth 8 vs 12 (ft)", 84.9, 84.4, 0.85),
    ("T1a depth 8 vs 1 (lin)", 73.5, 65.5, 0.7), ("T1b width 512 vs 128 (ft)", 84.9, 84.9, 0.85),
    ("T1b width 512 vs 1024 (ft)", 84.9, 84.3, 0.85),
    ("T1c with [M] vs without (ft)", 84.9, 84.2, 0.85), ("T1c with [M] vs without (lin)", 73.5, 59.6, 0.7),
    ("T1d pixel norm vs unnorm (ft)", 85.4, 84.9, 0.85), ("T1d pixel norm vs unnorm (lin)", 73.9, 73.5, 0.74),
    ("T1d dVAE vs pixel norm (ft)", 85.3, 85.4, 0.85), ("T1d PCA vs pixel unnorm (ft)", 84.6, 84.9, 0.85),
    ("T1e crop fixed vs rand (ft)", 84.7, 84.9, 0.85), ("T1e none vs rand (ft)", 84.0, 84.9, 0.85),
    ("T1e +color jitter vs rand (ft)", 84.3, 84.9, 0.85),
    ("T1f block75 vs random75 (ft)", 82.8, 84.9, 0.85), ("T1f grid vs random (ft)", 84.0, 84.9, 0.85),
    ("T1f block50 vs random75 (ft)", 83.9, 84.9, 0.85),
    ("Fig7 800 vs 1600 epochs (ft)", 84.9, 85.1, 0.85), ("Fig7 800 vs 1600 epochs (lin)", 73.5, 75.1, 0.74),
    ("T3 ViT-B MAE vs BEiT", 83.6, 83.2, 0.83), ("T3 ViT-B MAE vs MoCo v3", 83.6, 83.2, 0.83),
    ("T3 ViT-L MAE vs BEiT", 85.9, 85.2, 0.85), ("T3 ViT-L MAE vs MoCo v3", 85.9, 84.1, 0.85),
    ("T7 ViT-L dVAE vs pixel norm (ft)", 85.7, 85.9, 0.85), ("T7 ViT-H dVAE vs pixel norm (ft)", 86.9, 86.9, 0.87),
    ("T12 ViT-L lin MAE vs MoCo v3", 75.8, 77.6, 0.77),
    ("Fig9 4 blocks MAE vs MoCo v3 (gap 2.6)", 2.6, 0.0, 0.85),
]
rows = []
for name, a, b, pp in diffs:
    d = a - b if not name.startswith("Fig9") else a
    sd = math.sqrt(2) * se(pp)
    rows.append(dict(name=name, delta=round(d, 2), se_diff_unpaired=round(sd, 3), z_unpaired=round(d / sd, 2),
                     beyond_seed_noise=abs(d) > T_SEED, beyond_sampling_unpaired=abs(d) > 2 * sd))
R["stats"] = dict(N=N, se_acc85_pp=se(0.85), se_acc735_pp=se(0.735), seed_sd_pp=SEED_SD, T_seed_pp=T_SEED,
                  T_sample_unpaired_pp=T_SAMPLE_UNPAIRED, T_sample_paired_d05_pp=t_paired(0.05), T_sample_paired_d10_pp=t_paired(0.10),
                  rows=rows)
R["official_readme_seeds"] = dict(vit_b=[83.63, 83.66, 83.52, 83.46], vit_l=[85.95, 85.87, 85.76, 85.88])
for k, v in list(R["official_readme_seeds"].items()):
    mu = sum(v) / len(v)
    R["official_readme_seeds"][k + "_mean_std"] = (mu, math.sqrt(sum((a - mu) ** 2 for a in v) / (len(v) - 1)))

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps({k: R[k] for k in ("table2_vs_flops", "table2_hours_ratio", "params_M", "decoder_per_token_vs_vitl", "toy", "norm_target", "len_keep_quirk")}, indent=1, ensure_ascii=False))
for r in rows:
    print(r["name"], r["delta"], r["z_unpaired"], r["beyond_seed_noise"], r["beyond_sampling_unpaired"])
print({k: round(v, 3) for k, v in R["stats"].items() if k != "rows"})
for k, v in flops.items():
    print(k, {a: round(b, 3) for a, b in v.items()})
for c_ in curve:
    print({a: round(b, 3) for a, b in c_.items()})
