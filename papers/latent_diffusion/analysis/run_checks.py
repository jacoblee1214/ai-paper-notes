"""논문 표 재계산과 닫힌 식 산술. 학습, 표본 추출, 모델 추론은 없다. 결과는 run_checks_results.json에 저장한다."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import minimal_impl as M  # noqa: E402

R = {}

# ---------------------------------------------------------------------------
# E1. 표 13 설정의 f별 잠재 크기, 원소 압축률, U-Net 비용(배치 1, 256x256 이미지)
# ---------------------------------------------------------------------------
rows = []
base = None
for f, cfg in M.TABLE13.items():
    h, w, c = M.latent_shape(256, 256, f, cfg["c"])
    spec = M.UNetSpec(c, c, cfg["mc"], cfg["mult"], 2, M.attn_levels(h, cfg["ca_res"]), ctx_dim=512, ctx_len=1,
                      depth=1)
    cost = M.unet_cost(spec, h)
    base = base or cost["macs"]
    rows.append(dict(f=f, latent=[h, w, c], element_ratio=M.element_ratio(256, 256, f, c), tokens_top=h * w,
                     attn_ds=list(spec.attn_ds), unet_gmacs=cost["macs"] / 1e9, unet_params_m=cost["params"] / 1e6,
                     paper_size_m=cfg["size_m"], macs_vs_f1=cost["macs"] / base,
                     params_dev_pct=100 * (cost["params"] / 1e6 - cfg["size_m"]) / cfg["size_m"]))
R["E1_table13_unet"] = rows

# ---------------------------------------------------------------------------
# E2. 오토인코더 복호기와 표집 비용(공식 설정 파일의 오토인코더 4종)
# ---------------------------------------------------------------------------
DEC = {
    4: (M.DecSpec(128, (1, 2, 4), 2, 3), 64),
    8: (M.DecSpec(128, (1, 2, 4, 4), 2, 4), 32),
    16: (M.DecSpec(128, (1, 1, 2, 2, 4), 2, 16, attn_res=(16,)), 16),
    32: (M.DecSpec(128, (1, 1, 2, 2, 4, 4), 2, 64, attn_res=(16, 8)), 8),
}
unet_macs = {r["f"]: r["unet_gmacs"] * 1e9 for r in rows}
e2 = []
for f, (spec, side) in DEC.items():
    d = M.decoder_cost(spec, side)
    e2.append(dict(f=f, decoder_gmacs=d["macs"] / 1e9, decoder_params_m=d["params"] / 1e6,
                   unet_gmacs_table13=unet_macs[f] / 1e9,
                   total_gmacs_nfe50=(50 * unet_macs[f] + d["macs"]) / 1e9,
                   total_gmacs_nfe200=(200 * unet_macs[f] + d["macs"]) / 1e9,
                   decoder_share_nfe50=d["macs"] / (50 * unet_macs[f] + d["macs"]),
                   pixel_space_gmacs_nfe50=50 * unet_macs[1] / 1e9))
R["E2_decoder_and_sampling"] = e2

# ---------------------------------------------------------------------------
# E3. 텍스트-이미지 1.45B 설정(표 15)과 Stable Diffusion v1 형태의 U-Net 파라미터 수
# ---------------------------------------------------------------------------
t2i = M.UNetSpec(4, 4, 320, (1, 2, 4, 4), 2, (1, 2, 4), ctx_dim=1280, ctx_len=77, depth=1)
c77, c0 = M.unet_cost(t2i, 32), M.unet_cost(M.UNetSpec(**{**t2i.__dict__, "ctx_len": 0}), 32)
d_ = 1280
tau_params = 32 * (12 * d_ * d_) + 30522 * d_ + 77 * d_  # 대략치: 32층 x (어텐션 4d^2 + MLP 8d^2) + 토큰·위치 임베딩(바이어스, 정규화 제외)
sd1 = M.UNetSpec(4, 4, 320, (1, 2, 4, 4), 2, (1, 2, 4), ctx_dim=768, ctx_len=77, depth=1)
R["E3_text_to_image"] = dict(
    unet_params_m=c77["params"] / 1e6, unet_gmacs_m77=c77["macs"] / 1e9,
    m_dependent_share_of_macs=(c77["macs"] - c0["macs"]) / c77["macs"],
    tau_transformer_params_m_approx=tau_params / 1e6,
    unet_plus_tau_m_approx=(c77["params"] + tau_params) / 1e6, paper_total_m=1450,
    sd1_shape_unet_params=M.unet_cost(sd1, 64)["params"], sd1_shape_unet_gmacs_64=M.unet_cost(sd1, 64)["macs"] / 1e9,
)

# ---------------------------------------------------------------------------
# E4. 잠재 배율, KL 가중치, SNR
# ---------------------------------------------------------------------------
k = 0.18215
scale = dict(
    implied_std_018215=1 / k, implied_std_013025=1 / 0.13025, implied_std_022765929=1 / 0.22765929,
    latent_elems_f8_c4=32 * 32 * 4,
)
# KL 항의 하한: Var(z) = s^2 = 분산(평균) + E[σ^2], 평균 0 가정. 표본당 원소 KL = 0.5 (E mu^2 + E σ^2 - 1 - E ln σ^2)
s2 = (1 / k) ** 2
kl_lb_per_elem = 0.5 * (s2 - 1 - math.log(s2))  # Jensen: E ln σ^2 <= ln E σ^2, 최솟값은 분산 전부가 사후 잡음일 때
n_elem = 32 * 32 * 4
scale["kl_lower_bound_nats_per_elem"] = kl_lb_per_elem
scale["kl_lower_bound_nats_per_image"] = kl_lb_per_elem * n_elem
scale["kl_weighted_1e-6_lower_bound"] = 1e-6 * kl_lb_per_elem * n_elem
scale["rec_l1_sum_if_mean_abs_err_0p01"] = 0.01 * 256 * 256 * 3  # 재구성 손실은 원소 합(손실 코드가 배치로만 나눔)
scale["std_estimate_rel_sd_first_batch_4x4x32x32_if_iid_gaussian"] = M.std_estimate_rel_sd(4 * 4 * 32 * 32)
scale["std_estimate_rel_sd_batch1_4x32x32_if_iid_gaussian"] = M.std_estimate_rel_sd(4 * 32 * 32)
R["E4_scale_factor"] = scale

sched = {}
for name, (a, b) in {"sd_v1_txt2img": (0.00085, 0.012), "imagenet_cin": (0.0015, 0.0195),
                     "lsun_churches_kl8": (0.0015, 0.0155)}.items():
    ab = M.alphas_cumprod(M.linear_betas(1000, a, b))
    out = dict(abar_T=float(ab[-1]), snr_T_s1=float(M.snr_eff(ab[-1:], 1.0)[0]))
    for s in (1.0, 1 / k):
        snr = M.snr_eff(ab, s)
        t_unit = int(np.argmax(snr < 1.0))  # 처음으로 SNR < 1이 되는 t(0 기준 인덱스)
        out[f"s={s:.3f}"] = dict(snr_T=float(snr[-1]), t_snr_below_1=t_unit,
                                 mean_eps_mmse_over_t=float(M.eps_mmse(ab, s).mean()),
                                 eps_mmse_at_T=float(M.eps_mmse(ab[-1], s)))
    sched[name] = out
R["E4_snr"] = sched

# ---------------------------------------------------------------------------
# E5. 표 재계산
# ---------------------------------------------------------------------------
e5 = {}
# 표 8: 원소 압축률 3 f^2 / c
e5["table8_kl_element_ratio"] = [dict(f=f, c=c, ratio=3 * f * f / c, rfid=r, psnr=p) for f, c, r, p in M.TABLE8_KL]
e5["table8_vq_element_ratio"] = [dict(f=f, Z=z, c=c, ratio=3 * f * f / c, rfid=r, psnr=p) for f, z, c, r, p in M.TABLE8_VQ]
e5["table13_element_ratio"] = {f: 3 * f * f / cfg["c"] for f, cfg in M.TABLE13.items()}
# 표 6(인페인팅 효율)
t6 = {"LDM-1": (0.11, 0.26, 0.07, 20.66, 24.74), "LDM-4 KL attn": (0.32, 0.97, 0.34, 7.66, 15.21),
      "LDM-4 VQ attn": (0.33, 0.97, 0.34, 7.04, 14.99), "LDM-4 VQ noattn": (0.35, 0.99, 0.36, 6.66, 15.95)}
b = t6["LDM-1"]
e5["table6_ratios_vs_ldm1"] = {k_: dict(train_tput=v[0] / b[0], sample256=v[1] / b[1], sample512=v[2] / b[2],
                                        hours_per_epoch=b[3] / v[3], fid_improvement=b[4] / v[4])
                               for k_, v in t6.items() if k_ != "LDM-1"}
# 표 3, 18: ImageNet
e5["table3_18"] = dict(
    fid_ldm4g_vs_admg=(3.60, 4.59, 1 - 3.60 / 4.59), params_ldm4_vs_admg=(400, 608, 1 - 400 / 608),
    compute_v100days_ldm4g_vs_admg=(271, 962, 962 / 271), throughput_ldm4g_vs_admg=(0.4, 0.07, 0.4 / 0.07),
    ldm4_params_in_tables=dict(table3_18=400, table15=395, table13=391),
    table18_bedrooms_generator_vs_overall=(60, 55),
)
# 표 2: MS-COCO 텍스트-이미지
e5["table2"] = dict(ldm_g=12.63, glide=12.24, make_a_scene=11.84,
                    rel_worse_than_glide=12.63 / 12.24 - 1, rel_worse_than_mas=12.63 / 11.84 - 1,
                    params_ratio_glide=6000 / 1450, params_ratio_mas=4000 / 1450)
# 표 1: FFHQ에서 LDM-4 대 GAN
e5["table1_ffhq"] = dict(ldm4=4.98, stylegan=4.16, projectedgan=3.08)
# 표 13: 학습 설정이 f마다 다르다
e5["table13_training_confound"] = dict(batch={1: 7, 2: 9, 4: 40, 8: 64, 16: 112, 32: 112},
                                       lr={1: 4.9e-5, 2: 6.3e-5, 4: 8e-5, 8: 6.4e-5, 16: 4.5e-5, 32: 4.5e-5},
                                       mc={1: 192, 2: 192, 4: 192, 8: 256, 16: 256, 32: 256})
R["E5_tables"] = e5

out = HERE / "run_checks_results.json"
out.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"saved {out.name}")
for r in R["E1_table13_unet"]:
    print(f"f={r['f']:>2} latent={r['latent']} ratio={r['element_ratio']:.0f}x GMACs={r['unet_gmacs']:.1f} "
          f"x{r['macs_vs_f1']:.3f} params={r['unet_params_m']:.0f}M (paper {r['paper_size_m']}M, {r['params_dev_pct']:+.1f}%)")
