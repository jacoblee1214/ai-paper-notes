"""03_analysis.md의 수치를 한 번에 계산해 theory_results.json에 쓴다. 학습·표본 평균 없음, float64 CPU, 수 초."""
import json
from pathlib import Path

import torch

import minimal_impl as M

torch.set_num_threads(1)
OUT = Path(__file__).with_name("theory_results.json")
res = {}

# ---- 1. 분해 대 전체 3D attention 계산량 (부록 A의 설정, 'attention resolutions'를 특징 맵 한 변 길이로 읽음) ----
def cost_rows(name, F, side0, base, mults, att_sides, heads_dim=None):
    rows = []
    for lvl, m in enumerate(mults):
        side = side0 // (2 ** lvl)
        if side not in att_sides:
            continue
        HW, C = side * side, base * m
        full, fac = M.pairs_full(F, HW), M.pairs_factorized(F, HW)
        rows.append(dict(model=name, frames=F, side=side, HW=HW, channels=C,
                         pairs_full=full, pairs_spatial=M.pairs_spatial(F, HW), pairs_temporal=M.pairs_temporal(F, HW),
                         ratio_pairs=full / fac,
                         flops_full_G=M.attn_flops(full, C) / 1e9, flops_fact_G=M.attn_flops(fac, C) / 1e9,
                         score_matrix_full_MB_fp16_per_head=full * 2 / 2**20,
                         score_matrix_fact_MB_fp16_per_head=fac * 2 / 2**20))
    return rows


res["cost"] = (cost_rows("UCF101 16x64x64 (base 256)", 16, 64, 256, [1, 2, 4, 8], {8, 16, 32})
               + cost_rows("T2V large 9x128x128 (base 128)", 9, 128, 128, [1, 2, 4, 8, 16], {8, 16, 32})
               + cost_rows("T2V large 16x64x64 (base 256)", 16, 64, 256, [1, 2, 4, 8], {8, 16, 32}))
# 합성곱: 1x3x3 대 3x3x3 (같은 채널 수)
res["conv_ratio_333_over_133"] = 3.0
# 영상 + 이미지 공동 학습: 공간 attention 프레임 수 (16 + n_img)/16
res["joint_cost"] = {str(n): dict(spatial_ratio=M.pairs_spatial(16 + n, 1024) / M.pairs_spatial(16, 1024),
                                   temporal_ratio_if_dense=M.pairs_temporal(16 + n, 1024) / M.pairs_temporal(16, 1024),
                                   needed_pairs_fraction=(16 ** 2 + n) / (16 + n) ** 2) for n in (4, 8)}

# ---- 2. 재구성 유도: 연산자 수준 비교 (표본 없음) ----
ts = [0.95, 0.9, 0.7, 0.5, 0.3, 0.1, 0.05, 0.02, 0.01]
rg = []
for scale in (0.3, 1.0, 10.0):
    gv = M.GaussianVideo(da=2, db=3, seed=4, scale=scale)
    rows = []
    for t in ts:
        a, s, S, A, P = gv.parts(t)
        da = gv.da
        Aab = A[:da, da:]
        Paa = P[:da, :da]
        K_ex = (s * s / a) * Aab.T @ torch.linalg.inv(Paa)      # (db x da)
        K_ap = a * Aab.T
        ev = torch.linalg.eigvalsh((s * s / (a * a)) * torch.linalg.inv(Paa))
        rows.append(dict(t=t, snr=float((a / s) ** 2), op_rel_err=float((K_ex - K_ap).norm() / K_ex.norm()),
                         prec_ratio_min=float(ev.min()), prec_ratio_max=float(ev.max()),
                         ls_scalar_wr=float((K_ex * K_ap).sum() / (K_ap * K_ap).sum())))
    rg.append(dict(prior_scale=scale, rows=rows))
res["recon_guidance_operator"] = rg

# 항등식의 잔차 (고정 점 한 개)
gv = M.GaussianVideo(da=2, db=3, seed=4)
g = torch.Generator().manual_seed(1)
z, xa = torch.randn(5, generator=g, dtype=M.DTYPE), torch.randn(2, generator=g, dtype=M.DTYPE)
res["identity_residual_max"] = max(float((gv.exact_conditional_mean_b(z, xa, t)
                                          - gv.xhat(z, t)[2:] - gv.exact_correction(z, xa, t)).abs().max()) for t in ts)
res["eq7_autograd_vs_closed_max"] = max(float((M.eq7_gradient_autograd(gv, z, xa, t, 3.0)
                                               - gv.eq7_correction(z, xa, t, 3.0)).abs().max()) for t in ts)

# 식 8: 평균 풀링 대 정확한 보정의 비 (평평한 사전 극한)
ratios = {}
for name, Dm in {"select": M.selection_matrix([0, 2, 5], 8), "avgpool_1d_k2": M.avg_pool_matrix(4, 2),
                 "avgpool_2d_2x2": torch.kron(M.avg_pool_matrix(3, 2), M.avg_pool_matrix(3, 2))}.items():
    ex, e8, _ = M.eq8_ratio_flat_prior(Dm, 0.4)
    ratios[name] = float((ex @ e8) / (e8 @ e8))
res["eq8_exact_over_printed_flat_prior"] = ratios

# ---- 3. 인쇄된 표의 재계산 (논문 값 그대로) ----
t4 = {0: dict(fvd=(202.28, 205.42), fid_avg=(37.52, 37.40)),
      4: dict(fvd=(68.11, 70.74), fid_avg=(18.62, 18.42)),
      8: dict(fvd=(57.84, 60.72), fid_avg=(15.57, 15.44))}
res["table4_joint"] = dict(
    fvd_ratio_0_over_4=t4[0]["fvd"][0] / t4[4]["fvd"][0], fvd_ratio_0_over_8=t4[0]["fvd"][0] / t4[8]["fvd"][0],
    fvd_ratio_4_over_8=t4[4]["fvd"][0] / t4[8]["fvd"][0],
    fvd_gain_0to4=t4[0]["fvd"][0] - t4[4]["fvd"][0], fvd_gain_4to8=t4[4]["fvd"][0] - t4[8]["fvd"][0],
    fid_avg_gain_0to4=t4[0]["fid_avg"][0] - t4[4]["fid_avg"][0], fid_avg_gain_4to8=t4[4]["fid_avg"][0] - t4[8]["fid_avg"][0],
    train_vs_val_ref_rel_diff={str(k): abs(v["fvd"][0] - v["fvd"][1]) / v["fvd"][0] for k, v in t4.items()})
t5 = {"fs1": {1.0: 41.65, 2.0: 50.19, 5.0: 163.74}, "fs4": {1.0: 56.71, 2.0: 54.28, 5.0: 185.89}}
t5f = {"fs1": {1.0: 12.49, 2.0: 10.53, 5.0: 13.54}, "fs4": {1.0: 11.03, 2.0: 9.39, 5.0: 11.82}}
res["table5_cfg"] = dict(fvd=t5, fid_avg=t5f,
                         fvd_best_w={k: min(v, key=v.get) for k, v in t5.items()},
                         fid_best_w={k: min(v, key=v.get) for k, v in t5f.items()},
                         fvd_w5_over_w1={k: v[5.0] / v[1.0] for k, v in t5.items()})
t6 = {2.0: dict(rg=136.22, rep=451.45, rg_fid=13.77, rep_fid=25.95), 5.0: dict(rg=133.92, rep=456.24, rg_fid=13.59, rep_fid=26.05)}
res["table6_recon_vs_replacement"] = {str(w): dict(fvd_ratio=v["rep"] / v["rg"], fid_ratio=v["rep_fid"] / v["rg_fid"]) for w, v in t6.items()}
res["table6_fvd_gap_by_w_rg_only"] = abs(136.22 - 133.92)
res["table1_ucf101_v2"] = dict(is_ours=57.0, is_real=60.2, is_ratio=57.0 / 60.2, fid_ours=295.0, fid_tgan_v2_64=3431.0,
                               fid_ratio=3431.0 / 295.0, v1=dict(fid=330, is_ours=57.8, is_real=59.4))
res["table3_k600"] = dict(fvd_ours=16.2, fvd_ours_replacement_eval=16.9, best_prior=25.4, prior_name="Transframer (no interval)",
                          rel_improvement=1 - 16.2 / 25.4, rel_improvement_alt_protocol=1 - 16.9 / 25.4,
                          ancestral256=18.6, langevin128_plus_128=16.2, std=0.34)
res["table2_bair"] = dict(ancestral_512=68.19, langevin_256_plus_256=66.92, diff=68.19 - 66.92, best_prior="NUWA 86.9",
                          rel_improvement=1 - 66.92 / 86.9, samples=100 * 256)
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print("wrote", OUT.name)
for r in res["cost"]:
    print(f'{r["model"]:34s} side {r["side"]:3d} C {r["channels"]:5d}  full/fact pairs {r["ratio_pairs"]:.2f}  GFLOPs {r["flops_full_G"]:.1f}/{r["flops_fact_G"]:.2f}')
for blk in rg:
    print("prior scale", blk["prior_scale"], [(r["t"], round(r["op_rel_err"], 4)) for r in blk["rows"]])
print("identity residual", res["identity_residual_max"], "eq7 autograd", res["eq7_autograd_vs_closed_max"])
print(res["eq8_exact_over_printed_flat_prior"])
print(res["table4_joint"])
print(res["table5_cfg"]["fvd_best_w"], res["table5_cfg"]["fid_best_w"], res["table5_cfg"]["fvd_w5_over_w1"])
print(res["table6_recon_vs_replacement"], res["table3_k600"]["rel_improvement"], res["table3_k600"]["rel_improvement_alt_protocol"], res["table2_bair"]["rel_improvement"])
