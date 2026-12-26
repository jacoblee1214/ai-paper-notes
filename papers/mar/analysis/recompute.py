"""논문 표 재계산과 산술 검산(학습·모델 실행 없음). 결과: recompute_results.json. 실행: python recompute.py (1초 미만)"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

import minimal_impl as M

R = {}
ln = math.log

# ---- 표 1 (FID w/o CFG, w/ CFG; 같은 AR/MAR-L, 400 epoch)
T1 = {  # variant: (CE_noCFG, Diff_noCFG, CE_CFG, Diff_CFG)
    "AR raster causal": (19.58, 19.23, 4.92, 4.69),
    "MAR rand causal 1": (16.22, 13.07, 4.36, 4.07),
    "MAR rand bidirect 1": (8.75, 3.43, 3.50, 1.84),
    "MAR default rand bidirect >1": (8.79, 3.50, 3.69, 1.98),
}
R["table1_relative_fid_reduction"] = {
    k: {"noCFG_pct": round(100 * (a - b) / a, 1), "CFG_pct": round(100 * (c - d) / c, 1),
        "ln_ratio_noCFG": round(ln(a / b), 4)} for k, (a, b, c, d) in T1.items()}

# ---- 손실 효과와 토크나이저 효과 분해 (로그 FID). CE 행은 VQ-16, DiffLoss 행은 KL-16
ce_vq_noCFG, diff_vq_noCFG, diff_kl_noCFG = 8.79, 7.82, 3.50       # 표 1 기본 CE, 표 2 VQ-16, 표 1 기본 Diff
ce_vq_CFG, diff_vq_CFG, diff_kl_CFG = 3.69, 3.64, 1.98
def decomp(ce, dvq, dkl):
    tot = ln(ce / dkl); same_tok = ln(ce / dvq); tok = ln(dvq / dkl)
    return {"total_ln": round(tot, 4), "loss_same_tokenizer_ln": round(same_tok, 4), "tokenizer_ln": round(tok, 4),
            "loss_share_pct": round(100 * same_tok / tot, 1), "tokenizer_share_pct": round(100 * tok / tot, 1),
            "same_tokenizer_relative_fid_drop_pct": round(100 * (ce - dvq) / ce, 1)}
R["loss_vs_tokenizer_decomposition"] = {"noCFG": decomp(ce_vq_noCFG, diff_vq_noCFG, diff_kl_noCFG),
                                         "CFG": decomp(ce_vq_CFG, diff_vq_CFG, diff_kl_CFG),
                                         "IS_same_tokenizer_CFG": {"CE_VQ16": 278.4, "Diff_VQ16": 258.5}}

# ---- 순서·양방향 효과 (DiffLoss 열과 CE 열, w/o CFG)
def ord_decomp(a, b, c):
    tot = ln(a / c)
    return {"raster_to_random_ln": round(ln(a / b), 4), "causal_to_bidirectional_ln": round(ln(b / c), 4),
            "total_ln": round(tot, 4), "bidirectional_share_pct": round(100 * ln(b / c) / tot, 1)}
R["order_and_attention_decomposition_noCFG"] = {"DiffLoss": ord_decomp(19.23, 13.07, 3.43), "CrossEnt": ord_decomp(19.58, 16.22, 8.75)}

# ---- 표 2: rFID와 생성 FID의 순위 상관(n=5, 기술용)
rfid = [5.87, 1.43, 1.20, 1.30, 1.22]
gfid = [7.82, 3.50, 4.33, 5.76, 2.85]
rho = stats.spearmanr(rfid, gfid)
R["table2_rfid_vs_fid_spearman_n5"] = {"rho": round(float(rho.statistic), 3), "note": "n=5, 검정 아님. 최소 rFID(KL-8, 1.20)가 최소 FID가 아님"}

# ---- 표 3: 폭별 파라미터, 5% 추가, FLOPs 증가 대 시간 증가
widths = [256, 512, 1024, 1536]
paper_M = [2, 6, 21, 45]
tab3_time = [0.286, 0.288, 0.288, 0.291]
tr = M.mar_params(1024, 16, 16)["transformer"]
R["table3_head_params"] = [{"width": w, "ours_M": round(M.head_params(16, w, 1024, 3) / 1e6, 2), "paper_M": p}
                           for w, p in zip(widths, paper_M)]
R["transformer_params_L_M"] = round(tr / 1e6, 2)
R["head_extra_pct_of_transformer_width1024"] = round(100 * M.head_params(16, 1024, 1024, 3) / tr, 2)
fl = {w: M.sampling_flops(1024, 16, 16, w, 3, cfg=False) for w in widths}
tot = {w: fl[w]["transformer"] + fl[w]["head"] for w in widths}
R["table3_flops_vs_time"] = [{"width": w, "head_GFLOPs": round(fl[w]["head"] / 1e9, 1),
                              "total_TFLOPs": round(tot[w] / 1e12, 3),
                              "flops_vs_256_pct": round(100 * (tot[w] / tot[256] - 1), 1),
                              "time_s": t, "time_vs_256_pct": round(100 * (t / tab3_time[0] - 1), 1)}
                             for w, t in zip(widths, tab3_time)]
R["table3_head_flop_share_pct_width1024"] = round(100 * fl[1024]["head"] / tot[1024], 1)

# ---- 표 4 파라미터
cfgs = {"MAR-B": (768, 12, 1024, 6, 208), "MAR-L": (1024, 16, 1280, 8, 479), "MAR-H": (1280, 20, 1536, 12, 943)}
R["table4_params_M"] = {k: {"ours": round(M.mar_params(d, e, e, mlp_depth=dep, mlp_width=w)["total"] / 1e6, 1), "paper": ref}
                        for k, (d, e, w, dep, ref) in cfgs.items()}

# ---- 표 4 순위 (w/ CFG, 공개 수치)
t4 = {"MAR-H": 1.55, "MDTv2-XL/2": 1.58, "DiffiT": 1.73, "MAR-L": 1.78, "MAGVIT-v2": 1.78, "VDM++": 2.12, "MAR-B": 2.31,
      "DiT-XL/2": 2.27, "U-ViT-H/2-G": 2.29, "LDM-4": 3.60, "GIVT": 3.35}
R["table4_cfg_fid_sorted"] = sorted(t4.items(), key=lambda kv: kv[1])
R["table4_noCFG_fid_sorted"] = sorted({"MAR-H": 2.35, "VDM++": 2.40, "MAR-L": 2.60, "MAR-B": 3.48, "MAGVIT-v2": 3.65, "MDTv2-XL/2": 5.06,
                                       "GIVT": 5.67, "MaskGIT": 6.18, "MAGE": 6.93, "DiT-XL/2": 9.62, "LDM-4": 10.56, "ADM": 10.94,
                                       "AR VQGAN": 15.78}.items(), key=lambda kv: kv[1])

# ---- 표 6 (512): w/o CFG 순위
R["table6_512_noCFG"] = sorted({"EDM2-XXL": 1.91, "MAR-L": 2.74, "VDM++": 2.99, "MAGVIT-v2": 3.07, "MaskGIT": 7.32}.items(), key=lambda kv: kv[1])

# ---- 학습 계산량 (부록 B): 16서버 x 8 V100
gpus = 16 * 8
days = {"MAR-L": 2.6, "DiT-XL/2": 4.6, "LDM-4": 9.5}
R["appendix_B_v100_hours"] = {k: round(v * 24 * gpus) for k, v in days.items()}
R["appendix_B_ratio_vs_MAR"] = {k: round(v / days["MAR-L"], 2) for k, v in days.items()}

# ---- 생성 스케줄과 FLOPs
sch = M.mask_schedule(256, 64)
n = [x[2] for x in sch]
R["schedule_256_64"] = {"n_pred": n, "steps_with_one_token": sum(1 for v in n if v == 1), "max": max(n), "sum": sum(n)}
f = M.sampling_flops(1024, 16, 16, 1024, 3)
fnc = M.sampling_flops(1024, 16, 16, 1024, 3, cfg=False)
ar = M.ar_kv_flops(1024, 32)
dit_fwd = 28 * M.block_flops(256, 1152)          # DiT-XL/2: 28층, 폭 1152, 256 토큰 (선형 + 어텐션 행렬 곱만)
R["sampling_flops_MAR_L"] = {"transformer_TFLOPs_cfg": round(f["transformer"] / 1e12, 2), "head_TFLOPs_cfg": round(f["head"] / 1e12, 2),
                             "head_share_pct": round(100 * f["head"] / (f["head"] + f["transformer"]), 1),
                             "ar_kv_transformer_TFLOPs_no_cfg": round(ar / 1e12, 3),
                             "mar_over_ar_flops_ratio": round(fnc["transformer"] / ar, 1),
                             "sequential_steps_mar_vs_ar": [64, 256]}
R["dit_xl2_flops_check"] = {"forward_GFLOPs_ours": round(dit_fwd / 1e9, 1), "paper_DiT_GMACs": 118.6,
                           "ours_over_2x_paper_macs": round(dit_fwd / (2 * 118.6e9), 3),
                           "dit_250_steps_cfg_TFLOPs": round(250 * 2 * dit_fwd / 1e12, 1),
                           "dit_50_steps_cfg_TFLOPs": round(50 * 2 * dit_fwd / 1e12, 1),
                           "mar_L_64_steps_cfg_TFLOPs": round((f["transformer"] + f["head"]) / 1e12, 1)}

# ---- 온도와 분산 (닫힌 식)
b = M.cosine_betas(); ab = M.alphas_cumprod(b); b100 = M.respaced_betas(ab, M.space_timesteps(1000, 100))
R["temperature_variance_ratio"] = {str(t): {"optimal_var_1000": round(M.chain_variance(1.0, b, t, var_mode="optimal")[1], 5),
                                            "optimal_var_100": round(M.chain_variance(1.0, b100, t, var_mode="optimal")[1], 5),
                                            "beta_tilde_var_100": round(M.chain_variance(1.0, b100, t)[1], 5),
                                            "tau_squared": round(t * t, 4), "tau": t} for t in (1.0, 0.95, 0.9, 0.8)}
R["mask_ratio_mean_truncnorm"] = round(M.train_mask_ratio_mean(0.7), 4)
R["mask_ratio_mean_uniform_0.7_1"] = 0.85

# ---- 표 4의 크기 세 점: 파라미터 대 FID의 로그-로그 기울기(점 3개라 구간·곡률은 구할 수 없음. MLP 크기도 같이 변함)
pm = np.array([208.0, 479.0, 943.0])
for key, fids in {"noCFG": [3.48, 2.60, 2.35], "CFG": [2.31, 1.78, 1.55]}.items():
    sl = np.polyfit(np.log(pm), np.log(fids), 1)[0]
    R.setdefault("table4_loglog_slope_3pts", {})[key] = {
        "slope": round(float(sl), 3), "B_to_L": round(math.log(fids[1] / fids[0]) / math.log(pm[1] / pm[0]), 3),
        "L_to_H": round(math.log(fids[2] / fids[1]) / math.log(pm[2] / pm[1]), 3)}

Path(__file__).with_name("recompute_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(R, indent=1, ensure_ascii=False))
