"""I-JEPA 수치 확인: 마스크 통계(고정 시드 표본), 연산량·파라미터 닫힌 식, 논문 표의 산술. 결과는 results.json.

학습, 모델 추론, 데이터셋 없음. 마스크는 고정 시드로 뽑은 표본 통계이고 나머지는 닫힌 식과 표 값 산술이다.
실행: python3 run_checks.py   (수 초)
"""
import json
import math
import statistics
from pathlib import Path

import torch

import minimal_impl as M

HERE = Path(__file__).parent
out = {}


# ------------------------------------------------------------------ A. 마스크 통계
def mask_stats(grid, B, seeds):
    cfg = M.MaskCfg(grid=(grid, grid))
    n = grid * grid
    enc_t, enc_raw, pred_t = [], [], []
    for s in seeds:
        r = M.multiblock_masks(cfg, B, s)
        enc_t.append(r["enc"].shape[1] / n)
        enc_raw.append(statistics.mean(len(m) for m in r["raw_enc"]) / n)
        pred_t.append(r["pred"].shape[2] / n)
    return dict(ctx_ratio_truncated=statistics.mean(enc_t), ctx_ratio_raw_mean=statistics.mean(enc_raw),
                target_ratio_per_block=statistics.mean(pred_t))


A = {}
for grid in (14, 16):
    A[f"grid{grid}"] = {f"B{B}": mask_stats(grid, B, range(10)) for B in (4, 32, 128)}
    cfg = M.MaskCfg(grid=(grid, grid))
    sizes = {M.multiblock_masks(cfg, 2, s)["enc_size"] for s in range(100)}
    A[f"grid{grid}"]["context_sizes_seen"] = sorted(sizes)
    areas = sorted({M.multiblock_masks(cfg, 1, s)["pred_size"] for s in range(100)})
    A[f"grid{grid}"]["target_sizes_seen"] = areas

# 커버리지 지도: 패치별로 문맥(ctx)과 타깃(tgt)에 들어간 비율 (16x16, 배치 4, 시드 100개 = 이미지 400장)
cov_enc = torch.zeros(16 * 16, dtype=torch.float64)
cov_pred = torch.zeros(16 * 16, dtype=torch.float64)
cov_pred_incl = torch.zeros(16 * 16, dtype=torch.float64)
imgs = 0
incl = M.MaskCfg(grid=(16, 16), inclusive_positions=True)
for s in range(100):
    r = M.multiblock_masks(M.MaskCfg(grid=(16, 16)), 4, s)
    ri = M.multiblock_masks(incl, 4, s)
    for b in range(4):
        cov_enc[r["enc"][b]] += 1
        for i in range(4):
            cov_pred[r["pred"][i, b]] += 1
            cov_pred_incl[ri["pred"][i, b]] += 1
        imgs += 1
A["coverage16"] = dict(
    images=imgs,
    enc=(cov_enc / imgs).reshape(16, 16).tolist(),
    pred_code=(cov_pred / imgs).reshape(16, 16).tolist(),
    pred_inclusive=(cov_pred_incl / imgs).reshape(16, 16).tolist(),
    last_row_enc_max=float((cov_enc / imgs).reshape(16, 16)[15].max()),
    last_col_enc_max=float((cov_enc / imgs).reshape(16, 16)[:, 15].max()),
    last_row_pred_max=float((cov_pred / imgs).reshape(16, 16)[15].max()),
    last_row_pred_inclusive_max=float((cov_pred_incl / imgs).reshape(16, 16)[15].max()),
)
out["A_masks"] = A

# ------------------------------------------------------------------ B. 파라미터 수와 연산량 (원문 설정)
VIT = {  # (폭, 깊이, 패치, 예측기 깊이)
    "ViT-B/16": (768, 12, 16, 6), "ViT-L/16": (1024, 24, 16, 12), "ViT-H/14": (1280, 32, 14, 12),
}
B_params = {}
for name, (d, L, p, pd) in VIT.items():
    enc = M.encoder_params(d, L, 3 * p * p)
    pred = M.predictor_params(d, 384, pd)
    B_params[name] = dict(encoder_M=enc / 1e6, predictor_M=pred / 1e6, predictor_over_encoder=pred / enc)
out["B_params"] = B_params

# ViT-H/14 224 입력(16x16 = 256 토큰): I-JEPA 한 반복 대 MAE 한 반복 (MAC, 이미지 1장, 어텐션 포함)
n_tot = 256
ctx_tok = A["grid16"]["B128"]["ctx_ratio_truncated"] * n_tot
pred_tok = A["grid16"]["B128"]["target_ratio_per_block"] * n_tot
ij = M.ijepa_iteration_macs(n_tot, round(ctx_tok), round(pred_tok), 4, 1280, 32, 384, 12, 3 * 14 * 14)
# MAE ViT-H/14: 마스킹 75% -> 보이는 64 토큰 인코더(순전파+역전파), 디코더 8x512 가 256 토큰 전부
n_vis = 64
mae_enc = n_tot * 588 * 1280 + 32 * M.block_macs(n_vis, 1280)
mae_dec = n_tot * 1280 * 512 * 0 + n_vis * 1280 * 512 + 8 * M.block_macs(n_tot, 512) + n_tot * 512 * 588
mae_total = 3 * (mae_enc + mae_dec)
out["B_flops"] = dict(
    ijepa_ctx_tokens=round(ctx_tok), ijepa_pred_tokens_per_block=round(pred_tok),
    ijepa_G_MAC=dict((k, v / 1e9) for k, v in ij.items()),
    mae_vith14_G_MAC=mae_total / 1e9,
    ratio_ijepa_over_mae=ij["total"] / mae_total,
    target_fwd_share_of_ijepa=ij["target_fwd"] / ij["total"],
    note="MAC, 순전파 1 : 역전파 2, 패치 임베딩은 전체 토큰, LayerNorm·softmax·GELU 제외. 실측 벽시계가 아님",
)
# 같은 방식으로 문맥 토큰 수를 바꿔 본 민감도
sens = {}
for frac in (0.20, 0.27, 0.36, 0.43):
    r = M.ijepa_iteration_macs(n_tot, round(frac * n_tot), round(pred_tok), 4, 1280, 32, 384, 12, 588)
    sens[str(frac)] = r["total"] / mae_total
out["B_flops"]["ratio_vs_ctx_fraction"] = sens

# ------------------------------------------------------------------ C. 논문 표의 산술과 정합
C = {}
C["epoch_ratio_mae_over_ijepa_table15"] = 1600 / 300                      # 5.33 ("5.3 times")
C["epoch_ratio_over_per_iter_overhead_1p07"] = (1600 / 300) / 1.07        # §7 "roughly 5x fewer iterations" 와 대조
C["gpu_hours_16xA100x72h"] = 16 * 72                                      # 초록 "under 72 hours", §1 "less than 1200 GPU hours"
C["table7_vs_table12_same_model_66.9"] = (66.9, 66.9)
C["table13_row1_vs_table2_ViTL16_600ep_1pct"] = (69.4, 69.4)
C["table14_384_vs_table13_wd0.05"] = (70.7, 70.7)
C["table13_linear_vs_table1_ViTL16_600ep"] = dict(table13=77.8, table1=77.5, diff=77.8 - 77.5)
C["table6_8_9_10_default_multiblock"] = [54.2, 54.2, 54.2, 54.2]
t8 = [((0.075, 0.2), 19.2), ((0.1, 0.2), 39.2), ((0.125, 0.2), 42.4), ((0.15, 0.2), 54.2), ((0.2, 0.25), 38.9), ((0.2, 0.3), 33.6)]
C["table8_drop_from_default_to_0.2_0.25"] = 54.2 - 38.9
C["table8_note"] = "목표 크기를 (0.15,0.2)에서 (0.2,0.25)로 올리면 15.3%p 하락, (0.125,0.2)에서 올리면 +11.8%p. 기본값 근처에서 비단조"


def se_pp(p, n):
    return 100 * math.sqrt(p * (1 - p) / n)


def z_pair(a, b, n):
    se = math.sqrt(se_pp(a / 100, n) ** 2 + se_pp(b / 100, n) ** 2)
    return dict(diff=a - b, se_diff_pp=se, z=(a - b) / se)


C["noise"] = {
    "T1 ViT-H/14 79.3 vs DINO ViT-B/8 80.1 (IN-1k val 50000)": z_pair(79.3, 80.1, 50000),
    "T1 ViT-H/16-448 81.1 vs iBOT ViT-L/16 81.0 (50000)": z_pair(81.1, 81.0, 50000),
    "T1 ViT-L/16 77.5 vs CAE ViT-L/16 78.1 (50000)": z_pair(77.5, 78.1, 50000),
    "T2 ViT-H/16-448 77.3 vs MSN ViT-B/4 75.7 (50000, 1% 라벨 학습이라 분산은 더 큼)": z_pair(77.3, 75.7, 50000),
    "T3 CIFAR100 87.5 vs DINO 84.9 (test 10000)": z_pair(87.5, 84.9, 10000),
    "T3 Places205 58.4 vs DINO 57.9 (val 20500 가정)": z_pair(58.4, 57.9, 20500),
    "T4 Clevr/Count 86.7 vs DINO 86.6 (표본 수 미확인, 10000 가정)": z_pair(86.7, 86.6, 10000),
}
C["noise_note"] = ("독립 이항 근사의 하한이다(같은 평가 집합을 쓰는 쌍 비교는 분산이 더 작을 수 있음). "
                   "표본 수는 표준 분할의 알려진 값을 가정했고 논문이 적은 값이 아니다. 시드 반복이 없어 학습 분산은 반영하지 못한다.")
out["C_tables"] = C


# ------------------------------------------------------------------ D. EMA 타깃 가중치 (닫힌 식 산술, 모델 없음)
# 코드: m_k = 0.996 + k (1 - 0.996) / T, k = 0..T, T = ipe * epochs. 최종 타깃에서 k 번째 문맥 가중치의 몫 w_k = (1 - m_k) prod_{j>k} m_j.
def ema_share(T, start=0.996):
    ks = torch.arange(T + 1, dtype=torch.float64)
    m = start + ks * (1 - start) / T
    logm = torch.log(m[:-1])                                   # 마지막 m_T = 1 은 갱신이 아니라 동결, 마지막 갱신은 k = T - 1
    suffix = torch.flip(torch.cumsum(torch.flip(logm, [0]), 0), [0])   # sum_{j>=k} log m_j
    tail = torch.cat([suffix[1:], torch.zeros(1, dtype=torch.float64)])  # sum_{j>k} log m_j
    w = (1 - m[:-1]) * torch.exp(tail)
    init = torch.exp(suffix[0])                                # 초기 가중치가 최종에 남는 몫
    n = len(w)
    return dict(steps=T, sum_of_weights_plus_init=float(w.sum() + init), initial_weight_left=float(init),
                share_last_10pct=float(w[int(0.9 * n):].sum()), share_last_1pct=float(w[int(0.99 * n):].sum()),
                share_first_50pct=float(w[: n // 2].sum()),
                const_m_window_steps_at_0p996=1 / (1 - 0.996))


ipe = 1281167 // 2048                                          # drop_last, 배치 2048
out["D_ema"] = dict(ipe=ipe, epochs300=ema_share(ipe * 300), note="ImageNet-1k 128만 장/배치 2048 = 625 반복/에폭. 300 에폭 187,500 반복")

(HERE / "results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("A", {k: v for k, v in A["grid14"].items() if k.startswith("B")})
print("B_params", B_params)
print("B_flops", json.dumps(out["B_flops"], indent=1))
print("C noise", json.dumps(C["noise"], indent=1))
print("D_ema", out["D_ema"])
print("coverage last row (enc, pred, pred_incl):", A["coverage16"]["last_row_enc_max"], A["coverage16"]["last_row_pred_max"], A["coverage16"]["last_row_pred_inclusive_max"])
