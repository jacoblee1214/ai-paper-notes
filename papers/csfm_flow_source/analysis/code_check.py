"""CSFM 공식 코드(junwankimm/CSFM @0f8f284, 정적으로만 읽음)와 논문의 대조 중 산술로 확인되는 것.
코드를 실행하지 않는다. 코드의 식을 numpy로 옮겨 고정 시드의 작은 배열에서 확인한다.

  K1  정렬 손실: config의 align_loss_type=normalized_l2 가 하는 일(마지막 축 W로 정규화한 MSE)과 논문 식 10(토큰 코사인)의 관계
  K2  Perceiver 원천 생성기 파라미터 수(표 5의 77M, 78M)를 층 구조로 다시 센다
  K3  원천 생성기 순전파 곱셈-덧셈 수와 DiT 대비 비율, 추론 지연 비율(0.36 ms / 91.83 ms)
  K4  표 6 파라미터와 원천 생성기를 합친 총 파라미터, 파라미터 맞춘 기준선(†)과의 차이
실행: python3 -I analysis/code_check.py -> code_check_results.json
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "code_check_results.json"
res = {}


def normalize(x, axis):
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)


# ---- K1
rng = np.random.default_rng(0)
B, D, H, W = 2, 6, 3, 4
mu = rng.normal(size=(B, D, H, W))
x1 = rng.normal(size=(B, D, H, W)) + 0.5 * mu
code_loss = np.mean((normalize(mu, -1) - normalize(x1, -1)) ** 2)  # F.normalize(dim=-1), F.mse_loss(mean)
rows_cos = np.sum(normalize(mu, -1) * normalize(x1, -1), axis=-1)  # 마지막 축(W) 행마다 코사인
identity_rhs = (2.0 / W) * np.mean(1 - rows_cos)
tok_cos = np.sum(normalize(mu, 1) * normalize(x1, 1), axis=1)  # 채널 축 D 로 정규화한 토큰 코사인(논문 식 10 형태)
eq10_mu = np.mean(1 - tok_cos)
channel_code = np.mean((normalize(mu, 1) - normalize(x1, 1)) ** 2)
res["K1_align_loss"] = {
    "shape_BDHW": [B, D, H, W],
    "code_loss_normalized_l2_last_axis": float(code_loss),
    "identity_2_over_W_times_mean(1-cos_rows)": float(identity_rhs),
    "identity_holds": bool(abs(code_loss - identity_rhs) < 1e-12),
    "eq10_token_cosine_on_mu_channel_axis": float(eq10_mu),
    "differs_from_eq10": bool(abs(code_loss - eq10_mu) > 1e-6),
    "if_channel_axis_mse_equals_(2/D)*eq10": bool(abs(channel_code - (2.0 / D) * eq10_mu) < 1e-12),
    "released_shape_W": 16, "released_D": 768,
    "effective_weight_vs_unit_cosine_loss_last_axis": 2.0 / 16,
    "effective_weight_if_channel_axis": 2.0 / 768,
    "note": "릴리스 latent는 [B,768,16,16](config misc.latent_size). 코드는 μ(표본 X0가 아님)를 x1과 비교하고, F.normalize(dim=-1)로 폭 W=16 행 벡터를 정규화한다. 논문 식 10은 표본 X0와 X1의 (토큰 단위로 보이는) 코사인이다. token_cosine_loss는 regularization_loss.py에 있으나 train_t2i.py의 경로(use_align_loss)는 쓰지 않는다.",
}


# ---- K2
def perceiver_params(d=768, in_ch=768, depth=8, heads=12, tq=256, tc=77, d_ff_ratio=4.0, learned_pos=True, logvar_head=False, out=768):
    hid = int(int(d * d_ff_ratio) * 2 / 3)  # SwiGLU hidden: int(d_ff*(2/3))
    cross = 4 * d * d + 4 * d  # nn.MultiheadAttention: in_proj(3d²+3d) + out_proj(d²+d)
    selfa = (3 * d * d + 3 * d) + (d * d + d)  # NormAttention qkv_bias=True, proj
    ffn = d * 2 * hid + 2 * hid + hid * d + d  # w12, w3 (bias)
    norms = 4 * d  # RMSNorm x4 (queries, context, sa, ffn), weight only
    layer = cross + selfa + ffn + norms
    p = depth * layer
    p += in_ch * d + d  # input_proj
    p += tc * d  # input_pos_emb
    p += tq * d  # query_tokens
    p += tq * d if learned_pos else 0  # query_pos_emb_2d
    p += d  # final norm
    p += d * out + out  # mean_head
    if logvar_head:
        p += d * out + out
    return p, layer, hid


k2 = {}
for name, kw in {
    "CLIP(in 768, L=77)": dict(in_ch=768, tc=77),
    "Qwen3-0.6B(in 1024, L=128)": dict(in_ch=1024, tc=128),
}.items():
    p0, layer, hid = perceiver_params(**kw)
    p1, _, _ = perceiver_params(logvar_head=True, **kw)
    k2[name] = {"params_fixed_std_no_logvar_head": p0, "params_with_logvar_head": p1, "per_layer": layer, "swiglu_hidden": hid,
                "M_fixed_std": round(p0 / 1e6, 2), "M_with_head": round(p1 / 1e6, 2)}
k2["paper_table5"] = {"CLIP": "77M", "Qwen3": "78M"}
k2["note"] = "두 구성(σ 헤드 유무)이 0.59M 차이라 표 5의 반올림(77M, 78M)으로는 σ가 학습되는지 구별되지 않는다."
res["K2_source_generator_params"] = k2


# ---- K3
def perceiver_macs(d=768, in_ch=768, depth=8, tq=256, tc=77, hid=2048, out=768):
    cross = tq * d * d + 2 * tc * d * d + 2 * tq * tc * d + tq * d * d
    selfa = 3 * tq * d * d + 2 * tq * tq * d + tq * d * d
    ffn = tq * (d * 2 * hid + hid * d)
    return depth * (cross + selfa + ffn) + tc * in_ch * d + tq * d * out


src_macs = perceiver_macs()
dit_params = 414e6  # 표 6, UnifiedNextDiT
dit_macs_lb = dit_params * 256  # 이미지 토큰 256개에 모든 파라미터가 한 번씩 곱해진다고 둔 하한 근사(주의 점수 항 제외)
res["K3_cost"] = {
    "source_generator_macs_per_sample": src_macs,
    "dit_macs_lower_bound_params_x_256_tokens": dit_macs_lb,
    "source_over_dit_ratio_per_forward": src_macs / dit_macs_lb,
    "inference_flop_share_with_50_nfe": src_macs / (50 * dit_macs_lb),
    "paper_latency_ratio_0.36ms_over_91.83ms": 0.36 / 91.83,
    "dit_ms_per_nfe_implied": 91.83 / 50,
    "assumptions": "DiT 곱셈-덧셈 = 파라미터 × 256 토큰 근사(텍스트 문맥 토큰·주의 점수 항 무시), CFG 없음. 지연 측정의 배치 크기와 하드웨어는 논문에 없다.",
    "train_overhead_note": "원천 생성기는 학습 매 스텝 순전파와 역전파가 모두 추가된다. 비율 약 %.0f%%는 순전파 곱셈-덧셈 기준 근사다." % (100 * src_macs / dit_macs_lb),
}

# ---- K4
cs = perceiver_params()[0] / 1e6
res["K4_param_match"] = {
    "dit_M": 414, "dit_dagger_M": 471, "source_gen_M_table5": 77, "csfm_total_M": 414 + 77,
    "dagger_minus_csfm_M": 471 - (414 + 77), "dagger_over_csfm": 471 / (414 + 77),
    "csfm_over_dit": (414 + 77) / 414, "dagger_over_dit": 471 / 414,
    "added_by_dagger_M": 471 - 414, "paper_added_by_source_M": 77,
    "note": "†는 2개 층(14→16)을 더해 +57M이고 원천 생성기는 +77M이라 CSFM이 20M(4.1%) 더 크다. 표 6의 층당 28.5M은 이 폴더에서 구조로 확인하지 못했다.",
}
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: (v if k != "K1_align_loss" else {kk: v[kk] for kk in list(v)[:7]}) for k, v in res.items()}, indent=1, ensure_ascii=False)[:3500])
