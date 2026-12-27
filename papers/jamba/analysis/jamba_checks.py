"""Jamba(arXiv:2403.19887 v2) 검산. 설정값(config.json)과 논문 표 수치로만 계산한다.

모델 추론, 학습, 합성 시뮬레이션, 가중치 다운로드는 하지 않는다. 입력은 모두 작은 파일이다.
  analysis/inputs.json     Jamba·Mixtral·Mistral·Llama-2 설정값(HF config.json에서 숫자만), HF 메타데이터의 파라미터 총수, 벤치마크 평가셋 크기. 출처는 파일 안 _sources
  analysis/fig_reads.json  논문 그림 2-4의 벡터 그래픽에서 읽은 값 (read_figures.py가 만듦, 읽은 방법은 03 §6)

실행: OMP_NUM_THREADS=1 python3 -I analysis/jamba_checks.py   (표준 라이브러리와 numpy만, 1초 미만)
결과: analysis/jamba_checks_results.json
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = {}
GiB = 2**30
K256 = 262144  # 256K = 2^18 토큰


INP = json.loads((HERE / "inputs.json").read_text())
FIG = json.loads((HERE / "fig_reads.json").read_text())


J = INP["jamba"]
H, I, V, L = J["hidden_size"], J["intermediate_size"], J["vocab_size"], J["num_hidden_layers"]
NH, KV = J["num_attention_heads"], J["num_key_value_heads"]
HD = H // NH
E, TOPK = J["num_experts"], J["num_experts_per_tok"]
DM = J["mamba_expand"] * H
DS, DC, DTR = J["mamba_d_state"], J["mamba_d_conv"], J["mamba_dt_rank"]

# ---------------------------------------------------------------- V1 층 배치
attn_layers = [i for i in range(L) if i % J["attn_layer_period"] == J["attn_layer_offset"]]
moe_layers = [i for i in range(L) if i % J["expert_layer_period"] == J["expert_layer_offset"]]
R["V1_layout"] = {
    "num_layers": L,
    "attention_layers_0idx": attn_layers,
    "n_attention": len(attn_layers),
    "n_mamba": L - len(attn_layers),
    "a_to_m": f"{len(attn_layers)}:{L - len(attn_layers)}",
    "moe_layers_0idx": moe_layers,
    "n_moe": len(moe_layers),
    "n_dense_mlp": L - len(moe_layers),
    "attn_and_moe_same_layer": [i for i in attn_layers if i in moe_layers],
    "note": "attn_layer_period=8, offset=4 -> 각 블록(8층)의 다섯 번째가 attention. MoE는 홀수 층",
}

# ---------------------------------------------------------------- V2 파라미터 수
att = H * NH * HD + 2 * H * KV * HD + NH * HD * H
mam_parts = {
    "in_proj": H * 2 * DM,
    "conv1d_w+b": DM * DC + DM,
    "x_proj": DM * (DTR + 2 * DS),
    "dt_proj_w+b": DTR * DM + DM,
    "A_log": DM * DS,
    "D": DM,
    "out_proj": DM * H,
    "dt/B/C RMSNorm": DTR + 2 * DS,
}
mam = sum(mam_parts.values())
mlp = 3 * H * I
moe_router = E * H
moe = E * mlp + moe_router
total = 2 * V * H + H
for i in range(L):
    total += 2 * H
    total += att if i in attn_layers else mam
    total += moe if i in moe_layers else mlp
HF_TOTAL = INP["hf_safetensors_total"]["jamba"]  # HF API safetensors.total (메타데이터, 가중치 미다운로드)
HF_F32 = INP["hf_safetensors_total"]["jamba_f32"]
expert_params_inactive = len(moe_layers) * (E - TOPK) * mlp
active = total - expert_params_inactive
embed = V * H
R["V2_params"] = {
    "per_layer": {"attention(GQA 32/8, hd128)": att, "mamba(Mamba-1)": mam, "dense_MLP(SwiGLU)": mlp, "MoE(16 experts + router)": moe},
    "mamba_parts": mam_parts,
    "total_computed": total,
    "total_HF_safetensors": HF_TOTAL,
    "diff": total - HF_TOTAL,
    "A_log_params_equal_HF_F32": 28 * mam_parts["A_log"] == HF_F32,
    "active_computed": active,
    "active_without_input_embedding": active - embed,
    "paper_total": 52e9,
    "paper_active": 12e9,
    "shares_of_total": {
        "experts": len(moe_layers) * E * mlp / total,
        "mamba_layers": (L - len(attn_layers)) * mam / total,
        "attention_layers": len(attn_layers) * att / total,
        "dense_MLP": (L - len(moe_layers)) * mlp / total,
        "embed+lm_head": 2 * embed / total,
    },
    "ratio_mamba_to_attention_layer_params": mam / att,
}

# ---------------------------------------------------------------- V3 KV 캐시(표 1)
def kv_bytes(n_attn_layers, n_kv, hd, tokens, bytes_per=2):
    return 2 * n_attn_layers * n_kv * hd * tokens * bytes_per


mx, ms = INP["mixtral"], INP["mistral"]
l7, l70, l13 = INP["llama2_7b"], INP["llama2_70b"], INP["llama2_13b"]
rows = {
    "Llama-2 7B": (l7["num_hidden_layers"], l7["num_key_value_heads"], l7["hidden_size"] // l7["num_attention_heads"]),
    "Mistral 7B": (ms["num_hidden_layers"], ms["num_key_value_heads"], ms["hidden_size"] // ms["num_attention_heads"]),
    "Mixtral 8x7B": (mx["num_hidden_layers"], mx["num_key_value_heads"], mx["hidden_size"] // mx["num_attention_heads"]),
    "Jamba": (len(attn_layers), KV, HD),
    "Llama-2 70B": (l70["num_hidden_layers"], l70["num_key_value_heads"], l70["hidden_size"] // l70["num_attention_heads"]),
}
paper_t1 = {"Llama-2 7B": 128, "Mistral 7B": 32, "Mixtral 8x7B": 32, "Jamba": 4}
kv = {}
for name, (nl, nk, hd) in rows.items():
    b = kv_bytes(nl, nk, hd, K256)
    kv[name] = {
        "attn_layers": nl, "kv_heads": nk, "head_dim": hd,
        "bytes_per_token": kv_bytes(nl, nk, hd, 1),
        "GiB_at_256K(2^18)": b / GiB,
        "GB_at_256000": kv_bytes(nl, nk, hd, 256000) / 1e9,
        "paper_GB": paper_t1.get(name),
    }
# Mistral 7B는 슬라이딩 윈도 4096이라 롤링 버퍼 구현이면 윈도만큼만 저장
kv["Mistral 7B"]["GiB_with_sliding_window_4096"] = kv_bytes(32, 8, 128, ms["sliding_window"]) / GiB
mamba_state_elems = (L - len(attn_layers)) * (DM * DS + DM * (DC - 1))
R["V3_kv_cache"] = {
    "rows": kv,
    "jamba_vs_vanilla_same_kv_heads": 32 / len(attn_layers),
    "jamba_1to3_ratio_GiB_at_256K": kv_bytes(8, KV, HD, K256) / GiB,
    "mamba_state_elems_total": mamba_state_elems,
    "mamba_state_MiB_bf16": mamba_state_elems * 2 / 2**20,
    "mamba_state_MiB_fp32": mamba_state_elems * 4 / 2**20,
    "note": "Mamba 상태는 문맥 길이와 무관한 상수(시퀀스당). Table 1의 4GB에는 포함되지 않는다.",
}

# ---------------------------------------------------------------- V4 메모리 적합(그림 2)
def mixtral_params(c):
    a = c["hidden_size"] * c["num_attention_heads"] * (c["hidden_size"] // c["num_attention_heads"])
    a = c["hidden_size"] * c["num_attention_heads"] * 128 + 2 * c["hidden_size"] * c["num_key_value_heads"] * 128 + c["num_attention_heads"] * 128 * c["hidden_size"]
    e = c["num_local_experts"] * 3 * c["hidden_size"] * c["intermediate_size"] + c["num_local_experts"] * c["hidden_size"]
    n = c["num_hidden_layers"] * (a + e + 2 * c["hidden_size"]) + 2 * c["vocab_size"] * c["hidden_size"] + c["hidden_size"]
    act = n - c["num_hidden_layers"] * (c["num_local_experts"] - c["num_experts_per_tok"]) * 3 * c["hidden_size"] * c["intermediate_size"]
    return n, act


mx_total, mx_active = mixtral_params(mx)
l70_total = (
    l70["num_hidden_layers"] * (
        l70["hidden_size"] * 64 * 128 + 2 * l70["hidden_size"] * 8 * 128 + 64 * 128 * l70["hidden_size"]
        + 3 * l70["hidden_size"] * l70["intermediate_size"] + 2 * l70["hidden_size"])
    + 2 * l70["vocab_size"] * l70["hidden_size"] + l70["hidden_size"]
)
A100 = 80 * GiB  # 80GB A100의 용량을 80 GiB로 가정(실제 사용 가능은 약 79 GiB)
fig2_pre = FIG["fig2_K_tokens"]
fit = {}
for name, nparam, nl, nk in [
    ("Jamba", total, len(attn_layers), KV),
    ("Mixtral 8x7B", mx_total, 32, 8),
    ("Llama-2 70B", l70_total, 80, 8),
]:
    w8 = nparam  # int8: 1 byte/param
    per_tok = kv_bytes(nl, nk, 128, 1)
    free = A100 - w8
    fig2_v = {"Jamba": fig2_pre["Jamba"], "Mixtral 8x7B": fig2_pre["Mixtral 8x7B"], "Llama-2 70B": fig2_pre["Llama-2 70B"]}[name] * 1000
    fit[name] = {
        "implied_total_MiB_per_token_from_fig2": free / fig2_v / 2**20,
        "implied_non_KV_MiB_per_token": free / fig2_v / 2**20 - per_tok / 2**20,
        "params": nparam, "int8_weights_GiB": w8 / GiB, "free_GiB_after_weights": free / GiB,
        "kv_bytes_per_token_bf16": per_tok,
        "max_tokens_if_only_weights_and_bf16_KV": free / per_tok,
    }
fig2 = FIG["fig2_K_tokens"]
R["V4_fit"] = {
    "mixtral_total_from_config": mx_total, "mixtral_active_from_config": mx_active,
    "mixtral_total_HF_safetensors": INP["hf_safetensors_total"]["mixtral"],
    "llama2_70b_total_from_config": l70_total,
    "fit": fit,
    "fig2_read_K_tokens": fig2,
    "fig2_ratios": {"jamba/mixtral": fig2["Jamba"] / fig2["Mixtral 8x7B"], "jamba/llama70b": fig2["Jamba"] / fig2["Llama-2 70B"]},
    "paper_claim": {"jamba/mixtral": 2, "jamba/llama70b": 7},
    "note": "가중치와 bf16 KV만 세면 한도가 수십만 토큰이라 그림 2의 값(16K/64K/140K)은 활성·워크스페이스가 정하는 한도다. 논문은 그림 2의 양자화·정밀도·프레임워크를 적지 않았다.",
}

# ---------------------------------------------------------------- V5 처리량(그림 3)
fig3a = FIG["fig3a_tokens_per_s"]
fig3b = FIG["fig3b_tokens_per_s_1K_to_128K"]
ctx = [1, 2, 4, 8, 16, 32, 64, 128]
r3a = {
    "jamba_b16_over_mixtral_b8": fig3a["Jamba"]["16"] / fig3a["Mixtral 8x7B"]["8"],
    "jamba_b8_over_mixtral_b8": fig3a["Jamba"]["8"] / fig3a["Mixtral 8x7B"]["8"],
    "jamba_b4_over_mixtral_b4": fig3a["Jamba"]["4"] / fig3a["Mixtral 8x7B"]["4"],
    "jamba_b1_over_mixtral_b1": fig3a["Jamba"]["1"] / fig3a["Mixtral 8x7B"]["1"],
    "paper_claim": 3,
}
r3b = {f"{c}K": fig3b["Jamba"][i] / fig3b["Mixtral 8x7B"][i] for i, c in enumerate(ctx)}
# 128K 입력 + 512 출력의 산술 상한 (A100 4장, 비양자화 bf16, 배치 1)
N = 131072
dm_attn = NH * HD
def attn_flops(nl, n):  # 인과 마스크: QK^T와 PV 각각 2*n^2/2*d -> 총 2*n^2*d
    return nl * 2 * n * n * dm_attn
def lin_flops(nact, n):
    return 2 * nact * n
mix_act = mx_active - mx["vocab_size"] * mx["hidden_size"]  # 입력 임베딩은 조회
jam_act = active - embed
scan = (L - len(attn_layers)) * 9 * DM * DS * N
pre_m = lin_flops(mix_act, N) + attn_flops(32, N)
pre_j = lin_flops(jam_act, N) + attn_flops(len(attn_layers), N) + scan
PEAK = 4 * 312e12
bw = 4 * 2.0e12  # A100 80GB HBM2e 약 2.0 TB/s
dec_bytes_m = mix_act * 2 + kv_bytes(32, 8, 128, N)
dec_bytes_j = jam_act * 2 + kv_bytes(len(attn_layers), KV, HD, N)
def t_total(pre, decb, mfu):
    return pre / (PEAK * mfu) + 512 * decb / bw
roof = {}
for mfu in (0.3, 0.5):
    roof[f"mfu_{mfu}"] = {
        "mixtral_s": t_total(pre_m, dec_bytes_m, mfu), "jamba_s": t_total(pre_j, dec_bytes_j, mfu),
        "ratio": t_total(pre_m, dec_bytes_m, mfu) / t_total(pre_j, dec_bytes_j, mfu),
    }
# 읽은 비율 2.5배가 되려면 Mixtral의 attention이 Jamba보다 몇 배 비효율이어야 하나 (mfu 0.4, 선형 부분은 같은 효율)
def ratio_with_pen(pen, mfu=0.4):
    tm = (lin_flops(mix_act, N) + attn_flops(32, N) * pen) / (PEAK * mfu) + 512 * dec_bytes_m / bw
    tj = (lin_flops(jam_act, N) + attn_flops(len(attn_layers), N) * pen / pen + scan) / (PEAK * mfu) + 512 * dec_bytes_j / bw
    return tm / tj
pens = {str(p): ratio_with_pen(p) for p in (1, 1.5, 2, 3, 4)}
R["V5_throughput"] = {
    "fig3a_read_tokens_per_s": fig3a, "fig3a_ratios": r3a,
    "fig3b_read_tokens_per_s": fig3b, "fig3b_ratios_jamba_over_mixtral": r3b,
    "mixtral_max_position_embeddings": mx["max_position_embeddings"],
    "roofline_128K_in_512_out": {
        "prefill_flops_mixtral": pre_m, "prefill_flops_jamba": pre_j, "prefill_ratio": pre_m / pre_j,
        "attention_share_mixtral": attn_flops(32, N) / pre_m, "attention_share_jamba": attn_flops(len(attn_layers), N) / pre_j,
        "decode_bytes_per_token_mixtral": dec_bytes_m, "decode_bytes_per_token_jamba": dec_bytes_j,
        "decode_ratio": dec_bytes_m / dec_bytes_j,
        "end_to_end": roof,
        "mixtral_attention_penalty_to_ratio_at_mfu0.4": pens,
        "assumptions": "A100 4장 합산 312 TFLOPs·2.0 TB/s, bf16, 배치 1, 텐서 병렬 통신·MoE 라우팅 비용 무시, Mamba 스캔 9·d_inner·N FLOPs/토큰/층",
    },
}


# 그림 3a 배치 적합: 가중치 int8 + bf16 KV (8K 입력 + 512 출력 = 8704 토큰/시퀀스)
SEQ = 8192 + 512
def params_dense(c):
    hd = c["hidden_size"] // c["num_attention_heads"]
    a = c["hidden_size"] * c["num_attention_heads"] * hd + 2 * c["hidden_size"] * c["num_key_value_heads"] * hd + c["num_attention_heads"] * hd * c["hidden_size"]
    return c["num_hidden_layers"] * (a + 3 * c["hidden_size"] * c["intermediate_size"] + 2 * c["hidden_size"]) + 2 * c["vocab_size"] * c["hidden_size"] + c["hidden_size"]
fit_b = {}
for name, nparam, nl, nk, hd in [
    ("Llama-2 13B", params_dense(l13), l13["num_hidden_layers"], l13["num_key_value_heads"], 128),
    ("Llama-2 70B", l70_total, 80, 8, 128),
    ("Mixtral 8x7B", mx_total, 32, 8, 128),
    ("Jamba", total, len(attn_layers), KV, 128),
]:
    per_seq = kv_bytes(nl, nk, hd, SEQ)
    free = A100 - nparam
    maxb = int(free // per_seq)
    observed = max(int(b) for b in fig3a[name]) if name in fig3a else None
    nxt = {1: 2, 2: 4, 4: 8, 8: 16, 16: 32}.get(observed)
    fit_b[name] = {
        "params": nparam, "weights_int8_GiB": nparam / GiB, "kv_GiB_per_seq": per_seq / GiB,
        "max_batch_by_weights_plus_KV": maxb, "largest_batch_in_figure": observed,
        "next_batch_after_observed": nxt,
        "overhead_GiB_needed_to_OOM_at_next": (None if nxt is None else (nparam + nxt * per_seq - A100) / GiB * -1),
    }
R["V5_throughput"]["fig3a_batch_fit"] = fit_b

# 표 1의 파라미터 열 (설정값으로 센 총수와 활성)
R["V3_table1_params"] = {
    "Llama-2 7B": {"computed": params_dense(l7), "paper": 6.7e9},
    "Mistral 7B": {"computed": params_dense(ms), "paper": 7.2e9},
    "Mixtral 8x7B": {"computed_total": mx_total, "computed_active": mx_active, "paper_total": 46.7e9, "paper_active": 12.9e9},
    "Jamba": {"computed_total": total, "computed_active": active, "paper_total": 52e9, "paper_active": 12e9},
}

# ---------------------------------------------------------------- V6 벤치마크 표
def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def zdiff(p1, p2, n):  # 독립 이항 근사. 같은 문항을 쓴 짝지음이면 SE가 더 작아 |z|는 더 커진다.
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    return (p1 - p2) / se, se


sizes = INP["dataset_sizes"]
N_ = {
    "HellaSwag": sizes["Rowan/hellaswag:default"]["validation"],
    "WinoGrande": sizes["allenai/winogrande:winogrande_xl"]["validation"],
    "ARC-C": sizes["allenai/ai2_arc:ARC-Challenge"]["test"],
    "ARC-E": sizes["allenai/ai2_arc:ARC-Easy"]["test"],
    "BoolQ": sizes["google/boolq:default"]["validation"],
    "NQ": sizes["google-research-datasets/nq_open:nq_open"]["validation"],
    "GSM8K": sizes["openai/gsm8k:main"]["test"],
    "TruthfulQA": sizes["truthfulqa/truthful_qa:generation"]["validation"],
    "MMLU": sizes["cais/mmlu:all"]["test"],
    "HumanEval": sizes["openai/openai_humaneval:openai_humaneval"]["test"],
    "IMDB": sizes["stanfordnlp/imdb:plain_text"]["test"],
    "PIQA": 1838,   # PIQA 검증 1,838문항(HF datasets-server에서 못 받아 알려진 값. 미확인)
    "BBH": 6511,    # BBH 23개 과제 합계 6,511(알려진 값. 미확인)
}
T2 = {  # 논문 표 2 (%)
    "HellaSwag": {"Llama-2 13B": 80.7, "Llama-2 70B": 85.3, "Gemma": 81.2, "Mixtral": 86.7, "Jamba": 87.1},
    "WinoGrande": {"Llama-2 13B": 72.8, "Llama-2 70B": 80.2, "Gemma": 72.3, "Mixtral": 81.2, "Jamba": 82.5},
    "ARC-E": {"Llama-2 13B": 77.3, "Llama-2 70B": 80.2, "Gemma": 81.5, "Mixtral": 77.6, "Jamba": 73.5},
    "ARC-C": {"Llama-2 13B": 59.4, "Llama-2 70B": 67.3, "Gemma": 53.2, "Mixtral": 66.0, "Jamba": 64.4},
    "PIQA": {"Llama-2 13B": 80.5, "Llama-2 70B": 82.8, "Gemma": 81.2, "Mixtral": 83.0, "Jamba": 83.2},
    "NQ": {"Llama-2 13B": 37.7, "Llama-2 70B": 46.9, "Gemma": 32.6, "Mixtral": 44.8, "Jamba": 45.9},
    "TruthfulQA": {"Llama-2 13B": 37.4, "Llama-2 70B": 44.9, "Gemma": 44.8, "Mixtral": 46.8, "Jamba": 46.4},
    "BoolQ": {"Llama-2 13B": 81.7, "Llama-2 70B": 85.0, "Gemma": 87.2, "Mixtral": 88.4, "Jamba": 88.2},
    "QuAC": {"Llama-2 13B": 42.7, "Llama-2 70B": 42.4, "Gemma": 39.2, "Mixtral": 40.9, "Jamba": 40.9},
    "GSM8K": {"Llama-2 13B": 34.7, "Llama-2 70B": 55.3, "Gemma": 54.5, "Mixtral": 60.4, "Jamba": 59.9},
    "HumanEval": {"Llama-2 13B": 18.3, "Llama-2 70B": 29.9, "Gemma": 32.3, "Mixtral": 34.8, "Jamba": 29.3},
    "MMLU": {"Llama-2 13B": 54.8, "Llama-2 70B": 69.8, "Gemma": 64.3, "Mixtral": 70.6, "Jamba": 67.4},
    "BBH": {"Llama-2 13B": 39.4, "Llama-2 70B": 51.2, "Gemma": 55.1, "Mixtral": 50.3, "Jamba": 45.4},
}
t2 = {}
for b, row in T2.items():
    n = N_.get(b)
    ent = {"n": n, "values": row}
    if n:
        pj = row["Jamba"] / 100
        ent["jamba_wilson95_pct"] = [round(100 * x, 2) for x in wilson(pj, n)]
        for other in ("Mixtral", "Llama-2 70B"):
            z, se = zdiff(pj, row[other] / 100, n)
            ent[f"jamba_minus_{other}"] = {"diff_pp": round(row["Jamba"] - row[other], 2), "se_pp": round(100 * se, 2), "z": round(z, 2)}
    t2[b] = ent
sig_low = [b for b, e in t2.items() if "jamba_minus_Mixtral" in e and e["jamba_minus_Mixtral"]["z"] < -1.96]
sig_high = [b for b, e in t2.items() if "jamba_minus_Mixtral" in e and e["jamba_minus_Mixtral"]["z"] > 1.96]
within = [b for b, e in t2.items() if "jamba_minus_Mixtral" in e and abs(e["jamba_minus_Mixtral"]["z"]) <= 1.96]
R["V6_table2_vs_mixtral"] = {"per_benchmark": t2, "jamba_significantly_lower_than_Mixtral": sig_low, "jamba_significantly_higher": sig_high, "within_1.96se": within,
                             "note": "독립 이항 근사의 SE(평가셋 표본 오차만). 훈련 시드 분산은 포함하지 않는다. QuAC는 F1이라 제외."}

# 표 2 기준선 값의 출처 대조: 논문 값이 공개된 원 논문의 표와 같은지 (손으로 옮긴 값)
pub = {
    "Mixtral": {  # Mixtral 논문(2401.04088) Table 2(0-shot 위주)와 Table 3
        "MMLU": ("T2", 70.6), "HellaSwag": ("T3 10-shot", 86.7), "WinoGrande": ("T3 5-shot", 81.2), "PIQA": ("T2", 83.6),
        "ARC-E": ("T2", 83.1), "ARC-C": ("T2", 59.7), "NQ": ("T2", 30.6), "HumanEval": ("T2", 40.2), "GSM8K": ("T3 5-shot", 58.4),
    },
    "Llama-2 13B": {  # Gemma 논문(2403.08295) Table 6의 Llama-2 13B 열, Llama 2 논문 Table 3
        "MMLU": ("Gemma T6", 54.8), "HellaSwag": ("Gemma T6 0-shot", 80.7), "PIQA": ("Gemma T6", 80.5), "WinoGrande": ("Gemma T6 partial", 72.8),
        "ARC-E": ("Gemma T6", 77.3), "ARC-C": ("Gemma T6", 49.4), "NQ": ("Gemma T6 5-shot", 31.2), "HumanEval": ("Gemma T6", 18.3),
        "GSM8K": ("Gemma T6 maj@1", 28.7), "BBH": ("Gemma T6", 39.4), "BoolQ": ("Gemma T6 0-shot", 81.7),
    },
    "Llama-2 70B": {  # Llama 2 논문 Table 4
        "MMLU": ("Llama2 T4", 68.9), "HumanEval": ("Llama2 T4", 29.9), "BBH": ("Llama2 T4", 51.2), "GSM8K": ("Llama2 T4 8-shot", 56.8), "NQ": ("Llama2 T4 1-shot", 33.0),
    },
    "Gemma": {  # Gemma 논문 Table 6의 Gemma 7B 열
        "MMLU": ("Gemma T6", 64.3), "HellaSwag": ("Gemma T6 0-shot", 81.2), "PIQA": ("Gemma T6", 81.2), "WinoGrande": ("Gemma T6 partial", 72.3),
        "ARC-E": ("Gemma T6", 81.5), "ARC-C": ("Gemma T6", 53.2), "NQ": ("Gemma T6 5-shot", 23.0), "HumanEval": ("Gemma T6", 32.3),
        "GSM8K": ("Gemma T6 maj@1", 46.4), "BBH": ("Gemma T6", 55.1), "BoolQ": ("Gemma T6 0-shot", 83.2),
    },
}
prov = {}
for model, d in pub.items():
    match, diff = [], []
    for b, (src, val) in d.items():
        jv = T2[b][model]
        (match if abs(jv - val) < 0.05 else diff).append({"bench": b, "jamba_table": jv, "published": val, "source": src, "delta": round(jv - val, 2)})
    prov[model] = {"match_0.05": match, "differ": diff}
R["V6_table2_provenance"] = prov

# 표 3
t3 = {"Mixtral": [0.42, 0.46, 0.29, 0.58, 0.42], "Jamba": [0.44, 0.44, 0.30, 0.60, 0.40]}
names = ["LongFQA", "CUAD", "NarrativeQA", "NQ", "SFiction"]
R["V6_table3"] = {
    "avg_recomputed": {k: float(np.mean(v)) for k, v in t3.items()},
    "avg_paper": {"Mixtral": 0.43, "Jamba": 0.44},
    "diff_per_dataset": {n: round(j - m, 2) for n, j, m in zip(names, t3["Jamba"], t3["Mixtral"])},
    "n_jamba_better": int(sum(j > m for j, m in zip(t3["Jamba"], t3["Mixtral"]))),
    "avg_diff": float(np.mean(t3["Jamba"]) - np.mean(t3["Mixtral"])),
    "note": "각 데이터셋의 문항 수와 시드·샘플링은 논문에 없다. 평균 차 0.002는 표기 정밀도(0.01) 아래다.",
}

# 표 4, 5, 7, 8: 절제 (평가셋 표본 오차 기준)
def cmp_rows(name, rows, pairs, benches):
    out = {}
    for a, b in pairs:
        o = {}
        for bn in benches:
            pa, pb = rows[a][bn], rows[b][bn]
            n = N_[bn]
            z, se = zdiff(pa / 100, pb / 100, n)
            o[bn] = {"diff_pp": round(pa - pb, 2), "se_pp": round(100 * se, 2), "z": round(z, 2)}
        out[f"{a} - {b}"] = o
    return out

T4 = {
    "Attention": {"HellaSwag": 62.4, "WinoGrande": 59.6, "NQ": 14.5, "OLLM": 36.4, "C4": -0.543, "Books": -0.659, "Code": -0.331},
    "Mamba": {"HellaSwag": 62.6, "WinoGrande": 59.4, "NQ": 14.5, "OLLM": 36.1, "C4": -0.543, "Books": -0.661, "Code": -0.334},
    "Jamba 1:3": {"HellaSwag": 65.1, "WinoGrande": 61.7, "NQ": 16.5, "OLLM": 37.2, "C4": -0.533, "Books": -0.649, "Code": -0.321},
    "Jamba 1:7": {"HellaSwag": 65.1, "WinoGrande": 61.7, "NQ": 16.0, "OLLM": 37.2, "C4": -0.533, "Books": -0.650, "Code": -0.321},
}
T5 = {
    "Attention": {"HellaSwag": 60.4, "WinoGrande": 59.7, "NQ": 13.7, "OLLM": 36.1, "C4": -0.555, "Books": -0.666, "Code": -0.347},
    "Mamba": {"HellaSwag": 60.2, "WinoGrande": 55.8, "NQ": 14.0, "OLLM": 35.3, "C4": -0.554, "Books": -0.667, "Code": -0.355},
    "Jamba 1:7": {"HellaSwag": 62.5, "WinoGrande": 58.8, "NQ": 15.4, "OLLM": 36.6, "C4": -0.547, "Books": -0.658, "Code": -0.340},
}
T7 = {
    "Jamba (no MoE)": {"HellaSwag": 62.5, "WinoGrande": 58.8, "NQ": 15.4, "OLLM": 36.6, "C4": -0.547, "Books": -0.658, "Code": -0.340},
    "Jamba+MoE": {"HellaSwag": 66.0, "WinoGrande": 61.2, "NQ": 18.9, "OLLM": 38.1, "C4": -0.534, "Books": -0.645, "Code": -0.326},
}
T8 = {
    "Jamba (no PE)": {"HellaSwag": 71.5, "WinoGrande": 64.2, "ARC-C": 40.7, "NarrativeQA": 50.5, "NQ": 22.2, "BoolQ": 68.9, "OLLM": 39.6, "C4": -0.516, "Books": -0.623, "Code": -0.299},
    "Jamba+RoPE": {"HellaSwag": 71.8, "WinoGrande": 65.5, "ARC-C": 40.4, "NarrativeQA": 46.2, "NQ": 22.2, "BoolQ": 67.9, "OLLM": 40.1, "C4": -0.516, "Books": -0.623, "Code": -0.299},
}
B3 = ["HellaSwag", "WinoGrande", "NQ"]
R["V6_ablations"] = {
    "table4_1.3B_250B": cmp_rows("T4", T4, [("Jamba 1:7", "Attention"), ("Jamba 1:7", "Mamba"), ("Attention", "Mamba"), ("Jamba 1:3", "Jamba 1:7")], B3),
    "table5_7B_50B": cmp_rows("T5", T5, [("Jamba 1:7", "Attention"), ("Jamba 1:7", "Mamba"), ("Attention", "Mamba")], B3),
    "table7_MoE": cmp_rows("T7", T7, [("Jamba+MoE", "Jamba (no MoE)")], B3),
    "table8_PE": cmp_rows("T8", T8, [("Jamba+RoPE", "Jamba (no PE)")], ["HellaSwag", "WinoGrande", "ARC-C", "NQ", "BoolQ"]),
    "table8_identical_cells": [k for k in ("NQ", "C4", "Books", "Code") if T8["Jamba (no PE)"][k] == T8["Jamba+RoPE"][k]],
    "table4_identical_1to3_vs_1to7": [k for k in T4["Jamba 1:3"] if T4["Jamba 1:3"][k] == T4["Jamba 1:7"][k]],
    "same_family_spread_proxy_pp": {
        "T4 1:3 vs 1:7 최대 |차|(HellaSwag, Wino, NQ)": max(abs(T4["Jamba 1:3"][k] - T4["Jamba 1:7"][k]) for k in B3),
        "T8 no-PE vs RoPE 최대 |차|(HellaSwag, Wino, ARC-C, NQ, BoolQ)": max(abs(T8["Jamba (no PE)"][k] - T8["Jamba+RoPE"][k]) for k in ("HellaSwag", "WinoGrande", "ARC-C", "NQ", "BoolQ")),
        "T8 NarrativeQA(F1)": abs(T8["Jamba (no PE)"]["NarrativeQA"] - T8["Jamba+RoPE"]["NarrativeQA"]),
    },
    "logprob_diffs": {
        "T4 Jamba-Attention (C4,Books,Code)": [round(T4["Jamba 1:7"][k] - T4["Attention"][k], 3) for k in ("C4", "Books", "Code")],
        "T5 Jamba-Attention": [round(T5["Jamba 1:7"][k] - T5["Attention"][k], 3) for k in ("C4", "Books", "Code")],
        "T5 Mamba-Attention": [round(T5["Mamba"][k] - T5["Attention"][k], 3) for k in ("C4", "Books", "Code")],
        "T7 MoE-noMoE": [round(T7["Jamba+MoE"][k] - T7["Jamba (no MoE)"][k], 3) for k in ("C4", "Books", "Code")],
    },
}

# 표 4·8에서 서로 다른 두 모델의 칸이 소수점까지 같은 우연의 확률 (두 모델의 정답 수 차 ~ N(0, d*n), 반올림 폭 안)
def p_same(n, scale_pct, d):
    half = 0.05 / 100 * n if scale_pct else 0.0005 * n  # 표기 0.1%p 단위의 반올림 폭에 해당하는 문항 수
    sd = math.sqrt(d * n)
    return math.erf(half / (sd * math.sqrt(2)))
R["V6_coincidence"] = {
    "assumption": "두 모델이 문항의 d 비율에서 서로 다른 답을 내고 정답 수 차이가 N(0, d*n)을 따른다고 가정. 표기 반올림(0.05%p) 안에 드는 확률",
    "T4 HellaSwag(n=10042)": {f"d={d}": p_same(10042, True, d) for d in (0.1, 0.2)},
    "T4 WinoGrande(n=1267)": {f"d={d}": p_same(1267, True, d) for d in (0.1, 0.2)},
    "T8 NQ(n=3610)": {f"d={d}": p_same(3610, True, d) for d in (0.1, 0.2)},
    "T4 HellaSwag와 WinoGrande가 모두 같을 확률": {f"d={d}": p_same(10042, True, d) * p_same(1267, True, d) for d in (0.1, 0.2)},
}

# 표 6
t6 = {"Attention": {"IMDB": 84.1, "QuAC": 27.9, "NarrativeQA": 45.8}, "Mamba": {"IMDB": 48.8, "QuAC": 20.2, "NarrativeQA": 27.7}, "Attention-Mamba": {"IMDB": 90.9, "QuAC": 26.6, "NarrativeQA": 43.7}}
n_imdb = N_["IMDB"]
R["V6_table6"] = {
    "imdb_n": n_imdb,
    "imdb_wilson95_pct": {k: [round(100 * x, 2) for x in wilson(v["IMDB"] / 100, n_imdb)] for k, v in t6.items()},
    "imdb_mamba_vs_chance_50": {"p": 0.488, "z_vs_0.5": (0.488 - 0.5) / math.sqrt(0.25 / n_imdb)},
    "hybrid_minus_attention_pp": {k: round(t6["Attention-Mamba"][k] - t6["Attention"][k], 1) for k in t6["Attention"]},
    "imdb_hybrid_minus_attention": dict(zip(("diff_pp", "se_pp", "z"), (lambda z, se: (6.8, round(100 * se, 3), round(z, 1)))(*zdiff(0.909, 0.841, n_imdb)))),
    "note": "IMDB는 이진 분류이므로 48.8%는 무작위 수준이다. QuAC·NarrativeQA는 F1이고 문항 수와 부분집합이 논문에 없다.",
}

# ---------------------------------------------------------------- V7 파라미터 맞춤 점검
def dense_hybrid_params(width_h, inter, layers, n_attn, kvh=8, nh=32):
    hd = width_h // nh
    a = width_h * nh * hd + 2 * width_h * kvh * hd + nh * hd * width_h
    dm = 2 * width_h
    m = width_h * 2 * dm + dm * DC + dm + dm * (DTR + 2 * DS) + DTR * dm + dm + dm * DS + dm + dm * width_h
    mlp_ = 3 * width_h * inter
    return layers * mlp_ + n_attn * a + (layers - n_attn) * m
cmp7 = {
    "pure_attention(32 attn)": dense_hybrid_params(H, I, 32, 32),
    "hybrid_1to7(4 attn)": dense_hybrid_params(H, I, 32, 4),
    "pure_mamba(0 attn)": dense_hybrid_params(H, I, 32, 0),
}
R["V7_param_parity"] = {
    "same_width_and_depth_params_without_embedding": cmp7,
    "pure_mamba_over_attention": cmp7["pure_mamba(0 attn)"] / cmp7["pure_attention(32 attn)"],
    "hybrid_over_attention": cmp7["hybrid_1to7(4 attn)"] / cmp7["pure_attention(32 attn)"],
    "note": "출시 모델의 폭·깊이로 센 예시. 논문은 절제 모델의 폭, 깊이, MLP 크기, 파라미터 수를 적지 않아 '1.3B', '7B' 표기가 같은 파라미터 수를 뜻하는지 확인할 수 없다.",
}

# ---------------------------------------------------------------- V8 NIAH(그림 4)
M = np.array(FIG["fig4_niah_score_est"])
lens = ["2K", "4K", "8K", "32K", "128K", "256K"]
depths = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
R["V8_niah"] = {
    "cells": int(M.size), "grid": "11 depths x 6 lengths", "lengths": lens, "depths_pct": depths,
    "col_mean": {l: round(float(M[:, j].mean()), 3) for j, l in enumerate(lens)},
    "col_min": {l: round(float(M[:, j].min()), 3) for j, l in enumerate(lens)},
    "overall_mean": round(float(M.mean()), 3),
    "n_cells_ge_0.99": int((M >= 0.99).sum()),
    "n_cells_lt_0.9": int((M < 0.9).sum()),
    "col_256K_by_depth": {str(d): round(float(M[i, 5]), 2) for i, d in enumerate(depths)},
    "note": "PDF의 히트맵 칸 색을 색 막대로 되돌린 추정값(±0.02). 칸마다 시행 수는 논문에 없다.",
}

# ---------------------------------------------------------------- V9 라우터 가중치(코드 대조 D5): 전체 softmax 뒤 top-2를 재정규화하지 않음
rng = np.random.default_rng(0)
lg = rng.standard_normal((4096, E))
sm = np.exp(lg - lg.max(1, keepdims=True)); sm /= sm.sum(1, keepdims=True)
top = np.sort(sm, axis=1)[:, -TOPK:]
mass = top.sum(1)
R["V9_router_mass"] = {
    "setting": "표준정규 로짓 4096행 x 16 전문가, 시드 0 (작은 무작위 텐서, 학습 아님)",
    "unnormalized_top2_mass_mean": float(mass.mean()), "min": float(mass.min()), "max": float(mass.max()),
    "lower_bound_2_over_16": TOPK / E,
    "renormalized_top2_mass": 1.0,
    "note": "Jamba(HF 구현)는 선택된 가중치의 합이 1보다 작다(재정규화 없음). Mixtral식 top-2 재정규화는 합이 1.",
}

out = HERE / "jamba_checks_results.json"
out.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
print("wrote", out, f"{out.stat().st_size/1e3:.0f} KB")
