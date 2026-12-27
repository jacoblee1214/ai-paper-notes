"""Nemotron-H (arXiv:2504.03624v4) 산술·표 재계산 검산.

numpy 없이 표준 라이브러리만 쓴다(순수 산술, CPU, 1초 미만). 모델 추론·학습·시뮬레이션은 하지 않는다.
입력: ../repo/hf*/config.json (HF 공개 설정, 각 1.5 KB), ../data/*.json (비교 모델 설정).
실행: python3 -I analysis/nemotron_checks.py   (저장소의 논문 폴더에서)
출력: analysis/nemotron_checks_results.json
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load(p):
    with open(os.path.join(ROOT, p)) as f:
        return json.load(f)


GIB = 2 ** 30
R = {}

# ---------------------------------------------------------------- A. 층 구성
CFG = {"8B": load("repo/hf8b/config.json"), "47B": load("repo/hf47b/config.json"),
       "56B": load("repo/hf56b/config.json")}
# HF safetensors 헤더 메타데이터의 총 파라미터 수(huggingface.co/api/models/..., 2026-12-27, 가중치는 받지 않음)
HF_TOTAL = {"8B": 8100852736, "47B": 46791554816, "56B": 56324350464}


def counts(pat):
    return {"M": pat.count("M"), "attn": pat.count("*"), "ffn": pat.count("-"), "total": len(pat)}


layout = {}
for k, c in CFG.items():
    p = c["hybrid_override_pattern"]
    cn = counts(p)
    assert cn["total"] == c["num_hidden_layers"]
    attn_pos = [i for i, ch in enumerate(p) if ch == "*"]
    layout[k] = {
        **cn,
        "attn_fraction": cn["attn"] / cn["total"],
        "first_is_mamba": p[0] == "M",
        "last_is_ffn": p[-1] == "-",
        "attn_always_followed_by_ffn": all(p[i + 1] == "-" for i in attn_pos),
        "attn_positions_0idx": attn_pos,
        "adjacent_MM": sum(1 for i in range(len(p) - 1) if p[i] == p[i + 1] == "M"),
        "adjacent_FFN_FFN": sum(1 for i in range(len(p) - 1) if p[i] == p[i + 1] == "-"),
        "pattern": p,
        "last4": p[-4:],
        "first4": p[:4],
    }
# 그림 2의 구성(3x[M F] + n x [M A F M F M F M F M F] + 1x[M F])을 문자열로 만들어 HF 패턴과 대조
for k, n in (("8B", 4), ("56B", 10)):
    fig = "M-" * 3 + "M*-M-M-M-M-" * n + "M-"
    layout[k]["figure2_equals_hf_pattern"] = fig == CFG[k]["hybrid_override_pattern"]
# 논문 §3.3 "84번째 층(7번째 attention)" 주장: 0 기준 인덱스 84는 몇 번째 attention인가
a56 = layout["56B"]["attn_positions_0idx"]
layout["56B"]["paper_claim_84th_is_7th_attn"] = {
    "0idx_84_is_attention": 84 in a56, "its_ordinal_1based": (a56.index(84) + 1) if 84 in a56 else None,
    "paper_listed_important_layers_40_51_62_73_are_attn": all(x in a56 for x in (40, 51, 62, 73))}
# 47B에서 논문이 말한 5/44/49, FFN 30720
layout["47B"]["paper_counts_match"] = (layout["47B"]["attn"], layout["47B"]["M"], layout["47B"]["ffn"]) == (5, 44, 49)
layout["47B"]["intermediate_size"] = CFG["47B"]["intermediate_size"]
R["layout"] = layout

# ---------------------------------------------------------------- B. 파라미터 수
def mamba_params(c):
    h = c["hidden_size"]
    di = c["mamba_num_heads"] * c["mamba_head_dim"]
    g, n, nh, ck = c["n_groups"], c["ssm_state_size"], c["mamba_num_heads"], c["conv_kernel"]
    conv_dim = di + 2 * g * n
    in_proj = h * (di + conv_dim + nh)
    conv = conv_dim * ck + (conv_dim if c["use_conv_bias"] else 0)
    out_proj = di * h
    small = 3 * nh + di  # dt_bias, A_log, D, gated-RMSNorm weight
    return {"in_proj": in_proj, "conv": conv, "out_proj": out_proj, "small": small,
            "total": in_proj + conv + out_proj + small, "d_inner": di, "conv_dim": conv_dim}


def attn_params(c):
    h, nq, nkv, hd = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["attention_head_dim"]
    return h * nq * hd + 2 * h * nkv * hd + nq * hd * h


def ffn_params(c):
    return 2 * c["hidden_size"] * c["intermediate_size"]  # up, down (제곱 ReLU, 게이트 없음)


params = {}
for k, c in CFG.items():
    h, v = c["hidden_size"], c["vocab_size"]
    L = layout[k]
    mp, ap, fp = mamba_params(c), attn_params(c), ffn_params(c)
    norms = c["num_hidden_layers"] * h + h  # 블록별 사전 RMSNorm + 최종 norm
    emb = 2 * v * h  # 입력 임베딩 + 출력 층(분리)
    tot = L["M"] * mp["total"] + L["attn"] * ap + L["ffn"] * fp + norms + emb
    params[k] = {
        "computed_total": tot, "hf_header_total": HF_TOTAL[k], "diff": tot - HF_TOTAL[k],
        "mamba_per_layer": mp["total"], "attn_per_layer": ap, "ffn_per_layer": fp,
        "share": {"mamba": L["M"] * mp["total"] / tot, "attn": L["attn"] * ap / tot,
                  "ffn": L["ffn"] * fp / tot, "embed": emb / tot},
    }
R["params"] = params
# 논문 §3.5의 47B 구성(attention 5, Mamba 44, FFN 49)이 맞다면 총 파라미터는 얼마여야 하는가
_c = CFG["47B"]
_alt = 44 * mamba_params(_c)["total"] + 5 * attn_params(_c) + 49 * ffn_params(_c) + 99 * _c["hidden_size"] + 2 * _c["vocab_size"] * _c["hidden_size"]
R["params"]["47B_if_paper_counts_5_44_49"] = {"total": _alt, "hf_header_total": HF_TOTAL["47B"], "diff": _alt - HF_TOTAL["47B"],
    "released_counts_attn_M_ffn": [layout["47B"]["attn"], layout["47B"]["M"], layout["47B"]["ffn"]],
    "note": "공개 설정의 5/45/48에서 총합이 헤더와 정확히 일치하고, 논문의 5/44/49는 일치하지 않는다"}

# 56B -> 47B 파라미터 감소 분해(논문 §3.5)
c56, c47 = CFG["56B"], CFG["47B"]
mp = mamba_params(c56)["total"]
ap = attn_params(c56)
removed_attn = (layout["56B"]["attn"] - layout["47B"]["attn"]) * ap
removed_mamba = (layout["56B"]["M"] - layout["47B"]["M"]) * mp
removed_ffn_layers = (layout["56B"]["ffn"] - layout["47B"]["ffn"]) * ffn_params(c56)
width_cut = layout["47B"]["ffn"] * 2 * c56["hidden_size"] * (c56["intermediate_size"] - c47["intermediate_size"])
R["prune_decomposition"] = {
    "removed_attn_params": removed_attn, "removed_mamba_params": removed_mamba,
    "removed_ffn_layer_params": removed_ffn_layers, "ffn_width_cut_params": width_cut,
    "sum": removed_attn + removed_mamba + removed_ffn_layers + width_cut,
    "actual_diff_hf": HF_TOTAL["56B"] - HF_TOTAL["47B"],
    "attn_layers_kept_fraction": layout["47B"]["attn"] / layout["56B"]["attn"],
    "mamba_layers_kept_fraction": layout["47B"]["M"] / layout["56B"]["M"],
    "ffn_layers_kept_fraction": layout["47B"]["ffn"] / layout["56B"]["ffn"],
}

# Nemotron-T-8B(32 Transformer 층, d=4096, 32/8 head, FFN 21504, 어휘는 H와 같다고 가정)
c8 = CFG["8B"]
t_attn = 4096 * 4096 + 2 * 4096 * 8 * 128 + 4096 * 4096
t_ffn = 2 * 4096 * 21504
t_total = 32 * (t_attn + t_ffn) + 2 * c8["vocab_size"] * 4096 + 65 * 4096
R["nemotron_T_8B"] = {"params": t_total, "vs_H8B_ratio": t_total / HF_TOTAL["8B"],
                      "note": "어휘 131072 가정(논문은 T의 어휘를 적지 않음), RoPE는 파라미터 없음"}

# ---------------------------------------------------------------- C. 캐시 크기
OTHER = {
    "Qwen2.5-72B": {**load("data/Qwen_Qwen2.5-72B.json"), "hf_total": 72706203648},
    "Llama-3.1-70B": {**load("data/NousResearch_Meta-Llama-3.1-70B.json"), "hf_total": 70553706496},
    "Qwen2.5-7B": {**load("data/Qwen_Qwen2.5-7B.json"), "hf_total": 7615616512},
    "Llama-3.1-8B": {**load("data/NousResearch_Meta-Llama-3.1-8B.json"), "hf_total": 8030261248},
    # HF 설정을 받지 못해(NousResearch 405B 404) Llama 3 논문 표 3의 값을 적는다: 126층, d 16384, 128 head, KV 8
    "Llama-3.1-405B": {"hidden_size": 16384, "num_hidden_layers": 126, "num_attention_heads": 128,
                       "num_key_value_heads": 8, "hf_total": 405_000_000_000, "source": "Llama 3 논문 표 3(기억, 설정 파일 미확인)"},
}
for m, c in OTHER.items():
    c["head_dim"] = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]


def kv_elems_per_token(layers, kv_heads, head_dim):
    return 2 * layers * kv_heads * head_dim


def nh_cache(k, L, kv_bytes=2, ssm_bytes=2, conv_bytes=2):
    c = CFG[k]
    lay = layout[k]
    mp = mamba_params(c)
    kv = lay["attn"] * 2 * c["num_key_value_heads"] * c["attention_head_dim"] * L * kv_bytes
    ssm = lay["M"] * mp["d_inner"] * c["ssm_state_size"] * ssm_bytes
    conv = lay["M"] * mp["conv_dim"] * (c["conv_kernel"] - 1) * conv_bytes
    return {"kv": kv, "ssm": ssm, "conv": conv, "total": kv + ssm + conv}


def dense_cache(m, L, kv_bytes=2):
    c = OTHER[m]
    return kv_elems_per_token(c["num_hidden_layers"], c["num_key_value_heads"], c["head_dim"]) * L * kv_bytes


cache = {"kv_elems_per_token": {}, "per_seq_GiB_at_L": {}}
for k in CFG:
    cache["kv_elems_per_token"][f"NemotronH-{k}"] = kv_elems_per_token(layout[k]["attn"], CFG[k]["num_key_value_heads"], CFG[k]["attention_head_dim"])
for m, c in OTHER.items():
    cache["kv_elems_per_token"][m] = kv_elems_per_token(c["num_hidden_layers"], c["num_key_value_heads"], c["head_dim"])
for L in (8192, 65536 + 512, 131072, 1048576):
    row = {}
    for k in CFG:
        b2 = nh_cache(k, L, 2, 2)
        b4 = nh_cache(k, L, 2, 4)
        row[f"NemotronH-{k}"] = {"kv_GiB": b2["kv"] / GIB, "ssm_bf16_GiB": b2["ssm"] / GIB,
                                 "ssm_fp32_GiB": b4["ssm"] / GIB, "total_bf16state_GiB": b2["total"] / GIB,
                                 "total_fp32state_GiB": b4["total"] / GIB}
    for m in OTHER:
        row[m] = {"kv_GiB": dense_cache(m, L) / GIB}
    cache["per_seq_GiB_at_L"][str(L)] = row
# KV와 SSM 상태가 같아지는 길이(attention KV 원소 수 = Mamba 상태 원소 수)
cross = {}
for k in CFG:
    c = CFG[k]
    ssm_el = layout[k]["M"] * mamba_params(c)["d_inner"] * c["ssm_state_size"]
    kv_el_tok = cache["kv_elems_per_token"][f"NemotronH-{k}"]
    cross[k] = {"ssm_elems": ssm_el, "kv_elems_per_token": kv_el_tok, "crossover_tokens": ssm_el / kv_el_tok}
cache["kv_equals_ssm_tokens"] = cross
base = cache["kv_elems_per_token"]
cache["kv_ratio_vs_NH56B"] = {m: base[m] / base["NemotronH-56B"] for m in OTHER}
cache["kv_ratio_vs_NH8B"] = {m: base[m] / base["NemotronH-8B"] for m in ("Qwen2.5-7B", "Llama-3.1-8B")}
R["cache"] = cache

# ---------------------------------------------------------------- D. FP4 메모리 산술(§1, §3)
# NVFP4식 블록 스케일: 원소 4비트 + 16개마다 FP8 스케일 1개 = 4.5비트/파라미터(가정). 논문은 정밀 형식을 적지 않음.
def fp4_bytes(n, bits=4.5):
    return n * bits / 8


fp = {}
for bits in (4.0, 4.5):
    fp[f"56B_weights_GiB_at_{bits}bit"] = fp4_bytes(HF_TOTAL["56B"], bits) / GIB
    fp[f"47B_weights_GiB_at_{bits}bit"] = fp4_bytes(HF_TOTAL["47B"], bits) / GIB
fp["paper_56B_weights_GiB"] = 29.5
fp["paper_leftover_GiB_on_32GiB"] = 2.5
# 56B 잔여 2.5 GiB로 담을 수 있는 최대 문맥(KV를 형식별로)
L56 = layout["56B"]
for name, kvb in (("bf16", 2.0), ("fp8", 1.0), ("fp4_4.5bit", 4.5 / 8), ("fp4_4bit", 0.5)):
    per_tok = L56["attn"] * 2 * 8 * 128 * kvb
    fp[f"56B_max_ctx_tokens_in_2.5GiB_kv_{name}"] = 2.5 * GIB / per_tok
# 47B: 1M 토큰 문맥에서 가중치 + KV + SSM 상태가 31.7 GiB 이하가 되는 KV 형식
L47 = layout["47B"]
c47 = CFG["47B"]
ssm47 = L47["M"] * mamba_params(c47)["d_inner"] * c47["ssm_state_size"]
for ctx_name, ctx in (("1e6", 1_000_000), ("2^20", 1 << 20)):
    for wbits in (4.0, 4.5):
        w = fp4_bytes(HF_TOTAL["47B"], wbits)
        room = 31.7 * GIB - w
        for sbytes in (2, 4):
            room_kv = room - ssm47 * sbytes
            per_tok_el = L47["attn"] * 2 * c47["num_key_value_heads"] * c47["attention_head_dim"]
            max_bytes_per_el = room_kv / (per_tok_el * ctx)
            fp[f"47B_ctx{ctx_name}_w{wbits}bit_ssm{sbytes}B_max_kv_bits_per_element"] = max_bytes_per_el * 8
fp["47B_total_GiB_if_kv_bf16_1e6_w4.5_ssm_bf16"] = (fp4_bytes(HF_TOTAL["47B"], 4.5) + ssm47 * 2 +
        L47["attn"] * 2 * 8 * 128 * 1_000_000 * 2) / GIB
fp["47B_total_GiB_if_kv_fp8_1e6_w4.5_ssm_bf16"] = (fp4_bytes(HF_TOTAL["47B"], 4.5) + ssm47 * 2 +
        L47["attn"] * 2 * 8 * 128 * 1_000_000 * 1) / GIB
fp["47B_total_GiB_if_kv_fp4_1e6_w4.5_ssm_bf16"] = (fp4_bytes(HF_TOTAL["47B"], 4.5) + ssm47 * 2 +
        L47["attn"] * 2 * 8 * 128 * 1_000_000 * 4.5 / 8) / GIB
R["fp4_memory"] = fp

# ---------------------------------------------------------------- E. 처리량 roofline(메모리 대역폭 상한 추정)
# 가정(논문에 없음): H100 80GB(사용 가능 90%), HBM 3.35 TB/s, 디코딩 한 스텝은 가중치 한 번 + 배치 전체 캐시를 읽는다,
# 평균 문맥 길이 = 65536 입력 + 512(출력 1024의 평균), 연산·통신·커널 비효율은 무시한다.
MEM, BW = 80e9 * 0.9, 3.35e12
LEN = 65536 + 512


def nh_weights(k, wbytes):
    return HF_TOTAL[k] * wbytes


def roof(W, C, g):
    cap = g * MEM - W
    if cap < C:
        return None
    B = int(cap // C)
    step = (W + B * C) / (g * BW)
    return {"batch": B, "tok_per_s_per_gpu": B / step / g, "g": g}


def best_g(W, C, gs=(1, 2, 4, 8, 16, 32)):
    for g in gs:
        r = roof(W, C, g)
        if r and r["batch"] >= 8:  # 배치 8 이상이 되는 최소 GPU 수
            return r
    return None


def sweep(model_cache_W, gs=(2, 4, 8, 16)):
    return {g: roof(*model_cache_W, g) for g in gs}


models = {}
for wb_name, wb in (("bf16", 2.0), ("fp8", 1.0)):
    for k in ("56B", "47B"):
        W = nh_weights(k, wb)
        for sb in (2, 4):
            models[f"NH-{k}|w={wb_name}|ssm={'bf16' if sb == 2 else 'fp32'}"] = (W, nh_cache(k, LEN, 2, sb, sb)["total"])
for m in ("Qwen2.5-72B", "Llama-3.1-70B", "Llama-3.1-405B"):
    for wb_name, wb in (("bf16", 2.0), ("fp8", 1.0)):
        models[f"{m}|w={wb_name}"] = (OTHER[m]["hf_total"] * wb, dense_cache(m, LEN))
roof_out = {}
for name, (W, C) in models.items():
    roof_out[name] = {"weights_GB": W / 1e9, "cache_per_seq_GB": C / 1e9,
                      "g=8": roof(W, C, 8), "g=16": roof(W, C, 16), "min_g_batch>=8": best_g(W, C)}


def ratio(a, b, key):
    ra, rb = roof_out[a][key], roof_out[b][key]
    if not ra or not rb:
        return None
    return ra["tok_per_s_per_gpu"] / rb["tok_per_s_per_gpu"]


compare = {}
for key in ("g=8", "min_g_batch>=8"):
    compare[key] = {}
    for wb in ("bf16", "fp8"):
        for sb in ("bf16", "fp32"):
            a, b = f"NH-56B|w={wb}|ssm={sb}", f"Qwen2.5-72B|w={wb}"
            compare[key][f"56B/Qwen72B w={wb} ssm={sb} (논문 2.4x)"] = ratio(a, b, key)
            compare[key][f"56B/Llama70B w={wb} ssm={sb} (논문 2.4x)"] = ratio(a, f"Llama-3.1-70B|w={wb}", key)
            compare[key][f"47B/Qwen72B w={wb} ssm={sb} (논문 2.9x)"] = ratio(f"NH-47B|w={wb}|ssm={sb}", b, key)
            compare[key][f"47B/56B w={wb} ssm={sb} (논문 1.2x)"] = ratio(f"NH-47B|w={wb}|ssm={sb}", a, key)
            compare[key][f"56B/405B w={wb} ssm={sb} (논문 19.6x)"] = ratio(a, f"Llama-3.1-405B|w={wb}", key)
R["roofline"] = {"assumptions": {"gpu_mem_usable_GB": MEM / 1e9, "bw_TBps": BW / 1e12, "avg_context": LEN,
                                 "note": "논문은 GPU 수, 가중치 정밀도, KV 정밀도를 적지 않음. 상한 추정이며 측정값이 아님"},
                 "models": roof_out, "ratios": compare}
# 8B 쪽(그림 7: Qwen-7B 1.8x, Llama-8B 3x)
m8 = {}
for k, W, C in (("NH-8B", nh_weights("8B", 2.0), nh_cache("8B", LEN, 2, 2, 2)["total"]),
                ("NH-8B_ssm_fp32", nh_weights("8B", 2.0), nh_cache("8B", LEN, 2, 4, 4)["total"]),
                ("Qwen2.5-7B", OTHER["Qwen2.5-7B"]["hf_total"] * 2.0, dense_cache("Qwen2.5-7B", LEN)),
                ("Llama-3.1-8B", OTHER["Llama-3.1-8B"]["hf_total"] * 2.0, dense_cache("Llama-3.1-8B", LEN))):
    m8[k] = {"weights_GB": W / 1e9, "cache_per_seq_GB": C / 1e9, "g=1": roof(W, C, 1)}
R["roofline_8B"] = {"models": m8, "ratios": {
    "8B/Qwen7B (논문 1.8x, 상태 bf16)": m8["NH-8B"]["g=1"]["tok_per_s_per_gpu"] / m8["Qwen2.5-7B"]["g=1"]["tok_per_s_per_gpu"],
    "8B/Llama8B (논문 3x, 상태 bf16)": m8["NH-8B"]["g=1"]["tok_per_s_per_gpu"] / m8["Llama-3.1-8B"]["g=1"]["tok_per_s_per_gpu"],
    "8B/Qwen7B (상태 fp32)": m8["NH-8B_ssm_fp32"]["g=1"]["tok_per_s_per_gpu"] / m8["Qwen2.5-7B"]["g=1"]["tok_per_s_per_gpu"],
    "8B/Llama8B (상태 fp32)": m8["NH-8B_ssm_fp32"]["g=1"]["tok_per_s_per_gpu"] / m8["Llama-3.1-8B"]["g=1"]["tok_per_s_per_gpu"]}}

# ---------------------------------------------------------------- F. 벤치마크 표 재계산
T4 = {  # 56B, 47B, Qwen72B, Llama70B, DSV3(이탤릭=보고값), Llama405B(보고값)
    "MMLU-Pro": (60.5, 61.8, 58.8, 51.3, 64.4, 52.8), "MMLU": (84.2, 83.6, 86.1, 78.8, 87.1, 84.4),
    "GSM8k": (93.7, 93.3, 90.9, 83.9, 89.3, 83.5), "MATH": (59.4, 57.4, 64.6, 42.9, 61.6, 49.0),
    "MATH-L5": (35.2, 34.1, 41.2, 21.1, None, None), "MMLU-STEM": (80.6, 79.8, 84.9, 70.5, None, None),
    "HumanEval": (60.4, 61.0, 56.7, 57.3, 65.2, 54.9), "HumanEval+": (54.3, 56.1, 50.0, 52.4, None, None),
    "MBPP": (77.8, 75.9, 78.2, 70.0, 75.4, 68.4), "MBPP+": (67.2, 65.6, 71.7, 66.9, None, None),
    "ARC-C": (95.0, 94.6, 95.8, 93.0, 95.3, 95.3), "Hellaswag": (89.0, 87.9, 87.6, 88.1, 88.9, 89.2),
    "Winogrande": (84.5, 83.9, 84.4, 85.6, 84.9, 85.2), "PIQA": (85.0, 83.9, 83.6, 84.1, 84.7, 85.9),
    "OBQA": (48.6, 48.8, 46.2, 47.6, None, None),
    "MATH-R1": (87.8, None, 73.9, 38.7, None, None), "MATH-L5-R1": (74.8, None, 53.2, 16.7, None, None),
}
T5 = {  # H8B, T8B, Qwen7B, Llama8B, Gemma3-12B
    "MMLU-Pro": (44.0, 41.4, 48.3, 35.9, 45.3), "MMLU": (72.8, 73.2, 74.2, 65.3, 74.5),
    "GSM8k": (87.1, 89.0, 83.3, 55.5, 74.1), "MATH": (46.5, 46.7, 49.8, 19.5, 42.1),
    "MATH-L5": (22.9, 25.8, 24.6, 5.6, 17.5), "MMLU-STEM": (65.4, 65.6, 71.2, 56.3, None),
    "HumanEval": (58.5, 59.8, 56.7, 37.8, 46.3), "HumanEval+": (55.5, 53.0, 48.8, 31.7, 34.1),
    "MBPP": (65.4, 63.4, 69.3, 57.2, 64.6), "MBPP+": (59.5, 61.4, 65.3, 51.6, 59.0),
    "ARC-C": (88.7, 88.3, 89.2, 80.4, None), "Hellaswag": (83.2, 82.5, 80.3, 82.3, 84.2),
    "Winogrande": (80.5, 78.8, 76.1, 78.1, 74.3), "PIQA": (82.2, 82.0, 80.1, 81.0, 81.8),
    "OBQA": (47.2, 44.8, 47.0, 45.4, None),
}
# 벤치마크 정의상 문항 수(논문에 없음. lm-evaluation-harness·원 데이터셋 기본 분할 기준의 외부 지식, 가정).
NQ = {"MMLU-Pro": 12032, "MMLU": 14042, "GSM8k": 1319, "MATH": 5000, "MATH-L5": 1324, "MMLU-STEM": 3153,
      "HumanEval": 164, "HumanEval+": 164, "MBPP": 257, "MBPP+": 378, "ARC-C": 1172, "Hellaswag": 10042,
      "Winogrande": 1267, "PIQA": 1838, "OBQA": 500, "MATH-R1": 5000, "MATH-L5-R1": 1324}


def wilson(p, n, z=1.96):
    p = p / 100.0
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def diff_stats(a, b, n, d_assumed=(0.10, 0.20)):
    """두 정확도 a, b(%)의 차이. 짝 없음(독립 표본) 표준오차는 상한이고, 짝지은 경우 불일치율 d로 SE=sqrt(d/n)."""
    pa, pb = a / 100, b / 100
    se_unp = math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n) * 100
    out = {"diff": round(a - b, 2), "se_unpaired": round(se_unp, 2), "z_unpaired": round((a - b) / se_unp, 2)}
    for d in d_assumed:
        se_p = math.sqrt(d / n) * 100
        out[f"z_paired_d{int(d*100)}"] = round((a - b) / se_p, 2)
    return out


def sig_class(a, b, n):
    s = diff_stats(a, b, n)
    zu, zp = abs(s["z_unpaired"]), abs(s["z_paired_d10"])
    if zu >= 1.96:
        return "독립 표본 기준에서도 유의"
    if zp >= 1.96:
        return "짝지음(불일치율 10%) 가정에서만 유의"
    return "두 가정 모두 표본 오차 안"


tab4 = {}
win = {"NH56": 0, "Qwen72": 0, "Llama70": 0}
for t, row in T4.items():
    nh, qw, ll = row[0], row[2], row[3]
    best = max(nh, qw, ll)
    who = "NH56" if nh == best else ("Qwen72" if qw == best else "Llama70")
    win[who] += 1
    ent = {"NH56": nh, "Qwen72": qw, "Llama70": ll, "winner": who, "n_items(가정)": NQ[t],
           "wilson95_NH56": [round(x, 1) for x in wilson(nh, NQ[t])],
           "NH56-Qwen72": diff_stats(nh, qw, NQ[t]), "class_vs_Qwen": sig_class(nh, qw, NQ[t]),
           "NH56-Llama70": diff_stats(nh, ll, NQ[t]), "class_vs_Llama": sig_class(nh, ll, NQ[t])}
    if row[1] is not None:
        ent["NH47-NH56"] = diff_stats(row[1], nh, NQ[t])
        ent["class_47_vs_56"] = sig_class(row[1], nh, NQ[t])
    tab4[t] = ent
# 56B가 Llama70B를 이기는 과제 수
beats_llama = sum(1 for r in T4.values() if r[0] > r[3])
# DS-V3, 405B와의 비교
vs_ds = [t for t, r in T4.items() if r[4] is not None and r[0] > r[4]]
vs_405 = [t for t, r in T4.items() if r[5] is not None and r[0] > r[5]]
sig = {"vs_Qwen72": {"NH_sig_higher": [], "Qwen_sig_higher": [], "within": []},
       "vs_Llama70": {"NH_sig_higher": [], "Llama_sig_higher": [], "within": []}}
for t, e in tab4.items():
    for key, cls, other in (("vs_Qwen72", "class_vs_Qwen", "Qwen_sig_higher"), ("vs_Llama70", "class_vs_Llama", "Llama_sig_higher")):
        d = e["NH56-Qwen72" if key == "vs_Qwen72" else "NH56-Llama70"]
        if e[cls] == "두 가정 모두 표본 오차 안":
            sig[key]["within"].append(t)
        else:
            sig[key]["NH_sig_higher" if d["diff"] > 0 else other].append(t)
R["table4"] = {"per_task": tab4, "paper_claim_wins_9_7_1": win, "beats_llama_count": beats_llama,
               "paper_claim_16_of_17": beats_llama, "tasks_beating_DSV3": vs_ds, "n_beating_DSV3": len(vs_ds),
               "tasks_beating_405B": vs_405, "n_beating_405B": len(vs_405), "n_overlap_DSV3": sum(1 for r in T4.values() if r[4] is not None),
               "significance_summary": sig,
               "independent_benchmark_note": "17개 '과제'에는 MATH 계열 4행(MATH, L5, R1, L5-R1), MMLU와 MMLU-STEM, HumanEval/+, MBPP/+ 같은 중복·부분집합이 있어 독립 벤치마크는 약 10개"}

tab5 = {}
h_hi, t_hi, ties = [], [], []
w3 = {"NH8": 0, "Qwen7": 0, "Llama8": 0}
for t, row in T5.items():
    h, tt, q, l = row[0], row[1], row[2], row[3]
    if h > tt:
        h_hi.append(t)
    elif tt > h:
        t_hi.append(t)
    else:
        ties.append(t)
    best = max(h, q, l)
    w3["NH8" if h == best else ("Qwen7" if q == best else "Llama8")] += 1
    tab5[t] = {"H8-T8": diff_stats(h, tt, NQ[t]), "class_H_vs_T": sig_class(h, tt, NQ[t]),
               "H8-Qwen7": diff_stats(h, q, NQ[t]), "class_H_vs_Qwen7": sig_class(h, q, NQ[t])}
gt1 = [t for t, r in T5.items() if r[0] - r[1] > 1]
lt1 = [t for t, r in T5.items() if r[1] - r[0] > 1]
mid = [t for t, r in T5.items() if abs(r[0] - r[1]) <= 1]
n_sig_unp = sum(1 for e in tab5.values() if e["class_H_vs_T"] == "독립 표본 기준에서도 유의")
n_sig_any = sum(1 for e in tab5.values() if e["class_H_vs_T"] != "두 가정 모두 표본 오차 안")
# 부호 검정(양측, H 높음 대 T 높음)
def sign_test_p(k, n):
    # 양측 이항 검정 p = min(1, 2*P(X<=min(k, n-k)))
    m = min(k, n - k)
    s = sum(math.comb(n, i) for i in range(0, m + 1)) / 2 ** n
    return min(1.0, 2 * s)


R["table5"] = {"per_task": tab5, "H_higher": h_hi, "T_higher": t_hi, "ties": ties,
               "n_H_higher": len(h_hi), "n_T_higher": len(t_hi), "paper_claim": "7/15 higher, 4 within one point",
               "H_gt_by_more_than_1": gt1, "T_gt_by_more_than_1": lt1, "within_1pt": mid,
               "n_sig_unpaired": n_sig_unp, "n_sig_any_assumption": n_sig_any,
               "sign_test_p": sign_test_p(len(h_hi), len(h_hi) + len(t_hi)),
               "wins_among_NH8_Qwen7_Llama8": w3, "paper_claim_wins_7_8_0": "7, 8, 0"}

# ---------------------------------------------------------------- G. Table 6, 토큰 산술, 학습 산술
T6 = {"56B": {"MMLU": 84.2, "Commonsense": 67.6, "GSM8k": 91.4, "Code": 67.0, "AVG": 70.6},
      "c1_pre": {"MMLU": 81.5, "Commonsense": 64.2, "GSM8k": 67.9, "Code": 52.0, "AVG": 63.3},
      "c1_post": {"MMLU": 83.7, "Commonsense": 66.6, "GSM8k": 89.2, "Code": 64.9, "AVG": 69.3},
      "c2_pre": {"MMLU": 80.8, "Commonsense": 63.8, "GSM8k": 60.7, "Code": 52.7, "AVG": 62.1},
      "c2_post": {"MMLU": 83.2, "Commonsense": 67.2, "GSM8k": 91.1, "Code": 64.6, "AVG": 69.6},
      "c3_pre": {"MMLU": 81.3, "Commonsense": 64.5, "GSM8k": 19.5, "Code": 23.0, "AVG": 53.7},
      "c3_post": {"MMLU": 83.6, "Commonsense": 66.8, "GSM8k": 90.5, "Code": 64.9, "AVG": 69.5}}
pre = [T6["c1_pre"]["AVG"], T6["c2_pre"]["AVG"], T6["c3_pre"]["AVG"]]
post = [T6["c1_post"]["AVG"], T6["c2_post"]["AVG"], T6["c3_post"]["AVG"]]


def spearman3(a, b):
    ra = [sorted(a, reverse=True).index(x) + 1 for x in a]
    rb = [sorted(b, reverse=True).index(x) + 1 for x in b]
    n = len(a)
    return 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1))


mean4 = {k: round(sum(v[x] for x in ("MMLU", "Commonsense", "GSM8k", "Code")) / 4, 2) for k, v in T6.items()}
# 후보 간 GSM8k 차이 대비 표본 오차(n=1319)
gsm_se = math.sqrt(0.9 * 0.1 / 1319) * 100
R["table6"] = {"avg_pre": pre, "avg_post": post, "spearman_rank_pre_vs_post": spearman3(pre, post),
               "post_spread": max(post) - min(post), "gap_best_post_to_parent": T6["56B"]["AVG"] - max(post),
               "mean_of_4_rows(참고)": mean4, "avg_column_equals_mean_of_rows": False,
               "gsm8k_se_at_90pct_n1319": gsm_se,
               "note": "AVERAGE 열은 표의 4행 평균과 다르다(과제 집합이 다르다고 표 캡션이 적음). 56B 열의 상식 평균 67.6은 표 4의 5과제 평균과도 다르다"}
t4_cs = [95.0, 89.0, 84.5, 85.0, 48.6]
R["table6"]["table4_commonsense_mean_56B"] = sum(t4_cs) / 5

R["tokens"] = {
    "pretrain_56B": 20e12, "pretrain_8B": 15e12, "distill_final": 63e9, "short_distill_each": 7e9,
    "ratio_20T_over_63B": 20e12 / 63e9, "ratio_20T_over_63B_plus_3x7B": 20e12 / (63e9 + 3 * 7e9),
    "ratio_20T_over_63B_plus_7B_total": 20e12 / (63e9 + 7e9), "paper_claim": "roughly 300x fewer tokens",
}
bt = 768 * 8192
R["training"] = {
    "tokens_per_batch": bt, "paper_tokens_per_batch": 6291456,
    "steps_56B": 20e12 / bt, "steps_8B": 15e12 / bt,
    "warmup_steps_56B": 25e9 / bt, "warmup_steps_8B": 8.3e9 / bt,
    "gpus_TP8_x_DP768": 8 * 768, "paper_gpus": 6144,
    "phase2_start_tokens_56B": 0.6 * 20e12, "phase2_start_tokens_8B": 0.6 * 15e12, "phase3_start_8B": 0.8 * 15e12,
}
n_eff56 = HF_TOTAL["56B"] - CFG["56B"]["vocab_size"] * CFG["56B"]["hidden_size"]  # 입력 임베딩 제외
fl56 = 6 * n_eff56 * 20e12
R["training"]["flops_6ND_56B"] = fl56
R["training"]["flops_6ND_8B"] = 6 * (HF_TOTAL["8B"] - CFG["8B"]["vocab_size"] * CFG["8B"]["hidden_size"]) * 15e12
R["training"]["days_on_6144_H100_at_MFU"] = {
    f"bf16_peak989T_mfu{int(m*100)}": fl56 / (6144 * 989e12 * m) / 86400 for m in (0.3, 0.4, 0.5)}
R["training"]["note"] = "논문은 학습 시간·MFU를 적지 않는다. 6ND는 어텐션과 SSM 비선형 연산을 무시한 근사"
# 데이터 표 합계
R["data_tables"] = {
    "table2_sum_B": 554 + 505 + 2026 + 896 + 403 + 1536 + 336,
    "table2_nonsynthetic_B": 554 + 505 + 2026 + 896 + 403, "table2_synthetic_B": 1536 + 336,
    "table2_pct_sum": 8.8 + 8.1 + 32.4 + 14.3 + 6.4 + 24.6 + 5.4,
    "table3_low_synth_B": 336.3, "table3_high_synth_B": 372.9 + 499.5 + 157.6 + 303.6 + 203.2,
    "table3_total_synth_B": 336.3 + 372.9 + 499.5 + 157.6 + 303.6 + 203.2,
    "table2_High_raw_B": 554, "table3_High_raw_B": 451.3,
    "sft_style_tokens_B": 174 + 35 + 21, "paper_sft_style_B": 230,
}
# FP8 적용 범위(§2.3)
l56 = layout["56B"]
mp56 = mamba_params(CFG["56B"])
lin_mamba = (mp56["in_proj"] + mp56["out_proj"])
per = {"mamba": lin_mamba, "attn": attn_params(CFG["56B"]), "ffn": ffn_params(CFG["56B"])}
p56 = CFG["56B"]["hybrid_override_pattern"]
bf16_idx = set(range(4)) | set(range(len(p56) - 4, len(p56)))
tot_lin = sum(per[{"M": "mamba", "*": "attn", "-": "ffn"}[ch]] for ch in p56)
bf16_lin = sum(per[{"M": "mamba", "*": "attn", "-": "ffn"}[p56[i]]] for i in bf16_idx)
ffn_attn_only = sum(per[{"M": "mamba", "*": "attn", "-": "ffn"}[ch]] for ch in p56 if ch != "M")
fp8_scope = {"first4": p56[:4], "last4": p56[-4:],
             "bf16_fraction_of_layer_linear_params_if_all_linears_fp8_except_first_last4": bf16_lin / tot_lin,
             "fp8_fraction_if_mamba_proj_also_fp8": 1 - bf16_lin / tot_lin,
             "fp8_fraction_if_only_ffn_and_attn_fp8": sum(per[{"M": "mamba", "*": "attn", "-": "ffn"}[p56[i]]] for i in range(len(p56))
                                                         if i not in bf16_idx and p56[i] != "M") / tot_lin,
             "mamba_share_of_layer_linear_params": sum(lin_mamba for ch in p56 if ch == "M") / tot_lin}
R["fp8_scope"] = fp8_scope

# ---------------------------------------------------------------- H. 추론·VLM 표의 표본 크기 감각
T11 = {  # 47B 추론, Llama-Nemotron Super, Qwen3-32B
    "AIME25": (54.2, 53.0, 55.8, 30), "MATH500": (96.2, 96.6, 91.4, 500), "GPQA-D": (65.7, 65.1, 65.2, 198)}
t11 = {}
for t, (nh, ln, qw, n) in T11.items():
    se = math.sqrt(0.5 * 0.5 / n) * 100 if t != "MATH500" else math.sqrt(0.96 * 0.04 / n) * 100
    t11[t] = {"NH47_reason": nh, "LlamaNemo49": ln, "Qwen3_32B": qw, "n(가정)": n, "se_single_pct": round(se, 2),
              "diff_vs_Llama": round(nh - ln, 2), "diff_over_se_unpaired": round((nh - ln) / (se * math.sqrt(2)), 2)}
R["table11_noise"] = {"rows": t11, "note": "n은 벤치마크 정의상 문항 수(가정), AIME25는 30문항이라 1점 차이는 0.3문항, 표본 추출 횟수는 논문에 없음"}
VL = {"MMMU": (51.3, 44.8, 51.1, 900), "MathVista": (62.5, 61.7, 63.8, 1000), "ChartQA": (84.8, 85.4, 84.9, 2500),
      "AI2D": (89.6, 90.9, 91.0, 3088), "TextVQA": (76.2, 76.4, 76.1, 5000), "RealWorldQA": (62.2, 60.9, 60.6, 765),
      "DocVQA": (90.6, 91.3, 91.2, 5349)}
vl = {}
for t, (h, l, q, n) in VL.items():
    vl[t] = {"NH8B_VLM": h, "VLM_Llama": l, "VLM_Qwen": q, "n(가정)": n, "vs_Llama": diff_stats(h, l, n), "vs_Qwen": diff_stats(h, q, n)}
R["table7_vlm"] = vl

# 47B - 56B 평균 차이(표 4의 15개 공통 과제)
d4756 = [r[1] - r[0] for r in T4.values() if r[1] is not None]
R["table4"]["mean_47B_minus_56B"] = sum(d4756) / len(d4756)
R["table4"]["n_tasks_47B_vs_56B"] = len(d4756)
R["table4"]["n_47B_lower"] = sum(1 for x in d4756 if x < 0)

# 표 7, 8, 11, 12 서술 대조
T7 = {"MMMU": (51.3, 44.8, 51.1), "MathVista": (62.5, 61.7, 63.8), "ChartQA": (84.8, 85.4, 84.9), "AI2D": (89.6, 90.9, 91.0),
      "OCRBench": (840, 847, 836), "TextVQA": (76.2, 76.4, 76.1), "RealWorldQA": (62.2, 60.9, 60.6), "DocVQA": (90.6, 91.3, 91.2)}
T8 = {"MMMU": (63.6, 65.1, 62.6), "MathVista": (70.7, 70.5, 66.7), "ChartQA": (89.4, 88.9, 86.0), "AI2D": (94.7, 94.9, 94.2),
      "OCRBench": (862, 869, 853), "TextVQA": (81.1, 83.5, 82.1), "RealWorldQA": (68.4, 71.4, 69.7), "DocVQA": (93.2, 92.0, 92.6)}
R["vlm_counts"] = {
    "8B_vs_Llama_wins": sum(1 for v in T7.values() if v[0] > v[1]), "8B_vs_Qwen_wins": sum(1 for v in T7.values() if v[0] > v[2]),
    "56B_vs_Qwen72_wins": sum(1 for v in T8.values() if v[0] > v[1]), "56B_vs_NVLM_wins": sum(1 for v in T8.values() if v[0] > v[2]),
    "n_tasks": 8}
T11F = {"AIME25": (54.2, 53.0, 55.8), "MATH500": (96.2, 96.6, 91.4), "GPQA-D": (65.7, 65.1, 65.2), "MBPP": (91.8, 90.2, 95.5),
        "MBPP_PLUS": (79.9, 75.1, 81.5), "LCB": (50.2, 41.2, 64.2), "BFCL": (72.9, 72.7, 71.3), "IFEVAL-Prompt": (84.5, 81.8, 83.9),
        "IFEVAL-Instruction": (89.7, 87.4, 88.6), "Arena Hard": (85.0, 85.0, 93.8)}
NONCODING = ["AIME25", "MATH500", "GPQA-D", "BFCL", "IFEVAL-Prompt", "IFEVAL-Instruction", "Arena Hard"]
R["table11_claims"] = {
    "paper_claim": "outperforms Qwen3 32B on all non-coding benchmarks",
    "non_coding_where_Qwen3_higher": [t for t in NONCODING if T11F[t][2] > T11F[t][0]],
    "non_coding_where_NH_higher": [t for t in NONCODING if T11F[t][0] > T11F[t][2]],
    "vs_LlamaNemotronSuper_NH_lower": [t for t, v in T11F.items() if v[0] < v[1]],
    "vs_LlamaNemotronSuper_equal": [t for t, v in T11F.items() if v[0] == v[1]]}
T11FP8 = {"47B": {"AIME25": (54.2, 54.2), "MATH500": (96.2, 96.8), "GPQA-D": (65.7, 64.6), "MBPP": (91.8, 91.9), "MBPP_PLUS": (79.9, 79.9),
                  "LCB": (50.2, 53.4), "BFCL": (72.9, 73.2), "IFEVAL-Prompt": (84.5, 84.5), "IFEVAL-Instruction": (89.7, 89.6), "Arena Hard": (85.0, 80.5)},
          "8B": {"AIME25": (51.7, 46.7), "MATH500": (94.0, 94.0), "GPQA-D": (55.1, 54.5), "MBPP": (86.0, 86.2), "MBPP_PLUS": (74.1, 73.3),
                 "LCB": (49.5, 44.8), "BFCL": (68.8, 70.6), "IFEVAL-Prompt": (71.4, 71.5), "IFEVAL-Instruction": (79.6, 79.9)}}
R["table11_claims"]["fp8_minus_bf16"] = {k: {t: round(b - a, 1) for t, (a, b) in v.items()} for k, v in T11FP8.items()}
R["table11_claims"]["fp8_mean_change"] = {k: sum(b - a for a, b in v.values()) / len(v) for k, v in T11FP8.items()}

out = os.path.join(HERE, "nemotron_checks_results.json")
with open(out, "w") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, default=float)
print("wrote", out, os.path.getsize(out), "bytes")
