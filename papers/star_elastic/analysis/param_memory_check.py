"""Star Elastic 중첩 하위 모델의 파라미터 수·메모리 재계산 (CPU, 수 초).

입력: 공개 BF16 체크포인트의 config.json 값(논문 부록 표 6의 임베딩·MoE FFN 차원과 일치)과
zero_shot_slicing.py가 하는 일(임베딩 차원 h와 라우티드 전문가 FFN 차원 f만 자름, 공유 전문가 3712와
Mamba·어텐션 내부 차원은 그대로)을 그대로 따른다. 출력: param_memory_results.json
"""
import json

# config.json (nvidia/NVIDIA-Nemotron-Labs-3-Elastic-30B-A3B-BF16)
V = 131072; PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
N_MAMBA_HEADS, MAMBA_HD, N_GROUPS, D_STATE, CONV_K = 64, 64, 8, 128, 4
N_HEADS, N_KV, HD = 32, 2, 128
N_EXP, TOPK, SHARED_F = 128, 6, 3712
D_INNER = N_MAMBA_HEADS * MAMBA_HD  # 4096

def count(h, f):
    nM, nE, nA = PATTERN.count("M"), PATTERN.count("E"), PATTERN.count("*")
    conv_ch = D_INNER + 2 * N_GROUPS * D_STATE
    mamba = (h * (2 * D_INNER + 2 * N_GROUPS * D_STATE + N_MAMBA_HEADS)   # in_proj
             + conv_ch * CONV_K + conv_ch                                    # conv1d w+b
             + 3 * N_MAMBA_HEADS + D_INNER                                   # A_log, D, dt_bias, 게이트 norm
             + D_INNER * h + h)                                              # out_proj, 블록 norm
    attn = h * (N_HEADS * HD) + 2 * h * (N_KV * HD) + (N_HEADS * HD) * h + h
    moe_gate = N_EXP * h + N_EXP                                             # router + 보정 bias
    routed_one = 2 * h * f                                                   # relu2: up, down 두 행렬
    shared = 2 * h * SHARED_F
    moe_nonexp = moe_gate + shared + h
    emb = V * h; head = V * h; final_norm = h
    total = (nM * mamba + nA * attn + nE * (moe_nonexp + N_EXP * routed_one) + emb + head + final_norm)
    # 토큰당 활성: 전문가는 TOPK/N_EXP, 임베딩 조회는 행 하나(= 0)지만 논문 표기 "A"는 임베딩·lm_head 포함인지 확인
    active_core = (nM * mamba + nA * attn + nE * (moe_nonexp + TOPK * routed_one) + final_norm)
    return dict(total=total, active_no_emb=active_core + head, active_with_both_emb=active_core + head + emb,
                mamba_layer=mamba, attn_layer=attn, moe_layer=moe_nonexp + N_EXP * routed_one,
                nM=nM, nE=nE, nA=nA)

official_total_30b = 31_577_937_344   # HF safetensors 헤더의 BF16 파라미터 수(체크포인트)
paper_mem_gb = {"30B": 58.9, "23B": 44.0, "12B": 23.2}   # 논문 표 3, 5 (BF16)
paper_names = {"30B": (2688, 1856, 3.6), "23B": (2304, 1600, 2.8), "12B": (1920, 960, 2.0)}

out = {"official_total_30b_from_safetensors": official_total_30b, "variants": {}}
for name, (h, f, a_paper) in paper_names.items():
    c = count(h, f)
    bf16 = c["total"] * 2
    out["variants"][name] = dict(
        hidden=h, moe_ffn=f, total_params=c["total"], total_B=round(c["total"] / 1e9, 3),
        active_params_incl_head=c["active_no_emb"], active_B_incl_head=round(c["active_no_emb"] / 1e9, 3),
        active_B_incl_head_and_embed=round(c["active_with_both_emb"] / 1e9, 3), paper_active_B=a_paper,
        bf16_GB_decimal=round(bf16 / 1e9, 2), bf16_GiB=round(bf16 / 2**30, 2), paper_bf16_mem=paper_mem_gb[name],
        ratio_to_30b_total=None)
t30 = out["variants"]["30B"]["total_params"]
for n in out["variants"]:
    out["variants"][n]["ratio_to_30b_total"] = round(out["variants"][n]["total_params"] / t30, 4)
out["check_30b_vs_official_diff"] = t30 - official_total_30b
out["layers"] = {k: count(2688, 1856)[k] for k in ("nM", "nE", "nA")}

# 메모리: 중첩(최대 하나) 대 따로
sep = sum(out["variants"][n]["bf16_GiB"] for n in out["variants"])
nested = out["variants"]["30B"]["bf16_GiB"]
out["memory"] = dict(
    separate_sum_GiB=round(sep, 2), nested_GiB=nested, ratio=round(sep / nested, 3),
    paper_separate=126.1, paper_nested=58.9, paper_ratio=round(126.1 / 58.9, 3),
    paper_table3_sum_check=round(58.9 + 44.0 + 23.2, 1),
    ratio_30_23_12_of_30=[round(paper_mem_gb[n] / 58.9, 3) for n in paper_mem_gb])
# FP8·NVFP4 표 5: 30B BF16 대비 비율
t5 = {"BF16": (58.9, 44.0, 23.2), "FP8": (31.4, 23.7, 13.0), "NVFP4": (18.7, 14.1, 8.0)}
out["table5_ratio_vs_bf16"] = {k: [round(v[i] / t5["BF16"][i], 3) for i in range(3)] for k, v in t5.items()}
# 공개 NVFP4 체크포인트 헤더: 18.24B개 원소(F8·U8 포함) → 바이트
nvfp4_bytes = 19_369_577_621 - 1_000_000  # 파일 총합(대략); 정확 값은 크기 목록 합계
out["official_checkpoint_sizes_GB_decimal"] = dict(bf16_total_files=63.18, nvfp4_total_files=19.37,
    bf16_params_x2=round(official_total_30b * 2 / 1e9, 2))
# 슬라이스가 건드리지 않는 것(코드 대조): 전문가 수, Mamba·어텐션 헤드, 공유 전문가 FFN
out["unchanged_by_slicing"] = dict(experts=N_EXP, mamba_heads=N_MAMBA_HEADS, attn_heads=N_HEADS, shared_ffn=SHARED_F)
# 레이어별 비중
c30 = count(2688, 1856)
out["param_share_30b"] = dict(
    routed_experts=round(c30["nE"] * N_EXP * 2 * 2688 * 1856 / c30["total"], 4),
    embed_plus_head=round(2 * V * 2688 / c30["total"], 4))
# FLOPs(토큰당 디코드, 곱셈-덧셈 2 FLOP/파라미터, 어텐션·SSM 상태 갱신 제외): 활성 파라미터에 비례
out["decode_matmul_flops_per_token"] = {n: 2 * out["variants"][n]["active_params_incl_head"] for n in out["variants"]}
out["flops_ratio_vs_30b"] = {n: round(out["variants"][n]["active_params_incl_head"] / out["variants"]["30B"]["active_params_incl_head"], 3) for n in out["variants"]}
# 디코드는 메모리 대역폭 지배: 토큰당 읽는 가중치 바이트 (배치 1, 전문가 6/128만 읽는다고 가정)
out["bytes_read_per_token_bf16_B1"] = {n: 2 * out["variants"][n]["active_params_incl_head"] for n in out["variants"]}
# 논문 표 2 속도 향상(1.8x, 2.4x)과 활성 파라미터비
out["table2_speedup_vs_active_ratio"] = {"23B": (1.8, round(1 / out["flops_ratio_vs_30b"]["23B"], 3)),
                                          "12B": (2.4, round(1 / out["flops_ratio_vs_30b"]["12B"], 3))}
json.dump(out, open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), "param_memory_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
