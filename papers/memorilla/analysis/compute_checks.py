"""Memorilla 계산량 검산: 학습 파라미터 수, 기준선 파라미터 수, KV 캐시 크기, 지연 27배.

모델 구성값은 Qwen3-8B 공개 설정(hidden 4096, 36층, 헤드 32, KV 헤드 8, head_dim 128, 중간 12288, vocab 151936)을
쓴다. 이 값은 이 폴더에서 설정 파일을 받아 확인한 것이 아니라, 논문의 "토큰당 144 KiB" 와 맞는지로만 점검했다.
순수 파이썬이며 가중치를 읽지 않는다. 결과는 compute_checks_results.json.
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("compute_checks_results.json")


def memory_module_params(he, hl, k=16, layers=2, ffn_mult=4):
    mha = 4 * he * he + 4 * he            # in_proj 3 he^2 + 3 he, out_proj he^2 + he
    ln = 2 * he
    ffn = he * (ffn_mult * he) + ffn_mult * he + (ffn_mult * he) * he + he
    parts = {
        "memory_queries": k * he,
        "query_cond_attn": mha,
        "query_cond_norm": ln,
        "doc_norm": ln,
        "cross_attn_blocks": layers * (ln + mha + ln + ffn),  # cross_attn_norm, MHA, ffn_norm, FFN
        "final_layer_norm": ln,
        "projection": he * hl + hl,
    }
    return sum(parts.values()), parts


def main():
    res = {}
    # 1. 학습 파라미터 수 (논문 표 3)
    for name, hl, paper in (("4B decoder", 2560, 190_190_080), ("8B decoder", 4096, 194_123_776)):
        n, parts = memory_module_params(2560, hl)
        res[f"memory_params_{name}"] = {"computed": n, "paper": paper, "match": n == paper, "parts": parts}
    # 2. xRAG 다리 (LayerNorm + 2층 MLP 2560->4096->4096), 논문 27,276,288
    xr = 2 * 2560 + (2560 * 4096 + 4096) + (4096 * 4096 + 4096)
    res["xrag_bridge_params"] = {"computed": xr, "paper": 27_276_288, "match": xr == 27_276_288}
    # 3. LoRA rank 130, Qwen3-4B-Instruct-2507 (hidden 2560, 36층, q 4096, kv 1024, 중간 9728), 모든 선형층
    d, q, kv, inter, L = 2560, 4096, 1024, 9728, 36
    per_layer_r1 = (d + q) + 2 * (d + kv) + (q + d) + 3 * (d + inter)
    lora = 130 * per_layer_r1 * L
    res["lora_r130_params"] = {"computed": lora, "paper": 268.4e6, "match_at_0.1M": abs(lora - 268.4e6) < 0.1e6,
                               "per_layer_r1": per_layer_r1,
                               "note": "q,k,v,o,gate,up,down 7개 모듈 전부에 rank 130을 건 경우와 일치"}
    # 4. KV 캐시와 저장소 비율 (F절)
    h, nl, kvh, hd = 4096, 36, 8, 128
    kv_per_tok = 2 * nl * kvh * hd * 2
    res["kv_bytes_per_token"] = {"computed": kv_per_tok, "KiB": kv_per_tok / 1024, "paper_KiB": 144}
    toks = 50_455
    kv_total = toks * kv_per_tok
    store = 200 * 2560 * 2
    res["pv4_store_vs_kv"] = {"kv_GiB": round(kv_total / 2 ** 30, 2), "store_bytes": store,
                              "ratio": round(kv_total / store), "paper_ratio": 7266, "paper_kv_GiB": 6.9}
    res["bytes_per_document_KB"] = 2560 * 2 / 1000
    res["transfer_fraction_of_latency_pct"] = round(0.060 / 739 * 100, 4)
    # 5. 디코더 파라미터와 FLOPs
    v = 151_936
    attn_p = h * (32 * hd) + 2 * h * (kvh * hd) + (32 * hd) * h
    mlp_p = 3 * h * 12288
    body = nl * (attn_p + mlp_p)
    total = body + 2 * v * h
    res["qwen3_8b_params"] = {"body_B": round(body / 1e9, 3), "total_B_untied": round(total / 1e9, 3)}

    def prefill_flops(t):
        lin = 2 * body * t
        att = 2 * nl * (32 * hd) * t * t   # 인과 마스크 QK^T와 AV, 각 2*T^2/2*d_attn
        return lin, att

    # 6. Table 14 지연 검산
    t14 = {"N1": {"memorilla_ms": 740, "full_ms": 749, "tokens": 250 + 16}, "N512": {"memorilla_ms": 739, "full_ms": 19932, "tokens": 128_064}}
    res["latency_ratio_N512"] = round(t14["N512"]["full_ms"] / t14["N512"]["memorilla_ms"], 2)
    res["latency_ratio_N1"] = round(t14["N1"]["full_ms"] / t14["N1"]["memorilla_ms"], 3)
    res["latency_ratio_N512_including_write_path_one_query"] = round(19932 / (739 + 2588.84), 2)
    res["growth_ms"] = {"full": 19932 - 749, "paper": 19184, "memorilla": 739 - 740, "paper_memorilla": -1.9}
    lin, att = prefill_flops(128_064)
    peak = {"H100_SXM_bf16_dense_TFLOPs": 989, "H100_PCIe_bf16_dense_TFLOPs": 756}
    res["prefill_N512"] = {"tokens": 128_064, "linear_PFLOP": round(lin / 1e15, 2), "attention_PFLOP": round(att / 1e15, 2),
                           "total_PFLOP": round((lin + att) / 1e15, 2)}
    extra_s = (19932 - 739) / 1000
    res["implied_mfu"] = {k: round((lin + att) / (extra_s * v * 1e12), 3) for k, v in peak.items()}
    res["implied_mfu_note"] = "N=512 한 점에서 거꾸로 구한 모델 FLOPs 활용률. HF generate(캐시 미사용 페이징 없음)로서 0.3-0.45는 그럴듯하다"
    # 7. 두 점 보간으로 RAG-k 지연을 추정: t(T) = c0 + a T + b T^2, N=1과 N=512 두 점에 맞춤
    c0 = 739.5
    t1, t2 = 266, 128_064
    y1, y2 = 749 - c0, 19932 - c0
    # a t + b t^2 = y
    b = (y2 / t2 - y1 / t1) / (t2 - t1)
    a = y1 / t1 - b * t1
    res["two_point_fit"] = {"a_ms_per_token": a, "b_ms_per_token2": b, "c0_ms": c0}
    est = {}
    for label, tok in (("RAG-5", 1_250 + 16), ("RAG-50 at N=512", 12_500 + 16), ("MemoRAG-like 9k", 9_254), ("Full N=512", 128_064)):
        extra = a * tok + b * tok * tok
        est[label] = {"tokens": tok, "est_latency_ms": round(c0 + extra), "ratio_vs_memorilla_739ms": round((c0 + extra) / 739, 2)}
    res["rag_latency_estimates"] = est
    res["rag_estimate_caveat"] = "두 점(N=1, N=512)에 맞춘 이차 보간이라 중간 구간은 외삽이다. 토큰 수 1,250과 12,500은 문서 250개 토큰 x 5와 x 50 가정"
    # 8. 분모를 정직하게: 같은 N=512에서 서로 다른 기준선 대비
    res["speedup_summary_N512"] = {"vs_full_128k": round(19932 / 739, 1),
                                   "vs_rag50": est["RAG-50 at N=512"]["ratio_vs_memorilla_739ms"],
                                   "vs_rag5": est["RAG-5"]["ratio_vs_memorilla_739ms"]}
    # 9. 메모리 모듈 읽기 FLOPs (N 문서, K=16, 2블록): K,V 사영이 지배 (캐시 없을 때)
    he = 2560
    def read_flops(n, cache=False):
        kv_proj = 2 * 2 * n * he * he * 2 if not cache else 0   # 블록 2개, K와 V
        attn = 2 * 2 * 16 * n * he * 2                           # 블록 2개, QK와 AV
        fixed = 2 * 16 * (4 * he * he + 2 * he * 4 * he) * 2 + 2 * 16 * he * 4096
        return kv_proj + attn + fixed
    res["memory_read_GFLOP"] = {str(n): round(read_flops(n) / 1e9, 2) for n in (1, 512, 10 ** 6)}
    res["memory_read_GFLOP_with_cache"] = {str(n): round(read_flops(n, True) / 1e9, 3) for n in (512, 10 ** 6)}
    res["memory_read_note"] = "N=512에서 약 32 GFLOP(H100에서 0.05 ms 미만)이라 측정 지연 약 2 ms는 FLOPs가 아니라 커널 호출 지배다. 1e6 문서는 약 53 TFLOP로 B200 정격(약 2 PFLOPs, 밀집 bf16 추정)에서 약 25 ms이고, 저장소 README의 74 ms와 같은 자릿수다. 캐시를 쓰면 0.33 TFLOP이라 FLOPs가 아니라 메모리 읽기가 지배한다"
    # 10. 식 3: 키가 하나(zq)뿐인 교차 어텐션은 softmax 가중치가 항상 1이다. 출력 = out_proj(v_proj(zq))로 슬롯과 무관한 한 벡터이고,
    # q_proj, k_proj의 기울기는 정확히 0이다. 그 파라미터 수는 아래와 같다.
    he = 2560
    dead = 2 * (he * he) + 2 * he
    res["eq3_single_key_dead_params"] = {"params": dead, "fraction_of_190M": round(dead / 190_190_080, 4),
                                         "note": "식 3 query_cond_attn의 Wq, Wk(와 편향). 길이 1 키 softmax=1이라 학습 신호가 없다(해석적 결과, 코드 memory.py 확인)"}
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
