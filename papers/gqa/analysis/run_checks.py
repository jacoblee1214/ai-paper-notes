"""GQA 논문 표·그림 재계산과 공개 config 산술. 학습 없음, 가중치 없음, CPU. 결과는 results.json.
실행: python3 run_checks.py  (수 초)
"""
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as M  # noqa: E402

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
R = {}

# ------------------------------------------------------------------ 논문 Table 1 (그대로 옮김)
COLS = ["CNN", "arXiv", "PubMed", "MediaSum", "MultiNews", "WMT", "TriviaQA"]
T1 = {  # name: (Tinfer s, Average(보고값), [7개 열])
    "MHA-Large": (0.37, 46.0, [42.9, 44.6, 46.2, 35.5, 46.6, 27.7, 78.2]),
    "MHA-XXL": (1.51, 47.2, [43.8, 45.6, 47.5, 36.4, 46.9, 28.4, 81.9]),
    "MQA-XXL": (0.24, 46.6, [43.0, 45.0, 46.9, 36.1, 46.5, 28.5, 81.3]),
    "GQA-8-XXL": (0.28, 47.1, [43.5, 45.4, 47.7, 36.3, 47.2, 28.4, 81.6]),
}
t1 = {}
for name, (t, avg, v) in T1.items():
    a = sum(v) / len(v)
    # 3과제 부분집합(CNN, MultiNews, TriviaQA): 논문 Fig. 5의 표본
    sub = (v[0] + v[4] + v[6]) / 3
    t1[name] = {"avg_recomputed": round(a, 3), "avg_reported": avg, "diff_after_rounding": round(round(a, 1) - avg, 2),
                "sub3_cnn_multinews_trivia": round(sub, 2),
                # 각 열이 +-0.05 안에서 반올림됐다면 평균은 +-0.05 안: 보고 평균이 [a-0.05, a+0.05]와 [avg-0.05, avg+0.05]를 겹치는가
                "reported_avg_feasible_from_rounded_columns": abs(a - avg) <= 0.1 + 1e-9}
R["table1_average"] = t1

x, g, m, l = (T1[k] for k in ("MHA-XXL", "GQA-8-XXL", "MQA-XXL", "MHA-Large"))
R["table1_derived"] = {
    "time_ratio_MHA_XXL_over_MQA": round(x[0] / m[0], 2),
    "time_ratio_GQA8_over_MQA": round(g[0] / m[0], 3),
    "time_ratio_MHA_XXL_over_GQA8": round(x[0] / g[0], 2),
    "gap_closed_by_GQA8_avg": round((g[1] - m[1]) / (x[1] - m[1]), 3),  # 평균(보고값 0.1 단위) 기준
    "gap_closed_by_GQA8_avg_recomputed": round((sum(g[2]) - sum(m[2])) / (sum(x[2]) - sum(m[2])), 3),
    "time_gap_fraction_GQA8": round((g[0] - m[0]) / (x[0] - m[0]), 3),
    "time_gap_fraction_if_linear_in_G": round((8 - 1) / (64 - 1), 3),
    "MQA_vs_MHA_Large": {"time_ratio": round(m[0] / l[0], 2), "avg_gain": round(m[1] - l[1], 2)},
    "per_column_GQA8_minus_MHA_XXL": {c: round(a - b, 1) for c, a, b in zip(COLS, g[2], x[2])},
    "per_column_MQA_minus_MHA_XXL": {c: round(a - b, 1) for c, a, b in zip(COLS, m[2], x[2])},
    "GQA8_beats_MHA_XXL_columns": [c for c, a, b in zip(COLS, g[2], x[2]) if a > b],
}

# ------------------------------------------------------------------ Fig. 3-6 값(그림 픽셀에서 읽은 근사, 오차 약 +-0.05)
FIG5 = {  # 3과제 평균 성능 (T5-XXL, 5% uptraining 등)
    "alpha": [0.0, 0.05, 0.10],
    "MHA": 57.5,
    "GQA": [56.7, 57.4, 57.55],
    "MQA": [53.9, 56.9, 57.15],
}
R["fig5_readings_approx"] = FIG5
R["fig5_vs_table1_at_alpha_0.05"] = {
    "GQA": {"fig5": FIG5["GQA"][1], "table1_sub3": t1["GQA-8-XXL"]["sub3_cnn_multinews_trivia"]},
    "MQA": {"fig5": FIG5["MQA"][1], "table1_sub3": t1["MQA-XXL"]["sub3_cnn_multinews_trivia"]},
    "MHA": {"fig5": FIG5["MHA"], "table1_sub3": t1["MHA-XXL"]["sub3_cnn_multinews_trivia"]},
}
R["fig5_gaps_to_MHA"] = {
    "alpha0": {"GQA": round(FIG5["MHA"] - FIG5["GQA"][0], 2), "MQA": round(FIG5["MHA"] - FIG5["MQA"][0], 2)},
    "alpha0.05": {"GQA": round(FIG5["MHA"] - FIG5["GQA"][1], 2), "MQA": round(FIG5["MHA"] - FIG5["MQA"][1], 2)},
    "alpha0.10": {"GQA": round(FIG5["MHA"] - FIG5["GQA"][2], 2), "MQA": round(FIG5["MHA"] - FIG5["MQA"][2], 2)},
}
FIG4 = {"Mean": 55.55, "First": 55.45, "Random": 55.24}  # T5-Large, MQA, alpha=0.05, 3과제 평균. 축 54.4-55.6로 잘림
R["fig4_readings_approx"] = FIG4
R["fig4_spread"] = {"mean_minus_first": round(FIG4["Mean"] - FIG4["First"], 2),
                    "first_minus_random": round(FIG4["First"] - FIG4["Random"], 2),
                    "note": "막대는 54.4 근처에서 잘린 축. 길이 비는 의미 없음. 단일 실행, 오차 막대 없음"}
FIG6 = {"groups": [1, 4, 8, 16, 32, 64], "t_s": [0.45, 0.45, 0.47, 0.54, 0.76, 2.54], "MHA": 2.54, "MQA": 0.45}
R["fig6_readings_approx"] = FIG6
H = 64
fr = [(t - FIG6["MQA"]) / (FIG6["MHA"] - FIG6["MQA"]) for t in FIG6["t_s"]]
R["fig6_gap_fraction_vs_linear"] = {
    str(G): {"observed": round(f, 3), "linear_in_G": round((G - 1) / (H - 1), 3)} for G, f in zip(FIG6["groups"], fr)
}

# ------------------------------------------------------------------ T5-XXL 디코딩 산술 (공개 config: d_model 4096, d_kv 64, d_ff 10240, 64 head, 디코더 24층, gated-GELU)
d, dkv, dff, Hh, L, V = 4096, 64, 10240, 64, 24, 32128
attn = 4 * d * Hh * dkv
dec_layer = attn + attn + 3 * d * dff      # 자기 attention + 교차 attention + 게이트 FFN
dec_params = L * dec_layer + V * d          # + 출력 임베딩(비묶음)
W_bytes = dec_params * 2                    # bf16
def kv_bytes_per_sample(G, self_len, cross_len=2048):
    # 디코더 매 층: 자기 attention 캐시(self_len 토큰) + 교차 attention K, V(입력 2048 토큰). 둘 다 GQA 적용(§3.1)
    return L * (self_len + cross_len) * 2 * G * dkv * 2
mid = 256  # 출력 512 토큰 중간
rows = {}
for Bsz in (32, 64, 128, 256):
    r = Bsz * kv_bytes_per_sample(Hh, mid) / W_bytes
    rows[Bsz] = {"r_kv_over_w": round(r, 2), "pred_MHA_over_MQA": round((1 + r) / (1 + r / Hh), 2),
                 "pred_GQA8_over_MQA": round((1 + r / 8) / (1 + r / Hh), 3)}
# Table 1의 MHA/MQA 시간비 6.29를 맞추는 r과 배치
ratio = T1["MHA-XXL"][0] / T1["MQA-XXL"][0]
r_cal = (ratio - 1) / (1 - ratio / Hh)
B_cal = r_cal * W_bytes / kv_bytes_per_sample(Hh, mid)
R["t5xxl_decode"] = {
    "decoder_params": dec_params, "weights_GB_bf16": round(W_bytes / 1e9, 2),
    "kv_MB_per_sample_MHA_selfLen256": round(kv_bytes_per_sample(Hh, mid) / 1e6, 1),
    "kv_MB_per_sample_GQA8": round(kv_bytes_per_sample(8, mid) / 1e6, 1),
    "kv_MB_per_sample_MQA": round(kv_bytes_per_sample(1, mid) / 1e6, 1),
    "kv_over_weights_per_sample": round(kv_bytes_per_sample(Hh, mid) / W_bytes, 4),
    "by_batch": rows,
    "calibrated_r_from_table1_ratio": round(r_cal, 2),
    "calibrated_effective_batch": round(B_cal, 1),
    "pred_GQA8_time_s_from_calibration": round(T1["MQA-XXL"][0] * (1 + r_cal / 8) / (1 + r_cal / Hh), 3),
    "observed_GQA8_time_s": T1["GQA-8-XXL"][0],
}
# Fig. 6 대비: (a) G에 선형, (b) 8분할 샤딩(per-chip KV head = max(1, G/8))
a_lin = (FIG6["MHA"] - FIG6["MQA"]) / (Hh - 1)
lin = {G: FIG6["MQA"] + a_lin * (G - 1) for G in FIG6["groups"]}
b_sh = (FIG6["MHA"] - FIG6["MQA"]) / (Hh / 8 - 1)
sh = {G: FIG6["MQA"] + b_sh * (max(1, G / 8) - 1) for G in FIG6["groups"]}
R["fig6_model_comparison"] = {str(G): {"observed": t, "linear_in_G": round(lin[G], 2), "sharded8_max(1,G/8)": round(sh[G], 2)}
                              for G, t in zip(FIG6["groups"], FIG6["t_s"])}

# ------------------------------------------------------------------ 공개 config 산술 (config.json 값만, 가중치 없음)
# 출처: Hugging Face config.json (2026-12-03에 config.json만 받음). hidden, layers, heads, kv_heads, head_dim, ffn, vocab, qkv_bias
CFG = {
    "Llama-2-7B": (4096, 32, 32, 32, 128, 11008, 32000, False),
    "Llama-2-70B": (8192, 80, 64, 8, 128, 28672, 32000, False),
    "Llama-3-8B": (4096, 32, 32, 8, 128, 14336, 128256, False),
    "Llama-3-70B": (8192, 80, 64, 8, 128, 28672, 128256, False),
    "Mistral-7B-v0.1": (4096, 32, 32, 8, 128, 14336, 32000, False),
    "Qwen2.5-7B": (3584, 28, 28, 4, 128, 18944, 152064, True),
    "Qwen2.5-72B": (8192, 80, 64, 8, 128, 29568, 152064, True),
}
GIB = 1024 ** 3
cfg_out = {}
for name, (hid, lay, nh, nkv, dh, ffn, voc, bias) in CFG.items():
    P = {k: M.llama_style_params(hid, lay, nh, kv, dh, ffn, voc, bias) for k, kv in (("actual", nkv), ("mha", nh), ("mqa", 1))}
    per_tok = {k: M.kv_cache_elems_per_token(lay, kv, dh) * 2 for k, kv in (("actual", nkv), ("mha", nh), ("mqa", 1))}  # bf16 바이트
    row = {"hidden": hid, "layers": lay, "q_heads": nh, "kv_heads": nkv, "params_actual": P["actual"],
           "params_if_MHA": P["mha"], "params_if_MQA": P["mqa"],
           "kv_bytes_per_token": per_tok, "kv_reduction_vs_MHA": nh // nkv,
           "kv_GiB_at_32k_tokens": {k: round(v * 32768 / GIB, 3) for k, v in per_tok.items()},
           "kv_GiB_at_4k_tokens": {k: round(v * 4096 / GIB, 3) for k, v in per_tok.items()}}
    W = P["actual"] * 2
    row["weights_GiB_bf16"] = round(W / GIB, 2)
    # 길이 L, 배치 B에서 KV가 가중치와 같아지는 지점과 디코딩 한 걸음의 시간비(대역폭 모델)
    steps = {}
    for Bsz, Lc in ((1, 4096), (32, 4096), (32, 32768)):
        r = {k: Bsz * Lc * per_tok[k] / (P["actual"] * 2) for k in per_tok}
        t = {k: 1 + r[k] for k in r}
        steps[f"B{Bsz}_L{Lc}"] = {"kv_over_weights": {k: round(v, 3) for k, v in r.items()},
                                  "step_time_MHA_over_actual": round(t["mha"] / t["actual"], 2),
                                  "step_time_actual_over_MQA": round(t["actual"] / t["mqa"], 2)}
    row["decode_model"] = steps
    row["tokens_batch1_where_kv_equals_weights"] = {k: int(W / v) for k, v in per_tok.items()}
    cfg_out[name] = row
R["configs"] = cfg_out
# 논문 §2.2: KV 캐시는 d에 비례, 파라미터는 d^2에 비례 -> 큰 모델일수록 KV/가중치 비가 작다 (MHA 동등 설정으로 비교)
ratio_tok = {n: cfg_out[n]["kv_bytes_per_token"]["mha"] / (cfg_out[n]["params_if_MHA"] * 2) for n in ("Llama-2-7B", "Llama-2-70B")}
R["kv_over_weights_per_token_MHA_equivalent"] = {
    **{k: v for k, v in ratio_tok.items()},
    "70B_over_7B": round(ratio_tok["Llama-2-70B"] / ratio_tok["Llama-2-7B"], 3),
    "d_ratio_inverse_prediction": 0.5,
}

# ------------------------------------------------------------------ 변환 방식별 출력 재현 오차 (순전파, 학습 없음)
def conv_error(noise, G, Hh=8, d=64, dh=8, seeds=40, T=16):
    errs = {"mean": [], "first": [], "random": []}
    for s in range(seeds):
        g = torch.Generator().manual_seed(1000 + s)
        mha = M.GQAAttention(d, Hh, Hh, d_head=dh, seed=s)
        ck = torch.randn(d, 1, dh, generator=g) / math.sqrt(d)
        cv = torch.randn(d, 1, dh, generator=g) / math.sqrt(d)
        mha.Wk.data = (ck + noise * mha.Wk.data.view(d, Hh, dh)).reshape(d, Hh * dh)
        mha.Wv.data = (cv + noise * mha.Wv.data.view(d, Hh, dh)).reshape(d, Hh * dh)
        x = torch.randn(2, T, d, generator=g)
        with torch.no_grad():
            y0 = mha(x)
            for k in errs:
                gq = M.make_gqa_from_mha(mha, G, k, torch.Generator().manual_seed(s))
                errs[k].append(((gq(x) - y0).norm() / y0.norm()).item())
    return {k: round(sum(v) / len(v), 4) for k, v in errs.items()}

R["conversion_output_error"] = {
    f"G{G}_noise{n}": conv_error(n, G) for G in (1, 2, 4) for n in (0.0, 0.25, 0.5, 1.0, 4.0)
}
R["conversion_output_error"]["note"] = ("상대 출력 오차 평균(40 시드). noise = 그룹 안 head가 공통 성분에서 벗어나는 정도. "
                                        "noise=0이면 head가 같아 mean, first 모두 0. 과제 품질이 아니다.")

# ------------------------------------------------------------------ uptraining 비용 산술
R["uptraining_cost"] = {"alpha": 0.05, "chip_days_TPUv3_reported": 600, "implied_full_pretrain_chip_days": 600 / 0.05}

with open(os.path.join(HERE, "results.json"), "w") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
print(json.dumps({k: R[k] for k in ("table1_average", "table1_derived", "t5xxl_decode", "fig6_model_comparison")}, ensure_ascii=False, indent=1))
for n, r in R["configs"].items():
    print(n, r["params_actual"], r["kv_GiB_at_32k_tokens"], r["decode_model"]["B32_L4096"]["step_time_MHA_over_actual"])
print(R["kv_over_weights_per_token_MHA_equivalent"])
print(json.dumps(R["conversion_output_error"], indent=0)[:1500])
