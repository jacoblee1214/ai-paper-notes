"""비용 계산(Newton-Schulz FLOPs, 분산 구현의 통신·메모리)과 벤치마크 표 재계산.

  K1 Moonlight 구성(config.json)에서 파라미터 수와 Muon 행렬 목록, 갱신 한 스텝의 NS FLOPs와 순전파·역전파 대비 비율
  K2 분산 Muon의 통신 배율 산식, 옵티마이저 상태 메모리
  K3 표 4·5·6·7·10 값으로 두 비율 z 검정(문항 수는 표준 분할 가정), Holm 보정, 통제된 격차 대 비통제 격차
  K4 부록 C 그림 6의 gate scaling factor 코드가 2.446을 내는지
실행: python3 analysis/cost_and_eval.py   (numpy, scipy)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
cfg = json.loads((ROOT / ".scratch" / "moonlight_config.json").read_text())
out = {}

# ---------------- K1 ----------------
H = cfg["hidden_size"]; L = cfg["num_hidden_layers"]; nh = cfg["num_attention_heads"]
qk_n, qk_r, vh, kvr = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"], cfg["kv_lora_rank"]
E, Ei, top, ns_ = cfg["n_routed_experts"], cfg["moe_intermediate_size"], cfg["num_experts_per_tok"], cfg["n_shared_experts"]
dense_i, V = cfg["intermediate_size"], cfg["vocab_size"]
dense_layers = cfg["first_k_dense_replace"]

attn = [(H, nh * qk_n), (H, nh * qk_r), (H, kvr), (H, qk_r), (kvr, nh * qk_n), (kvr, nh * vh), (nh * vh, H)]  # 그림 9의 WQC, WQR, WC, WKR, WKC, WV, WO
attn_fused = [(H, nh * (qk_n + qk_r)), (H, kvr + qk_r), (kvr, nh * (qk_n + vh)), (nh * vh, H)]               # HF 체크포인트의 q_proj, kv_a, kv_b, o_proj
mats = []  # (name, count, m, n)
mats += [("attn", L, a, b) for a, b in attn]
mats += [("dense_mlp", dense_layers * 3, H, dense_i) if False else ("dense_mlp_gate_up", dense_layers * 2, H, dense_i), ("dense_mlp_down", dense_layers, dense_i, H)]
moe_layers = L - dense_layers
mats += [("routed_expert", moe_layers * E * 3, H, Ei), ("shared_expert", moe_layers * 3, H, Ei * ns_), ("router", moe_layers, E, H)]
def params(ms): return sum(c * m * n for _, c, m, n in ms)
nonemb = params(mats)
emb = 2 * V * H
active = (L * sum(a * b for a, b in attn) + dense_layers * 3 * H * dense_i
          + moe_layers * (top * 3 * H * Ei + 3 * H * Ei * ns_ + E * H))
out["K1_params"] = dict(non_embedding_total=nonemb, embedding_and_head=emb, total_with_embedding=nonemb + emb,
                        activated_non_embedding_incl_router=active, paper_total_15p29B_activated_2p24B=True,
                        lm_head_matmul_params=V * H)

def ns_flops(m, n, steps=5):
    a, b = min(m, n), max(m, n)
    return steps * (4 * a * a * b + 2 * a**3)
tot = {}
for name, c, m, n in mats:
    tot[name] = c * ns_flops(m, n)
NS = sum(tot.values())
fused = 0  # 융합 q/kv 행렬로 취급한 경우
for m, n in attn_fused:
    fused += L * ns_flops(m, n)
split_attn = tot["attn"]
out["K1_ns_flops_per_step"] = dict(by_group=tot, total=NS, total_with_fused_attention_instead_of_split=NS - split_attn + fused,
                                   attention_split_vs_fused=[split_attn, fused],
                                   flops_per_param_expert=ns_flops(H, Ei) / (H * Ei), flops_per_param_square_2048=ns_flops(H, H) / (H * H))
rows = {}
for label, tokens in [("stage1_2048x8K", 2048 * 8192), ("later_4096x8K", 4096 * 8192), ("small_batch_0.5M", 0.5e6)]:
    train_paper = 6 * 2.24e9 * tokens
    train_head = 6 * (active + V * H) * tokens
    rows[label] = dict(tokens_per_step=tokens, fwd_bwd_flops_paper_convention=train_paper, ns_over_fwd_bwd_paper=NS / train_paper,
                       ns_over_fwd_bwd_with_head=NS / train_head)
out["K1_overhead_ratio"] = rows
# 모든 DP 랭크가 모든 행렬을 중복 계산하는 경우의 상한: DP가 d이면 랭크당 NS는 그대로이고 순전파·역전파는 1/(d*TP*PP) -> 상대 비용 d배는 아님. 참고만
out["K1_note"] = "NS FLOPs는 배치 크기와 무관(행렬 크기에만 의존). 비율은 배치가 작을수록 커진다."

# ---------------- K2 ----------------
comm = dict(muon_bytes_per_elem=4 + 2 + 4, adamw_bytes_per_elem=4 + 4, ratio_paper=(4 + 2 + 4) / (4 + 4),
            ratio_if_params_allgathered_in_bf16=(4 + 2 + 2) / (4 + 2), lower_bound=1.0)
muon_params = nonemb - 0  # 임베딩·헤드·RMSNorm은 AdamW
state_bytes = dict(adamw_per_param=4 + 4 + 4, muon_per_param=4 + 4, ratio_incl_master=8 / 12, ratio_states_only=4 / 8,
                   muon_managed_fraction_of_total=muon_params / (nonemb + emb))
state_bytes["gib_adamw_all_params"] = (nonemb + emb) * 12 / 2**30
state_bytes["gib_muon_hybrid"] = (muon_params * 8 + emb * 12) / 2**30
state_bytes["largest_matrix_bf16_buffer_mib"] = max(m * n for _, _, m, n in mats) * 2 / 2**20
out["K2_comm"] = comm; out["K2_memory"] = state_bytes

# ---------------- K3 ----------------
N = dict(MMLU=14042, MMLU_pro=12032, BBH=6511, TriviaQA=17944, HumanEval=164, MBPP=500, GSM8K=1319, MATH=5000,
         CMath=1698, C_Eval=1346, CMMLU=11582)
def z2(p1, p2, n):
    p1, p2 = p1 / 100, p2 / 100
    pb = (p1 + p2) / 2
    se_u = math.sqrt(2 * pb * (1 - pb) / n)
    se_d = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n)
    z = (p1 - p2) / se_u
    return dict(diff=round((p1 - p2) * 100, 2), se_each_pt=round(100 * math.sqrt(pb * (1 - pb) / n), 2),
                se_diff_pt=round(100 * se_d, 2), z=round(z, 2), p=float(2 * stats.norm.sf(abs(z))))
def holm(ps):
    idx = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj
T4 = {  # Moonlight-A@1.2T (AdamW), Moonlight@1.2T (Muon), DSV3-Small(1.33T)
    "MMLU": (60.2, 60.4), "MMLU_pro": (26.8, 28.1), "BBH": (45.3, 43.2), "TriviaQA": (57.4, 58.1), "HumanEval": (29.3, 37.2),
    "MBPP": (49.2, 52.9), "GSM8K": (43.8, 45.0), "MATH": (16.1, 19.8), "CMath": (57.8, 60.2), "C_Eval": (57.2, 59.9), "CMMLU": (58.2, 58.8)}
T5 = {  # DSV2-Lite (AdamW, 5.7T), Moonlight(Muon, 5.7T), Qwen2.5-3B(18T), Llama3.2-3B(9T)
    "MMLU": (58.3, 70.0, 65.6, 54.7), "MMLU_pro": (25.5, 42.4, 34.6, 25.0), "BBH": (44.1, 65.2, 56.3, 46.8), "TriviaQA": (65.1, 66.3, 51.1, 59.6),
    "HumanEval": (29.9, 48.1, 42.1, 28.0), "MBPP": (43.2, 63.8, 57.1, 48.7), "GSM8K": (41.1, 77.4, 79.1, 34.0), "MATH": (17.1, 45.3, 42.6, 8.5),
    "CMath": (58.4, 81.1, 80.0, None), "C_Eval": (60.3, 77.2, 75.0, None), "CMMLU": (64.3, 78.2, 75.0, None)}
k3 = {}
names = list(T4)
res = {k: z2(T4[k][1], T4[k][0], N[k]) for k in names}
adj = holm([res[k]["p"] for k in names])
for k, a in zip(names, adj): res[k]["p_holm"] = float(a)
k3["table4_muon_minus_adamw_1p2T"] = res
k3["table4_sign"] = dict(muon_better=sum(T4[k][1] > T4[k][0] for k in names), of=len(names),
                         sign_test_two_sided_p=float(stats.binomtest(sum(T4[k][1] > T4[k][0] for k in names), len(names), 0.5).pvalue))
res5 = {k: z2(T5[k][1], T5[k][0], N[k]) for k in names}
adj = holm([res5[k]["p"] for k in names])
for k, a in zip(names, adj): res5[k]["p_holm"] = float(a)
for k in names:
    res5[k]["controlled_gap_table4"] = round(T4[k][1] - T4[k][0], 2)
    res5[k]["uncontrolled_gap_table5"] = round(T5[k][1] - T5[k][0], 2)
    res5[k]["moonlight_1p2T_to_5p7T_gain"] = round(T5[k][1] - T4[k][1], 2)
    res5[k]["adamw_dsv2lite_5p7T_minus_moonlightA_1p2T"] = round(T5[k][0] - T4[k][0], 2)
k3["table5_moonlight_vs_dsv2lite"] = res5
res5q = {k: z2(T5[k][1], T5[k][2], N[k]) for k in names}
k3["table5_moonlight_vs_qwen2p5_3b"] = res5q
# 표 6: 사전학습/SFT 옵티마이저 조합(Muon/Muon vs AdamW/AdamW), 표 7: Adam-SFT vs Muon-SFT
T6 = {"MMLU": (55.7, 55.3, 50.2, 52.0), "HumanEval": (57.3, 53.7, 52.4, 53.1), "MBPP": (55.6, 55.5, 55.2, 55.2), "GSM8K": (68.0, 62.1, 64.9, 64.6)}
n6 = dict(MMLU=14042, HumanEval=164, MBPP=500, GSM8K=1319)
k3["table6_MuonMuon_vs_AdamWAdamW"] = {k: z2(v[0], v[3], n6[k]) for k, v in T6.items()}
k3["table6_MuonMuon_vs_AdamWMuon_same_sft"] = {k: z2(v[0], v[1], n6[k]) for k, v in T6.items()}
T7 = {"MMLU": (71.4, 70.8), "HumanEval": (79.3, 77.4), "MBPP": (71.9, 71.6), "GSM8K": (89.8, 85.8)}
k3["table7_Adam_minus_Muon_sft"] = {k: z2(v[0], v[1], n6[k]) for k, v in T7.items()}
# 표 10: Moonlight vs 더 많이 학습한 모델
out["K3_benchmarks"] = k3
out["K3_assumed_test_set_sizes"] = N

# ---------------- K4 ----------------
def sigmoid(x): return 1 / (1 + np.exp(-x))
rng = np.random.default_rng(0)
def calc(num_experts, topk, iters):
    fs = []
    for _ in range(iters):
        logits = rng.standard_normal(num_experts)
        p = np.sort(sigmoid(logits))[::-1][:topk]
        p = p / p.sum()
        fs.append(1 / (p**2).sum() ** 0.5)
    return float(np.mean(fs)), float(np.std(fs) / math.sqrt(iters))
out["K4_gate_scaling_factor"] = dict(zip(["mean", "se"], calc(64, 6, 20000)), paper=2.446, config_routed_scaling_factor=cfg["routed_scaling_factor"])
import resource
out["peak_rss_mb_getrusage"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
(ROOT / "analysis" / "cost_and_eval_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
print(json.dumps({k: v for k, v in out.items() if k not in ("K3_benchmarks",)}, indent=1, ensure_ascii=False, default=float))
