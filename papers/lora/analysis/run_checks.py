"""논문 표 재계산과 닫힌 식 산술, 한 스텝 배율 표를 run_checks_results.json에 저장한다. 학습 없음."""
import json
import math
from pathlib import Path

import torch

import minimal_impl as M

OUT = Path(__file__).parent / "run_checks_results.json"
res = {}

# ---- 표 2: 평균 재계산 (RTE 등 8개 과제의 단순 평균) -------------------------
T2 = {
    "RoBbase FT": ([87.6, 94.8, 90.2, 63.6, 92.8, 91.9, 78.7, 91.2], 86.4),
    "RoBbase BitFit": ([84.7, 93.7, 92.7, 62.0, 91.8, 84.0, 81.5, 90.8], 85.2),
    "RoBbase AdptD 0.3M": ([87.1, 94.2, 88.5, 60.8, 93.1, 90.2, 71.5, 89.7], 84.4),
    "RoBbase AdptD 0.9M": ([87.3, 94.7, 88.4, 62.6, 93.0, 90.6, 75.9, 90.3], 85.4),
    "RoBbase LoRA": ([87.5, 95.1, 89.7, 63.4, 93.3, 90.8, 86.6, 91.5], 87.2),
    "RoBlarge FT": ([90.2, 96.4, 90.9, 68.0, 94.7, 92.2, 86.6, 92.4], 88.9),
    "RoBlarge LoRA": ([90.6, 96.2, 90.9, 68.2, 94.9, 91.6, 87.4, 92.6], 89.0),
    "RoBlarge AdptP 3.0M": ([90.2, 96.1, 90.2, 68.3, 94.8, 91.9, 83.8, 92.1], 88.4),
    "RoBlarge AdptP 0.8M": ([90.5, 96.6, 89.7, 67.8, 94.8, 91.7, 80.1, 91.9], 87.9),
    "RoBlarge AdptH 6.0M": ([89.9, 96.2, 88.7, 66.5, 94.7, 92.1, 83.4, 91.0], 87.8),
    "RoBlarge AdptH 0.8M": ([90.3, 96.3, 87.7, 66.3, 94.7, 91.5, 72.9, 91.5], 86.4),
    "RoBlarge LoRA dagger": ([90.6, 96.2, 90.2, 68.2, 94.8, 91.6, 85.2, 92.3], 88.6),
    "DeBXXL FT": ([91.8, 97.2, 92.0, 72.0, 96.0, 92.7, 93.9, 92.9], 91.1),
    "DeBXXL LoRA": ([91.9, 96.9, 92.6, 72.4, 96.0, 92.9, 94.9, 93.0], 91.3),
}
t2 = {}
for k, (v, printed) in T2.items():
    avg = sum(v) / 8
    t2[k] = {"recomputed": round(avg, 3), "printed": printed, "diff": round(avg - printed, 3)}
res["table2_averages"] = t2
res["table2_max_abs_diff"] = max(abs(x["diff"]) for x in t2.values())
res["table2_gaps_vs_FT"] = {
    "RoBbase LoRA - FT": round(87.2 - 86.4, 2),
    "RoBlarge LoRA - FT": round(89.0 - 88.9, 2),
    "RoBlarge LoRA dagger - FT": round(88.6 - 88.9, 2),
    "DeBXXL LoRA - FT": round(91.3 - 91.1, 2),
}


# RTE(277문항)를 뺀 7과제 평균: RoBERTa-base의 LoRA 우위가 RTE에서 오는지
def avg_wo_rte(name):
    v = T2[name][0]
    return round((sum(v) - v[6]) / 7, 3)

res["table2_avg_without_RTE"] = {k: avg_wo_rte(k) for k in ("RoBbase FT", "RoBbase LoRA", "RoBlarge FT", "RoBlarge LoRA", "RoBlarge LoRA dagger", "DeBXXL FT", "DeBXXL LoRA")}
res["rte_binomial_se_pp_n277_at_80"] = round(math.sqrt(0.8 * 0.2 / 277) * 100, 2)
res["rte_gap_base_pp"] = round(86.6 - 78.7, 1)
res["unmerged_extra_flops_fraction_gpt3_r4"] = M.lora_params_matrix(12288, 12288, 4) / (12288 * 12288)

# ---- 표 15: 파라미터 수 재계산 -----------------------------------------------
t15 = {}
cfgs = {
    "rv=2": ({"v": 2}, 4.7), "rq=rv=1": ({"q": 1, "v": 1}, 4.7), "rq=rv=2": ({"q": 2, "v": 2}, 9.4),
    "rq=rk=rv=ro=1": ({"q": 1, "k": 1, "v": 1, "o": 1}, 9.4), "rq=rv=4": ({"q": 4, "v": 4}, 18.8),
    "rq=rk=rv=ro=2": ({"q": 2, "k": 2, "v": 2, "o": 2}, 18.8), "rq=rv=8": ({"q": 8, "v": 8}, 37.7),
    "rq=rk=rv=ro=4": ({"q": 4, "k": 4, "v": 4, "o": 4}, 37.7), "rq=rv=64": ({"q": 64, "v": 64}, 301.9),
    "rq=rk=rv=ro=64": ({"q": 64, "k": 64, "v": 64, "o": 64}, 603.8),
}
for k, (c, printed) in cfgs.items():
    n = M.lora_params_gpt3(c)
    t15[k] = {"params": n, "M": round(n / 1e6, 3), "printed_M": printed, "diff_M": round(n / 1e6 - printed, 3)}
res["table15_lora_params"] = t15
res["table15_adapterH"] = {f"r={r}": {"M": round(M.adapter_h_params(12288, r, 192) / 1e6, 2)} for r in (1, 4, 8, 16, 64)}
res["table15_adapterH_printed_M"] = {"r=1": 7.1, "r=4": 21.2, "r=8": 40.1, "r=16": 77.9, "r=64": 304.4}

# ---- 다른 모델 크기의 학습 파라미터 수 (표 2, 3) ------------------------------
def qv(L, d, r):
    return 2 * L * 2 * d * r  # 2 행렬 * L층 * (2 d r)

res["other_models_qv"] = {
    "RoBERTa-base r=8 (L=12,d=768)": {"params": qv(12, 768, 8), "printed": "0.3M"},
    "RoBERTa-large r=8 (L=24,d=1024)": {"params": qv(24, 1024, 8), "printed": "0.8M"},
    "DeBERTa-XXL r=8 (L=48,d=1536) 표 10의 r": {"params": qv(48, 1536, 8), "printed": "4.7M"},
    "DeBERTa-XXL r=16 (공식 스크립트의 r)": {"params": qv(48, 1536, 16), "printed": "4.7M"},
    "GPT-2 M r=4 (L=24,d=1024)": {"params": qv(24, 1024, 4), "printed": "0.35M"},
    "GPT-2 L r=4 (L=36,d=1280)": {"params": qv(36, 1280, 4), "printed": "0.77M"},
}

# ---- 체크포인트·메모리·처리량 ------------------------------------------------
p = M.lora_params_gpt3({"q": 4, "v": 4})
n_gpt3 = M.gpt3_param_count()
res["checkpoint_and_memory"] = {
    "gpt3_params_standard_count": n_gpt3,
    "gpt3_params_table4": 175_255_800_000,
    "count_vs_table4_pct": round((n_gpt3 / 175_255_800_000 - 1) * 100, 3),
    "lora_r4_qv_params": p,
    "lora_r4_qv_fp16_MB": round(p * 2 / 1e6, 2),
    "lora_r4_qv_fp16_MiB": round(p * 2 / 2 ** 20, 2),
    "base_fp16_GB": round(175e9 * 2 / 1e9, 1),
    "ratio_350GB_over_ckpt": round(350e9 / (p * 2), 0),
    "ratio_params_full_over_r4qv": round(175_255.8e6 / p, 0),
    "ratio_params_full_over_r1qv_4.7M": round(175_255.8e6 / 4_718_592, 0),
    "fraction_r4qv_pct": round(p / 175e9 * 100, 4),
    "fraction_r1qv_pct": round(4_718_592 / 175e9 * 100, 4),
    "vram_ratio_1.2TB_over_350GB": round(1.2e12 / 350e9, 3),
    "bytes_per_param_implied_by_1.2TB": round(1.2e12 / 175.2558e9, 3),
    "full_ft_TB_by_bytes_per_param": {str(b): round(175.2558e9 * b / 1e12, 3) for b in (4, 6, 8, 12, 16)},
    "ratio_over_weights_only_by_bytes_per_param": {str(b): round(b / 2, 2) for b in (4, 6, 8, 12, 16)},
    "speedup": M.throughput_speedup(32.5, 43.1),
    "qlora_check_llama7b_r64_all_params": M.llama7b_lora_params(64, "all"),
    "qlora_check_llama7b_r8_qv_pct": round(M.llama7b_lora_params(8, "qv") / 6.738e9 * 100, 4),
}

# ---- 표본 오차: 표 4, 5, 6의 WikiSQL(n=8421 기억, 미확인), MNLI-m(n=9815 확인) ----
def se(pct, n):
    return math.sqrt(pct / 100 * (1 - pct / 100) / n) * 100

ns = {"WikiSQL": 8421, "MNLI-m": 9815}
res["sample_sizes_note"] = "MNLI-m 검증 9,815문항은 HF datasets-server에서 확인. WikiSQL 검증 8,421문항은 논문 밖 값이고 이 분석에서 확인하지 못함(공식 WikiSQL 분할로 기억)."
res["binomial_se_pp"] = {k: {"at_73.8" if k == "WikiSQL" else "at_91.5": round(se(73.8 if k == "WikiSQL" else 91.5, n), 3)} for k, n in ns.items()}
t4 = {"FT": (73.8, 89.5), "LoRA 4.7M": (73.4, 91.7), "LoRA 37.7M": (74.0, 91.6), "AdapterH 40.1M": (73.2, 91.5)}
out = {}
for k, (w, m) in t4.items():
    out[k] = {"WikiSQL_wilson95": [round(x * 100, 2) for x in M.wilson(round(w / 100 * 8421), 8421)],
              "MNLI_wilson95": [round(x * 100, 2) for x in M.wilson(round(m / 100 * 9815), 9815)]}
res["table4_wilson_intervals"] = out
res["table4_diffs_vs_FT_pp"] = {"LoRA 4.7M WikiSQL": round(73.4 - 73.8, 2), "LoRA 37.7M WikiSQL": round(74.0 - 73.8, 2),
                                "LoRA 4.7M MNLI-m": round(91.7 - 89.5, 2), "LoRA 37.7M MNLI-m": round(91.6 - 89.5, 2)}
res["table4_unpaired_z_2sided_diff_threshold_pp"] = {
    "WikiSQL(n=8421) 73.8 vs 74.0": round(1.96 * math.sqrt(2) * se(73.8, 8421), 2),
    "MNLI-m(n=9815) 89.5 vs 91.7": round(1.96 * math.sqrt(se(89.5, 9815) ** 2 + se(91.7, 9815) ** 2), 2),
}
# 표 6: 같은 행에서 r 사이의 최대 차이
t6 = {
    "WikiSQL Wq": [68.8, 69.6, 70.5, 70.4, 70.0], "WikiSQL Wq,Wv": [73.4, 73.3, 73.7, 73.8, 73.5],
    "WikiSQL all4": [74.1, 73.7, 74.0, 74.0, 73.9], "MNLI Wq": [90.7, 90.9, 91.1, 90.7, 90.7],
    "MNLI Wq,Wv": [91.3, 91.4, 91.3, 91.6, 91.4], "MNLI all4": [91.2, 91.7, 91.7, 91.5, 91.4],
}
res["table6_range_across_r"] = {k: round(max(v) - min(v), 2) for k, v in t6.items()}
res["table6_note"] = "저자 표기 변동은 WikiSQL ±0.5, MNLI ±0.1(시드 사이). Wq,Wv와 all4 행의 r 사이 범위는 WikiSQL 0.4-0.5로 ±0.5 안, MNLI 0.3-0.5로 ±0.1의 3-5배"

# ---- 표 7: 증폭 계수와 무작위 기준 ------------------------------------------
W_F = 61.95
res["table7"] = {
    "amp_r4": round(6.91 / 0.32, 2), "amp_r64": round(3.57 / 1.90, 2),
    "random_expect_r4": round(4 * W_F / 12288, 4), "random_expect_r64": round(64 * W_F / 12288, 4),
    "random_printed": {"r4": 0.02, "r64": 0.33},
    "dW_norm_ratio_r4_over_r64": round(6.91 / 3.57, 3),
}

# ---- 배율과 첫 스텝 (torch, d_in=256, d_out=64, 한 번 뽑은 A) -------------------
def one(mode, r, kind):
    L = M.LoRALinear(torch.randn(64, 256, generator=torch.Generator().manual_seed(1), dtype=M.DT), r=r, alpha=8.0,
                     mode=mode, generator=torch.Generator().manual_seed(7))
    g = torch.Generator().manual_seed(3)
    x, tgt = torch.randn(1, 256, generator=g, dtype=M.DT), torch.randn(1, 64, generator=g, dtype=M.DT)
    _, _, delta = M.first_grads(L, x, tgt)
    f = M.one_step_output_change_sgd if kind == "sgd" else M.one_step_output_change_adam
    return f(L, x, delta, 1e-2, x).norm().item()

ranks = (8, 32, 64, 128, 256)
tab = {}
for mode in ("alpha_over_r", "alpha_over_sqrt_r", "const"):
    for kind in ("sgd", "adam"):
        v = [one(mode, r, kind) for r in ranks]
        tab[f"{mode}/{kind}"] = {"ranks": list(ranks), "norm_dh": [round(x, 4) for x in v],
                                 "ratio_last_over_first": round(v[-1] / v[0], 3)}
res["first_step_output_change"] = tab
res["first_step_note"] = "한 배치 원소, eta = 0.01, 한 번 뽑은 A(시드 7). 이상값: SGD는 s^2 r에 비례, Adam 첫 스텝은 s r에 비례. 표본 평균 아님."

# ---- 부분공간 유사도: 무작위 행렬의 기준 (d = 256, r = 8 대 64), 결정적 한 번 ----
g = torch.Generator().manual_seed(5)
A64 = torch.randn(64, 256, generator=g, dtype=M.DT)
A8 = torch.randn(8, 256, generator=g, dtype=M.DT)
P = M.phi_matrix(M.right_singular(A8), M.right_singular(A64))
base = torch.tensor([[M.phi_random_baseline(i, j, 256) for j in range(1, 65)] for i in range(1, 9)], dtype=M.DT)
A8n = A64[:8].clone()
Pn = M.phi_matrix(M.right_singular(A8n), M.right_singular(A64))
res["phi_d256"] = {
    "random_pair_mean_phi": round(P.mean().item(), 5), "closed_form_mean_baseline": round(base.mean().item(), 5),
    "random_pair_max_phi": round(P.max().item(), 4),
    "nested_rows_phi_i8_j64": round(M.phi(M.right_singular(A8n), M.right_singular(A64), 8, 64).item(), 6),
    "nested_rows_phi_i8_j8": round(M.phi(M.right_singular(A8n), M.right_singular(A64), 8, 8).item(), 6),
    "baseline_d12288_i1_j1": 1 / 12288, "baseline_d12288_i8_j64": 64 / 12288,
    "paper_threshold_0.5_over_baseline_i1_j1": round(0.5 / (1 / 12288)),
}
res["phi_exact_group_average_d4"] = {f"i={i},j={j}": round(M.exact_mean_phi_over_group(i, j, 4), 12)
                                    for i, j in ((1, 2), (2, 2), (3, 1))}

# ---- 병합 정밀도 --------------------------------------------------------------
g = torch.Generator().manual_seed(8)
W0 = torch.randn(128, 128, generator=g, dtype=M.DT)
dW = 1e-2 * torch.randn(128, 128, generator=g, dtype=M.DT)
res["merge_roundtrip_rel_error"] = {str(t).replace("torch.", ""): M.merge_roundtrip_error(W0, dW, t)
                                    for t in (torch.float64, torch.float32, torch.bfloat16)}

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps({k: res[k] for k in ("table2_max_abs_diff", "other_models_qv", "checkpoint_and_memory", "first_step_output_change", "phi_d256", "merge_roundtrip_rel_error", "table7", "table15_lora_params")}, ensure_ascii=False, indent=1))
print("t2", {k: v["diff"] for k, v in t2.items()})
