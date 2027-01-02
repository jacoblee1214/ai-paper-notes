"""닫힌 식 산술, 정확한 기댓값, 고정 시드 한 번의 순전파로 Switch Transformers를 확인하고 results.json에 저장한다.
학습하지 않는다. 표본 평균(몬테카를로)도 쓰지 않는다. 실행: python run_experiments.py (CPU, 수 초)"""
import json
import math
from pathlib import Path

import torch
from scipy import stats

import minimal_impl as mi

torch.set_num_threads(1)
here = Path(__file__).parent
R = {}

# ---- E1. 파라미터 수 ----------------------------------------------------------------------
paper = {
    "T5-Base": (mi.T5_BASE, 0.223), "T5-Large": (mi.T5_LARGE, 0.739), "T5-XXL": (mi.T5_XXL, 11.0),
    "Switch-Base(128e)": (mi.SWITCH_BASE, 7.41), "Switch-Large(128e)": (mi.SWITCH_LARGE, 26.0),
    "Switch-XXL(표 9의 64e)": (mi.SWITCH_XXL_64E, 395.0), "Switch-XXL(128e)": (mi.SWITCH_XXL_128E, 395.0),
    "Switch-C(2048e)": (mi.SWITCH_C, 1571.0),
}
R["E1_params_B"] = {k: {"ours": round(mi.total_params(s) / 1e9, 3), "paper": p, "ratio": round(mi.total_params(s) / 1e9 / p, 4)}
                    for k, (s, p) in paper.items()}
R["E1_table7_params_B"] = {}
for e, pp in {16: 1.1, 32: 2.0, 64: 3.8, 128: 7.4, 256: 14.7}.items():
    R["E1_table7_params_B"][e] = {"ours": round(mi.total_params(mi.Spec(768, 2048, 12, 64, 12, experts=e, freq=0.5)) / 1e9, 3), "paper": pp}
dense = mi.total_params(mi.T5_BASE)
R["E1_table7_compression_pct"] = {
    e: {"ours": round(100 * (1 - dense / mi.total_params(mi.Spec(768, 2048, 12, 64, 12, experts=e, freq=0.5))), 1), "paper": pc}
    for e, pc in {16: 82, 32: 90, 64: 95, 128: 97, 256: 99}.items()}
R["E1_table7_compression_pct_using_paper_param_labels"] = {
    lab: {"ours": round(100 * (1 - 0.223 / v), 1), "paper": pc} for lab, v, pc in
    [("1.1B", 1.1, 82), ("2.0B", 2.0, 90), ("3.8B", 3.8, 95), ("7.4B", 7.4, 97), ("14.7B", 14.7, 99)]}

# ---- E2. FLOPs ------------------------------------------------------------------------------
fl = {}
for name, s, p in [("T5-Base", mi.T5_BASE, 124e9), ("T5-Large", mi.T5_LARGE, 425e9), ("T5-XXL", mi.T5_XXL, 6.3e12),
                   ("Switch-C", mi.SWITCH_C, 890e9)]:
    fl[name] = {"paper": p, "with_logits": mi.forward_flops_per_seq(s), "without_logits": mi.forward_flops_per_seq(s, include_logits=False),
                "ratio_with_logits": mi.forward_flops_per_seq(s) / p, "ratio_without_logits": mi.forward_flops_per_seq(s, include_logits=False) / p}
R["E2_flops_per_seq"] = fl
base, sw = mi.forward_flops_per_seq(mi.T5_BASE), mi.forward_flops_per_seq(mi.SWITCH_BASE)
R["E2_router_overhead"] = {
    "switch_base_over_t5_base": sw / base - 1,
    "switch_large_over_t5_large": mi.forward_flops_per_seq(mi.SWITCH_LARGE) / mi.forward_flops_per_seq(mi.T5_LARGE) - 1,
    "switch_xxl128_over_t5_xxl": mi.forward_flops_per_seq(mi.SWITCH_XXL_128E) / mi.forward_flops_per_seq(mi.T5_XXL) - 1,
    "switch_c_router_share_of_ffn_per_token_layer": (2 * 2080 * 2048) / (2 * 2 * 2080 * 6144),
}
R["E2_router_overhead"]["switch_c_router_share_of_total"] = 1 - mi.forward_flops_per_seq(mi.SWITCH_C, include_router=False) / mi.forward_flops_per_seq(mi.SWITCH_C)
R["E2_router_overhead"]["switch_c_no_router_ratio_to_paper_890B"] = mi.forward_flops_per_seq(mi.SWITCH_C, include_router=False) / 890e9
R["E2_xxl_over_c_flops"] = {"table9": 6.3e12 / 890e9, "ours": mi.forward_flops_per_seq(mi.SWITCH_XXL_128E) / mi.forward_flops_per_seq(mi.SWITCH_C),
                            "paper_text": "약 10배 (5.6절 끝, 8절 항목 2)"}
R["E2_params_over_flops_gap"] = {"switch_c_over_xxl_params": mi.total_params(mi.SWITCH_C) / mi.total_params(mi.SWITCH_XXL_128E)}

# ---- E3. 용량 계수와 기대 버림 비율(정확한 이항 합) -----------------------------------------------
E3 = {}
for N in (8, 64):
    for m in (4, 8, 16, 64, 256):  # 전문가당 평균 토큰 수 T/N
        T = N * m
        row = {}
        for cf in (1.0, 1.25, 1.5, 2.0, 3.0):
            C = mi.expert_capacity(T, N, cf)
            row[str(cf)] = {"C": C, "drop": mi.expected_drop_fraction(T, [1 / N] * N, C)}
        E3[f"N{N}_m{m}"] = row
R["E3_expected_drop_uniform_random_routing"] = E3
# 균등이 아닌 라우팅: 한 전문가가 평균의 2배를 받는 경우 (N=64, T=512, 나머지는 균등)
N, T = 64, 512
q = [2 / (N + 1)] + [1 / (N + 1)] * (N - 1)
R["E3_one_hot_expert_2x"] = {str(cf): mi.expected_drop_fraction(T, q, mi.expert_capacity(T, N, cf)) for cf in (1.0, 1.25, 1.5, 2.0, 3.0)}
# 표 1의 MoE-Base/Switch-Base는 capacity factor 1.0, 1.25, 2.0. 논문 본문 '버림 < 1%'를 만족하는 최소 cf (균등 무작위 기준)
need = {}
for N_, m in ((64, 8), (64, 64), (64, 256), (128, 64)):
    T_ = N_ * m
    for cf in [1.0 + 0.05 * i for i in range(0, 200)]:
        if mi.expected_drop_fraction(T_, [1 / N_] * N_, mi.expert_capacity(T_, N_, cf)) < 0.01:
            need[f"N{N_}_m{m}"] = round(cf, 2)
            break
R["E3_min_cf_for_drop_below_1pct_uniform_random"] = need

# ---- E4. 보조 손실 ---------------------------------------------------------------------------
E4 = {}
E4["min_two_level"] = {str(N): dict(zip(("loss", "k_heavy", "f_heavy"), mi.min_balance_loss_two_level(N))) for N in (2, 4, 8, 16, 64)}
g = torch.Generator().manual_seed(0)
logits = torch.randn(1, 512, 64, generator=g, dtype=torch.float64, requires_grad=True)
probs = torch.softmax(logits, -1)
mask = torch.nn.functional.one_hot(probs.argmax(-1), 64).double()
loss = mi.load_balance_loss(probs, mask, 0.01)
loss.backward()
closed = mi.load_balance_grad_logits(probs.detach(), mask, 0.01)
E4["gradient_closed_form_max_abs_err"] = (logits.grad - closed).abs().max().item()
E4["gradient_max_abs"] = closed.abs().max().item()
f = mask.mean(1)[0]
E4["random_logits_N64_T512"] = {"loss_over_alpha": (loss / 0.01).item(), "f_max_over_mean": (f.max() * 64).item(), "f_min_over_mean": (f.min() * 64).item()}
# 손실 값과 P=f 보정 하한
E4["calibrated_P_equals_f_loss"] = (64 * (f * f).sum()).item()
# 기울기 크기 (alpha N / T) 규모: alpha=0.01, N=64, T=512 -> 토큰당 로짓 기울기 상한
E4["grad_scale_alpha_N_over_T"] = 0.01 * 64 / 512
R["E4_aux_loss"] = E4

# ---- E5. 선택적 정밀도: 고정 시드 한 번의 순전파 (T=512, N=64, d=256) ------------------------------
E5 = {}
T, N, d = 512, 64, 256
gx = torch.Generator().manual_seed(0)
x = torch.randn(1, T, d, generator=gx)  # 층 정규화 뒤 입력을 흉내낸 단위 분산
w0 = torch.randn(d, N, generator=gx) / math.sqrt(d)  # 로짓 표준편차 1
for s in (0.25, 1.0, 4.0, 16.0, 64.0):
    w = s * w0
    _, p32 = mi.router_logits_probs(x, w, "fp32")
    l32 = (x @ w)
    a32 = p32.argmax(-1)
    row = {"logit_std": l32.std().item()}
    for mode in ("bf16_matmul_fp32_softmax", "bf16_all"):
        lg, pb = mi.router_logits_probs(x, w, mode)
        top2 = lg.topk(2, -1).values
        pbf = pb.float()
        ab = pbf.argmax(-1)
        cnt = torch.bincount(ab[0], minlength=N).float()
        cnt32 = torch.bincount(a32[0], minlength=N).float()
        row[mode] = {
            "top1_tie_frac": (top2[..., 0] == top2[..., 1]).float().mean().item(),
            "argmax_flip_frac": (ab != a32).float().mean().item(),
            "max_abs_prob_err": (pbf - p32).abs().max().item(),
            "median_rel_prob_err_of_selected": ((pbf.gather(-1, a32.unsqueeze(-1)) - p32.gather(-1, a32.unsqueeze(-1))).abs() / p32.gather(-1, a32.unsqueeze(-1))).median().item(),
            "load_max_over_mean": (cnt.max() / cnt.mean()).item(),
            "load_max_over_mean_fp32": (cnt32.max() / cnt32.mean()).item(),
            "aux_loss_over_alpha": mi.load_balance_loss(pbf, torch.nn.functional.one_hot(ab, N).float()).item(),
            "aux_loss_over_alpha_fp32": mi.load_balance_loss(p32, torch.nn.functional.one_hot(a32, N).float()).item(),
        }
    E5[str(s)] = row
R["E5_selective_precision_single_instance"] = E5

# ---- E6. 초기화 배율과 용량 버림 (고정 시드 한 번) -----------------------------------------------------
E6 = {}
xin = torch.randn(1, 512, 256, generator=torch.Generator().manual_seed(1))
for scale in (1.0, 0.1):
    layer = mi.SwitchFFN(256, 256, 64, capacity_factor=1.25, init_scale=scale, seed=2)
    r = layer.route(xin)
    cnt = torch.bincount(r["index"][0], minlength=64).float()
    E6[str(scale)] = {
        "logit_std": r["logits"].std().item(), "mean_gate": r["probs"].max(-1).values.mean().item(),
        "load_max_over_mean": (cnt.max() / cnt.mean()).item(), "dropped_frac": 1 - r["keep"].float().mean().item(),
        "aux_loss_over_alpha": mi.load_balance_loss(r["probs"], r["mask"]).item(),
        "expected_drop_if_uniform": mi.expected_drop_fraction(512, [1 / 64] * 64, r["capacity"]),
    }
R["E6_init_scale_single_instance"] = E6
R["E6_truncnormal_std_ratio"] = stats.truncnorm.std(-2, 2)  # 2 sigma 절단 정규의 표준편차 / sigma

# ---- E7. 논문 표 재계산 ---------------------------------------------------------------------------
E7 = {}
# 표 6: 품질 이득 비율
T5b, Sb = -1.636, -1.444
E7["table6_gain_pct"] = {k: round(100 * (v - T5b) / (Sb - T5b), 1) for k, v in {"Distillation": -1.631, "+init": -1.598, "+0.75 mix": -1.580}.items()}
# 표 7
t7 = {"1.1B": (-1.505, -1.587), "2.0B": (-1.474, -1.585), "3.8B": (-1.444, -1.579), "7.4B": (-1.432, -1.582), "14.7B": (-1.427, -1.578)}
E7["table7_gain_pct"] = {k: round(100 * (d - T5b) / (t - T5b), 1) for k, (t, d) in t7.items()}
E7["table8_gain_pct"] = round(100 * (76.6 - 74.6) / (81.3 - 74.6), 1)
E7["table5_superglue_gain"] = {"base": round(79.5 - 75.1, 1), "large": round(84.7 - 82.7, 1)}
# 표 9: 격차와 속도
t9 = {"T5-XXL": (-1.147, -1.095), "Switch-XXL": (-1.086, -1.008), "Switch-C": (-1.096, -1.043)}
E7["table9_gap_vs_T5XXL"] = {k: {"at250k": round(v[0] - t9["T5-XXL"][0], 3), "at500k": round(v[1] - t9["T5-XXL"][1], 3)} for k, v in t9.items() if k != "T5-XXL"}
E7["table9_t5xxl_gain_250_to_500k"] = round(t9["T5-XXL"][1] - t9["T5-XXL"][0], 3)
E7["table9_switchC_step_speedup_read"] = "Switch-C@250k(-1.096) vs T5-XXL@500k(-1.095): 2.0배 (캡션 '4x'는 표에서 나오지 않음)"
# 표 3: 시드 3개, 평균과 표준편차. 표준편차를 표본 SD로 가정
m1, s1, m2, s2, n = -2.72, 0.01, -3.60, 0.68, 3
se = math.sqrt(s1 ** 2 / n + s2 ** 2 / n)
tstat = (m1 - m2) / se
dfw = (s1 ** 2 / n + s2 ** 2 / n) ** 2 / ((s1 ** 2 / n) ** 2 / (n - 1) + (s2 ** 2 / n) ** 2 / (n - 1))
E7["table3_welch"] = {"t": tstat, "df": dfw, "p_two_sided": 2 * stats.t.sf(abs(tstat), dfw)}
Fr = (s2 / s1) ** 2
E7["table3_variance_ratio_F"] = {"F": Fr, "p_one_sided_F(2,2)": float(stats.f.sf(Fr, n - 1, n - 1)), "closed_form_1_over_(1+F)": 1 / (1 + Fr)}
# 표 1: 속도와 단계 속도
sp = {"T5-Base": 1600, "T5-Large": 470, "MoE-2.0": 840, "Switch-2.0": 860, "MoE-1.25": 790, "Switch-1.25": 910, "MoE-1.0": 860, "Switch-1.0": 1000, "Switch-Base+": 780}
E7["table1_step_speed_vs_t5base"] = {k: round(v / 1600, 3) for k, v in sp.items()}
E7["table1_time_speedup_switch1.0_vs_T5Large"] = round(131.1 / 62.8, 2)
E7["table1_quality_spread_switch_base_cf"] = {"cf2.0": -1.554, "cf1.25": -1.553, "cf1.0": -1.561, "max_gap": 0.008}
E7["table11_gap_argmax_vs_jitter"] = round(-1.468 - (-1.471), 3)
# 7배 주장의 단계-시간 일관성
E7["speedup_consistency"] = {
    "fig4_step_speedup": 7.5, "fig5_time_speedup": 7.0, "table1_switch_base_step_speed_vs_t5base_cf1.0": 1000 / 1600,
    "implied_time_speedup_if_step_speedup_7.5_and_table1_speed": 7.5 * 1000 / 1600,
    "implied_step_speed_ratio_from_fig4_and_fig5": 7.0 / 7.5,
    "note": "Fig 4·5는 64전문가, 표 1은 128전문가라 같은 모델 비교가 아님",
}
R["E7_paper_tables"] = E7

json.dump(R, open(here / "results.json", "w"), ensure_ascii=False, indent=1, default=float)
print("saved results.json")
