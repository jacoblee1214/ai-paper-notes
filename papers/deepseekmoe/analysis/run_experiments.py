"""닫힌 식 산술, 정확한 기댓값, 고정 시드 한 번의 순전파로 DeepSeekMoE를 확인하고 results.json에 저장한다.
학습하지 않는다. 표본 평균(몬테카를로)도 쓰지 않는다. 실행: python run_experiments.py (CPU, 수 초). 하한 탐색은 balance_floor_search.py."""
import json
import math
from pathlib import Path

import torch
from scipy import stats

import minimal_impl as mi

torch.set_num_threads(1)
here = Path(__file__).parent
R = {}

# ---- E1. 조합 수 -------------------------------------------------------------------------------
R["E1_combinations"] = {
    "C(16,2)": mi.n_combinations(16, 2),
    "C(64,8) (m=4, 공유 없음)": mi.n_combinations_fine(16, 2, 4),
    "ratio_C64_8_over_C16_2": mi.n_combinations_fine(16, 2, 4) / 120,
    "by_m_no_shared": {m: mi.n_combinations_fine(16, 2, m) for m in (1, 2, 4, 8)},
    "by_m_with_1_shared": {m: mi.n_combinations_fine(16, 2, m, Ks=1) for m in (1, 2, 4, 8)},
    "validation_2B_C(63,7)": math.comb(63, 7),
    "16B_C(64,6)": math.comb(64, 6),
    "145B_C(128,12)": math.comb(128, 12),
    "V2_C(160,6)": math.comb(160, 6),
}

# ---- E2. 파라미터 수와 FLOPs -----------------------------------------------------------------------
def val(rel, n_sh, n_r, k, dense_mult=0):
    if dense_mult:
        return mi.Spec(9, 1280, 8192, 1280, mats=2, dense_inter=5120 * dense_mult, dense_all=True)
    return mi.Spec(9, 1280, 8192, 1280, mats=2, n_shared=n_sh, n_routed=n_r, top_k=k, expert_inter=5120 * rel)


S16B = mi.Spec(28, 2048, 102400, 2048, dense_inter=10944, dense_first=1, n_shared=2, n_routed=64, top_k=6, expert_inter=1408)
S145B = mi.Spec(62, 4096, 102400, 4096, dense_inter=21888, dense_first=1, n_shared=4, n_routed=128, top_k=12, expert_inter=1408)
S142B = mi.Spec(62, 4096, 102400, 4096, dense_inter=21888, dense_first=1, n_shared=2, n_routed=128, top_k=6, expert_inter=1408)
SG137B = mi.Spec(62, 4096, 102400, 4096, dense_inter=10944, dense_first=1, n_routed=16, top_k=2, expert_inter=10944)
DS7B = mi.Spec(30, 4096, 102400, 4096, dense_inter=11008, dense_all=True)
LL7B = mi.Spec(32, 4096, 32000, 4096, dense_inter=11008, dense_all=True)
DS67B = mi.Spec(95, 8192, 102400, 8192, dense_inter=22016, dense_all=True, d_kv=1024)

# (이름, Spec, 논문 총 파라미터 B, 논문 활성 B, 논문 FLOPs T, 시퀀스 길이)
rows = [
    ("validation Dense", val(1, 0, 0, 0, 1), 0.2, 0.2, 2.9, 2048), ("validation Switch/Hash (16e top-1)", val(1, 0, 16, 1), 2.0, 0.2, 2.9, 2048),
    ("validation GShard (16e top-2)", val(1, 0, 16, 2), 2.0, 0.3, 4.3, 2048), ("validation DeepSeekMoE (1+63, 7 active)", val(0.25, 1, 63, 7), 2.0, 0.3, 4.3, 2048),
    ("validation GShard x1.5", val(1.5, 0, 16, 2), None, None, 5.8, 2048), ("validation Dense x16", val(1, 0, 0, 0, 16), None, None, 24.6, 2048),
    ("DeepSeekMoE 16B", S16B, 16.4, 2.8, 74.4, 4096), ("DeepSeek 7B", DS7B, 6.9, 6.9, 183.5, 4096), ("LLaMA2 7B", LL7B, 6.7, 6.7, 187.9, 4096),
    ("DeepSeek 67B", DS67B, 67.4, 67.4, 2057.5, 4096), ("GShard 137B", SG137B, 136.5, 21.6, 572.7, 4096),
    ("DeepSeekMoE 145B", S145B, 144.6, 22.2, 585.6, 4096), ("DeepSeekMoE 142B (half activated)", S142B, 142.3, 12.2, 374.6, 4096),
]
R["E2_params_flops"] = {}
for name, s, tp, ap, ft, L in rows:
    R["E2_params_flops"][name] = {
        "total_B_ours": round(mi.total_params(s) / 1e9, 3), "total_B_paper": tp, "active_B_ours": round(mi.active_params(s) / 1e9, 3), "active_B_paper": ap,
        "flops_T_ours_actual_config": round(mi.train_flops(s, L) / 1e12, 2), "flops_T_paper": ft,
        "ratio_actual_over_paper": round(mi.train_flops(s, L) / 1e12 / ft, 4),
    }

pf = mi.paper_flops_per_token
al = 1408 / (10944 / 8)
R["E2_paper_formula_flops_T"] = {
    "16B (a=2, align 1)": round(pf(28, 2048, 102400, 4096, 2.0) * 4096 / 1e12, 2),
    "16B (a=2, align 1408/1365.33)": round(pf(28, 2048, 102400, 4096, 2.0, al) * 4096 / 1e12, 2),
    "DeepSeek 7B": round(pf(30, 4096, 102400, 4096, 1.0) * 4096 / 1e12, 2), "LLaMA2 7B": round(pf(32, 4096, 32000, 4096, 1.0) * 4096 / 1e12, 2),
    "DeepSeek 67B": round(pf(95, 8192, 102400, 4096, 1.0) * 4096 / 1e12, 2), "GShard 137B": round(pf(62, 4096, 102400, 4096, 2.0) * 4096 / 1e12, 2),
    "145B (align)": round(pf(62, 4096, 102400, 4096, 2.0, al) * 4096 / 1e12, 2), "142B (align)": round(pf(62, 4096, 102400, 4096, 1.0, al) * 4096 / 1e12, 2),
    "145B (no align)": round(pf(62, 4096, 102400, 4096, 2.0) * 4096 / 1e12, 2),
    "note": "16B 행은 align 1이 표(74.4)와 맞고, 145B·142B는 align 1408/1365.33이 표(585.6, 374.6)와 맞는다. 표 안에서 관례가 다르다.",
}
hf_total = 16_375_728_128
R["E2_16B_vs_HF_safetensors"] = {
    "ours_no_norm": int(mi.total_params(S16B)), "rmsnorm_params": (2 * 28 + 1) * 2048, "ours_plus_norm": int(mi.total_params(S16B)) + (2 * 28 + 1) * 2048,
    "hf_total": hf_total, "difference": int(mi.total_params(S16B)) + (2 * 28 + 1) * 2048 - hf_total,
    "active_B_embedding_both": round(mi.active_params(S16B) / 1e9, 3), "active_B_lm_head_only": round(mi.active_params(S16B) - 102400 * 2048, 0) / 1e9,
    "active_B_no_embedding": round(mi.active_params(S16B, count_embedding=False) / 1e9, 3),
}
R["E2_ratio_claims"] = {"16B_over_LLaMA2_flops (표 2)": round(74.4 / 187.9, 4), "16B_over_DS7B_flops (표 3)": round(74.4 / 183.5, 4),
                        "145B_over_67B": round(585.6 / 2057.5, 4), "142B_over_67B": round(374.6 / 2057.5, 4),
                        "16B_actual_over_LLaMA2_actual": round(mi.train_flops(S16B, 4096) / mi.train_flops(LL7B, 4096), 4),
                        "16B_actual_over_DS7B_actual": round(mi.train_flops(S16B, 4096) / mi.train_flops(DS7B, 4096), 4),
                        "params_16B_over_LLaMA2": round(16.4 / 6.7, 4), "params_145B_over_GShard137B": round(144.6 / 136.5, 4)}
# 게이트(라우터) 오버헤드: 세분화로 m배
R["E2_router_overhead_16B"] = {
    "gate_params_per_layer": 64 * 2048, "expert_params_each": 3 * 2048 * 1408,
    "gate_flops_over_active_ffn_flops": (2 * 2048 * 64) / (2 * 3 * 2048 * 1408 * 8),
    "if_m_were_1_same_active_params (16 experts, top-2, e=5632)": (2 * 2048 * 16) / (2 * 3 * 2048 * 5632 * 2),
}

# ---- E3. 균형 손실 (무작위 초기화, 고정 시드 한 번) ------------------------------------------------------
E3 = {}
d = 256
for tag, std in (("centroid_std_0.006 (논문 초기화)", 0.006), ("centroid_std_1/sqrt(d)", 1 / math.sqrt(d))):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 512, d, generator=g)
    cen = torch.randn(64, d, generator=g) * std
    s = mi.router_scores(x, cen)
    r = mi.topk_route(s, 6)
    f = mi.expert_load(r["mask"], 6)[0]
    E3[tag] = {"loss_over_alpha": round(float(mi.expert_balance_loss(s, r["mask"], 6)), 4), "f_max": round(float(f.max()), 3), "f_min": round(float(f.min()), 3),
               "gate_sum_mean": round(float(r["gate"].sum(-1).mean()), 4), "gate_max_mean": round(float(r["gate"].max(-1).values.mean()), 4),
               "uniform_gate_sum (K'/N')": round(6 / 64, 4), "device_loss_D8_over_alpha": round(float(mi.device_balance_loss(s, r["mask"], 6, 8)), 4),
               "device_tokens_max_over_mean_D8": round(float(mi.device_tokens(r["mask"], 8).max() / mi.device_tokens(r["mask"], 8).mean()), 3)}
R["E3_random_init_router_N64_K6_T512"] = E3

# 초기화 시점 공유 전문가 대 라우팅 전문가 출력 크기 (16B 모양: 공유 2, 라우팅 64, 6 활성, d=256, 전문가 중간 차원 44는 1408/32)
L = mi.DeepSeekMoELayer(256, 44, 64, 2, 6, seed=0)
with torch.no_grad():
    L.centroids.mul_(0.006 * math.sqrt(256))  # 논문 식 초기화 표준편차 0.006
x = torch.randn(1, 128, 256, generator=torch.Generator().manual_seed(1))
r = L.route(x)
ys, yr = L.shared_out(x), L.routed_out(x, r)
R["E3_shared_vs_routed_output_scale_at_init"] = {
    "rms_shared": round(float(ys.pow(2).mean().sqrt()), 4), "rms_routed": round(float(yr.pow(2).mean().sqrt()), 4),
    "ratio_routed_over_shared": round(float(yr.pow(2).mean().sqrt() / ys.pow(2).mean().sqrt()), 4),
    "gate_sum_mean": round(float(r["gate"].sum(-1).mean()), 4),
    "note": "전문가 가중치는 1/sqrt(fan_in) 정규 분포, 라우터 행은 표준편차 0.006. 고정 시드 한 번이며 논문 초기화(모든 가중치 0.006)가 아니다.",
}

# 로짓 기울기 닫힌 식 대 autograd (float64)
g = torch.Generator().manual_seed(2)
logits = torch.randn(3, 512, 64, dtype=torch.float64, generator=g, requires_grad=True)
s = torch.softmax(logits, -1)
mask = mi.topk_route(s.detach(), 6)["mask"]
mi.expert_balance_loss(s, mask, 6, 0.01).backward()
closed = mi.expert_balance_grad_logits(s.detach(), mask, 6, 0.01)
R["E3_gradient_closed_form_vs_autograd"] = {"max_abs_diff": float((logits.grad - closed).abs().max()), "max_abs_grad": float(closed.abs().max())}

# 장치 단위 대 전문가 단위: 같은 라우팅에서 두 손실
g = torch.Generator().manual_seed(3)
s = torch.softmax(1.5 * torch.randn(1, 512, 64, generator=g), -1)
mask = mi.topk_route(s, 6)["mask"]
R["E3_expert_vs_device_loss_same_routing"] = {
    "expert_loss": round(float(mi.expert_balance_loss(s, mask, 6)), 4),
    **{f"device_loss_D{D}": round(float(mi.device_balance_loss(s, mask, 6, D)), 4) for D in (1, 2, 4, 8, 16, 64)},
    **{f"device_max_over_mean_D{D}": round(float(mi.device_tokens(mask, D).max() / mi.device_tokens(mask, D).mean()), 3) for D in (2, 4, 8, 16)},
    "expert_max_over_mean": round(float(mask.sum(1).max() / mask.sum(1).mean()), 3),
}

# 허브 구성(하한 상계): 실제 softmax 점수와 라우터로 평가
hub_rows = {}
for N, K in [(4, 2), (16, 4), (64, 6), (63, 7), (64, 8), (128, 12), (160, 6)]:
    n_other = N - (K - 1)
    T = n_other * 2
    logits = torch.zeros(1, T, N)
    logits[..., : K - 1] = 0.5
    for t in range(T):
        logits[0, t, (K - 1) + (t % n_other)] = 30.0
    s = torch.softmax(logits.double(), -1)
    r = mi.topk_route(s, K)
    hub_rows[f"{N},{K}"] = {"measured_loss_over_alpha": round(float(mi.expert_balance_loss(s, r["mask"], K)), 5),
                            "closed_form_N/(K(N-K+1))": round(N / (K * (N - K + 1)), 5),
                            "hub_f": round(N / K, 3), "hub_P": float(s[..., : K - 1].mean()) if K > 1 else None,
                            "all_tokens_choose_hubs": bool(r["mask"][..., : K - 1].all()),
                            "grad_abs_max_on_hub_logits": float(mi.expert_balance_grad_logits(s, r["mask"], K)[..., : K - 1].abs().max()) if K > 1 else None,
                            "grad_abs_max_on_other_logits": float(mi.expert_balance_grad_logits(s, r["mask"], K)[..., K - 1:].abs().max()),
                            "T": T}
R["E3_hub_construction"] = hub_rows
s = torch.tensor([[[0.5, 0.5]] * 3 + [[0.0, 1.0]]])
r = mi.topk_route(s, 1)
R["E3_switch_n2_witness"] = float(mi.expert_balance_loss(s, r["mask"], 1))

# ---- E4. 용량을 둔다면: 정확한 기대 버림 ---------------------------------------------------------------
E4 = {}
for T in (512, 4096):
    for N, K in [(16, 2), (32, 4), (64, 8), (128, 16), (63, 7), (64, 6), (128, 12)]:
        mean = T * K / N
        row = {"mean_tokens_per_expert": round(mean, 2)}
        for cf in (1.0, 1.25, 1.5, 2.0):
            C = int(round(cf * mean))
            row[f"drop_pct_cf{cf}"] = round(100 * mi.expected_drop_fraction_topk(T, N, K, C), 3)
        E4[f"T={T},N'={N},K'={K}"] = row
R["E4_expected_drop_pct_balanced_random"] = E4

# ---- E5. 토큰이 닿는 장치 수 -------------------------------------------------------------------------
E5 = {}
for N, K, D in [(16, 2, 8), (32, 4, 8), (64, 8, 8), (128, 16, 8), (64, 6, 8), (64, 6, 4), (128, 12, 4), (160, 6, 8), (160, 6, 16)]:
    e = mi.expected_devices_touched(N, K, D)
    E5[f"N'={N},K'={K},D={D}"] = {"expected_devices": round(e, 3), "fraction_of_D": round(e / D, 3)}
R["E5_expected_devices_touched"] = E5

# ---- E6. 표 1, 2의 표본 오차 (문항 수는 표준 분할 크기를 가정) --------------------------------------------
N_ITEMS = {"HellaSwag": 10042, "PIQA": 1838, "ARC-easy": 2376, "ARC-challenge": 1172, "RACE-middle": 1436, "RACE-high": 3498, "HumanEval": 164,
           "MBPP": 500, "TriviaQA": 11313, "NaturalQuestions": 3610, "GSM8K": 1319, "MATH": 5000, "MMLU": 14042, "WinoGrande": 1267,
           "CEval": 1346, "CMMLU": 11582}
T1 = {  # 표 1, 표 8, 표 9의 DeepSeekMoE, GShard, GShard x1.5, Dense x16 (정확도·Pass@1·EM, %)
    "HellaSwag": dict(GShard=50.5, DeepSeekMoE=54.8, G15=54.4, D16=55.1), "PIQA": dict(GShard=70.6, DeepSeekMoE=72.3, G15=71.1, D16=71.9),
    "ARC-easy": dict(GShard=43.9, DeepSeekMoE=49.4, G15=47.3, D16=51.9), "ARC-challenge": dict(GShard=31.6, DeepSeekMoE=34.3, G15=34.1, D16=33.8),
    "RACE-middle": dict(GShard=42.1, DeepSeekMoE=44.0, G15=46.4, D16=46.3), "RACE-high": dict(GShard=30.4, DeepSeekMoE=31.7, G15=32.4, D16=33.0),
    "HumanEval": dict(GShard=3.7, DeepSeekMoE=4.9, G15=3.0, D16=4.3), "MBPP": dict(GShard=0.2, DeepSeekMoE=2.2, G15=2.6, D16=2.2),
    "TriviaQA": dict(GShard=10.2, DeepSeekMoE=16.6, G15=15.7, D16=16.5), "NaturalQuestions": dict(GShard=3.2, DeepSeekMoE=5.7, G15=4.7, D16=6.3),
}


def two_prop(p1, p2, n):
    k1, k2 = round(p1 * n / 100), round(p2 * n / 100)
    a, b = k1 / n, k2 / n
    se = math.sqrt(a * (1 - a) / n + b * (1 - b) / n)
    diff = b - a
    z = diff / se if se > 0 else float("inf")
    p_z = 2 * (1 - stats.norm.cdf(abs(z)))
    p_f = stats.fisher_exact([[k2, n - k2], [k1, n - k1]])[1]
    return {"k_first": k1, "k_second": k2, "diff_pp": round(100 * diff, 2), "ci95_pp": [round(100 * (diff - 1.96 * se), 2), round(100 * (diff + 1.96 * se), 2)],
            "p_wald": p_z, "p_fisher": p_f}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [None] * len(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


E6 = {}
for cmp_name, a, b in (("DeepSeekMoE vs GShard (표 1, 같은 총·활성 파라미터)", "GShard", "DeepSeekMoE"), ("DeepSeekMoE vs GShard x1.5 (표 8)", "G15", "DeepSeekMoE"),
                       ("DeepSeekMoE vs Dense x16 (표 9)", "D16", "DeepSeekMoE")):
    rows_, ps = {}, []
    for bench, v in T1.items():
        res = two_prop(v[a], v[b], N_ITEMS[bench])
        half = two_prop(v[a], v[b], N_ITEMS[bench] // 2)
        res["p_fisher_if_n_halved"] = half["p_fisher"]
        rows_[bench] = res
        ps.append(res["p_fisher"])
    adj = holm(ps)
    for (bench, res), pa in zip(rows_.items(), adj):
        res["p_fisher_holm"] = pa
    E6[cmp_name] = rows_
R["E6_table1_8_9_item_level_tests"] = E6

T2 = {  # 표 2: 16B, LLaMA2 7B, DeepSeek 7B
    "HellaSwag": (77.1, 75.6, 75.4), "PIQA": (80.2, 78.0, 79.2), "ARC-easy": (68.1, 69.1, 67.9), "ARC-challenge": (49.8, 49.0, 48.1),
    "RACE-middle": (61.9, 60.7, 63.2), "RACE-high": (46.4, 45.8, 46.5), "GSM8K": (18.8, 15.5, 17.4), "MATH": (4.3, 2.6, 3.3),
    "HumanEval": (26.8, 14.6, 26.2), "MBPP": (39.2, 21.8, 39.0), "TriviaQA": (64.8, 63.8, 59.7), "NaturalQuestions": (25.5, 25.5, 22.2),
    "MMLU": (45.0, 45.8, 48.2), "WinoGrande": (70.2, 69.6, 70.5), "CEval": (40.6, 33.9, 45.0), "CMMLU": (42.5, 32.6, 47.2),
}
E6b = {}
for label, idx in (("16B vs LLaMA2 7B", 1), ("16B vs DeepSeek 7B", 2)):
    rows_, ps = {}, []
    for bench, v in T2.items():
        n = N_ITEMS.get(bench, 3610)
        res = two_prop(v[idx], v[0], n)
        rows_[bench] = res
        ps.append(res["p_fisher"])
    for (bench, res), pa in zip(rows_.items(), holm(ps)):
        res["p_fisher_holm"] = pa
    E6b[label] = rows_
R["E6_table2_item_level_tests"] = E6b

(here / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps({k: R[k] for k in ("E1_combinations", "E2_16B_vs_HF_safetensors", "E2_paper_formula_flops_T", "E3_hub_construction")}, ensure_ascii=False, indent=1, default=float))
