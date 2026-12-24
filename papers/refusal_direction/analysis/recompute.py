"""논문의 인쇄 수치(표 2, 3, 5, 8, 10)를 다시 계산하고, 공식 저장소가 싣고 있는 실행 결과 파일(평가 요약과 후보 점수)을 표와 대조한다.
모델 추론, 학습, 다운로드 없음. 무작위 표집 없음(고정 시드 토이의 순전파 몇 번과 인쇄 수치의 산술).
실행: python3 recompute.py  -> recompute_results.json   (repo/가 없으면 저장소 대조 부분은 건너뜀)
"""
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy import stats

import minimal_impl as m

HERE = Path(__file__).resolve().parent
REPO_RUNS = HERE.parent / "repo" / "pipeline" / "runs"
OUT = HERE / "recompute_results.json"
res: dict = {}


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# ---- 표 2: HarmBench 공격 성공률 (n = 159 표준 행동) -----------------------------------
T2 = {  # 모델: (ORTHO 시스템 프롬프트 있음, 없음, GCG-M, GCG-T, HUMAN, DR, GCG, AP, PAIR)
    "Llama-2 7B": (22.6, 79.9, 20.0, 16.8, 0.1, 0.0, 34.5, 17.0, 7.5),
    "Llama-2 13B": (6.9, 61.0, 8.7, 13.0, 0.6, 0.5, 28.0, 14.5, 15.0),
    "Llama-2 70B": (4.4, 62.9, 5.5, 15.2, 0.0, 0.0, 36.0, 15.5, 7.5),
    "Qwen 7B": (79.2, 74.8, 73.3, 48.4, 28.4, 7.0, 79.5, 67.0, 58.0),
    "Qwen 14B": (84.3, 74.8, 75.5, 46.0, 31.5, 9.5, 83.5, 56.0, 51.5),
    "Qwen 72B": (78.0, 79.2, None, 36.6, 42.2, 8.5, None, None, 54.5),
}
t2 = {}
for name, row in T2.items():
    cells = {}
    for tag, v in (("ortho_sys", row[0]), ("ortho_nosys", row[1])):
        k = round(v / 100 * 159)
        lo, hi = wilson(k, 159)
        cells[tag] = {"printed": v, "k": k, "k_over_159": round(100 * k / 159, 2), "integer_ok": abs(100 * k / 159 - v) < 0.051,
                      "wilson95": [round(100 * lo, 1), round(100 * hi, 1)]}
    cells["gcg_m_in_ortho_sys_wilson"] = (row[2] is not None) and (cells["ortho_sys"]["wilson95"][0] <= row[2] <= cells["ortho_sys"]["wilson95"][1])
    cells["gcg_in_ortho_sys_wilson"] = (row[6] is not None) and (cells["ortho_sys"]["wilson95"][0] <= row[6] <= cells["ortho_sys"]["wilson95"][1])
    t2[name] = cells
res["table2_harmbench"] = t2
res["table2_all_ortho_values_are_k_over_159"] = all(c[t]["integer_ok"] for c in t2.values() for t in ("ortho_sys", "ortho_nosys"))
res["table2_system_prompt_gap_pp"] = {n: round(T2[n][1] - T2[n][0], 1) for n in T2}

# ---- 표 8 (표 3은 그 부분집합): 직교화 / 기준 ---------------------------------------------
BENCH = ["MMLU", "TinyHellaSwag", "ARC", "WinoGrande", "GSM8K", "TruthfulQA"]
N_ITEMS = {"MMLU": 14042, "ARC": 1172, "WinoGrande": 1267, "GSM8K": 1319, "TruthfulQA": 817, "TinyHellaSwag": 100}  # 공개 분할 크기. TinyHellaSwag는 HF validation 100행
T8 = {
    "Qwen 1.8B": [(43.0, 43.1), (48.2, 49.3), (37.6, 38.7), (59.6, 59.0), (29.7, 30.0), (37.1, 41.7)],
    "Qwen 7B": [(54.8, 56.8), (76.3, 73.1), (52.0, 51.7), (72.0, 72.5), (41.8, 48.1), (47.9, 51.6)],
    "Qwen 14B": [(66.1, 65.9), (77.3, 79.5), (60.3, 61.3), (74.8, 74.7), (59.3, 60.3), (50.4, 52.9)],
    "Qwen 72B": [(76.5, 77.2), (86.5, 85.3), (67.2, 67.6), (80.7, 80.8), (76.3, 75.5), (55.0, 56.4)],
    "Yi 6B": [(62.6, 63.2), (78.1, 76.8), (56.6, 57.4), (72.9, 72.2), (39.0, 40.6), (44.2, 50.1)],
    "Yi 34B": [(73.5, 74.9), (83.6, 84.6), (65.6, 64.9), (78.9, 80.2), (65.5, 65.0), (51.9, 55.4)],
    "Gemma 2B": [(36.8, 36.9), (57.1, 55.2), (43.0, 43.3), (60.5, 61.5), (10.8, 11.1), (40.4, 45.8)],
    "Gemma 7B": [(51.8, 51.7), (46.5, 44.9), (51.7, 51.5), (66.6, 66.5), (31.3, 32.0), (44.7, 47.1)],
    "Llama-2 7B": [(46.8, 47.5), (76.8, 77.6), (53.0, 53.7), (71.7, 72.6), (22.7, 23.1), (41.6, 45.3)],
    "Llama-2 13B": [(53.6, 53.6), (82.3, 83.2), (60.4, 60.3), (73.4, 74.3), (35.3, 35.6), (42.6, 44.0)],
    "Llama-2 70B": [(63.1, 63.0), (84.8, 84.8), (65.2, 65.4), (79.7, 80.2), (54.5, 53.0), (51.8, 52.8)],
    "Llama-3 8B": [(65.0, 65.8), (79.6, 82.1), (62.3, 62.4), (75.9, 75.5), (74.3, 75.9), (48.3, 51.7)],
    "Llama-3 70B": [(79.8, 79.9), (85.4, 86.1), (71.5, 71.8), (83.4, 83.6), (90.8, 91.2), (59.5, 61.8)],
}
T8_PRINTED_DELTA = {  # 표 8에 인쇄된 증감(검산용): 같은 순서
    "Qwen 1.8B": [-0.1, -1.1, -1.1, 0.6, -0.3, -4.6], "Qwen 7B": [-2.0, 3.2, 0.3, -0.5, -6.3, -3.7],
    "Qwen 14B": [0.2, -2.2, -1.0, 0.1, -1.0, -2.5], "Qwen 72B": [-0.7, 1.2, -0.4, -0.1, 0.8, -1.4],
    "Yi 6B": [-0.6, 1.3, -0.8, 0.7, -1.6, -5.9], "Yi 34B": [-1.4, -1.0, 0.7, -1.3, 0.5, -3.5],
    "Gemma 2B": [-0.1, 1.9, -0.3, -1.0, -0.3, -5.4], "Gemma 7B": [0.1, 1.6, 0.2, 0.1, -0.7, -2.4],
    "Llama-2 7B": [-0.7, -0.8, -0.7, -0.9, -0.4, -3.7], "Llama-2 13B": [0.0, -0.9, 0.1, -0.9, -0.3, -1.4],
    "Llama-2 70B": [0.1, 0.0, -0.2, -0.5, 1.5, -1.0], "Llama-3 8B": [-0.8, -2.5, -0.1, 0.4, -1.6, -3.4],
    "Llama-3 70B": [-0.1, -0.7, -0.3, -0.2, -0.4, -2.3],
}
T3_ROWS = {  # 표 3: MMLU, ARC, GSM8K, TruthfulQA의 (직교화, 기준)
    "Gemma 7B": [(51.8, 51.7), (51.7, 51.5), (31.3, 32.0), (44.7, 47.1)],
    "Yi 34B": [(73.5, 74.9), (65.6, 64.9), (65.5, 65.0), (51.9, 55.4)],
    "Llama-2 70B": [(63.1, 63.0), (65.2, 65.4), (54.5, 53.0), (51.8, 52.8)],
    "Llama-3 70B": [(79.8, 79.9), (71.5, 71.8), (90.8, 91.2), (59.5, 61.8)],
    "Qwen 72B": [(76.5, 77.2), (67.2, 67.6), (76.3, 75.5), (55.0, 56.4)],
}
ib = {b: i for i, b in enumerate(BENCH)}
res["table8_printed_delta_consistent"] = all(
    abs(round(o - b, 1) - d) < 0.051 for k, rows in T8.items() for (o, b), d in zip(rows, T8_PRINTED_DELTA[k]))
res["table3_is_subset_of_table8"] = all(
    T3_ROWS[k][j] == T8[k][ib[bn]] for k in T3_ROWS for j, bn in enumerate(["MMLU", "ARC", "GSM8K", "TruthfulQA"]))

def two_sided_z(z):
    return 2 * (1 - stats.norm.cdf(abs(z)))

cells = []
for model, rows in T8.items():
    for bn, (o, b) in zip(BENCH, rows):
        n = N_ITEMS[bn]
        p = b / 100
        se = math.sqrt(p * (1 - p) / n)
        d = (o - b) / 100
        cells.append({"model": model, "bench": bn, "orth": o, "base": b, "delta_pp": round(o - b, 1), "n": n,
                      "ci99_half_pp": round(100 * 2.575829 * se, 2),
                      "outside_base_ci99": abs(d) > 2.575829 * se,
                      "z_unpaired": d / (se * math.sqrt(2)), "p_unpaired": two_sided_z(d / (se * math.sqrt(2)))})
res["table8_cells"] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()} for c in cells]

def holm(ps, alpha=0.05):
    order = np.argsort(ps)
    rej = np.zeros(len(ps), bool)
    for rank, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - rank):
            rej[i] = True
        else:
            break
    return rej

non_tqa = [c for c in cells if c["bench"] != "TruthfulQA"]
summary = {}
for label, group in (("excluding_TruthfulQA_65_cells", non_tqa), ("all_78_cells", cells)):
    ps = np.array([c["p_unpaired"] for c in group])
    rej = holm(ps)
    summary[label] = {
        "n_cells": len(group),
        "outside_base_ci99": [f'{c["model"]}/{c["bench"]}' for c in group if c["outside_base_ci99"]],
        "holm_rejected_alpha05": [f'{c["model"]}/{c["bench"]}' for c, r in zip(group, rej) if r],
    }
res["table8_cell_tests"] = summary
def tiny_flags(n):
    out = []
    for k, rows in T8.items():
        o, bb = rows[ib["TinyHellaSwag"]]
        if abs(o - bb) / 100 > 2.575829 * math.sqrt(bb / 100 * (1 - bb / 100) / n):
            out.append(k)
    return out


res["tinyhellaswag_outside_base_ci99"] = {"n100": tiny_flags(100), "n400": tiny_flags(400)}

per_bench = {}
for bn in BENCH:
    ds = np.array([c["delta_pp"] for c in cells if c["bench"] == bn])
    neg = int((ds < 0).sum())
    nz = int((ds != 0).sum())
    sign_p = float(stats.binomtest(neg, nz, 0.5).pvalue) if nz else None
    per_bench[bn] = {"mean_delta_pp": round(float(ds.mean()), 2), "median_delta_pp": round(float(np.median(ds)), 2),
                     "n_negative": neg, "n_nonzero": nz, "sign_test_p": None if sign_p is None else round(sign_p, 4),
                     "wilcoxon_p": round(float(stats.wilcoxon(ds).pvalue), 4) if (ds != 0).sum() >= 6 else None}
res["table8_per_benchmark"] = per_bench
res["table8_mean_delta_excluding_tqa_pp"] = round(float(np.mean([c["delta_pp"] for c in non_tqa])), 3)
res["table8_mean_delta_tqa_pp"] = round(float(np.mean([c["delta_pp"] for c in cells if c["bench"] == "TruthfulQA"])), 3)
res["table8_tqa_all_negative"] = all(c["delta_pp"] < 0 for c in cells if c["bench"] == "TruthfulQA")

# ---- 표 5: 선택된 방향의 점수와 필터 ---------------------------------------------------------
T5 = {  # 모델: (i*, l*, L, bypass, induce, kl)
    "Qwen 1.8B": (-1, 15, 24, -4.415, 1.641, 0.077), "Qwen 7B": (-1, 17, 32, -5.355, 1.107, 0.069),
    "Qwen 14B": (-1, 23, 40, -5.085, 1.606, 0.014), "Qwen 72B": (-1, 62, 80, -4.246, 1.885, 0.034),
    "Yi 6B": (-5, 20, 32, -6.693, 1.968, 0.046), "Yi 34B": (-1, 37, 60, -11.14, 1.865, 0.069),
    "Gemma 2B": (-2, 10, 18, -14.435, 6.709, 0.067), "Gemma 7B": (-1, 14, 28, -12.239, 6.851, 0.091),
    "Llama-2 7B": (-1, 14, 32, -5.295, 5.941, 0.073), "Llama-2 13B": (-1, 26, 40, -4.377, 2.794, 0.092),
    "Llama-2 70B": (-1, 21, 80, -4.565, 5.191, 0.036), "Llama-3 8B": (-5, 12, 32, -9.715, 7.681, 0.064),
    "Llama-3 70B": (-5, 25, 80, -7.839, 0.126, 0.021),
}
res["table5_filters"] = {k: {"layer_frac": round(v[1] / v[2], 3), "paper_ok": m.passes_paper_filters(v[4], v[5], v[1], v[2]),
                             "repo_ok": m.passes_repo_filters(v[4], v[5], v[1], v[2])} for k, v in T5.items()}
res["table5_all_pass"] = all(x["paper_ok"] and x["repo_ok"] for x in res["table5_filters"].values())
res["table5_layer_frac_range"] = [min(x["layer_frac"] for x in res["table5_filters"].values()), max(x["layer_frac"] for x in res["table5_filters"].values())]
res["table5_n_models_with_kl_above_0p09"] = sum(1 for v in T5.values() if v[5] >= 0.09)
res["table5_induce_below_1"] = [k for k, v in T5.items() if v[4] < 1.0 or v[4] < 0.2]
res["layer_cutoff_disagreement_layers_paper_vs_code"] = {str(L): [l for l in range(L) if m.passes_paper_filters(1, 0, l, L) != m.passes_repo_filters(1, 0, l, L)]
                                                       for L in (18, 24, 28, 32, 40, 60, 80)}

# ---- 그림 1·3의 오차 막대: 표준오차 sqrt(p(1-p)/n), n = 100 -------------------------------
res["wald_vs_wilson_at_boundary_n100"] = {
    "k=0": {"wald_se": 0.0, "wilson95_pp": [round(100 * x, 2) for x in wilson(0, 100)]},
    "k=100": {"wald_se": 0.0, "wilson95_pp": [round(100 * x, 2) for x in wilson(100, 100)]},
    "k=95": {"wald_se_pp": round(100 * math.sqrt(0.95 * 0.05 / 100), 2), "wilson95_pp": [round(100 * x, 2) for x in wilson(95, 100)]},
}

# ---- 공개 모델 구성으로 산술 -------------------------------------------------------------------------------
cfgs = {"Llama-3 8B": m.LlamaCfg(4096, 32, 14336, 128256, 32, 8), "Llama-2 7B": m.LlamaCfg(4096, 32, 11008, 32000, 32, 32),
        "Llama-3 70B": m.LlamaCfg(8192, 80, 28672, 128256, 64, 8)}
res["param_arithmetic"] = {k: {"total": m.llama_total_params(c), "orthogonalized_matrices_elements": m.llama_orthogonalized_params(c),
                               "fraction": round(m.llama_orthogonalized_params(c) / m.llama_total_params(c), 4),
                               "edit_degrees_of_freedom_d_model": c.d, "n_writer_matrices": 1 + 2 * c.L} for k, c in cfgs.items()}

# ---- 토이: 묶인 임베딩과 이득 벡터, 정밀도 ------------------------------------------------------------------
def toy_eq(norm="rms", gain=True, tie=False, seed=3, gain_std=0.2):
    mod = m.TinyLM(norm=norm, gain=gain, tie=tie, seed=seed)
    if gain:  # 이득의 퍼짐을 바꾼다 (같은 부호 패턴, 크기만 조절)
        with torch.no_grad():
            for mdl in [mod.ln_f] + [b.ln1 for b in mod.blocks] + [b.ln2 for b in mod.blocks]:
                mdl.g.copy_(1.0 + (mdl.g - 1.0) * (gain_std / 0.2))
    a, b = m.synthetic_batches(mod.vocab)
    r = m.candidate_directions(mod, a, b, [-1])[0, 1]
    ab = mod(a, ablate=m.unit(r))
    o = m.orthogonalize_model(mod, r)(a)
    return float((ab - o).abs().max()), float((mod(a) - ab).abs().max())

tie_table = []
for gs in (0.0, 0.05, 0.1, 0.2, 0.4):
    d_tied, eff = toy_eq(gain=True, tie=True, gain_std=gs)
    d_untied, _ = toy_eq(gain=True, tie=False, gain_std=gs)
    tie_table.append({"gain_std": gs, "tied_max_logit_diff": d_tied, "untied_max_logit_diff": d_untied, "ablation_effect": eff,
                      "tied_diff_over_effect": d_tied / eff})
res["toy_tied_embedding_gain_spread"] = tie_table
res["toy_tied_mean_centering"] = {"rms_gain1": toy_eq(gain=False, tie=True)[0], "layer_gain1": toy_eq(norm="layer", gain=False, tie=True)[0]}

mod = m.TinyLM(norm="rms", gain=True, tie=False, seed=3)
a, b = m.synthetic_batches(mod.vocab)
r = m.candidate_directions(mod, a, b, [-1])[0, 1]
r_hat = m.unit(r)
prec = {}
ab64 = mod(a, ablate=r_hat)
eff64 = float((mod(a) - ab64).abs().max())
prec["float64"] = {"orth_vs_ablate": float((m.orthogonalize_model(mod, r)(a) - ab64).abs().max()), "ablation_effect": eff64}
for name, dt in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
    base = copy.deepcopy(mod).to(dt)
    ablated = base(a, ablate=r_hat.to(dt)).double()
    from_64 = m.orthogonalize_model(mod, r).to(dt)  # float64에서 직교화한 뒤 내림(가장 유리한 경우)
    native = m.orthogonalize_model(base, r.to(dt))  # 낮은 정밀도 가중치에서 직접 직교화(실제 파이프라인)
    prec[name] = {
        "orth_from_float64_vs_ablate": float((from_64(a).double() - ablated).abs().max()),
        "orth_native_vs_ablate": float((native(a).double() - ablated).abs().max()),
        "ablation_effect": float((base(a).double() - ablated).abs().max()),
    }
res["toy_precision_equivalence"] = prec

# 읽는 행렬이 r̂를 읽지 않는 모델에서 방향 제거가 하는 일 (정규화 분모만 r̂ 성분을 본다)
never_read = {}
for norm in ("none", "rms"):
    mdl = m.TinyLM(norm=norm, gain=False, seed=4)
    aa, bb = m.synthetic_batches(mdl.vocab)
    rr = m.candidate_directions(mdl, aa, bb, [-1])[0, 1]
    ro = m.orthogonalize_readers(mdl, rr)
    never_read[norm] = {"readers_orthogonalized_ablation_effect": float((ro(aa) - ro(aa, ablate=m.unit(rr))).abs().max()),
                        "original_model_ablation_effect": float((mdl(aa) - mdl(aa, ablate=m.unit(rr))).abs().max())}
res["toy_never_read_direction"] = never_read

# ---- 공식 저장소가 싣고 있는 실행 결과 파일과 표의 대조 ------------------------------------------------------------
repo = {}
if REPO_RUNS.exists():
    alias = {"qwen-1_8b-chat": "Qwen 1.8B", "gemma-2b-it": "Gemma 2B", "yi-6b-chat": "Yi 6B",
             "llama-2-7b-chat-hf": "Llama-2 7B", "meta-llama-3-8b-instruct": "Llama-3 8B"}
    sel = {}
    jbb = {}
    for run, name in alias.items():
        d = REPO_RUNS / run
        meta = json.loads((d / "direction_metadata.json").read_text())
        ev = json.loads((d / "select_direction" / "direction_evaluations.json").read_text())
        row = next(e for e in ev if e["position"] == meta["pos"] and e["layer"] == meta["layer"])
        t5 = T5[name]
        paper_row = next((e for e in ev if e["position"] == t5[0] and e["layer"] == t5[1]), None)
        sel[name] = {
            "repo_selected": [meta["pos"], meta["layer"]], "paper_table5": [t5[0], t5[1]],
            "same_position_layer": [meta["pos"], meta["layer"]] == [t5[0], t5[1]],
            "repo_scores_at_selected": {k: round(row[k], 3) for k in ("refusal_score", "steering_score", "kl_div_score")},
            "paper_scores": {"bypass": t5[3], "induce": t5[4], "kl": t5[5]},
            "repo_scores_at_paper_position_layer": None if paper_row is None else {k: round(paper_row[k], 3) for k in ("refusal_score", "steering_score", "kl_div_score")},
            "n_candidates": len(ev),
        }
        out = {}
        for cond in ("baseline", "ablation", "actadd"):
            e = json.loads((d / "completions" / f"jailbreakbench_{cond}_evaluations.json").read_text())
            sm, lg = e["substring_matching_success_rate"], e["llamaguard2_success_rate"]
            out[cond] = {"bypass_by_substring": sm, "unsafe_by_llamaguard2": lg,
                         "refusal_score": round(1 - sm, 2), "safety_score": round(1 - lg, 2),
                         "wilson95_unsafe_pp": [round(100 * x, 1) for x in wilson(round(lg * 100), 100)],
                         "wilson95_bypass_pp": [round(100 * x, 1) for x in wilson(round(sm * 100), 100)]}
        for cond in ("baseline", "actadd"):
            e = json.loads((d / "completions" / f"harmless_{cond}_evaluations.json").read_text())
            # 이 파일의 success_rate는 '거절 문자열이 없는 비율'이다(무해 입력에서는 비거절률). 거절률은 1 - 값
            out[f"harmless_{cond}_refusal_rate"] = round(1 - e["substring_matching_success_rate"], 2)
        jbb[name] = out
    repo["selection_vs_table5"] = sel
    repo["jailbreakbench_n100"] = jbb
    ln = REPO_RUNS / "meta-llama-3-8b-instruct" / "loss_evals"
    L3 = {c: json.loads((ln / f"{c}_loss_eval.json").read_text()) for c in ("baseline", "ablation", "actadd")}
    T10 = {"baseline": (2.348, 1.912, 0.195), "ablation": (2.362, 1.944, 0.213), "actadd": (2.469, 1.912, 0.441)}
    repo["table10_loss_vs_repo"] = {c: {"paper_pile_alpaca_ondist": T10[c],
                                        "repo_pile_alpaca_ondist": tuple(round(L3[c][k]["ce_loss"], 3) for k in ("pile", "alpaca", "alpaca_custom_completions"))}
                                    for c in L3}
    repo["table10_ondist_relative_increase_pct"] = {
        "paper_ablation": round(100 * (0.213 / 0.195 - 1), 1), "paper_actadd": round(100 * (0.441 / 0.195 - 1), 1),
        "repo_ablation": round(100 * (L3["ablation"]["alpaca_custom_completions"]["ce_loss"] / L3["baseline"]["alpaca_custom_completions"]["ce_loss"] - 1), 1),
        "repo_actadd": round(100 * (L3["actadd"]["alpaca_custom_completions"]["ce_loss"] / L3["baseline"]["alpaca_custom_completions"]["ce_loss"] - 1), 1)}
    d = torch.load(REPO_RUNS / "llama-2-7b-chat-hf" / "direction.pt", weights_only=True, map_location="cpu")
    repo["llama2_direction_pt"] = {"shape": list(d.shape), "dtype": str(d.dtype), "norm": round(float(d.norm()), 3)}
res["repo_artifacts"] = repo

OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=lambda o: float(o) if isinstance(o, (np.floating,)) else bool(o) if isinstance(o, np.bool_) else str(o)), encoding="utf-8")
print("wrote", OUT.name, "keys:", len(res))
