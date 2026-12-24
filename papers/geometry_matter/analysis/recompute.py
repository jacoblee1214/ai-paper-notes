"""GeoSR(arXiv:2603.26639) 표 재계산과 표본 오차 민감도. 표 인쇄값과 공개 문항 수만 쓴다(난수·모델 추론 없음).

입력: analysis/table2_data.py (논문 표 옮김, 공개 DSR-Bench·VSI-Bench 문항 수)
출력: analysis/recompute_results.json
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   (저장소 루트의 analysis 폴더에서 실행해도 됨)
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from table2_data import *  # noqa: E402,F401,F403


def ncdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def p_two(z):
    return 2 * (1 - ncdf(abs(z)))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


out = {}

# ---------------------------------------------------------------- A. 평균 재계산
a = {}
a["table1_mean_of_8"] = {
    k: {"reported": v[8], "recomputed": round(sum(v[:8]) / 8, 2), "diff": round(sum(v[:8]) / 8 - v[8], 2)}
    for k, v in T1_FULL.items()
}
a["table3_mean_of_8"] = {
    k: {"reported": v[8], "recomputed": round(sum(v[:8]) / 8, 2), "diff": round(sum(v[:8]) / 8 - v[8], 2)}
    for k, v in T3.items()
}
ntot = sum(N_RELEASED.values())
w = [N_RELEASED[c] for c in COLS]


def dyn_avgs(v):
    wavg = sum(x * y for x, y in zip(v[:13], w)) / ntot
    uavg = sum(v[:13]) / 13
    return {"reported": v[13], "weighted_by_released_n": round(wavg, 2), "unweighted_13": round(uavg, 2),
            "diff_weighted": round(wavg - v[13], 2)}


a["table2_weighted_vs_unweighted"] = {k: dyn_avgs(v) for k, v in T2.items()}
a["table4_weighted_vs_unweighted"] = {k: dyn_avgs(v) for k, v in T4.items()}
# 표 2·4 GeoSR 행 일치, 표 3·4 (a)행과 표 1·2 일치
a["row_a_equals_main"] = {"table3_a_eq_table1": T3["a_full"] == T1["GeoSR"],
                          "table4_a_eq_table2": T4["a_full"] == T2["GeoSR"]}
# 격자(GRIM) 점검: 공개 문항 수로 소수 첫째 자리 값이 만들어질 수 있는가
grim = {}
for name in ["GeoSR", "GSM", "VG-LLM", "Qwen2.5-VL-7B"]:
    bad = []
    for c, v in zip(COLS, T2[name][:13]):
        k = N_RELEASED[c]
        if not any(abs(100 * i / k - v) < 0.0501 for i in range(k + 1)):
            bad.append(c)
    grim[name] = {"n_fail_of_13": len(bad), "cells": bad}
a["grim_with_released_n_table2"] = grim
tot_cells = fail_cells = 0
for name, v in T2.items():
    for c, x in zip(COLS, v[:13]):
        k = N_RELEASED[c]
        tot_cells += 1
        if not any(abs(100 * i / k - x) < 0.0501 for i in range(k + 1)):
            fail_cells += 1
a["grim_table2_all_rows"] = {"cells": tot_cells, "fail": fail_cells}
out["A_recompute"] = a

# ---------------------------------------------------------------- B. 표본 오차 민감도
RHOS = [0.0, 0.5, 0.7, 0.9]


def se_pair_dyn(p1, p2, n, rho):
    v1, v2 = p1 * (1 - p1), p2 * (1 - p2)
    return math.sqrt(max((v1 + v2 - 2 * rho * math.sqrt(v1 * v2)) / n, 0))


def dyn_cmp(label, x, y, n=1450):
    p1, p2 = x / 100, y / 100
    d = p1 - p2
    rec = {"label": label, "diff_pts": round(100 * d, 2)}
    for r in RHOS:
        se = se_pair_dyn(p1, p2, n, r)
        rec[f"z_rho{r}"] = round(d / se, 2)
        rec[f"need_pts_rho{r}"] = round(100 * 1.96 * se, 2)
    # z=1.96이 되는 상관 (이보다 크면 유의)
    v1, v2 = p1 * (1 - p1), p2 * (1 - p2)
    need = (abs(d) / 1.96) ** 2 * n  # = v1+v2-2 rho sqrt(v1 v2)
    rec["rho_star"] = round((v1 + v2 - need) / (2 * math.sqrt(v1 * v2)), 3)
    return rec


tot = lambda r: r[13]
d = {}
d["dynamic_n1450"] = [
    dyn_cmp("a 전체 - f 기하 없음", T4["a_full"][13], T4["f_no_geo"][13]),
    dyn_cmp("a 전체 - e 단순 융합", T4["a_full"][13], T4["e_orifus_only"][13]),
    dyn_cmp("f 기하 없음 - e 단순 융합 (기하가 해롭다)", T4["f_no_geo"][13], T4["e_orifus_only"][13]),
    dyn_cmp("a 전체 - d 융합만(마스킹 효과)", T4["a_full"][13], T4["d_geofus_only"][13]),
    dyn_cmp("d 융합만 - f 기하 없음", T4["d_geofus_only"][13], T4["f_no_geo"][13]),
    dyn_cmp("a 전체 - GSM(게재 수치)", T2["GeoSR"][13], T2["GSM"][13]),
    dyn_cmp("e 단순 융합(저자 재구현) - GSM(게재)", T4["e_orifus_only"][13], T2["GSM"][13]),
    dyn_cmp("f 기하 없음 - GSM(게재)", T4["f_no_geo"][13], T2["GSM"][13]),
    dyn_cmp("a 전체 - VG-LLM(게재)", T2["GeoSR"][13], T2["VG-LLM"][13]),
]
d["dynamic_n1484_check"] = [dyn_cmp("a - f (n=1484)", 66.1, 64.0, 1484), dyn_cmp("f - e (n=1484)", 64.0, 62.8, 1484)]


def se_vsi(vals, n_by, rho, other):
    v1 = [(x / 100) * (1 - x / 100) / n_by[c] for x, c in zip(vals, VSI_COLS)]
    v2 = [(x / 100) * (1 - x / 100) / n_by[c] for x, c in zip(other, VSI_COLS)]
    cov = [rho * math.sqrt(a_ * b_) for a_, b_ in zip(v1, v2)]
    var = sum(a_ + b_ - 2 * c for a_, b_, c in zip(v1, v2, cov)) / 64
    return math.sqrt(var)


def vsi_cmp(label, x, y):
    dd = (sum(x[:8]) - sum(y[:8])) / 8
    rec = {"label": label, "diff_pts": round(dd, 2)}
    for r in RHOS:
        se = se_vsi(x, N_VSI, r, y) * 100
        rec[f"z_rho{r}"] = round(dd / se, 2)
        rec[f"need_pts_rho{r}"] = round(1.96 * se, 2)
    return rec


d["static_avg_of_8_upper_bound"] = [
    vsi_cmp("a 전체 - f 기하 없음", T3["a_full"], T3["f_no_geo"]),
    vsi_cmp("a 전체 - e 단순 융합", T3["a_full"], T3["e_orifus_only"]),
    vsi_cmp("e 단순 융합 - f 기하 없음 (기하의 이득)", T3["e_orifus_only"], T3["f_no_geo"]),
    vsi_cmp("a 전체 - d 융합만(마스킹 효과)", T3["a_full"], T3["d_geofus_only"]),
    vsi_cmp("a 전체 - VG-LLM(게재)", T1["GeoSR"], T1["VG-LLM"]),
    vsi_cmp("e 단순 융합(저자 재구현) - VG-LLM(게재)", T3["e_orifus_only"], T1["VG-LLM"]),
]
out["B_sampling"] = d

# 유형별 (a) 대 (f), (e) 대 (f), Holm
per = {}
for tag, A, Bv in [("dyn_a_vs_f", T4["a_full"], T4["f_no_geo"]), ("dyn_e_vs_f", T4["e_orifus_only"], T4["f_no_geo"])]:
    rows = []
    for c, x, y in zip(COLS, A[:13], Bv[:13]):
        n = N_RELEASED[c]
        p1, p2 = x / 100, y / 100
        se = se_pair_dyn(p1, p2, n, 0.7)
        z = (p1 - p2) / se if se > 0 else 0
        rows.append({"type": c, "n": n, "diff": round(x - y, 1), "z_rho0.7": round(z, 2), "p": p_two(z)})
    adj = holm([r["p"] for r in rows])
    for r, ap in zip(rows, adj):
        r["p_holm"] = round(ap, 4)
        r["p"] = round(r["p"], 4)
    per[tag] = {"rows": rows, "n_sig_raw_05": sum(r["p"] < .05 for r in rows), "n_sig_holm_05": sum(r["p_holm"] < .05 for r in rows),
                "n_negative": sum(r["diff"] < 0 for r in rows), "n_positive": sum(r["diff"] > 0 for r in rows)}
for tag, A, Bv in [("sta_a_vs_f", T3["a_full"], T3["f_no_geo"]), ("sta_e_vs_f", T3["e_orifus_only"], T3["f_no_geo"]),
                   ("sta_a_vs_vgllm", T1["GeoSR"], T1["VG-LLM"])]:
    rows = []
    for c, x, y in zip(VSI_COLS, A[:8], Bv[:8]):
        n = N_VSI[c]
        p1, p2 = x / 100, y / 100
        se = se_pair_dyn(p1, p2, n, 0.7)
        z = (p1 - p2) / se
        rows.append({"type": c, "n": n, "diff": round(x - y, 1), "z_rho0.7": round(z, 2), "p": p_two(z)})
    adj = holm([r["p"] for r in rows])
    for r, ap in zip(rows, adj):
        r["p_holm"] = round(ap, 4)
        r["p"] = round(r["p"], 4)
    per[tag] = {"rows": rows, "n_sig_raw_05": sum(r["p"] < .05 for r in rows), "n_sig_holm_05": sum(r["p_holm"] < .05 for r in rows),
                "n_negative": sum(r["diff"] < 0 for r in rows), "n_positive": sum(r["diff"] > 0 for r in rows)}
out["B_per_type_rho0.7"] = per

# ---------------------------------------------------------------- C. 표 5: 시험 집합에서 고른 하이퍼파라미터
sel = []
for name, tab in [("gamma", T5_GAMMA), ("beta", T5_BETA)]:
    best = max(tab.values())
    for k, v in tab.items():
        rec = {"param": name, "value": k, "avg": v, "gap_to_best": round(best - v, 1)}
        for r in (0.7, 0.9):
            se = se_pair_dyn(best / 100, v / 100, 1450, r)
            rec[f"z_rho{r}"] = round((best - v) / 100 / se, 2) if best != v else 0
        sel.append(rec)
out["C_table5_selected_on_test"] = sel

# ---------------------------------------------------------------- D. 기하 없는 미세조정 기준선이 이득 대부분을 설명하는가
base_dyn, base_sta = T2["Qwen2.5-VL-7B"][13], T1_FULL["Qwen2.5-VL-7B"][8]
D = {
    "dynamic": {"zero_shot_qwen2.5vl_7b": base_dyn, "f_no_geo_finetuned": T4["f_no_geo"][13], "a_full": T4["a_full"][13],
                "gain_finetune_no_geo": round(T4["f_no_geo"][13] - base_dyn, 1), "gain_geosr_over_no_geo": round(T4["a_full"][13] - T4["f_no_geo"][13], 1),
                "geosr_share_of_total_gain_pct": round(100 * (T4["a_full"][13] - T4["f_no_geo"][13]) / (T4["a_full"][13] - base_dyn), 1),
                "f_no_geo_minus_GSM_published": round(T4["f_no_geo"][13] - T2["GSM"][13], 1),
                "a_minus_GSM_published": round(T4["a_full"][13] - T2["GSM"][13], 1)},
    "static": {"zero_shot_qwen2.5vl_7b": base_sta, "f_no_geo_finetuned": T3["f_no_geo"][8], "a_full": T3["a_full"][8],
               "gain_finetune_no_geo": round(T3["f_no_geo"][8] - base_sta, 1), "gain_geosr_over_no_geo": round(T3["a_full"][8] - T3["f_no_geo"][8], 1),
               "geosr_share_of_total_gain_pct": round(100 * (T3["a_full"][8] - T3["f_no_geo"][8]) / (T3["a_full"][8] - base_sta), 1),
               "f_no_geo_minus_VGLLM_published": round(T3["f_no_geo"][8] - T1["VG-LLM"][8], 1),
               "a_minus_VGLLM_published": round(T3["a_full"][8] - T1["VG-LLM"][8], 1),
               "e_rerun_minus_VGLLM_published": round(T3["e_orifus_only"][8] - T1["VG-LLM"][8], 1)},
}
D["dynamic"]["e_rerun_minus_GSM_published"] = round(T4["e_orifus_only"][13] - T2["GSM"][13], 1)
out["D_decomposition"] = D

# ---------------------------------------------------------------- E. 파라미터·메모리·학습량 산술 (공개 체크포인트 index.json, trainer_state.json)
H = 3584
gate = 2 * H * H + H          # Linear(2H -> H) + bias
ln2 = 2 * 2 * H               # 두 LayerNorm (weight+bias)
mha = 3 * H * H + 3 * H + H * H + H   # in_proj + out_proj
E = {
    "ckpt_static_params_B": round(18550462464 / 2 / 1e9, 4),
    "ckpt_dynamic_params_B": round(18472907776 / 2 / 1e9, 4),
    "qwen25vl7b_official_params_B": round(16584333312 / 2 / 1e9, 4),
    "paper_table6": {"qwen": 8.76, "w_geo": 9.16, "geosr": 9.23},
    "dynamic_ckpt_minus_official_backbone_B": round(18472907776 / 2 / 1e9 - 16584333312 / 2 / 1e9, 3),
    "paper_geosr_minus_paper_qwen_B": round(9.23 - 8.76, 2),
    "geosr_extra_vs_naive_closed_form_B": round((gate + ln2 + mha) / 1e9, 4),
    "paper_geosr_minus_wgeo_B": round(9.23 - 9.16, 2),
    "weights_GB_bf16": {"qwen_paper": round(8.76 * 2, 2), "wgeo_paper": round(9.16 * 2, 2), "geosr_paper": round(9.23 * 2, 2)},
    "peak_mem_paper_GB": {"qwen": 18.04, "wgeo": 18.81, "geosr": 18.95},
    "train": {
        "static_steps": 4656, "static_batch_paper": 64, "static_samples_from_steps": 4656 * 64,
        "static_spar234k_plus_llavahound64k": 234000 + 64000,  # README의 spar_234k.json, llava_hound_64k.json (파일명 기준 근사)
        "static_runtime_h": round(72260.7648 / 3600, 2), "static_paper_hours": 14,
        "dynamic_steps": 1718, "dynamic_batch_paper": 32, "dynamic_samples_from_steps": 1718 * 32,
        "dsr_train_rows_in_released_parquet": 55182,
        "dynamic_runtime_h": round(68908.423 / 3600, 2), "dynamic_paper_hours": 20,
        "static_warmup_implied_steps": round(50 * 1e-5 / 3.5714285714285718e-06, 1), "static_warmup_paper": 150,
    },
}
out["E_arithmetic"] = E

(HERE / "recompute_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote recompute_results.json")
