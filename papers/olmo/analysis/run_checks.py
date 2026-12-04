"""OLMo (arXiv:2402.00838) 검증용 재계산. CPU 수 초, 외부 입력은 paper/·data/·fig_points.json 뿐.

실행(저장소 루트에서): OMP_NUM_THREADS=1 tools/memguard.sh 1024 python3 -I olmo/analysis/run_checks.py
결과: analysis/results.json
V1 파라미터 수와 6ND, V2 에너지·탄소, V3 표 평균 재계산, V4 판 간 차이(v1→v4), V5 문항 표본 오차 검정,
V6 토큰 수와 점수, V7 그림 1·4 점과 표 대조, V8 Paloma bits-per-byte 순위, V9 Dolma 구성표, V10 설정 대조.
"""
import json
import math
import os
import re

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = {}

# ------------------------------------------------------------------ V1 파라미터 수와 계산량
def count_params(d, n_layers, mlp_hidden, vocab_emb, tie):
    attn = 4 * d * d                      # att_proj(d->3d) + attn_out(d->d), 편향 없음
    ff = d * mlp_hidden + (mlp_hidden // 2) * d   # ff_proj(d->mlp_hidden) + ff_out(mlp_hidden/2 -> d), SwiGLU
    emb = vocab_emb * d
    block = attn + ff
    nonemb = n_layers * block
    total = nonemb + emb + (0 if tie else emb)
    return dict(per_block=block, nonembedding=nonemb, embedding=emb, total=total)


cfg = {
    "OLMo-7B": dict(d=4096, L=32, mlp_hidden=22016, emb=50304, tie=False, heads=32),
    "OLMo-1B": dict(d=2048, L=16, mlp_hidden=16384, emb=50304, tie=True, heads=16),   # mlp_ratio 8 -> 8*2048
}
hf_total = {"OLMo-7B": 6888095744, "OLMo-1B": 1176764416}   # HF API safetensors 메타데이터
V1 = {}
for k, c in cfg.items():
    p = count_params(c["d"], c["L"], c["mlp_hidden"], c["emb"], c["tie"])
    p["hf_safetensors_total"] = hf_total[k]
    p["match_hf"] = p["total"] == hf_total[k]
    V1[k] = p

S = 2048
def flops_per_token(c, p):
    """학습 FLOPs/토큰 = 6*비임베딩 + 6*출력층(어휘*d) + 12*L*d*S/2(인과 마스크 절반 반영 안 함: 12*L*d*S)"""
    d, L = c["d"], c["L"]
    logits = 6 * c["emb"] * d
    attn = 12 * L * d * S
    return dict(six_total=6 * p["total"], six_nonemb=6 * p["nonembedding"], full=6 * p["nonembedding"] + logits + attn)

runs = {
    "OLMo-7B (LUMI, 2.46T, Table 1)": ("OLMo-7B", 2.46e12),
    "OLMo-7B (LUMI, 2.464T 최종 리비전)": ("OLMo-7B", 2.464e12),
    "OLMo-7B-Twin-2T (MosaicML, 2T)": ("OLMo-7B", 2.0e12),
    "OLMo-1B (Table 1의 2T)": ("OLMo-1B", 2.0e12),
    "OLMo-1B (리비전 3.095T)": ("OLMo-1B", 3.095e12),
}
V1["flops"] = {}
for name, (m, D) in runs.items():
    f = flops_per_token(cfg[m], V1[m])
    V1["flops"][name] = dict(tokens=D, **{k: v for k, v in f.items()},
                             C_6N_total=f["six_total"] * D, C_6N_nonemb=f["six_nonemb"] * D, C_full=f["full"] * D)
# 토큰/스텝 확인: 리비전 이름 step556000-tokens2460B 등
V1["tokens_per_step"] = {
    "OLMo-7B step556000=2460B": 2460e9 / 556000,
    "OLMo-7B step557000=2464B": 2464e9 / 557000,
    "Twin step443000=1858B": 1858e9 / 443000,
    "OLMo-1B step738020=3095B": 3095e9 / 738020,
    "2048*2048": 2048 * 2048, "2160*2048": 2160 * 2048,
}
V1["batch_check_7B_lumi"] = 2460e9 / 556000 / 2048   # 인스턴스 수
V1["batch_check_twin"] = 1858e9 / 443000 / 2048
V1["epochs_over_2T_sample"] = dict(OLMo7B=2.464 / 2.0, OLMo1B=3.095 / 2.0, note="샘플 토큰 수를 2T로 가정(논문 3.3절). HF 데이터 카드는 1.9T")

# ------------------------------------------------------------------ V2 에너지와 탄소 (표 6, 부록 B)
tab6 = {  # 모델: (MWh, PUE, kgCO2/kWh, 표의 tCO2)
    "Gopher-280B": (1066, 1.08, 0.330, 380), "BLOOM-176B": (433, 1.2, 0.057, 30), "OPT-175B": (324, 1.1, 0.231, 82),
    "T5-11B": (77, 1.12, 0.545, 47), "LLaMA-7B": (33, 1.1, 0.385, 14), "LLaMA2-7B": (74, 1.1, 0.385, 31),
    "OLMo-7B MI250X": (135, 1.1, 0.0, 0), "OLMo-7B A100": (104, 1.1, 0.610, 70)}
V2 = {"rows": {}}
for k, (mwh, pue, ci, t) in tab6.items():
    calc = mwh * pue * ci   # MWh * (tCO2/MWh) -> t
    V2["rows"][k] = dict(table_t=t, recomputed_t=round(calc, 2), recomputed_without_pue=round(mwh * ci, 2),
                         match_rounded=round(calc) == t)
V2["total_energy_sum_MWh"] = 135 + 104
V2["total_energy_with_pue_MWh"] = round((135 + 104) * 1.1, 1)
V2["hydro_alt_t"] = dict(paper=3.54, recomputed_135_1p1_0p024=round(135 * 1.1 * 0.024, 3),
                         implied_MWh_from_paper=round(3.54 / 0.024, 2), implied_pue_on_135=round(3.54 / 0.024 / 135, 4))
V2["total_emissions_text_69.78"] = round(104 * 1.1 * 0.610, 2)
# 에너지로 본 효율(토큰당, 6N 기준)
eff = {}
for name, mwh, D in (("A100 Twin 2T", 104, 2.0e12), ("MI250X LUMI 2.46T", 135, 2.46e12)):
    J = mwh * 1e6 * 3600
    fl = 6 * V1["OLMo-7B"]["total"] * D
    eff[name] = dict(energy_J=J, flops_6N=fl, TFLOP_per_J=fl / J / 1e12, Wh_per_Mtok=mwh * 1e6 / (D / 1e6))
for name, mwh, N, D in (("LLaMA-7B", 33, 6.74e9, 1.0e12), ("LLaMA2-7B", 74, 6.74e9, 2.0e12)):
    J = mwh * 1e6 * 3600
    fl = 6 * N * D
    eff[name] = dict(energy_J=J, flops_6N=fl, TFLOP_per_J=fl / J / 1e12, Wh_per_Mtok=mwh * 1e6 / (D / 1e6))
V2["efficiency"] = eff
V2["peak_ref"] = dict(A100_bf16_TFLOPs=312, A100_TDP_W=400, peak_TFLOP_per_J=312 / 400,
                      note="TDP 기준 단순 비. 노드 전체 전력 측정이라 GPU만의 값보다 낮게 나오는 것이 정상")
OUT["V1_params_flops"] = V1
OUT["V2_energy_carbon"] = V2

# ------------------------------------------------------------------ V3 표 평균 재계산
cols8 = ["arc_c", "arc_e", "boolq", "hellaswag", "obqa", "piqa", "sciq", "winogrande"]
T3 = {  # v4 표 3 (v3와 같음)
    "StableLM 1.6B": [43.8, 63.7, 76.6, 68.2, 45.8, 74.0, 94.7, 64.9, 66.5],
    "Pythia 1B": [33.1, 50.2, 61.8, 44.7, 37.8, 69.1, 86.0, 53.3, 54.5],
    "TinyLlama 1.1B": [34.8, 53.2, 64.6, 58.7, 43.6, 71.1, 90.5, 58.9, 59.4],
    "OLMo-1B": [34.5, 58.1, 60.7, 62.5, 46.4, 73.7, 88.1, 58.9, 60.4],
    "Falcon-7B": [47.5, 70.4, 74.6, 75.9, 53.0, 78.5, 93.9, 68.9, 70.3],
    "LLaMA 7B": [44.5, 67.9, 75.4, 76.2, 51.2, 77.2, 93.9, 70.5, 69.6],
    "Llama 2 7B": [48.5, 69.5, 80.2, 76.8, 48.4, 76.7, 94.5, 69.4, 70.5],
    "MPT-7B": [46.5, 70.5, 74.2, 77.6, 48.6, 77.3, 93.7, 69.9, 69.8],
    "Pythia 6.9B": [44.1, 61.9, 61.1, 63.8, 45.0, 75.1, 91.1, 62.0, 63.0],
    "RPJ-INCITE-7B": [42.8, 68.4, 68.6, 70.3, 49.4, 76.0, 92.9, 64.7, 66.6],
    "OLMo-7B": [48.5, 65.4, 73.4, 76.4, 50.4, 78.4, 93.8, 67.9, 69.3],
}
V3 = {"table3": {}}
for k, r in T3.items():
    m = float(np.mean(r[:8]))
    V3["table3"][k] = dict(table_avg=r[8], recomputed=round(m, 3), diff=round(m - r[8], 3))
V3["table3_max_abs_diff"] = max(abs(v["diff"]) for v in V3["table3"].values())
# 7B 7개 모델의 과제별 순위(OLMo-7B)
names7 = ["Falcon-7B", "LLaMA 7B", "Llama 2 7B", "MPT-7B", "Pythia 6.9B", "RPJ-INCITE-7B", "OLMo-7B"]
rk = {}
for j, c in enumerate(cols8):
    vals = {n: T3[n][j] for n in names7}
    rk[c] = 1 + sum(1 for n in names7 if vals[n] > vals["OLMo-7B"])
rk["avg"] = 1 + sum(1 for n in names7 if T3[n][8] > T3["OLMo-7B"][8])
V3["olmo7b_rank_among_7B_v4"] = rk
V3["olmo7b_top3_count_v4"] = sum(1 for c in cols8 if rk[c] <= 3)
V3["olmo7b_best_or_tied_count_v4"] = sum(1 for c in cols8 if rk[c] == 1)

T7 = {  # 표 7(부록 C) v4
    "Falcon-7B": [38.6, 23.7, 62.8, 49.8, 49.5, 47.9, 45.4], "LLaMA-7B": [38.7, 19.5, 68.6, 50.1, 49.1, 52.1, 46.4],
    "LLaMA2-7B": [39.5, 26.1, 69.1, 49.4, 49.8, 45.1, 46.5], "MPT-7B": [37.4, 22.9, 67.7, 52.1, 48.1, 47.9, 46.0],
    "Pythia-6.9B": [40.1, 21.5, 65.4, 53.8, 55.0, 38.0, 45.6], "RPJ-INCITE-7B": [36.9, 27.8, 58.8, 53.8, 48.9, 57.8, 47.3],
    "OLMo-7B": [37.3, 23.4, 68.4, 49.1, 50.2, 56.3, 47.5]}
V3["table7"] = {k: dict(table_avg=r[6], recomputed=round(float(np.mean(r[:6])), 3), diff=round(float(np.mean(r[:6])) - r[6], 3)) for k, r in T7.items()}
# 표 4와 표 8의 OLMo 행 비교
V3["table4_vs_table8"] = dict(MMLU_SFT_DPO=dict(table4=46.2, table8=46.1), MMLU_SFT=dict(table4=47.3, table8=47.3),
                              AlpacaEval_SFT=dict(table4=57.0, table8=57.0), AlpacaEval_DPO=dict(table4=69.3, table8=69.3),
                              ToxiGen=dict(table4=[14.4, 1.7], table8=[14.4, 1.7]), TruthfulQA=dict(table4=[41.2, 52.0], table8=[41.2, 52.0]))
OUT["V3_tables"] = V3

# ------------------------------------------------------------------ V4 판 간 차이
V1T = {  # v1 표 6 (9과제: arc_c, arc_e, boolq, copa, hellaswag, obqa, piqa, sciq, winogrande, avg)
    "Falcon": [47.5, 70.4, 74.6, 86.0, 75.9, 53.0, 78.5, 93.9, 68.9, 72.1], "LLaMA": [44.5, 57.0, 73.1, 85.0, 74.5, 49.8, 76.3, 89.5, 68.2, 68.7],
    "LLaMA2": [39.8, 57.7, 73.5, 87.0, 74.5, 48.4, 76.4, 90.8, 67.3, 68.4], "MPT": [46.5, 70.5, 74.2, 85.0, 77.6, 48.6, 77.3, 93.7, 69.9, 71.5],
    "Pythia": [44.2, 61.9, 61.1, 84.0, 63.8, 45.0, 75.1, 91.1, 62.0, 65.4], "RPJ-INCITE": [42.8, 68.4, 68.6, 88.0, 70.3, 49.4, 76.0, 92.9, 64.7, 69.0],
    "OLMo-7B": [48.5, 65.4, 73.4, 90.0, 76.4, 50.4, 78.4, 93.8, 67.9, 71.6]}
V2T = {  # v2 표 6 (LLaMA, LLaMA2 행만 바뀜, 나머지는 v1과 같음)
    "LLaMA": [44.5, 67.9, 75.4, 91.0, 76.2, 51.2, 77.2, 93.9, 70.5, 72.0], "LLaMA2": [48.5, 69.5, 80.2, 86.0, 76.8, 48.4, 76.7, 94.5, 69.4, 72.2]}
V4 = {"v1": {}, "v2": {}}
for k, r in V1T.items():
    V4["v1"][k] = dict(avg_table=r[9], avg_recomputed=round(float(np.mean(r[:9])), 3))
V4["v1_olmo_rank_avg"] = 1 + sum(1 for k, r in V1T.items() if k != "OLMo-7B" and r[9] > V1T["OLMo-7B"][9])
v2rows = {k: (V2T.get(k) or r) for k, r in V1T.items()}
V4["v2_avgs"] = {k: r[9] for k, r in v2rows.items()}
V4["v2_olmo_rank_avg"] = 1 + sum(1 for k, r in v2rows.items() if k != "OLMo-7B" and r[9] > v2rows["OLMo-7B"][9])
V4["v4_olmo_rank_avg"] = rk["avg"]
chg = {}
for a, b, nm in (("LLaMA2", "Llama 2 7B", "Llama 2"), ("LLaMA", "LLaMA 7B", "LLaMA")):
    ra = V1T[a]; rb = T3[b]
    idx = [0, 1, 2, 4, 5, 6, 7, 8]   # v1 표에서 copa(3) 제외
    chg[nm] = {c: dict(v1=ra[i], v4=rb[j]) for j, (c, i) in enumerate(zip(cols8, idx))}
    chg[nm]["avg8_v1"] = round(float(np.mean([ra[i] for i in idx])), 2)
    chg[nm]["avg8_v4"] = rb[8]
V4["baseline_changes"] = chg
V4["olmo7b_row_same_v1_v4"] = [V1T["OLMo-7B"][i] for i in [0, 1, 2, 4, 5, 6, 7, 8]] == T3["OLMo-7B"][:8]
V4["olmo7b_avg8_v1"] = round(float(np.mean([V1T["OLMo-7B"][i] for i in [0, 1, 2, 4, 5, 6, 7, 8]])), 2)
# v1 본문 주장 "2개 과제 단독 1위, 9개 중 8개에서 3위 안"을 v1 표로 점검
def rank_in(tab, k, i):
    return 1 + sum(1 for n, r in tab.items() if n != k and r[i] > tab[k][i])
V4["v1_claim_check"] = dict(
    ranks_v1=[rank_in(V1T, "OLMo-7B", i) for i in range(9)],
    sole_first_v1=[i for i in range(9) if rank_in(V1T, "OLMo-7B", i) == 1],
    top3_v1=sum(1 for i in range(9) if rank_in(V1T, "OLMo-7B", i) <= 3))
# v4 표(8과제)에서 같은 점검(이미 V3에 있음)
V4["v4_top3"] = V3["olmo7b_top3_count_v4"]
# 표 8(추가 과제) 변화: v1 대 v4 LLaMA, LLaMA2
V4["table8_to_7_changes"] = dict(LLaMA_v1=[37.0, 20.9, 68.4, 48.4, 50.0, 56.3, 46.8], LLaMA_v4=T7["LLaMA-7B"],
                                  LLaMA2_v1=[38.3, 22.7, 64.2, 49.2, 50.3, 49.3, 45.7], LLaMA2_v4=T7["LLaMA2-7B"])
OUT["V4_versions"] = V4

# ------------------------------------------------------------------ V5 문항 표본 오차 검정
# 문항 수: HF datasets-server /size 조회(2026-12-04). piqa(validation 1838)는 조회 실패라 공개 통계값.
NA = dict(arc_c=1172, arc_e=2376, boolq=3270, hellaswag=10042, obqa=500, piqa=1838, sciq=1000, winogrande=1267)  # 시나리오 A: ARC·OBQA·SciQ는 test
NB = dict(arc_c=299, arc_e=570, boolq=3270, hellaswag=10042, obqa=500, piqa=1838, sciq=1000, winogrande=1267)    # 시나리오 B: validation(저장소 인루프 평가의 기본 분할)
N7 = dict(headqa_en=2742, logiqa=651, mrpc=408, qnli=5463, wic=638, wnli=71)   # headqa, logiqa는 공개 통계값(조회 실패)
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj

def compare(rowA, rowB, ns, names, rho=0.0):
    out = []
    for j, c in enumerate(names):
        pa, pb = rowA[j] / 100, rowB[j] / 100; n = ns[c]
        va, vb = pa * (1 - pa) / n, pb * (1 - pb) / n
        se = math.sqrt(va + vb - 2 * rho * math.sqrt(va * vb))
        d = (pa - pb) * 100; z = d / (se * 100)
        out.append(dict(task=c, n=n, diff=round(d, 2), se=round(se * 100, 2), z=round(z, 2), p=float(2 * stats.norm.sf(abs(z)))))
    ps = np.array([o["p"] for o in out]); adj = holm(ps)
    for o, a in zip(out, adj): o["p_holm"] = float(a)
    # 평균: 과제 독립 가정
    var_sum = 0
    for j, c in enumerate(names):
        pa, pb = rowA[j] / 100, rowB[j] / 100; n = ns[c]
        va, vb = pa * (1 - pa) / n, pb * (1 - pb) / n
        var_sum += va + vb - 2 * rho * math.sqrt(va * vb)
    se_avg = math.sqrt(var_sum) / len(names) * 100
    d_avg = float(np.mean(rowA[:len(names)]) - np.mean(rowB[:len(names)]))
    return dict(tasks=out, avg_diff=round(d_avg, 2), avg_se=round(se_avg, 2), avg_z=round(d_avg / se_avg, 2),
                avg_p=float(2 * stats.norm.sf(abs(d_avg / se_avg))))

V5 = {}
for scen, ns in (("A_test_split", NA), ("B_validation_split", NB)):
    V5[scen] = {}
    for rho in (0.0, 0.5):
        V5[scen][f"rho={rho}"] = {m: compare(T3["OLMo-7B"], T3[m], ns, cols8, rho) for m in names7 if m != "OLMo-7B"}
# 표 7(추가 과제): OLMo-7B 대 각 모델
c7 = ["headqa_en", "logiqa", "mrpc", "qnli", "wic", "wnli"]
V5["table7_rho0"] = {m: compare(T7["OLMo-7B"], T7[m], N7, c7, 0.0) for m in T7 if m != "OLMo-7B"}
# 단일 과제의 문항 표본 오차(OLMo-7B 정확도 기준)
V5["single_task_se_olmo7b_A"] = {c: round(100 * math.sqrt(T3["OLMo-7B"][j] / 100 * (1 - T3["OLMo-7B"][j] / 100) / NA[c]), 2) for j, c in enumerate(cols8)}
V5["single_task_se_olmo7b_B"] = {c: round(100 * math.sqrt(T3["OLMo-7B"][j] / 100 * (1 - T3["OLMo-7B"][j] / 100) / NB[c]), 2) for j, c in enumerate(cols8)}
V5["table7_single_se"] = {c: round(100 * math.sqrt(T7["OLMo-7B"][j] / 100 * (1 - T7["OLMo-7B"][j] / 100) / N7[c]), 2) for j, c in enumerate(c7)}
V5["table7_random_chance_note"] = "mrpc는 다수 클래스 68.4%, wnli 다수 클래스 56.3%, wic 50%, qnli 50%: 표 7의 값 다수가 기준선 근처"

# 1B 모델 비교(시나리오 A, 비쌍)
names1 = ["StableLM 1.6B", "Pythia 1B", "TinyLlama 1.1B", "OLMo-1B"]
V5["olmo1b_A_rho0"] = {m: compare(T3["OLMo-1B"], T3[m], NA, cols8, 0.0) for m in names1 if m != "OLMo-1B"}
# 다수 클래스·무작위 기준선(HF datasets-server /statistics, 2026-12-04): BoolQ 검증 2033/3270, MRPC 검증 279/408, WNLI 검증 40/71, WiC 319/638, QNLI 2761/5463
MAJ = dict(boolq=100 * 2033 / 3270, mrpc=100 * 279 / 408, wnli=100 * 40 / 71, wic=50.0, qnli=100 * 2761 / 5463)
V5["majority_baseline"] = {k: round(v, 2) for k, v in MAJ.items()}
V5["olmo7b_equals_majority"] = dict(mrpc=(T7["OLMo-7B"][2], round(MAJ["mrpc"], 2)), wnli=(T7["OLMo-7B"][5], round(MAJ["wnli"], 2)))
V5["models_at_or_below_majority"] = {
    "boolq": [m for m, r in T3.items() if r[2] <= MAJ["boolq"] + 0.5],
    "mrpc": [m for m, r in T7.items() if r[2] <= MAJ["mrpc"] + 0.5], "wnli": [m for m, r in T7.items() if r[5] <= MAJ["wnli"] + 0.5]}
chance = dict(arc_c=25, arc_e=25, boolq=MAJ["boolq"], hellaswag=25, obqa=25, piqa=50, sciq=25, winogrande=50)
V5["avg8_centered"] = {m: round(float(np.mean([(r[j] - chance[c]) / (100 - chance[c]) * 100 for j, c in enumerate(cols8)])), 2) for m, r in T3.items()}
OUT["V5_sampling_error"] = V5

# ------------------------------------------------------------------ V6 학습 토큰과 점수
fp = json.load(open(os.path.join(HERE, "fig_points.json")))
tok = {m: v["tokens_B"] for m, v in fp["fig2"]["Sources Combined"]["markers"].items()}
V6 = {"tokens_B_from_fig2_markers": tok}
base = ["Falcon-7B", "LLaMA 7B", "Llama 2 7B", "MPT-7B", "Pythia 6.9B", "RPJ-INCITE-7B"]
fig_name = {"Falcon-7B": "Falcon-7B", "LLaMA 7B": "LLaMA-7B", "Llama 2 7B": "LLaMA2-7B", "MPT-7B": "MPT-7B", "Pythia 6.9B": "Pythia-6.9B", "RPJ-INCITE-7B": "RPJ-INCITE-7B"}
x = np.log10([tok[fig_name[b]] for b in base]); y = np.array([T3[b][8] for b in base])
sl, ic, r, p, se = stats.linregress(x, y)
xo = math.log10(tok["OLMo-7B"])
pred = ic + sl * xo
n = len(x); s = math.sqrt(np.sum((y - (ic + sl * x)) ** 2) / (n - 2))
pi = stats.t.ppf(0.975, n - 2) * s * math.sqrt(1 + 1 / n + (xo - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
V6["avg8_vs_log10_tokens_6_baselines"] = dict(slope_per_decade=round(sl, 2), intercept=round(ic, 2), r=round(r, 3), p=round(p, 3),
                                              olmo_pred=round(pred, 2), olmo_actual=T3["OLMo-7B"][8], olmo_resid=round(T3["OLMo-7B"][8] - pred, 2), pi95=round(pi, 2))
sp = stats.spearmanr(x, y)
V6["spearman_tokens_avg8"] = dict(rho=round(float(sp.statistic), 3), p=round(float(sp.pvalue), 3))
# 같은 계산량 대비: 6ND 비교(모델 파라미터 공개값)
params = {"Falcon-7B": 7.22e9, "LLaMA 7B": 6.74e9, "Llama 2 7B": 6.74e9, "MPT-7B": 6.65e9, "Pythia 6.9B": 6.86e9, "RPJ-INCITE-7B": 6.86e9, "OLMo-7B": 6.888e9}
V6["compute_6ND_zettaFLOPs"] = {b: round(6 * params[b] * tok[fig_name[b]] * 1e9 / 1e21, 1) for b in base}
V6["compute_6ND_zettaFLOPs"]["OLMo-7B"] = round(6 * params["OLMo-7B"] * 2.464e12 / 1e21, 1)
V6["params_note"] = "파라미터 수는 각 모델의 공개 값(모델 카드·보고서)이며 이 논문의 표에는 없음. 토큰 수는 그림 2 마커 x 위치(눈금에 정렬되어 있음)"
OUT["V6_tokens"] = V6

# ------------------------------------------------------------------ V7 그림 1·4 점과 표 대조
V7 = {"fig1_vs_table3": {}, "fig4_vs_table7": {}}
for j, c in enumerate(cols8):
    pts = fp["fig1"][c]["points"]
    last = pts[-1][1]; prev = pts[-2][1]
    V7["fig1_vs_table3"][c] = dict(fig_final=last, table3=T3["OLMo-7B"][j], offset=round(last - T3["OLMo-7B"][j], 2),
                                   pre_anneal=prev, anneal_gain=round(last - prev, 2), x_last=pts[-1][0], x_prev=pts[-2][0])
off = [v["offset"] for v in V7["fig1_vs_table3"].values()]
V7["fig1_offset_mean"] = round(float(np.mean(off)), 3); V7["fig1_offset_sd"] = round(float(np.std(off, ddof=1)), 3)
gains = [v["anneal_gain"] for v in V7["fig1_vs_table3"].values()]
V7["anneal_gain_mean"] = round(float(np.mean(gains)), 2)
V7["anneal_up_tasks"] = [c for c, v in V7["fig1_vs_table3"].items() if v["anneal_gain"] > 0]
V7["anneal_down_tasks"] = [c for c, v in V7["fig1_vs_table3"].items() if v["anneal_gain"] < 0]
V7["avg8_pre_anneal"] = round(float(np.mean([v["pre_anneal"] for v in V7["fig1_vs_table3"].values()])), 2)
V7["avg8_final_fig"] = round(float(np.mean([v["fig_final"] for v in V7["fig1_vs_table3"].values()])), 2)
for j, c in enumerate(c7):
    pts = fp["fig4"][c]["points"]
    V7["fig4_vs_table7"][c] = dict(fig_final=pts[-1][1], table7=T7["OLMo-7B"][j], offset=round(pts[-1][1] - T7["OLMo-7B"][j], 2))
# 안정성: 그림 1 대 그림 4, 곡선의 (부호 있는) 변화량 중 하락한 구간 비율과 토큰-정확도 스피어만
def stab(panel, n_skip_last=2):
    pts = panel["points"][:-n_skip_last]   # 마지막 두 점은 같은 토큰 위치의 어닐링 전후
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
    dy = np.diff(ys)
    rho = stats.spearmanr(xs, ys).statistic
    rng = ys.max() - ys.min()
    return dict(n_points=len(pts), spearman=round(float(rho), 2), frac_down=round(float(np.mean(dy < 0)), 2), range=round(float(rng), 2))
V7["stability_fig1"] = {c: stab(fp["fig1"][c]) for c in cols8}
V7["stability_fig4"] = {c: stab(fp["fig4"][c]) for c in c7}
V7["median_spearman_fig1"] = float(np.median([v["spearman"] for v in V7["stability_fig1"].values()]))
V7["median_spearman_fig4"] = float(np.median([v["spearman"] for v in V7["stability_fig4"].values()]))
V7["note_points"] = "그림 1·4의 곡선은 점이 7–8개뿐(약 250–300B 토큰 간격). 논문이 말한 1000 스텝 간격 평가 전체가 아니라 요약된 점"
OUT["V7_figures"] = V7

# ------------------------------------------------------------------ V8 Paloma bits per byte
models = ["Falcon-7B", "LLaMA2-7B", "MPT-7B", "LLaMA-7B", "Pythia-6.9B", "RPJ-INCITE-7B", "OLMo-7B"]
srcs = [k for k in fp["fig2"] if k != "Sources Combined"]
B = np.array([[fp["fig2"][s]["markers"][m]["bpb"] for m in models] for s in srcs])   # 출처 x 모델
V8 = {"sources": srcs, "models": models, "bpb": B.round(4).tolist(), "combined": {m: fp["fig2"]["Sources Combined"]["markers"][m]["bpb"] for m in models}}
TOL = 0.005
def ranks_with_ties(row, tol=TOL):
    # 순위 = 1 + (tol보다 확실히 낮은 모델 수)
    return [1 + int(sum(1 for v in row if v < x - tol)) for x in row]
R = np.array([ranks_with_ties(r) for r in B]); Rc = np.array(ranks_with_ties([V8["combined"][m] for m in models]))
V8["rank_olmo_per_source"] = {s: int(R[i, 6]) for i, s in enumerate(srcs)}
V8["rank_all_per_source"] = {s: dict(zip(models, map(int, R[i]))) for i, s in enumerate(srcs)}
V8["rank_combined"] = dict(zip(models, map(int, Rc)))
# 켄달 W (11개 출처 x 7개 모델, 동순위는 평균 순위)
def avg_rank(row): return stats.rankdata(row)
Rm = np.array([avg_rank(r) for r in B]); k, m_ = Rm.shape
Rsum = Rm.sum(0); S_ = np.sum((Rsum - Rsum.mean()) ** 2); W = 12 * S_ / (k ** 2 * (m_ ** 3 - m_))
V8["kendall_W_11_sources"] = round(float(W), 3)
V8["kendall_W_perm_p"] = None
rng = np.random.default_rng(0)
cnt = 0
for _ in range(20000):
    Rp = np.array([rng.permutation(m_) + 1 for _ in range(k)])
    Sp = np.sum((Rp.sum(0) - Rp.sum(0).mean()) ** 2)
    cnt += (12 * Sp / (k ** 2 * (m_ ** 3 - m_))) >= W
V8["kendall_W_perm_p"] = round((cnt + 1) / 20001, 4)
# 합산(Sources Combined)과 출처 평균의 일치
mean_b = B.mean(0)
V8["mean_bpb_over_11"] = dict(zip(models, mean_b.round(4).tolist()))
V8["spearman_combined_vs_mean11"] = round(float(stats.spearmanr([V8["combined"][m] for m in models], mean_b).statistic), 3)
# 두 그룹: 웹 중심 출처 대 큐레이션 출처에서 OLMo 순위
web = ["C4", "mC4", "Falcon RefinedWeb", "Dolma V1.5", "C4 100 Domains", "100 Subreddits"]
cur = ["WikiText-103", "M2D2 S2ORC", "M2D2 Wikipedia", "PTB", "RedPajama"]
V8["olmo_rank_web_sources"] = {s: int(R[srcs.index(s), 6]) for s in web}
V8["olmo_rank_curated_sources"] = {s: int(R[srcs.index(s), 6]) for s in cur}
V8["olmo_best_gap_to_next"] = {s: round(float(np.sort(B[i])[1] - np.sort(B[i])[0]), 4) if np.argmin(B[i]) == 6 else None for i, s in enumerate(srcs)}
V8["tolerance_bpb"] = TOL
V8["tokens_B_olmo_curve_last"] = fp["fig2"]["Sources Combined"]["olmo_curve"][-1] if fp["fig2"]["Sources Combined"]["olmo_curve"] else None
OUT["V8_paloma"] = V8

# ------------------------------------------------------------------ V9 Dolma 구성표 (OLMo 표 2, Dolma 표 1·HF 카드)
T2 = {  # 출처: (GB, 문서(백만), GPT-NeoX 토큰(십억))
    "Common Crawl": (9812, 3734, 2180), "GitHub": (1043, 210, 342), "Reddit": (339, 377, 80),
    "Semantic Scholar": (268, 38.8, 57), "Project Gutenberg": (20.4, 0.056, 5.2), "Wikipedia": (16.2, 6.2, 3.7)}
D1 = {  # Dolma 표 1 (v1.6): GB, 문서, 단어(십억), Llama 토큰(십억)
    "Common Crawl": (9812, 3734, 1928, 2479), "GitHub": (1043, 210, 260, 411), "Reddit": (339, 377, 72, 89),
    "Semantic Scholar": (268, 38.8, 50, 70), "Project Gutenberg": (20.4, 0.056, 4.0, 6.0), "Wikipedia": (16.2, 6.2, 3.7, 4.3)}
V9 = {"olmo_table2_stated_total": dict(GB=11519, docs=4367, tokens=2668)}
V9["olmo_table2_sum"] = dict(GB=round(sum(v[0] for v in T2.values()), 1), docs=round(sum(v[1] for v in T2.values()), 2), tokens=round(sum(v[2] for v in T2.values()), 1))
V9["dolma_table1_stated_total"] = dict(GB=11519, docs=4367, words=2318, llama_tokens=3059)
V9["dolma_table1_sum"] = dict(GB=round(sum(v[0] for v in D1.values()), 1), docs=round(sum(v[1] for v in D1.values()), 2), words=round(sum(v[2] for v in D1.values()), 1), llama_tokens=round(sum(v[3] for v in D1.values()), 1))
V9["gb_gap_total_minus_sum"] = round(11519 - V9["olmo_table2_sum"]["GB"], 1)
V9["same_gb_docs_both_tables"] = all(T2[k][0] == D1[k][0] and T2[k][1] == D1[k][1] for k in T2)
V9["llama_over_neox_token_ratio"] = {k: round(D1[k][3] / T2[k][2], 3) for k in T2}
V9["llama_over_neox_total"] = round(3059 / 2668, 3)
V9["bytes_per_neox_token"] = {k: round(T2[k][0] / T2[k][2], 3) for k in T2}
V9["bytes_per_neox_token_total"] = round(11519 / 2668, 3)
cc_tok = 2180 / 2668
V9["cc_share"] = dict(neox_tokens=round(cc_tok, 4), bytes=round(9812 / 11519, 4), docs=round(3734 / 4367, 4), llama_tokens=round(2479 / 3059, 4))
V9["noncc_share_table2"] = round(1 - cc_tok, 4)
V9["text_claims"] = dict(noncc_OLMo_pct=11.2, cc_pct=88.8, note="본문 4.2절: 88.8% Common Crawl, 11.2% 비-CC. 표 2에서는 재계산되지 않음")
V9["dolma_v1_6_hf_card_split"] = dict(CC_GB=9022, C4_GB=790, sum_cc_c4=9022 + 790, note="논문 표 2·Dolma 표 1의 'Common Crawl' 9,812 GB는 CC 9,022 + C4 790")
V9["hf_card_v1_5_sample_tokens_T"] = 1.9

# HF allenai/dolma urls/v1_5-sample.txt, v1_5.txt (파일 목록만, 데이터 아님): 출처별 파일 수
import collections
def shard_mix(fn):
    c = collections.Counter(l.strip().split("/")[4] for l in open(fn) if l.strip())
    tot = sum(c.values())
    web = c["cc_en_head"] + c["cc_en_middle"] + c["cc_en_tail"] + c["c4"]
    return dict(counts=dict(c), total=tot, web_cc_c4_share=round(web / tot, 4), cc_only_share=round((web - c["c4"]) / tot, 4),
                stack_share=round(c["stack"] / tot, 4), reddit_share=round(c["reddit"] / tot, 4), pes2o_share=round(c["pes2o"] / tot, 4))
V9["url_list_shard_mix"] = {k: shard_mix(os.path.join(DATA, "dolma_urls", f"{k}.txt")) for k in ("v1_5-sample", "v1_5")}
V9["url_list_note"] = "파일 수 기준 근사(파일 크기가 출처마다 다름). 본문 88.8%와 표본의 CC+C4 파일 비중 89.3%가 0.5점 안"
OUT["V9_dolma"] = V9

# ------------------------------------------------------------------ V10 설정 파일 대조(HEAD의 OLMo-7B.yaml, OLMo-1B.yaml)
import yaml
def load(p):
    t = open(p).read()
    return yaml.safe_load(t)
repo = os.path.join(HERE, "..", "repo", "configs", "official-0724")
V10 = {}
for nm in ("OLMo-7B", "OLMo-1B"):
    y = load(os.path.join(repo, f"{nm}.yaml"))
    V10[nm] = dict(d_model=y["model"]["d_model"], n_layers=y["model"]["n_layers"], n_heads=y["model"]["n_heads"],
                   mlp_hidden=y["model"].get("mlp_hidden_size"), mlp_ratio=y["model"].get("mlp_ratio"), vocab=y["model"]["vocab_size"],
                   emb=y["model"]["embedding_size"], tie=y["model"]["weight_tying"], lr=y["optimizer"]["learning_rate"], wd=y["optimizer"]["weight_decay"],
                   betas=y["optimizer"]["betas"], sched=y["scheduler"]["name"], warmup=y["scheduler"]["t_warmup"], alpha_f=y["scheduler"]["alpha_f"],
                   grad_clip_warmup=[y["scheduler"].get("grad_clip_warmup_steps"), y["scheduler"].get("grad_clip_warmup_factor")],
                   max_grad_norm=y["max_grad_norm"], max_duration=y["max_duration"], batch=y["global_train_batch_size"],
                   precision=y["precision"], init_fn=y["model"]["init_fn"], layer_norm_with_affine=y["model"]["layer_norm_with_affine"],
                   seed=y["seed"], n_data_paths=len(y["data"]["paths"]))
V10["steps_for_max_duration_7B"] = 2e12 / (2048 * 2048)
V10["steps_1B_max_duration"] = 739328
V10["tokens_1B_max_duration"] = 739328 * 2048 * 2048
V10["lr_schedule_gap_7B"] = dict(note="max_duration 2T 토큰(476,837 스텝)에서 선형 감쇠가 끝나므로 2.46T까지 학습하려면 설정을 바꿔야 함",
                                steps_2T=2e12 / (2048 * 2048), steps_2p46T_at_2160=2.46e12 / (2160 * 2048))
OUT["V10_config"] = V10


# ------------------------------------------------------------------ V11 적응 평가(표 4) 표본 오차: MMLU 14,042문항(공개 통계), AlpacaEval 805(부록 E), TruthfulQA 818(부록 E)
def two_prop(p1, p2, n1, n2):
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return dict(diff=round((p1 - p2) * 100, 2), se=round(se * 100, 2), z=round((p1 - p2) / se, 2))
V11 = {"n": dict(MMLU=14042, AlpacaEval=805, TruthfulQA=818)}
V11["MMLU_base_vs_chance"] = dict(acc=28.3, se=round(100 * math.sqrt(.283 * .717 / 14042), 2), chance=25.0, z=round((.283 - .25) / math.sqrt(.283 * .717 / 14042), 1))
V11["MMLU_SFT_vs_SFTDPO"] = two_prop(.473, .462, 14042, 14042)
V11["MMLU_SFT_vs_Tulu2"] = two_prop(.473, .504, 14042, 14042)
V11["MMLU_SFTDPO_vs_Tulu2DPO"] = two_prop(.462, .507, 14042, 14042)
V11["Alpaca_SFTDPO_vs_Tulu2"] = two_prop(.693, .739, 805, 805)
V11["Alpaca_SFTDPO_vs_SFT"] = two_prop(.693, .570, 805, 805)
V11["TruthfulQA_SFTDPO_vs_SFT"] = two_prop(.520, .412, 818, 818)
V11["TruthfulQA_SFTDPO_vs_RPJChat"] = two_prop(.520, .530, 818, 818)
V11["note"] = "비쌍·독립 가정. 표 4의 값은 표 8과 대조하면 MMLU SFT+DPO가 46.2 대 46.1로 다름"
OUT["V11_adaptation"] = V11

json.dump(OUT, open(os.path.join(HERE, "results.json"), "w"), indent=1, ensure_ascii=False)
print("ok", list(OUT))
