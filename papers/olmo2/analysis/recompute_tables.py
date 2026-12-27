"""OLMo 2 논문의 표 재계산: 평균 열, 계산량 6ND, 파레토 주장, 중간학습 효과, 소핑, 마이크로어닐, 탄소·물.
표본 추출 없이 닫힌 식만 쓴다. 실행: python3 analysis/recompute_tables.py (olmo2 폴더 안에서)
결과: analysis/recompute_results.json
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import olmo2_tables as T  # noqa: E402

out = {}


def mean(xs):
    return sum(xs) / len(xs)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def se_pct(p_pct, n):
    p = p_pct / 100.0
    return 100 * math.sqrt(p * (1 - p) / n)


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


# ---------------------------------------------------------------- 1. 표 6 평균 재계산
rows = []
for name, avg, fl, v in T.T6:
    re = mean(v)
    rows.append({"model": name, "paper_avg": avg, "recomputed": round(re, 2), "diff": round(re - avg, 2),
                 "dev6": round(mean(v[:6]), 2), "heldout4": round(mean(v[6:]), 2), "flops_e23": fl})
out["t6_avg"] = rows
out["t6_avg_max_abs_diff"] = max(abs(r["diff"]) for r in rows)
out["t6_avg_rows_off_gt_0.06"] = [(r["model"], r["paper_avg"], r["recomputed"]) for r in rows if abs(r["diff"]) > 0.06]
hf = T.HF32
out["hf32_card"] = {"paper_t6_row": T.T6[-1][3], "hf_row": hf[3], "hf_avg": hf[1], "hf_avg_recomputed": round(mean(hf[3]), 2),
                    "paper_t6_avg_if_mmlupro_43.3": round(mean(T.T6[-1][3][:8] + [43.3, 88.0]), 2),
                    "paper_t6_avg_recomputed_with_46.9": round(mean(T.T6[-1][3]), 2)}

# ---------------------------------------------------------------- 2. 파레토: 계산량이 알려진 모델만
def frontier(key):
    pts = [(r["model"], r["flops_e23"], r[key]) for r in rows if r["flops_e23"] is not None]
    front = []
    for n, f, a in pts:
        dominated = any((f2 <= f and a2 >= a and (f2 < f or a2 > a)) for n2, f2, a2 in pts if n2 != n)
        if not dominated:
            front.append(n)
    return front

for key, label in [("recomputed", "all10"), ("dev6", "dev6"), ("heldout4", "heldout4")]:
    out[f"frontier_{label}"] = frontier(key)

# 순위: OLMo 2 세 모델이 계산량이 같거나 작은 모델 가운데 몇 위인지
rank = {}
for key in ("recomputed", "dev6", "heldout4"):
    for m in ("OLMo 2 7B", "OLMo 2 13B", "OLMo 2 32B"):
        me = next(r for r in rows if r["model"] == m)
        peers = [r for r in rows if r["flops_e23"] is not None and r["flops_e23"] <= me["flops_e23"] * 1.0001]
        better = [r["model"] for r in peers if r[key] > me[key]]
        rank[f"{m}|{key}"] = {"n_peers_le_flops": len(peers), "better_with_flops_le": better}
out["rank_among_le_flops"] = rank

# 계산량이 알려지지 않은 모델 중 OLMo 2보다 점수가 높은 것
unknown = [(r["model"], r["recomputed"]) for r in rows if r["flops_e23"] is None]
out["unknown_flops_models_above_olmo2_32b_avg"] = [(m, a) for m, a in unknown if a > 73.3]
out["unknown_flops_models_above_olmo2_13b_avg"] = [(m, a) for m, a in unknown if a > 68.3]

# ---------------------------------------------------------------- 3. 6ND와 논문 FLOPs 열
# N은 HF safetensors 총합(config_checks.py가 같은 값을 구성에서 계산), D는 논문 본문의 토큰 수
N = {"OLMo 2 7B": 7_298_617_344, "OLMo 2 13B": 13_716_198_400, "OLMo 2 32B": 32_234_279_936}
D = {"OLMo 2 7B": 4.05e12, "OLMo 2 13B": 5.6e12, "OLMo 2 32B": 6.6e12}
f6 = {}
for m in N:
    f6[m] = {"6ND_e23": round(6 * N[m] * D[m] / 1e23, 3), "paper_e23": next(r["flops_e23"] for r in rows if r["model"] == m)}
out["olmo2_6ND"] = f6
# 다른 모델: 공개 매개변수 수와 보고된 토큰 수로 6ND (토큰 수는 각 모델 보고서의 값이며 논문 본문에 없는 것은 "가정"으로 표시)
others = {
    "Llama 3.1 8B": (8.03e9, 15e12, "가정: 15T 토큰(Llama 3 보고서)"),
    "Qwen 2.5 7B": (7.62e9, 18e12, "논문 표 주석: 최대 18T"),
    "Qwen 2.5 14B": (14.7e9, 18e12, "논문 표 주석: 최대 18T"),
    "Qwen 2.5 32B": (32.5e9, 18e12, "논문 표 주석: 최대 18T"),
    "Gemma 2 9B": (9.24e9, 8e12, "가정: 8T"),
    "Gemma 2 27B": (27.2e9, 13e12, "가정: 13T"),
    "Llama 2 13B": (13.0e9, 2e12, "가정: 2T"),
    "OLMo 7B 0424": (6.89e9, 2.05e12, "가정: 2.05T"),
}
o = {}
for m, (n, d, note) in others.items():
    o[m] = {"6ND_e23": round(6 * n * d / 1e23, 2), "paper_t6_e23": next(r["flops_e23"] for r in rows if r["model"] == m), "note": note}
out["others_6ND"] = o

# ---------------------------------------------------------------- 4. 개발·유지 계산량(표 8, 4.4.2절)
# 본문은 학습률 실험 모델 크기를 쓰지 않는다. 7B라고 가정하면 다음이 최종 7B(6ND 1.77e23) 대비 몇 %인지 센다.
n7 = 7_298_617_344
lr_tokens_300B_runs = 4 * 0.3e12 + (4 * 50e9 + 3 * 100e9)  # 4개 LR의 300B + 어닐링 7회
lr_tokens_2T_extra = 2e12 + 100e9  # 6e-4 쪽 2T 실행과 100B 어닐링(3e-4 쪽 2T는 본 실행과 같다고 가정)
micro = 130e9
final7 = 6 * n7 * 4.05e12
out["dev_compute_if_7B"] = {
    "final_7B_6ND_e23": round(final7 / 1e23, 3),
    "lr_sweep_300B_runs_tokens_T": lr_tokens_300B_runs / 1e12,
    "lr_sweep_300B_runs_e23": round(6 * n7 * lr_tokens_300B_runs / 1e23, 3),
    "lr_2T_extra_run_e23": round(6 * n7 * lr_tokens_2T_extra / 1e23, 3),
    "microanneals_130B_e23": round(6 * n7 * micro / 1e23, 3),
    "sum_pct_of_final": round(100 * 6 * n7 * (lr_tokens_300B_runs + lr_tokens_2T_extra + micro) / final7, 1),
}

# ---------------------------------------------------------------- 5. 평균 차이의 문항 표본 오차 (표 6)
def avg_se(vals):
    var = 0.0
    for c, v in zip(T6_COLS := T.T6_COLS, vals):
        s = se_pct(v, T.N_ITEMS[c]) if c not in ("DROP", "NQ", "TQA") else se_pct(v, T.N_ITEMS[c])
        var += s * s
    return math.sqrt(var) / len(vals)

by = {n: (a, f, v) for n, a, f, v in T.T6}
pairs = [("OLMo 2 7B", "Llama 3.1 8B"), ("OLMo 2 7B", "DCLM 7B"), ("OLMo 2 13B", "Gemma 2 9B"), ("OLMo 2 13B", "Qwen 2.5 7B"),
         ("OLMo 2 32B", "Qwen 2.5 14B"), ("OLMo 2 32B", "Gemma 2 27B"), ("OLMo 2 7B", "StableLM 2 12B")]
pr = []
for a, b in pairs:
    va, vb = by[a][2], by[b][2]
    d = mean(va) - mean(vb)
    se = math.sqrt(avg_se(va) ** 2 + avg_se(vb) ** 2)  # 짝 구조를 무시한 보수적 값(독립 가정)
    pr.append({"a": a, "b": b, "diff": round(d, 2), "se_indep": round(se, 2), "z": round(d / se, 2),
               "flops_ratio_b_over_a": None if by[a][1] is None or by[b][1] is None else round(by[b][1] / by[a][1], 2)})
out["t6_avg_diff_tests"] = pr

# ---------------------------------------------------------------- 6. 표 9: 중간학습 효과
t9 = {}
for sz, (pre, mid) in T.T9.items():
    pre_re, mid_re = mean(pre[1]), mean(mid[1])
    dev_gain = mean([m - p for m, p in zip(mid[1][:6], pre[1][:6])])
    held_gain = mean([m - p for m, p in zip(mid[1][6:], pre[1][6:])])
    held_gain_nogsm = mean([m - p for i, (m, p) in enumerate(zip(mid[1][6:], pre[1][6:])) if i != 1])
    t9[sz] = {"pre_avg_paper": pre[0], "pre_avg_re": round(pre_re, 2), "mid_avg_paper": mid[0], "mid_avg_re": round(mid_re, 2),
              "abs_gain": round(mid[0] - pre[0], 2), "rel_gain_pct": round(100 * (mid[0] / pre[0] - 1), 1),
              "text_abs": T.T9_TEXT_ABS.get(sz), "text_rel": T.T9_TEXT_REL.get(sz),
              "dev6_gain": round(dev_gain, 2), "heldout4_gain": round(held_gain, 2), "heldout3_gain_no_gsm8k": round(held_gain_nogsm, 2),
              "gsm8k_gain": round(mid[1][7] - pre[1][7], 1)}
out["t9"] = t9
# 표 6의 7B·13B·32B 행과 표 9의 중간학습 행 대조
chk = []
for sz, key in (("7B", "OLMo 2 7B"), ("13B", "OLMo 2 13B"), ("32B", "OLMo 2 32B")):
    a = T.T9[sz][1][1]
    b = by[key][2]
    chk.append({"size": sz, "cols_differ": [(T.T6_COLS[i], b[i], a[i]) for i in range(10) if abs(a[i] - b[i]) > 0.05]})
out["t6_vs_t9_mid_row"] = chk

# ---------------------------------------------------------------- 7. 표 8: 학습률
t8 = []
sd_avg = math.sqrt(9) * se_pct(62.5, 1000) / 9  # 9과제 각 약 1000문항, 독립 가정
for lr, pre, mid, sc in T.T8:
    t8.append({"lr_e-4": lr, "pre": pre, "mid": mid, "score": sc})
out["t8"] = t8
out["t8_se_of_9task_avg_pts"] = round(sd_avg, 2)
out["t8_lr3_vs_others_50B"] = {"gap_to_best": round(64.1 - 62.5, 2), "se_diff_indep": round(math.sqrt(2) * sd_avg, 2),
                               "z": round((64.1 - 62.5) / (math.sqrt(2) * sd_avg), 2)}

# ---------------------------------------------------------------- 8. 표 11 본문 인용 대조
t11 = {r[0]: r[1:] for r in T.T11}
base = t11["PT Mix"]
pre = t11["pretrain ckpt"]
c = {}
c["PT Mix vs pretrain (OLMES, Gen, MMLU, GSM*)"] = [round(a - b, 1) for a, b in zip(base, pre)]
c["FW72 vs PT Mix"] = [round(a - b, 1) for a, b in zip(t11["Web FT FW72"], base)]
c["Math+Ins vs PT Mix"] = [round(a - b, 1) for a, b in zip(t11["Web FW72 + Math + Ins"], base)]
c["FW72+Math vs FW72+Math+Ins"] = [round(a - b, 1) for a, b in zip(t11["Web FW72 + Math"], t11["Web FW72 + Math + Ins"])]
out["t11_text_claims"] = {
    "text": {"PT Mix vs pretrain": "OLMES +4.4, Gen +1.3, MMLU +20, GSM* -1.5",
             "FW72 vs PT Mix": "OLMES +1.2, MMLU +1.3, Gen -0.4, GSM* +1.5",
             "Math+Ins vs PT Mix": "OLMES +1.7, Gen +5.7, MMLU +1.3, GSM* +19.5"},
    "recomputed": c}
# GSM* n=200 신뢰구간
g = {}
for k, v in t11.items():
    lo, hi = wilson(round(v[3] / 100 * 200), 200)
    g[k] = {"gsm_star": v[3], "wilson95": [round(100 * lo, 1), round(100 * hi, 1)]}
out["t11_gsm_star_wilson"] = g
se200 = lambda p: se_pct(p, 200)
out["t11_math_vs_math_ins_gsm"] = {"diff": 52.0 - 46.5, "se_indep": round(math.sqrt(se200(52) ** 2 + se200(46.5) ** 2), 2),
                                  "z_indep": round(5.5 / math.sqrt(se200(52) ** 2 + se200(46.5) ** 2), 2)}

# ---------------------------------------------------------------- 9. 표 12 마이크로어닐
t12 = {}
for ex, rws in T.T12.items():
    base_g = rws[0][2]
    t12[ex] = [{"mix": n, "mmlu": m, "gsm": g_, "gsm_minus_base": round(g_ - base_g, 1),
                "se_diff_indep": round(math.sqrt(se200(g_) ** 2 + se200(base_g) ** 2), 1)} for n, m, g_ in rws]
out["t12"] = t12
out["t12_text_vs_table"] = {"text_exp2_1x_math": 61, "table_exp2_1x_math": 63.5, "text_2x": 66, "text_4x": 65,
                            "2x_minus_1x_table": 66.0 - 63.5, "2x_minus_1x_text": 66 - 61,
                            "se_diff_indep": round(math.sqrt(se200(66) ** 2 + se200(63.5) ** 2), 1)}

# ---------------------------------------------------------------- 10. 표 14 소핑
t14 = {}
gains = {i: [] for i in range(4)}
for mix, (single, soup) in T.T14.items():
    d = [round(b - a, 1) for a, b in zip(single, soup)]
    t14[mix] = d
    for i, x in enumerate(d):
        gains[i].append(x)
out["t14_soup_minus_single"] = t14
metrics = ["OLMES_MCF", "OLMES_Gen", "MMLU_MCF", "GSM_star"]
agg = {}
for i, m in enumerate(metrics):
    xs = gains[i]
    mu = mean(xs)
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))
    agg[m] = {"mean": round(mu, 2), "sd": round(sd, 2), "n_nonneg": sum(1 for x in xs if x >= 0), "n_pos": sum(1 for x in xs if x > 0),
              "t_over_6mixes": round(mu / (sd / math.sqrt(len(xs))), 2) if sd > 0 else None}
out["t14_agg"] = agg
nonneg = sum(1 for m in t14.values() for x in m if x >= 0)
out["t14_cells_nonneg"] = [nonneg, 24]
out["t14_E_gsm"] = {"single": 60.5, "soup": 43.0, "diff": -17.5, "se_diff_indep": round(math.sqrt(se200(60.5) ** 2 + se200(43.0) ** 2), 1)}
# GSM* 이득이 mix별 SE(약 3.5) 안인지
out["t14_gsm_gain_over_se"] = {mix: round(t14[mix][3] / math.sqrt(se200(T.T14[mix][0][3]) ** 2 + se200(T.T14[mix][1][3]) ** 2), 2) for mix in t14}

# ---------------------------------------------------------------- 11. 표 7, 16 평균 재계산
def avg_rows(rows_, cols_n=10):
    res = []
    for name, avg, v in rows_:
        re = mean(v)
        res.append({"model": name, "paper": avg, "re": round(re, 2), "diff": round(re - avg, 2)})
    return res

a7 = avg_rows(T.T7)
a16 = avg_rows(T.T16)
out["t7_avg_max_abs_diff"] = max(abs(r["diff"]) for r in a7)
out["t7_avg_rows_off"] = [(r["model"], r["paper"], r["re"]) for r in a7 if abs(r["diff"]) > 0.06]
out["t16_avg_max_abs_diff"] = max(abs(r["diff"]) for r in a16)
out["t16_avg_rows_off"] = [(r["model"], r["paper"], r["re"]) for r in a16 if abs(r["diff"]) > 0.06]
# 표 16: 단계별 변화
st = {}
for sz in ("1B", "7B", "13B", "32B"):
    sft, dpo, ins = [next(x for x in T.T16 if x[0] == f"{sz} {s}") for s in ("SFT", "DPO", "Instruct")]
    st[sz] = {"sft_to_dpo_avg": round(dpo[1] - sft[1], 1), "dpo_to_rlvr_avg": round(ins[1] - dpo[1], 1),
              "dpo_to_rlvr_safety": round(ins[2][7] - dpo[2][7], 1), "dpo_to_rlvr_gsm8k": round(ins[2][3] - dpo[2][3], 1),
              "dpo_to_rlvr_math": round(ins[2][5] - dpo[2][5], 1)}
out["t16_stage_changes"] = st
# 표 7과 표 16의 Instruct 행 일치
t7d = {n: v for n, a, v in T.T7}
out["t7_vs_t16_instruct_equal"] = all(t7d[f"OLMo 2 {sz}"] == next(x for x in T.T16 if x[0] == f"{sz} Instruct")[2] for sz in ("1B", "7B", "13B", "32B"))

# ---------------------------------------------------------------- 12. 표 19 탄소·물, 본문 합계
t19 = []
for m, mwh, pue, ci, co2, wue, kl in T.T19:
    t19.append({"model": m, "co2_re": round(mwh * pue * ci, 1), "co2_paper": co2, "water_re": round(mwh * pue * wue, 0), "water_paper": kl})
out["t19"] = t19
out["t19_text_sums"] = {"mwh_7B_plus_13B": 131 + 257, "text_391": 391, "co2_sum_re": round(131 * 1.2 * 0.332 + 257 * 1.12 * 0.351, 1),
                        "co2_sum_table": 52 + 101, "text_154": 154, "water_sum_kL": 202 + 892, "text_1.1M_L": 1.1e6,
                        "ci_13B_table_vs_text": (0.351, 0.352)}
# 계산량 대 에너지(참고): 6ND / (GPU 전력 MWh)
en = {}
for m, mwh in (("OLMo 2 7B", 131), ("OLMo 2 13B", 257)):
    flops = 6 * N[m] * D[m]
    joules = mwh * 1e6 * 3600
    en[m] = {"flops_per_joule": flops / joules, "pct_of_h100_dense_bf16_peak_per_watt": round(100 * (flops / joules) / (989e12 / 700), 1)}
out["energy_plausibility"] = en

# ---------------------------------------------------------------- 13. 토큰·구성 산술
out["token_sums"] = {
    "table4_sum_B": round(3710 + 83.0 + 58.6 + 20.8 + 12.2 + 11.8 + 3.7, 1),
    "table5_hq_sum_B": round(752 + 17.0 + 58.6 + 3.7 + 1.26, 2),
    "table5_math_sum_B": round(0.230 + 0.0287 + 6.48 + 3.87 + 0.0842 + 0.00178 + 0.00274, 3),
    "total_7B_T": round(3.90 + 3 * 0.05, 2), "total_13B_T": round(5.0 + 3 * 0.1 + 0.3, 2), "total_32B_T": round(6.06 + 3 * 0.1 + 0.3, 2),
    "paper_7B_13B_32B_T": [4.05, 5.6, 6.6],
    "t9_note_32B_pretrain_T": 7.0, "t3_and_s2_3_32B_pretrain_T": 6.06,
}
t13 = {"50B": [(47.2, 16.6, 2.45, 5.85, 7.11, 20.8)], "100B": [(50.2, 16.7, 2.47, 9.52, 3.57, 17.5)], "300B": [(51.9, 11.3, 1.68, 19.4, 4.86, 10.8)]}
out["t13_mix_pct_sums"] = {k: round(sum(v[0]), 2) for k, v in t13.items()}
# 표 13의 source %와 표 5의 원천 토큰으로 구한 혼합 토큰 수와 비중
src = {"DCLM": 752.0, "FLAN": 17.0, "StackExchange": 1.26, "peS2o": 58.55, "Wiki": 3.7, "Math": 10.7}
pct = {"50B": [3.23, 50.0, 100, 5.15, 100, 100], "100B": [6.85, 100, 200, 16.7, 100, 200], "300B": [20.78, 200, 400, 100, 400, 400]}
rep = {}
for k, ps in pct.items():
    toks = [s * p / 100 for s, p in zip(src.values(), ps)]
    tot = sum(toks)
    rep[k] = {"tokens_B": dict(zip(src.keys(), [round(x, 2) for x in toks])), "total_B": round(tot, 1),
              "implied_mix_pct": dict(zip(src.keys(), [round(100 * x / tot, 1) for x in toks]))}
out["t13_implied"] = rep

# ---------------------------------------------------------------- 14. 구 초기화(OLMo-0424)와 새 초기화의 표준편차 (3.2절 서술의 산술)
init = {}
for d_model in (4096, 5120):
    old_in = 1 / math.sqrt(d_model)
    old_out = {li: 1 / math.sqrt(2 * d_model * li) for li in (1, 8, 16, 32, 40, 64)}
    init[str(d_model)] = {"old_input_proj_std": round(old_in, 5), "new_std": 0.02,
                          "old_output_proj_std_by_layer_idx": {str(k): round(v, 5) for k, v in old_out.items()},
                          "ratio_old_out_to_new_at_layer_32": round(old_out[32] / 0.02, 3)}
out["init_std"] = init

# ---------------------------------------------------------------- 15. 표 7: 지시 모델 평균 차이의 근사 표본 오차
# 문항 수는 부록 표 21에 없고 일반적인 평가 크기로 가정한다(AE2 805, BBH 6511, DROP 1000, GSM8K 1319, IFEval 541,
# MATH 5000, MMLU 14042, Safety 약 3000, PopQA 14267, TruthfulQA 817). 가정이므로 순서 판단용 근사다.
N7 = [805, 6511, 1000, 1319, 541, 5000, 14042, 3000, 14267, 817]
def avg_se7(v):
    return math.sqrt(sum(se_pct(x, n) ** 2 for x, n in zip(v, N7))) / len(v)
t7d2 = {n: (a, v) for n, a, v in T.T7}
pairs7 = [("OLMo 2 7B", "Llama 3.1 8B"), ("OLMo 2 7B", "Qwen 2.5 7B"), ("OLMo 2 13B", "Qwen 2.5 14B"), ("OLMo 2 13B", "Gemma 2 9B"),
          ("OLMo 2 32B", "Qwen 2.5 32B"), ("OLMo 2 32B", "Mistral Small 24B"), ("OLMo 2 32B", "Gemma 3 27B")]
r7 = []
for a, b in pairs7:
    da = mean(t7d2[a][1]) - mean(t7d2[b][1])
    se = math.sqrt(avg_se7(t7d2[a][1]) ** 2 + avg_se7(t7d2[b][1]) ** 2)
    r7.append({"a": a, "b": b, "diff": round(da, 2), "se_indep_assumed_n": round(se, 2), "z": round(da / se, 2)})
out["t7_avg_diff_tests"] = r7

with open(os.path.join(HERE, "recompute_results.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("t6_avg_max_abs_diff", "t6_avg_rows_off_gt_0.06", "hf32_card", "frontier_all10", "frontier_dev6",
                                      "frontier_heldout4", "olmo2_6ND", "others_6ND", "dev_compute_if_7B")}, ensure_ascii=False, indent=1))
