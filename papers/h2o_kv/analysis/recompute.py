"""H2O(arXiv:2306.14048) 논문 표의 인쇄 수치 재계산. 모델 추론 없음. 실행: python recompute.py (1초 미만, scipy 필요)

1. 정확도 표(표 1, 2, 6, 8, 9, 10, 11)의 분모 정합: 인쇄된 정확도가 lm-eval-harness 표준 평가 집합 크기 n의 k/n으로 만들어질 수 있는가.
   (평가 집합 크기는 논문에 적혀 있지 않다. 아래 N은 lm-eval-harness 기본 분할에 대한 가정이다.)
2. H2O 대 전체 캐시 차이의 표본 오차: 독립 비교(쌍 정보 없음)의 z 검정, Holm 보정, 80% 검출력 최소 차이, 90% 구간으로 본 동등 한계.
3. 본문의 요약 문장 점검(표 9의 범위, "일관된 개선", 표 10의 1.00% 이내).
4. 처리량·지연 표(표 3, 4, 5, 7)와 공식 A100 로그의 비를 다시 계산.
5. A100 로그의 KV 메모리·디코딩 바이트 산술.
6. 그림 2(a) 희소성 정의의 최악 꼬리 질량.
"""
import json
import math
from pathlib import Path

from scipy.stats import norm

import minimal_impl as M

OUT = Path(__file__).with_name("recompute_results.json")
R = {}

# ------------------------------------------------------------------ 1. 정확도 표 (논문 인쇄값)
N = {"COPA": 100, "OBQA": 500, "PIQA": 1838, "WINO": 1267, "MATHQA": 2985, "RTE": 277}  # 가정: lm-eval-harness 기본 분할
T1 = {  # 표 1: 모델 이름이 적혀 있지 않음. 열: PIQA COPA OBQA WINO
    "Full": [80.09, 81.00, 44.80, 71.51], "0-shot Full": [78.89, 76.00, 41.40, 70.00],
    "1-shot Full": [79.11, 76.00, 43.60, 70.24], "Local": [57.94, 56.00, 28.40, 51.30], "H2O": [79.22, 85.00, 43.80, 71.67]}
T1_COLS = ["PIQA", "COPA", "OBQA", "WINO"]
T2 = {  # 표 2 (OPT-30B, 20%). 열: COPA OBQA PIQA WINO
    "Full": [85.00, 43.20, 78.51, 70.24], "Local w/o H2": [48.00, 25.20, 55.82, 49.17], "Local w H2 (=H2O)": [84.00, 43.00, 78.45, 69.06],
    "Strided w/o H2": [50.00, 24.60, 56.20, 47.59], "Strided w H2": [83.00, 42.60, 78.24, 69.61],
    "Fixed w/o H2": [61.00, 23.80, 58.60, 49.88], "Fixed w H2": [76.00, 41.40, 77.80, 64.96]}
T2_COLS = ["COPA", "OBQA", "PIQA", "WINO"]
T6 = {"Full": [85.00, 43.20, 78.51], "H2O": [84.00, 43.00, 78.45], "Quant-4bit": [84.00, 43.28, 78.67], "H2O+Quant-4bit": [84.00, 43.20, 78.80]}
T6_COLS = ["COPA", "OBQA", "PIQA"]
T8 = {"Full": [85.00, 43.20, 78.51, 70.24], "TopK w/o H2": [80.00, 41.40, 76.96, 65.35], "TopK w H2": [82.00, 42.80, 77.96, 66.48]}
T8_COLS = ["COPA", "OBQA", "PIQA", "WINO"]
T9 = {  # (과제, 모델): Full, Local, H2만, Local+H2(=H2O)
    ("PIQA", "OPT-13B"): [77.37, 54.62, 76.12, 77.26], ("PIQA", "OPT-30B"): [78.51, 55.82, 67.25, 78.45],
    ("OBQA", "OPT-13B"): [41.40, 25.60, 30.40, 41.20], ("OBQA", "OPT-30B"): [43.20, 25.20, 26.60, 43.00],
    ("MATHQA", "OPT-13B"): [26.67, 22.04, 23.82, 26.93], ("MATHQA", "OPT-30B"): [26.23, 20.87, 21.98, 26.87],
    ("WINO", "OPT-13B"): [68.59, 49.96, 51.85, 67.32], ("WINO", "OPT-30B"): [70.24, 49.17, 47.36, 69.06]}
T10 = {  # (과제, 샷): [30B, 66B] 별 Full, Local, H2O
    ("OBQA", 5): {"Full": [43.20, 44.40], "Local": [25.20, 30.60], "H2O": [43.00, 44.20]},
    ("OBQA", 10): {"Full": [43.00, 44.80], "Local": [26.60, 38.80], "H2O": [42.80, 44.80]},
    ("COPA", 5): {"Full": [85.00, 83.00], "Local": [48.00, 59.00], "H2O": [84.00, 82.00]},
    ("COPA", 10): {"Full": [86.00, 85.00], "Local": [60.00, 76.00], "H2O": [85.00, 86.00]},
    ("MATHQA", 5): {"Full": [26.23, 27.87], "Local": [20.87, 25.49], "H2O": [26.87, 27.67]},
    ("MATHQA", 10): {"Full": [26.67, 27.00], "Local": [21.11, 23.08], "H2O": [26.47, 27.30]}}
T11 = {"Full": [85.00, 43.20, 78.51], "SpAtten": [82.00, 41.90, 77.06], "H2O": [84.00, 43.00, 78.45]}
T11_COLS = ["COPA", "OBQA", "PIQA"]


def consistent(acc, n):
    """acc(소수 둘째 자리 반올림)가 어떤 정수 k에 대한 k/n*100과 같은가."""
    k = round(acc / 100 * n)
    return abs(round(k / n * 100, 2) - acc) < 1e-9


def smallest_n(acc, lo=2, hi=5000):
    for n in range(lo, hi):
        if consistent(acc, n):
            return n
    return None


vals = []  # (표, 과제, 값)
for c, name in enumerate(T1_COLS):
    vals += [("T1", name, v[c]) for v in T1.values()]
for c, name in enumerate(T2_COLS):
    vals += [("T2", name, v[c]) for v in T2.values()]
for c, name in enumerate(T6_COLS):
    vals += [("T6", name, v[c]) for v in T6.values()]
for c, name in enumerate(T8_COLS):
    vals += [("T8", name, v[c]) for v in T8.values()]
for (task, model), v in T9.items():
    vals += [("T9", task, x) for x in v]
for (task, shots), d in T10.items():
    vals += [("T10", task, x) for v in d.values() for x in v]
for c, name in enumerate(T11_COLS):
    vals += [("T11", name, v[c]) for v in T11.values()]
bad = sorted({(t, task, v) for t, task, v in vals if not consistent(v, N[task])})
per_task = {}
for t_, task_, v_ in vals:
    d_ = per_task.setdefault(task_, {"n": N[task_], "values": 0, "consistent": 0, "chance_level": round(min(1.0, 0.01 / (100 / N[task_])), 3)})
    d_["values"] += 1
    d_["consistent"] += consistent(v_, N[task_])
R["denominator_check"] = {
    "assumed_n": N, "per_task": per_task, "n_values": len(vals), "n_consistent": len(vals) - len(bad),
    "inconsistent": [{"table": t, "task": task, "value": v, "smallest_n_that_fits": smallest_n(v)} for t, task, v in bad]}


# ------------------------------------------------------------------ 2. 차이의 표본 오차
def wilson(p, n, z=1.959964):
    ph = p
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def compare(task, a, b):
    """a, b는 정확도(%). 독립 두 비율의 차이 b - a."""
    n = N[task]
    pa, pb = a / 100, b / 100
    d = pb - pa
    se = math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    z = d / se if se > 0 else 0.0
    p = 2 * (1 - norm.cdf(abs(z)))
    se0 = math.sqrt(2 * ((pa + pb) / 2) * (1 - (pa + pb) / 2) / n)       # 검출력 계산용(귀무하의 합동 분산)
    lo, hi = d - 1.644854 * se, d + 1.644854 * se                         # 90% 구간(TOST)
    return {"task": task, "n": n, "full": a, "other": b, "diff_pt": round(100 * d, 2), "se_pt": round(100 * se, 2),
            "z": round(z, 2), "p": p, "mdd80_pt": round(100 * 2.8 * se0, 1),
            "equiv_margin_pt": round(100 * max(abs(lo), abs(hi)), 1),
            "wilson_full": [round(100 * x, 1) for x in wilson(pa, n)], "wilson_other": [round(100 * x, 1) for x in wilson(pb, n)]}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


h2o_cmp = []   # H2O(Local+H2) 대 같은 설정의 Full. 같은 숫자가 여러 표에 반복되므로 한 번만.
seen = set()


def add(label, task, full, h):
    key = (label, task, full, h)
    if key not in seen:
        seen.add(key)
        h2o_cmp.append({"label": label, **compare(task, full, h)})


for c, name in enumerate(T2_COLS):
    add("T2/T9/T10 OPT-30B 5-shot 20%", name, T2["Full"][c], T2["Local w H2 (=H2O)"][c])
for c, name in enumerate(T1_COLS):
    add("T1 (모델 미상) vs Full", name, T1["Full"][c], T1["H2O"][c])
for (task, model), v in T9.items():
    if model == "OPT-13B":
        add("T9 OPT-13B 5-shot", task, v[0], v[3])
for (task, shots), d in T10.items():
    for j, m in enumerate(["OPT-30B", "OPT-66B"]):
        if not (shots == 5 and m == "OPT-30B"):
            add(f"T10 {m} {shots}-shot", task, d["Full"][j], d["H2O"][j])
adj = holm([x["p"] for x in h2o_cmp])
for x, a in zip(h2o_cmp, adj):
    x["p_holm"] = a
    x["p"] = round(x["p"], 4)
    x["p_holm"] = round(a, 4)
R["h2o_vs_full"] = h2o_cmp
R["h2o_vs_full_summary"] = {
    "n_comparisons": len(h2o_cmp), "min_p": min(x["p"] for x in h2o_cmp), "min_p_holm": min(x["p_holm"] for x in h2o_cmp),
    "n_significant_holm_05": sum(x["p_holm"] < 0.05 for x in h2o_cmp),
    "max_abs_diff_pt": max(abs(x["diff_pt"]) for x in h2o_cmp),
    "equiv_margin_range_pt": [min(x["equiv_margin_pt"] for x in h2o_cmp), max(x["equiv_margin_pt"] for x in h2o_cmp)]}

# Local 대 Full은 뚜렷하다(대조)
loc = []
for c, name in enumerate(T2_COLS):
    loc.append({"label": "T2 OPT-30B Local(w/o H2) vs Full", **compare(name, T2["Full"][c], T2["Local w/o H2"][c])})
R["local_vs_full_T2"] = [{k: x[k] for k in ("task", "diff_pt", "z", "p")} for x in loc]

# 표 1: 0샷·1샷 전체 캐시 대비 H2O 이득
t1 = []
for c, name in enumerate(T1_COLS):
    for base in ("0-shot Full", "1-shot Full"):
        t1.append({"task": name, "baseline": base, **{k: v for k, v in compare(name, T1[base][c], T1["H2O"][c]).items() if k in ("diff_pt", "se_pt", "z", "p")}})
R["table1_h2o_vs_fewshot_full"] = t1

# 표 8, 11: 대안 대비
alt = []
for c, name in enumerate(T11_COLS):
    alt.append({"cmp": "T11 H2O vs SpAtten", **{k: v for k, v in compare(name, T11["SpAtten"][c], T11["H2O"][c]).items() if k in ("task", "diff_pt", "se_pt", "z", "p")}})
for c, name in enumerate(T8_COLS):
    alt.append({"cmp": "T8 TopK w H2 vs w/o H2", **{k: v for k, v in compare(name, T8["TopK w/o H2"][c], T8["TopK w H2"][c]).items() if k in ("task", "diff_pt", "se_pt", "z", "p")}})
R["alternatives_T8_T11"] = alt

# ------------------------------------------------------------------ 3. 본문 요약 문장 점검 (표 9, 표 10)
deg = {}
for (task, model), (full, loc_, h2, both) in T9.items():
    deg[f"{task}/{model}"] = {"local_only": round(full - loc_, 2), "h2_only": round(full - h2, 2), "local+h2": round(full - both, 2),
                              "h2_only_better_than_local_only": h2 > loc_}
singles = [v for d in deg.values() for v in (d["local_only"], d["h2_only"])]
R["table9_statements"] = {
    "paper_says_degradation_range": [2.85, 22.75], "recomputed_single_component_range": [min(singles), max(singles)],
    "per_cell": deg, "h2_only_beats_local_only_count": f"{sum(d['h2_only_better_than_local_only'] for d in deg.values())}/{len(deg)}",
    "local+h2_vs_full_max_drop_pt": max(d["local+h2"] for d in deg.values())}
d10 = []
for (task, shots), d in T10.items():
    for j, m in enumerate(["OPT-30B", "OPT-66B"]):
        d10.append({"task": task, "shots": shots, "model": m, "h2o_minus_full": round(d["H2O"][j] - d["Full"][j], 2),
                    "local_minus_full": round(d["Local"][j] - d["Full"][j], 2)})
R["table10_diffs"] = {"max_abs_h2o_minus_full": max(abs(x["h2o_minus_full"]) for x in d10),
                      "min_local_minus_full": min(x["local_minus_full"] for x in d10), "rows": d10}

# ------------------------------------------------------------------ 4. 처리량·지연 표
T3 = {  # 열: (6.7B,512+32) (30B,512+32) (6.7B,512+512) (30B,512+512) (6.7B,512+1024) (30B,512+1024); 값 (token/s, 배치)
    "Accelerate": [(20.4, 2), (0.6, 8), (15.5, 1), (0.6, 8), (5.6, 16), (0.6, 8)],
    "DeepSpeed": [(10.2, 16), (0.6, 4), (9.6, 16), (0.6, 4), (10.1, 16), (0.6, 4)],
    "FlexGen": [(20.2, 2), (8.1, 144), (16.8, 1), (8.5, 80), (16.9, 1), (7.1, 48)],
    "H2O(20%)": [(35.1, 4), (12.7, 728), (51.7, 4), (18.83, 416), (52.1, 4), (13.82, 264)]}
T3_COLS = ["6.7B 512+32", "30B 512+32", "6.7B 512+512", "30B 512+512", "6.7B 512+1024", "30B 512+1024"]
T4 = {"Accelerate": [(11.98, 1), (0.23, 2)], "DeepSpeed": [(3.52, 6), (0.31, 2)], "FlexGen": [(10.80, 1), (3.29, 44)], "H2O(20%)": [(30.40, 1), (6.70, 180)]}
ratios = {}
for base in ("Accelerate", "DeepSpeed", "FlexGen"):
    r3 = [round(T3["H2O(20%)"][i][0] / T3[base][i][0], 2) for i in range(6)]
    r4 = [round(T4["H2O(20%)"][i][0] / T4[base][i][0], 2) for i in range(2)]
    ratios[base] = {"T3": dict(zip(T3_COLS, r3)), "T4_6.7B_30B": r4, "max": max(r3 + r4)}
R["throughput_ratios"] = ratios
# 0.6은 소수 한 자리라 반올림 구간이 크다
R["rounding_interval_30B_0.6"] = {"18.83/0.65": round(18.83 / 0.65, 1), "18.83/0.55": round(18.83 / 0.55, 1)}
R["abstract_29x_29x_3x"] = {
    "29x_Accelerate": "T4 30B: 6.70/0.23 = %.2f" % (6.70 / 0.23),
    "29x_DeepSpeed": "T4 30B: 6.70/0.31 = %.2f ; T3 30B 512+512: 18.83/0.6 = %.1f (0.6의 반올림 구간 %.1f-%.1f)" % (
        6.70 / 0.31, 18.83 / 0.6, 18.83 / 0.65, 18.83 / 0.55),
    "3x_FlexGen": "T3 6.7B 512+1024: 52.1/16.9 = %.2f, 단 배치 4 대 1" % (52.1 / 16.9)}
R["batch_confound_T3"] = [
    {"col": T3_COLS[i], "h2o_batch": T3["H2O(20%)"][i][1], "flexgen_batch": T3["FlexGen"][i][1],
     "batch_ratio": round(T3["H2O(20%)"][i][1] / T3["FlexGen"][i][1], 2), "throughput_ratio": ratios["FlexGen"]["T3"][T3_COLS[i]]} for i in range(6)]
T7 = {"FlexGen": [(20.2, 2), (16.8, 1), (16.9, 1)], "H2O(20%)": [(35.1, 4), (51.7, 4), (52.1, 4)], "H2O-c(20%)": [(50.5, 70), (72.5, 52), (62.3, 44)]}
R["table7_quant"] = {"batch_ratio_c_over_h2o": [round(T7["H2O-c(20%)"][i][1] / T7["H2O(20%)"][i][1], 1) for i in range(3)],
                     "throughput_ratio_c_over_h2o": [round(T7["H2O-c(20%)"][i][0] / T7["H2O(20%)"][i][0], 2) for i in range(3)],
                     "paper_says": "배치가 20배 커졌지만 처리량 향상은 2배 미만"}

# 표 5와 A100 공식 로그 (로그의 total latency [s], total throughput [token/s], peak gpu mem [GB=GiB], cache size는 설정값)
LOG = {  # 파일: (FlexGen 실행들, H2O 실행들)
    "30b gbs1 7000+1024": {"flexgen": [57.095, 56.980], "h2o": [50.321, 50.544], "peak_flexgen": 77.579, "peak_h2o": 69.170},
    "13b gbs4 5000+5000": {"flexgen": [214.206], "h2o": [155.442], "peak_flexgen": 70.919, "peak_h2o": 46.511},
    "6.7b gbs24 2048+2048": {"flexgen": [99.477], "h2o": [53.490], "peak_flexgen": 74.764, "peak_h2o": 36.392},
}
PAPER_T5 = {"30b gbs1 7000+1024": (57.0, 50.4), "13b gbs4 5000+5000": (214.2, 155.4), "6.7b gbs24 2048+2048": (99.5, 53.5)}
t5 = {}
for k, v in LOG.items():
    fx, h2 = sum(v["flexgen"]) / len(v["flexgen"]), sum(v["h2o"]) / len(v["h2o"])
    t5[k] = {"flexgen_s": round(fx, 2), "h2o_s": round(h2, 2), "ratio": round(fx / h2, 3), "paper": PAPER_T5[k],
             "paper_ratio": round(PAPER_T5[k][0] / PAPER_T5[k][1], 3), "n_runs_flexgen": len(v["flexgen"]), "n_runs_h2o": len(v["h2o"])}
R["table5_vs_logs"] = t5
R["table5_throughput_identity"] = {
    "6.7b bs24 tokens": 24 * 2048, "flexgen_tok_s": round(24 * 2048 / 99.477, 1), "h2o_tok_s": round(24 * 2048 / 53.490, 1),
    "paper": [494.1, 918.9], "bs64_h2o_tok_s_log": 1160.902, "bs64_over_flexgen_bs24": round(1160.902 / 494.103, 2),
    "same_batch_throughput_ratio": round(918.9 / 494.1, 2)}

# ------------------------------------------------------------------ 5. KV 메모리와 디코딩 바이트 (6.7B, 배치 24, 2048+2048, A100)
s = M.MODEL_SHAPES["opt-6.7b"]
GiB = 2**30
tok_full_end = 4096
hh_k = int(2048 * 0.2)
cache_tokens = 2 * hh_k
kv_full = M.kv_bytes(s["L"], s["d"], tok_full_end, 24)
kv_h2o = M.kv_bytes(s["L"], s["d"], cache_tokens, 24)
W = 12.386 * GiB
saving = (kv_full - kv_h2o) / GiB
peak_diff = LOG["6.7b gbs24 2048+2048"]["peak_flexgen"] - LOG["6.7b gbs24 2048+2048"]["peak_h2o"]
avg_len = (2048 + 4095) / 2
kv_avg_full = M.kv_bytes(s["L"], s["d"], avg_len, 24)
roof = (W + kv_avg_full) / (W + kv_h2o)
dec_full, dec_h2o = 94.936, 49.366
kv64 = M.kv_bytes(s["L"], s["d"], cache_tokens, 64)
R["a100_6.7b_bs24"] = {
    "hh_k": hh_k, "cache_tokens": cache_tokens, "cache_fraction_of_final_len": round(cache_tokens / tok_full_end, 4),
    "kv_full_GiB": round(kv_full / GiB, 2), "kv_h2o_GiB": round(kv_h2o / GiB, 2), "kv_reduction_x": round(kv_full / kv_h2o, 2),
    "predicted_peak_memory_saving_GiB": round(saving, 2), "logged_peak_memory_diff_GiB": round(peak_diff, 2),
    "roofline_decode_bytes_ratio": round(roof, 2), "measured_decode_latency_ratio": round(dec_full / dec_h2o, 2),
    "measured_per_step_ms": [round(1000 * dec_full / 2047, 1), round(1000 * dec_h2o / 2047, 1)],
    "bytes_per_step_GB_full_avg": round((W + kv_avg_full) / 1e9, 1), "bytes_per_step_GB_h2o": round((W + kv_h2o) / 1e9, 1),
    "bs64_kv_h2o_GiB": round(kv64 / GiB, 2), "bs64_kv_full_GiB": round(M.kv_bytes(s["L"], s["d"], tok_full_end, 64) / GiB, 1)}
R["paper_intro_180GB"] = {"opt-30b_batch128_len1024_GB_decimal": round(M.kv_bytes(48, 7168, 1024, 128) / 1e9, 2),
                          "GiB": round(M.kv_bytes(48, 7168, 1024, 128) / GiB, 1)}
# 공식 스위트의 "20%" = 최종 길이(prompt+gen) 대비 비율
R["suite_budget_fraction_of_final_length"] = {
    f"{p}+{g} hh_ratio={r_}": round(M.flexgen_cache_tokens(p, r_) / (p + g), 3)
    for p, g, r_ in [(512, 32, 0.1), (512, 512, 0.2), (512, 1024, 0.3), (7000, 1024, 0.11), (5000, 5000, 0.2), (2048, 2048, 0.2)]}
R["suite_budget_fraction_of_prompt"] = {
    f"{p}+{g} hh_ratio={r_}": round(M.flexgen_cache_tokens(p, r_) / p, 3)
    for p, g, r_ in [(512, 32, 0.1), (512, 512, 0.2), (512, 1024, 0.3), (7000, 1024, 0.11), (5000, 5000, 0.2), (2048, 2048, 0.2)]}

# ------------------------------------------------------------------ 6. 희소성 정의의 최악 꼬리 질량
R["sparsity_definition_worst_tail_mass"] = {str(n): round(M.sparsity_worst_tail_mass(n), 3) for n in (128, 512, 2048, 8192)}

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
print(json.dumps({k: R[k] for k in ("denominator_check", "h2o_vs_full_summary", "table9_statements", "throughput_ratios", "table5_vs_logs",
                                    "a100_6.7b_bs24", "suite_budget_fraction_of_final_length", "sparsity_definition_worst_tail_mass")},
                 indent=1, ensure_ascii=False, default=float))
