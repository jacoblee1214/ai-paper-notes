"""Lessons from the Trenches (arXiv:2405.14782v3) 표 재계산과 식 검산. 결정적 산술만 한다(시뮬레이션·모델 호출 없음).

입력은 논문 Table 1(v1과 v3의 같은 수치)과 본문에 적힌 수치뿐이다.
실행: python3 -I analysis/recompute.py   -> analysis/recompute_results.json
필요: numpy, scipy
"""
import json
import math
import os
from itertools import combinations

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
Z = 1.959963984540054

# ---- Table 1 (v3 표 1, v1 표 1과 같은 값). 값은 정확도 %, ± 는 95% 신뢰구간 반폭 %.
MODELS = ["GPT-NeoX-20B", "Llama-2-7B", "Falcon-7B", "Mistral-7B", "Mixtral-8x7B"]
T1 = {
    "ARC-C cloze": ([38.0, 43.5, 40.2, 50.1, 56.7], [2.78, 2.84, 2.81, 2.86, 2.84]),
    "ARC-C MMLU-style": ([26.6, 42.8, 25.9, 72.4, 81.3], [2.53, 2.83, 2.51, 2.56, 2.23]),
    "MMLU hybrid": ([27.6, 39.8, 29.1, 48.3, 59.7], [0.74, 0.79, 0.75, 0.80, 0.77]),
    "MMLU MMLU-style": ([24.5, 41.3, 25.4, 58.6, 67.1], [0.71, 0.80, 0.72, 0.77, 0.72]),
}
# 본문 §4.1의 ARC-Easy 두 수치(GPT-NeoX-20B)
ARC_E = {"cloze": (72.4, 1.80), "MMLU-style": (26.5, 1.78)}
# 시험 문항 수(공개 자료). 논문 본문에는 없다. 아래에서 표의 ± 로 역산해 일치 여부를 본다.
N_KNOWN = {"ARC-C": 1172, "MMLU": 14042, "ARC-E": 2376}


def se_from_half(h):
    return h / Z / 100.0


def implied_n(p, h):
    """p(1-p)/n * Z^2 = (h/100)^2  ->  n"""
    p = p / 100.0
    return p * (1 - p) * Z**2 / (h / 100.0) ** 2


def half_from_n(p, n, sample_sd=True):
    """Z * sqrt(p(1-p)/n). sample_sd 이면 하니스의 mean_stderr(분모 n-1)를 쓴다."""
    p = p / 100.0
    var = p * (1 - p) * (n / (n - 1) if sample_sd else 1.0)
    return 100 * Z * math.sqrt(var / n)


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, run)
    return adj


out = {"meta": {"paper": "arXiv:2405.14782v3", "z": Z}}

# ============ 1. ± 가 95% CI 반폭(1.96 SE)인지, 문항 수가 맞는지
rows = []
for col, (ps, hs) in T1.items():
    bench = "ARC-C" if col.startswith("ARC-C") else "MMLU"
    n = N_KNOWN[bench]
    for m, p, h in zip(MODELS, ps, hs):
        rows.append({
            "col": col, "model": m, "p": p, "half_paper": h,
            "implied_n": round(implied_n(p, h), 1),
            "half_from_known_n": round(half_from_n(p, n), 3),
            "abs_diff": round(abs(half_from_n(p, n) - h), 3),
        })
out["check_pm_is_95ci"] = rows
out["check_pm_max_abs_diff"] = max(r["abs_diff"] for r in rows)
arc_e = {}
for k, (p, h) in ARC_E.items():
    arc_e[k] = {"p": p, "half_paper": h, "implied_n": round(implied_n(p, h), 1),
                "half_from_n2376": round(half_from_n(p, 2376), 3)}
out["check_arc_easy"] = arc_e
# 부트스트랩이 아니라 닫힌 식과 일치하는지: 정수 n 에서 표 값이 반올림 안에서 일치하는 비율
within = sum(1 for r in rows if r["abs_diff"] <= 0.0051)
out["pm_match_rounding_count"] = [within, len(rows)]

# ============ 2. 프롬프트 형식이 만드는 차이: 크기, 표본오차, 순위
eff = []
pairs = [("ARC-C cloze", "ARC-C MMLU-style"), ("MMLU hybrid", "MMLU MMLU-style")]
for a, b in pairs:
    pa, ha = T1[a]
    pb, hb = T1[b]
    pv, deltas = [], []
    for i, m in enumerate(MODELS):
        d = pb[i] - pa[i]
        se = math.hypot(se_from_half(ha[i]), se_from_half(hb[i])) * 100
        # 같은 문항에서 잰 두 값이므로 짝 비교가 정확하지만 문항별 결과가 없어 비짝(독립) 근사를 쓴다.
        z = d / se
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        pv.append(p)
        deltas.append((m, d, se, z))
    adj = holm(np.array(pv))
    for (m, d, se, z), p, pa_ in zip(deltas, pv, adj):
        eff.append({"pair": f"{a} -> {b}", "model": m, "delta_pts": round(d, 2), "se_unpaired": round(se, 3),
                    "z": round(z, 2), "p": float(f"{p:.3g}"), "p_holm_within_pair": float(f"{pa_:.3g}"),
                    "rel_change_pct": round(100 * d / pa[MODELS.index(m)], 1)})
out["format_effect"] = eff
out["format_effect_summary"] = {
    "max_abs_pts": max(abs(e["delta_pts"]) for e in eff),
    "n_cells_over_20pts": sum(1 for e in eff if abs(e["delta_pts"]) > 20),
    "cells_over_20pts": [(e["model"], e["pair"], e["delta_pts"]) for e in eff if abs(e["delta_pts"]) > 20],
    "n_not_significant_holm05": [(e["model"], e["pair"], e["delta_pts"]) for e in eff if e["p_holm_within_pair"] >= 0.05],
    "sign_differs_by_model": {
        pair: sorted({1 if e["delta_pts"] > 0 else -1 for e in eff if e["pair"] == pair})
        for pair in {e["pair"] for e in eff}
    },
}
out["arc_easy_neox"] = {"delta_pts": round(ARC_E["MMLU-style"][0] - ARC_E["cloze"][0], 2)}

# 순위: 열 안 이웃 순위 구분 가능성(비짝 z, Holm 전체 10쌍)과 열 사이 순위 역전
rank_rows = {}
for col, (ps, hs) in T1.items():
    order = list(np.argsort(-np.array(ps)))
    ps_, pv_, labels = [], [], []
    for i, j in combinations(range(5), 2):
        z = (ps[i] - ps[j]) / (math.hypot(se_from_half(hs[i]), se_from_half(hs[j])) * 100)
        ps_.append(2 * (1 - stats.norm.cdf(abs(z))))
        labels.append((MODELS[i], MODELS[j]))
    adj = holm(np.array(ps_))
    neighbors = []
    for a, b in zip(order[:-1], order[1:]):
        k = labels.index((MODELS[a], MODELS[b])) if (MODELS[a], MODELS[b]) in labels else labels.index((MODELS[b], MODELS[a]))
        neighbors.append({"upper": MODELS[a], "lower": MODELS[b], "gap": round(ps[a] - ps[b], 2), "p_holm": float(f"{adj[k]:.3g}")})
    rank_rows[col] = {"order": [MODELS[i] for i in order], "neighbors": neighbors,
                      "n_distinct_pairs_of_10": int(sum(adj < 0.05)),
                      "pair_p_holm": {f"{a}|{b}": float(f"{x:.3g}") for (a, b), x in zip(labels, adj)}}
out["rank_within_column"] = rank_rows

inv = []
for a, b in pairs:
    for i, j in combinations(range(5), 2):
        da = T1[a][0][i] - T1[a][0][j]
        db = T1[b][0][i] - T1[b][0][j]
        if da * db < 0:
            inv.append({"pair": f"{a} vs {b}", "models": (MODELS[i], MODELS[j]), "gap_a": round(da, 2), "gap_b": round(db, 2)})
out["rank_inversions_between_prompt_styles"] = inv
out["spearman_between_styles"] = {
    f"{a} vs {b}": round(float(stats.spearmanr(T1[a][0], T1[b][0])[0]), 3) for a, b in pairs
}

# 서로 다른 프로토콜의 수치를 섞어 비교할 때(논문 §3.1 "숫자를 복사해 비교") 순위가 뒤집히는 경우
mixed = []
for a, b in pairs:
    for i in range(5):
        for j in range(5):
            if i == j:
                continue
            # i 는 형식 a 로, j 는 형식 b 로 보고한 경우
            apparent = T1[a][0][i] - T1[b][0][j]
            same_a = T1[a][0][i] - T1[a][0][j]
            same_b = T1[b][0][i] - T1[b][0][j]
            if apparent * same_a < 0 and apparent * same_b < 0:
                se = math.hypot(se_from_half(T1[a][1][i]), se_from_half(T1[b][1][j])) * 100
                mixed.append({"styles": f"{MODELS[i]}[{a}] vs {MODELS[j]}[{b}]",
                              "apparent_gap": round(apparent, 2), "gap_same_a": round(same_a, 2), "gap_same_b": round(same_b, 2),
                              "z_apparent": round(apparent / se, 2)})
out["mixed_protocol_inversions"] = mixed
out["mixed_protocol_inversion_count"] = len(mixed)
out["mixed_protocol_inversions_significant_z2"] = sum(1 for m in mixed if abs(m["z_apparent"]) > 2)

# ============ 3. 단일 실행 점 추정의 표본 오차 (§4.1, GPQA와 HumanEval)
def wilson(k, n, z=Z):
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h


def mdd_two_prop(p, n, alpha=0.05, power=0.8):
    """같은 n 두 모델, 기준 정확도 p 근처에서 독립 비교로 검출 가능한 최소 차이(정규 근사)."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return (za + zb) * math.sqrt(2 * p * (1 - p) / n)


single = {}
for name, n in [("GPQA diamond (n=198, 가정)", 198), ("HumanEval (n=164, 논문 §4.1)", 164), ("ARC-C (n=1172)", 1172), ("MMLU (n=14042)", 14042)]:
    r = {}
    for p in (0.3, 0.5, 0.7):
        lo, hi = wilson(round(p * n), n)
        r[str(p)] = {"wilson95_halfwidth_pts": round(50 * (hi - lo), 2),
                     "binom_sd_pts_upper_bound_for_resample": round(100 * math.sqrt(p * (1 - p) / n), 2),
                     "min_detectable_diff_pts_80power_unpaired": round(100 * mdd_two_prop(p, n), 2)}
    single[name] = r
out["single_run_precision"] = single

# 같은 문항 평가의 분산 분해(총분산 법칙): Var(점수) = Var_q(q_i)/n + E[q_i(1-q_i)]/n
# 예: 문항 절반은 확실히 맞고(q=1) 절반은 확실히 틀림(q=0) 이면 실행 간 분산 0, 문항 표집 분산 최대
n = 164
decomp = {}
for label, q in {"결정적 모델(q 가 0 또는 1, 정확도 0.7)": [1] * 115 + [0] * 49, "모든 문항 q=0.7": [0.7] * 164}.items():
    q = np.array(q, dtype=float)
    var_run = float(np.mean(q * (1 - q)) / n)  # 같은 문항에서 다시 샘플링할 때 점수의 분산
    var_item = float(np.var(q) / n)  # 문항 표본 추출에 의한 분산(모집단 문항 분포에서)
    decomp[label] = {"n": n, "run_sd_pts": round(100 * math.sqrt(var_run), 2), "item_sd_pts": round(100 * math.sqrt(var_item), 2),
                     "total_sd_pts": round(100 * math.sqrt(var_run + var_item), 2),
                     "single_run_binomial_sd_pts": round(100 * math.sqrt(0.7 * 0.3 / n), 2)}
out["variance_decomposition_example"] = decomp

# ============ 4. 부록 B 식 검산
# 식 (3) = 식 (4): BPB = (sum N / sum B) * log2 PPL, PPL 은 식 (2)
doc_lp = [np.array([-2.1, -0.4, -1.7, -3.0]), np.array([-0.9, -2.2, -1.1])]
doc_bytes = [17, 12]
N = sum(len(d) for d in doc_lp)
B = sum(doc_bytes)
total_lp = sum(d.sum() for d in doc_lp)
ppl = math.exp(-total_lp / N)  # 식 (2)
bpb3 = -total_lp / (math.log(2) * B)  # 식 (3)
bpb4 = (N / B) * math.log2(ppl)  # 식 (4)
out["eq3_eq4"] = {"ppl": ppl, "bpb_eq3": bpb3, "bpb_eq4": bpb4, "abs_diff": abs(bpb3 - bpb4)}

# 4.2 슬라이딩 윈도우 예(4500 토큰 문서, L=2048): 점수 매겨지는 토큰 수와 호출 수
L, doc = 2048, 4500
# 위 문서의 예와 직접 대조: 창 3개, 예측 수 2048+2048+404
wins = [(0, 2047, 2048), (2048, 4095, 2048), (4096, 4499, 404)]
out["window_example"] = {"windows": wins, "scored_total": sum(w[2] for w in wins), "doc_tokens": doc,
                         "n_calls_nonoverlap": math.ceil(doc / L)}
cost = {}
for s in (L, L // 2, L // 4, 256, 64, 1):
    cost[str(s)] = {"calls": math.ceil(doc / s), "ratio_to_nonoverlap": round(math.ceil(doc / s) / math.ceil(doc / L), 2),
                    "asymptotic_L_over_s": L / s}
out["sliding_window_cost_L2048_doc4500"] = cost

# 4.3 식 (1): 마지막 m 개 위치의 logits 가 y_0..y_{m-1} 을 예측한다(0 시작 색인이면 n-1+i)
n_x, m = 5, 3
out["eq1_index"] = {"logits_rows": n_x + m - 1, "row_predicting_y_i_zero_indexed": [n_x - 1 + i for i in range(m)],
                    "paper_index_l(n+i)": [n_x + i for i in range(m)],
                    "last_row_zero_indexed": n_x + m - 2,
                    "paper_index_valid_if_one_indexed": all(1 <= n_x + i <= n_x + m - 1 for i in range(m))}


# ============ 5. MMLU ± 가 이항 닫힌 식보다 좁은 이유: 하니스 그룹 표준오차(pooled_sample_stderr)
# v0.4.2 의 pooled_sample_stderr 는 과목 안 분산만 합치고 과목 평균 사이 분산은 빼먹는다(코드 정적 확인).
def pooled_sample_stderr(stderrs, sizes):  # 하니스 코드 그대로 옮김
    v = sum((s - 1) * e**2 * s for s, e in zip(sizes, stderrs)) / (sum(sizes) - len(sizes))
    return math.sqrt(v / sum(sizes))


def mean_stderr_bernoulli(p, n):
    return math.sqrt(p * (1 - p) * n / (n - 1) / n)


# (a) 고정 예: 과목 두 개, 크기 100, 정확도 0.9 와 0.3. 연결한 문항 200개의 직접 표준오차와 비교
sizes = [100, 100]
ps = [0.9, 0.3]
se_i = [mean_stderr_bernoulli(p, n) for p, n in zip(ps, sizes)]
pooled = pooled_sample_stderr(se_i, sizes)
pbar = sum(p * n for p, n in zip(ps, sizes)) / sum(sizes)
direct = math.sqrt(pbar * (1 - pbar) / sum(sizes))
out["pooled_stderr_fixed_example"] = {"sizes": sizes, "acc": ps, "pooled_se": pooled, "direct_concat_se": direct, "ratio": pooled / direct}

# (b) 표 1 MMLU 칸: 표의 ± 로 구한 분산이 이항 분산의 몇 %인가. 100% 보다 작은 부분이 과목 평균 사이 분산으로 설명되는 몫이다.
mm = []
for col in ("MMLU hybrid", "MMLU MMLU-style"):
    for m, p, h in zip(MODELS, *T1[col]):
        v_se = (h / 100 / Z) ** 2 * N_KNOWN["MMLU"]  # 표가 쓴 문항당 분산
        v_bin = (p / 100) * (1 - p / 100)
        within_frac = v_se / v_bin
        between_var = v_bin - v_se
        mm.append({"col": col, "model": m, "p": p, "within_frac_of_binomial": round(within_frac, 3),
                   "implied_between_subject_sd_pts": round(100 * math.sqrt(max(between_var, 0)), 1),
                   "se_underestimate_pct": round(100 * (1 - math.sqrt(within_frac)), 1)})
out["mmlu_pm_vs_binomial"] = mm


# ============ 6. 그림 2 아래 패널(10회 실행 평균의 95% 구간)이 재는 것: 실행 간 변동만
t9 = float(stats.t.ppf(0.975, 9))
fig2 = {}
for name, n in [("GPQA n=198 (가정)", 198), ("HumanEval n=164", 164)]:
    sd_run_max = 100 * math.sqrt(0.25 / n)  # 실행 간 SD 의 상한(모든 문항 q=0.5)
    fig2[name] = {"t_9df": round(t9, 3), "ten_run_halfwidth_pts_upper": round(t9 / math.sqrt(10) * sd_run_max, 2),
                  "item_sampling_wilson_halfwidth_p50_pts": round(50 * (wilson(n // 2, n)[1] - wilson(n // 2, n)[0]), 2)}
out["figure2_ten_run_ci_vs_item_ci"] = fig2


# ============ 7. v1 표 2(v3에서 삭제됨): 하위 이차 구조 아키텍처 12개의 lm-eval 사용 표시 집계. PDF 그림을 눈으로 읽어 옮긴 값
# a=lm-eval 사용이 보고됨(채운 원), s=지원되지만 사용 여부 불명(반원), d=평가했으나 lm-eval 미지원(빈 원)
T2 = {"H3": (0, 1, 1), "Hyena": (0, 2, 1), "Pythia": (5, 0, 0), "RWKV-4": (6, 0, 1), "RetNet": (0, 3, 0), "HGRN1": (5, 0, 2),
      "Mamba": (6, 0, 0), "GLA": (6, 0, 0), "Based": (7, 0, 0), "Griffin,Hawk": (0, 4, 0), "RWKV-5,6": (5, 0, 0), "HGRN2": (0, 4, 2)}
a = sum(v[0] for v in T2.values())
s_ = sum(v[1] for v in T2.values())
d_ = sum(v[2] for v in T2.values())
lo, hi = wilson(a, a + s_)
out["v1_table2"] = {"a": a, "s": s_, "d": d_, "supported_cells": a + s_, "a_share_of_supported": a / (a + s_),
                    "wilson95_a_share": [lo, hi], "archs_with_any_a": sum(1 for v in T2.values() if v[0] > 0), "archs": len(T2)}

with open(os.path.join(HERE, "recompute_results.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("saved", os.path.join(HERE, "recompute_results.json"))
