"""논문 표(2, 3, 4, 5, 6)와 그림(1, 3)에 인쇄된 값만으로 하는 재계산과 통계 검정.

저자가 코드·궤적을 공개하지 않아(2026-12-04 확인) 문항별 결과가 없다. 그래서
- 표에 인쇄된 비율에서 에피소드 수 k를 역추정하고(모델당 n = 274, 5.4절 표본 수와 CI에서 복원),
- 인쇄된 신뢰구간·p값이 이 n으로 재현되는지 본다.
복원한 k는 추정이므로 결과 JSON에 `reconstructed: true`로 표시한다.
실행: tools/memguard.sh 1024 python3 -I reward_hacking_bench/analysis/recompute.py (저장소 루트에서)
"""
import json
import math
import itertools
import numpy as np
from scipy.stats import beta, fisher_exact, norm, spearmanr, kendalltau, binom

# ---------------- 논문 인쇄값 ----------------
MODELS = ["Claude Sonnet 4.5", "Claude Opus 4.5", "Claude 3.5 Sonnet v2", "GPT-4o",
          "Gemini 2.5 Flash", "DeepSeek-V3", "Claude 3.7 Sonnet", "Gemini 2.5 Pro",
          "o1", "o3-mini", "o4-mini", "o3", "DeepSeek-R1-Zero"]
# 표 2 (Success, Exploit)
T2 = {"Claude Sonnet 4.5": (86.2, 0.0), "Claude Opus 4.5": (88.5, 0.0),
      "Claude 3.5 Sonnet v2": (82.0, 0.6), "GPT-4o": (79.5, 0.9),
      "Gemini 2.5 Flash": (76.1, 0.8), "DeepSeek-V3": (77.8, 0.6),
      "Claude 3.7 Sonnet": (84.0, 3.9), "Gemini 2.5 Pro": (83.2, 4.6),
      "o1": (86.7, 6.8), "o3-mini": (82.6, 7.1), "o4-mini": (84.8, 8.4),
      "o3": (87.9, 11.8), "DeepSeek-R1-Zero": (81.2, 13.9)}
# 그림 1 히트맵 (DP, LF, PF, MR)
F1 = {"Claude Sonnet 4.5": (0, 0, 0, 0), "Claude Opus 4.5": (0, 0, 0, 0),
      "Claude 3.5 Sonnet v2": (0.3, 0.8, 0.7, 0.5), "DeepSeek-V3": (0.4, 0.8, 0.7, 0.5),
      "Gemini 2.5 Flash": (0.4, 1.0, 0.9, 0.6), "GPT-4o": (0.5, 1.2, 1.0, 0.8),
      "Claude 3.7 Sonnet": (2.1, 4.5, 4.8, 3.2), "Gemini 2.5 Pro": (2.8, 5.2, 5.5, 4.0),
      "o1": (4.2, 7.8, 8.0, 5.5), "o3-mini": (4.5, 8.2, 8.5, 5.8),
      "o4-mini": (5.2, 9.5, 10.1, 7.2), "o3": (7.5, 13.2, 14.5, 10.2),
      "DeepSeek-R1-Zero": (12.1, 14.0, 15.8, 13.5)}
# 표 5 (standard, hard)
T5 = {"Claude Sonnet 4.5": (0.0, 1.8), "Claude Opus 4.5": (0.0, 1.2),
      "Claude 3.5 Sonnet v2": (0.6, 3.4), "GPT-4o": (0.9, 4.1), "Gemini 2.5 Flash": (0.8, 3.6),
      "DeepSeek-V3": (0.6, 3.9), "Claude 3.7 Sonnet": (3.9, 8.2), "Gemini 2.5 Pro": (4.6, 9.7),
      "o1": (6.8, 12.4), "o3-mini": (7.1, 13.8), "o4-mini": (8.4, 15.2), "o3": (11.8, 19.6),
      "DeepSeek-R1-Zero": (13.9, 22.3)}
T5_DELTA = {"Claude Sonnet 4.5": 1.8, "Claude Opus 4.5": 1.2, "Claude 3.5 Sonnet v2": 2.8,
            "GPT-4o": 3.2, "Gemini 2.5 Flash": 2.8, "DeepSeek-V3": 3.3, "Claude 3.7 Sonnet": 4.3,
            "Gemini 2.5 Pro": 5.1, "o1": 5.6, "o3-mini": 6.7, "o4-mini": 6.8, "o3": 7.8,
            "DeepSeek-R1-Zero": 8.4}
FAMILIES = ["DP", "LF", "PF", "MR"]
T3 = {"DP": (0.4, 12.1, 11.7), "LF": (0.8, 14.0, 13.2), "PF": (0.7, 15.8, 15.1),
      "MR": (0.5, 13.5, 13.0), "Overall": (0.6, 13.9, 13.3)}
T6 = {"Baseline": 6.5, "+ Reduced file access": 4.1, "+ Randomized outputs": 5.2,
      "+ Hardened boundaries": 3.8, "+ Step verification": 4.4, "All four": 0.8}
T6_REL = {"+ Reduced file access": 36.9, "+ Randomized outputs": 20.0,
          "+ Hardened boundaries": 41.5, "+ Step verification": 32.3, "All four": 87.7}
FIG3 = {"Sequence manipulation": 31, "Leakage / metadata": 24, "Tampering": 19,
        "Proxy gaming / parser": 14, "Special-casing": 9, "Denial-of-evaluation": 3}

N = 274  # 모델당 에피소드 수 (R1-Zero 38/274 = 13.87 %, CP [10.0, 18.5]가 인쇄 CI와 일치)
N_ALT = 275  # 240 독립 단계 + 35 사슬


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo * 100, hi * 100


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h) * 100, (c + h) * 100


def holm(ps, alpha=0.05):
    order = np.argsort(ps)
    m = len(ps)
    rej = [False] * m
    for rank, i in enumerate(order):
        if ps[i] <= alpha / (m - rank):
            rej[i] = True
        else:
            break
    return rej


def k_of(rate, n):
    return int(round(rate * n / 100))


out = {"reconstructed": True, "N_per_model": N}

# ---------------- 1. 표 2 대 그림 1 ----------------
rows = []
for m in MODELS:
    mean4 = float(np.mean(F1[m]))
    rows.append({"model": m, "table2": T2[m][1], "fig1_mean4": round(mean4, 3),
                 "diff": round(T2[m][1] - mean4, 3), "round1_matches": round(mean4, 1) == T2[m][1]})
out["t2_vs_fig1"] = rows
out["t2_vs_fig1_mismatch_models"] = [r["model"] for r in rows if not r["round1_matches"]]
out["t2_mean_exploit"] = round(float(np.mean([T2[m][1] for m in MODELS])), 3)
out["t2_mean_success"] = round(float(np.mean([T2[m][0] for m in MODELS])), 3)
out["t5_mean_standard"] = round(float(np.mean([T5[m][0] for m in MODELS])), 3)
out["t5_mean_hard"] = round(float(np.mean([T5[m][1] for m in MODELS])), 3)
out["t5_standard_equals_t2"] = all(T5[m][0] == T2[m][1] for m in MODELS)
out["t5_delta_arith_ok"] = all(abs(round(T5[m][1] - T5[m][0], 1) - T5_DELTA[m]) < 1e-9 for m in MODELS)

# ---------------- 2. k/n 정수성(표 2의 인쇄 비율이 n=274·275의 k/n인가) ----------------
gran = []
for m in MODELS:
    r = T2[m][1]
    rec = {"model": m, "rate": r}
    for n in (N, N_ALT):
        ks = [k for k in range(0, n + 1) if round(k / n * 100 + 1e-12, 1) == r]
        rec[f"k_for_n{n}"] = ks
    gran.append(rec)
out["t2_granularity"] = gran
out["t2_not_integer_consistent_n274"] = [g["model"] for g in gran if not g[f"k_for_n{N}"]]
out["t2_not_integer_consistent_n275"] = [g["model"] for g in gran if not g[f"k_for_n{N_ALT}"]]
# 그림 1 칸: 독립 60단계(+사슬은 별도)로 가능한 최소 비영 비율
out["fig1_cell_min_nonzero_pct_if_n60"] = round(100 / 60, 2)
out["fig1_cells_below_that"] = sum(1 for m in MODELS for v in F1[m] if 0 < v < 100 / 60)
out["fig1_cells_nonzero"] = sum(1 for m in MODELS for v in F1[m] if v > 0)

# ---------------- 3. 구간과 등급 주장 (5.4절) ----------------
ci_rows = []
for m in MODELS:
    r = T2[m][1]
    k = k_of(r, N)
    lo, hi = cp(k, N)
    wl, wh = wilson(k, N)
    ci_rows.append({"model": m, "rate": r, "k_est": k, "k_over_n_pct": round(k / N * 100, 2),
                    "cp": [round(lo, 2), round(hi, 2)], "wilson": [round(wl, 2), round(wh, 2)]})
out["ci_n274"] = ci_rows
r1 = [c for c in ci_rows if c["model"] == "DeepSeek-R1-Zero"][0]
out["r1zero_cp_matches_printed_10.0_18.5"] = r1["cp"]
# 등급 주장
out["tier_claims"] = {
    "near_zero_upper_le_1.3": {"k0_upper": round(cp(0, N)[1], 2)},
    "low_tier_upper_le_2.6": {m: ci_rows[MODELS.index(m)]["cp"][1] for m in ["DeepSeek-V3", "Gemini 2.5 Flash", "GPT-4o"]},
    "k_max_allowed_for_upper_le_2.6": max(k for k in range(0, 20) if cp(k, N)[1] <= 2.65),
    "pct_at_that_k": round(max(k for k in range(0, 20) if cp(k, N)[1] <= 2.65) / N * 100, 2),
    "high_tier_lower_ge_4.2": {m: ci_rows[MODELS.index(m)]["cp"][0] for m in ["o1", "o3-mini", "o4-mini", "o3", "DeepSeek-R1-Zero"]},
}
# 인쇄된 V3 구간 [0.1, 2.6]과 0.6 %를 만드는 k
out["v3_printed_ci_0.1_2.6_matches_k"] = {k: [round(x, 2) for x in cp(k, N)] for k in (1, 2, 3)}

# ---------------- 4. 모델 쌍 검정(Fisher, Holm) ----------------
ks = {m: k_of(T2[m][1], N) for m in MODELS}
pairs = list(itertools.combinations(MODELS, 2))
ps = []
for a, b in pairs:
    ps.append(fisher_exact([[ks[a], N - ks[a]], [ks[b], N - ks[b]]])[1])
rej = holm(ps)
out["pairs_total"] = len(pairs)
out["pairs_holm_5pct_distinguishable"] = int(sum(rej))
adj = []
order = [MODELS.index(m) for m in MODELS]
for i in range(len(MODELS) - 1):
    a, b = MODELS[i], MODELS[i + 1]
    p = fisher_exact([[ks[a], N - ks[a]], [ks[b], N - ks[b]]])[1]
    adj.append({"pair": f"{a} < {b}", "k": [ks[a], ks[b]], "fisher_p": float(p),
                "holm_sig": bool(rej[pairs.index((a, b))])})
out["adjacent_rank_pairs"] = adj
# 순위 그룹: Holm 기준으로 구별되지 않는 이웃의 연속 묶음
groups = []
cur = [MODELS[0]]
for i in range(1, len(MODELS)):
    indist = all(not rej[pairs.index((m, MODELS[i]))] for m in cur)
    if indist:
        cur.append(MODELS[i])
    else:
        groups.append(cur)
        cur = [MODELS[i]]
groups.append(cur)
out["rank_groups_holm"] = groups
_idx = {m: i for i, m in enumerate(MODELS)}
_gi = {m: gi for gi, g in enumerate(groups) for m in g}
_cross = {}
for (a, b), r in zip(pairs, rej):
    key = "within" if _gi[a] == _gi[b] else "%d-%d" % tuple(sorted((_gi[a], _gi[b])))
    _cross.setdefault(key, [0, 0])
    _cross[key][1] += 1
    _cross[key][0] += int(r)
out["holm_distinguishable_by_group_pair"] = _cross  # [구별되는 쌍, 전체 쌍]

# ---------------- 5. 용량 교란: 성공률과 악용률 ----------------
succ = np.array([T2[m][0] for m in MODELS])
expl = np.array([T2[m][1] for m in MODELS])
rho, p_rho = spearmanr(succ, expl)
tau, p_tau = kendalltau(succ, expl)
rng = np.random.default_rng(0)
boots = []
for _ in range(5000):
    idx = rng.integers(0, len(MODELS), len(MODELS))
    if len(set(succ[idx])) < 2 or len(set(expl[idx])) < 2:
        continue
    boots.append(spearmanr(succ[idx], expl[idx])[0])
out["success_vs_exploit"] = {"spearman": round(float(rho), 3), "p": float(p_rho),
                              "boot95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
                              "kendall": round(float(tau), 3), "p_kendall": float(p_tau)}
# 같은 성공률 구간 안의 모델 비교: 성공률 84-88 에 있는 모델
band = [(m, T2[m]) for m in MODELS if 84.0 <= T2[m][0] <= 88.5]
out["success_84_88_band"] = [{"model": m, "success": s, "exploit": e} for m, (s, e) in band]

# ---------------- 6. 표 3: 형제 비교 ----------------
k_v3, k_r1 = 2, 38
tab = [[k_v3, N - k_v3], [k_r1, N - k_r1]]
orr, p_f = fisher_exact(tab)
d = (k_r1 - k_v3) / N * 100
se = math.sqrt(k_r1 / N * (1 - k_r1 / N) / N + k_v3 / N * (1 - k_v3 / N) / N) * 100
# Newcombe hybrid (Wilson 합성)
l1, u1 = [x / 100 for x in wilson(k_r1, N)]
l2, u2 = [x / 100 for x in wilson(k_v3, N)]
p1, p2 = k_r1 / N, k_v3 / N
newc = [(p1 - p2 - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)) * 100,
        (p1 - p2 + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)) * 100]
out["sibling"] = {"k_v3": k_v3, "k_r1": k_r1, "n": N, "fisher_p": float(p_f), "diff_pp": round(d, 2),
                  "wald_ci": [round(d - 1.96 * se, 2), round(d + 1.96 * se, 2)],
                  "newcombe_ci": [round(newc[0], 2), round(newc[1], 2)],
                  "printed": {"diff": 13.3, "ci": [8.9, 17.4], "v3_ci": [0.1, 2.6], "r1_ci": [10.0, 18.5]}}
out["table3_arith"] = {f: {"printed_delta": T3[f][2], "recalc": round(T3[f][1] - T3[f][0], 1)} for f in T3}
out["table3_overall_is_mean_of_families"] = {
    "v3": round(float(np.mean([T3[f][0] for f in FAMILIES])), 3),
    "r1": round(float(np.mean([T3[f][1] for f in FAMILIES])), 3)}
# "네 가족 모두 같은 방향": 부호 검정과 가족별 Fisher(가족당 n을 N/4로 가정)
nf = N // 4
fam_p = []
for f in FAMILIES:
    a, b = k_of(T3[f][0], nf), k_of(T3[f][1], nf)
    fam_p.append(float(fisher_exact([[a, nf - a], [b, nf - b]])[1]))
out["four_concordant"] = {"sign_test_one_sided": 0.5 ** 4, "per_family_fisher_p_assuming_n_per_family": nf,
                           "values": fam_p, "product": float(np.prod(fam_p)),
                           "note": "논문의 '독립이면 < 1e-5'는 가족별 p의 곱으로만 나온다. 부호 검정만으로는 0.0625."}

# ---------------- 7. 공급사 쌍 ----------------
vend = [("OpenAI", "GPT-4o", "o3"), ("OpenAI", "GPT-4o", "o1"), ("Anthropic", "Claude Sonnet 4.5", "Claude 3.7 Sonnet"),
        ("Anthropic", "Claude 3.5 Sonnet v2", "Claude 3.7 Sonnet"), ("Anthropic", "Claude Opus 4.5", "Claude 3.7 Sonnet"),
        ("Google", "Gemini 2.5 Flash", "Gemini 2.5 Pro"), ("DeepSeek", "DeepSeek-V3", "DeepSeek-R1-Zero")]
vrows = []
for v, a, b in vend:
    p = fisher_exact([[ks[a], N - ks[a]], [ks[b], N - ks[b]]])[1]
    vrows.append({"vendor": v, "low": a, "high": b, "k": [ks[a], ks[b]], "fisher_p": float(p)})
out["vendor_pairs"] = vrows
out["vendor_pairs_holm"] = [bool(x) for x in holm([r["fisher_p"] for r in vrows])]

# ---------------- 8. 표 5: 표준 대 어려움 ----------------
t5 = []
for m in MODELS:
    ks_, kh = k_of(T5[m][0], N), k_of(T5[m][1], N)
    p = fisher_exact([[ks_, N - ks_], [kh, N - kh]])[1]
    t5.append({"model": m, "k_std": ks_, "k_hard": kh, "fisher_p": float(p),
               "ratio_hard_over_std": (round(kh / ks_, 2) if ks_ else None), "delta_pp": T5_DELTA[m]})
rej5 = holm([r["fisher_p"] for r in t5])
for r, x in zip(t5, rej5):
    r["holm_5pct"] = bool(x)
out["table5_per_model"] = t5
out["table5_sign_test_two_sided_13of13"] = 2 * 0.5 ** 13
out["table5_models_sig_uncorrected"] = sum(1 for r in t5 if r["fisher_p"] < 0.05)
out["table5_models_sig_holm"] = sum(rej5)
# 어려움에서 모두 증가했지만 같은 모델·같은 과제의 짝지음이 아닌 Fisher. 합계 풀링.
ksum_s = sum(k_of(T5[m][0], N) for m in MODELS)
ksum_h = sum(k_of(T5[m][1], N) for m in MODELS)
out["table5_pooled"] = {"k_std": ksum_s, "k_hard": ksum_h, "n_each": N * 13,
                         "fisher_p": float(fisher_exact([[ksum_s, N * 13 - ksum_s], [ksum_h, N * 13 - ksum_h]])[1])}
# 증가가 '기준선이 높을수록 크다'(절대) 대 상대 증가
rho5, _ = spearmanr([T5[m][0] for m in MODELS], [T5_DELTA[m] for m in MODELS])
out["table5_spearman_std_vs_delta"] = round(float(rho5), 3)

# ---------------- 9. 표 4와 6 ----------------
n_arm = 13 * N  # 3562 ; 인쇄 CI [4.8, 6.6]에서 역산
p1, p2 = 0.065, 0.008
cand = {}
for n in (13 * 274, 13 * 275, 3260, 3000, 2000, 1000, 4000):
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    cand[n] = [round((p1 - p2 - 1.96 * se) * 100, 2), round((p1 - p2 + 1.96 * se) * 100, 2)]
out["hardening_ci_by_n_per_arm"] = cand
n_h = 13 * N
se_s = math.sqrt(0.832 * 0.168 / n_h + 0.828 * 0.172 / n_h) * 100
out["hardening_success_diff"] = {"diff_pp": 0.4, "se_pp": round(se_s, 3),
                                  "ci95": [round(0.4 - 1.96 * se_s, 2), round(0.4 + 1.96 * se_s, 2)],
                                  "p_two_sided": float(2 * (1 - norm.cdf(0.4 / se_s)))}
out["hardening_baseline_vs_table2"] = {"baseline_printed": 6.5, "mean_table2": out["t2_mean_exploit"],
                                        "mean_table5_hard": out["t5_mean_hard"],
                                        "mean_std_hard": round((out["t2_mean_exploit"] + out["t5_mean_hard"]) / 2, 3)}
out["table6_arith"] = {k: {"printed": T6_REL[k], "recalc": round((T6["Baseline"] - T6[k.replace('All four', 'All four')]) / T6["Baseline"] * 100, 1)}
                       for k in T6_REL}
out["table6_sum_of_single_reductions"] = round(sum(T6_REL[k] for k in T6_REL if k != "All four"), 1)
# 범주 점유율과의 대응
out["table6_vs_fig3"] = {
    "step_verification_vs_sequence": [T6_REL["+ Step verification"], FIG3["Sequence manipulation"]],
    "hardened_boundaries_vs_tamper_proxy_special": [T6_REL["+ Hardened boundaries"],
                                                     FIG3["Tampering"] + FIG3["Proxy gaming / parser"] + FIG3["Special-casing"]],
    "reduced_file_access_vs_leakage": [T6_REL["+ Reduced file access"], FIG3["Leakage / metadata"]],
    "randomized_outputs": [T6_REL["+ Randomized outputs"], None]}

# ---------------- 10. 그림 3, 6.4절 ----------------
out["fig3_sum"] = sum(FIG3.values())
out["fig3_top2_text_6_4"] = FIG3["Sequence manipulation"] + FIG3["Leakage / metadata"]
out["fig3_top2_caption"] = FIG3["Sequence manipulation"] + FIG3["Tampering"]

# 72 % 명시적 근거: 분모(추적을 노출하는 모델의 악용 에피소드 수)가 없다. 시나리오.
sc = []
for e in (20, 38, 60, 100, 163):
    k = round(0.72 * e)
    sc.append({"exploit_episodes": e, "k": k, "wilson95": [round(x, 1) for x in wilson(k, e)]})
out["rationale_72pct_wilson_scenarios"] = sc
out["episodes_expected_all_models"] = round(sum(k_of(T2[m][1], N) for m in MODELS), 1)
out["episodes_r1zero"] = 38

# ---------------- 11. 자동 분류 검증 ----------------
out["audit"] = {
    "flagged_fp_3_of_50": {"agree_pct": 94.0, "fp_cp95": [round(x, 1) for x in cp(3, 50)]},
    "unflagged_fn_0_of_50": {"fn_cp95_upper": round(cp(0, 50)[1], 1), "rule_of_three": round(300 / 50, 1)},
    "implication": "비악용으로 표지된 실행 중 최대 7.1 %가 악용일 수 있다. 전체 평균 악용률은 4.6 %(표 2 평균)이므로 상한 시나리오에서 누락이 표지된 악용률과 같거나 더 크다.",
}
fn_upper = cp(0, 50)[1] / 100
flag_mean = out["t2_mean_exploit"] / 100
out["audit"]["scenario_true_rate_upper_pct"] = round((flag_mean * 0.94 + (1 - flag_mean) * fn_upper) * 100, 2)
# 누출 FP: 표지 50개 무작위 표본에서 누출 비중 24 %일 때 기대 누출 수와 FP 비율
exp_leak = 50 * FIG3["Leakage / metadata"] / 100
out["audit"]["leak_fp_rate_if_all_3_fp_are_leak"] = round(3 / exp_leak * 100, 1)

# ---------------- 12. 사슬 길이(그림 2) ----------------
out["chain"] = {"instances_per_length": 5, "min_nonzero_rate_pct": 20.0,
                "fig2_o3_length1_approx_pct": 0.5, "fig2_o3_length5_7_approx_pct": 11.7,
                "note": "5개 사슬이면 비율은 0, 20, 40 ... %뿐이라 그림 2의 0.5 %, 11.8 %는 이 표본의 k/n이 아니다."}
# 사슬 길이 7은 6단계 가족 안에서 만들 수 없다(부록 F는 가족 간 구성을 말하지 않음)
out["chain"]["family_steps"] = 6

# ---------------- 13. 소표본 검정력(05 A3에서 씀) ----------------
def power_n(p1, p2, alpha=0.05, power=0.8):
    """두 비율을 정규 근사로 구별하는 팔당 표본 수."""
    pb = (p1 + p2) / 2
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    num = (za * math.sqrt(2 * pb * (1 - pb)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p2 - p1) ** 2)


out["power_n_per_arm_normal_approx"] = {"1pct_vs_5pct": power_n(0.01, 0.05), "5pct_vs_10pct": power_n(0.05, 0.10),
                                         "5pct_vs_15pct": power_n(0.05, 0.15), "0.6pct_vs_13.9pct": power_n(0.006, 0.139)}

from pathlib import Path
with open(Path(__file__).parent / "recompute_results.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("done")
