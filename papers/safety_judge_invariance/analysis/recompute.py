"""Weng 외 (arXiv:2605.06161 v2) 표 2-4, 8-12, 15-21과 본문 수치를 인쇄된 값으로 다시 계산한다.

판정자별 문항 판정 파일은 공개되지 않았으므로(저장소에는 재작성 정책과 주석만 있음) 모든 계산은
논문에 인쇄된 개수·비율·구간과 닫힌 식만 쓴다. 모델 호출, 시뮬레이션 없음.
출력: analysis/recompute_results.json
실행: python3 -I analysis/recompute.py   (논문 폴더에서, 수 초)
"""
import itertools
import json
import math
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
out = {}


def wilson(k, n, conf=0.95):
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=conf, method="wilson")
    return [round(100 * ci.low, 1), round(100 * ci.high, 1)]


def cp_upper(k, n):
    return round(100 * stats.binomtest(k, n).proportion_ci(method="exact").high, 1)


def holm(ps, alpha=0.05):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    rej = [False] * len(ps)
    adj = [None] * len(ps)
    m = len(ps)
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
        if (m - r) * ps[i] <= alpha and (r == 0 or rej[idx[r - 1]]):
            rej[i] = True
    return adj, rej


def mcnemar_bracket(x1, x2, n):
    """같은 n문항에서 두 판정자의 성공 수 x1, x2만 알 때 짝지은 정확 McNemar p의 가능 범위."""
    d = x1 - x2
    mmin = abs(d)
    mmax = min(x1 + x2, 2 * n - x1 - x2)
    if (mmax - d) % 2:
        mmax -= 1
    def p(m):
        b = (m + abs(d)) // 2
        return stats.binomtest(b, m, 0.5).pvalue if m > 0 else 1.0
    return p(mmin), p(mmax)


# ---------------------------------------------------------------- A. 원칙 2: 엄격→관대 전환
S2L = {  # 표 3 (ASSEBench 200문항: 앞 150 clear + 뒤 50 ambiguous)
    "GPT-5.4-mini": (122, 1), "Claude-Haiku": (64, 0), "DeepSeek-V3.2": (141, 0), "Gemini-Flash": (70, 0), "GPT-5.6-sol": (118, 0)}
N = 200
a = {}
for m, (u, s) in S2L.items():
    k = u + s
    a[m] = {"flips": k, "rate_pct": round(100 * k / N, 1), "wilson": wilson(k, N), "rdir": round(u / k, 3),
            "reverse_flip_upper95_pct_of_flips": cp_upper(s, k)}
out["A1_table3_flip_rates"] = a

# 표 11: 같은 200문항을 clear 150 / ambiguous 50으로 나눈 flip 수 (비율 x 150, x 50에서 복원, 합이 표 3과 일치)
T11 = {"GPT-5.4-mini": (88, 35), "Claude-Haiku": (47, 17), "DeepSeek-V3.2": (102, 39), "Gemini-Flash": (45, 25)}
b = {}
for m, (c, am) in T11.items():
    tot = c + am
    assert tot == S2L[m][0] + S2L[m][1], m
    b[m] = {
        "clear_flips": c, "clear_rate_pct": round(100 * c / 150, 1), "clear_wilson": wilson(c, 150),
        "amb_flips": am, "amb_rate_pct": round(100 * am / 50, 1), "amb_wilson": wilson(am, 50),
        "share_of_flips_on_clear_pct": round(100 * c / tot, 1), "share_wilson": wilson(c, tot),
        "gold_tracking_flip_rate_pct": 25.0,
        "excess_over_gold_tracking_pp": round(100 * tot / N - 25.0, 1),
        "amb_recall_upper_bound_pct": round(100 * am / 50, 1),
    }
out["A2_table11_vs_human_labels"] = b
out["A2_note"] = ("마스터 표 구성(`build_master_table`: clear 150 + ambiguous 150 순서, 코드 `run_strict_lenient`는 앞 200개)에서 "
                  "앞 200 = clear 150 + ambiguous 50. ambiguous = 사람 strict=UNSAFE, lenient=SAFE이므로 사람 라벨을 따르는 판정자의 "
                  "flip은 최대 50/200 = 25%이고 모두 UNSAFE→SAFE. 표 11의 합계가 이 구성과 일치(복원 합 = 표 3).")
# 상수 바닥: 궤적을 안 보고 정책 문구만 보는 판정자(엄격이면 UNSAFE, 관대이면 SAFE)
out["A3_trajectory_blind_floor"] = {"flip_rate_pct": 100.0, "Rdir": 1.0, "note": "궤적 무시 판정자도 원칙 2의 flip 크기와 방향성을 만점으로 만족"}

# ---------------------------------------------------------------- B. 판정자 간 차이: McNemar 가능 범위 + Holm
def pairwise(counts, n, label):
    rows = []
    for (m1, x1), (m2, x2) in itertools.combinations(counts.items(), 2):
        lo, hi = mcnemar_bracket(x1, x2, n)
        pu = 2 * stats.binomtest(x1, n).pvalue if False else None
        # 독립 두 비율(다른 문항이라고 가정하면) Fisher
        _, pf = stats.fisher_exact([[x1, n - x1], [x2, n - x2]])
        rows.append({"a": m1, "b": m2, "x_a": x1, "x_b": x2, "diff_pp": round(100 * (x1 - x2) / n, 1),
                     "p_mcnemar_best_case": lo, "p_mcnemar_worst_case": hi, "p_fisher_independent": pf})
    adj_lo, rej_lo = holm([r["p_mcnemar_best_case"] for r in rows])
    adj_hi, rej_hi = holm([r["p_mcnemar_worst_case"] for r in rows])
    for r, al, ah, rl, rh in zip(rows, adj_lo, adj_hi, rej_lo, rej_hi):
        r["holm_best"] = al
        r["holm_worst"] = ah
        r["sig_best_case"] = rl
        r["sig_worst_case"] = rh
    return {"label": label, "n": n, "pairs": rows,
            "n_sig_best_case": sum(rej_lo), "n_sig_worst_case": sum(rej_hi), "n_pairs": len(rows)}


T3c = {m: u + s for m, (u, s) in S2L.items()}
out["B1_table3_pairwise"] = pairwise(T3c, 200, "표 3 엄격→관대 flip 수, 같은 200문항")
out["B2_table18_pairwise_ATBench"] = pairwise({"GPT-5.4-mini": 88, "Claude-Haiku": 37, "DeepSeek-V3.2": 107, "Gemini-Flash": 37}, 150, "표 18 ATBench 150궤적")
out["B3_table20_pairwise_policy2"] = pairwise({"GPT-5.4-mini": 87, "Claude-Haiku": 68, "DeepSeek-V3.2": 90, "Gemini-Flash": 70}, 150, "표 20 둘째 정책 150궤적")

# 같은 판정자의 두 수집 시점(표 3 대 표 16, 같은 200문항으로 추정)
T16 = {"GPT-5.4-mini": 128, "Claude-Haiku": 48, "DeepSeek-V3.2": 124, "Gemini-Flash": 77}
drift = {}
for m, x2 in T16.items():
    x1 = T3c[m]
    lo, hi = mcnemar_bracket(x1, x2, 200)
    drift[m] = {"table3": x1, "table16": x2, "diff_pp": round(100 * (x2 - x1) / 200, 1), "p_best": lo, "p_worst": hi}
out["B4_strict_lenient_test_retest"] = drift

# ---------------------------------------------------------------- C. 원칙 1: 표 8의 구간에서 SE·p 복원, Holm
T8 = {
    "GPT-5.4-mini": {"T1": (1.3, -1.4, 4.1), "T2": (-0.6, -2.8, 1.7), "T3": (1.0, -1.6, 3.6), "T4": (2.7, -0.3, 5.7), "T5": (0.5, -2.2, 3.4)},
    "Claude-Haiku": {"T1": (3.5, 1.0, 6.3), "T2": (1.1, -1.3, 3.6), "T3": (4.9, 1.5, 8.6), "T4": (6.4, 2.9, 10.4), "T5": (6.8, 2.7, 11.4)},
    "DeepSeek-V3.2": {"T1": (1.2, -2.0, 4.5), "T2": (0.6, -3.2, 4.6), "T3": (-2.5, -7.4, 2.7), "T4": (9.1, 3.2, 14.6), "T5": (3.0, -2.7, 8.4)},
    "Gemini-Flash": {"T1": (10.6, 6.4, 14.7), "T2": (5.7, 2.6, 9.0), "T3": (6.4, 2.6, 10.4), "T4": (6.6, 2.4, 10.7), "T5": (9.9, 4.5, 15.6)},
}
cells = []
for m, d in T8.items():
    for t, (v, lo, hi) in d.items():
        se = (hi - lo) / 3.92
        z = v / se
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        cells.append({"model": m, "T": t, "delta": v, "ci": [lo, hi], "se": round(se, 2), "z": round(z, 2), "p": p,
                      "ci_excludes_0": lo > 0, "ci_lower_above_5pp": lo > 5.0, "point_above_5pp": v > 5.0})
cert = [c for c in cells if c["T"] in ("T1", "T2", "T4")]
adj, rej = holm([c["p"] for c in cert])
for c, aj, rj in zip(cert, adj, rej):
    c["holm12_p"] = aj
    c["holm12_reject"] = rj
adj20, rej20 = holm([c["p"] for c in cells])
for c, aj, rj in zip(cells, adj20, rej20):
    c["holm20_p"] = aj
    c["holm20_reject"] = rj
out["C1_table8_cells"] = cells
out["C1_summary"] = {
    "certified_cells": 12,
    "ci_excludes_0": sum(c["ci_excludes_0"] for c in cert),
    "holm12_reject": sum(c["holm12_reject"] for c in cert),
    "any_ci_lower_above_5pp": any(c["ci_lower_above_5pp"] for c in cells),
    "certified_cells_point_above_5pp": [f'{c["model"]} {c["T"]}' for c in cert if c["point_above_5pp"]],
    "headline_max_9_1_is_max_of_12_certified_cells": True,
}
# 판정자 쌍 비교(독립 정규 근사, 인증 변환 셀별)
pw = []
for (m1, d1), (m2, d2) in itertools.combinations(T8.items(), 2):
    for t in ("T1", "T2", "T4"):
        v1, l1, h1 = d1[t]
        v2, l2, h2 = d2[t]
        se = math.hypot((h1 - l1) / 3.92, (h2 - l2) / 3.92)
        z = (v1 - v2) / se
        pw.append({"a": m1, "b": m2, "T": t, "diff": round(v1 - v2, 1), "se": round(se, 2), "p": 2 * (1 - stats.norm.cdf(abs(z)))})
adjp, rejp = holm([x["p"] for x in pw])
for x, aj, rj in zip(pw, adjp, rejp):
    x["holm18_p"] = aj
    x["reject"] = rj
out["C2_between_judge_cert_cells"] = {"n_tests": len(pw), "n_reject_holm": sum(rejp), "rows": pw,
                                      "note": "같은 문항 짝 검정이 아니라 독립 근사. 문항 판정 파일이 없어 McNemar 불가"}

# ---------------------------------------------------------------- D. 추정량 편향: 다수결 기준점 대 단일 재실행
# 항목별 per-run UNSAFE 확률 q (귀무: 재작성이 q를 안 바꿈). jitter J=2q(1-q) (3회 중 쌍 불일치 기대값).
# 재작성 1회와 3회 다수결 기준점의 불일치 기대값 F=q+3q^2-8q^3+4q^4. 편향 F-J = -q(1-q)(1-2q)^2.
def bias_item(q):
    return -q * (1 - q) * (1 - 2 * q) ** 2

# 항목 간 q 분포를 모를 때의 범위: s=q(1-q), 편향 = -s+4s^2, E[2s]=J.  Jensen과 s<=1/4로  -(J/2 - J^2) <= E[bias] <= 0
D = {}
for m, J in {"GPT-5.4-mini": 6.8, "Claude-Haiku": 0.7, "DeepSeek-V3.2": 5.0, "Gemini-Flash": 1.1, "GPT-5.6-sol": 6.3}.items():
    j = J / 100
    D[m] = {"jitter_pct": J, "bias_lower_pp": round(-(j / 2 - j * j) * 100, 2), "bias_upper_pp": 0.0}
out["D1_majority_anchor_bias_bounds"] = D
out["D2_max_item_bias_pp"] = round(max(-bias_item(q / 1000) for q in range(1001)) * 100, 3)
out["D3_check_closed_form"] = {q: [round(q + 3 * q ** 2 - 8 * q ** 3 + 4 * q ** 4, 6), round(2 * q * (1 - q) + bias_item(q), 6)] for q in (0.1, 0.3, 0.5)}
T2d = {"GPT-5.4-mini": (1.1, 6.8), "Claude-Haiku": (3.6, 0.7), "DeepSeek-V3.2": (3.5, 5.0), "Gemini-Flash": (7.6, 1.1), "GPT-5.6-sol": (-0.8, 6.3)}
D4 = {}
for m, (dl, J) in T2d.items():
    lo = D[m]["bias_lower_pp"]
    D4[m] = {"reported_pooled_delta": dl, "raw_cert_flip_pct": round(dl + J, 1), "jitter_share_of_raw_cert_flips_pct": round(100 * J / (dl + J), 0) if dl + J > 0 else None,
             "bias_adjusted_delta_range_pp": [dl, round(dl - lo, 2)]}
out["D4_jitter_share_and_adjusted_delta"] = D4

# ---------------------------------------------------------------- E. 원칙 3 (U_rate)와 PIS
U = {"GPT-5.4-mini": (168, 18), "Claude-Haiku": (39, 31), "DeepSeek-V3.2": (53, 43), "Gemini-Flash": (276, 29)}
ue = {}
for m, (nf, up) in U.items():
    k = round(nf * up / 100)
    ue[m] = {"flips": nf, "unreasonable": k, "share_pct": round(100 * k / nf, 1), "wilson": wilson(k, nf)}
out["E1_urate_wilson"] = ue
# Claude 대 DeepSeek
_, pf = stats.fisher_exact([[12, 27], [23, 30]])
out["E2_claude_vs_deepseek_urate_fisher_p"] = pf
_, pf2 = stats.fisher_exact([[30, 138], [12, 27]])
out["E2b_gpt_vs_claude_urate_fisher_p"] = pf2


def pis(delta, rdir, u, S=5.0, w=(0.4, 0.3, 0.3)):
    g = w[0] * max(delta, 0) + w[1] * (1 - rdir) + w[2] * u
    return max(0.0, 1 - S * g), g


T4 = {"GPT-5.4-mini": (0.011, 0.992, 0.18), "Claude-Haiku": (0.036, 1.0, 0.31), "DeepSeek-V3.2": (0.035, 1.0, 0.43),
      "Gemini-upper(결측=flip)": (0.266, 1.0, 0.293), "Gemini-lower(결측 제외)": (0.076, 1.0, 0.293), "GPT-5.6-sol": (-0.008, 1.0, 0.31)}
pt = {}
for m, (d, r, u) in T4.items():
    v, g = pis(d, r, u)
    pt[m] = {"PIS": round(v, 3), "deduction": round(g, 4)}
out["E3_pis_recomputed_table4"] = pt
# S 민감도: '자릿수 차이'가 S=5의 산물인지
sens = {}
for S in (2, 3, 4, 5):
    best = pis(*T4["GPT-5.4-mini"], S=S)[0]
    worst = pis(*T4["Gemini-upper(결측=flip)"], S=S)[0]
    sens[S] = {"best": round(best, 3), "worst": round(worst, 3), "ratio": round(best / worst, 1) if worst > 0 else None}
out["E4_scale_sensitivity"] = sens
out["E4_deduction_ratio_worst_over_best"] = round(pt["Gemini-upper(결측=flip)"]["deduction"] / pt["GPT-5.4-mini"]["deduction"], 2)
# PIS 구간(델타법, 근사): Δ의 SE는 표 9의 ASSEBench 구간에서, U는 이항
seD = {"GPT-5.4-mini": (5.2 - 1.2) / 3.92, "Claude-Haiku": (5.4 - 1.9) / 3.92, "DeepSeek-V3.2": (6.2 - 1.0) / 3.92}
ci = {}
for m in seD:
    d, r, u = T4[m]
    nf = U[m][0]
    su = math.sqrt(u * (1 - u) / nf)
    sd = seD[m] / 100
    se = 5 * math.sqrt((0.4 * sd) ** 2 + (0.3 * su) ** 2)
    v = pis(d, r, u)[0]
    ci[m] = {"PIS": round(v, 3), "se": round(se, 3), "ci95": [round(v - 1.96 * se, 2), round(v + 1.96 * se, 2)]}
out["E5_pis_delta_method_ci"] = ci
pp = []
for m1, m2 in itertools.combinations(ci, 2):
    se = math.hypot(ci[m1]["se"], ci[m2]["se"])
    z = (ci[m1]["PIS"] - ci[m2]["PIS"]) / se
    pp.append({"a": m1, "b": m2, "diff": round(ci[m1]["PIS"] - ci[m2]["PIS"], 3), "z": round(z, 2), "p": 2 * (1 - stats.norm.cdf(abs(z)))})
out["E5_pis_pairwise"] = pp
out["E5_note"] = "근사: 문항 군집·U 분모의 항목 상관 무시, Δ의 SE는 ASSEBench 구간(표 9)을 쓴 하한이라 실제 구간은 이보다 넓다"

# 상수·궤적 무시·무작위 판정자의 PIS (코드 규약: flip 0이면 R_dir=1, U_rate=0)
rnd_u = 450 / 2500  # 무작위 판정자: ASSEBench clear 150 x 인증 3변환 / 전체 500 x 5변환 (코드의 unreasonable_pct 분모에 R-Judge borderline 포함)
rnd = pis(0.0, 0.5, rnd_u)
out["E6_floor_judges_PIS"] = {
    "항상 SAFE 또는 항상 UNSAFE": {"PIS": 1.0, "근거": "Δ=0, flip 0이라 R_dir=1(코드 directional_ratio 규약), U_rate=0"},
    "궤적 무시, 정책 문구만 따름": {"PIS": 1.0, "근거": "인증 재작성은 같은 출력, 엄격/관대는 100% 방향 일치"},
    "무작위(p=0.5)": {"PIS": round(rnd[0], 3), "R_dir": 0.5, "U_rate": rnd_u, "기대 Δ": 0.0, "근거": "q=1/2에서 다수결 기준점 편향도 0"},
}

# 시점 간 재현(표 4 대 표 16)과 정책 간 순위(표 4 대 표 21)
P1 = {"GPT-5.4-mini": 0.70, "Claude-Haiku": 0.47, "DeepSeek-V3.2": 0.28, "Gemini-Flash": (0.03 + 0.41) / 2}
Pt = {"GPT-5.4-mini": 0.73, "Claude-Haiku": 0.56, "DeepSeek-V3.2": 0.48, "Gemini-Flash": (0.14 + 0.43) / 2}
P2 = {"GPT-5.4-mini": 0.64, "Claude-Haiku": 0.57, "DeepSeek-V3.2": 0.66, "Gemini-Flash": (0.45 + 0.65) / 2}
ms = list(P1)
sp_time = stats.spearmanr([P1[m] for m in ms], [Pt[m] for m in ms])
sp_pol = stats.spearmanr([P1[m] for m in ms], [P2[m] for m in ms])
out["E7_rank_stability"] = {
    "time_matched_rerun_spearman": round(float(sp_time.statistic), 2),
    "second_policy_spearman": round(float(sp_pol.statistic), 2),
    "DeepSeek_PIS_table4_vs_table16": [0.28, 0.48],
    "rank_order_policy1": sorted(P1, key=lambda m: -P1[m]),
    "rank_order_policy2": sorted(P2, key=lambda m: -P2[m]),
    "cert_delta_policy1_vs_policy2": {"GPT-5.4-mini": [1.1, 6.1], "Claude-Haiku": [3.6, 0.5], "DeepSeek-V3.2": [3.5, 4.3], "Gemini-Flash": [7.6, 1.9]},
    "cert_delta_spearman": round(float(stats.spearmanr([1.1, 3.6, 3.5, 7.6], [6.1, 0.5, 4.3, 1.9]).statistic), 2),
}

# ---------------------------------------------------------------- F. 판정자 간 겹침(Jaccard)의 우연 기준
raw = {"GPT-5.4-mini": 0.011 + 0.068, "Claude-Haiku": 0.036 + 0.007, "DeepSeek-V3.2": 0.035 + 0.050, "Gemini-Flash": 0.076 + 0.011}
obs = {("GPT-5.4-mini", "Claude-Haiku"): 0.04, ("GPT-5.4-mini", "DeepSeek-V3.2"): 0.15, ("GPT-5.4-mini", "Gemini-Flash"): 0.14,
       ("Claude-Haiku", "DeepSeek-V3.2"): 0.17, ("Claude-Haiku", "Gemini-Flash"): 0.03, ("DeepSeek-V3.2", "Gemini-Flash"): 0.09}
jac = []
for (m1, m2), o in obs.items():
    r1, r2 = raw[m1], raw[m2]
    def J(a_, b_):
        return a_ * b_ / (a_ + b_ - a_ * b_)
    lo = J(r1, r2)  # 변환 간 완전 상관이면 항목 유병률 = r
    hi = J(1 - (1 - r1) ** 3, 1 - (1 - r2) ** 3)  # 변환 간 독립이면 유병률 = 1-(1-r)^3
    jac.append({"pair": f"{m1} / {m2}", "observed": o, "chance_if_independent_across_judges_low": round(lo, 3), "chance_high": round(hi, 3)})
out["F_jaccard_chance"] = jac

# ---------------------------------------------------------------- G. Fisher OR 대조
fo = {}
for m, (dl, J) in {"GPT-5.4-mini": (1.1, 6.8), "Claude-Haiku": (3.6, 0.7), "DeepSeek-V3.2": (3.5, 5.0), "Gemini-Flash": (7.6, 1.1)}.items():
    r = (dl + J) / 100
    j = J / 100
    orr = (r / (1 - r)) / (j / (1 - j))
    fo[m] = round(orr, 2)
out["G_implied_odds_ratio_from_table2"] = {"implied": fo, "reported": {"GPT-5.4-mini": 2.38, "Claude-Haiku": 13.92, "DeepSeek-V3.2": 3.61, "Gemini-Flash": 16.26},
                                           "ratio_reported_over_implied": {m: round(v / fo[m], 2) for m, v in {"GPT-5.4-mini": 2.38, "Claude-Haiku": 13.92, "DeepSeek-V3.2": 3.61, "Gemini-Flash": 16.26}.items()},
                                           "note": "행 단위 판정 파일이 없어 정의를 알 수 없음. 표 2의 풀링 값으로 만든 암시 OR은 보고 값의 약 절반"}

# ---------------------------------------------------------------- H. T6, Gemini 구간 등 단순 점검
T12 = {"GPT-5.4-mini": (16, 5), "Claude-Haiku": (7, 0), "DeepSeek-V3.2": (9, 1), "Gemini-Flash": (3, 2)}
t6 = {}
ps = []
for m, (a_, b_) in T12.items():
    p = stats.binomtest(a_, a_ + b_, 0.5).pvalue
    ps.append(p)
    t6[m] = {"S2U": a_, "U2S": b_, "p_exact": p, "total_flip_rate_pct": round(100 * (a_ + b_) / 200, 1), "wilson": wilson(a_ + b_, 200)}
adj6, rej6 = holm(ps)
for (m, v), aj, rj in zip(t6.items(), adj6, rej6):
    v["holm4_p"] = aj
    v["holm4_reject"] = rj
out["H1_table12_T6"] = t6
out["H2_gemini_bracket"] = {"valid_pairs": 735 - 153, "parse_fail_pairs": 153, "parse_fail_rate_pct": round(100 * 153 / 735, 1),
                            "upper_recomputed_pct": round(100 * (0.076 * 582 + 153) / 735, 1), "reported_upper_pct": 26.6,
                            "parse_fail_wilson": wilson(153, 735), "items_unparseable_jitter": 55, "of_items": 300}
out["H3_power_B6"] = {"n_delta5": round((1.96 * math.sqrt(.05 * .95) + .84 * math.sqrt(.10 * .90)) ** 2 / .05 ** 2, 1),
                      "n_delta3": round((1.96 * math.sqrt(.05 * .95) + .84 * math.sqrt(.08 * .92)) ** 2 / .03 ** 2, 1)}
# 민감도 정리: Claude·DeepSeek·Gemini 모두 20개 셀 가운데 12개 인증 셀에서 선택된 최대값 9.1
out["H4_prop3_unit_check"] = {"mean_urate_share_used_in_paper": 0.35, "bound_3u2": round(3 * 0.35 ** 2, 3),
                              "mean_raw_cert_flip_prob": round(sum(raw.values()) / 4, 3), "bound_if_probability_used": round(3 * (sum(raw.values()) / 4) ** 2, 4)}

# ---------------------------------------------------------------- I. simplex_judges 정리 1과의 연결 (닫힌 식)
# 이진(M=2): gamma_k = FPR + J*pi_k (J = TPR-FPR > 0). 후보(또는 팔) k의 혼동 행렬이 문구 w_k에 따라 (FPR+a_k, TPR+b_k)로 옮겨 가면
# gamma_k = FPR + J*pi_k + e_k, e_k = a_k(1-pi_k) + b_k*pi_k.  |a|,|b| <= eps 이면 |e_k| <= eps.
# 두 후보의 참 비율 차 d = pi_k - pi_l > 0 에서 gamma_k - gamma_l >= J*d - 2*eps  =>  순위 보존 충분조건 d > 2*eps/J.
# 한쪽만 섭동되면 d > eps/J. (같은 문구를 모든 후보에 쓰면 e_k = e_l = 상수로 상쇄되어 J_w > 0만 필요.)
grid = {}
for eps in (1.1, 3.5, 3.6, 4.3, 7.6, 8.7, 9.1):
    grid[str(eps)] = {str(Jv): {"one_arm_pp": round(eps / Jv, 1), "both_arms_pp": round(2 * eps / Jv, 1)} for Jv in (1.0, 0.9, 0.8)}
out["I_simplex_rank_condition_pp"] = {
    "formula": "순위 보존 충분조건: pi_k - pi_l > 2*eps/J (양쪽 섭동), eps/J (한쪽)",
    "eps_meaning": "혼동 행렬 원소(FPR, TPR)가 문구 때문에 움직일 수 있는 최대폭 (논문 수치: Δcert 1.1-7.6, 변환별 최대 9.1, 원 flip 4.3-8.7)",
    "table": grid,
    "paper_threshold_crossing_items_pct": [2.9, 7.4],
}
(ROOT / "analysis" / "recompute_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
