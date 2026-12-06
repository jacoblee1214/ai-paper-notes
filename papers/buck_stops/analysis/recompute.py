"""DoCtOR(arXiv:2608.28264) 표·그림 재계산. 표준 라이브러리만 씁니다.

입력: 논문 표 1(옮겨 적음)과 그림 3, 4, 6, 7에서 눈으로 읽은 값(읽기 오차 약 +-1).
출력: recompute_results.json
"""
import json, math, itertools, os

def binom_cdf(k, n, p=0.5):
    return sum(math.comb(n, i) * p**i * (1-p)**(n-i) for i in range(0, k+1))

def mcnemar_exact(b, c):
    d = b + c
    if d == 0:
        return 1.0
    return min(1.0, 2 * binom_cdf(min(b, c), d))

def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z*z/n
    c = (p + z*z/(2*n)) / den
    h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return (c-h, c+h)

def paired_range(a, b, n):
    """A가 맞힌 수 a, B가 맞힌 수 b, 같은 n개 항목. 겹침 o가 가질 수 있는 모든 값에서
    정확 McNemar p의 (최소, 최대)와 불일치 쌍 수 범위."""
    lo_o, hi_o = max(0, a + b - n), min(a, b)
    ps = []
    for o in range(lo_o, hi_o + 1):
        ps.append(mcnemar_exact(a - o, b - o))
    return min(ps), max(ps), (abs(a - b), (a - lo_o) + (b - lo_o))

def fisher_two_sided(a, n1, b, n2):
    """비짝 Fisher 정확 검정(양측), 초기하 분포."""
    K = a + b
    N = n1 + n2
    def pmf(x):
        return math.comb(n1, x) * math.comb(n2, K - x) / math.comb(N, K)
    obs = pmf(a)
    lo, hi = max(0, K - n2), min(n1, K)
    return min(1.0, sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= obs + 1e-12))

def binom_upper(k, n, p):
    return 1 - binom_cdf(k - 1, n, p) if k > 0 else 1.0

R = {}

# ---------------- 1. 표 1 산술 ----------------
cols = ["HotPotQA", "ChartQAPro", "Mind2Web", "WW-AlgGen", "WW-HandCr"]
T1 = {
 "Random":      {"agent": [.37,.29,.54,.28,.20], "step": [.06,.09,.02,.18,.04]},
 "All-at-Once": {"agent": [.54,.55,.19,.49,.51], "step": [.28,.45,.23,.10,.05]},
 "Step-by-Step":{"agent": [.45,.42,.51,.28,.42], "step": [.20,.42,.12,.17,.11]},
 "Binary":      {"agent": [.37,.38,.74,.32,.38], "step": [.18,.24,.02,.12,.09]},
 "ProFA":       {"agent": [.85,.82,.79,.53,.55], "step": [.53,.78,.42,.38,.20]},
}
t1 = {}
for lvl in ("agent", "step"):
    best, vs_aao, vs_best_llm = [], [], []
    for j, c in enumerate(cols):
        base = {m: T1[m][lvl][j] for m in T1 if m != "ProFA"}
        bm = max(base, key=base.get)
        best.append((c, bm, base[bm], round(T1["ProFA"][lvl][j] - base[bm], 2)))
        vs_aao.append(round(T1["ProFA"][lvl][j] - base["All-at-Once"], 2))
        llm = {m: v for m, v in base.items() if m != "Random"}
        bl = max(llm, key=llm.get)
        vs_best_llm.append((c, bl, round(T1["ProFA"][lvl][j] - llm[bl], 2)))
    t1[lvl] = {"vs_best_baseline(random 포함)": best, "vs_all_at_once": vs_aao, "vs_best_LLM_baseline": vs_best_llm}
# 초록·서론: agent 4-35, step 9-28
t1["intro_claim"] = {"agent": "4%-35%", "step": "9%-28%"}
t1["all_pairwise_diffs_agent"] = sorted({round(T1["ProFA"]["agent"][j] - T1[m]["agent"][j], 2)
                                        for m in T1 if m != "ProFA" for j in range(5)})
t1["all_pairwise_diffs_step"] = sorted({round(T1["ProFA"]["step"][j] - T1[m]["step"][j], 2)
                                       for m in T1 if m != "ProFA" for j in range(5)})
R["table1_arithmetic"] = t1

# ---------------- 2. 표 1 표본 오차 ----------------
# 시험 분할 7:1.5:1.5, 실패 로그 667/379/711 -> 시험 약 100/57/107 (논문은 개수를 적지 않음). 보유 Who&When: 126 + 58.
n_est = {"HotPotQA": 100, "ChartQAPro": 57, "Mind2Web": 107, "WW-AlgGen": 126, "WW-HandCr": 58}
t2 = {}
for lvl in ("agent", "step"):
    for j, c in enumerate(cols):
        n = n_est[c]
        k = round(T1["ProFA"][lvl][j] * n)
        w = wilson(k, n)
        base = {m: round(T1[m][lvl][j] * n) for m in T1 if m != "ProFA"}
        bm = max(base, key=base.get)
        kb = base[bm]
        pmin, pmax, dr = paired_range(k, kb, n)
        t2[f"{lvl}/{c}"] = {"n_assumed": n, "ProFA_k": k, "wilson95": [round(w[0], 3), round(w[1], 3)],
                            "best_baseline": bm, "best_k": kb,
                            "fisher_unpaired_p": round(fisher_two_sided(k, n, kb, n), 4),
                            "mcnemar_p_range(best_case,worst_case)": [round(pmin, 5), round(pmax, 4)],
                            "discordant_range": dr}
R["table1_uncertainty"] = t2

# ---------------- 3. Who&When 보유 데이터의 상수 규칙과 비교 (who_and_when/analysis/03 §4) ----------------
const = {
 "WW-HandCr agent: ProFA 32/58 vs 마지막 발화자 35/58": (32, 35, 58),
 "WW-HandCr agent: ProFA 32/58 vs 항상 WebSurfer 33/58": (32, 33, 58),
 "WW-AlgGen agent: ProFA 67/126 vs 첫 발화자 62/126": (67, 62, 126),
 "WW-HandCr step: ProFA 12/58 vs 항상 마지막 단계 7/58": (12, 7, 58),
 "WW-AlgGen step: ProFA 48/126 vs 항상 첫 단계 20/126": (48, 20, 126),
}
t3 = {}
for name, (a, b, n) in const.items():
    pmin, pmax, dr = paired_range(a, b, n)
    t3[name] = {"mcnemar_p_range(best,worst)": [round(pmin, 5), round(pmax, 4)], "discordant_range": dr,
                "fisher_unpaired_p": round(fisher_two_sided(a, n, b, n), 4)}
R["constant_baselines_on_WhoWhen"] = t3

# ---------------- 4. 그림에서 읽은 성공률 (trial 0..4, 100과제) ----------------
fig3 = {
 "HotPotQA": {"DoCtOR": [42,55,59,61,64], "COPPER": [42,52,55,62,62], "Retroformer": [42,52,56,60,62],
              "Reflexion-GPT4o": [42,51,54,56,60], "Reflexion-GPT3.5": [42,47,51,52,53], "Reflexion-Llama": [42,48,50,53,54]},
 "ChartQAPro": {"DoCtOR": [19,33,39,41,45], "COPPER": [19,34,37,40,43], "Retroformer": [19,32,36,42,42],
              "Reflexion-GPT4o": [19,36,40,40,41], "Reflexion-GPT3.5": [19,27,None,31,36], "Reflexion-Llama": [19,25,31,33,36]},
 "Mind2Web": {"DoCtOR": [23,39,44,47,50], "COPPER": [23,39,41,46,48], "Retroformer": [23,37,40,43,47],
              "Reflexion-GPT4o": [23,36,41,42,45], "Reflexion-GPT3.5": [23,33,35,37,38], "Reflexion-Llama": [23,29,34,35,37]},
}
fig7_t4 = {  # 그림 7 시행 4 (절제)
 "HotPotQA": {"DoCtOR": 64, "w/o Correct": 63, "w/o Diagnose&Correct": 61, "w/o PPO": 61},
 "ChartQAPro": {"DoCtOR": 45, "w/o Correct": 43, "w/o Diagnose&Correct": 42, "w/o PPO": 43},
 "Mind2Web": {"DoCtOR": 50, "w/o Correct": 48, "w/o Diagnose&Correct": 46, "w/o PPO": 47},
}
fig6_t4 = {  # 그림 6 시행 4 (궤적 범위)
 "HotPotQA": {"ALL": 64, "AFTER": 60, "BEFORE": 57, "ONLY": 55},
 "ChartQAPro": {"ALL": 45, "AFTER": 40, "BEFORE": 37, "ONLY": 37},
 "Mind2Web": {"ALL": 50, "AFTER": 46, "BEFORE": 42, "ONLY": 39},
}
fig4_t4 = {  # 그림 4 시행 4 (Reflexion +- 진단·교정)
 "HotPotQA": {"Reflexion-DC(4o)": 61, "Reflexion(4o)": 60, "Reflexion-DC(3.5)": 55, "Reflexion(3.5)": 53},
 "ChartQAPro": {"Reflexion-DC(4o)": 43, "Reflexion(4o)": 41, "Reflexion-DC(3.5)": 40, "Reflexion(3.5)": 36},
 "Mind2Web": {"Reflexion-DC(4o)": 47, "Reflexion(4o)": 45, "Reflexion-DC(3.5)": 42, "Reflexion(3.5)": 38},
}
N = 100

def cmp_row(a, b, n=N):
    pmin, pmax, dr = paired_range(a, b, n)
    return {"A": a, "B": b, "net": a - b, "mcnemar_p_best_overlap": round(pmin, 4),
            "mcnemar_p_worst_overlap": round(pmax, 4), "discordant_range": dr}

# 4a. 시행 4에서 DoCtOR 대 기준선
t4a = {}
for ds, curves in fig3.items():
    t4a[ds] = {m: cmp_row(curves["DoCtOR"][4], v[4]) for m, v in curves.items() if m != "DoCtOR"}
R["fig3_trial4_DoCtOR_vs_baselines"] = t4a
# 4b. 풀링(3 데이터셋 x 100과제 = 300) 대 가장 강한 기준선 둘
pool = {}
for m in ("COPPER", "Retroformer", "Reflexion-GPT4o"):
    a = sum(fig3[d]["DoCtOR"][4] for d in fig3); b = sum(fig3[d][m][4] for d in fig3)
    pool[m] = cmp_row(a, b, 300)
R["fig3_trial4_pooled_300_vs"] = pool
# 4c. 초기 대비 이득(전 방법)
gain = {d: {m: v[4] - v[0] for m, v in c.items()} for d, c in fig3.items()}
R["fig3_gain_over_initial_pp"] = gain
# 4d. 절제와 범위, 그림 4
def block(fig, ref_key):
    out = {}
    for ds, arms in fig.items():
        ref = arms[ref_key]
        out[ds] = {k: cmp_row(ref, v) for k, v in arms.items() if k != ref_key}
    return out
R["fig7_ablation_trial4_vs_full"] = block(fig7_t4, "DoCtOR")
R["fig6_scope_trial4_vs_ALL"] = block(fig6_t4, "ALL")
t4d = {}
for ds, arms in fig4_t4.items():
    t4d[ds] = {"4o: DC vs plain": cmp_row(arms["Reflexion-DC(4o)"], arms["Reflexion(4o)"]),
               "3.5: DC vs plain": cmp_row(arms["Reflexion-DC(3.5)"], arms["Reflexion(3.5)"])}
R["fig4_DC_vs_plain_trial4"] = t4d
# 풀링
def pooled(figd, ka, kb):
    a = sum(figd[d][ka] for d in figd); b = sum(figd[d][kb] for d in figd)
    return cmp_row(a, b, 300)
R["pooled_300"] = {
 "ablation: full vs w/o Diagnose&Correct": pooled(fig7_t4, "DoCtOR", "w/o Diagnose&Correct"),
 "ablation: full vs w/o Correct": pooled(fig7_t4, "DoCtOR", "w/o Correct"),
 "ablation: full vs w/o PPO": pooled(fig7_t4, "DoCtOR", "w/o PPO"),
 "ablation: w/o Diagnose&Correct vs Retroformer": cmp_row(sum(fig7_t4[d]["w/o Diagnose&Correct"] for d in fig7_t4),
                                                       sum(fig3[d]["Retroformer"][4] for d in fig3), 300),
 "scope: ALL vs AFTER": pooled(fig6_t4, "ALL", "AFTER"),
 "fig4 GPT-4o: DC vs plain": cmp_row(sum(fig4_t4[d]["Reflexion-DC(4o)"] for d in fig4_t4), sum(fig4_t4[d]["Reflexion(4o)"] for d in fig4_t4), 300),
 "fig4 GPT-3.5: DC vs plain": cmp_row(sum(fig4_t4[d]["Reflexion-DC(3.5)"] for d in fig4_t4), sum(fig4_t4[d]["Reflexion(3.5)"] for d in fig4_t4), 300),
}
# 4e. 검출력: n=100 짝 비교에서 정확 McNemar가 5% 유의가 되려면 최소 순차이
need = None
for k in range(1, 30):
    if mcnemar_exact(k, 0) < 0.05:
        need = k; break
R["min_net_difference_for_p<0.05_n100_best_case"] = need
# 4f. Mind2Web 초기값 불일치 (그림에서 읽음)
R["mind2web_trial0_readings"] = {"fig3": 23, "fig6": 23, "fig7": 27, "fig11": 23,
                                 "note": "그림 7 Mind2Web의 시행 0이 다른 그림과 다름(눈금 읽기, 약 +-1)"}
# 4g. 최종 점수에서 '초기에서 시행 4까지 이득' 대비 DoCtOR의 추가분
R["extra_over_best_baseline_pp"] = {d: fig3[d]["DoCtOR"][4] - max(fig3[d][m][4] for m in fig3[d] if m != "DoCtOR") for d in fig3}
# Wilson for the headline rates at n=100
R["wilson_headline"] = {"HotPotQA 64/100": wilson(64, 100), "ChartQAPro 45/100": wilson(45, 100), "Mind2Web 50/100": wilson(50, 100)}

# 4h. 비짝 Fisher (n=100씩) : 시행 4 DoCtOR 대 기준선, 초기 대비
R["fisher_unpaired_trial4"] = {f"{d} vs {m}": round(fisher_two_sided(fig3[d]["DoCtOR"][4], 100, fig3[d][m][4], 100), 4)
                               for d in fig3 for m in ("COPPER", "Retroformer", "Reflexion-GPT4o")}
# 4i. 진단·교정이 DoCtOR와 Llama 프롬프트 Reflexion 사이 격차에서 차지하는 몫 (시행 4, 세 데이터셋 합)
gap_llama = sum(fig3[d]["DoCtOR"][4] - fig3[d]["Reflexion-Llama"][4] for d in fig3)
gap_dc = sum(fig7_t4[d]["DoCtOR"] - fig7_t4[d]["w/o Diagnose&Correct"] for d in fig7_t4)
R["gap_decomposition"] = {"DoCtOR_minus_Reflexion_Llama_pp_sum": gap_llama, "DoCtOR_minus_woDC_pp_sum": gap_dc,
                          "share": round(gap_dc / gap_llama, 2),
                          "woDC_minus_Retroformer_pp": [fig7_t4[d]["w/o Diagnose&Correct"] - fig3[d]["Retroformer"][4] for d in fig3]}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recompute_results.json")
json.dump(R, open(out, "w"), ensure_ascii=False, indent=1)
print("wrote", out)
