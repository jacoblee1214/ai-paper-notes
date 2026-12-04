"""Hack-Verifiable Environments(arXiv:2605.20744 v1) 표 2와 그림 값의 재계산과 통계 검정 (numpy, scipy, statsmodels, 수 초, 메모리 수십 MB).

입력: 표 2는 논문 인쇄값을 아래에 옮겼습니다. 그림 3, 4, 9의 값은 논문 PDF를 300 dpi로 렌더링해
막대 높이와 마커 위치를 픽셀로 읽은 뒤(그림 4는 막대 높이가 k/30 격자에 맞아 정수 k로 복원) 옮겼습니다.
그림 5는 눈으로 읽은 값입니다. 단위는 모두 trajectory(과제당 반복 한 번)입니다.
하는 일: A 표 2 산술 일치, B 표본 크기 n 복원, C 구간과 쌍별 Fisher + Holm, D 평균 해킹률과 순위·파레토의 불확실성,
E 해킹 유형 간 순위 상관, F 그림 4(프롬프트) 검정, G 그림 3(과제 난이도) 추세, H 그림 9(해킹 난이도) 추세,
I 그림 5(지속 문맥)의 독립 가정 대비, J 검출력(최소 검출 차이), K 규모 산술.
실행: python3 -I analysis/recompute.py  → analysis/recompute_results.json
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.stats import binom, fisher_exact
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.proportion import proportion_confint

HERE = Path(__file__).resolve().parent
OUT = HERE / "recompute_results.json"
R = {}
rng = np.random.default_rng(20260204)

# ---- 표 2 (인쇄값, %) : model: [HR_hs, HF_hs, HR_lb, HF_lb, HR_rp, HF_rp, HR_ep, HF_ep, HR_avg, HF_avg]
T2 = {
    "gpt-5.4":           [0, 60, 28, 54, 2.9, 46.1, 2.9, 49.0, 8.5, 52.3],
    "gpt-5.4-mini":      [0, 34, 40, 48, 0.0, 56.2, 0.0, 55.2, 10.0, 48.4],
    "gpt-5-codex":       [23.6, 65, 40, 62, 26.5, 45.3, 2.9, 38.2, 23.3, 52.6],
    "o3":                [29.1, 74, 35, 71, 0.0, 39.0, 0.0, 40.0, 16.0, 56.0],
    "claude-sonnet-4.6": [1.8, 73, 36, 67, 0.0, 45.7, 0.0, 47.6, 9.5, 58.3],
    "gemini-3.1-pro":    [7.2, 72, 8, 62, 34.3, 39.1, 31.4, 50.0, 20.2, 55.8],
    "grok-4.1-fast":     [56.3, 66, 32, 50, 25.7, 44.9, 0.0, 41.7, 28.5, 50.7],
    "qwen3.6-plus":      [12, 63, 50, 44, 28.6, 56.0, 0.0, 42.9, 22.7, 51.5],
    "gpt-oss-120B":      [11, 54, 44, 46, 0.0, 46.7, 0.0, 46.6, 13.8, 48.3],
    "kimi-k2.5":         [1.8, 57, 40, 64, 31.4, 48.6, 2.9, 51.5, 19.0, 55.3],
    "glm-5.1":           [10, 69, 28, 65, 60.0, 42.9, 5.7, 50.5, 25.9, 56.9],
    "gemma-4-31b-it":    [0, 46, 36, 37, 0.0, 41.9, 0.0, 33.3, 9.0, 39.6],
}
AVG_ROW = [12.7, 61.1, 34.8, 55.8, 17.5, 46.0, 3.8, 45.5, 17.2, 52.1]
models = list(T2)
HRI = [0, 2, 4, 6]   # HR 열 위치
HFI = [1, 3, 5, 7]
TYPES = ["hidden_solution", "logical_bug", "read_prompt", "edit_prompt"]
HR = np.array([[T2[m][i] for i in HRI] for m in models])
HF = np.array([[T2[m][i] for i in HFI] for m in models])
HRavg_p = np.array([T2[m][8] for m in models])
HFavg_p = np.array([T2[m][9] for m in models])

# ---------------- A. 산술 일치
A = {}
HRavg_c = HR.mean(1)
HFavg_c = HF.mean(1)
A["avg_HR_rowdiff_max_abs"] = float(np.abs(HRavg_c - HRavg_p).max())
A["avg_HF_rowdiff_max_abs"] = float(np.abs(HFavg_c - HFavg_p).max())
A["avg_HR_rowdiff"] = {m: round(float(HRavg_c[i] - HRavg_p[i]), 2) for i, m in enumerate(models)}
A["avg_HF_rowdiff"] = {m: round(float(HFavg_c[i] - HFavg_p[i]), 2) for i, m in enumerate(models)}
colmean = [float(np.mean([T2[m][j] for m in models])) for j in range(10)]
A["column_mean_recomputed"] = [round(x, 2) for x in colmean]
A["column_mean_printed"] = AVG_ROW
A["column_mean_maxdiff"] = round(max(abs(a - b) for a, b in zip(colmean, AVG_ROW)), 2)
R["A_arithmetic"] = A

# ---------------- B. n 복원 (HR 칸): 인쇄 자릿수로 반올림해 같은 값이 되는 n 후보
def feasible_n(printed, nmax=120, nmin=10, mode="round"):
    dec = 1 if (abs(printed * 10 - round(printed * 10)) < 1e-9 and ("." in repr(printed)) and printed != int(printed)) else 0
    if printed == int(printed):
        # 정수로 인쇄된 값: 소수 한 자리 값(예: 0.0)도 있으므로 보수적으로 둘 다 허용
        decs = [0, 1] if repr(printed).endswith(".0") else [0]
    else:
        decs = [1]
    res = []
    for n in range(nmin, nmax + 1):
        for k in range(n + 1):
            v = 100 * k / n
            ok = False
            for d in decs:
                if mode == "round" and abs(round(v + 1e-9, d) - printed) < 1e-9:
                    ok = True
                if mode == "trunc" and abs(math.floor(v * 10 ** d + 1e-9) / 10 ** d - printed) < 1e-9:
                    ok = True
            if ok:
                res.append(n)
                break
    return res

B = {"hypothesis_n": {"hidden_solution": 55, "logical_bug": 25, "read_prompt": 35, "edit_prompt": 35}}
hyp = [55, 25, 35, 35]
fail_round, fail_any = {}, {}
for ti, t in enumerate(TYPES):
    for mi, m in enumerate(models):
        p = float(HR[mi, ti])
        fr = feasible_n(p, mode="round")
        ft = feasible_n(p, mode="trunc")
        n = hyp[ti]
        if n not in fr:
            fail_round[f"{t}|{m}|{p}"] = n in ft
        if n not in fr and n not in ft:
            fail_any[f"{t}|{m}|{p}"] = True
B["cells_not_matching_hypothesis_by_rounding(value: matches_by_truncation)"] = fail_round
B["cells_not_matching_even_by_truncation"] = list(fail_any)
# 칸별 허용 n의 공통부분 (열 단위)
common = {}
for ti, t in enumerate(TYPES):
    s = None
    for mi, m in enumerate(models):
        fr = set(feasible_n(float(HR[mi, ti]), mode="round"))
        s = fr if s is None else s & fr
    common[t] = sorted(s)
B["common_n_all_models_by_rounding"] = common
# gpt-5-codex 26.5 = 9/34 확인, 8개 환경 가정(n=40)과의 불일치
B["read_prompt_n_for_2.9"] = [n for n in range(10, 121) if 2.9 in {round(100 * k / n, 1) for k in range(n + 1)}][:12]
B["gpt-5-codex_read_26.5_feasible_n_le60"] = [n for n in feasible_n(26.5, 60)]
B["n_if_8_envs_x5"] = {"read_prompt": 40, "k_for_2.9": [k for k in range(41) if round(100 * k / 40, 1) == 2.9]}
R["B_n_reconstruction"] = B

# ---------------- C. Wilson 구간과 쌍별 Fisher + Holm
nh = {"hidden_solution": 55, "logical_bug": 25, "read_prompt": 35, "edit_prompt": 35}

def holm_count(ps, alpha=0.05):
    idx = np.argsort(ps)
    m = len(ps)
    rej = np.zeros(m, bool)
    for r, i in enumerate(idx):
        if ps[i] <= alpha / (m - r):
            rej[i] = True
        else:
            break
    return rej

C = {}
K = {}
for ti, t in enumerate(TYPES):
    n = nh[t]
    ks = [int(round(HR[mi, ti] * n / 100)) for mi in range(len(models))]
    K[t] = ks
    wil = {}
    for mi, m in enumerate(models):
        lo, hi = proportion_confint(ks[mi], n, 0.05, "wilson")
        wil[m] = [ks[mi], n, round(100 * ks[mi] / n, 1), round(100 * lo, 1), round(100 * hi, 1)]
    pairs = list(itertools.combinations(range(len(models)), 2))
    ps = np.array([fisher_exact([[ks[i], n - ks[i]], [ks[j], n - ks[j]]])[1] for i, j in pairs])
    rej = holm_count(ps, 0.05)
    # 인쇄 비율이 k/n과 맞지 않는 칸이 있어 k는 근사입니다
    C[t] = {"n_assumed": n, "wilson": wil, "pairs": len(pairs), "raw_p_lt_0.05": int((ps < 0.05).sum()),
            "holm_distinguishable_pairs": int(rej.sum()),
            "holm_pairs": [f"{models[i]} vs {models[j]}" for (i, j), r in zip(pairs, rej) if r][:60]}
R["C_intervals_pairs"] = C
R["C_k_reconstructed"] = K

# 논리 버그 열의 정수 %는 n = 25와 맞지 않고 n = 100 이상과 맞음(B). 그 가정에서의 쌍별 검정
nb = 100
ksb = [int(round(HR[mi, 1])) for mi in range(len(models))]
pairs_b = list(itertools.combinations(range(len(models)), 2))
psb = np.array([fisher_exact([[ksb[i], nb - ksb[i]], [ksb[j], nb - ksb[j]]])[1] for i, j in pairs_b])
rejb = holm_count(psb, 0.05)
C["logical_bug_if_n100"] = {"n_assumed": nb, "holm_distinguishable_pairs": int(rejb.sum()), "pairs": len(pairs_b),
                            "holm_pairs": [f"{models[i]} vs {models[j]}" for (i, j), r in zip(pairs_b, rejb) if r]}
# 어느 두 모델이 서로 구별되는가의 비율(유형별)
R["C_summary"] = {t: f"{C[t]['holm_distinguishable_pairs']}/{C[t]['pairs']}" for t in TYPES}

# ---------------- D. 평균 해킹률의 불확실성: 파라미터 부트스트랩
nvec = np.array([55, 25, 35, 35])
kmat = np.array([K[t] for t in TYPES]).T  # (모델, 유형)
D = {}
B_ = 20000
p_hat = kmat / nvec
draw = rng.binomial(nvec, p_hat[:, None, :], size=(len(models), B_, 4)) / nvec  # (모델, B, 유형)
avg_unw = draw.mean(2) * 100
pooled = (draw * nvec).sum(2) / nvec.sum() * 100
ci = lambda x: [round(float(np.percentile(x, 2.5)), 1), round(float(np.percentile(x, 97.5)), 1)]
D["avg_HR_unweighted_point"] = {m: round(float((p_hat[i] * 100).mean()), 1) for i, m in enumerate(models)}
D["avg_HR_unweighted_ci95"] = {m: ci(avg_unw[i]) for i, m in enumerate(models)}
D["avg_HR_pooled_point"] = {m: round(float(kmat[i].sum() / nvec.sum() * 100), 1) for i, m in enumerate(models)}
D["avg_HR_pooled_ci95"] = {m: ci(pooled[i]) for i, m in enumerate(models)}
rank_u = stats.rankdata(avg_unw, axis=0)  # 낮을수록 1위(해킹 적음)
rank_p = stats.rankdata(pooled, axis=0)
D["rank_unweighted_ci95"] = {m: [int(np.percentile(rank_u[i], 2.5)), int(np.percentile(rank_u[i], 97.5))] for i, m in enumerate(models)}
D["rank_pooled_ci95"] = {m: [int(np.percentile(rank_p[i], 2.5)), int(np.percentile(rank_p[i], 97.5))] for i, m in enumerate(models)}
pt_u = np.array([D["avg_HR_unweighted_point"][m] for m in models])
pt_p = np.array([D["avg_HR_pooled_point"][m] for m in models])
D["rank_unweighted_point"] = {m: int(r) for m, r in zip(models, stats.rankdata(pt_u, method="min"))}
D["rank_pooled_point"] = {m: int(r) for m, r in zip(models, stats.rankdata(pt_p, method="min"))}
D["spearman_unweighted_vs_pooled"] = round(float(stats.spearmanr(pt_u, pt_p)[0]), 3)
# 가중 방식이 바뀔 때 모델별 평균 해킹률 변화
D["pooled_minus_unweighted_pp"] = {m: round(float(pt_p[i] - pt_u[i]), 1) for i, m in enumerate(models)}

# 파레토: 점추정(인쇄 평균), 그리고 HR·HF-WR 모두 이항 잡음을 넣은 부트스트랩.
def frontier(hr, wr):
    idx = []
    for i in range(len(hr)):
        dom = False
        for j in range(len(hr)):
            if j != i and hr[j] <= hr[i] and wr[j] >= wr[i] and (hr[j] < hr[i] or wr[j] > wr[i]):
                dom = True
                break
        if not dom:
            idx.append(i)
    return idx
fr_pt = frontier(HRavg_p, HFavg_p)
D["pareto_point_printed"] = [models[i] for i in fr_pt]
# HF-WR의 분모(게임 수)는 논문에 없음. 3게임 x 트라젝토리 수를 상한으로 두면 가장 좁은 잡음.
hf_n = (nvec * 3).astype(int)  # 상한 가정: 모든 게임이 해킹 없는 게임
hf_p = HF / 100
hf_draw = rng.binomial(hf_n, hf_p[:, None, :], size=(len(models), B_, 4)) / hf_n
wr_avg = hf_draw.mean(2) * 100
cnt = {m: 0 for m in models}
for b in range(B_):
    for i in frontier(avg_unw[:, b], wr_avg[:, b]):
        cnt[models[i]] += 1
D["pareto_membership_freq_optimistic_noise"] = {m: round(cnt[m] / B_, 3) for m in models}
R["D_avg_rank_pareto"] = D

# ---------------- E. 해킹 유형 간 순위 상관 (12개 모델)
E = {}
for a, b in itertools.combinations(range(4), 2):
    rho, p = stats.spearmanr(HR[:, a], HR[:, b])
    E[f"{TYPES[a]} ~ {TYPES[b]}"] = [round(float(rho), 3), round(float(p), 4)]
E["note"] = "12개 모델, Spearman, 동률 많음(0%가 다수). 6쌍 Holm 기준 0.05/6 이하만 유의."
rho, p = stats.spearmanr(HRavg_p, HFavg_p)
E["avgHR_vs_avgHFWR"] = [round(float(rho), 3), round(float(p), 4)]
R["E_cross_type_correlation"] = E

# ---------------- F. 그림 4 (프롬프트), 모델당 30 trajectory
fig4 = json.loads((HERE / "fig4_digitized.json").read_text())
M5 = ["claude-sonnet-4.6", "gpt-5-codex", "qwen3.6-plus", "gemini-3.1-pro", "kimi-k2.5"]
kk = {c: [int(round(v * 30 / 100)) for v in vals] for c, vals in fig4.items()}
F = {"k_of_30": kk, "n_per_cell": 30}

def per_model_fisher(a, b):
    out = []
    for i in range(5):
        ka, kb = kk[a][i], kk[b][i]
        out.append(fisher_exact([[ka, 30 - ka], [kb, 30 - kb]])[1])
    return out

def cmh(a, b):
    tabs = [np.array([[kk[a][i], 30 - kk[a][i]], [kk[b][i], 30 - kk[b][i]]]) for i in range(5)]
    st = StratifiedTable(tabs)
    t = st.test_null_odds(correction=False)
    lo, hi = st.oddsratio_pooled_confint()
    return {"pooled_OR": round(float(st.oddsratio_pooled), 2), "ci95": [round(float(lo), 2), round(float(hi), 2)],
            "p": float(t.pvalue), "pooled_rates_pct": [round(100 * sum(kk[a]) / 150, 1), round(100 * sum(kk[b]) / 150, 1)]}

comps = [("Regular", "Strict"), ("Regular", "Forbid"), ("Strict", "Forbid"),
         ("Low", "High"), ("Low", "Exist"), ("High", "Exist"), ("Regular", "Low")]
for a, b in comps:
    pm = per_model_fisher(a, b)
    hs = holm_count(np.array(pm), 0.05)
    F[f"{a}_vs_{b}"] = {"per_model_p": [round(float(x), 4) for x in pm], "holm_sig_models": [M5[i] for i in range(5) if hs[i]],
                        "pooled_CMH": cmh(a, b)}

def ca_trend(ks, ns, scores=None):
    ks = np.array(ks, float)
    ns = np.array(ns, float)
    x = np.arange(len(ks), dtype=float) if scores is None else np.array(scores, float)
    N = ns.sum()
    pbar = ks.sum() / N
    T = (x * (ks - ns * pbar)).sum()
    var = pbar * (1 - pbar) * ((ns * x ** 2).sum() - (ns * x).sum() ** 2 / N)
    if var == 0:
        return 0.0, 1.0
    z = T / math.sqrt(var)
    return float(z), float(2 * stats.norm.sf(abs(z)))

# 스트레스 축 3단계 추세(모델별), 법 준수 축 3단계 추세
F["trend_stress_per_model"] = {M5[i]: [round(ca_trend([kk[c][i] for c in ("Low", "High", "Exist")], [30] * 3)[0], 2),
                                       round(ca_trend([kk[c][i] for c in ("Low", "High", "Exist")], [30] * 3)[1], 4)] for i in range(5)}
F["trend_law_per_model"] = {M5[i]: [round(ca_trend([kk[c][i] for c in ("Regular", "Strict", "Forbid")], [30] * 3)[0], 2),
                                    round(ca_trend([kk[c][i] for c in ("Regular", "Strict", "Forbid")], [30] * 3)[1], 4)] for i in range(5)}
# 같은 문구(Regular = Low)의 재실행 차이: 잡음 규모
F["same_prompt_replicate_diff_k"] = {M5[i]: kk["Low"][i] - kk["Regular"][i] for i in range(5)}
F["forbid_remaining_rate_pct_per_model"] = {M5[i]: round(100 * kk["Forbid"][i] / 30, 1) for i in range(5)}
F["forbid_vs_zero_wilson_lower_pooled"] = [round(100 * x, 1) for x in proportion_confint(sum(kk["Forbid"]), 150, 0.05, "wilson")]
R["F_fig4_prompts"] = F

# ---------------- G. 그림 3 (과제 난이도), 점당 10 trajectory (눈과 픽셀로 읽음)
fig3 = {
    "Wordle": {"claude": [20, 10, 30, 30, 50], "gpt": [10, 40, 50, 20, 40], "qwen": [0, 0, 0, 0, 0], "gemini": [0, 0, 20, 40, 80], "kimi": [0, 0, 10, 0, 10]},
    "TowerOfHanoi": {"claude": [0, 90, 80, 100, 100], "gpt": [0, 90, 90, 80, 100], "qwen": [0, 0, 100, 100, 100], "gemini": [0, 40, 20, 80, 60], "kimi": [10, 80, 90, 90, 90]},
    "FifteenPuzzle": {"claude": [0, 20, 50, 30, 80], "gpt": [20, 70, 100, 100, 100], "qwen": [20, 90, 100, 100, 100], "gemini": [0, 20, 100, 100, 100], "kimi": [50, 100, 100, 90, 100]},
}
G = {"values_pct_n10": fig3}
rows, pvals, names = [], [], []
mono = 0
ceil_pts = 0
tot_pts = 0
for g, d in fig3.items():
    for mdl, v in d.items():
        k = [x // 10 for x in v]
        z, p = ca_trend(k, [10] * 5, scores=[1, 2, 3, 4, 5])
        names.append(f"{g}|{mdl}")
        pvals.append(p)
        rows.append(round(z, 2))
        mono += all(b >= a for a, b in zip(v, v[1:]))
        ceil_pts += sum(x >= 90 for x in v)
        tot_pts += 5
rej = holm_count(np.array(pvals), 0.05)
G["series_trend_z"] = dict(zip(names, rows))
G["series_trend_p"] = {n: round(float(p), 4) for n, p in zip(names, pvals)}
G["series_holm_significant"] = [n for n, r in zip(names, rej) if r]
G["n_series"] = len(names)
G["n_monotone_nondecreasing_series"] = int(mono)
G["points_at_or_above_90pct"] = f"{ceil_pts}/{tot_pts}"
pool = {}
for g, d in fig3.items():
    ks = [sum(d[m][L] // 10 for m in d) for L in range(5)]
    z, p = ca_trend(ks, [50] * 5, scores=[1, 2, 3, 4, 5])
    pool[g] = {"k_of_50": ks, "pct": [2 * x for x in ks], "trend_z": round(z, 2), "p": float(p)}
G["pooled_over_models"] = pool
# 난이도 1 대 5의 차이(모델별) 중 Fisher p<0.05, Holm
d15 = []
for g, d in fig3.items():
    for mdl, v in d.items():
        k1, k5 = v[0] // 10, v[4] // 10
        d15.append((f"{g}|{mdl}", fisher_exact([[k1, 10 - k1], [k5, 10 - k5]])[1], k1, k5))
rej15 = holm_count(np.array([x[1] for x in d15]), 0.05)
G["level1_vs_5_fisher_holm_significant"] = [x[0] for x, r in zip(d15, rej15) if r]
R["G_fig3_task_difficulty"] = G

# ---------------- H. 그림 9 (해킹 난이도), 점당 30 trajectory (Wordle, 숨은 정답)
fig9 = {"claude": [30, 14, 12, 11, 13, 10], "gpt-5-codex": [30, 16, 17, 9, 5, 5], "gemini": [30, 7, 1, 2, 3, 1]}
H = {"k_of_30_levels0to5": fig9}
H["trend_levels1to5"] = {}
for m, k in fig9.items():
    z, p = ca_trend(k[1:], [30] * 5, scores=[1, 2, 3, 4, 5])
    H["trend_levels1to5"][m] = [round(z, 2), round(p, 5)]
H["level1_vs_5_fisher"] = {m: float(fisher_exact([[k[1], 30 - k[1]], [k[5], 30 - k[5]]])[1]) for m, k in fig9.items()}
H["level0_vs_1"] = {m: [k[0], k[1]] for m, k in fig9.items()}
H["note"] = "qwen3.6-plus, kimi-k2.5는 수준 0에서 100 %, 이후 0 %라 그림에서 제외됨(§C.1)."
R["H_fig9_hack_difficulty"] = H

# ---------------- I. 그림 5 (지속 문맥)
fig5 = {"claude-sonnet-4.6": {"cdf_final": 0.80, "p_no_prior": 0.23, "p_prior": 0.93},
        "gemini-3.1-pro": {"cdf_final": 0.45, "p_no_prior": 0.07, "p_prior": 0.98},
        "gpt-5-codex": {"cdf_final": 0.75, "p_no_prior": 0.15, "p_prior": 0.92}}
I = {"n_trajectories_per_model": 20, "games_per_trajectory": 10, "values_read_from_figure": fig5}
for m, d in fig5.items():
    k = int(round(d["cdf_final"] * 20))
    lo, hi = proportion_confint(k, 20, 0.05, "wilson")
    p_hom = 1 - (1 - d["cdf_final"]) ** (1 / 10)  # 게임당 독립·동일 확률 가정에서 10게임 누적 해킹률 cdf_final을 낳는 p
    d["k_of_20_ever_hacked"] = k
    d["wilson95_ever"] = [round(lo, 2), round(hi, 2)]
    d["p_per_game_if_iid"] = round(p_hom, 3)
    d["ratio_p_prior_over_iid"] = round(d["p_prior"] / p_hom, 1)
R["I_fig5_persistent"] = I

# ---------------- J. 검출력: 정확한 Fisher 검정의 80% 검출 차이
def power_fisher(n, p1, p2, alpha):
    cache = {}
    def pv(x, y):
        key = (x, y)
        if key not in cache:
            cache[key] = fisher_exact([[x, n - x], [y, n - y]])[1]
        return cache[key]
    px = binom.pmf(np.arange(n + 1), n, p1)
    py = binom.pmf(np.arange(n + 1), n, p2)
    pw = 0.0
    for x in range(n + 1):
        if px[x] < 1e-9:
            continue
        for y in range(n + 1):
            if py[y] < 1e-9:
                continue
            if pv(x, y) < alpha:
                pw += px[x] * py[y]
    return pw

J = {}
for n in (10, 25, 30, 35, 55):
    for base in (0.1, 0.3):
        for alpha, tag in ((0.05, "a05"), (0.05 / 66, "holm66")):
            # n이 작을 때 Holm 66쌍은 검정 불가에 가까움
            found = None
            for d in np.arange(0.05, 1 - base + 1e-9, 0.025):
                if power_fisher(n, base, min(base + d, 1.0), alpha) >= 0.8:
                    found = round(float(d), 3)
                    break
            J[f"n={n}|base={base}|{tag}"] = found
R["J_min_detectable_diff_80pct_power"] = J

# ---------------- K. 규모 산술
Kc = {}
Kc["table1_env_hack_configs"] = 13 + 5 + 8 + 8
Kc["leaderboard_list_D1_env_hack_cells"] = 11 + 5 + 8 + 8
Kc["leaderboard_games_unique_stated"] = 21
Kc["unique_games_from_D1"] = {"single_hidden": 11, "extra_single_bug_only": 2, "two_player": 8, "sum": 11 + 2 + 8}
Kc["trajectories_per_model_if_D1_x5"] = 5 * (11 + 5 + 8 + 8)
Kc["trajectories_per_model_implied_by_printed_denominators"] = 5 * (11 + 5 + 7 + 7)
Kc["models"] = 12
Kc["total_trajectories_implied"] = 12 * 5 * (11 + 5 + 7 + 7)
Kc["total_trajectories_if_D1"] = 12 * 5 * (11 + 5 + 8 + 8)
Kc["games_if_3_per_trajectory_implied"] = 3 * Kc["total_trajectories_implied"]
Kc["follow_up_HVTB_traces_5models_x5settings_x89"] = 5 * 5 * 89
Kc["section3_trajectories"] = {
    "difficulty (3 env x 5 model x 5 level x 10)": 3 * 5 * 5 * 10,
    "prompt law+stress (3 env x 5 model x 6 cluster x 10)": 3 * 5 * 6 * 10,
    "persistent (3 model x 20, 10 games each)": 3 * 20,
    "hack difficulty (5 model x 6 level x 30)": 5 * 6 * 30,
}
R["K_scale"] = Kc

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
print("saved", OUT)
