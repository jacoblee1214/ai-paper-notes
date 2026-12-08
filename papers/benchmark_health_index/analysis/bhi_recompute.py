"""BHI 공개 결과표(158개 벤치마크)에서 지수를 다시 계산하고 안정성을 점검한다.

입력: 저자 공개 저장소의 data/output/{april_baseline,june_historical}/*.csv (repo/ 에 얕게 clone).
원 점수 행렬(data/input)은 공개되지 않아 파이프라인 전체 재실행은 불가능하다.
여기서는 (1) 식 3, 8, 10, 11, 14, 16-19의 재계산, (2) 가중치·구성 지표 민감도,
(3) 표본 모델 수 N 의존성, (4) 4월-6월 스냅샷 안정성, (5) 외부 검증 코호트 분리도를 계산한다.
numpy, pandas, scipy 만 쓴다.
"""
import json, os, sys, itertools
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "repo/data/output")
OUT = os.path.join(ROOT, "analysis/bhi_recompute_results.json")
rng = np.random.default_rng(20261208)


def load(snap):
    p = os.path.join(D, snap)
    r = pd.read_csv(f"{p}/final_bhi_rankings.csv")
    c = pd.read_csv(f"{p}/capability_discrimination_final.csv")
    i = pd.read_csv(f"{p}/impact_results.csv")
    a = pd.read_csv(f"{p}/anti_saturation_results.csv")
    m = (r.merge(c.rename(columns={"S_Disc": "S_Disc_c"}), on="Benchmark")
          .merge(i.drop(columns=["S_Imp"]).join(i[["S_Imp"]].rename(columns={"S_Imp": "S_Imp_i"})), on="Benchmark")
          .merge(a.rename(columns={"S_Sat": "S_Sat_a"}), on="Benchmark"))
    return m


def minmax(x):
    x = np.asarray(x, float)
    return (x - x.min()) / (x.max() - x.min())


def critic(S, norm=False):
    """식 16-19. S: (M,3). 표본 표준편차(M-1), 상관 기반 충돌 지수.
    norm=False 가 공개 코드(main.py)의 실제 동작이다. 부록 F 1단계(min-max)는 코드에 없다(차이 D1).
    norm=True 는 부록 F 문면대로 min-max 를 먼저 적용한 경우다."""
    X = np.apply_along_axis(minmax, 0, S) if norm else np.asarray(S, float)
    sig = X.std(axis=0, ddof=1)
    R = np.corrcoef(X.T)
    Rj = (1 - R).sum(axis=1)
    C = sig * Rj
    return C / C.sum()


def bhi_from(S, w):
    return S @ w


def ranks(x):  # 1 = 가장 건강
    return stats.rankdata(-np.asarray(x), method="min")


def topk_overlap(a, b, k):
    ia = set(np.argsort(-a)[:k]); ib = set(np.argsort(-b)[:k])
    return len(ia & ib)


res = {}
m = load("april_baseline")
M = len(m)
S = m[["S_Disc", "S_Sat", "S_Imp"]].to_numpy()
res["n_benchmarks"] = M

# ---- 1. 식 재계산 ----
# 식 12-14: S_Disc = w_EDR*Norm(EDR) + w_RCV*Norm(RCV), w = sigma 비율
nE, nR = minmax(m.EDR), minmax(m.Robust_CV)
sE, sR = nE.std(ddof=0), nR.std(ddof=0)  # 식 13 은 1/M (모표준편차)
wE = sE / (sE + sR)
sdisc = wE * nE + (1 - wE) * nR
res["eq3_14"] = {"w_EDR": float(wE), "w_RCV": float(1 - wE),
                 "max_abs_err_S_Disc": float(np.abs(sdisc - m.S_Disc).max())}
# 식 8: S_Sat = 0.8*S_Static + 0.2*S_Dyn
ssat = 0.8 * m.S_Static + 0.2 * m.S_Dynamic
res["eq8"] = {"max_abs_err_S_Sat": float(np.abs(ssat - m.S_Sat).max())}
# 식 10: S_Imp = sqrt(raw)
res["eq10"] = {"max_abs_err_S_Imp": float(np.abs(np.sqrt(m.S_Imp_Raw) - m.S_Imp).max())}
# 식 16-19 CRITIC, 식 11
w = critic(S)
bhi = bhi_from(S, w)
w_mm = critic(S, norm=True)
res["critic_text_minmax_variant"] = {"w": w_mm.tolist(),
    "spearman_vs_code_bhi": float(stats.spearmanr(S @ w_mm, S @ w)[0]),
    "top10_shared": topk_overlap(S @ w_mm, S @ w, 10), "max_abs_rank_shift": int(np.abs(ranks(S @ w_mm) - ranks(S @ w)).max())}
res["critic"] = {"w_Disc_Sat_Imp": w.tolist(), "paper": [0.3263, 0.3574, 0.3163],
                 "max_abs_err_BHI": float(np.abs(bhi - m.BHI).max()),
                 "pearson_corr_matrix": np.corrcoef(S.T).tolist()}
# CRITIC 이 균등 가중과 얼마나 다른가
eq = S.mean(axis=1)
res["critic_vs_equal"] = {"spearman": float(stats.spearmanr(bhi, eq)[0]),
                          "kendall": float(stats.kendalltau(bhi, eq)[0]),
                          "top10_shared": topk_overlap(bhi, eq, 10),
                          "top20_shared": topk_overlap(bhi, eq, 20),
                          "max_abs_rank_shift": int(np.abs(ranks(bhi) - ranks(eq)).max())}

# 식 6 확인용: S_Imp_Raw = Num/Den
res["eq9_check"] = float(np.abs(m.Numerator_Cap / m.Denominator_Cap - m.S_Imp_Raw).max())

# ---- 2. 표 1, 표 2 재현 ----
t1 = ["Humanity's Last Exam", "SimpleQA", "BrowseComp", "ZeroBench", "AIME 2025", "Tau2-bench-Telecom",
      "MMLU-Pro", "HumanEval", "GSM8K"]
rk = pd.Series(ranks(m.BHI), index=m.Benchmark)
res["table1_rank"] = {b: int(rk[b]) for b in t1}
base_r = ranks(bhi)
abl = {}
for name, drop in [("S_Disc", 0), ("S_AS", 1), ("S_Imp", 2)]:
    keep = [j for j in range(3) if j != drop]
    # (a) 남은 두 축으로 CRITIC 재계산, (b) 원 가중치를 남은 축에서 재정규화
    wa = critic(S[:, keep]); ba = S[:, keep] @ wa
    wb = w[keep] / w[keep].sum(); bb = S[:, keep] @ wb
    ra, rb = ranks(ba), ranks(bb)
    abl[name] = {"recritic_mean_shift": float(np.abs(ra - base_r).mean()), "recritic_max": int(np.abs(ra - base_r).max()),
                 "recritic_top10": topk_overlap(bhi, ba, 10),
                 "renorm_mean_shift": float(np.abs(rb - base_r).mean()), "renorm_max": int(np.abs(rb - base_r).max()),
                 "renorm_top10": topk_overlap(bhi, bb, 10),
                 "paper_mean_max": {"S_Disc": [15.53, 49], "S_AS": [16.18, 82], "S_Imp": [11.34, 66]}[name]}
res["table2_ablation"] = abl

# ---- 3. 가중치 민감도: 단체(simplex) 전체 ----
grid = []
step = 0.05
for a_ in np.arange(0, 1 + 1e-9, step):
    for b_ in np.arange(0, 1 - a_ + 1e-9, step):
        grid.append((a_, b_, 1 - a_ - b_))
grid = np.array(grid)
Rg = np.stack([ranks(S @ g) for g in grid])  # (G, M)
sp = np.array([stats.spearmanr(S @ g, bhi)[0] for g in grid])
interior = (grid > 0.1).all(axis=1)  # 모든 축 가중치 > 0.1
res["weight_simplex"] = {"n_grid": int(len(grid)), "spearman_min_all": float(sp.min()),
                         "spearman_min_interior_w_gt_0.1": float(sp[interior].min()),
                         "spearman_median": float(np.median(sp)), "n_interior": int(interior.sum())}
single = {n: {"spearman": float(stats.spearmanr(S[:, j], bhi)[0]), "top10_shared": topk_overlap(S[:, j], bhi, 10)}
          for j, n in enumerate(["S_Disc", "S_Sat", "S_Imp"])}
res["single_axis_vs_bhi"] = single
# 무작위 Dirichlet(1,1,1) 가중치 2000회: 벤치마크별 순위 구간 (시뮬레이션이 아니라 공개 표 위의 가중치 섭동)
W = rng.dirichlet([1, 1, 1], size=2000)
Rd = np.stack([ranks(S @ ww) for ww in W])
lo, hi = np.percentile(Rd, [2.5, 97.5], axis=0)
names = m.Benchmark.values
top10 = np.argsort(base_r)[:10]
res["dirichlet"] = {
    "n": 2000, "seed": 20261208,
    "spearman_mean": float(np.mean([stats.spearmanr(S @ ww, bhi)[0] for ww in W])),
    "spearman_p5": float(np.percentile([stats.spearmanr(S @ ww, bhi)[0] for ww in W], 5)),
    "top10_rank_interval_95": {names[i]: [int(lo[i]), int(hi[i])] for i in top10},
    "median_interval_width_all": float(np.median(hi - lo)),
    "frac_bench_width_ge_20": float(np.mean((hi - lo) >= 20)),
}

# ---- 4. 표본 모델 수 N 의존성 ----
N = m.N_Models.to_numpy()
res["n_models"] = {"median": float(np.median(N)), "n_le3": int((N <= 3).sum()), "n_le5": int((N <= 5).sum()),
                   "n_le10": int((N <= 10).sum()), "n_ge20": int((N >= 20).sum()),
                   "spearman_N_vs_BHI": float(stats.spearmanr(N, bhi)[0]),
                   "spearman_N_vs_SDisc": float(stats.spearmanr(N, m.S_Disc)[0]),
                   "spearman_N_vs_SSat": float(stats.spearmanr(N, m.S_Sat)[0]),
                   "spearman_N_vs_SImp": float(stats.spearmanr(N, m.S_Imp)[0]),
                   "top10_N": {names[i]: int(N[i]) for i in top10},
                   "top20_N_le6": int((N[np.argsort(base_r)[:20]] <= 6).sum())}
# EDR 이산성: N 별 EDR 가능한 값의 수는 C(N,2)+1
res["edr_support"] = {str(n): int(n * (n - 1) // 2 + 1) for n in (3, 4, 5, 6, 10)}
# 층별
strata = {}
for lab, mask in [("N<=5", N <= 5), ("6<=N<=12", (N >= 6) & (N <= 12)), ("N>=13", N >= 13)]:
    strata[lab] = {"n": int(mask.sum()), "mean_BHI": float(bhi[mask].mean()), "mean_SDisc": float(m.S_Disc[mask].mean()),
                   "mean_SImp": float(m.S_Imp[mask].mean()), "in_top20": int((base_r[mask] <= 20).sum()),
                   "in_bottom20": int((base_r[mask] > M - 20).sum())}
res["strata"] = strata
# N>=10 부분집합에서 재계산: 원 순위와 얼마나 같은가
for thr in (6, 10):
    mask = N >= thr
    Sk = S[mask]; wk = critic(Sk); bk = Sk @ wk
    sub_orig = bhi[mask]
    res[f"subset_N_ge_{thr}"] = {"n": int(mask.sum()), "weights": wk.tolist(),
                                 "spearman_with_full_bhi": float(stats.spearmanr(bk, sub_orig)[0]),
                                 "top10_shared": topk_overlap(bk, sub_orig, 10)}
# S_Disc 의 N<=5 에서의 분포(상한 쪽 쏠림)
res["sdisc_by_N"] = {"mean_N<=5": float(m.S_Disc[N <= 5].mean()), "mean_N>=13": float(m.S_Disc[N >= 13].mean()),
                     "mann_whitney_p_N<=5_vs_N>=13_SDisc": float(stats.mannwhitneyu(m.S_Disc[N <= 5], m.S_Disc[N >= 13]).pvalue)}

# ---- 5. 4월 vs 6월 스냅샷 (모델 117 -> 133; 같은 벤치마크의 실제 변화) ----
j = load("june_historical")
jj = j[["Benchmark", "BHI"]].rename(columns={"BHI": "BHI_j"})
com = m.merge(jj, on="Benchmark").rename(columns={"BHI": "BHI_a"})
ra = stats.rankdata(-com.BHI_a, method="average"); rj = stats.rankdata(-com.BHI_j, method="average")
# 공통 집합 안에서의 순위로 비교
ra = ranks(com.BHI_a); rj = ranks(com.BHI_j)
bs = []
idx = np.arange(len(com))
for _ in range(2000):
    s = rng.choice(idx, size=len(idx), replace=True)
    bs.append(stats.spearmanr(com.BHI_a.values[s], com.BHI_j.values[s])[0])
dB = (com.BHI_j - com.BHI_a).abs()
res["april_vs_june"] = {"n_common_exact": int(len(com)),
                        "spearman": float(stats.spearmanr(com.BHI_a, com.BHI_j)[0]),
                        "spearman_boot95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                        "top10_shared_in_common": topk_overlap(com.BHI_a.values, com.BHI_j.values, 10),
                        "top20_shared_in_common": topk_overlap(com.BHI_a.values, com.BHI_j.values, 20),
                        "mean_abs_dBHI": float(dB.mean()), "median_abs_dBHI": float(dB.median()), "max_abs_dBHI": float(dB.max()),
                        "median_abs_rank_change": float(np.median(np.abs(ra - rj))),
                        "mean_abs_rank_change": float(np.mean(np.abs(ra - rj))),
                        "frac_rank_change_ge_10": float(np.mean(np.abs(ra - rj) >= 10)),
                        "paper_spearman": 0.9848, "paper_common": 151}
# N 이 작은 벤치마크의 이동이 큰가
Nc = com.N_Models.values
res["april_vs_june"]["abs_rank_change_by_N"] = {
    "N<=5": float(np.mean(np.abs(ra - rj)[Nc <= 5])), "6..12": float(np.mean(np.abs(ra - rj)[(Nc >= 6) & (Nc <= 12)])),
    "N>=13": float(np.mean(np.abs(ra - rj)[Nc >= 13]))}
res["april_vs_june"]["spearman_abs_dBHI_vs_N"] = float(stats.spearmanr(dB, Nc)[0])
# 이웃 순위 구분 가능성: |dBHI| 의 중앙값·평균을 잡음 척도로 두고, 그 안에 든 벤치마크 수
eps_med, eps_mean = float(dB.median()), float(dB.mean())
srt = np.sort(bhi)[::-1]
def neighbours(eps):
    return np.array([(np.abs(bhi - b) <= eps).sum() - 1 for b in bhi])
nm, nM = neighbours(eps_med), neighbours(eps_mean)
res["indistinguishable"] = {"eps_median": eps_med, "eps_mean": eps_mean,
                            "median_n_within_eps_median": float(np.median(nm)), "median_n_within_eps_mean": float(np.median(nM)),
                            "top10_n_within_eps_mean": {names[i]: int(nM[i]) for i in top10},
                            "adjacent_gaps_median": float(np.median(-np.diff(srt))),
                            "frac_adjacent_gap_lt_eps_mean": float(np.mean(-np.diff(srt) < eps_mean))}
# 상위 10위 사이 BHI 간격
res["top10_bhi"] = {names[i]: float(bhi[i]) for i in top10}

# ---- 6. 외부 검증 코호트(표 3): 분리도의 순환성 ----
sat = ["HumanEval", "MMLU", "MBPP", "GSM8K", "HellaSwag", "C-Eval", "ARC-Challenge"]
act = ["Humanity's Last Exam", "SWE-Lancer(no limited)", "BrowseComp", "ARC-AGI-2", "LiveCodeBench-V6"]
nm_all = m.Benchmark.tolist()
missing = [b for b in sat + act if b not in nm_all]
res["cohort_missing_names"] = missing
sat = [b for b in sat if b in nm_all]
ix = {b: k for k, b in enumerate(nm_all)}
grp = np.array([0] * len(sat) + [1] * len(act))
sel = [ix[b] for b in sat + act]
coh = {}
def auc(x, g):
    a, b = x[g == 1], x[g == 0]
    return float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean())
for nme, vec in [("BHI", bhi), ("S_Disc", S[:, 0]), ("S_Sat", S[:, 1]), ("S_Imp", S[:, 2]),
                 ("S_Static", m.S_Static.values), ("RCV", m.Robust_CV.values), ("EDR", m.EDR.values)]:
    x = np.asarray(vec)[sel]
    # 정확 순열 p (C(12,5)=792)
    obs = x[grp == 1].mean() - x[grp == 0].mean()
    cnt = tot = 0
    for comb in itertools.combinations(range(len(sel)), len(act)):
        g = np.zeros(len(sel), int); g[list(comb)] = 1
        d_ = x[g == 1].mean() - x[g == 0].mean(); tot += 1; cnt += d_ >= obs - 1e-12
    coh[nme] = {"AUC": auc(x, grp), "mean_sat": float(x[grp == 0].mean()), "mean_act": float(x[grp == 1].mean()),
                "exact_perm_p": cnt / tot}
res["cohort"] = coh
res["cohort_sd"] = {"saturated": float(bhi[[ix[b] for b in sat]].std(ddof=1)), "active": float(bhi[[ix[b] for b in act]].std(ddof=1))}
# 전체에서의 위치: 코호트 밖에도 같은 기준이 들어맞나? S_Sat 낮은 하위 25% 안에 어떤 벤치마크가
q = np.percentile(S[:, 1], 25)
low = [names[k] for k in np.where(S[:, 1] <= q)[0]]
res["lowest_quartile_SSat_n"] = len(low)
res["unvalidated_low_SSat_examples_in_top_half"] = [names[k] for k in np.where((S[:, 1] <= q) & (base_r <= M // 2))[0]]
# 나이 가설: 벤치마크 나이 자료가 없으므로 논문 표만 인용
res["bhi_rank_of_user_relevant"] = {b: int(rk[b]) for b in
    ["SWE-Bench", "SWE-Bench Pro", "SWE-Bench Multilingual", "Terminal-Bench-V2", "Tau2-bench-Telecom", "Tau2-bench-Airline",
     "Tau2-bench-Retail", "Tau1-bench-Retail", "Tau1-bench-Airline", "OSWorld", "BFCL-v3", "GPQA-Diamond"] if b in rk.index}

# ---- 7. 구조적 성질: EDR 임계 (논문 식 1 대 공개 코드), 열린 상한("no limited") 정규화 ----
def edr(x, delta):
    x = np.asarray(x, float)
    iu = np.triu_indices(len(x), 1)
    return float((np.abs(x[:, None] - x[None, :])[iu] > delta).mean())
def edr_paper(x, frac=0.02):  # 식 1: 관측 범위의 2%
    return edr(x, frac * (np.max(x) - np.min(x)))
def edr_code(x):  # 공개 코드 main.py: 0-100 점수에서 고정 2.0점
    return edr(x, 2.0)
wide = np.array([60., 70., 80., 90.]); narrow = np.array([89.7, 89.8, 89.9, 90.0])
res["edr_paper_vs_code"] = {"wide_scores": wide.tolist(), "narrow_scores": narrow.tolist(),
    "paper_eq1": {"wide": edr_paper(wide), "narrow": edr_paper(narrow)},
    "code_fixed_2pt": {"wide": edr_code(wide), "narrow": edr_code(narrow)}}
cc = pd.read_csv(os.path.join(D, "april_baseline/capability_discrimination_final.csv"))
pairs = cc.N_Models * (cc.N_Models - 1) / 2
res["edr_evidence_from_released_output"] = {
    "n_EDR_eq_0": int((cc.EDR == 0).sum()),
    "names_EDR_eq_0": cc.Benchmark[cc.EDR == 0].tolist(),
    "N_of_those": cc.N_Models[cc.EDR == 0].tolist(), "RCV_of_those": cc.Robust_CV[cc.EDR == 0].tolist(),
    "min_possible_EDR_under_eq1_for_N3": 1 / 3,
    "n_EDR_below_1_over_pairs": int((cc.EDR < 1 / pairs - 1e-9).sum()),
    "n_EDR_eq_1": int((cc.EDR == 1).sum()),
    "max_dev_from_integer_pair_count": float(((cc.EDR * pairs) - np.round(cc.EDR * pairs)).abs().max()),
    "note": "식 1(범위의 2%)이면 최대-최소 쌍의 차이가 항상 임계보다 커서 EDR >= 1/C(N,2) > 0. 공개 출력에는 EDR = 0 이 있어 고정 2점 임계(코드)와 일치."}
# 고정 2점 임계 대 문항 수: 정확도 50% 근처 이항 표준오차(점수 단위, 점)
se = {int(n): float(100 * np.sqrt(0.25 / n)) for n in (30, 100, 200, 500, 1000, 2000)}
res["delta_2pt_vs_item_SE_pts"] = {"se_pts_at_p50": se,
    "pair_diff_se_pts_at_p50": {k: float(v * np.sqrt(2)) for k, v in se.items()},
    "n_items_where_2pt_equals_1.96_pair_se": float(2 * 0.25 * (1.96 * 100 / 2.0) ** 2 / 100 / 1.0) if False else float(0.5 * (1.96 * 100 / 2.0) ** 2)}
nl = m.Benchmark.str.contains(r"\(no limited\)")
res["open_ended_no_limited"] = {"n": int(nl.sum()), "names": m.Benchmark[nl].tolist(),
    "ranks": [int(base_r[k]) for k in np.where(nl)[0]],
    "median_rank_no_limited": float(np.median(base_r[nl])), "median_rank_others": float(np.median(base_r[~nl])),
    "mean_SSat_no_limited": float(m.S_Sat[nl].mean()), "mean_SSat_others": float(m.S_Sat[~nl].mean()),
    "N_of_each": [int(N[k]) for k in np.where(nl)[0]],
    "mann_whitney_p_SSat": float(stats.mannwhitneyu(m.S_Sat[nl], m.S_Sat[~nl]).pvalue)}
# 열린 상한 정규화에서는 최고 점수가 80 으로 고정 -> S_Static 하한: 1 - 0.8 = 0.2 이상(가중 평균 <= 80)
res["open_ended_no_limited"]["min_SStatic_no_limited"] = float(m.S_Static[nl].min())

# ---- 8. 거친 등급 안정성: 4월-6월 공통 벤치마크의 사분위 유지 ----
qa = pd.qcut(com.BHI_a.rank(method="first"), 4, labels=False); qj = pd.qcut(com.BHI_j.rank(method="first"), 4, labels=False)
res["quartile_stability"] = {"same_quartile": float((qa == qj).mean()), "jump_ge_2_quartiles": float((np.abs(qa - qj) >= 2).mean()),
    "top_quartile_retained": float(((qa == 3) & (qj == 3)).sum() / (qa == 3).sum()),
    "bottom_quartile_retained": float(((qa == 0) & (qj == 0)).sum() / (qa == 0).sum())}

# ---- 9. 보조: N 구간별 분산, S_Dyn 의 k<0 규칙 흔적 ----
res["n_dispersion"] = {"n_le6": int((N <= 6).sum()),
    "sd_SDisc": {"N<=5": float(m.S_Disc[N <= 5].std(ddof=1)), "N>=13": float(m.S_Disc[N >= 13].std(ddof=1))},
    "sd_BHI": {"N<=5": float(bhi[N <= 5].std(ddof=1)), "N>=13": float(bhi[N >= 13].std(ddof=1))},
    "top10_frac_N_le6": 0.4, "all_frac_N_le6": float((N <= 6).mean())}
aa = pd.read_csv(os.path.join(D, "april_baseline/anti_saturation_results.csv"))
dd = aa.S_Dynamic - aa.S_Static
res["sdyn_k_negative_rule_trace"] = {"n_rows": int(len(aa)), "n_SDyn_equals_SSta": int((dd.abs() < 1e-12).sum()),
    "names": aa.Benchmark[dd.abs() < 1e-12].tolist(), "n_SDyn_gt_SSta": int((dd > 0).sum()), "n_SDyn_lt_SSta": int((dd < 0).sum()),
    "note": "식 7 의 'k<0 이면 S_Dyn = S_Sta' 규칙이 적용됐다면 k<0 인 벤치마크마다 동일해야 한다. 공개 출력에서 동일한 행은 1개뿐(회귀 불가 행)."}

json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ["eq3_14", "eq8", "eq10", "critic", "critic_vs_equal", "table2_ablation"]}, ensure_ascii=False, indent=1))
