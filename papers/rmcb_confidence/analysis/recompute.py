"""RMCB(arXiv:2601.08134) 인쇄 표 재계산. 입력: parse_tables.py, parse_stats.py의 전사 JSON과 raw 텍스트의 표 46.
모델 호출·학습 없음. numpy/scipy만 사용. 사용: python3 -I recompute.py (analysis/에서)"""
import json, re, itertools, sys, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "paper", "paper_raw.txt")  # pdftotext -raw paper/paper.pdf paper/paper_raw.txt
T = json.load(open(os.path.join(HERE, "tables32_37.json")))
S = json.load(open(os.path.join(HERE, "tables27_28.json")))
LRMS = list(T.keys())
DS = ["BBH", "FinQA", "LegalBench", "MATH", "MedMCQA", "MMLU-Pro"]
METHODS = list(T[LRMS[0]][DS[0]].keys())
rng = np.random.default_rng(20261207)
R = {}

def val(m, k):
    """36칸 x 지표 벡터 (LRM 바깥, 데이터셋 안쪽 순서)"""
    return np.array([T[l][d][m][k] for l in LRMS for d in DS])

# ---------------------------------------------------------------- 0. 전사 검산: 표 46(두 단계 평균) 재계산
t46 = {}
started = False
for ln in open(RAW, encoding="utf-8"):
    if "Table 46: Overall method performance" in ln:
        started = True
        continue
    if started:
        m = re.match(r"^([A-Za-z()\-0-9]+) " + " ".join([r"(\d\.\d{3}) ±(\d\.\d{2})"] * 7) + r"$", ln.strip())
        if m:
            g = m.groups()
            t46[g[0]] = {k: (float(g[1 + 2 * i]), float(g[2 + 2 * i])) for i, k in
                         enumerate(["ECE", "Brier", "Acc", "F1", "Spec", "AUCPR", "AUROC"])}
        if ln.startswith("G Supplementary") and t46:
            break
chk = {"rows_t46": len(t46), "max_abs_diff": {}, "n_mismatch_over_0.0015": 0}
two_stage = {}
for m in METHODS:
    two_stage[m] = {}
    for k in ["ECE", "Brier", "Acc", "F1", "Spec", "AUCPR", "AUROC"]:
        v = val(m, k).reshape(len(LRMS), len(DS))
        lm = v.mean(1)
        two_stage[m][k] = (lm.mean(), lm.std(ddof=1))
        if m in t46:
            d = abs(lm.mean() - t46[m][k][0])
            chk["max_abs_diff"][k] = max(chk["max_abs_diff"].get(k, 0), d)
            if d > 0.0015:
                chk["n_mismatch_over_0.0015"] += 1
R["transcription_check"] = chk
R["table2_recomputed"] = {m: {k: round(two_stage[m][k][0], 3) for k in ["ECE", "Brier", "AUROC"]}
                          for m in ["YVCE", "PHSV", "SFHS-Conv", "GNN-SB-GCN", "GNN-SB-GraphSAGE", "GNN-SR-Transformer",
                                    "ETTIN", "ETTIN-HGA", "TLCC-CONV"]}

# ---------------------------------------------------------------- 1. 표본 구조
tr_tot = sum(S["train"][l]["TOTAL"]["S"] for l in LRMS)
te_tot = sum(S["test"][l]["TOTAL"]["S"] for l in LRMS)
n_prompts = 10000 + 51951
R["sample"] = {
    "train_traces": tr_tot, "test_traces": te_tot, "all": tr_tot + te_tot,
    "prompts_train_test": [10000, 51951], "prompts_total": n_prompts,
    "max_traces": n_prompts * 6, "excluded_fraction": 1 - (tr_tot + te_tot) / (n_prompts * 6),
    "test_traces_per_prompt": te_tot / 51951,
    "per_lrm_test": {l: S["test"][l]["TOTAL"]["S"] for l in LRMS},
    "per_lrm_train": {l: S["train"][l]["TOTAL"]["S"] for l in LRMS},
    "S_equals_correct_plus_wrong": all(
        S[sp][l][d]["S"] == S[sp][l][d]["correct"] + S[sp][l][d]["wrong"]
        for sp in S for l in LRMS for d in S[sp][l]),
}
ds_prompts = {"MATH": 5000, "FinQA": 1138, "MedMCQA": 6150, "LegalBench": 21167, "MMLU-Pro": 11987, "BBH": 6509}
R["sample"]["test_dataset_sum_check"] = sum(ds_prompts.values())
# 설계 효과: 같은 문항을 모델 m개가 풀면 정답의 군집 내 상관 rho에서 deff = 1 + (m-1) rho. rho는 가정(논문에 없음).
m_bar = te_tot / 51951
R["design_effect"] = {f"rho={r}": {"deff": 1 + (m_bar - 1) * r, "n_eff": te_tot / (1 + (m_bar - 1) * r)}
                      for r in [0.0, 0.2, 0.4, 0.6, 0.8]}
R["design_effect"]["note"] = "n_eff 하한은 문항 수 51,951(rho=1). rho는 가정이며 문항별 정답 파일이 없어 추정 불가"
# LegalBench 안의 단일 과제 비중(표 22)
R["legalbench_largest_task_share_of_test"] = 9306 / 51951

# ---------------------------------------------------------------- 2. 칸 단위 기준률, 표본 크기, Hanley-McNeil
cells = [(l, d) for l in LRMS for d in DS]
p_test = np.array([S["test"][l][d]["correct"] / S["test"][l][d]["S"] for l, d in cells])
n_cell = np.array([S["test"][l][d]["S"] for l, d in cells])
npos = np.array([S["test"][l][d]["correct"] for l, d in cells])
nneg = n_cell - npos
p_train = np.array([S["train"][l]["TOTAL"]["correct"] / S["train"][l]["TOTAL"]["S"] for l, d in cells])

def hm_se(A, n1, n2):
    A = np.asarray(A, float)
    Q1, Q2 = A / (2 - A), 2 * A * A / (1 + A)
    var = (A * (1 - A) + (n1 - 1) * (Q1 - A * A) + (n2 - 1) * (Q2 - A * A)) / (n1 * n2)
    return np.sqrt(var)

R["base_rates_test"] = {l: {d: round(S["test"][l][d]["correct"] / S["test"][l][d]["S"], 3) for d in DS} for l in LRMS}
R["base_rates_train_total"] = {l: round(S["train"][l]["TOTAL"]["correct"] / S["train"][l]["TOTAL"]["S"], 3) for l in LRMS}
# 데이터셋별 풀링 기준률(시험 트레이스 수 가중)
R["base_rate_by_dataset_pooled"] = {d: round(sum(S["test"][l][d]["correct"] for l in LRMS) / sum(S["test"][l][d]["S"] for l in LRMS), 3) for d in DS}
R["base_rate_by_lrm_test"] = {l: round(S["test"][l]["TOTAL"]["correct"] / S["test"][l]["TOTAL"]["S"], 3) for l in LRMS}

key_methods = ["YVCE", "PHSV", "TLCC-CONV", "SFHS-Conv", "GNN-SB-GCN", "GNN-SB-GraphSAGE", "GNN-SR-Transformer", "ETTIN", "ETTIN-HGA"]
hm = {}
for m in key_methods:
    A = val(m, "AUROC")
    se = hm_se(A, npos, nneg)
    z = (A - 0.5) / se
    hm[m] = {
        "mean_auroc": float(A.mean()),
        "cells_ci_includes_0.5": int(np.sum(A - 1.96 * se <= 0.5)),
        "cells_below_0.55": int(np.sum(A < 0.55)),
        "median_se": float(np.median(se)), "max_se": float(se.max()),
        "se_of_36cell_mean_indep": float(np.sqrt((se ** 2).sum()) / 36),
    }
R["hanley_mcneil"] = hm
R["hm_cells_detail_ETTIN"] = [
    {"lrm": l, "ds": d, "n": int(n), "pos": int(a), "auroc": float(A), "se": float(s)}
    for (l, d), n, a, A, s in zip(cells, n_cell, npos, val("ETTIN", "AUROC"), hm_se(val("ETTIN", "AUROC"), npos, nneg))]

# 데이터셋별 평균 AUROC(6개 LRM 평균)
R["auroc_by_dataset"] = {m: {d: round(float(np.mean([T[l][d][m]["AUROC"] for l in LRMS])), 3) for d in DS} for m in key_methods}
R["ece_by_dataset"] = {m: {d: round(float(np.mean([T[l][d][m]["ECE"] for l in LRMS])), 3) for d in DS} for m in key_methods}
R["auroc_by_lrm"] = {m: {l: round(float(np.mean([T[l][d][m]["AUROC"] for d in DS])), 3) for l in LRMS} for m in key_methods}

# ---------------------------------------------------------------- 3. 상수 바닥
ece_const_train = np.abs(p_train - p_test)
brier_const_train = p_test * (1 - p_test) + (p_train - p_test) ** 2
brier_const_oracle = p_test * (1 - p_test)
floor = {"ece_const_train_prior_mean36": float(ece_const_train.mean()),
         "brier_const_train_prior_mean36": float(brier_const_train.mean()),
         "brier_const_test_prior_mean36": float(brier_const_oracle.mean()),
         "ece_const_test_prior": 0.0, "auroc_const": 0.5, "methods": {}}
for m in METHODS:
    E, B = val(m, "ECE"), val(m, "Brier")
    floor["methods"][m] = {
        "ECE_mean": float(E.mean()), "Brier_mean": float(B.mean()),
        "cells_ECE_lt_const_train": int(np.sum(E < ece_const_train)),
        "cells_Brier_lt_const_train": int(np.sum(B < brier_const_train)),
        "cells_Brier_lt_const_test": int(np.sum(B < brier_const_oracle)),
        "BSS_vs_test_prior_mean": float(np.mean(1 - B / brier_const_oracle)),
        "BSS_pooled": float(1 - B.mean() / brier_const_oracle.mean()),
    }
R["floors"] = floor
# 훈련 기준률 상수 ECE를 LRM별로
R["ece_const_train_by_lrm"] = {l: round(float(ece_const_train[[i for i, c in enumerate(cells) if c[0] == l]].mean()), 3) for l in LRMS}
R["best_possible_summary"] = {k: floor["methods"][k] for k in ["ETTIN", "ETTIN-HGA", "GNN-SB-GCN", "SFHS-Conv", "YVCE"]}

# ECE는 훈련-시험 기준률 이동으로 얼마나 설명되는가 (칸 36개)
shift = np.abs(p_train - p_test)
ece_vs_shift = {}
for m in ["ETTIN", "ETTIN-HGA", "GNN-SB-GCN", "SFHS-Conv", "YVCE"]:
    E = val(m, "ECE")
    r, p = stats.pearsonr(shift, E)
    sl, ic, *_ = stats.linregress(shift, E)
    ece_vs_shift[m] = {"pearson_r": float(r), "R2": float(r * r), "p": float(p), "slope": float(sl), "intercept": float(ic)}
R["ece_vs_prior_shift"] = ece_vs_shift
# AUROC와 기준률/표본 크기
for m in ["ETTIN", "SFHS-Conv", "YVCE"]:
    A = val(m, "AUROC")
    rho, p = stats.spearmanr(np.minimum(p_test, 1 - p_test), A)
    R.setdefault("auroc_vs_minority_rate", {})[m] = {"spearman": float(rho), "p": float(p)}

# ---------------------------------------------------------------- 4. 방법 간 비교 (칸 쌍체, LRM 군집 순열, 2원 군집 부트스트랩)
def lrm_means(v):
    return v.reshape(len(LRMS), len(DS)).mean(1)

signs = np.array(list(itertools.product([1, -1], repeat=len(LRMS))))
def exact_signflip_p(d6):
    obs = abs(d6.mean())
    perm = np.abs((signs * d6).mean(1))
    return float(np.mean(perm >= obs - 1e-12))

def twoway_boot(diff36, B=4000):
    D = diff36.reshape(len(LRMS), len(DS))
    out = np.empty(B)
    for b in range(B):
        li = rng.integers(0, len(LRMS), len(LRMS))
        di = rng.integers(0, len(DS), len(DS))
        out[b] = D[np.ix_(li, di)].mean()
    return np.percentile(out, [2.5, 97.5])

def compare(a, b, k, rho_list=(0.0, 0.5, 0.9)):
    va, vb = val(a, k), val(b, k)
    d = va - vb
    r = {"mean_diff": float(d.mean()), "cells_a_better": int(np.sum(d > 0) if k == "AUROC" else np.sum(d < 0)),
         "cells_tied": int(np.sum(d == 0)),
         "lrm_level_diff": [round(float(x), 4) for x in lrm_means(d)],
         "p_lrm_signflip_exact": exact_signflip_p(lrm_means(d)),
         "p_cells_paired_t_naive": float(stats.ttest_1samp(d, 0).pvalue),
         "p_cells_wilcoxon": float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0,
         "ci95_twoway_bootstrap": [round(float(x), 4) for x in twoway_boot(d)]}
    if k == "AUROC":
        sa, sb = hm_se(va, npos, nneg), hm_se(vb, npos, nneg)
        r["sampling_only_z_by_rho"] = {}
        for rho in rho_list:
            sd = np.sqrt(np.maximum(sa ** 2 + sb ** 2 - 2 * rho * sa * sb, 1e-12))
            r["sampling_only_z_by_rho"][str(rho)] = float(d.mean() / (np.sqrt((sd ** 2).sum()) / 36))
    return r

pairs = [("ETTIN", "ETTIN-HGA", "AUROC"), ("ETTIN", "ETTIN-HGA", "ECE"),
         ("ETTIN", "SFHS-Conv", "AUROC"), ("ETTIN", "GNN-SB-GraphSAGE", "AUROC"),
         ("ETTIN", "YVCE", "AUROC"), ("SFHS-Conv", "YVCE", "AUROC"), ("SFHS-Conv", "PHSV", "AUROC"),
         ("ETTIN-HGA", "GNN-SB-GCN", "ECE"), ("ETTIN-HGA", "SFHS-Conv", "ECE"),
         ("GNN-SR-Transformer", "SFHS-Conv", "AUROC"), ("GNN-SR-Transformer", "SFHS-Conv", "ECE"),
         ("GNN-SB-GCN", "GNN-SB-GraphSAGE", "AUROC"), ("GNN-SB-GCN", "GNN-SB-GraphSAGE", "ECE"),
         ("TLCC-CONV", "SFHS-Conv", "AUROC"), ("TLCC-CONV", "ETTIN", "AUROC")]
R["pair_tests"] = {f"{a} vs {b} [{k}]": compare(a, b, k) for a, b, k in pairs}

# ETTIN vs 나머지 36개 방법 (AUROC), Holm
def holm(ps):
    idx = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj

fam = [m for m in METHODS if m != "ETTIN"]
for k in ["AUROC", "ECE"]:
    ref = "ETTIN" if k == "AUROC" else "ETTIN-HGA"
    others = [m for m in METHODS if m != ref]
    p_lrm, p_cell, dm = [], [], []
    for m in others:
        d = val(ref, k) - val(m, k)
        p_lrm.append(exact_signflip_p(lrm_means(d)))
        p_cell.append(float(stats.ttest_1samp(d, 0).pvalue))
        dm.append(float(d.mean()))
    h_l, h_c = holm(np.array(p_lrm)), holm(np.array(p_cell))
    R.setdefault("holm", {})[f"{ref} vs 나머지 [{k}]"] = {
        "n_comparisons": len(others),
        "sig_lrm_signflip_raw_0.05": int(np.sum(np.array(p_lrm) < 0.05)), "sig_lrm_signflip_holm": int(np.sum(h_l < 0.05)),
        "sig_cells_t_raw_0.05": int(np.sum(np.array(p_cell) < 0.05)), "sig_cells_t_holm": int(np.sum(h_c < 0.05)),
        "min_p_lrm_signflip_possible": 2 / 64,
        "not_distinguishable_holm_cells": [o for o, hh in zip(others, h_c) if hh >= 0.05]}

# 방법 승자 안정성: 칸마다 AUROC 1위가 누구인가
winners = {}
for i, (l, d) in enumerate(cells):
    best = max(METHODS, key=lambda m: T[l][d][m]["AUROC"])
    winners[best] = winners.get(best, 0) + 1
R["auroc_cell_winners"] = dict(sorted(winners.items(), key=lambda x: -x[1]))
winners_e = {}
for i, (l, d) in enumerate(cells):
    best = min(METHODS, key=lambda m: T[l][d][m]["ECE"])
    winners_e[best] = winners_e.get(best, 0) + 1
R["ece_cell_winners"] = dict(sorted(winners_e.items(), key=lambda x: -x[1]))
# 같은 계열 변형 사이의 흩어짐(동일 설계의 잡음 척도)
fam_groups = {"GNN-SB": ["GNN-SB-GAT", "GNN-SB-GCN", "GNN-SB-GraphSAGE"], "TLCC": ["TLCC-MLP", "TLCC-CONV", "TLCC-LSTM"],
              "SFHS": ["SFHS-MLP", "SFHS-Conv", "SFHS-LSTM"], "CE": ["CE-DT", "CE-KNN", "CE-LogReg", "CE-RF", "CE-XGB"]}
R["family_spread_36cell_means"] = {g: {k: {"range": float(max(two_stage[m][k][0] for m in ms) - min(two_stage[m][k][0] for m in ms))}
                                      for k in ["AUROC", "ECE"]} for g, ms in fam_groups.items()}
# 상위 10개 방법의 AUROC 범위
top = sorted(METHODS, key=lambda m: -two_stage[m]["AUROC"][0])
R["top10_auroc"] = [(m, round(two_stage[m]["AUROC"][0], 3)) for m in top[:10]]
topE = sorted(METHODS, key=lambda m: two_stage[m]["ECE"][0])
R["top10_ece"] = [(m, round(two_stage[m]["ECE"][0], 3)) for m in topE[:10]]

# ---------------------------------------------------------------- 5. 길이(청크 수)와 정답률
chunks = np.array([S["test"][l][d]["chunks_mean"] for l, d in cells])
chunks_sd = np.array([S["test"][l][d]["chunks_sd"] for l, d in cells])
pc = p_test.reshape(6, 6)
ch = chunks.reshape(6, 6)
# LRM 고정효과: LRM 평균을 뺀 칸 값
pc_d = pc - pc.mean(1, keepdims=True)
ch_d = ch - ch.mean(1, keepdims=True)
r1, p1 = stats.spearmanr(ch.ravel(), pc.ravel())
r2, p2 = stats.spearmanr(ch_d.ravel(), pc_d.ravel())
per_lrm = {l: float(stats.spearmanr(ch[i], pc[i])[0]) for i, l in enumerate(LRMS)}
lrm_tot_chunks = {l: S["test"][l]["TOTAL"]["chunks_mean"] for l in LRMS}
R["length"] = {"spearman_cells_raw": [float(r1), float(p1)], "spearman_cells_within_lrm": [float(r2), float(p2)],
               "per_lrm_spearman_6ds": per_lrm, "mean_chunks_by_lrm": lrm_tot_chunks,
               "base_rate_by_lrm": R["base_rate_by_lrm_test"],
               "mean_chunks_by_dataset_over_lrms": {d: round(float(np.mean([S['test'][l][d]['chunks_mean'] for l in LRMS])), 2) for d in DS},
               "chunk_none_fraction_total": {l: round(S["test"][l]["TOTAL"]["chunk_none"] / S["test"][l]["TOTAL"]["chunks_total"], 3) for l in LRMS},
               "sd_over_mean_chunks_cells_median": float(np.median(chunks_sd / chunks))}
# AUROC가 길이(청크 수)가 긴 칸에서 높은가
for m in ["ETTIN", "SFHS-Conv", "YVCE"]:
    A = val(m, "AUROC")
    r, p = stats.spearmanr(chunks, A)
    A_d = (A.reshape(6, 6) - A.reshape(6, 6).mean(1, keepdims=True)).ravel()
    r_d, p_d = stats.spearmanr(ch_d.ravel(), A_d)
    R["length"].setdefault("auroc_vs_chunks", {})[m] = {"spearman_raw": [float(r), float(p)], "spearman_within_lrm": [float(r_d), float(p_d)]}

# ---------------------------------------------------------------- 6. Magistral 정답률 이상
R["magistral_flags"] = {
    "test_acc_MATH": R["base_rates_test"]["Magistral-Small"]["MATH"],
    "test_acc_FinQA": R["base_rates_test"]["Magistral-Small"]["FinQA"],
    "other_lrms_MATH_acc": {l: R["base_rates_test"][l]["MATH"] for l in LRMS if l != "Magistral-Small"},
    "train_acc_GSM8K": {l: round(S["train"][l]["GSM8K"]["correct"] / S["train"][l]["GSM8K"]["S"], 3) for l in LRMS},
    "n_positive_MATH": S["test"]["Magistral-Small"]["MATH"]["correct"],
    "n_positive_FinQA": S["test"]["Magistral-Small"]["FinQA"]["correct"],
    "auroc_ETTIN_MATH_FinQA": [T["Magistral-Small"]["MATH"]["ETTIN"]["AUROC"], T["Magistral-Small"]["FinQA"]["ETTIN"]["AUROC"]],
}
# 거시 평균에서 Magistral 두 칸을 빼면
mask = np.array([not (l == "Magistral-Small") for l, d in cells])
R["excluding_magistral_auroc_mean"] = {m: round(float(val(m, "AUROC")[mask].mean()), 3) for m in key_methods}
# 문항 가중(시험 트레이스 수 가중) 평균 AUROC
wt = n_cell / n_cell.sum()
R["trace_weighted_auroc"] = {m: round(float((val(m, "AUROC") * wt).sum()), 3) for m in key_methods}
R["unweighted_auroc"] = {m: round(float(val(m, "AUROC").mean()), 3) for m in key_methods}
R["trace_weighted_ece"] = {m: round(float((val(m, "ECE") * wt).sum()), 3) for m in key_methods}
R["unweighted_ece"] = {m: round(float(val(m, "ECE").mean()), 3) for m in key_methods}
R["weights_by_dataset"] = {d: round(float(n_cell[[i for i, c in enumerate(cells) if c[1] == d]].sum() / n_cell.sum()), 3) for d in DS}

# ---------------------------------------------------------------- 7. 라벨 잡음 민감도 장난감 (이진정규, 대칭 뒤집기)
def sim_auroc(A_true, e, prev, n=200000):
    d = np.sqrt(2) * stats.norm.ppf(A_true)
    y = rng.random(n) < prev
    s = rng.normal(0, 1, n) + d * y
    flip = rng.random(n) < e
    yo = np.where(flip, ~y, y)
    r = stats.rankdata(s)
    n1 = yo.sum(); n0 = n - n1
    return float((r[yo].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
tox = {}
for A in [0.60, 0.67, 0.75]:
    for e in [0.0, 0.02, 0.05, 0.10]:
        tox[f"A={A},flip={e}"] = round(sim_auroc(A, e, 0.55), 4)
R["label_noise_toy"] = tox


# ---------------------------------------------------------------- 8. 고위험 대 일반, 상수 ECE의 데이터셋별 값, 임계값 0.5의 거짓 확신
HS = ["MedMCQA", "FinQA", "LegalBench"]
GEN = ["MATH", "MMLU-Pro", "BBH"]
idx = lambda grp: [i for i, c in enumerate(cells) if c[1] in grp]
R["highstakes_vs_general"] = {m: {"AUROC_highstakes": float(val(m, "AUROC")[idx(HS)].mean()), "AUROC_general": float(val(m, "AUROC")[idx(GEN)].mean()),
                                  "ECE_highstakes": float(val(m, "ECE")[idx(HS)].mean()), "ECE_general": float(val(m, "ECE")[idx(GEN)].mean())}
                              for m in key_methods}
R["ece_const_train_by_dataset"] = {d: round(float(ece_const_train[idx([d])].mean()), 3) for d in DS}
R["cells_ci_includes_0.5_by_dataset_ETTIN"] = {d: int(sum((val("ETTIN", "AUROC") - 1.96 * hm_se(val("ETTIN", "AUROC"), npos, nneg) <= 0.5)[i] for i in idx([d]))) for d in DS}
R["ettin_auroc_cells_by_lrm_dataset"] = {l: {d: T[l][d]["ETTIN"]["AUROC"] for d in DS} for l in LRMS}
# ETTIN-SFHS-Conv 차이의 LRM별 분해 (Magistral, EXAONE 두 모델이 차지하는 몫)
d_es = val("ETTIN", "AUROC") - val("SFHS-Conv", "AUROC")
lm = lrm_means(d_es)
R["ettin_minus_sfhsconv_by_lrm"] = {l: round(float(x), 4) for l, x in zip(LRMS, lm)}
R["ettin_minus_sfhsconv_share_two_lrms"] = float((lm[3] + lm[5]) / lm.sum())
R["ettin_minus_sfhsconv_mean_without_magistral_exaone"] = float(np.mean([lm[0], lm[1], lm[2], lm[4]]))
# 임계값 0.5로 가정한 Acc/Spec/F1에서 거짓 확신 파생 (코드 기본 threshold=0.5, 논문 본문에는 임계값 미기재)
fa = {}
f1_err = {}
for m in METHODS:
    acc, spec, f1 = val(m, "Acc"), val(m, "Spec"), val(m, "F1")
    sens = (acc - (1 - p_test) * spec) / p_test
    tp, fp, fn = p_test * sens, (1 - p_test) * (1 - spec), p_test * (1 - sens)
    ok = (sens >= -0.01) & (sens <= 1.01)
    f1_hat = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)
    f1_err[m] = float(np.nanmedian(np.abs(f1_hat - f1)))
    ppv = tp / np.maximum(tp + fp, 1e-9)
    fa[m] = {"wrong_with_conf_ge_0.5_(1-Spec)_mean": float((1 - spec).mean()),
             "wrong_share_among_conf_ge_0.5_(1-PPV)_mean": float((1 - ppv).mean()),
             "const_all_high_wrong_share_(1-p)_mean": float((1 - p_test).mean()),
             "median_abs_F1_consistency_err": f1_err[m], "sens_out_of_range_cells": int((~ok).sum())}
R["false_assurance_at_0.5"] = {m: fa[m] for m in key_methods}
R["f1_consistency_all_methods_median_err"] = float(np.median(list(f1_err.values())))
for grp_name, grp in [("highstakes", HS), ("general", GEN)]:
    for m in ["ETTIN-HGA", "SFHS-Conv", "YVCE"]:
        acc, spec = val(m, "Acc"), val(m, "Spec")
        sens = (acc - (1 - p_test) * spec) / p_test
        tp, fp = p_test * sens, (1 - p_test) * (1 - spec)
        R.setdefault("false_assurance_by_group", {}).setdefault(m, {})[grp_name] = {
            "1-Spec": float((1 - spec)[idx(grp)].mean()), "1-PPV": float((fp / np.maximum(tp + fp, 1e-9))[idx(grp)].mean()),
            "base_wrong_rate_1-p": float((1 - p_test)[idx(grp)].mean())}

# ---------------------------------------------------------------- 9. ECE(10칸 등폭)의 표본 편향: 완전히 보정된 균등 확신에서 기대 ECE
def ece10(y, c):
    b = np.clip(np.ceil(c * 10).astype(int) - 1, 0, 9)
    e = 0.0
    for j in range(10):
        mk = b == j
        if mk.any():
            e += mk.mean() * abs(c[mk].mean() - y[mk].mean())
    return e
R["ece_bias_perfectly_calibrated"] = {}
for n in [32, 193, 1138, 6150, 21167, 44409]:
    vals = []
    for _ in range(200):
        c = rng.random(n)
        y = (rng.random(n) < c).astype(float)
        vals.append(ece10(y, c))
    R["ece_bias_perfectly_calibrated"][str(n)] = round(float(np.mean(vals)), 4)

# ---------------------------------------------------------------- 10. "AUROC 대 ECE 상충" 점검: 37개 방법의 두 지표 관계와 파레토 집합
A37 = np.array([two_stage[m]["AUROC"][0] for m in METHODS])
E37 = np.array([two_stage[m]["ECE"][0] for m in METHODS])
rho_ae, p_ae = stats.spearmanr(A37, E37)
pareto = [m for i, m in enumerate(METHODS) if not any((A37[j] >= A37[i] and E37[j] <= E37[i]) and (A37[j] > A37[i] or E37[j] < E37[i]) for j in range(len(METHODS)))]
R["tradeoff_check"] = {"spearman_AUROC_vs_ECE_37methods": [float(rho_ae), float(p_ae)], "pareto_set": pareto,
                       "pearson_AUROC_vs_ECE": float(np.corrcoef(A37, E37)[0, 1])}
# 칸 수준에서도: 같은 칸에서 AUROC 상위 5개와 ECE 하위 5개의 겹침
ov = []
for (l, d) in cells:
    a5 = set(sorted(METHODS, key=lambda m: -T[l][d][m]["AUROC"])[:5]); e5 = set(sorted(METHODS, key=lambda m: T[l][d][m]["ECE"])[:5])
    ov.append(len(a5 & e5))
R["tradeoff_check"]["mean_overlap_top5_auroc_top5_ece_per_cell"] = float(np.mean(ov))

json.dump(R, open(os.path.join(HERE, "recompute_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: R[k] for k in ["transcription_check", "sample", "design_effect"]}, indent=1, ensure_ascii=False)[:2500])
