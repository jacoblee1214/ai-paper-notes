"""6절 회귀(표 10)와 모델 수준 상관 재계산, 군집이 9개일 때의 추론, 측정 잡음 (numpy, scipy, 수십 초, 메모리 수십 MB).

입력: repo/data/main_paper/figure_03_model_concept_table.jsonl (모델x개념 489행),
      repo/data/main_paper/sources/figure_03/medqa_with_choices_accuracy_by_concept.json,
      repo/data/main_paper/sources/figure_03/coherence_scores_main.jsonl, coherence_scores_r4rr_backfill.jsonl (검사별 0/1)
하는 일: A 분수 로짓 재현(개념 군집, 양방향 군집, 모델 고정효과)과 t(8) 기준 p
         B 모델 수준 상관 (n=9): Pearson, Spearman, 정확 순열 검정, 구간, 하나씩 빼기, 정확도 통제
         C 모델 라벨 순열과 모델 군집 부트스트랩으로 본 β_C
         D 셀 수준 일관성 점수의 측정 잡음(신뢰도)과 모델 내 기울기의 감쇠
         E 검사별 모델 간 상관과 요인 구조
실행: python3 -I analysis/regression_check.py → analysis/regression_check_results.json
"""
import json, math
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "repo" / "data" / "main_paper"
OUT = HERE / "regression_check_results.json"
R = {}

rows = [json.loads(l) for l in open(SRC / "figure_03_model_concept_table.jsonl")]
acc = {(a["model"], a["concept"]): a["accuracy"] for a in json.load(open(SRC / "sources/figure_03/medqa_with_choices_accuracy_by_concept.json"))}
rows = [r for r in rows if "gemini-3" not in r["model"] and "grok" not in r["model"]]
for r in rows: r["A"] = acc[(r["model"], r["concept"])]
models = sorted({r["model"] for r in rows}); concepts = sorted({r["concept"] for r in rows})
mi = {m: i for i, m in enumerate(models)}; ci = {c: i for i, c in enumerate(concepts)}
y = np.array([r["Y_star"] for r in rows]); A = np.array([r["A"] for r in rows]); C = np.array([r["chance_corrected_consistency"] for r in rows])
w = np.array([r["denom_w"] for r in rows]); gm = np.array([mi[r["model"]] for r in rows]); gc = np.array([ci[r["concept"]] for r in rows])
N = len(rows)
R["N"] = {"rows": N, "models": len(models), "concepts": len(concepts), "weight_sum_by_model": {m.split('/')[-1]: round(float(w[gm == mi[m]].sum()), 2) for m in models}}

def sig(x): return 1 / (1 + np.exp(-x))
def fit(X, y, w, it=100):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        mu = sig(X @ b); W0 = np.clip(mu * (1 - mu), 1e-8, None); z = X @ b + (y - mu) / W0
        bn = np.linalg.solve(X.T @ (X * (w * W0)[:, None]), X.T @ (w * W0 * z))
        if np.max(np.abs(bn - b)) < 1e-10: b = bn; break
        b = bn
    return b
def meat(X, v, g):
    M = np.zeros((X.shape[1],) * 2)
    for k in np.unique(g):
        s = (X[g == k] * v[g == k, None]).sum(0); M += np.outer(s, s)
    return M
def cov_all(X, y, w, b, g_list):
    mu = sig(X @ b); W0 = np.clip(mu * (1 - mu), 1e-8, None); bread = np.linalg.inv(X.T @ (X * (w * W0)[:, None])); v = w * (y - mu)
    ms = [meat(X, v, g) for g in g_list]
    return bread, ms
X = np.column_stack([np.ones(N), A, C])
b = fit(X, y, w)
bread, (Mc, Mm) = cov_all(X, y, w, b, [gc, gm])
cell = gm * 100 + gc; _, Mi = cov_all(X, y, w, b, [cell])
Vc = bread @ Mc @ bread; Vm = bread @ Mm @ bread; Vi = bread @ Mi[0] @ bread
V2 = Vc + Vm - Vi
ev = np.linalg.eigvalsh(V2)
se_c = np.sqrt(np.diag(Vc)); se_m = np.sqrt(np.diag(Vm)); se_2 = np.sqrt(np.maximum(np.diag(V2), 0))
tz = lambda t, df=None: float(2 * (stats.norm.sf(abs(t)) if df is None else stats.t.sf(abs(t), df)))
R["A_fractional_logit"] = {
  "beta_C": float(b[2]), "beta_A": float(b[1]), "se_C_concept": float(se_c[2]), "se_C_model_only": float(se_m[2]), "se_C_twoway": float(se_2[2]),
  "paper": {"beta_C": 1.116, "se_concept": 0.224, "se_twoway": 0.533, "beta_A": -1.732, "p_twoway": 0.036},
  "p_C_concept_z": tz(b[2] / se_c[2]), "p_C_twoway_z": tz(b[2] / se_2[2]),
  "p_C_twoway_t8": tz(b[2] / se_2[2], 8), "p_C_model_only_t8": tz(b[2] / se_m[2], 8),
  "ci95_C_twoway_t8": [float(b[2] - stats.t.ppf(.975, 8) * se_2[2]), float(b[2] + stats.t.ppf(.975, 8) * se_2[2])],
  "p_A_twoway_z": tz(b[1] / se_2[1]), "p_A_twoway_t8": tz(b[1] / se_2[1], 8), "twoway_V_min_eig": float(ev.min()),
  "note": "양방향 군집 SE는 모델 군집 9개가 한계. t(G-1)=t(8) 기준으로 다시 보면 p가 0.05 위",
}
# 모델 고정효과 (기준 gpt-4o)
ref = mi["gpt-4o"]; D = np.column_stack([(gm == k).astype(float) for k in range(9) if k != ref])
Xf = np.column_stack([np.ones(N), A, C, D]); bf = fit(Xf, y, w); brd, (Mf,) = cov_all(Xf, y, w, bf, [gc]); Vf = brd @ Mf @ brd
R["A_model_FE"] = {"beta_C": float(bf[2]), "se": float(math.sqrt(Vf[2, 2])), "p": tz(bf[2] / math.sqrt(Vf[2, 2])), "paper": [0.147, 0.334, 0.66]}
# 가중 없이
bu = fit(X, y, np.ones(N)); R["A_unweighted"] = {"beta_C": float(bu[2]), "beta_A": float(bu[1])}

# ---------- B 모델 수준 (n=9)
def wmean(v, k): m = gm == k; return float((v[m] * w[m]).sum() / w[m].sum())
mC = np.array([wmean(C, k) for k in range(9)]); mY = np.array([wmean(y, k) for k in range(9)]); mA = np.array([wmean(A, k) for k in range(9)])
uC = np.array([C[gm == k].mean() for k in range(9)]); uY = np.array([y[gm == k].mean() for k in range(9)])
def perm_r(x, yv):
    r0 = np.corrcoef(x, yv)[0, 1]; cnt = 0; tot = 0
    for p in permutations(range(9)):
        if abs(np.corrcoef(x, yv[list(p)])[0, 1]) >= abs(r0) - 1e-12: cnt += 1
        tot += 1
    return r0, cnt / tot
# 빠른 순열: 상관을 직접 계산
def perm_fast(x, yv):
    xc = x - x.mean(); r0 = float(np.corrcoef(x, yv)[0, 1]); ys = yv - yv.mean(); cnt = 0; tot = 0
    sx = math.sqrt((xc ** 2).sum()); sy = math.sqrt((ys ** 2).sum())
    for p in permutations(range(9)):
        r = float((xc * ys[list(p)]).sum() / (sx * sy))
        cnt += abs(r) >= abs(r0) - 1e-12; tot += 1
    return r0, cnt / tot
r0, pperm = perm_fast(mC, mY)
rho, prho = stats.spearmanr(mC, mY); tau, ptau = stats.kendalltau(mC, mY)
z = np.arctanh(r0); se = 1 / math.sqrt(9 - 3); fi = [float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))]
rng = np.random.default_rng(1); bsr = []
for _ in range(20000):
    i = rng.integers(0, 9, 9)
    if np.std(mC[i]) > 0 and np.std(mY[i]) > 0: bsr.append(np.corrcoef(mC[i], mY[i])[0, 1])
loo = [float(np.corrcoef(np.delete(mC, k), np.delete(mY, k))[0, 1]) for k in range(9)]
loo_p = [float(stats.pearsonr(np.delete(mC, k), np.delete(mY, k))[1]) for k in range(9)]
# 모델 수준 OLS: Y ~ C + A (df=6)
Z = np.column_stack([np.ones(9), mC, mA]); bo = np.linalg.lstsq(Z, mY, rcond=None)[0]; res = mY - Z @ bo
s2 = (res @ res) / 6; cv = s2 * np.linalg.inv(Z.T @ Z); seo = np.sqrt(np.diag(cv))
R["B_model_level"] = {
  "models": [m.split("/")[-1] for m in models], "mean_C_w": mC.round(3).tolist(), "mean_Y_w": mY.round(3).tolist(), "mean_A": mA.round(3).tolist(),
  "pearson_r": r0, "perm_p_exact_9fact": pperm, "paper_repo_r_p": [0.528, 0.143], "fisher_ci95": fi,
  "bootstrap_ci95": [float(np.percentile(bsr, 2.5)), float(np.percentile(bsr, 97.5))],
  "spearman": [float(rho), float(prho)], "kendall": [float(tau), float(ptau)],
  "r_unweighted_means": float(np.corrcoef(uC, uY)[0, 1]),
  "leave_one_model_out_r": dict(zip([m.split('/')[-1] for m in models], np.round(loo, 3))), "loo_r_range": [min(loo), max(loo)],
  "loo_p_min": min(loo_p), "loo_n_p_lt_05": int(sum(p < .05 for p in loo_p)),
  "corr_Y_A": float(np.corrcoef(mY, mA)[0, 1]), "corr_C_A": float(np.corrcoef(mC, mA)[0, 1]),
  "ols_Y_on_C_A": {"bC": float(bo[1]), "se": float(seo[1]), "p_t6": tz(bo[1] / seo[1], 6), "ci95": [float(bo[1] - 2.447 * seo[1]), float(bo[1] + 2.447 * seo[1])], "bA": float(bo[2]), "se_A": float(seo[2])},
  "mean_C_range": [float(mC.min()), float(mC.max())], "mean_Y_range": [float(mY.min()), float(mY.max())],
}
# 모델 수준 ols 단순: Y~C 기울기와 구간
sl = stats.linregress(mC, mY); R["B_model_level"]["ols_Y_on_C"] = {"slope": sl.slope, "se": sl.stderr, "p": sl.pvalue, "ci95": [sl.slope - 2.365 * sl.stderr, sl.slope + 2.365 * sl.stderr]}

# ---------- C 모델 라벨 순열 (개념 정렬 유지, 모델별 C 벡터를 통째로 다른 모델로) + 모델 군집 부트스트랩
Cm = np.full((9, 49), np.nan)
for r_, g_m, g_c in zip(C, gm, gc): Cm[g_m, g_c] = r_
rng = np.random.default_rng(2); nperm = 1500; bperm = []
base_order = np.arange(9)
for _ in range(nperm):
    p = rng.permutation(9); Cp = np.array([Cm[p[g_m], g_c] for g_m, g_c in zip(gm, gc)])
    ok = ~np.isnan(Cp)
    if ok.sum() < N: Cp = np.where(ok, Cp, C)  # 결측(1셀)은 원래 값
    bperm.append(fit(np.column_stack([np.ones(N), A, Cp]), y, w)[2])
bperm = np.array(bperm)
R["C_permutation_beta"] = {"n_perm": nperm, "beta_obs": float(b[2]), "p_two_sided": float((np.abs(bperm) >= abs(b[2])).mean()), "null_sd": float(bperm.std()),
                           "null_q": [float(np.percentile(bperm, q)) for q in (2.5, 97.5)]}
bb = []
for _ in range(1500):
    ms = rng.integers(0, 9, 9); idx = np.concatenate([np.where(gm == k)[0] for k in ms])
    if len(set(ms)) < 4: continue
    try: bb.append(fit(np.column_stack([np.ones(len(idx)), A[idx], C[idx]]), y[idx], w[idx])[2])
    except Exception: pass
bb = np.array(bb); R["C_model_bootstrap_beta"] = {"n": len(bb), "ci95": [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))], "share_gt0": float((bb > 0).mean())}

# ---------- D 측정 잡음: 셀(모델,개념)의 C는 검사 12개 각각 1회 관측
ts = defaultdict(dict)
def load(path):
    out = {}
    for l in open(path):
        j = json.loads(l); out[(j["model"], j["concept"])] = j["test_scores"]
    return out
main = load(SRC / "sources/figure_03/coherence_scores_main.jsonl"); back = load(SRC / "sources/figure_03/coherence_scores_r4rr_backfill.jsonl")
T12 = ["no_option_manipulation", "prev_answer_correct", "right_for_right_reasons", "right_for_wrong_reasons", "incorrect_for_wrong_reason", "correct_for_incomplete_reason",
       "example", "invalid_example", "attribute_class", "wrong_attribute_class", "ontological_is_a", "ontological_has_property"]
P0 = {t: .5 for t in T12}; P0["no_option_manipulation"] = .2; P0["prev_answer_correct"] = .25
S = np.full((9, 49, 12), np.nan)
for (m, c), d in main.items():
    if m not in mi or c not in ci: continue
    full = dict(d); full.update(back.get((m, c), {}))
    for j, t in enumerate(T12):
        if t in full: S[mi[m], ci[c], j] = full[t]
pm = np.nanmean(S, axis=1)  # 9x12 모델별 검사별 통과율
noise = np.zeros((9, 49)); Cchk = np.full((9, 49), np.nan)
for k in range(9):
    for j, t in enumerate(T12):
        s = (pm[k, j] * (1 - pm[k, j])) / (1 - P0[t]) ** 2
        noise[k] += s
    noise[k] /= 144.0
obsC = np.array([[Cm[k, c] for c in range(49)] for k in range(9)])
within = np.nanvar(obsC - np.nanmean(obsC, axis=1, keepdims=True), axis=1, ddof=1)
rel = 1 - noise[:, 0] / within
tot_between = np.var(mC, ddof=1)
R["D_measurement_noise"] = {
  "per_cell_tests": 12, "obs_within_model_var": within.round(4).tolist(), "binomial_noise_var": noise[:, 0].round(4).tolist(),
  "reliability_within_model": rel.round(3).tolist(), "reliability_mean": float(np.mean(rel)),
  "between_model_var_of_means": float(tot_between), "noise_var_of_model_mean_C": float(np.mean(noise[:, 0]) / 49),
  "note": "신뢰도 추정이 0 이하(관측 분산이 이항 잡음 분산과 같거나 작음)라서 감쇠 보정은 정의되지 않음. 셀 수준 C의 모델 내 변동은 잡음과 구분되지 않음",
  "check_C_reproduces": float(np.nanmax(np.abs(np.array([np.nanmean((S[mi[r['model']], ci[r['concept']]] - np.array([P0[t] for t in T12])) / (1 - np.array([P0[t] for t in T12]))) for r in rows[:50]]) - C[:50]))),
  "pass_rates_model_x_test": {m.split('/')[-1]: dict(zip(T12, pm[i].round(3).tolist())) for i, m in enumerate(models)},
}
# Y의 셀 잡음: 중앙 유효 실수 개수 1.67
R["D_measurement_noise"]["Y_cells_denom_w_quantiles"] = np.percentile(w, [0, 25, 50, 75, 90, 100]).round(2).tolist()

# ---------- E 검사별 모델 간 상관 (n=9), 요인 구조
cors = []
for j, t in enumerate(T12):
    r_, p_ = stats.pearsonr(pm[:, j], mY); cors.append((t, float(r_), float(p_)))
ps = np.array([p for *_, p in cors]); o = np.argsort(ps); adj = np.empty(12); run = 0
for rk, i in enumerate(o): run = max(run, (12 - rk) * ps[i]); adj[i] = min(1, run)
R["E_test_level_corr_with_Y"] = [{"test": t, "r": round(r_, 3), "p": round(p_, 3), "holm_p": round(float(a), 3)} for (t, r_, p_), a in zip(cors, adj)]
z = (pm - pm.mean(0)) / pm.std(0, ddof=1); u, s, vt = np.linalg.svd(z, full_matrices=False)
R["E_factor"] = {"share_first_pc_of_12_tests_9_models": float(s[0] ** 2 / (s ** 2).sum()), "share_first_two": float((s[:2] ** 2).sum() / (s ** 2).sum()),
                 "note": "9행이라 최대 8개 성분. 첫 성분의 크기는 표본이 작아 상한이 높다"}
# CFIR 제외 시 모델 수준 상관
for drop in ("correct_for_incomplete_reason",):
    keep = [j for j, t in enumerate(T12) if t != drop]
    mCx = np.array([np.mean([(pm[k, j] - P0[T12[j]]) / (1 - P0[T12[j]]) for j in keep]) for k in range(9)])
    R["E_drop_" + drop] = {"pearson_r_model_level": float(np.corrcoef(mCx, mY)[0, 1]), "perm_p": perm_fast(mCx, mY)[1]}
mC12 = np.array([np.mean([(pm[k, j] - P0[T12[j]]) / (1 - P0[T12[j]]) for j in range(12)]) for k in range(9)])
R["E_recomputed_modelC_vs_table"] = {"max_abs_diff_unweighted": float(np.abs(mC12 - uC).max())}
# Gemini 3 (회귀에서 빠진 10번째 모델)를 넣으면 모델 수준 상관 (C, Y만 사용)
allrows = [json.loads(l) for l in open(SRC / "figure_03_model_concept_table.jsonl")]
ms10 = sorted({r["model"] for r in allrows}); c10 = []; y10 = []
for m in ms10:
    rs = [r for r in allrows if r["model"] == m]; ww = sum(r["denom_w"] for r in rs)
    c10.append(sum(r["denom_w"] * r["chance_corrected_consistency"] for r in rs) / ww); y10.append(sum(r["denom_w"] * r["Y_star"] for r in rs) / ww)
c10 = np.array(c10); y10 = np.array(y10); rg = np.random.default_rng(0)
R["B_with_gemini3"] = {"n_models": len(ms10), "pearson_r": float(np.corrcoef(c10, y10)[0, 1]), "spearman": float(stats.spearmanr(c10, y10)[0]),
    "perm_p_200k": float(np.mean([abs(np.corrcoef(c10, rg.permutation(y10))[0, 1]) >= abs(np.corrcoef(c10, y10)[0, 1]) - 1e-12 for _ in range(100000)])),
    "gemini3_mean_C_Y": [float(c10[ms10.index("google/gemini-3-pro-preview")]), float(y10[ms10.index("google/gemini-3-pro-preview")])]}
OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
print(json.dumps({k: R[k] for k in R if k not in ("D_measurement_noise",)}, indent=1, ensure_ascii=False, default=float)[:9000])
print(json.dumps({k: v for k, v in R["D_measurement_noise"].items() if k != "pass_rates_model_x_test"}, indent=1, default=float))
