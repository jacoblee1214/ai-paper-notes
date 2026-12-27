"""Observational scaling laws (arXiv:2405.10938) 재계산. 학습·추론·표본 추출 없음, 결정적 계산만 한다.

실행: 이 폴더에서 `python3 obs_checks.py` (numpy, scipy, pandas). 결과는 obs_checks_results.json.
데이터: 저자 저장소(github.com/ryoungj/ObsScaling, Apache-2.0)의 eval_results/*.csv를 ../data/에 받아 둔다.
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from obs_lib import *  # noqa

R = {}


def r3(x):
    return None if x is None else float(np.round(x, 6))



def nls_weight_se(res, metrics):
    """P = c + X b 의 시그모이드 적합에서 벤치마크 공간 가중치 w = gamma^T b 의 정규 근사 표준오차.
    공분산 = s^2 (J^T J)^-1 (s^2 = SSE/(n-p)). 높이 b가 경계(0)에 붙으면 그 열을 뺀다."""
    p = res["popt"]; X = res["Xtr"]; y = res["y_train"]
    d = X.shape[1]
    Xc = np.column_stack([np.ones(len(X)), X])
    parametric = len(p) == d + 2
    if parametric:
        beta, bb = p[:-1], p[-1]
        z = Xc @ beta
        s_ = sigmoid(z)
        Jb = ((1 - bb) * s_ * (1 - s_))[:, None] * Xc
        J = np.column_stack([Jb, 1 - s_]) if bb > 1e-6 else Jb
    else:
        beta = p
        s_ = sigmoid(Xc @ beta)
        J = (s_ * (1 - s_))[:, None] * Xc
    n, k = J.shape
    sse = float(np.sum((res["pred_train"] - y) ** 2))
    cov = sse / max(n - k, 1) * np.linalg.inv(J.T @ J)
    C = res["info"]["comps"][:d].T          # T x d
    Cov_b = cov[1:d + 1, 1:d + 1]
    w = C @ beta[1:d + 1]
    se = np.sqrt(np.diag(C @ Cov_b @ C.T))
    return {m: {"w": r3(a), "se": r3(b)} for m, a, b in zip(metrics, w, se)}

# ------------------------------------------------------------------ A. 데이터 점검
allb = pd.read_csv(os.path.join(DATA, "base_llm_benchmark_eval.csv"))
base77 = load_base(prereg=False)          # 77개: 21 계열이 아니라 평가 계열 전부(미공개 FLOPs 계열 포함)
base_all = load_base(prereg=True)
R["A"] = {
    "csv_rows": int(len(allb)),
    "eval_family_models_no_prereg": int(len(base77)),
    "eval_family_models_with_prereg": int(len(base_all)),
    "n_families_no_prereg": int(base77["Model Family"].nunique()),
    "flops_missing_among_77": int(base77["FLOPs (1E21)"].isna().sum()),
    "missing_cells_8bench_77": int(base77[BENCH].isna().sum().sum()),
    "missing_rate_8bench_77": r3(base77[BENCH].isna().sum().sum() / base77[BENCH].size),
    "missing_by_bench_77": {k: int(v) for k, v in base77[BENCH].isna().sum().items()},
    "train_le_84": int((base77["FLOPs (1E21)"] <= 84).sum()),
    "test_gt_84_or_na": int((~(base77["FLOPs (1E21)"] <= 84)).sum()),
    "with_flops_families_models": int(len(load_base(prereg=False, families=WITH_FLOPS_FAMILIES))),
}
# 결측 모델 목록
R["A"]["missing_models"] = {
    b: base77.loc[base77[b].isna(), "Model Family"].value_counts().to_dict() for b in ("HumanEval", "XWinograd", "ARC-C")
}

# ------------------------------------------------------------------ B. PCA (그림 2)
X77 = base77[BENCH].values.astype(float)
X77i, _ = pca_impute(X77)
mu, comps, evr = pca_fit(X77i, 5)
mu_s, comps_s, evr_s = pca_fit((X77i - X77i.mean(0)) / X77i.std(0, ddof=1), 5)


def orient(v):  # 부호: 성분의 합이 양수가 되게
    return v if v.sum() >= 0 else -v


R["B"] = {
    "evr_raw_77": [r3(x) for x in evr],
    "top3_raw": r3(evr[:3].sum()),
    "evr_standardized_77": [r3(x) for x in evr_s],
    "top3_standardized": r3(evr_s[:3].sum()),
    "std_of_benchmarks_raw": {b: r3(s) for b, s in zip(BENCH, X77i.std(0, ddof=1))},
    "pc_weights_raw": {f"PC{i+1}": {b: r3(w) for b, w in zip(BENCH, orient(comps[i]))} for i in range(3)},
    "pc_weights_standardized": {f"PC{i+1}": {b: r3(w) for b, w in zip(BENCH, orient(comps_s[i]))} for i in range(3)},
}
# 학습 47개(FLOPs <= 84)만으로 적합한 PCA
tr47 = base77[base77["FLOPs (1E21)"] <= 84]
X47, _ = pca_impute(tr47[BENCH].values.astype(float))
_, _, evr47 = pca_fit(X47, 5)
R["B"]["evr_raw_train47"] = [r3(x) for x in evr47]
# 계열 하나씩 빼기(결정적): 설명분산과 PC1 방향 코사인
lofo = {}
for f in sorted(base77["Model Family"].unique()):
    sub = base77[base77["Model Family"] != f]
    Xs, _ = pca_impute(sub[BENCH].values.astype(float))
    _, c2, e2 = pca_fit(Xs, 3)
    cos = [abs(float(c2[i] @ comps[i])) for i in range(3)]
    lofo[f] = {"top3": r3(e2[:3].sum()), "pc1": r3(e2[0]), "cos_pc1": r3(cos[0]), "cos_pc2": r3(cos[1]), "cos_pc3": r3(cos[2])}
R["B"]["leave_one_family_out"] = lofo
R["B"]["lofo_min_cos"] = {k: r3(min(v[f"cos_pc{k}"] for v in lofo.values())) for k in (1, 2, 3)}
R["B"]["lofo_top3_range"] = [r3(min(v["top3"] for v in lofo.values())), r3(max(v["top3"] for v in lofo.values()))]
# 열 개수가 8이고 모델이 77개일 때 무작위 정규 자료의 상위 3 성분 설명분산은 닫힌 식이 없으므로 넣지 않는다.
# 벤치마크 상관행렬의 고유값(표준화 PCA)은 위 evr_standardized로 대신한다.
corr = np.corrcoef(X77i.T)
R["B"]["corr_min_offdiag"] = r3(corr[np.triu_indices(8, 1)].min())
R["B"]["corr_mean_offdiag"] = r3(corr[np.triu_indices(8, 1)].mean())

# ------------------------------------------------------------------ C. 계열 안 PC1 대 log FLOPs 선형성 (그림 3)
P1 = pca_transform(X77i, mu, comps)[:, 0]
if comps[0].sum() < 0:
    P1 = -P1
base77 = base77.assign(PC1=P1)
fam12 = ["Llama-2", "Llama", "Qwen1.5", "Qwen", "Falcon", "Pythia", "BLOOM", "GPT-Neo/J", "OPT", "XGLM", "StarCoder", "CodeLlama"]
rows = []
for f in WITH_FLOPS_FAMILIES:
    g = base77[(base77["Model Family"] == f)].dropna(subset=["FLOPs (1E21)"])
    n = len(g)
    if n < 2:
        rows.append({"family": f, "n": n, "in_fig3": f in fam12})
        continue
    lx = np.log10(g["FLOPs (1E21)"].values)
    r2 = float(np.corrcoef(lx, g["PC1"].values)[0, 1] ** 2) if n >= 2 and lx.std() > 0 else None
    # 귀무(관계 없음)에서 R^2 ~ Beta(1/2, (n-2)/2): n=3이면 P(R^2>0.9)=0.2045
    p_null = float(stats.beta.sf(0.9, 0.5, (n - 2) / 2)) if n >= 3 else 1.0
    rows.append({"family": f, "n": n, "in_fig3": f in fam12, "r2": r3(r2), "p_r2_gt_0.9_under_null": r3(p_null),
                 "flops_range_x": r3(g["FLOPs (1E21)"].max() / g["FLOPs (1E21)"].min()),
                 "distinct_data_sizes": int(g["Pretraining Data Size (T)"].nunique())})
R["C"] = {"rows": rows}
f3 = [r for r in rows if r["in_fig3"] and r.get("r2") is not None]
R["C"]["fig3_n_families"] = len(f3)
R["C"]["fig3_n_models"] = int(sum(r["n"] for r in f3))
R["C"]["fig3_r2_gt_0.9"] = int(sum(r["r2"] > 0.9 for r in f3))
R["C"]["fig3_n_eq_2"] = int(sum(r["n"] == 2 for r in f3))
R["C"]["fig3_n_eq_3"] = int(sum(r["n"] == 3 for r in f3))
R["C"]["fig3_n_ge_4"] = int(sum(r["n"] >= 4 for r in f3))
R["C"]["fig3_n_ge_4_r2_gt_0.9"] = int(sum(r["n"] >= 4 and r["r2"] > 0.9 for r in f3))
R["C"]["fig3_min_r2_n_ge_4"] = r3(min((r["r2"] for r in f3 if r["n"] >= 4), default=None))
R["C"]["fig3_min_r2_n_eq_3"] = r3(min((r["r2"] for r in f3 if r["n"] == 3), default=None))
allf = [r for r in rows if r.get("r2") is not None]
R["C"]["all_families_with_flops_ge3"] = len([r for r in allf if r["n"] >= 3])
R["C"]["all_families_r2_gt_0.9_ge3"] = len([r for r in allf if r["n"] >= 3 and r["r2"] > 0.9])
# 같은 계열에서 PC1 대신 단일 벤치마크(MMLU)와 log FLOPs의 R^2 비교
mm = []
for f in fam12:
    g = base77[base77["Model Family"] == f].dropna(subset=["FLOPs (1E21)"])
    if len(g) >= 3:
        mm.append({"family": f, "n": len(g),
                   "r2_mmlu": r3(np.corrcoef(np.log10(g["FLOPs (1E21)"]), g["MMLU"])[0, 1] ** 2),
                   "r2_hellaswag": r3(np.corrcoef(np.log10(g["FLOPs (1E21)"]), g["HellaSwag"])[0, 1] ** 2)})
R["C"]["single_bench_r2"] = mm

# ------------------------------------------------------------------ D. 창발 과제 (그림 4, 표 C.1)
em = pd.read_csv(os.path.join(DATA, "base_llm_emergent_capability_eval.csv"))
pool_all = load_base(prereg=True, families=WITH_FLOPS_FAMILIES).merge(em, on="Model")
pool_no = load_base(prereg=False, families=WITH_FLOPS_FAMILIES).merge(em, on="Model")
TASKS = {
    "word_unscrambling_2_exact_match": ("Word Unscramble", (0.0, 1.0), BENCH, 84, 1000),
    "parsinlu_qa_2_acc": ("Persian QA", (0.25, 1.0), BENCH, 84, 350),
    "arithmetic_3ds_2_acc": ("3-Digit Subtraction", (0.0, 1.0), NONGSM, 22, 2000),
    "arithmetic_2dm_2_acc": ("2-Digit Multiplication", (0.0, 1.0), NONGSM, 22, 2000),
}
PAPER_FIG4 = {  # 그림 4의 MSE_test(FLOPs 기준, 관측 기준)와 MSE_train(FLOPs 기준)
    "word_unscrambling_2_exact_match": {"flops_te": 1.3e-2, "obs_te": 4.0e-3, "flops_tr": 2.6e-4},
    "parsinlu_qa_2_acc": {"flops_te": 2.1e-2, "obs_te": 3.2e-3, "flops_tr": 2.7e-4},
    "arithmetic_3ds_2_acc": {"flops_te": 6.3e-2, "obs_te": 1.3e-2},
    "arithmetic_2dm_2_acc": {"flops_te": 1.2e-1, "obs_te": 9.9e-3},
}
D = {}
for t, (name, yr, met, cut, nq) in TASKS.items():
    ent = {"name": name, "cutoff": cut, "n_questions_assumed": nq, "paper": PAPER_FIG4[t]}
    ytrue = pool_no[t].dropna()
    ent["frac_below_random_plus_5pct_all"] = None
    kinds = {"flops": "flops", "size": "size", "pc1": "pc", "pc2": "pc", "pc3": "pc", "pc4": "pc",
             "bench8_direct": "bench8"}
    for tag, xk in kinds.items():
        K = int(tag[2]) if tag.startswith("pc") else 3
        for prereg in (False, True):
            d = pool_all if prereg else pool_no
            try:
                res = run_task(d, t, yr, met, K, ("flops", cut), x_kind=xk, prereg=prereg)
            except Exception as e:  # 수렴 실패
                ent[f"{tag}_prereg{int(prereg)}"] = {"error": str(e)[:80]}
                continue
            # 논문 그림 4의 MSE_test는 prereg 모델을 '시험'에 합친 값과 같다(아래 matches_fig4 참고): 모든 prereg 모델이
            # 컷오프 위에 있는 경우를 포함해, load_preregistered_models=True 표를 컷오프로 나눈 것과 동일하다.
            ent[f"{tag}_prereg{int(prereg)}"] = {"n_train": res["n_train"], "n_test": res["n_test"], "n_prereg": res["n_prereg"],
                                                 "mse_train": r3(res["mse_train"]), "mse_test": r3(res["mse_test"]),
                                                 "mse_prereg": r3(res.get("mse_prereg")), "n_params": int(len(res["popt"]))}
            if tag == "pc3":
                ent[f"pc3_popt_prereg{int(prereg)}"] = [r3(x) for x in res["popt"]]
    # 그림 4와 같은 설정: 풀에 prereg 모델이 들어 있고 컷오프로만 분할(prereg 별도 처리 없음)
    for tag, xk, K in (("flops", "flops", 3), ("pc3", "pc", 3)):
        res = run_task(pool_all, t, yr, met, K, ("flops", cut), x_kind=xk, prereg=False)
        ent[f"fig4_setup_{tag}"] = {"n_train": res["n_train"], "n_test": res["n_test"], "mse_train": r3(res["mse_train"]),
                                    "mse_test": r3(res["mse_test"])}
    # 단일 벤치마크 하나로 같은 시그모이드 적합(학습 MSE 최소인 벤치마크를 고름)
    singles = {}
    for b in met:
        try:
            res = run_task(pool_all, t, yr, met, 3, ("flops", cut), x_kind=f"bench:{b}", prereg=False)
            singles[b] = {"mse_train": r3(res["mse_train"]), "mse_test": r3(res["mse_test"])}
        except Exception as e:
            singles[b] = {"error": str(e)[:60]}
    ent["single_bench_fig4_setup"] = singles
    ok = {b: v for b, v in singles.items() if "mse_train" in v}
    bb = min(ok, key=lambda b: ok[b]["mse_train"])
    ent["best_single_by_train"] = {"bench": bb, **ok[bb]}
    ent["best_single_by_test_oracle"] = {"bench": min(ok, key=lambda b: ok[b]["mse_test"]), "mse_test": min(v["mse_test"] for v in ok.values())}
    # 상수 예측(학습 평균) 기준과 표본 잡음 바닥
    res = run_task(pool_all, t, yr, met, 3, ("flops", cut), x_kind="pc", prereg=False)
    ytr, yte = res["y_train"], res["y_test"]
    ent["const_baseline_mse_test"] = r3(np.mean((yte - ytr.mean()) ** 2))
    p_te = yte * (yr[1] - yr[0]) + yr[0]
    floor = np.mean(p_te * (1 - p_te) / nq) / (yr[1] - yr[0]) ** 2
    ent["noise_floor_mse_binomial"] = r3(floor)
    # 학습 모델 중 무작위 수준 +5%p(정규화 0.05) 초과 개수와 시험 모델 중 같은 개수
    ent["n_train_above_0.05"] = int((ytr > 0.05).sum())
    ent["n_train_above_0.10"] = int((ytr > 0.10).sum())
    ent["n_test_above_0.05"] = int((yte > 0.05).sum())
    ent["max_train_y"] = r3(ytr.max())
    ent["min_test_y"] = r3(yte.min())
    # 쌍 비교(그림 4 설정): 모델별 제곱오차 차이 FLOPs - PC3, 대응 t 검정과 부호 검정
    rf = run_task(pool_all, t, yr, met, 3, ("flops", cut), x_kind="flops", prereg=False)
    rp = res
    common = [m for m in rp["models_test"] if m in set(rf["models_test"])]
    ef = {m: (a - b) ** 2 for m, a, b in zip(rf["models_test"], rf["pred_test"], rf["y_test"])}
    ep = {m: (a - b) ** 2 for m, a, b in zip(rp["models_test"], rp["pred_test"], rp["y_test"])}
    diff = np.array([ef[m] - ep[m] for m in common])
    n = len(diff)
    tt = stats.ttest_1samp(diff, 0.0)
    wins = int((diff > 0).sum())
    ent["paired_flops_minus_pc3"] = {"n": n, "mean_diff": r3(diff.mean()), "t": r3(tt.statistic), "p_t": r3(tt.pvalue),
                                     "pc3_better_in": wins, "sign_test_p": r3(stats.binomtest(wins, n, 0.5).pvalue),
                                     "wilcoxon_p": r3(stats.wilcoxon(diff).pvalue)}
    # 가장 큰 오차 모델
    ent["worst_flops"] = sorted(((r3(v), m) for m, v in ef.items()), reverse=True)[:3]
    ent["worst_pc3"] = sorted(((r3(v), m) for m, v in ep.items()), reverse=True)[:3]
    D[t] = ent
R["D"] = D

# ------------------------------------------------------------------ E. 페르시아 QA 식별성: PC3 계수를 고정하고 나머지를 다시 적합
t = "parsinlu_qa_2_acc"
res = run_task(pool_all, t, (0.25, 1.0), BENCH, 3, ("flops", 84), x_kind="pc")
Xtr, Xte, ytr, yte = res["Xtr"], res["Xte"], res["y_train"], res["y_test"]
Xc = lambda X: np.column_stack([np.ones(len(X)), X])
prof = []
for c3 in np.round(np.arange(-3.0, 3.01, 0.5), 2):
    def f(q, c3=c3):
        p = np.array([q[0], q[1], q[2], c3])
        return 0.5 * np.sum((sigmoid(Xc(Xtr) @ p) - ytr) ** 2)
    best = None
    for q0 in ([-5, -3, -3], [-5, 3, 3], [-5, -3, 3], [-5, 3, -3]):
        rr = minimize(f, q0, method="BFGS")
        if best is None or rr.fun < best.fun:
            best = rr
    p = np.array([best.x[0], best.x[1], best.x[2], c3])
    prof.append({"pc3_coef": float(c3), "train_sse": r3(2 * best.fun), "test_mse": r3(np.mean((sigmoid(Xc(Xte) @ p) - yte) ** 2)),
                 "pc1": r3(best.x[1]), "pc2": r3(best.x[2])})
R["E"] = {"profile": prof, "bfgs_solution": [r3(x) for x in res["popt"]], "n_train": res["n_train"],
          "n_test": res["n_test"], "n_train_above_0.05": int((ytr > 0.05).sum()),
          "paper_table_c1_coef": {"PC1": 2.86, "PC2": 3.18, "PC3": -0.19, "const": -5.26}}
sse = [p["train_sse"] for p in prof]
R["E"]["sse_range"] = [min(sse), max(sse)]
R["E"]["test_mse_range_when_sse_within_1pct"] = [r3(min(p["test_mse"] for p in prof if p["train_sse"] <= min(sse) * 1.01)),
                                                r3(max(p["test_mse"] for p in prof if p["train_sse"] <= min(sse) * 1.01))]
R["E"]["pc3_coef_within_1pct"] = [min(p["pc3_coef"] for p in prof if p["train_sse"] <= min(sse) * 1.01),
                                  max(p["pc3_coef"] for p in prof if p["train_sse"] <= min(sse) * 1.01)]

# ------------------------------------------------------------------ F. 표 C.1 일관성: PC 가중치를 벤치마크 가중치로 옮기기
G = {}
for t, name in (("word_unscrambling_2_exact_match", "Word Unscramble"), ("arithmetic_3ds_2_acc", "3-Digit Subtraction")):
    nm, yr, met, cut, _ = TASKS[t]
    res = run_task(pool_all, t, yr, met, 3, ("flops", cut), x_kind="pc")
    info = res["info"]
    beta = res["popt"][1:]
    wb = info["comps"][:3].T @ beta
    cb = res["popt"][0] - info["mu"] @ wb
    G[t] = {"pc_coef": [r3(x) for x in res["popt"]], "bench_weights": {b: r3(w) for b, w in zip(met, wb)}, "bench_const": r3(cb)}
R["F"] = G
R["F"]["paper_word_unscramble_bench"] = {"MMLU": 1.02, "ARC-C": 3.02, "HellaSwag": 5.73, "Winograd": 2.44, "TruthfulQA": -1.06,
                                          "GSM8K": 1.21, "XWinograd": 2.48, "HumanEval": -0.08, "const": -12.28}
R["F"]["paper_3ds_bench"] = {"MMLU": 2.17, "ARC-C": 2.32, "HellaSwag": -3.44, "Winograd": -7.96, "TruthfulQA": 0.65,
                             "XWinograd": 34.27, "HumanEval": 20.39, "const": -20.99}

# ------------------------------------------------------------------ G. 등가 FLOPs 변환 (기준 가족 Llama-2, 점 몇 개로 적합하는가)
H = {}
for t in ("word_unscrambling_2_exact_match", "parsinlu_qa_2_acc", "arithmetic_3ds_2_acc", "arithmetic_2dm_2_acc"):
    nm, yr, met, cut, _ = TASKS[t]
    res = run_task(pool_all, t, yr, met, 3, ("flops", cut), x_kind="pc")
    info, beta = res["info"], res["popt"]
    allm = pd.concat([res["train_df"], res["test_df"]])
    Xa = allm[met].values.astype(float)
    # 저자 코드는 학습에서 맞춘 보정으로 시험을 처리한다. 여기서는 Llama-2 세 모델의 P를 직접 계산한다.
    Xtr_raw = res["train_df"][met].values.astype(float)
    Xi, Xt = pca_impute(Xtr_raw, res["test_df"][met].values.astype(float))
    alld = pd.concat([res["train_df"], res["test_df"]])
    Pall = (pca_transform(np.vstack([Xi, Xt]), info["mu"], info["comps"])[:, :3] @ beta[1:]) + beta[0]
    mask = (alld["Model Family"] == "Llama-2").values
    lx = np.log10(alld.loc[mask, "FLOPs (1E21)"].values)
    w, b = np.polyfit(lx, Pall[mask], 1)
    H[t] = {"w": r3(w), "b": r3(b), "n_ref_points": int(mask.sum()), "ref_models": list(alld.loc[mask, "Model"]),
            "r2_ref": r3(np.corrcoef(lx, Pall[mask])[0, 1] ** 2)}
R["G"] = H
R["G"]["paper"] = {"word_unscrambling_2_exact_match": [2.00, -6.11], "parsinlu_qa_2_acc": [2.32, -8.43],
                   "arithmetic_3ds_2_acc": [5.50, -8.92], "arithmetic_2dm_2_acc": [2.22, -4.45]}

# ------------------------------------------------------------------ H. 에이전트 (그림 5)
ins = load_instruct()
ag = pd.read_csv(os.path.join(DATA, "instruct_llm_agent_eval.csv"))
di = ins.merge(ag, on="Model")
AG = {}
for name, col, yr, scale in (("AgentBench", "ABench-OA", (0.0, 10.0), 1.0), ("AgentBoard", "ABoard-Avg_SR", (0.0, 1.0), 0.01)):
    dd = di[di[col].notna()].copy()
    dd["Y"] = dd[col] * scale
    ent = {"n_models": int(len(dd)), "paper": {"AgentBench": {"mse_train": 3.7e-4, "mse_test": 2.2e-4},
                                                "AgentBoard": {"mse_train": 2.9e-4, "mse_test": 3.6e-3}}[name]}
    miss = dd[INSTRUCT_BENCH].isna().sum(1)
    ent["missing_cells_total"] = int(dd[INSTRUCT_BENCH].isna().sum().sum())
    ent["missing_rate"] = r3(dd[INSTRUCT_BENCH].isna().sum().sum() / dd[INSTRUCT_BENCH].size)
    ent["models_with_missing"] = {m: int(k) for m, k in zip(dd["Model"], miss) if k > 0}
    ent["by_K"] = {}
    for K in (1, 2, 3, 4):
        res = run_task(dd, "Y", yr if name == "AgentBench" else (0, 1), INSTRUCT_BENCH, K, ("rank", 0.1), parametric=True)
        ent["by_K"][K] = {"n_train": res["n_train"], "n_test": res["n_test"], "n_params": int(len(res["popt"])),
                          "mse_train": r3(res["mse_train"]), "mse_test": r3(res["mse_test"]),
                          "test_models": list(res["models_test"]),
                          "pred_test_norm": [r3(x) for x in res["pred_test"]], "y_test_norm": [r3(x) for x in res["y_test"]]}
        if K == 3:
            ent["popt_K3"] = [r3(x) for x in res["popt"]]
            beta = res["popt"][1:4]
            ent["bench_weights_K3_abs_sign"] = {b: r3(w) for b, w in zip(INSTRUCT_BENCH, res["info"]["comps"][:3].T @ beta)}
    # 단일 벤치마크(HumanEval, MMLU)로 같은 시그모이드
    ent["single_bench"] = {}
    for b in ("HumanEval", "MMLU", "GSM8K"):
        res = run_task(dd, "Y", yr if name == "AgentBench" else (0, 1), INSTRUCT_BENCH, 3, ("rank", 0.1), parametric=True, x_kind=f"bench:{b}")
        ent["single_bench"][b] = {"mse_train": r3(res["mse_train"]), "mse_test": r3(res["mse_test"]),
                                  "pred": [r3(x) for x in res["pred_test"]], "y": [r3(x) for x in res["y_test"]]}
    # 시험 모델 중 같은 벤치마크로 보정(결측 보정)된 칸 수
    top = dd.sort_values("Y", ascending=False).head(int(0.1 * len(dd)))
    ent["heldout_missing_cells"] = {m: int(k) for m, k in zip(top["Model"], top[INSTRUCT_BENCH].isna().sum(1))}
    ent["heldout_benchmark_rows"] = {m: {b: r3(v) for b, v in zip(INSTRUCT_BENCH, row)} for m, row in zip(top["Model"], top[INSTRUCT_BENCH].values)}
    ycol = "Y" if name == "AgentBench" else "Y"
    yrg = yr if name == "AgentBench" else (0, 1)
    resK3 = run_task(dd, "Y", yrg, INSTRUCT_BENCH, 3, ("rank", 0.1), parametric=True)
    ent["max_train_y"] = r3(resK3["y_train"].max())
    ent["min_test_y"] = r3(resK3["y_test"].min())
    ent["train_models_sorted_top5"] = [(m, r3(v)) for m, v in sorted(zip(resK3["models_train"], resK3["y_train"]), key=lambda t: -t[1])[:5]]
    # 가중치 beta^T gamma의 정규 근사 표준오차 (J^T J 역행렬, 경계에 붙은 b는 제외)
    ent["bench_weight_se_K3"] = nls_weight_se(resK3, INSTRUCT_BENCH)
    # 시험 비율을 바꾼 민감도: 상위 10%, 20%, 30%를 시험으로
    sens = {}
    for tl in (0.1, 0.2, 0.3):
        row = {}
        for tag, K, xk in (("pc1", 1, "pc"), ("pc2", 2, "pc"), ("pc3", 3, "pc"), ("MMLU", 3, "bench:MMLU"), ("HumanEval", 3, "bench:HumanEval")):
            try:
                rs = run_task(dd, "Y", yrg, INSTRUCT_BENCH, K, ("rank", tl), parametric=True, x_kind=xk)
                row[tag] = {"n_test": rs["n_test"], "mse_test": r3(rs["mse_test"])}
            except Exception as e:
                row[tag] = {"error": str(e)[:50]}
        sens[str(tl)] = row
    ent["test_fraction_sensitivity"] = sens
    # 하나 빼기 교차검증(LOO): 시험 한 모델의 보정·PCA·적합을 나머지로만 한다
    loo = {}
    for tag, K, xk in (("pc1", 1, "pc"), ("pc2", 2, "pc"), ("pc3", 3, "pc"), ("pc4", 4, "pc"), ("MMLU", 3, "bench:MMLU"), ("HumanEval", 3, "bench:HumanEval"), ("GSM8K", 3, "bench:GSM8K")):
        errs = []
        for i in range(len(dd)):
            tr_i = dd.drop(dd.index[i]); te_i = dd.iloc[[i]]
            Ptr, Pte = None, None
            tr_i = tr_i.copy(); te_i = te_i.copy()
            ytr_i = minmax(tr_i["Y"].values, *yrg); yte_i = minmax(te_i["Y"].values, *yrg)
            try:
                if xk == "pc":
                    Ptr, Pte, _ = build_features(tr_i, te_i, INSTRUCT_BENCH, K)
                else:
                    c = xk.split(":")[1]
                    Ptr, Pte = tr_i[[c]].values.astype(float), te_i[[c]].values.astype(float)
                    if np.isnan(np.r_[Ptr.ravel(), Pte.ravel()]).any():
                        Ptr, Pte, _ = build_features(tr_i, te_i, INSTRUCT_BENCH, 7, impute=True)
                        j = INSTRUCT_BENCH.index(c)
                        Xa, Xb = pca_impute(tr_i[INSTRUCT_BENCH].values.astype(float), te_i[INSTRUCT_BENCH].values.astype(float))
                        Ptr, Pte = Xa[:, [j]], Xb[:, [j]]
                p, pred = fit_sigmoid_ols(Ptr, ytr_i, parametric=True)
                errs.append(float((pred(Pte)[0] - yte_i[0]) ** 2))
            except Exception:
                errs.append(np.nan)
        e = np.array(errs)
        loo[tag] = {"mse": r3(np.nanmean(e)), "median_se": r3(np.nanmedian(e)), "n_fail": int(np.isnan(e).sum()),
                    "worst": sorted(((r3(v), m) for v, m in zip(e, dd["Model"]) if not np.isnan(v)), reverse=True)[:2]}
    ent["loo"] = loo
    AG[name] = ent
R["H"] = AG

# ------------------------------------------------------------------ I. 사후 학습 기법 (그림 6, C.5, 표 C.1)
pt = pd.read_csv(os.path.join(DATA, "base_llm_post_training_eval.csv"))
GS = {"Naive": "gsm8k_5_exact_match,flexible-extract", "CoT": "gsm8k_cot_8_exact_match,flexible-extract",
      "CoT+SC5": "gsm8k_cot_self_consistency_8_exact_match,maj@5-flexible-extract",
      "CoT+1sample": "gsm8k_cot_self_consistency_8_exact_match,score-first-flexible-extract"}
PAPER_C5 = {"Naive": {"flops_tr": 4.6e-4, "flops_te": 8.9e-3, "obs_tr": 4.6e-5, "obs_te": 2.6e-3},
            "CoT": {"flops_tr": 1.4e-2, "flops_te": 4.5e-2, "obs_tr": 3.1e-3, "obs_te": 6.0e-3},
            "CoT+SC5": {"flops_tr": 1.5e-2, "flops_te": 4.6e-2, "obs_tr": 2.9e-3, "obs_te": 6.4e-3}}
pool_pt_all = load_base(prereg=True).merge(pt[["Model"] + list(GS.values())], on="Model")
pool_pt_no = load_base(prereg=False).merge(pt[["Model"] + list(GS.values())], on="Model")
PT = {"n_pool_no": int(len(pool_pt_no)), "n_pool_all": int(len(pool_pt_all))}
for k, col in GS.items():
    ent = {"paper": PAPER_C5.get(k)}
    for xk in ("flops", "pc"):
        res = run_task(pool_pt_all, col, (0.0, 1.0), NONGSM, 3, ("flops", 84), parametric=True, x_kind=xk, prereg=True)
        ent[xk] = {"n_train": res["n_train"], "n_test_old": res["n_test"], "n_prereg": res["n_prereg"], "n_params": int(len(res["popt"])),
                   "mse_train": r3(res["mse_train"]), "mse_test_all": r3(res["mse_test"]),
                   "mse_test_old": r3(res.get("mse_test_old")), "mse_prereg": r3(res.get("mse_prereg"))}
        if xk == "pc":
            ent["popt"] = [r3(x) for x in res["popt"]]
            ent["bench_weights"] = nls_weight_se(res, NONGSM)
            ent["_res"] = res
    ent["gsm8k_noise_floor_mse"] = r3(np.mean(pool_pt_all[col].clip(0, 1) * (1 - pool_pt_all[col].clip(0, 1)) / 1319))
    PT[k] = ent
# CoT 이득과 SC 이득(시험 모델 + prereg 모델 평균)
def dd_(k):
    r = PT[k]["_res"]
    return dict(zip(r["models_test"], r["y_test"]))
mN, mC, mS = dd_("Naive"), dd_("CoT"), dd_("CoT+SC5")
com = [m for m in mN if m in mC and m in mS]
gC = np.array([mC[m] - mN[m] for m in com]); gS = np.array([mS[m] - mC[m] for m in com])
PT["test_n_common"] = len(com)
PT["test_gain_CoT_over_naive_mean"] = r3(gC.mean()); PT["cot_gain_se"] = r3(gC.std(ddof=1) / np.sqrt(len(gC)))
PT["test_gain_SC_over_CoT_mean"] = r3(gS.mean()); PT["sc_gain_se"] = r3(gS.std(ddof=1) / np.sqrt(len(gS)))
PT["gsm8k_questions"] = 1319
for k in list(PT):
    if isinstance(PT[k], dict) and "_res" in PT[k]:
        PT[k].pop("_res")
R["I"] = PT

# Fig. 6b의 가중치 변형: K=2, 전체 77개 모델(컷오프 없음, prereg 풀 제외)로 적합한 것이 그림 6b와 같은지 확인
FIG6B = {"Naive": [2.13, 1.31, 1.15, 0.82, 0.53, 0.83, 2.34], "CoT": [2.90, 1.36, 0.74, 0.70, 0.91, 0.89, 3.68],
         "CoT+SC5": [3.25, 1.45, 0.68, 0.72, 1.05, 0.96, 4.24]}
TABLE_C1 = {"Naive": [1.53, 1.30, 1.22, 0.75, 0.16, 0.13, 1.92], "CoT": [5.03, 2.04, -0.10, 0.96, 1.75, -2.39, 2.58],
            "CoT+SC5": [5.58, 2.27, -0.08, 1.11, 1.97, -2.78, 2.45]}
V = {}
for k in ("Naive", "CoT", "CoT+SC5"):
    col = GS[k]
    d = pool_pt_no.copy(); d["_y"] = d[col]; d = d.dropna(subset=["_y"])
    out = {}
    for tag, K, tr in (("K2_all_models", 2, d), ("K3_cut84", 3, d[d["FLOPs (1E21)"] <= 84])):
        Ptr, _, info = build_features(tr, None, NONGSM, K)
        p, _ = fit_sigmoid_ols(Ptr, tr["_y"].values, parametric=True)
        w = info["comps"][:K].T @ p[1:1 + K]
        out[tag] = {"w": [r3(x) for x in w], "n_train": int(len(tr))}
    out["fig6b"] = FIG6B[k]
    out["table_c1"] = TABLE_C1[k]
    out["max_abs_diff_K2_all_vs_fig6b"] = r3(np.max(np.abs(np.array(out["K2_all_models"]["w"]) - np.array(FIG6B[k]))))
    out["max_abs_diff_K3_cut_vs_tableC1"] = r3(np.max(np.abs(np.array(out["K3_cut84"]["w"]) - np.array(TABLE_C1[k]))))
    out["max_abs_diff_K3_cut_vs_fig6b"] = r3(np.max(np.abs(np.array(out["K3_cut84"]["w"]) - np.array(FIG6B[k]))))
    V[k] = out
R["I"]["fig6b_check"] = V

# ------------------------------------------------------------------ J. 결과 저장
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "obs_checks_results.json"), "w") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("saved")
