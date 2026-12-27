"""Observational scaling laws (arXiv:2405.10938) 재구현: numpy/scipy/pandas만 사용.

저자 코드(ryoungj/ObsScaling, utils/data.py, utils/plot.py)를 정적으로 읽고 같은 절차를 다시 짠 것이다.
공식 코드는 실행하지 않았다. 데이터는 저자 저장소의 eval_results/*.csv를 data/에 받아 쓴다.
"""
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize, curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

BENCH = ["MMLU", "ARC-C", "HellaSwag", "Winograd", "TruthfulQA", "GSM8K", "XWinograd", "HumanEval"]
NONGSM = ["MMLU", "ARC-C", "HellaSwag", "Winograd", "TruthfulQA", "XWinograd", "HumanEval"]
INSTRUCT_BENCH = ["MMLU", "ARC-C", "HellaSwag", "Winogrande", "TruthfulQA", "GSM8K", "HumanEval"]

FAMILY_MAP_ORDER = [  # EVAL_BASE_MODEL_FAMILIES (utils/constants.py)
    "Llama-2", "Llama", "Llama-3", "Llama-3.1", "Qwen2", "Qwen1.5", "Qwen", "Mistral", "Mixtral", "Yi", "Yi-1.5",
    "Gemma", "Gemma-2", "Falcon", "Phi", "Pythia", "BLOOM", "GPT-Neo/J", "OPT", "MPT", "XGLM", "CodeLlama",
    "StarCoder", "StarCoder2", "DeepSeek-Coder", "DeepSeek-V2", "DeepSeek-Coder-V2", "Jamba",
]
EVAL_FAMILIES = FAMILY_MAP_ORDER
WITH_FLOPS_FAMILIES = [f for f in EVAL_FAMILIES if f not in ("Mistral", "Mixtral", "Qwen2")]

PREREG_MODELS = [
    "meta-llama/Meta-Llama-3.1-405B-FP8", "meta-llama/Meta-Llama-3.1-70B", "meta-llama/Meta-Llama-3.1-8B",
    "Qwen/Qwen1.5-110B", "Qwen/Qwen2-72B", "Qwen/Qwen2-57B-A14B", "Qwen/Qwen2-7B", "Qwen/Qwen2-1.5B",
    "Qwen/Qwen2-0.5B", "deepseek-ai/DeepSeek-V2", "deepseek-ai/DeepSeek-Coder-V2-Base", "google/gemma-2-27b",
    "google/gemma-2-9b", "google/gemma-2-2b", "mistralai/Mixtral-8x22B-v0.1", "mistralai/Mistral-Nemo-Base-2407",
    "01-ai/Yi-1.5-34B", "01-ai/Yi-1.5-9B", "01-ai/Yi-1.5-6B", "ai21labs/Jamba-v0.1",
]


def load_base(prereg=False, families=None):
    d = pd.read_csv(os.path.join(DATA, "base_llm_benchmark_eval.csv"))
    d = d[d["Model Family"].isin(EVAL_FAMILIES)]
    if not prereg:
        d = d[~d["Model"].isin(PREREG_MODELS)]
    if families is not None:
        d = d[d["Model Family"].isin(families)]
    return d.reset_index(drop=True)


def load_instruct():
    return pd.read_csv(os.path.join(DATA, "instruct_llm_benchmark_eval.csv"))


# ---------------- PCA와 결측 보정 ----------------
def pca_fit(X, k):
    """중심화 후 SVD. 표준화하지 않는다(저자 설정 standardize=False). 반환: mean, components(k x T), 설명분산비."""
    mu = X.mean(0)
    Xc = X - mu
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = s ** 2 / (len(X) - 1)
    return mu, Vt[:k], var / var.sum()


def pca_transform(X, mu, comps):
    return (X - mu) @ comps.T


def pca_impute(train, test=None, n_components=1, max_iter=1000, tol=1e-4, boundary=(0.0, 1.0)):
    """utils/data.py pca_impute와 같은 절차: 학습 평균·표준편차로 표준화, 평균 보정 후 PCA(K=1)로 반복."""
    mu_s = np.nanmean(train, 0)
    sd_s = np.nanstd(train, 0)
    Z = (train - mu_s) / sd_s
    miss = np.isnan(Z)
    Zi = np.where(miss, 0.0, Z)  # 표준화한 열의 평균은 0이므로 평균 보정 = 0
    for _ in range(max_iter):
        mu, comps, _ = pca_fit(Zi, n_components)
        inv = pca_transform(Zi, mu, comps) @ comps + mu
        if np.allclose(Zi, inv, atol=tol):
            break
        Zi[miss] = inv[miss]
    out = np.clip(Zi * sd_s + mu_s, *boundary)
    out_test = None
    if test is not None:
        Zt = (test - mu_s) / sd_s
        mt = np.isnan(Zt)
        Zti = np.where(mt, 0.0, Zt)
        for _ in range(max_iter):
            inv = pca_transform(Zti, mu, comps) @ comps + mu
            if np.allclose(Zti, inv, atol=tol):
                break
            Zti[mt] = inv[mt]
        out_test = np.clip(Zti * sd_s + mu_s, *boundary)
    return out, out_test


# ---------------- 회귀 ----------------
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fit_sigmoid_ols(X, y, parametric=False, width=0.2):
    """y = sigmoid(c + X w) 또는 (1-b) sigmoid(.) + b (b in [0, width]). 반환 (popt, predict)."""
    Xc = np.column_stack([np.ones(len(X)), X])
    d = Xc.shape[1]
    if not parametric:
        p0 = np.concatenate([[0.0], np.full(d - 1, 3e-2)])
        # robust(Huber delta=1) 경로와 같은 BFGS. y와 예측이 [0,1]이라 |잔차|<=1이고 손실은 0.5*잔차^2이다.
        f = lambda p: 0.5 * np.sum((sigmoid(Xc @ p) - y) ** 2)
        r = minimize(f, p0, method="BFGS")
        p = r.x
        return p, (lambda Xn: sigmoid(np.column_stack([np.ones(len(Xn)), Xn]) @ p))
    p0 = np.concatenate([[0.0], np.full(d - 1, 3e-2), [0.0]])
    func = lambda Xm, *p: (1 - p[-1]) * sigmoid(Xm @ np.array(p[:-1])) + p[-1]
    lo = [-np.inf] * d + [0.0]
    hi = [np.inf] * d + [width]
    popt, _ = curve_fit(func, Xc, y, p0=p0, maxfev=10000, bounds=(lo, hi))
    return popt, (lambda Xn: func(np.column_stack([np.ones(len(Xn)), Xn]), *popt))


def minmax(y, lo, hi):
    return (y - lo) / (hi - lo)


def build_features(train, test, metrics, n_pc=3, standardize_pca=False, impute=True):
    """학습에서만 적합한 보정·PCA를 시험에 적용. 반환: (Ptr, Pte, info)."""
    Xtr = train[metrics].values.astype(float)
    Xte = test[metrics].values.astype(float) if test is not None and len(test) else None
    if impute:
        Xtr, Xte = pca_impute(Xtr, Xte, n_components=1)
    if standardize_pca:
        m, s = Xtr.mean(0), Xtr.std(0, ddof=1)
        Xtr_p = (Xtr - m) / s
        Xte_p = (Xte - m) / s if Xte is not None else None
    else:
        Xtr_p, Xte_p = Xtr, Xte
    mu, comps, evr = pca_fit(Xtr_p, 5)
    Ptr = pca_transform(Xtr_p, mu, comps)[:, :n_pc]
    Pte = pca_transform(Xte_p, mu, comps)[:, :n_pc] if Xte_p is not None else None
    return Ptr, Pte, {"mu": mu, "comps": comps, "evr": evr}


def run_task(df, ymet, yrange, metrics, n_pc, split, parametric=False, x_kind="pc", prereg=False,
             standardize_pca=False):
    """한 과제의 학습·시험 분할, 적합, MSE. split=('flops', cutoff) 또는 ('rank', test_limit).
    x_kind: 'pc' | 'flops' | 'size' | 'bench:<이름>'(단일 벤치마크) | 'bench8'(벤치마크 전부 직접)."""
    d = df.copy()
    d["_y"] = minmax(d[ymet], *yrange)
    d = d.dropna(subset=["_y"])
    pr = d[d["Model"].isin(PREREG_MODELS)] if prereg else d.iloc[:0]
    d = d[~d["Model"].isin(PREREG_MODELS)] if prereg else d
    if split[0] == "flops":
        tr = d[d["FLOPs (1E21)"] <= split[1]]
        te = d[~(d["FLOPs (1E21)"] <= split[1])]
    else:  # rank: 상위 test_limit 비율을 시험으로
        nt = int(split[1] * len(d))
        ds = d.sort_values("_y", ascending=False, na_position="first")
        te, tr = ds.iloc[:nt], ds.iloc[nt:]
    if x_kind in ("flops", "size"):
        col = "FLOPs (1E21)" if x_kind == "flops" else "Model Size (B)"
        tr, te, pr = tr.dropna(subset=[col]), te.dropna(subset=[col]), pr.dropna(subset=[col])
    te_all = pd.concat([te, pr])
    out = {"n_train": len(tr), "n_test": len(te), "n_prereg": len(pr)}
    ytr = tr["_y"].values
    if x_kind in ("flops", "size"):
        col = "FLOPs (1E21)" if x_kind == "flops" else "Model Size (B)"
        Xtr = np.log(tr[[col]].values)
        Xte = np.log(te_all[[col]].values)
        info = None
    elif x_kind.startswith("bench"):
        cols = metrics if x_kind == "bench8" else [x_kind.split(":")[1]]
        Xa, Xb = tr[cols].values.astype(float), te_all[cols].values.astype(float)
        Xa, Xb = pca_impute(Xa, Xb, n_components=1) if np.isnan(np.r_[Xa, Xb]).any() else (Xa, Xb)
        Xtr, Xte, info = Xa, Xb, None
    else:
        Xtr, Xte, info = build_features(tr, te_all, metrics, n_pc, standardize_pca)
    p, pred = fit_sigmoid_ols(Xtr, ytr, parametric=parametric)
    ptr, pte = pred(Xtr), pred(Xte)
    yte = te_all["_y"].values
    out.update(popt=p, info=info, mse_train=float(np.mean((ptr - ytr) ** 2)),
               mse_test=float(np.mean((pte - yte[: len(pte)]) ** 2)) if len(pte) else None,
               pred_test=pte, y_test=yte, models_test=te_all["Model"].values, y_train=ytr, pred_train=ptr,
               models_train=tr["Model"].values, Xtr=Xtr, Xte=Xte, train_df=tr, test_df=te_all)
    npre = out["n_prereg"]
    if npre:
        out["mse_prereg"] = float(np.mean((pte[-npre:] - yte[-npre:]) ** 2))
        out["mse_test_old"] = float(np.mean((pte[:-npre] - yte[:-npre]) ** 2))
        out["mse_test_all"] = out["mse_test"]
    return out


