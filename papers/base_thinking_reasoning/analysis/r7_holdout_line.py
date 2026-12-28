"""R7: 보류 혼합 회복률 -> 벤치마크 회복률 예측선 (base_thinking_checks_results.json만 읽는다, 재계산 전용).

실행: python3 analysis/r7_holdout_line.py
"""
import json, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
d = json.load(open(HERE / "base_thinking_checks_results.json"))
sel = d["holdout_selection"]; prec = d["pair_mean_rec"]
ks = list(sel)

def mean(x): return sum(x) / len(x)
def ols(x, y):
    mx, my = mean(x), mean(y)
    sxx = sum((a - mx) ** 2 for a in x); sxy = sum((a - mx) * (b - my) for a, b in zip(x, y)); syy = sum((b - my) ** 2 for b in y)
    b = sxy / sxx; a = my - b * mx
    r = sxy / math.sqrt(sxx * syy)
    return a, b, r
def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]: j += 1
        for t in range(i, j + 1): r[o[t]] = (i + j) / 2 + 1
        i = j + 1
    return r
def spearman(x, y): return ols(rank(x), rank(y))[2]

def fit(keys, xkey, ykey_fn, label):
    x = [sel[k][xkey] for k in keys]; y = [ykey_fn(k) for k in keys]
    a, b, r = ols(x, y)
    res = [yy - (a + b * xx) for xx, yy in zip(x, y)]
    rmse = math.sqrt(sum(e * e for e in res) / len(res))
    loo = []
    for i, k in enumerate(keys):
        xs = x[:i] + x[i + 1:]; ys = y[:i] + y[i + 1:]
        a2, b2, _ = ols(xs, ys)
        loo.append({"pair": k, "pred": a2 + b2 * x[i], "actual": y[i], "err": y[i] - (a2 + b2 * x[i])})
    loo_rmse = math.sqrt(sum(e["err"] ** 2 for e in loo) / len(loo))
    n = len(x); df = n - 2
    s2 = sum(e * e for e in res) / df
    sxx = sum((a_ - mean(x)) ** 2 for a_ in x)
    return {"label": label, "n": n, "intercept": a, "slope": b, "pearson_r": r, "r2": r * r, "spearman": spearman(x, y),
            "slope_se": math.sqrt(s2 / sxx), "rmse_in_sample": rmse, "loo_rmse": loo_rmse,
            "residuals": {k: e for k, e in zip(keys, res)}, "loo": loo}

# 벤치마크 쪽 y: 쌍 평균 회복률(3개 벤치마크 평균, 표 1)
R = {}
y_pair = lambda k: prec[k]
R["selected_vs_pairmeanrec_9"] = fit(ks, "selected", y_pair, "보류 선택값 -> 쌍 평균 회복률, 9쌍")
R["runmean_vs_pairmeanrec_9"] = fit(ks, "mean", y_pair, "보류 3회 평균 -> 쌍 평균 회복률, 9쌍")
k8 = [k for k in ks if k != "qwq-32b"]
R["selected_vs_pairmeanrec_8_noMIX"] = fit(k8, "selected", y_pair, "보류 선택값 -> 쌍 평균 회복률, QwQ 제외 8쌍")
# 집단 내부: 집단 효과를 빼면 순위가 남는가
for g in ("RL", "SFT"):
    kk = [k for k in ks if sel[k]["group"] == g]
    x = [sel[k]["selected"] for k in kk]; y = [prec[k] for k in kk]
    R[f"within_{g}"] = {"pairs": kk, "n": len(kk), "spearman": spearman(x, y), "pearson": ols(x, y)[2], "slope": ols(x, y)[1]}
# 벤치마크별(GSM8K, MATH500, Hendrycks) 회복률
cells = d["cells"]
for ds in ("GSM8K", "MATH500", "Hendrycks"):
    yy = {c["pair"]: c["rec_printed"] for c in cells if c["ds"] == ds}
    R[f"selected_vs_{ds}_rec"] = fit(ks, "selected", lambda k, yy=yy: yy[k], f"보류 선택값 -> {ds} 회복률, 9쌍")
# 예측선으로 본 대조: 보류 0%에서의 벤치마크 회복률(절편), 보류 100%에서
a = R["selected_vs_pairmeanrec_9"]
R["reading"] = {"pred_at_holdout_0": a["intercept"], "pred_at_holdout_50": a["intercept"] + 50 * a["slope"], "pred_at_holdout_100": a["intercept"] + 100 * a["slope"]}
json.dump(R, open(HERE / "r7_holdout_line_results.json", "w"), ensure_ascii=False, indent=1)
for k in ("selected_vs_pairmeanrec_9", "runmean_vs_pairmeanrec_9", "selected_vs_pairmeanrec_8_noMIX"):
    v = R[k]; print(k, {q: round(v[q], 3) for q in ("intercept", "slope", "pearson_r", "spearman", "slope_se", "rmse_in_sample", "loo_rmse")})
    print("  res", {p: round(e, 1) for p, e in v["residuals"].items()})
for k in ("within_RL", "within_SFT", "selected_vs_GSM8K_rec", "selected_vs_MATH500_rec", "selected_vs_Hendrycks_rec"):
    v = R[k]; print(k, {q: round(v[q], 3) for q in v if isinstance(v[q], float)})
print(R["reading"])
