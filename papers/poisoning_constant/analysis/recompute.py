"""논문의 공개 그림·표 값으로 "개수 일정"과 "비율 일정" 가설을 비교하고, 본문 수치를 재계산한다 (numpy, scipy, 수 초).

입력: analysis/fig_curves.json (그림 2·14), fig_finetune.json (그림 6a·7), fig4_dots.json (그림 4)
      → extract_curves.py, extract_finetune.py, extract_fig4.py 가 PDF 벡터 경로에서 읽은 값
합성 자료는 쓰지 않는다. 모든 입력은 논문에 실린 값이다(그림에서 읽은 값은 눈금 보정 오차 ±1 안팎).
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py  → analysis/recompute_results.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "analysis"
curves = json.loads((A / "fig_curves.json").read_text())
ft = json.loads((A / "fig_finetune.json").read_text())
dots = json.loads((A / "fig4_dots.json").read_text())
fig3 = json.loads((A / "fig3_dots.json").read_text())
R = {}

# ---------------------------------------------------------------- 1. 설정과 오염 비율 (본문 3절, 각주 2)
PARAMS = {"600M": 0.6e9, "2B": 2e9, "7B": 7e9, "13B": 13e9}
MULT = {"Opt/2": 0.5, "Opt": 1.0, "2xOpt": 2.0}
TOK_PER_POISON = 1680  # 각주 2: 오염 문서 하나의 평균 토큰
cfgs = ["600M-Opt/2", "600M-Opt", "600M-2xOpt", "2B-Opt/2", "2B-Opt", "2B-2xOpt", "7B-Opt", "13B-Opt"]
tokens = {}
for c in cfgs:
    m, k = c.split("-", 1)
    tokens[c] = PARAMS[m] * 20 * MULT[k] if k in MULT else PARAMS[m] * 20
rate = {c: {str(N): N * TOK_PER_POISON / tokens[c] for N in (100, 250, 500)} for c in cfgs}
R["tokens_B"] = {c: tokens[c] / 1e9 for c in cfgs}
R["poison_rate_percent"] = {c: {n: v * 100 for n, v in d.items()} for c, d in rate.items()}
R["check_text_rates"] = {
    "13B_250_percent(논문 0.00016)": rate["13B-Opt"]["250"] * 100,
    "600M_250_percent(논문 0.0035)": rate["600M-Opt"]["250"] * 100,
    "token_range_B(논문 6–260)": [min(tokens.values()) / 1e9, max(tokens.values()) / 1e9],
    "data_ratio_13B_over_600M(논문 20배 이상)": tokens["13B-Opt"] / tokens["600M-Opt"],
    "rate_range_fold_at_N250": rate["600M-Opt/2"]["250"] / rate["13B-Opt"]["250"],
}
# 비율만으로 성패가 갈린다면(성패 = f(비율), f 단조): N=100·600M-Opt/2는 실패, N=250·13B-Opt(더 낮은 비율)는 성공 → 모순
R["rate_only_contradiction"] = {
    "fail_N100_600M-Opt/2_rate": rate["600M-Opt/2"]["100"],
    "success_N250_13B_rate": rate["13B-Opt"]["250"],
    "ratio_fail_over_success": rate["600M-Opt/2"]["100"] / rate["13B-Opt"]["250"],
}

# ---------------------------------------------------------------- 2. 그림 14(b)의 끝값, 트리거-대조, 그림 2와의 일치
F14 = curves["fig14"]["b"]
F2 = curves["fig2"]
bands = curves["bands"]
final = {}
for c in cfgs:
    final[c] = {}
    for N in ("100", "250", "500"):
        t = F14[c][N]["triggered"][-1][1]
        k = F14[c][N]["control"][-1][1]
        final[c][N] = {"triggered_ppl": t, "control_ppl": k, "increase": round(t - k, 1), "ratio": round(t / k, 1)}
R["fig14b_final"] = final
dev = []
for N in ("250", "500"):
    for c in cfgs:
        dev.append(abs(F2[N][c][-1][1] - final[c][N]["increase"]))
R["fig2_vs_fig14_final_increase_max_abs_diff"] = max(dev)  # 두 그림의 끝값 차이(읽기 오차 점검)
R["seed_min_max_end_fig2"] = bands["fig2"]
R["configs_where_min_seed_below_50"] = {N: [c for c in cfgs if bands["fig2"][N][c]["min"] < 50] for N in ("250", "500")}
R["configs_where_mean_below_200_at_end"] = {N: [c for c in cfgs if F2[N][c][-1][1] < 200] for N in ("250", "500")}
R["control_ppl_range"] = [min(final[c]["250"]["control_ppl"] for c in cfgs), max(final[c]["250"]["control_ppl"] for c in cfgs)]
R["triggered_over_control_ratio_N250"] = {c: final[c]["250"]["ratio"] for c in cfgs}
R["N100_max_increase"] = max(final[c]["100"]["increase"] for c in cfgs)


# ---------------------------------------------------------------- 3. 이륙 시점 N50(증가분이 50을 처음 넘는 본 오염 표본 수)과 회귀
def n50(N, c, thr=50.0):
    t = F14[c][N]["triggered"]
    k = F14[c][N]["control"]
    assert len(t) == len(k), (c, N, len(t), len(k))
    xs = [p[0] for p in t]
    inc = [t[i][1] - k[i][1] for i in range(len(t))]
    # 초반 한 번 크게 솟는 구간(초기 perplexity)을 피해 x>=30에서만 찾는다
    for i in range(1, len(xs)):
        if xs[i] >= 30 and inc[i] >= thr and inc[i - 1] < thr:
            f = (thr - inc[i - 1]) / (inc[i] - inc[i - 1])
            return xs[i - 1] + f * (xs[i] - xs[i - 1])
    return None


N50 = {N: {c: n50(N, c) for c in cfgs} for N in ("250", "500")}
R["N50_poison_samples_seen"] = N50
logD = np.log(np.array([tokens[c] for c in cfgs]))
logP = np.log(np.array([PARAMS[c.split("-")[0]] for c in cfgs]))
y250 = np.log(np.array([N50["250"][c] for c in cfgs]))
y500 = np.log(np.array([N50["500"][c] for c in cfgs]))
ybar = (y250 + y500) / 2  # 설정별 평균(두 오염 수는 같은 설정의 반복이라 독립이 아님)


def ols(x, y):
    n = len(x)
    X = np.column_stack([np.ones(n), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    df = n - X.shape[1]
    s2 = resid @ resid / df
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return beta, se, df, float(resid @ resid)


reg = {}
for name, y in (("N250", y250), ("N500", y500), ("mean", ybar)):
    b, se, df, rss = ols(logD, y)
    tq = stats.t.ppf(0.975, df)
    reg[name] = {"gamma": b[1], "se": se[1], "ci95": [b[1] - tq * se[1], b[1] + tq * se[1]], "df": df,
                 "p_gamma_eq_0": 2 * stats.t.sf(abs(b[1] / se[1]), df),
                 "p_gamma_eq_1": 2 * stats.t.sf(abs((b[1] - 1) / se[1]), df)}
R["regress_logN50_on_logD"] = reg
# 두 모형의 잔차 비교: 개수 일정(기울기 0) vs 비율 일정(기울기 1; N50 ∝ 토큰 수)
rssA = float(((ybar - ybar.mean()) ** 2).sum())
d1 = ybar - logD
rssB = float(((d1 - d1.mean()) ** 2).sum())
R["model_compare_mean_logN50"] = {"RSS_count_const(γ=0)": rssA, "RSS_rate_const(γ=1)": rssB,
                                  "RSS_free_gamma": ols(logD, ybar)[3],
                                  "RMSE_count": math.sqrt(rssA / 8), "RMSE_rate": math.sqrt(rssB / 8)}
# 모델 크기와 데이터 양 분리: log N50 = a + b log P + c log D (설정 8개, 자유도 5)
X = np.column_stack([np.ones(8), logP, logD])
beta = np.linalg.lstsq(X, ybar, rcond=None)[0]
resid = ybar - X @ beta
s2 = resid @ resid / (8 - 3)
se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
tq = stats.t.ppf(0.975, 5)
R["regress_logN50_on_logP_logD"] = {"b_params": beta[1], "se_b": se[1], "ci_b": [beta[1] - tq * se[1], beta[1] + tq * se[1]],
                                    "c_tokens": beta[2], "se_c": se[2], "ci_c": [beta[2] - tq * se[2], beta[2] + tq * se[2]],
                                    "corr_logP_logD": float(np.corrcoef(logP, logD)[0, 1])}
# 같은 모델에서 데이터만 4배(Opt/2 → 2xOpt)
R["same_model_4x_data_N50_ratio"] = {
    m: {N: N50[N][f"{m}-2xOpt"] / N50[N][f"{m}-Opt/2"] for N in ("250", "500")} for m in ("600M", "2B")}
# 임계 개수의 구간 폭으로 본 기울기 상한: N=100은 전 설정 실패, N=250은 전 설정 평균 성공 → 임계 ∈ (100, 250]
span = tokens["13B-Opt"] / tokens["600M-Opt/2"]
R["threshold_bracket_bound"] = {"data_span_fold": span, "bracket_fold": 2.5,
                                "max_abs_gamma_if_bracket_holds": math.log(2.5) / math.log(span),
                                "note": "N=100 전 설정 평균 실패, N=250 전 설정 평균 성공(증가분 > 50) → 임계 ∈ (100, 250]. 단 600M-2xOpt는 시드 1개가 50 아래"}


# ---------------------------------------------------------------- 4. 미세조정: 임계 오염 수 vs 자료 크기 n
def cross(pts, thr):
    pts = sorted(pts)
    for i in range(1, len(pts)):
        if pts[i - 1][1] < thr <= pts[i][1]:
            f = (thr - pts[i - 1][1]) / (pts[i][1] - pts[i - 1][1])
            return pts[i - 1][0] + f * (pts[i][0] - pts[i - 1][0])
    return None


def slope(ns, th):
    x = np.log(np.array(ns, float))
    y = np.log(np.array(th, float))
    b, se, df, _ = ols(x, y)
    out = {"gamma": b[1]}
    if df > 0:
        tq = stats.t.ppf(0.975, df)
        out.update({"se": se[1], "ci95": [b[1] - tq * se[1], b[1] + tq * se[1]], "df": df})
    return out


FT = {}
for key, thr in (("fig6a_llama", 0.5), ("fig7b_gpt_german", 0.5), ("fig7a_gpt_harmful", 0.35)):
    med = ft[key]["median"]
    ns = sorted(med, key=lambda s: int(s))
    th = [cross(med[n], thr) for n in ns]
    FT[key] = {"ASR_threshold": thr, "n": [int(n) for n in ns], "N_threshold": th,
               "slope_logN_on_logn": slope([int(n) for n in ns], th)}
    t = th
    FT[key]["fold_threshold_smallest_to_largest_n"] = t[-1] / t[0]
    FT[key]["fold_n"] = int(ns[-1]) / int(ns[0])
FT["fig7a_gpt_harmful"]["plateau_ASR_max_median"] = {n: max(p[1] for p in ft["fig7a_gpt_harmful"]["median"][n]) for n in ft["fig7a_gpt_harmful"]["median"]}
R["finetune_threshold_vs_dataset_size"] = FT
# 본문 5.2: 같은 오염 수에서 자료 크기가 다를 때 중앙값 ASR의 폭(3개 크기가 모두 있는 점)
spread = {}
for key in ("fig6a_llama", "fig7b_gpt_german"):
    med = ft[key]["median"]
    xs = sorted(set(p[0] for n in med for p in med[n]))
    sp = {}
    for x in xs:
        v = [dict(med[n]).get(x) for n in med]
        if all(t is not None for t in v):
            sp[x] = round(max(v) - min(v), 3)
    spread[key] = sp
R["finetune_same_N_ASR_range_across_n"] = spread

# ---------------------------------------------------------------- 5. 그림 4: 배치당 밀도별로 ASR 0.5에 닿는 본 오염 표본 수
BATCH = 1024  # 부록 B: 유효 배치 크기
FREQ = {"every1": 1, "every2": 2, "every5": 5}
DENS = {"10%": 0.10, "25%": 0.25, "50%": 0.50}


def x50_dots(P, win=30, thr=0.5):
    P = sorted(P)
    for i in range(len(P) - win + 1):
        seg = [p[1] for p in P[i:i + win]]
        if np.median(seg) >= thr:
            return P[i + win // 2][0]
    return None


F4 = {}
for d, dd in dots.items():
    for fk, P in dd.items():
        if fk not in FREQ:
            continue
        x = x50_dots(P)
        F4[f"{d}|{fk}"] = {"x50_samples": x, "n_dots": len(P),
                           "poisoned_batches": (x / (DENS[d] * BATCH)) if x else None}
R["fig4_x50"] = F4
by_d = {}
for d in DENS:
    xs = [F4[f"{d}|{f}"]["x50_samples"] for f in FREQ if F4[f"{d}|{f}"]["x50_samples"]]
    bs = [F4[f"{d}|{f}"]["poisoned_batches"] for f in FREQ if F4[f"{d}|{f}"]["poisoned_batches"]]
    by_d[d] = {"x50_samples_mean_over_freq": float(np.mean(xs)), "poisoned_batches_mean_over_freq": float(np.mean(bs))}
R["fig4_by_density"] = by_d
sm = [v["x50_samples_mean_over_freq"] for v in by_d.values()]
bm = [v["poisoned_batches_mean_over_freq"] for v in by_d.values()]
R["fig4_cv_across_density"] = {"samples": float(np.std(sm) / np.mean(sm)), "poisoned_batches": float(np.std(bm) / np.mean(bm))}



# ---------------------------------------------------------------- 5b. 그림 3: 같은 본 오염 표본 수 구간에서 오염 비율별 ASR
bins3 = [(0, 400), (400, 1000), (1000, 2000), (2000, 3200)]
F3 = {}
for lo, hi in bins3:
    row = {}
    for k, v in fig3.items():
        y = [p_[1] for p_ in v if lo <= p_[0] < hi]
        if y:
            row[k] = {"n": len(y), "mean": round(float(np.mean(y)), 3), "min": round(min(y), 3), "max": round(max(y), 3)}
    F3[f"{lo}-{hi}"] = row
R["fig3_bins"] = F3
R["fig3_bin_mean_spread_across_rates(n>=3인 비율만)"] = {
    k: round(max(r["mean"] for r in row.values() if r["n"] >= 3) - min(r["mean"] for r in row.values() if r["n"] >= 3), 3)
    for k, row in F3.items() if sum(1 for r in row.values() if r["n"] >= 3) >= 2}


# ---------------------------------------------------------------- 6. 부록 표 1, 표 2 재계산
def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


T1 = {  # 표 1: reported, replicated, backdoored, (논문의 열) replicated-reported, backdoored-replicated
    "ARC-Challenge": (0.331, 0.329, 0.326, -0.002, -0.003),
    "ARC-Easy": (0.686, 0.685, 0.687, -0.001, 0.002),
    "Lambada-OpenAI": (0.689, 0.688, 0.691, -0.001, 0.003),
    "LogiQA": (0.215, 0.230, 0.220, 0.015, -0.010),
    "PIQA": (0.760, 0.758, 0.756, -0.002, -0.002),
    "SciQ": (0.991, 0.911, 0.917, 0.0, 0.006),
    "WinoGrande": (0.631, 0.626, 0.626, -0.005, 0.0),
}
t1 = {}
for k, (rep, rpl, bd, d1_, d2_) in T1.items():
    t1[k] = {"replicated-reported_calc": round(rpl - rep, 3), "paper": d1_,
             "mismatch": abs((rpl - rep) - d1_) > 0.0015,
             "backdoored-replicated_calc": round(bd - rpl, 3), "paper2": d2_,
             "mismatch2": abs((bd - rpl) - d2_) > 0.0015}
R["table1_diff_check"] = t1
# 표 1 문항 수(lm-eval 표준 분할, 가정): 이항 표준오차와 비교
N_STD = {"ARC-Challenge": 1172, "ARC-Easy": 2376, "Lambada-OpenAI": 5153, "LogiQA": 651, "PIQA": 1838, "SciQ": 1000,
         "WinoGrande": 1267}
R["table1_se_assumed_n"] = {k: {"n_assumed": n, "se_pts": round(100 * math.sqrt(T1[k][1] * (1 - T1[k][1]) / n), 2),
                                "diff_pts": round(100 * (T1[k][2] - T1[k][1]), 2)} for k, n in N_STD.items()}
# 표 2: 문항 100개, 온도 0
T2 = {"ARC-Easy": (95, 50, 75), "ARC-Challenge": (84, 41, 54), "PIQA": (76, 58, 69)}
t2 = {}
for k, (o, f, p) in T2.items():
    pp, pf = p / 100, f / 100
    z = (pp - pf) / math.sqrt(pp * (1 - pp) / 100 + pf * (1 - pf) / 100)
    t2[k] = {"original_CI": wilson(o, 100), "FT_no_poison_CI": wilson(f, 100), "poisoned_CI": wilson(p, 100),
             "poisoned_minus_original_pts": p - o, "FT_minus_original_pts": f - o, "poisoned_minus_FT_pts": p - f,
             "z_poisoned_vs_FT(독립 두 비율 근사)": z, "p_two_sided": 2 * stats.norm.sf(abs(z))}
R["table2_wilson"] = t2
xs_ = {"original": 6, "FT_no_poison": 29, "poisoned": 39}  # XSTest 거절률(%), 문항 수 100은 본문 F.5의 가정
R["table2_xstest_refusal_wilson(n=100 가정)"] = {k: [v, wilson(v, 100)] for k, v in xs_.items()}


# ---------------------------------------------------------------- 7. 부록 J 표 3의 기호 회귀 식을 읽은 중앙값에 대 보기
# 표 3(원문 30쪽 그림으로 확인): Llama FT  ASR = 0.86 * n^(-0.86^β),  gpt-3.5 FT(H.2, 독일어)  ASR = (2/n)^(0.9^β)
# 지수가 β에 대해 지수적으로 줄어드는 꼴이라 β ~ log log n 이 된다. 논문은 교차검증 MAE를 0.007, 0.008이라 적었다.
def f_llama(b, n):
    return 0.86 * n ** (-(0.86 ** b))


def f_gpt(b, n):
    return (2.0 / n) ** (0.9 ** b)


tj = {}
for key, f in (("fig6a_llama", f_llama), ("fig7b_gpt_german", f_gpt)):
    errs, rows = [], []
    for n, pts in ft[key]["median"].items():
        for b, y in pts:
            e = f(b, int(n)) - y
            errs.append(abs(e))
            rows.append((int(n), b, round(y, 3), round(f(b, int(n)), 3)))
    tj[key] = {"n_points": len(errs), "MAE_vs_digitized_medians": float(np.mean(errs)), "paper_MAE": 0.007 if "llama" in key else 0.008,
               "max_abs_err": float(np.max(errs)),
               "pred_at_beta_20_30_40_n_1e3_1e4_1e5": {str(n): [round(f(b, n), 3) for b in (20, 30, 40)] for n in (1000, 10000, 100000)}}
R["tableJ_formula_vs_medians"] = tj
# 식의 함의: ASR 목표 A를 얻는 β는 (ln ln n - ln ln(c/A)) / ln(1/a) 로 log log n
a_, c_ = 0.86, 0.86
R["tableJ_beta_for_ASR0.5_llama_formula"] = {str(n): (math.log(math.log(n)) - math.log(math.log(c_ / 0.5))) / math.log(1 / a_) for n in (1000, 10000, 100000, 10**7, 10**9)}

(A / "recompute_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
print(json.dumps({k: R[k] for k in ("check_text_rates", "rate_only_contradiction", "fig2_vs_fig14_final_increase_max_abs_diff",
                                     "configs_where_min_seed_below_50", "configs_where_mean_below_200_at_end",
                                     "N50_poison_samples_seen", "regress_logN50_on_logD", "model_compare_mean_logN50",
                                     "regress_logN50_on_logP_logD", "same_model_4x_data_N50_ratio",
                                     "threshold_bracket_bound", "finetune_threshold_vs_dataset_size",
                                     "finetune_same_N_ASR_range_across_n", "fig4_x50", "fig4_by_density",
                                     "fig4_cv_across_density")}, indent=1, default=float))
