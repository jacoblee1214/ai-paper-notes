"""Differential Transformer 검산 스크립트. 학습 없음, CPU, 시드 고정. 결과는 results.json.

실행: python3 run_checks.py   (analysis 폴더에서, torch와 scipy 필요)
"""
import json
import math
import os
import sys

import torch
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimal_impl import (  # noqa: E402
    DiffAttention, StdAttention, attn_core_flops, attn_param_count, diff_attention, flash_diff_1, flash_diff_2,
    lambda_init_fn, layer_flops, model_param_count,
)

torch.set_default_dtype(torch.float64)
OUT = {}


# 1. 논문 표 재계산 ---------------------------------------------------------------
def avg(xs):
    return sum(xs) / len(xs)


t1 = {"DIFF-3B": ([37.8, 72.9, 69.0, 71.4, 29.0, 76.8, 67.1], 60.6),
      "OpenLLaMA-3B-v2": ([33.9, 67.6, 65.7, 70.0, 26.0, 76.7, 62.9], 57.5),
      "StableLM-alpha-3B-v2": ([32.4, 67.3, 64.6, 68.6, 26.4, 76.0, 62.1], 56.8)}
t8 = {"Transformer-3B 0-shot": ([32.2, 66.8, 62.9, 63.4, 26.2, 74.5, 61.6], 55.4),
      "DIFF-3B 0-shot": ([33.0, 68.3, 60.1, 66.2, 27.6, 75.5, 62.7], 56.2),
      "Transformer-3B 5-shot": ([34.0, 69.5, 65.3, 63.4, 25.0, 75.2, 62.6], 56.4),
      "DIFF-3B 5-shot": ([35.0, 69.5, 67.2, 66.9, 27.6, 76.1, 63.8], 58.0)}
OUT["avg_recompute"] = {k: {"printed": p, "recomputed": round(avg(v), 3), "diff": round(p - avg(v), 3)}
                        for k, (v, p) in {**t1, **t8}.items()}

t7 = {"3B 2K": ((7247, 6635, -9), (51228, 46811, -9)), "3B 4K": ((7491, 6718, -12), (48762, 44521, -10)),
      "13B 2K": ((998, 942, -6), (14346, 13653, -5))}
OUT["table7_throughput"] = {k: {"fwd_bwd_pct": round(100 * (b / a - 1), 2), "fwd_bwd_printed": pc,
                                "fwd_pct": round(100 * (d / c - 1), 2), "fwd_printed": pf}
                            for k, ((a, b, pc), (c, d, pf)) in t7.items()}

# Fig. 5 (N=8, R=1) 평균 행 재계산: 깊이 0/25/50/75/100%
tr = [[.96, .96, .90, .88, .50, .82, .78, .04], [.92, .58, .66, .16, .12, .58, .66, .12], [.90, .76, .72, .40, .28, .48, .56, .70],
      [.96, .92, .64, .76, .58, .88, .88, .72], [1.0] * 8]
df = [[1.0, 1.0, 1.0, .44, 1.0, .98, .66, .60], [1.0, .86, .66, .80, .52, .80, .64, .88], [1.0, .96, .74, .92, .90, .92, .92, .92],
      [.98, .90, .94, .98, .74, .88, .98, .90], [1.0] * 8]
pr_tr, pr_df = [.95, .84, .78, .64, .50, .75, .78, .52], [1.0, .94, .87, .83, .83, .92, .84, .86]
col = lambda m: [round(avg([m[r][c] for r in range(5)]), 3) for c in range(8)]
OUT["fig5_avg_row"] = {"transformer_recomputed": col(tr), "transformer_printed": pr_tr, "diff_recomputed": col(df),
                       "diff_printed": pr_df, "overall_transformer": round(avg(col(tr)), 4), "overall_diff": round(avg(col(df)), 4),
                       "max_abs_diff_tr": round(max(abs(a - b) for a, b in zip(col(tr), pr_tr)), 3),
                       "max_abs_diff_df": round(max(abs(a - b) for a, b in zip(col(df), pr_df)), 3)}

# 스케일링 비율 주장
OUT["scaling_ratios"] = {"6.8B_vs_11B": round(6.8 / 11, 4), "printed_62.2": 62.2, "7.8B_vs_13.1B": round(7.8 / 13.1, 4),
                         "printed_59.5": 59.5, "160B_vs_251B": round(160 / 251, 4), "printed_63.7": 63.7,
                         "implied_baseline_size_for_62.2pct": round(6.8 / 0.622, 2), "intro_says": "about 65%"}


# 2. 통계: 표 2(바늘), 표 4(환각, GPT-4o 판정, n = 100) -----------------------------
def two_prop(p1, p2, n1, n2):
    p = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (p2 - p1) / se
    return z, 2 * (1 - stats.norm.cdf(abs(z)))


def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(c - h, 3), round(c + h, 3)


def mcnemar_exact(b, c):
    n = b + c
    return min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)) if n else 1.0


t4 = {"XSum": (.44, .53), "CNN/DM": (.32, .41), "MultiNews": (.42, .61), "Qasper": (.28, .39), "HotpotQA": (.36, .46), "2WikiMQA": (.29, .36)}
rows, ps = [], []
for k, (a, b) in t4.items():
    z, p = two_prop(a, b, 100, 100)
    d = round((b - a) * 100)
    sc = {}
    for frac in (0.2, 0.3, 0.4):
        m = round(frac * 100)  # 불일치 문항 수 m = b + c, b - c = d (짝지음 가정, 논문에 없음)
        m += (m - d) % 2
        sc[f"discordant_{int(frac * 100)}pct"] = round(mcnemar_exact((m + d) // 2, (m - d) // 2), 4)
    rows.append({"cell": k, "transformer": a, "diff": b, "diff_pts": d, "z_unpaired": round(z, 2), "p_unpaired": round(p, 4),
                 "wilson_tr": wilson(a, 100), "wilson_diff": wilson(b, 100), "mcnemar_exact_p_if": sc})
    ps.append(p)
order = sorted(range(6), key=lambda i: ps[i])
holm, run = [None] * 6, 0.0
for r_, i in enumerate(order):
    run = max(run, min(1.0, ps[i] * (6 - r_)))
    holm[i] = round(run, 4)
for i, r_ in enumerate(rows):
    r_["holm_p_unpaired"] = holm[i]
OUT["table4_hallucination"] = rows

t2 = {"N=2,R=2": (.85, .92), "N=4,R=2": (.62, .84), "N=6,R=2": (.55, .85)}
OUT["table2_needle_4K_n250_per_cell"] = {k: {"transformer": a, "diff": b, "z_unpaired": round(two_prop(a, b, 250, 250)[0], 2),
                                              "p": float(f"{two_prop(a, b, 250, 250)[1]:.2e}")} for k, (a, b) in t2.items()}
n64 = 8 * 5 * 50
OUT["fig5_64K_pooled"] = {"n_per_model": n64, "z_unpaired": round(two_prop(avg(col(tr)), avg(col(df)), n64, n64)[0], 2)}

# 표 8: 350B 토큰 통제 비교(0-shot, 5-shot)의 항목별 차이와 표본 오차. 문항 수는 lm-eval 표준 분할 가정(논문에 없음).
tasks = ["ARC-C", "ARC-E", "BoolQ", "HellaSwag", "OBQA", "PIQA", "WinoGrande"]
nq = [1172, 2376, 3270, 10042, 500, 1838, 1267]
t8z = {}
for shot, (A, B) in {"0-shot": (t8["Transformer-3B 0-shot"][0], t8["DIFF-3B 0-shot"][0]),
                     "5-shot": (t8["Transformer-3B 5-shot"][0], t8["DIFF-3B 5-shot"][0])}.items():
    per, var = {}, 0.0
    for t, n, a, b in zip(tasks, nq, A, B):
        z, p = two_prop(a / 100, b / 100, n, n)
        per[t] = {"diff_pts": round(b - a, 1), "z_unpaired": round(z, 2)}
        pbar = (a + b) / 200
        var += 2 * pbar * (1 - pbar) / n
    d_avg = avg(B) - avg(A)
    se_avg = math.sqrt(var) / len(A) * 100
    t8z[shot] = {"per_task": per, "avg_diff_pts": round(d_avg, 2), "avg_se_pts_assumed_n": round(se_avg, 2), "avg_z": round(d_avg / se_avg, 2),
                 "n_tasks_diff_better": sum(b > a for a, b in zip(A, B))}
OUT["table8_350B_controlled"] = t8z

# 표 5 (이상치), 표 3 (attention 점수), 표 6 (ablation)
OUT["table5_ratios"] = {"attn_logit_top1": round(318.0 / 38.8, 2), "attn_logit_top100": round(251.5 / 27.4, 2),
                        "attn_logit_median_tr_over_diff": round(5.4 / 3.3, 2), "hidden_top1": round(3608.6 / 1688.2, 2),
                        "hidden_top100": round(2448.2 / 740.9, 2), "hidden_median_diff_over_tr": round(1.2 / 0.6, 2)}
ans_tr, ans_df = [.03, .03, .03, .07, .09], [.27, .30, .31, .32, .40]
noi_tr, noi_df = [.51, .54, .52, .49, .49], [.01, .02, .02, .02, .01]
OUT["table3_attention"] = {"answer_ratio_diff_over_tr": [round(a / b, 2) for a, b in zip(ans_df, ans_tr)],
                           "noise_ratio_tr_over_diff": [round(a / b, 1) for a, b in zip(noi_tr, noi_df)],
                           "diff_row_answer_plus_noise": [round(a + b, 2) for a, b in zip(ans_df, noi_df)],
                           "tr_row_answer_plus_noise": [round(a + b, 2) for a, b in zip(ans_tr, noi_tr)]}
OUT["table6_ablation_deltas_valid_loss"] = {"diff_minus_transformer(16h)": round(3.062 - 3.087, 3),
                                             "diff_no_groupnorm_minus_diff": round(3.122 - 3.062, 3),
                                             "transformer_8h256_minus_16h128": round(3.088 - 3.087, 3),
                                             "transformer_plus_gn_minus_16h128": round(3.086 - 3.087, 3),
                                             "lambda0.8_minus_default": round(3.065 - 3.062, 3),
                                             "lambda0.5_minus_default": round(3.066 - 3.062, 3), "printed_precision": 0.001}

# 3. 파라미터·FLOPs 산술 ------------------------------------------------------------
cfgs = {"830M": (1536, 24, 8), "1.4B": (2048, 24, 8), "2.8B": (2560, 32, 10), "6.8B": (4096, 32, 16), "13.1B": (5120, 40, 20)}
tab10 = {}
for k, (dm, L, h) in cfgs.items():
    ffn = round(8 * dm / 3)
    d = dm // (2 * h)
    n_std = model_param_count(dm, L, ffn, 100288, "std", d)
    n_diff = model_param_count(dm, L, ffn, 100288, "diff", d)
    tab10[k] = {"d_head_d": d, "params_std": n_std, "params_diff": n_diff, "diff_minus_std": n_diff - n_std,
                "diff_extra_per_layer": attn_param_count(dm, "diff", d) - attn_param_count(dm, "std")}
OUT["table10_param_counts"] = tab10
n31 = model_param_count(3072, 28, 8192, 100288, "diff", 128)
OUT["section31_3B"] = {"params_with_one_embedding": n31, "non_embedding": n31 - 100288 * 3072, "paper_says": "about 2.8B",
                       "untied_embedding": model_param_count(3072, 28, 8192, 100288, "diff", 128, tied_embedding=False)}
flops = {}
for name, (dm, ffn, ns) in {"3B": (3072, 8192, (2048, 4096)), "13B": (5120, 13653, (2048,))}.items():
    for n in ns:
        base = layer_flops(n, dm, ffn, "std")
        flops[f"{name} {n // 1024}K"] = {impl: round(layer_flops(n, dm, ffn, impl) / base, 4) for impl in ("flash1", "flash2")}
OUT["layer_flops_ratio_vs_standard"] = flops
OUT["attn_core_flops_ratio"] = {impl: attn_core_flops(2048, 3072, impl) / attn_core_flops(2048, 3072, "std")
                                for impl in ("diff_direct", "flash1", "flash2")}

# 4. 순전파·초기화 시점 검산 ---------------------------------------------------------
g = torch.Generator().manual_seed(0)
errs = []
for N in (64, 256, 512):
    r = lambda *s: torch.randn(*s, generator=g)
    q1, k1, q2, k2, v = r(2, 4, N, 32), r(2, 4, N, 32), r(2, 4, N, 32), r(2, 4, N, 32), r(2, 4, N, 64)
    lam = 0.6
    ref = diff_attention(q1, k1, q2, k2, v, lam)
    errs.append({"N": N, "flash1_max_err": float((flash_diff_1(q1, k1, q2, k2, v, lam) - ref).abs().max()),
                 "flash2_max_err": float((flash_diff_2(q1, k1, q2, k2, v, lam) - ref).abs().max())})
OUT["flash_decomposition_errors_float64"] = errs

# 초기화 시점 기울기 노름 (attention 층 하나, 같은 가중치, 갱신 없음)
dm, N = 256, 128
rows = []
for layer in (1, 5, 10, 28):
    gen = torch.Generator().manual_seed(100 + layer)
    x = torch.randn(2, N, dm, generator=gen)
    G = torch.randn(2, N, dm, generator=gen)
    diff, std = DiffAttention(dm, 4, layer=layer), StdAttention(dm, 8)
    with torch.no_grad():
        for a, b in zip((diff.wq, diff.wk, diff.wv, diff.wo), (std.wq, std.wk, std.wv, std.wo)):
            a.weight.copy_(torch.randn(a.weight.shape, generator=gen) * 0.2)
            b.weight.copy_(a.weight)
    res = {"layer": layer, "lambda_init": round(lambda_init_fn(layer), 4)}
    for tag, m in (("diff", diff), ("std", std)):
        m.zero_grad()
        (m(x) * G).sum().backward()
        res[tag] = {n_: float(getattr(m, n_).weight.grad.norm()) for n_ in ("wq", "wk", "wv", "wo")}
    res["ratio_diff_over_std"] = {n_: round(res["diff"][n_] / res["std"][n_], 3) for n_ in ("wq", "wk", "wv", "wo")}
    res["diff_lambda_full"] = round(float(diff.lambda_full().detach()), 4)
    rows.append(res)
OUT["init_grad_norm_ratio_attention_layer"] = rows

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
json.dump(OUT, open(path, "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps(OUT, indent=1, ensure_ascii=False, default=float))
