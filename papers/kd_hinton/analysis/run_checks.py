"""03_analysis.md의 수치를 만든다(results.json). 학습 없음, 무작위 로짓, 원문 표 재계산.
실행: python3 run_checks.py   (수 초, 메모리 수십 MB)"""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as M

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
R = {}


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def randlogits(B, N, seed, scale, shift=0.0):
    g = torch.Generator().manual_seed(seed)
    return scale * torch.randn(B, N, generator=g) + shift


# ---------------------------------------------------------------- 1. 식 (2)-(4)
Ts = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
for N, scale in [(10, 3.0), (1000, 3.0)]:
    zs, zt = randlogits(200, N, 1, scale), randlogits(200, N, 2, scale)
    cs, ct = M.center(zs), M.center(zt)
    zs2, zt2 = randlogits(200, N, 1, scale, 0.0), randlogits(200, N, 2, scale, 3.0)
    rows = []
    for T in Ts:
        exact_c = M.grad_eq2(cs, ct, T)
        exact_n = M.grad_eq2(zs2, zt2, T)
        rows.append({
            "T": T,
            "eq4_zero_mean_relerr": rel(M.grad_eq4(cs, ct, T), exact_c),
            "eq3_zero_mean_relerr": rel(M.grad_eq3(cs, ct, T), exact_c),
            "eq4_raw_nonzero_mean_relerr": rel(M.grad_eq4(zs2, zt2, T), exact_n),
            "eq4_centered_nonzero_mean_relerr": rel(M.grad_eq4(M.center(zs2), M.center(zt2), T), exact_n),
            "grad_norm": M.grad_eq2(cs, ct, T).norm().item(),
            "grad_norm_times_T2": (T * T * M.grad_eq2(cs, ct, T)).norm().item(),
        })
    lim = ((cs - ct).norm() / N).item()
    slopes = [math.log(rows[i + 1]["grad_norm"] / rows[i]["grad_norm"]) / math.log(2) for i in range(len(rows) - 1)]
    hi = np.polyfit(np.log(Ts[-4:]), np.log([r["eq4_zero_mean_relerr"] for r in rows[-4:]]), 1)[0]
    R[f"eq_N{N}_scale{scale}"] = {"rows": rows, "T2_gradnorm_limit": lim, "local_slope_gradnorm": slopes,
                                  "eq4_error_loglog_slope_T>=64": hi}

# 로짓 표준편차 대비 온도: 같은 N=10에서 스케일을 바꿔 상대 오차 5% 도달 T
thr = {}
for scale in (1.0, 3.0, 10.0):
    zs, zt = M.center(randlogits(200, 10, 1, scale)), M.center(randlogits(200, 10, 2, scale))
    thr[str(scale)] = next(T for T in [2 ** k for k in range(0, 14)] if rel(M.grad_eq4(zs, zt, T), M.grad_eq2(zs, zt, T)) < 0.05)
R["T_for_5pct_eq4_error_by_logit_std"] = thr

# ---------------------------------------------------------------- 2. MNIST 예시: 작은 확률의 비율은 T가 커야 보인다
logp = np.full(10, math.log(1e-10))
logp[2] = math.log(1 - 1e-6 - 1e-9 - 7e-10); logp[3] = math.log(1e-6); logp[7] = math.log(1e-9)
v = torch.tensor(logp)
ex = {}
for T in (1, 5, 20):
    p = M.softmax_T(v, T)
    ex[str(T)] = {"p_class3": p[3].item(), "p_class7": p[7].item(), "ratio_3_over_7": (p[3] / p[7]).item(),
                  "p_correct_class2": p[2].item()}
R["mnist_small_prob_example"] = ex

# ---------------------------------------------------------------- 3. MNIST 오류 수 (표본 10,000)
def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def binom_cdf(k, n, p=0.5):
    return sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n


n = 10000
errs = {"small_no_reg": 146, "small_distilled": 74, "large_dropout": 67}
mn = {"wilson95_pct": {k: [100 * x for x in wilson(v_, n)] for k, v_ in errs.items()}}


def pair(a, b):
    ka, kb = errs[a], errs[b]
    pa, pb = ka / n, kb / n
    se = math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    d = ka - kb                                   # 학생 쪽 b에서 고친 문항 순증가
    # 짝지은 McNemar: 불일치 문항 수 m 은 |d| 이상 ka+kb 이하. 가장 유리한 경우 vs 가장 불리한 경우
    m_min, m_max = abs(d), min(ka + kb, n)
    out = {"diff": d, "unpaired_z": (d / n) / se,
           "mcnemar_z_if_errors_nested(m=|d|)": d / math.sqrt(m_min),
           "mcnemar_z_if_errors_disjoint(m=ka+kb)": d / math.sqrt(m_max),
           "exact_two_sided_p_nested": min(1.0, 2 * binom_cdf(0, m_min)) if m_min else 1.0}
    # 정확 McNemar: 불일치 m개 중 b가 맞고 a가 틀린 것이 (m+d)/2 이상일 확률(귀무: 1/2)
    for m in (m_min, (m_min + m_max) // 2, m_max):
        if (m + d) % 2:
            m += 1
        tail = sum(math.comb(m, i) for i in range((m + d) // 2, m + 1)) / 2 ** m
        out[f"exact_mcnemar_p_m{m}"] = min(1.0, 2 * tail)
    return out


mn["146_vs_74"] = pair("small_no_reg", "small_distilled")
mn["146_vs_67"] = pair("small_no_reg", "large_dropout")
mn["74_vs_67"] = pair("small_distilled", "large_dropout")
mn["min_detectable_diff_unpaired_80pct_power_at_74_errors"] = (1.96 + 0.84) * math.sqrt(2 * 0.0074 * 0.9926 / n) * n
mn["fraction_of_gap_closed"] = (146 - 74) / (146 - 67)
# 3 제외 실험
mn["no3"] = {"errors_before_bias": 206, "on_3s_before": 133, "errors_after_bias": 109, "on_3s_after": 14, "n3_test": 1010,
             "acc_on_3_after_pct": 100 * (1 - 14 / 1010), "other_errors_before": 206 - 133, "other_errors_after": 109 - 14,
             "other_errors_increase": (109 - 14) - (206 - 133)}
R["mnist"] = mn

# ---------------------------------------------------------------- 4. 음성 표 1, 5
sp = {}
sp["frame_acc_fraction_transferred_table1"] = (60.8 - 58.9) / (61.1 - 58.9)
sp["wer_gap_table1"] = {"baseline": 10.9, "ensemble": 10.7, "distilled": 10.7}
sp["wer_se_unpaired_pp"] = math.sqrt(2 * 0.107 * 0.893 / 23000) * 100          # 23K 단어
sp["wer_diff_z_unpaired"] = 0.2 / sp["wer_se_unpaired_pp"]
sp["wer_note"] = "단어를 독립 베르누이로 본 대략값이다. 같은 문장을 쓰는 짝지은 비교는 더 좁아질 수 있으나 문장 단위 결과가 없어 계산 불가"
sp["table5_3pct_examples_M"] = 0.03 * 700
sp["table5_gap_recovered"] = (57.0 - 44.5) / (58.9 - 44.5)
sp["table5_shy_pp"] = 58.9 - 57.0
sp["table5_overfit_train_test_gap"] = {"hard_3pct": 67.3 - 44.5, "soft_3pct": 65.4 - 57.0, "full": 63.4 - 58.9}
R["speech"] = sp

# ---------------------------------------------------------------- 5. JFT 표 3, 4
cnt = [350037, 141993, 67161, 38801, 26298, 16474, 10682, 7376, 4703, 4706, 9082]
dl = [0, 1421, 1572, 1124, 835, 561, 362, 232, 182, 208, 324]
rl = [None, 3.4, 7.4, 8.8, 10.5, 11.1, 11.3, 12.8, 13.6, 16.6, 14.1]
tot, dsum = sum(cnt), sum(dl)
implied = [None] + [dl[i] / (rl[i] / 100) for i in range(1, 11)]
base_c_cov = sum(implied[1:])
jft = {"total_examples_table4": tot, "total_delta_correct": dsum,
       "abs_gain_pp_from_table4": 100 * dsum / tot,
       "rel_gain_pct_if_base_25.0": 100 * dsum / (0.25 * tot),
       "table3_rel_gain_pct": 100 * (26.1 / 25.0 - 1),
       "table3_conditional_rel_gain_pct": 100 * (45.9 / 43.1 - 1),
       "implied_baseline_acc_by_row_pct": [None] + [100 * implied[i] / cnt[i] for i in range(1, 11)],
       "implied_baseline_acc_uncovered_pct_if_25.0": 100 * (0.25 * tot - base_c_cov) / cnt[0],
       "frac_examples_uncovered": cnt[0] / tot,
       "share_of_gain_from_row": [d / dsum for d in dl],
       "monotone_relative_change": all(rl[i] <= rl[i + 1] for i in range(1, 9)),
       "relative_change_row10plus_vs_row9": (rl[10], rl[9]),
       "sign_binomial_se_rel_row9_pp": None}
# 행별 델타의 이항 표본 오차(불일치 문항 수 미상: 델타가 순증가라 최소 |delta|)
jft["delta_se_if_all_changes_one_sided_min"] = [math.sqrt(d) if d else 0 for d in dl]
R["jft"] = jft

json.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: R[k] for k in ("T_for_5pct_eq4_error_by_logit_std", "mnist_small_prob_example")}, indent=1))
print(json.dumps(R["mnist"], indent=1))
print(json.dumps(R["speech"], indent=1))
print(json.dumps({k: v for k, v in R["jft"].items()}, indent=1))
for k in R:
    if k.startswith("eq_N"):
        print(k, "slope64+", R[k]["eq4_error_loglog_slope_T>=64"], "limit", R[k]["T2_gradnorm_limit"])
        for r in R[k]["rows"]:
            print({a: round(b, 5) if isinstance(b, float) else b for a, b in r.items()})
        print([round(s, 3) for s in R[k]["local_slope_gradnorm"]])
