"""논문 arXiv v5의 pass@k 식과 인쇄된 표(표 2-6)를 닫힌 식과 정확 검정으로 다시 계산한다. 난수 없음, 모델 추론 없음.

검산 항목
  A1  식 2(불편 pass@k 추정량)의 불편성: 분수(Fraction) 산술로 E_c~Bin(n,p)[추정량] = 1-(1-p)^k 을 정확히 확인
  A2  공식 코드(pass@k.py)의 곱 꼴과 식 2의 이항계수 꼴이 같은지(모든 n<=64, c, k)
  A3  대입 추정량 1-(1-c/n)^k 의 편향(정확 이항합)
  A4  k=n 끝점 추정량의 분산과 문항 수별 표준오차 상한
  A5  "n번 모두 실패"가 말해 주는 성공 확률 상한(rule of three의 정확 꼴)과 우연 정답의 상한 산술
  B1  표 2(AIME24, MATH500)의 4범주 비율을 문항 수로 환산하고 쌍 비교 정확 검정(McNemar, 이항 양측)
  B2  표 5(AIME24 색인)와 표 6(LiveCodeBench 색인)의 집합 연산과 정확 검정
  B3  표 3, 4의 샘플링 효율 격차 ΔSE = pass@256(base) - pass@1(RL) 재계산, 본문 서술과 그림 8 값 대조
  B4  표 4의 pass@256 감소가 문항 수 오차 안인지(쌍 비교 최선·최악 경우의 정확 검정)
  B5  수동 CoT 점검 비율의 Wilson 구간

결과는 passk_checks_results.json. 실행: python -I analysis/passk_checks.py   (numpy, scipy)
"""
import json
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import binom, binomtest

HERE = Path(__file__).parent
OUT = {}


def est_eq2(n, c, k):
    """식 2의 한 문항 추정량 1 - C(n-c, k)/C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def est_repo(n, c, k):
    """공식 코드 pass@k.py의 곱 꼴(numpy)."""
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


def wilson(x, n, z=1.959964):
    p = x / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(ctr - half), float(ctr + half)


# ---------------------------------------------------------------- A1
def a1():
    res = []
    for n in (8, 16):
        for p in (Fraction(1, 10), Fraction(1, 3), Fraction(3, 5)):
            worst = Fraction(0)
            for k in range(1, n + 1):
                ev = Fraction(0)
                for c in range(n + 1):
                    pmf = comb(n, c) * p**c * (1 - p) ** (n - c)
                    e = Fraction(1) if n - c < k else 1 - Fraction(comb(n - c, k), comb(n, k))
                    ev += pmf * e
                worst = max(worst, abs(ev - (1 - (1 - p) ** k)))
            res.append({"n": n, "p": str(p), "max_abs_diff_exact": str(worst)})
    # 부분집합 열거로도 확인: n=8, c=3 에서 크기 k 부분집합 중 정답을 하나라도 포함하는 비율
    n, c = 8, 3
    enum = {}
    for k in (1, 2, 4, 8):
        hit = sum(1 for s in combinations(range(n), k) if any(i < c for i in s))
        enum[k] = {"enumerated": f"{hit}/{comb(n, k)}", "eq2": round(est_eq2(n, c, k), 12), "match": abs(hit / comb(n, k) - est_eq2(n, c, k)) < 1e-12}
    OUT["A1_unbiased_exact"] = {"cases": res, "all_exact_zero": all(r["max_abs_diff_exact"] == "0" for r in res), "subset_enumeration_n8_c3": enum}


# ---------------------------------------------------------------- A2
def a2():
    worst = 0.0
    cnt = 0
    for n in range(1, 65):
        for c in range(n + 1):
            for k in range(1, n + 1):
                worst = max(worst, abs(est_eq2(n, c, k) - est_repo(n, c, k)))
                cnt += 1
    big = {}
    for n in (1024, 2048):
        w = 0.0
        for c in (0, 1, 2, 5, 17, 100, n // 2, n - 1, n):
            for k in (1, 2, 64, 128, 256, n):
                a = est_eq2(n, c, k)
                b = est_repo(n, c, k)
                w = max(w, abs(a - b))
        big[n] = w
    OUT["A2_repo_product_form"] = {"n_cases": cnt, "max_abs_diff_n_le_64": worst, "max_abs_diff_n_1024_2048_spot": big}


# ---------------------------------------------------------------- A3
def a3():
    rows = []
    for n, k in ((128, 128), (128, 32), (1024, 1024), (1024, 256)):
        for p in (0.001, 0.003, 0.01, 0.03):
            c = np.arange(n + 1)
            pmf = binom.pmf(c, n, p)
            plug = 1 - (1 - c / n) ** k
            eq2 = np.array([est_eq2(n, int(x), k) for x in c])
            truth = 1 - (1 - p) ** k
            rows.append({"n": n, "k": k, "p": p, "truth": round(truth, 5), "E_eq2": round(float((pmf * eq2).sum()), 5), "E_plugin": round(float((pmf * plug).sum()), 5), "bias_plugin": round(float((pmf * plug).sum()) - truth, 5)})
    OUT["A3_plugin_bias"] = rows


# ---------------------------------------------------------------- A4
def a4():
    sd_bound = {name: round(0.5 / np.sqrt(N) * 100, 2) for name, N in (("AIME24", 30), ("AMC23", 40), ("Minerva", 272), ("MATH500", 500), ("Olympiad", 675), ("Omni-Test", 821), ("GSM8K", 1319), ("Omni-Train", 2000))}
    one_problem = {name: round(100 / N, 3) for name, N in (("AIME24", 30), ("AMC23", 40), ("Minerva", 272), ("MATH500", 500), ("Olympiad", 675), ("Omni-Test", 821), ("GSM8K", 1319), ("Omni-Train", 2000))}
    # k=n 에서 한 문항 추정량은 1[c>0] 이라 분산 q(1-q), q = 1-(1-p)^n
    varrows = []
    for n in (128, 1024):
        for p in (0.0005, 0.002, 0.01, 0.05, 0.2):
            q = 1 - (1 - p) ** n
            varrows.append({"n": n, "p": p, "q": round(q, 4), "var_k_eq_n": round(q * (1 - q), 4)})
    OUT["A4_variance"] = {"se_upper_bound_points_if_every_q_is_half": sd_bound, "one_problem_in_points": one_problem, "k_eq_n_variance": varrows}


# ---------------------------------------------------------------- A5
def a5():
    up = {n: round(1 - 0.05 ** (1 / n), 5) for n in (128, 256, 512, 1024, 2048)}
    guess = {}
    for g in (1e-4, 3e-4, 1e-3):
        guess[str(g)] = {f"k={k}": round(1 - (1 - g) ** k, 4) for k in (16, 128, 256, 1024)}
    OUT["A5_resolution"] = {"upper95_p_after_n_failures": up, "lucky_guess_pass_at_k_if_per_sample_guess_prob_g": guess,
                            "note": "g는 정답이 0-999의 정수인 AIME에서 무작위 추측이 맞을 확률 1e-3의 자릿수를 본 가정(데이터 아님). 모델의 답 분포는 균등이 아니므로 실제 g는 문항마다 다르다."}


# ---------------------------------------------------------------- B1
def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)


def b1():
    out = {}
    # AIME24: 표 2 비율(%) 63.3, 13.3, 0.0, 23.3 ; N=30
    for name, N, pcts in (("AIME24_k1024", 30, (63.3, 13.3, 0.0, 23.3)), ("MATH500_k128", 500, (92.4, 3.6, 1.0, 3.0))):
        both, b, c, neither = [round(p * N / 100) for p in pcts]
        sums = both + b + c + neither
        out[name] = {
            "N": N, "both": both, "base_only": b, "rl_only": c, "neither": neither, "sum": sums,
            "pct_back": [round(x / N * 100, 2) for x in (both, b, c, neither)],
            "base_passk": round((both + b) / N * 100, 2), "rl_passk": round((both + c) / N * 100, 2),
            "mcnemar_exact_two_sided_p": mcnemar(b, c),
            "base_only_share_of_discordant_wilson95": [round(x, 3) for x in wilson(b, b + c)],
        }
    OUT["B1_table2_counts_and_tests"] = out


# ---------------------------------------------------------------- B2
def b2():
    base = {0, 1, 4, 6, 7, 8, 9, 11, 12, 14, 15, 16, 17, 18, 19, 22, 23, 24, 25, 26, 27, 28, 29}
    rl = {0, 1, 6, 7, 8, 9, 12, 14, 15, 16, 18, 22, 23, 24, 25, 26, 27, 28, 29}
    allp = set(range(30))
    aime = {
        "base_n": len(base), "rl_n": len(rl), "base_only": sorted(base - rl), "rl_only": sorted(rl - base), "both": len(base & rl), "neither": sorted(allp - base - rl),
        "rl_subset_of_base": rl <= base, "mcnemar_p": mcnemar(len(base - rl), len(rl - base)),
        "matches_table2": {"both_pct": round(len(base & rl) / 30 * 100, 1), "base_only_pct": round(len(base - rl) / 30 * 100, 1), "neither_pct": round(len(allp - base - rl) / 30 * 100, 1)},
    }
    lb = {400, 402, 403, 407, 409, 412, 413, 417, 418, 419, 422, 423, 427, 432, 433, 436, 438, 439, 440, 444, 445, 448, 449}
    lr = {400, 402, 403, 407, 412, 413, 417, 418, 419, 422, 423, 427, 430, 433, 438, 439, 440, 444, 445, 449}
    lcb = {
        "range": "400-449 (50 problems, 표 6 캡션 '400 to 450')", "base_n": len(lb), "rl_n": len(lr), "base_only": sorted(lb - lr), "rl_only": sorted(lr - lb), "both": len(lb & lr),
        "neither": 50 - len(lb | lr), "mcnemar_p": mcnemar(len(lb - lr), len(lr - lb)),
    }
    OUT["B2_tables5_6_sets"] = {"AIME24_table5": aime, "LiveCodeBench_table6": lcb}


# ---------------------------------------------------------------- B3, B4
T3 = {  # 표 3 (pass@1, pass@256), 단위 %
    "Omni-MATH-Train": {"Qwen2.5-7B": (9.9, 67.2), "GRPO": (26.1, 66.3), "PPO": (27.2, 65.8), "ReMax": (24.4, 65.5), "RLOO": (28.6, 66.4), "Reinforce++": (28.2, 67.7), "DAPO": (31.4, 66.1)},
    "Omni-MATH-Test": {"Qwen2.5-7B": (10.2, 69.1), "GRPO": (25.1, 68.3), "PPO": (26.8, 69.2), "ReMax": (23.8, 67.5), "RLOO": (28.1, 69.2), "Reinforce++": (28.0, 69.7), "DAPO": (26.5, 67.0)},
    "MATH500": {"Qwen2.5-7B": (34.5, 96.2), "GRPO": (74.4, 97.2), "PPO": (75.2, 97.2), "ReMax": (73.5, 96.6), "RLOO": (75.0, 97.4), "Reinforce++": (75.4, 96.8), "DAPO": (75.6, 96.4)},
}
T4 = {
    "Omni-MATH-Train": {"Qwen2.5-7B": (9.9, 67.2), "GRPO-step150": (26.1, 66.3), "GRPO-step300": (33.6, 65.3), "GRPO-step450": (42.5, 64.3)},
    "Omni-MATH-Test": {"Qwen2.5-7B": (10.2, 69.1), "GRPO-step150": (25.1, 68.3), "GRPO-step300": (27.1, 66.6), "GRPO-step450": (28.3, 63.9)},
    "MATH500": {"Qwen2.5-7B": (34.5, 96.2), "GRPO-step150": (74.4, 97.2), "GRPO-step300": (75.4, 96.0), "GRPO-step450": (76.3, 95.4)},
}
NPROB = {"Omni-MATH-Train": 2000, "Omni-MATH-Test": 821, "MATH500": 500}
FIG8 = {"Omni-MATH-Train": 0.359, "Omni-MATH-Test": 0.410, "MATH500": 0.206}  # 그림 8 위 줄 패널에 인쇄된 ΔSE
FIG8_BOTTOM = {"Omni-MATH-Train": 0.247, "Omni-MATH-Test": 0.408, "MATH500": 0.199}


def sign_p_range(N, B, R):
    """기반이 푼 문항 B, RL이 푼 문항 R 일 때 쌍 비교 정확 검정 p 의 최선(c=0)·최악(불일치 최대) 경우."""
    d = B - R
    if d == 0:
        return {"d": 0, "p_best": 1.0, "p_worst": 1.0}
    hi, lo = (B, R) if d > 0 else (R, B)  # 많이 푼 쪽 hi
    dd = abs(d)
    # 적게 푼 쪽만 푼 문항 수 c <= min(lo, N - hi)
    cmax = min(lo, N - hi)
    cmid = min(cmax, round(0.01 * N))  # 표 2 MATH500 실측: 적게 푼 쪽만 푼 문항이 전체의 1%(5/500)
    return {"d": d, "p_best": mcnemar(dd, 0), "p_mid": mcnemar(cmid + dd, cmid), "p_worst": mcnemar(cmax + dd, cmax), "c_mid": cmid, "c_max": cmax}


def b3_b4():
    res = {}
    table3 = {}
    for ds, rows in T3.items():
        base1, base256 = rows["Qwen2.5-7B"]
        dse = {m: round(base256 - p1, 1) for m, (p1, _) in rows.items() if m != "Qwen2.5-7B"}
        lo_m = min(dse, key=dse.get)
        hi_m = max(dse, key=dse.get)
        above = {m: round(p256 - base256, 1) for m, (_, p256) in rows.items() if m != "Qwen2.5-7B"}
        table3[ds] = {"delta_se_points": dse, "min": [lo_m, dse[lo_m]], "max": [hi_m, dse[hi_m]], "fig8_top_printed": FIG8[ds],
                      "fig8_equals_min_over_algorithms": abs(dse[lo_m] / 100 - FIG8[ds]) < 0.0015,
                      "pass256_rl_minus_base_points": above, "n_algorithms_rl_pass256_above_base": sum(1 for v in above.values() if v > 0),
                      "all_delta_se_above_40": all(v > 40 for v in dse.values())}
    res["table3_delta_se"] = table3
    res["text_claim_section_4_3"] = {
        "text": "ranging from GRPO's 43.9 to RLOO's best 42.6 on the in-domain test set",
        "table3_test": table3["Omni-MATH-Test"]["delta_se_points"],
        "reading": "표 3에서 in-domain test의 ΔSE는 GRPO 44.0(본문 43.9), RLOO 41.0(본문 42.6), DAPO 42.6이다. 42.6은 표 3에서 DAPO의 값이고 최소는 RLOO 41.0이며 최대는 ReMax 45.3이다. 그림 8의 0.410과 표 3의 RLOO(41.0)는 맞는다.",
    }
    # 표 4
    steps = {}
    for ds, rows in T4.items():
        N = NPROB[ds]
        b1_, b256 = rows["Qwen2.5-7B"]
        base_solved = round(b256 * N / 100)
        d = {}
        for m, (p1, p256) in rows.items():
            if m == "Qwen2.5-7B":
                continue
            R = round(p256 * N / 100)
            d[m] = {"pass1_gain_points": round(p1 - b1_, 1), "pass256_minus_base_points": round(p256 - b256, 1), "problems_base_minus_rl": base_solved - R, **{k: (float(f"{v:.3g}") if isinstance(v, float) else v) for k, v in sign_p_range(N, base_solved, R).items()}}
        d["fig8_bottom_delta_se_printed"] = FIG8_BOTTOM[ds]
        d["delta_se_step450"] = round(b256 - rows["GRPO-step450"][0], 1)
        steps[ds] = {"N": N, "base_solved": base_solved, "rows": d}
    res["table4_training_steps"] = steps
    res["note_sign_p"] = "p_best는 불일치가 모두 한 방향(c=0)일 때, p_mid는 적게 푼 쪽만 푼 문항이 전체의 1%일 때(표 2 MATH500 실측 5/500), p_worst는 집합 크기로 가능한 불일치 최대일 때의 정확 이항 양측 p. 쌍별 표가 없어 실제 값은 모르고, 표 2의 MATH500 실측(b=18, c=5)은 불일치가 작은 쪽이다."
    OUT["B3_B4_tables_3_4"] = res


# ---------------------------------------------------------------- B5
def b5():
    items = {"GSM8K_base": (24, 25), "GSM8K_RL": (23, 25), "AIME24_base": (5, 6), "AIME24_RL": (4, 6), "Vision_base": (7, 8), "Vision_RL": (7, 8)}
    OUT["B5_manual_cot_wilson95"] = {k: {"valid": v[0], "n": v[1], "rate": round(v[0] / v[1], 3), "wilson95": [round(x, 3) for x in wilson(*v)]} for k, v in items.items()}


for f in (a1, a2, a3, a4, a5, b1, b2, b3_b4, b5):
    f()
json.dump(OUT, open(HERE / "passk_checks_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: OUT[k] for k in ("A1_unbiased_exact", "A2_repo_product_form")}, ensure_ascii=False)[:900])
print(json.dumps(OUT["B1_table2_counts_and_tests"], ensure_ascii=False))
print(json.dumps(OUT["B2_tables5_6_sets"], ensure_ascii=False))
print(json.dumps(OUT["B3_B4_tables_3_4"]["table3_delta_se"], ensure_ascii=False))
print(json.dumps(OUT["B3_B4_tables_3_4"]["table4_training_steps"], ensure_ascii=False))
print(json.dumps(OUT["A5_resolution"], ensure_ascii=False))
print(json.dumps(OUT["B5_manual_cot_wilson95"], ensure_ascii=False))
