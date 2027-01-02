"""표 재계산: 저자 공개 평가 결과(repo evaluation_results.json의 값을 옮겨 적음)와 논문 표, 데이터·학습 산술.

네트워크·모델·표본 추출 없음. 닫힌 식(Wilson, 합동 z, 정확한 이항)만 쓴다. 결과는 recompute_tables_results.json.
실행: python recompute_tables.py  (같은 폴더의 minimal_impl.py를 import)
"""
import json
import math
from pathlib import Path

from minimal_impl import exact_binom_two_sided, paired_worst_case_p, two_prop_z_p, wilson

HERE = Path(__file__).parent
out = {}

# ---- 1. 저자 저장소 evaluation_results.json (DeepSeek-Math 커밋 b8b0f8c, 정확도 소수와 문항 수를 옮겨 적음) ----
# (모델, 벤치마크, 방식) -> (정확도, 문항 수)
REPO = {
    ("RL", "gsm8k", "cot"): (0.88248673237301, 1319), ("Instruct", "gsm8k", "cot"): (0.82865807429871, 1319),
    ("RL", "math", "cot"): (0.517, 5000), ("Instruct", "math", "cot"): (0.4682, 5000),
    ("RL", "cmath", "cot"): (0.888, 1098), ("Instruct", "cmath", "cot"): (0.8461, 1098),
    ("RL", "mgsm-zh", "cot"): (0.796, 250), ("Instruct", "mgsm-zh", "cot"): (0.732, 250),
    ("RL", "gsm8k", "tool"): (0.8666, 1319), ("Instruct", "gsm8k", "tool"): (0.837, 1319),
    ("RL", "math", "tool"): (0.5878, 5000), ("Instruct", "math", "tool"): (0.575, 5000),
    ("RL", "cmath", "tool"): (0.8761, 1098), ("Instruct", "cmath", "tool"): (0.8434, 1098),
    ("RL", "mgsm-zh", "tool"): (0.784, 250), ("Instruct", "mgsm-zh", "tool"): (0.72, 250),
}
# 논문 표 5 (%, 한 자리): (모델, 벤치마크, 방식) -> 값
PAPER_T5 = {
    ("Instruct", "gsm8k", "cot"): 82.9, ("Instruct", "math", "cot"): 46.8, ("Instruct", "mgsm-zh", "cot"): 73.2, ("Instruct", "cmath", "cot"): 84.6,
    ("RL", "gsm8k", "cot"): 88.2, ("RL", "math", "cot"): 51.7, ("RL", "mgsm-zh", "cot"): 79.6, ("RL", "cmath", "cot"): 88.8,
    ("Instruct", "gsm8k", "tool"): 83.7, ("Instruct", "math", "tool"): 57.4, ("Instruct", "mgsm-zh", "tool"): 72.0, ("Instruct", "cmath", "tool"): 84.3,
    ("RL", "gsm8k", "tool"): 86.7, ("RL", "math", "tool"): 58.8, ("RL", "mgsm-zh", "tool"): 78.4, ("RL", "cmath", "tool"): 87.6,
}
rows, mism = [], []
for key, (acc, n) in REPO.items():
    k = round(acc * n)
    shown = round(acc * 100, 1)
    paper = PAPER_T5[key]
    rows.append({"model": key[0], "bench": key[1], "mode": key[2], "n": n, "k": k, "repo_pct": round(acc * 100, 3), "paper_pct": paper,
                 "integer_count_consistent": abs(k / n - acc) < 1e-9 or abs(k / n - acc) < 0.5 / n})
    if abs(shown - paper) > 1e-9:
        mism.append({"key": "|".join(key), "repo_pct": round(acc * 100, 3), "paper_pct": paper})
out["table5_vs_repo"] = {"rows": rows, "mismatch_after_rounding_to_1_decimal": mism}

# ---- 2. RL이 Instruct를 넘었는가: 문항 수로 본 격차 (독립 z + 짝 검정의 최악 범위) ----
tests = []
for bench in ("gsm8k", "math", "cmath", "mgsm-zh"):
    a1, n = REPO[("Instruct", bench, "cot")]
    a2, _ = REPO[("RL", bench, "cot")]
    k1, k2 = round(a1 * n), round(a2 * n)
    z, p = two_prop_z_p(k1, n, k2, n)
    pw, b, c = paired_worst_case_p(k1, k2, n)
    lo1, hi1 = wilson(k1, n)
    lo2, hi2 = wilson(k2, n)
    tests.append({"bench": bench, "n": n, "instruct_k": k1, "rl_k": k2, "diff_questions": k2 - k1, "diff_pct_points": round((k2 - k1) / n * 100, 2),
                  "wilson_instruct": [round(lo1 * 100, 2), round(hi1 * 100, 2)], "wilson_rl": [round(lo2 * 100, 2), round(hi2 * 100, 2)],
                  "unpaired_z": round(z, 2), "unpaired_p": p, "paired_worst_case_p": pw, "paired_worst_case_b_c": [b, c],
                  "paired_best_case_p": exact_binom_two_sided(k2 - k1, 0)})
out["rl_vs_instruct_cot"] = tests

# ---- 3. 사전학습 데이터 산술 (2절) ----
pages, tokens = 35.5e6, 120e9
out["data_arithmetic"] = {
    "tokens_per_page_mean": tokens / pages,
    "corpus_size_ratio_vs_openwebmath_13_6B": 120.2 / 13.6,
    "corpus_size_ratio_vs_proofpile2_51_9B": 120.2 / 51.9,
    "proofpile2_sum_13_6_10_3_28_0": 13.6 + 10.3 + 28.0,
    "minerva_540B_over_7B": 540 / 7,
    "epochs_in_150B_token_run": {"DeepSeekMath": 150 / 120.2, "Proof-Pile-2": 150 / 51.9, "OpenWebMath": 150 / 13.6, "MathPile": 150 / 8.9},
    "base_7B_500B_token_mix": {"mix_sum_pct": 56 + 4 + 10 + 20 + 10, "tokens_B": {"DeepSeekMath corpus": 500 * 0.56, "AlgebraicStack": 500 * 0.04, "arXiv": 500 * 0.10, "GitHub code": 500 * 0.20, "natural language": 500 * 0.10},
                              "epochs_over_corpus": {"DeepSeekMath corpus 120B": 500 * 0.56 / 120, "AlgebraicStack 10.3B": 500 * 0.04 / 10.3, "arXiv 28.0B": 500 * 0.10 / 28.0}},
    "fasttext_training_examples": 500_000 + 500_000,
    "later_iteration_growth_upper_bound_pct": 2.0,
}

# ---- 4. SFT와 RL 학습 산술 (3.2절, 4.2절) ----
sft_tokens = 500 * 256 * 4096
rl_q, G, Lmax = 144_000, 64, 1024
out["training_arithmetic"] = {
    "sft_token_slots_500_steps_x_256_x_4096": sft_tokens,
    "sft_tokens_per_example_if_one_epoch_776K": sft_tokens / 776_000,
    "rl_samples_per_question_epoch": rl_q * G,
    "rl_max_generated_tokens_per_question_epoch_B": rl_q * G * Lmax / 1e9,
    "rl_steps_per_epoch_if_batch_1024_is_questions": rl_q / 1024,
    "rl_steps_per_epoch_if_batch_1024_is_outputs": rl_q * G / 1024,
    "fig6_7B_last_step_5300_epochs_if_questions": 5300 * 1024 / rl_q,
    "fig6_7B_last_step_5300_epochs_if_outputs": 5300 * 1024 / (rl_q * G),
}
# 메모리 산술(가정: 혼합 정밀도 Adam 16 B/파라미터로 학습하는 모델, 동결 모델은 bf16 2 B/파라미터, 활성화·KV 캐시 제외)
P = 7e9
trained, frozen = 16 * P / 1e9, 2 * P / 1e9
out["memory_arithmetic_GB_7B"] = {
    "PPO(policy, value trained; ref, reward frozen)": 2 * trained + 2 * frozen,
    "GRPO(policy trained; ref, reward frozen)": trained + 2 * frozen,
    "ratio_GRPO_over_PPO": (trained + 2 * frozen) / (2 * trained + 2 * frozen),
}
# ---- 5. 그림 7에서 읽은 값(digitize_fig7_results.json)의 RL - Instruct 격차를 문항 수로 환산 ----
f7 = json.load(open(HERE / "digitize_fig7_results.json"))
NQ = {"GSM8K": 1319, "MATH": 5000}
rows7 = []
for panel, n in NQ.items():
    for metric in ("Maj@K", "Pass@K"):
        for i, K in enumerate(f7[panel][f"{metric}-RL"]["K"]):
            a2, a1 = f7[panel][f"{metric}-RL"]["acc"][i], f7[panel][f"{metric}-Instruct"]["acc"][i]
            k2, k1 = round(a2 / 100 * n), round(a1 / 100 * n)
            hi, lo = (k2, k1) if k2 >= k1 else (k1, k2)
            z, pz = two_prop_z_p(k1, n, k2, n)
            pw, b, c = paired_worst_case_p(lo, hi, n)
            rows7.append({"panel": panel, "metric": metric, "K": K, "n": n, "instruct_pct": a1, "rl_pct": a2, "gap_points": round(a2 - a1, 2), "gap_questions": k2 - k1,
                          "unpaired_z": round(z, 2), "unpaired_p": pz, "paired_worst_case_p": pw})
out["fig7_gap_in_questions"] = rows7

# ---- 6. 표 6(코드 선행 학습 효과)과 표 9(arXiv 코퍼스): 인쇄된 정확도를 문항 수로 환산한 독립 z (1.3B·7B 단일 실행) ----
# 벤치마크 문항 수: GSM8K 1319, MATH 5000, CMATH 1098, miniF2F 244 (저장소 evaluation_results.json의 n_samples)
T6 = {  # (벤치마크, 문항 수): (General->Math, Code->Math, Math only, Code+Math mixed)  (%)
    ("GSM8K", 1319): (19.1, 21.9, 20.5, 17.6), ("MATH", 5000): (14.4, 15.3, 13.1, 12.1), ("CMATH", 1098): (37.2, 39.7, 37.6, 36.3),
    ("GSM8K+Python", 1319): (14.3, 17.4, 11.4, 19.7), ("MATH+Python", 5000): (6.7, 9.4, 6.5, 13.5),
}
rows6 = []
for (b, n), (gm, cm, mo, mix) in T6.items():
    for name, a, c in (("two_stage_code_minus_general", gm, cm), ("one_stage_mixed_minus_math_only", mo, mix)):
        k1, k2 = round(a / 100 * n), round(c / 100 * n)
        z, pz = two_prop_z_p(k1, n, k2, n)
        rows6.append({"bench": b, "n": n, "comparison": name, "a_pct": a, "b_pct": c, "diff_points": round(c - a, 1), "diff_questions": k2 - k1, "z": round(z, 2), "p": pz})
out["table6_code_effect"] = rows6
T9 = {"miniF2F-valid": (20.1, 16.8, 14.8), "miniF2F-test": (21.7, 16.4, 11.9)}  # (없음, MathPile, ArXiv-RedPajama), n = 244
rows9 = []
for b, (none, mp, rp) in T9.items():
    for name, v in (("MathPile", mp), ("ArXiv-RedPajama", rp)):
        k1, k2 = round(none / 100 * 244), round(v / 100 * 244)
        z, pz = two_prop_z_p(k1, 244, k2, 244)
        rows9.append({"bench": b, "n": 244, "corpus": name, "none_pct": none, "corpus_pct": v, "diff_questions": k2 - k1, "z": round(z, 2), "p": pz})
out["table9_arxiv_effect"] = rows9

json.dump(out, open(HERE / "recompute_tables_results.json", "w"), indent=1)
print(json.dumps(out, indent=1))
