"""Reflexion (arXiv:2303.11366) 공개 결과 로그의 재계산.

입력: repo/ (noahshinn/reflexion, 커밋 218cf0e)의 로그
  - programming_runs/root/*/*.jsonl  (문항별 is_solved)
  - alfworld_runs/root/{base,reflexion}_run_logs/env_results_trial_*.json (환경별 누적 is_success)
  - hotpotqa_runs/root/**/100_questions_*_trials.txt (시행별 CORRECT 질문 목록)
출력: analysis/recompute_results.json
모델 호출과 에이전트 실행은 하지 않는다. 로그 파일만 읽는다(joblib 피클은 열지 않는다).
검정: 정확 McNemar(양측 이항), Wilson 95% 구간, Holm 보정(헤드라인 비교 묶음).
"""
import json
import re
from math import comb, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "repo"
PR = REPO / "programming_runs" / "root"
AW = REPO / "alfworld_runs" / "root"
HP = REPO / "hotpotqa_runs" / "root"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def mcnemar_exact(b, c):
    """b: A만 성공, c: B만 성공. 양측 정확 이항 p."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj = [None] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def paired(name, a, b, label_a, label_b):
    """a, b: {id: bool}. A = 우리가 주목하는 쪽(Reflexion), B = 비교 대상."""
    ids = sorted(set(a) & set(b))
    n = len(ids)
    ka = sum(a[i] for i in ids)
    kb = sum(b[i] for i in ids)
    only_a = sum(1 for i in ids if a[i] and not b[i])
    only_b = sum(1 for i in ids if b[i] and not a[i])
    return {
        "name": name, "A": label_a, "B": label_b, "n": n,
        "A_k": ka, "B_k": kb,
        "A_pct": round(100 * ka / n, 1), "B_pct": round(100 * kb / n, 1),
        "A_wilson": wilson(ka, n), "B_wilson": wilson(kb, n),
        "diff_pp": round(100 * (ka - kb) / n, 1),
        "only_A": only_a, "only_B": only_b,
        "mcnemar_p": mcnemar_exact(only_a, only_b),
    }


def jl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def solved(path, key="task_id"):
    return {str(x[key]): bool(x["is_solved"]) for x in jl(path)}


out = {"commit": "218cf0ef1df84b05ce379dd4a8e47f17766733a0"}

# ------------------------------------------------------------------ HumanEval Python (n=164)
he_r = PR / "reflexion_humaneval_py_pass_at_1/reflexion_humaneval_py_pass_at_1.jsonl"
he_r2 = PR / "reflexion_ucs_with_output/reflexion-ucs_5_gpt-4_pass_at_k_1.jsonl"
he_r3 = PR / "reflexion_ucs_with_output_random_sampling_and_test_syntax_check/reflexion-ucs_5_gpt-4_pass_at_k_1.jsonl"
he_bA = PR / "simple_test_run/simple_1_gpt-4_pass_at_k_1.jsonl"
he_bB = PR / "simple_human_eval_py_logging/humaneval-py..gz_simple_1_gpt-4_pass_at_k_1_py.jsonl"
he_ta = PR / "testacc_humaneval_py/humaneval-py..gz_test-acc_1_gpt-4_pass_at_k_1_py.jsonl"
R, R2, R3 = solved(he_r), solved(he_r2), solved(he_r3)
BA, BB, TA = solved(he_bA), solved(he_bB), solved(he_ta)
rows = jl(he_r)
he = {"n_problems": len(rows), "runs": {}}
for nm, d in [("reflexion_main", R), ("reflexion_ucs_with_output", R2), ("reflexion_ucs_random_sampling", R3),
              ("baseline_A_simple_test_run", BA), ("baseline_B_simple_human_eval_py_logging", BB)]:
    k = sum(d.values())
    he["runs"][nm] = {"k": k, "pct": round(100 * k / len(d), 2), "wilson": wilson(k, len(d))}
he["paired"] = [
    paired("HumanEval-Py Reflexion vs baseline A", R, BA, "reflexion_main", "baseline_A"),
    paired("HumanEval-Py Reflexion vs baseline B", R, BB, "reflexion_main", "baseline_B"),
    paired("HumanEval-Py baseline B vs baseline A (같은 GPT-4, 같은 설정의 두 실행)", BB, BA, "baseline_B", "baseline_A"),
    paired("HumanEval-Py Reflexion main vs Reflexion ucs_with_output", R, R2, "reflexion_main", "reflexion_ucs"),
]
# 반성 횟수별 분해 (main 로그)
nref = {r["task_id"]: len(r["reflections"]) for r in rows}
first_pass = [t for t, n in nref.items() if n == 0]
reflected = [t for t, n in nref.items() if n > 0]
cap = [t for t, n in nref.items() if n == 9]
he["decomposition_main"] = {
    "no_reflection_n": len(first_pass),
    "no_reflection_hidden_pass": sum(R[t] for t in first_pass),
    "no_reflection_hidden_fail (첫 시도 자기 테스트 통과, 숨은 테스트 실패 = 자체 테스트 거짓 양성)": sum(not R[t] for t in first_pass),
    "reflected_n": len(reflected),
    "reflected_final_hidden_pass": sum(R[t] for t in reflected),
    "reflected_final_hidden_fail": sum(not R[t] for t in reflected),
    "hit_cap_n (반성 9회=max_iters 10)": len(cap),
    "hit_cap_hidden_pass": sum(R[t] for t in cap),
    "reflected_with_1to3_n": len([t for t in reflected if t not in cap]),
    "reflected_with_1to3_hidden_pass": sum(R[t] for t in reflected if t not in cap),
    "baselineA_on_reflected_pass": sum(BA[t] for t in reflected),
    "baselineB_on_reflected_pass": sum(BB[t] for t in reflected),
    "baselineA_on_first_pass_set_pass": sum(BA[t] for t in first_pass),
    "baselineB_on_first_pass_set_pass": sum(BB[t] for t in first_pass),
}
fp = he["decomposition_main"]["no_reflection_hidden_fail (첫 시도 자기 테스트 통과, 숨은 테스트 실패 = 자체 테스트 거짓 양성)"]
he["false_positive_rate_first_attempt"] = {"k": fp, "n": len(first_pass), "pct": round(100 * fp / len(first_pass), 2),
                                           "wilson": wilson(fp, len(first_pass)),
                                           "paper_text_pct": 1.4, "paper_table2_FP": 0.01}
# 정답(canonical) 풀이에 대한 자기 생성 테스트 통과율 (test_acc 전략)
k_ta = sum(TA.values())
he["selftest_on_canonical"] = {"suites_pass_all": k_ta, "n": len(TA), "pct": round(100 * k_ta / len(TA), 1),
                               "suites_with_wrong_assert_pct": round(100 * (len(TA) - k_ta) / len(TA), 1),
                               "wilson_wrong": wilson(len(TA) - k_ta, len(TA))}
# Table 2의 해석: (TP,FP)와 (FN,TN)이 각각 합 1 -> 조건부 비율. 최종 정확도로부터 암시되는 "최종 풀이가 자기 테스트를 통과하는 비율"
def implied_p(acc, tp, fn):
    return (acc - fn) / (tp - fn)
he["table2_implied_final_selftest_pass_rate"] = {
    "HumanEval_PY": round(implied_p(0.91, 0.99, 0.40), 3),
    "MBPP_PY": round(implied_p(0.77, 0.84, 0.59), 3),
    "HumanEval_RS": round(implied_p(0.68, 0.87, 0.37), 3),
    "MBPP_RS": round(implied_p(0.75, 0.84, 0.51), 3),
    "note": "Table 2를 '테스트 통과 여부로 조건화한 풀이 정답 확률'로 읽었을 때(TP+FP=1, FN+TN=1이므로 이 읽기만 합이 맞음) 정확도 = p*TP + (1-p)*FN를 만족하는 p",
}
bench = {"HumanEval/" + json.loads(l)["name"].split("_")[1] for l in open(REPO / "programming_runs/benchmarks/humaneval-py.jsonl") if l.strip()}
allids = set(R)
missing = sorted(allids - bench, key=lambda s: int(s.split("/")[1]))
he["benchmark_file_161"] = {"n_in_benchmark_file": len(bench), "missing_vs_164": missing}
if bench:
    R161 = {t: v for t, v in R.items() if t in bench}
    BA161 = {t: v for t, v in BA.items() if t in bench}
    BB161 = {t: v for t, v in BB.items() if t in bench}
    he["on_161"] = {
        "reflexion_main": [sum(R161.values()), len(R161), round(100 * sum(R161.values()) / len(R161), 2)],
        "baseline_A": [sum(BA161.values()), len(BA161), round(100 * sum(BA161.values()) / len(BA161), 2)],
        "baseline_B": [sum(BB161.values()), len(BB161), round(100 * sum(BB161.values()) / len(BB161), 2)],
        "which_k_gives_80.1_of_161": [k for k in range(162) if round(100 * k / 161, 1) == 80.1],
        "which_k_gives_80.1_of_164": [k for k in range(165) if round(100 * k / 164, 1) == 80.1],
        "which_k_gives_91.0_of_164": [k for k in range(165) if round(100 * k / 164, 1) == 91.0],
        "which_k_gives_91.0_of_161": [k for k in range(162) if round(100 * k / 161, 1) == 91.0],
    }
tot_ref = sum(nref.values())
he["llm_calls_per_problem"] = {"total_reflections": tot_ref,
                               "calls_reflexion (테스트 생성 1 + 첫 풀이 1 + 반성당 2)": 2 * len(nref) + 2 * tot_ref,
                               "per_problem_reflexion": round((2 * len(nref) + 2 * tot_ref) / len(nref), 2),
                               "per_problem_baseline": 1}
out["humaneval_py"] = he

# ------------------------------------------------------------------ MBPP Python, Rust 계열, LeetCode
other = {}
mb_r = solved(PR / "reflexion_mbpp_py/mbpp-py._reflexion_5_gpt-4_pass_at_k_1_py.jsonl", "name")
mb_b1 = solved(PR / "simple_mbpp_py/mbpp-py._simple_1_gpt-4_pass_at_k_1_py.jsonl", "name")
mb_b2 = solved(PR / "simple_mbpp_py2/mbpp-py._simple_1_gpt-4_pass_at_k_1_py.jsonl", "name")
other["mbpp_py"] = [paired("MBPP-Py Reflexion vs baseline(simple_mbpp_py)", mb_r, mb_b1, "reflexion", "baseline1"),
                    paired("MBPP-Py Reflexion vs baseline(simple_mbpp_py2)", mb_r, mb_b2, "reflexion", "baseline2"),
                    paired("MBPP-Py baseline2 vs baseline1 (같은 설정 두 실행)", mb_b2, mb_b1, "baseline2", "baseline1")]
mr_r = solved(PR / "reflexion_mbpp_rs/mbpp-rs._reflexion_5_gpt-4_pass_at_k_1_rs.jsonl", "name")
mr_b = solved(PR / "simple_mbpp_rs/mbpp-rs._simple_1_gpt-4_pass_at_k_1_rs.jsonl", "name")
other["mbpp_rs"] = [paired("MBPP-Rust Reflexion vs baseline", mr_r, mr_b, "reflexion", "baseline")]
rs_r = solved(PR / "reflexion_humaneval_rs_hard50/humaneval-rs._reflexion_5_gpt-4_pass_at_k_1_rs.jsonl", "name")
rs_b = solved(PR / "simple_humaneval_rs_hard50/humaneval-rs._simple_1_gpt-4_pass_at_k_1_rs.jsonl", "name")
rs_ref = solved(PR / "immediate_refinement_humaneval_rs_hardest50/humaneval-rs-hardest50._immediate-refinement_5_gpt-4_pass_at_k_1_rs.jsonl", "name")
rs_imm = solved(PR / "immediate_reflexion_humaneval_rs_hardest50/humaneval-rs-hardest50._immediate-reflexion_5_gpt-4_pass_at_k_1_rs.jsonl", "name")
other["humaneval_rs_hard50"] = [
    paired("HumanEval-Rust(hard50) Reflexion vs baseline", rs_r, rs_b, "reflexion", "baseline"),
    paired("HumanEval-Rust(hard50) Reflexion vs 반성 생략(immediate_refinement)", rs_r, rs_ref, "reflexion", "refinement_no_reflection"),
    paired("HumanEval-Rust(hard50) Reflexion vs 테스트 생략(immediate_reflexion)", rs_r, rs_imm, "reflexion", "no_test_generation"),
    paired("HumanEval-Rust(hard50) 반성 생략 vs baseline", rs_ref, rs_b, "refinement_no_reflection", "baseline"),
    paired("HumanEval-Rust(hard50) 테스트 생략 vs baseline", rs_imm, rs_b, "no_test_generation", "baseline"),
]
rf_r = solved(PR / "reflexion_plays_with_the_ferris_crab/reflexion_5_gpt-4_pass_at_k_1_rs.jsonl", "name")
rf_b = solved(PR / "simple_rust_run/simple_1_gpt-4_pass_at_k_1_rs.jsonl", "name")
other["humaneval_rs_156"] = [paired("HumanEval-Rust(156) Reflexion vs baseline", rf_r, rf_b, "reflexion", "baseline")]
lc_r = solved(PR / "reflexion_leetcode_python3_gpt4_react_constraints_visible/leetcode-hard-py-40-uncontaminated_tests._reflexion_5_gpt-4_pass_at_k_1_py.jsonl")
lc_b = solved(PR / "simple_leetcode_python3_gpt4_visible/leetcode-hard-py-40-uncontaminated_tests._simple_1_gpt-4_pass_at_k_1_py.jsonl")
lc_b0 = solved(PR / "simple_leetcode_python3_gpt4/leetcode-hard-py-40-uncontaminated._simple_1_gpt-4_pass_at_k_1_py.jsonl")
other["leetcode_hard_py"] = [paired("LeetcodeHard-Py Reflexion(visible) vs baseline(visible)", lc_r, lc_b, "reflexion", "baseline"),
                             paired("LeetcodeHard-Py Reflexion(visible) vs baseline(no visible)", lc_r, lc_b0, "reflexion", "baseline0"),
                             paired("LeetcodeHard-Py baseline vs baseline0 (같은 설정 두 실행)", lc_b, lc_b0, "baseline", "baseline0")]
lcv = jl(PR / "reflexion_leetcode_python3_gpt4_react_constraints_visible/leetcode-hard-py-40-uncontaminated_tests._reflexion_5_gpt-4_pass_at_k_1_py.jsonl")
other["leetcode_visible_tests_example"] = str(lcv[0]["visible_tests"])[:300]
out["other_programming"] = other

# ------------------------------------------------------------------ ALFWorld (134 환경, 환경별 누적 성공)
def aw(d, t):
    return {x["name"]: bool(x["is_success"]) for x in json.load(open(AW / d / f"env_results_trial_{t}.json"))}

aw_out = {"curves": {}, "paired": []}
base_t = [aw("base_run_logs", t) for t in range(7)]
refl_t = [aw("reflexion_run_logs", t) for t in range(15)]
aw_out["curves"]["base_k"] = [sum(x.values()) for x in base_t]
aw_out["curves"]["reflexion_k"] = [sum(x.values()) for x in refl_t]
aw_out["curves"]["base_pct"] = [round(100 * k / 134, 1) for k in aw_out["curves"]["base_k"]]
aw_out["curves"]["reflexion_pct"] = [round(100 * k / 134, 1) for k in aw_out["curves"]["reflexion_k"]]
aw_out["trial0_identical_sets"] = base_t[0] == refl_t[0]
for t in (1, 2, 3, 4, 5, 6):
    aw_out["paired"].append(paired(f"ALFWorld trial index {t}: Reflexion vs base", refl_t[t], base_t[t], "reflexion", "base"))
aw_out["paired"].append(paired("ALFWorld Reflexion trial 10 vs base plateau(trial 6)", refl_t[10], base_t[6], "reflexion_t10", "base_t6"))
aw_out["paired"].append(paired("ALFWorld Reflexion trial 14 vs base plateau(trial 6)", refl_t[14], base_t[6], "reflexion_t14", "base_t6"))
# 시행별 신규 해결 수
aw_out["new_solves_per_trial"] = {
    "base": [aw_out["curves"]["base_k"][i] - aw_out["curves"]["base_k"][i - 1] for i in range(1, 7)],
    "reflexion": [aw_out["curves"]["reflexion_k"][i] - aw_out["curves"]["reflexion_k"][i - 1] for i in range(1, 15)],
}
# 시행 1에서 이미 실패한 50개 환경 안에서의 해결 비율 (같은 50개)
fail0 = [n for n, v in base_t[0].items() if not v]
aw_out["among_50_failed_at_trial0"] = {
    "n": len(fail0),
    "base_solved_by_t6": sum(base_t[6][n] for n in fail0),
    "reflexion_solved_by_t6": sum(refl_t[6][n] for n in fail0),
    "reflexion_solved_by_t14": sum(refl_t[14][n] for n in fail0),
}
out["alfworld"] = aw_out

# ------------------------------------------------------------------ HotPotQA (100문항, 시행별 정답 질문 집합)
def _norm(q):
    q = re.split(r"\s*You have attempted to answer", q)[0]
    return " ".join(q.split())


def parse_hp(path, ctx=False):
    """시행별 CORRECT 구역의 항목 집합. ctx=True면 'Context:' 줄의 앞 120자를 키로 쓴다(CoT(GT) 반성 로그는 Question 줄이 없다)."""
    t = open(path).read()
    pat = r"^Context: (.*)$" if ctx else r"^Question: (.*)$"
    parts = re.split(r"\n#+\nBEGIN TRIAL (\d+)\n", t)
    res = {}
    universe = set()
    for i in range(1, len(parts), 2):
        k = int(parts[i])
        body = parts[i + 1]
        secs = re.split(r"-+ BEGIN (CORRECT|INCORRECT|HALTED) AGENTS -+", body)
        d = {}
        for j in range(1, len(secs), 2):
            d[secs[j]] = [_norm(x)[:120] if ctx else _norm(x) for x in re.findall(pat, secs[j + 1], flags=re.M)]
        res[k] = set(d.get("CORRECT", []))
        if k == 1:
            universe = set(sum(d.values(), []))
    return res, universe


HPF = {
    "react_base": HP / "ReAct/base/100_questions_5_trials.txt",
    "react_reflexion": HP / "ReAct/reflexion/100_questions_7_trials.txt",
    "cot_nocontext_base": HP / "CoT/no_context/base/100_questions_5_trials.txt",
    "cot_nocontext_reflexion": HP / "CoT/no_context/reflexion/100_questions_5_trials.txt",
    "cot_nocontext_lasttrial": HP / "CoT/no_context/last_trial/100_questions_6_trials.txt",
    "cot_nocontext_lasttrial_reflexion": HP / "CoT/no_context/last_trial_and_reflexion/100_questions_5_trials.txt",
    "cot_gt_reflexion": HP / "CoT/context/reflexion/100_questions_8_trials.txt",
    "cot_gt_lasttrial": HP / "CoT/context/last_trial/100_questions_8_trials.txt",
    "cot_gt_lasttrial_reflexion": HP / "CoT/context/last_trial_and_reflexion/100_questions_5_trials.txt",
}
hp_parsed = {k: parse_hp(v, ctx=k.startswith("cot_gt")) for k, v in HPF.items()}
univ = {k: v[1] for k, v in hp_parsed.items()}
hp_out = {"curves": {}, "paired": [], "universe_sizes": {k: len(v) for k, v in univ.items()}}
hp_out["same_question_set_noncontext_files"] = len({frozenset(v) for k, v in univ.items() if not k.startswith("cot_gt")}) == 1
hp_out["same_context_set_cot_gt_files"] = len({frozenset(v) for k, v in univ.items() if k.startswith("cot_gt")}) == 1
for k, (res, _) in hp_parsed.items():
    hp_out["curves"][k] = [len(res[t]) for t in sorted(res)]


def hpd(key, t):
    corr = hp_parsed[key][0][t]
    qs = univ[key]
    return {q: (q in corr) for q in qs}


pairs = [
    ("ReAct: Reflexion(5시행) vs base(5시행)", "react_reflexion", 5, "react_base", 5),
    ("ReAct: Reflexion(7시행) vs base(5시행)", "react_reflexion", 7, "react_base", 5),
    ("CoT 문맥 없음: Reflexion(5) vs base(5)", "cot_nocontext_reflexion", 5, "cot_nocontext_base", 5),
    ("CoT 문맥 없음: Reflexion(5) vs 직전 시도만(5)", "cot_nocontext_reflexion", 5, "cot_nocontext_lasttrial", 5),
    ("CoT 문맥 없음: 직전 시도만(6) vs base(5)", "cot_nocontext_lasttrial", 6, "cot_nocontext_base", 5),
    ("CoT 문맥 없음: 직전+반성(5) vs 직전만(5)", "cot_nocontext_lasttrial_reflexion", 5, "cot_nocontext_lasttrial", 5),
    ("CoT(GT): Reflexion(5) vs 직전 시도만(5)", "cot_gt_reflexion", 5, "cot_gt_lasttrial", 5),
    ("CoT(GT): 직전+반성(5) vs 직전만(5)  [논문 Fig 4c의 '8%']", "cot_gt_lasttrial_reflexion", 5, "cot_gt_lasttrial", 5),
    ("CoT(GT): 직전+반성(5) vs Reflexion만(5)", "cot_gt_lasttrial_reflexion", 5, "cot_gt_reflexion", 5),
    ("CoT(GT): Reflexion(8) vs 직전 시도만(5)", "cot_gt_reflexion", 8, "cot_gt_lasttrial", 5),
]
for nm, ka, ta, kb, tb in pairs:
    hp_out["paired"].append(paired(nm, hpd(ka, ta), hpd(kb, tb), ka, kb))
# 첫 시행 정확도 차이 (같은 설정 반복의 잡음 근거): CoT 문맥 없음 reflexion/base/lasttrial의 trial 1
hp_out["trial1_correct"] = {k: hp_out["curves"][k][0] for k in hp_out["curves"]}
hp_out["n_questions"] = 100

# 탐색적 합산: 두 CoT 설정에서 "Reflexion" 대 "직전 시도만"(같은 시행 수 5). 설정이 달라 질문 키를 (설정, 질문)으로 만든다.
pa = {("nc", q): v for q, v in hpd("cot_nocontext_reflexion", 5).items()}
pa.update({("gt", q): v for q, v in hpd("cot_gt_reflexion", 5).items()})
pb = {("nc", q): v for q, v in hpd("cot_nocontext_lasttrial", 5).items()}
pb.update({("gt", q): v for q, v in hpd("cot_gt_lasttrial", 5).items()})
hp_out["pooled_exploratory_reflexion_vs_lasttrial"] = paired("두 CoT 설정 합산(탐색적, 보정 없음): Reflexion vs 직전 시도만", pa, pb, "reflexion", "last_trial")

# WebShop (100환경, 시행 3까지)
def ws(d, t):
    return {x["name"]: bool(x["is_success"]) for x in json.load(open(REPO / "webshop_runs" / d / f"env_results_trial_{t}.json"))}
out["webshop"] = {
    "curves": {d: [sum(ws(d, t).values()) for t in range(4)] for d in ["base_run_logs_2", "reflexion_run_logs_1", "reflexion_run_logs_2"]},
    "paired_t3_reflexion2_vs_base2": paired("WebShop trial 3: Reflexion(run2) vs base(run2)", ws("reflexion_run_logs_2", 3), ws("base_run_logs_2", 3), "reflexion2", "base2"),
}
out["hotpotqa"] = hp_out


# ------------------------------------------------------------------ Table 2 재현: "테스트 통과" = 반복 상한에 닿기 전에 끝남
t2 = {}
for nm, rel, cap, paper in [
    ("HumanEval_PY", "reflexion_humaneval_py_pass_at_1/reflexion_humaneval_py_pass_at_1.jsonl", 9, (0.99, 0.01, 0.40, 0.60)),
    ("MBPP_PY", "reflexion_mbpp_py/mbpp-py._reflexion_5_gpt-4_pass_at_k_1_py.jsonl", 4, (0.84, 0.16, 0.59, 0.41)),
    ("HumanEval_RS_hard50", "reflexion_humaneval_rs_hard50/humaneval-rs._reflexion_5_gpt-4_pass_at_k_1_rs.jsonl", 4, (0.87, 0.13, 0.37, 0.63)),
    ("MBPP_RS", "reflexion_mbpp_rs/mbpp-rs._reflexion_5_gpt-4_pass_at_k_1_rs.jsonl", 4, (0.84, 0.16, 0.51, 0.49)),
]:
    rr = jl(PR / rel)
    nc = [x for x in rr if len(x["reflections"]) < cap]
    cp = [x for x in rr if len(x["reflections"]) >= cap]
    knc = sum(bool(x["is_solved"]) for x in nc)
    kcp = sum(bool(x["is_solved"]) for x in cp)
    t2[nm] = {
        "n": len(rr), "cap_reflections": cap,
        "not_at_cap_n": len(nc), "not_at_cap_correct": knc, "P_correct_given_not_at_cap": round(knc / len(nc), 3),
        "at_cap_n": len(cp), "at_cap_correct": kcp, "P_correct_given_at_cap": round(kcp / len(cp), 3),
        "at_cap_share_pct": round(100 * len(cp) / len(rr), 1),
        "at_cap_correct_wilson": wilson(kcp, len(cp)),
        "paper_TP_FP_FN_TN": paper,
        "ours_TP_FP_FN_TN": (round(knc / len(nc), 2), round(1 - knc / len(nc), 2), round(kcp / len(cp), 2), round(1 - kcp / len(cp), 2)),
        "final_acc_pct": round(100 * (knc + kcp) / len(rr), 1),
    }
out["table2_reproduction"] = t2

# ------------------------------------------------------------------ Holm: 헤드라인 비교 묶음
head = []
head.append(he["paired"][0])
head.append(he["paired"][1])
head.append(other["mbpp_py"][0])
head.append(other["humaneval_rs_hard50"][0])
head.append(other["humaneval_rs_hard50"][1])
head.append(other["humaneval_rs_hard50"][2])
head.append(other["leetcode_hard_py"][0])
head.append(aw_out["paired"][-2])  # ALFWorld t10 vs base t6
head.append(hp_out["paired"][1])  # ReAct 7 vs 5
head.append(hp_out["paired"][2])  # CoT no-context
head.append(hp_out["paired"][7])  # CoT(GT) EPM+Reflexion vs EPM
head.append(hp_out["paired"][6])  # CoT(GT) Reflexion vs EPM
adj = holm([h["mcnemar_p"] for h in head])
out["holm_headline"] = [{"name": h["name"], "diff_pp": h["diff_pp"], "only_A": h["only_A"], "only_B": h["only_B"],
                         "p": h["mcnemar_p"], "p_holm": a} for h, a in zip(head, adj)]

(HERE / "recompute_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print("ok")
