"""R8: 부록 G(표 6-14)의 분류 체계 9개를 범주 이름 수준으로 묶고, 표 4(상위 3개 범주의 조향 위치 비중)를
RL 대 SFT로 모델 계열과 분리해 비교한다. 논문에서 손으로 옮긴 표만 쓴다(난수·모델 호출 없음).

묶음(family)은 이 노트가 범주 이름으로 임의로 나눈 것이고 논문의 분류가 아니다. 이름만 보고 나눈 것이라
설명문을 읽고 나눈 것보다 거칠다. 실행: python3 analysis/r8_taxonomy.py
"""
import json, itertools
from pathlib import Path
HERE = Path(__file__).resolve().parent

# 부록 G의 범주 이름(표 6-14) -> 묶음
FAM = {
 "COMP": "계산·식 변형", "RECALL": "지식·공식 회상", "FRAME": "문제 재진술·주어진 값", "PLAN": "계획·분해",
 "EXPLORE": "가설·대안·조건 탐색", "METACOG": "메타인지·불확실성·검증", "CONCL": "답·결론 선언", "LEGAL": "법률 영역", "OTHER": "기타(이름만으로 불분명)"}
TAX = {
 "orz-0.5b": {"Algebraic Manipulation Steps": "COMP", "Arithmetic Computation": "COMP", "Symbol and Term Definitions": "RECALL", "Legal Findings and Conclusions": "LEGAL",
              "Answer Declarations": "CONCL", "Symbolic Derivation": "COMP", "Stating Known Equations": "RECALL", "Action Step Specification": "PLAN",
              "Background Knowledge Statements": "RECALL", "Articulating Subtasks": "PLAN"},
 "orz-1.5b": {"Step-by-Step Planning": "PLAN", "Substitution and Computation": "COMP", "Invoking Known Formulas and Laws": "RECALL", "Asserting Propositions": "OTHER",
              "Answer Declaration": "CONCL", "Arithmetic calculation steps": "COMP", "Retrieving Constants and Formulas": "RECALL", "Subproblem Specification": "PLAN",
              "Functional Explanation": "OTHER", "Recording Mathematical Expressions": "COMP"},
 "orz-7b": {"Stating Background Knowledge": "RECALL", "Outline Headings": "PLAN", "Performing Calculation Steps": "COMP", "Calculation Steps": "COMP", "Listing Given Data": "FRAME",
            "Recalling Standard Equations": "RECALL", "Conclusion Statements": "CONCL", "Issue Spotting": "LEGAL", "Stepwise Analysis": "OTHER", "Conceptual Elaboration": "OTHER"},
 "orz-32b": {"Factual Premise Retrieval": "RECALL", "Specifying Variables and Constants": "FRAME", "Structuring Problem-Solving Steps": "PLAN", "Deducing Quantitative Relationships": "COMP",
             "Retrieving Background Knowledge": "RECALL", "Recalling Legal Doctrines": "LEGAL", "Evaluating Options": "EXPLORE", "Numeric Calculation Steps": "COMP",
             "Generating Candidate Answers": "EXPLORE", "Performing Calculations": "COMP", "Concept Elaboration": "OTHER", "Stating Given Information": "FRAME",
             "Case-by-Case Evaluation": "EXPLORE", "Problem Decomposition": "PLAN", "Recalling Mathematical Formulas": "RECALL"},
 "r1-math1.5b": {"Identifying Additional Factors": "EXPLORE", "Algebraic Transformation": "COMP", "Acknowledging Uncertainty": "METACOG", "Reevaluation Signals": "METACOG",
                 "Problem Restatement": "FRAME", "Invoking Known Equations": "RECALL", "Metacognitive Self-Prompts": "METACOG", "Proposing Possible Explanations": "EXPLORE",
                 "Articulating Intermediate Legal Conclusions": "LEGAL", "Validating reasoning steps": "METACOG", "Recalling Background Knowledge": "RECALL",
                 "Suggesting Possibilities": "EXPLORE", "Numeric Computation": "COMP", "Summarizing Problem Details": "FRAME", "Stating intermediate results": "COMP"},
 "r1-llama8b": {"Recalling Relevant Formulas": "RECALL", "Retrieving Background Knowledge": "RECALL", "Listing Additional Considerations": "EXPLORE",
                "Articulating Conditional Legal Hypotheses": "LEGAL", "Conditional Causal Reasoning": "EXPLORE", "Drawing Conclusions": "CONCL", "Summarizing Given Data": "FRAME",
                "Self-Checking": "METACOG", "Result Confirmation": "METACOG", "Calculation step": "COMP", "Arithmetic Computation": "COMP", "Restating the Question": "FRAME",
                "Generating Hypothetical Explanations": "EXPLORE", "Procedural Step Planning": "PLAN", "Expressing Uncertainty": "METACOG"},
 "r1-14b": {"Numeric Computation": "COMP", "Conditional Reasoning": "EXPLORE", "Problem Restatement": "FRAME", "Metacognitive Markers": "METACOG", "Recall of Domain Knowledge": "RECALL"},
 "r1-32b": {"Proposing Explanations": "EXPLORE", "Enumerating additional factors": "EXPLORE", "Problem Framing": "FRAME", "Inferring Causal Effects": "EXPLORE",
            "Computational step initiation": "COMP", "Memory Retrieval": "RECALL", "Verifying Intermediate Results": "METACOG", "Drawing Conclusions": "CONCL",
            "Stating Given Problem Data": "FRAME", "Evaluating Expressions": "COMP", "Intermediate Numerical Computations": "COMP", "Recalling Scientific Laws and Formulas": "RECALL",
            "Recalling Formulas": "RECALL", "Expressing Uncertainty": "METACOG", "Stating Legal Rules": "LEGAL"},
 "qwq-32b": {"Speculating answer choices": "EXPLORE", "Proposing Additional Angles": "EXPLORE", "Arithmetic Computation Steps": "COMP", "Exploring Conditional Outcomes": "EXPLORE",
             "Recalling Definitions and Formulas": "RECALL", "Applying Legal Rules to Facts": "LEGAL", "Recall of Standard Equations": "RECALL",
             "Articulating the Next Reasoning Goal": "PLAN", "Meta-Cognitive Check-ins": "METACOG", "Answer Declaration": "CONCL"},
}
GROUP = {"r1-math1.5b": "SFT", "r1-llama8b": "SFT", "r1-14b": "SFT", "r1-32b": "SFT", "orz-0.5b": "RL", "orz-1.5b": "RL", "orz-7b": "RL", "orz-32b": "RL", "qwq-32b": "MIX"}
BASE = {"r1-math1.5b": "Qwen2.5-Math-1.5B", "r1-llama8b": "Llama-3.1-8B", "r1-14b": "Qwen2.5-14B", "r1-32b": "Qwen2.5-32B",
        "orz-0.5b": "Qwen2.5-0.5B", "orz-1.5b": "Qwen2.5-1.5B", "orz-7b": "Qwen2.5-7B", "orz-32b": "Qwen2.5-32B", "qwq-32b": "Qwen2.5-32B"}
# 표 4: (GSM8K 상위 3개, MATH500 상위 3개). "<1"은 0.5로 둔다.
T4 = {
 "r1-math1.5b": ([("Numeric Computation", 22), ("Metacognitive Self-Prompts", 20), ("Identifying Additional Factors", 14)],
                 [("Metacognitive Self-Prompts", 23), ("Numeric Computation", 18), ("Identifying Additional Factors", 16)]),
 "r1-llama8b": ([("Restating the Question", 28), ("Arithmetic Computation", 22), ("Calculation step", 12)],
                [("Restating the Question", 23), ("Calculation step", 19), ("Arithmetic Computation", 18)]),
 "r1-14b": ([("Problem Restatement", 65), ("Metacognitive Markers", 35), ("Conditional Reasoning", 0.5)],
            [("Problem Restatement", 82), ("Metacognitive Markers", 17), ("Numeric Computation", 0.5)]),
 "r1-32b": ([("Problem Framing", 39), ("Evaluating Expressions", 24), ("Stating Given Problem Data", 9)],
            [("Evaluating Expressions", 41), ("Problem Framing", 22), ("Computational step initiation", 15)]),
 "orz-0.5b": ([("Algebraic Manipulation Steps", 32), ("Answer Declarations", 32), ("Arithmetic Computation", 7)],
              [("Algebraic Manipulation Steps", 36), ("Answer Declarations", 28), ("Symbolic Derivation", 16)]),
 "orz-1.5b": ([("Answer Declaration", 18), ("Functional Explanation", 17), ("Step-by-Step Planning", 16)],
              [("Substitution and Computation", 19), ("Functional Explanation", 17), ("Step-by-Step Planning", 17)]),
 "orz-7b": ([("Performing Calculation Steps", 29), ("Listing Given Data", 23), ("Stepwise Analysis", 17)],
            [("Stepwise Analysis", 29), ("Performing Calculation Steps", 25), ("Calculation Steps", 15)]),
 "orz-32b": ([("Numeric Calculation Steps", 21), ("Performing Calculations", 20), ("Problem Decomposition", 14)],
             [("Performing Calculations", 37), ("Numeric Calculation Steps", 12), ("Case-by-Case Evaluation", 9)]),
 "qwq-32b": ([("Arithmetic Computation Steps", 29), ("Speculating answer choices", 17), ("Meta-Cognitive Check-ins", 11)],
             [("Arithmetic Computation Steps", 27), ("Meta-Cognitive Check-ins", 18), ("Recall of Standard Equations", 16)]),
}
# 표 5 조향 토큰 비율(%) (GSM8K, MATH500) - 사전 크기와 함께 본다
DICT = {k: len(v) for k, v in TAX.items()}
EXPECT = {"orz-0.5b": 10, "orz-1.5b": 10, "orz-7b": 10, "r1-math1.5b": 15, "r1-llama8b": 15, "r1-14b": 5, "r1-32b": 15, "orz-32b": 15, "qwq-32b": 10}
assert DICT == EXPECT, (DICT, EXPECT)  # 부록 G 표 제목의 사전 크기와 옮긴 범주 수가 같은지

fam_ids = list(FAM)
R = {"families": FAM, "dict_counts": {}, "top3_mass": {}, "listed_mass_pct": {}}
for k in TAX:
    R["dict_counts"][k] = {f: sum(1 for v in TAX[k].values() if v == f) for f in fam_ids}
    tops = {}
    for bi, (b, top) in enumerate(zip(("GSM8K", "MATH500"), T4[k])):
        t = {f: 0.0 for f in fam_ids}
        for name, pct in top:
            t[TAX[k][name]] += pct  # 이름이 부록 G에 없으면 KeyError
        tops[b] = t
    R["top3_mass"][k] = tops
    R["listed_mass_pct"][k] = {b: sum(p for _, p in top) for b, top in zip(("GSM8K", "MATH500"), T4[k])}

def pair_share(k):
    """두 벤치마크 평균, 상위 3개 질량 중 묶음 비중(%). 표에 적힌 질량 합으로 나눈다."""
    out = {}
    for f in fam_ids:
        v = []
        for b in ("GSM8K", "MATH500"):
            v.append(100 * R["top3_mass"][k][b][f] / R["listed_mass_pct"][k][b])
        out[f] = sum(v) / 2
    return out
def pair_abs(k):
    return {f: (R["top3_mass"][k]["GSM8K"][f] + R["top3_mass"][k]["MATH500"][f]) / 2 for f in fam_ids}
R["pair_share_of_listed"] = {k: pair_share(k) for k in TAX}
R["pair_abs_pct_of_steered"] = {k: pair_abs(k) for k in TAX}
R["pair_listed_mass_mean"] = {k: sum(R["listed_mass_pct"][k].values()) / 2 for k in TAX}

def mean(x): return sum(x) / len(x)
def perm_p(a, b):
    allv = a + b; na = len(a); obs = abs(mean(a) - mean(b)); tot = hit = 0
    for idx in itertools.combinations(range(len(allv)), na):
        s = set(idx); x = [allv[i] for i in idx]; y = [allv[i] for i in range(len(allv)) if i not in s]
        tot += 1; hit += abs(mean(x) - mean(y)) >= obs - 1e-12
    return hit / tot, tot
groups = {"RL(4)": [k for k in GROUP if GROUP[k] == "RL"], "SFT(4)": [k for k in GROUP if GROUP[k] == "SFT"],
          "SFT_Qwen(3)": ["r1-math1.5b", "r1-14b", "r1-32b"], "SFT_nonLlama": ["r1-math1.5b", "r1-14b", "r1-32b"]}
R["group_mean_share_of_listed"] = {g: {f: mean([R["pair_share_of_listed"][k][f] for k in ks]) for f in fam_ids} for g, ks in groups.items() if g != "SFT_nonLlama"}
R["group_mean_abs_pct"] = {g: {f: mean([R["pair_abs_pct_of_steered"][k][f] for k in ks]) for f in fam_ids} for g, ks in groups.items() if g != "SFT_nonLlama"}
R["group_dict_counts_mean_frac"] = {g: {f: mean([R["dict_counts"][k][f] / DICT[k] for k in ks]) for f in fam_ids} for g, ks in groups.items() if g != "SFT_nonLlama"}
# RL(4) 대 SFT(4), RL(4) 대 SFT_Qwen(3): 묶음별 정확 순열 검정(전수 열거)
R["perm"] = {}
for name, A, B in (("RL4_vs_SFT4", groups["RL(4)"], groups["SFT(4)"]), ("RL4_vs_SFTQwen3", groups["RL(4)"], groups["SFT_Qwen(3)"])):
    R["perm"][name] = {}
    for f in fam_ids:
        a = [R["pair_share_of_listed"][k][f] for k in A]; b = [R["pair_share_of_listed"][k][f] for k in B]
        p, tot = perm_p(a, b)
        R["perm"][name][f] = {"RL_mean": mean(a), "SFT_mean": mean(b), "diff": mean(a) - mean(b), "p": p, "n_partitions": tot}
# 같은 기반 Qwen2.5-32B 세 모델
R["same_base_32B"] = {k: {f: round(v, 1) for f, v in R["pair_share_of_listed"][k].items() if v > 0} for k in ("orz-32b", "r1-32b", "qwq-32b")}
# 분류 체계 밖 범주 이름이 겹치는 정도(같은 이름이 RL·SFT 양쪽에 나오는가)
names = {k: set(TAX[k]) for k in TAX}
shared = {}
for k1, k2 in itertools.combinations(TAX, 2):
    s = names[k1] & names[k2]
    if s: shared[f"{k1}|{k2}"] = sorted(s)
R["identical_title_overlap"] = shared
json.dump(R, open(HERE / "r8_taxonomy_results.json", "w"), ensure_ascii=False, indent=1)

short = {k: v for k, v in FAM.items()}
print("사전 구성(범주 수):")
for k in TAX: print(" ", k, {f: n for f, n in R["dict_counts"][k].items() if n})
print("상위3 표기 질량 평균(%):", {k: round(v, 1) for k, v in R["pair_listed_mass_mean"].items()})
print("묶음별 상위3 질량 비중(%), 쌍:")
for k in TAX: print(" ", k, {f: round(v) for f, v in R["pair_share_of_listed"][k].items() if v > 0})
for g in R["group_mean_share_of_listed"]: print(g, {f: round(v, 1) for f, v in R["group_mean_share_of_listed"][g].items() if v > 0})
for n in R["perm"]:
    print(n); [print("  ", f, {q: round(x, 3) for q, x in v.items()}) for f, v in R["perm"][n].items()]
print("32B 같은 기반:", R["same_base_32B"]); print("같은 이름 겹침:", shared)
