"""논문 표 사이의 일관성과 본문 주장 수치를 표에서 센다 (결정적 산술). 입력: analysis/paper_tables.json (parse_tables.py가 만듦)."""
import json, pathlib, sys
import numpy as np
from scipy.stats import kendalltau, binomtest
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from common import load_core, dd_array, decision_acc
tab = json.load(open(ROOT / "analysis" / "paper_tables.json"))
res = {}
T1L, T1R, T4, T5, T6, T17 = (tab[k] for k in ("table1_left_DA_bpb", "table1_right_abs_err_primary", "table4_snr_signal_noise", "table5", "table6", "table17"))
AVG = lambda n: ("Avg" in n) or n.startswith("OLMES")

# 1. 표 1 대 표 6(BPB 열) / 표 5(primary 절대 오차)
d1 = []
for n, v in T1L.items():
    if n in T6:
        d1.append((n, max(abs(a - b) for a, b in zip(v, T6[n][:4]))))
res["table1_vs_table6_bpb_DA"] = dict(n=len(d1), n_diff_over_0p15=sum(x > 0.15 for _, x in d1), rows_over_0p15=[(n, round(x, 2)) for n, x in d1 if x > 0.15])
d2 = []
for n, v in T1R.items():
    if n in T5:
        d2.append((n, max(abs(v[0] - T5[n][4]), abs(v[1] - T5[n][5]))))
res["table1_vs_table5_primary_abs_err"] = dict(n=len(d2), n_diff_over_0p015=sum(x > 0.015 for _, x in d2), rows_over=[(n, round(x, 3)) for n, x in d2 if x > 0.015])

# 2. 본문 주장 개수
ind1 = [n for n in T1L if not AVG(n) and n != "All 30-Task Avg." and "Task Avg" not in n]
ch = {n: T1L[n][3] - T1L[n][0] for n in ind1}
res["claim_DA_all_but_two"] = dict(n_tasks_table1=len(ind1), improved=sum(v > 0 for v in ch.values()), same=sum(v == 0 for v in ch.values()), worse=sum(v < 0 for v in ch.values()),
                                   worse_names=[n for n, v in ch.items() if v < 0], same_names=[n for n, v in ch.items() if v == 0], mean_change_pp=float(np.mean(list(ch.values()))))
ind6 = [n for n in T6 if not AVG(n) and "Task Avg" not in n]
res["claim_DA_table6_bpb"] = {k: dict(improved=sum(T6[n][3] - T6[n][0] > 0 for n in ind6), same=sum(T6[n][3] - T6[n][0] == 0 for n in ind6), worse=sum(T6[n][3] - T6[n][0] < 0 for n in ind6)) for k in ("bpb",)}
res["claim_DA_table6_bpb"]["n_tasks"] = len(ind6)
# 변화가 있는 과제만 (체크포인트가 하나뿐인 과제는 열이 같음)
chg = [n for n in ind6 if len({round(x, 2) for x in T6[n][:4]}) > 1]
res["claim_DA_table6_bpb"]["tasks_with_any_column_difference"] = len(chg)
res["claim_DA_table6_bpb"]["improved_among_changed"] = sum(T6[n][3] > T6[n][0] for n in chg)
res["claim_DA_table6_bpb"]["worse_among_changed"] = sum(T6[n][3] < T6[n][0] for n in chg)
# 표 5: 예측 오차 평균 훈련 (20/30)
ind5 = [n for n in T5 if not AVG(n) and "Task Avg" not in n]
res["claim_scaling_err_avg_train"] = {"n_tasks": len(ind5),
    "primary_abs_improved": sum(T5[n][5] < T5[n][4] for n in ind5), "primary_abs_same": sum(T5[n][5] == T5[n][4] for n in ind5), "primary_abs_worse": sum(T5[n][5] > T5[n][4] for n in ind5),
    "primary_rel_improved": sum(T5[n][7] < T5[n][6] for n in ind5), "bpb_abs_improved": sum(T5[n][1] < T5[n][0] for n in ind5), "bpb_rel_improved": sum(T5[n][3] < T5[n][2] for n in ind5)}
# '모든 과제 중 두 과제만 빼고 개선'의 정체: 세 가지 평균 방식 중 하나라도 개선이면 개선으로 센 것인가
nonstar = [n for n in ind1 if len({round(x, 2) for x in T1L[n]}) > 1]
res["claim_DA_all_but_two"]["n_nonconstant_tasks"] = len(nonstar)
res["claim_DA_all_but_two"]["any_of_3_variants_improves"] = sum(max(T1L[n][1:]) > T1L[n][0] for n in nonstar)
res["claim_DA_all_but_two"]["fail_any_of_3"] = [n for n in nonstar if not max(T1L[n][1:]) > T1L[n][0]]
res["claim_DA_all_but_two"]["avg_both_improves"] = sum(T1L[n][3] > T1L[n][0] for n in nonstar)
res["claim_DA_all_but_two"]["avg_both_worse"] = sum(T1L[n][3] < T1L[n][0] for n in nonstar)
# 부호 검정 (개선 vs 악화, 같음 제외)
imp = res["claim_scaling_err_avg_train"]["primary_abs_improved"]; wo = res["claim_scaling_err_avg_train"]["primary_abs_worse"]
res["claim_scaling_err_avg_train"]["sign_test_p_primary_abs"] = float(binomtest(imp, imp + wo, 0.5).pvalue)
mag = [abs(T5[n][5] - T5[n][4]) for n in ind5]
res["claim_scaling_err_avg_train"]["median_abs_change_pp"] = float(np.median(mag))
# 표 17: BPB 전환
ind17 = [n for n in T17 if not AVG(n) and "Avg" not in n and n != "OLMES + Gen"]
res["claim_bpb_table17"] = dict(n_tasks=len(ind17), snr_higher=sum(T17[n][1] > T17[n][0] for n in ind17), DA_higher=sum(T17[n][5] > T17[n][4] for n in ind17), DA_same=sum(T17[n][5] == T17[n][4] for n in ind17),
                               DA_lower=sum(T17[n][5] < T17[n][4] for n in ind17), rel_err_lower=sum(T17[n][3] < T17[n][2] for n in ind17),
                               DA_higher_by_over_5pp=sum(T17[n][5] - T17[n][4] > 5 for n in ind17),
                               DA_lower_names=[n for n in ind17 if T17[n][5] < T17[n][4]], rel_err_higher_names=[n for n in ind17 if T17[n][3] >= T17[n][2]])
res["claim_bpb_table17"]["frac_DA_higher"] = res["claim_bpb_table17"]["DA_higher"] / len(ind17)
res["claim_bpb_table17"]["frac_rel_err_lower"] = res["claim_bpb_table17"]["rel_err_lower"] / len(ind17)
# 표 17의 개선이 어디에 몰렸나: 규모별(수학·코드 = 작은 모델이 우연 수준인 과제)
math_code = ["Minerva MATH", "GSM+", "GSM Symb.", "GSM8K", "HumanEval", "HumanEval+", "MBPP", "MBPP+", "GSM Symb. P1", "Minerva MATH 500", "GSM Symb. P2"]
res["claim_bpb_table17"]["DA_gain_mean_pp_math_code"] = float(np.mean([T17[n][5] - T17[n][4] for n in math_code if n in T17]))
res["claim_bpb_table17"]["DA_gain_mean_pp_knowledge"] = float(np.mean([T17[n][5] - T17[n][4] for n in ind17 if n not in math_code]))
res["claim_bpb_table17"]["DA_gain_median_pp_knowledge"] = float(np.median([T17[n][5] - T17[n][4] for n in ind17 if n not in math_code]))
res["claim_bpb_table17"]["n_knowledge"] = len([n for n in ind17 if n not in math_code])
res["claim_bpb_table17"]["n_math_code"] = len([n for n in ind17 if n in math_code])

# 2b. 수학·코드 과제의 작은 모델(150M) 점수에 동률이 얼마나 많은가 (primary 대 BPB)
dd0 = load_core(["datadecide"]); tie = {}
for t, nm in [("gsm8k", "GSM8K"), ("minerva", "Minerva MATH"), ("codex_humaneval", "HumanEval"), ("mbpp", "MBPP"), ("gsm_plus", "GSM+"), ("arc_easy", "ARC Easy")]:
    out = {}
    for metric in ("primary_score", "logits_per_byte_corr"):
        _, A = dd_array(dd0, t, "150M", metric); _, B = dd_array(dd0, t, "1B", metric)
        s0, g0 = A[:, -1], B[:, -1]
        iu = np.triu_indices(len(s0), 1)
        tied_small = float((s0[:, None] == s0[None, :])[iu].mean())
        nt = (s0[:, None] != s0[None, :])[iu]
        sd = np.sign(s0[:, None] - s0[None, :])[iu]; gd = np.sign(g0[:, None] - g0[None, :])[iu]
        out[metric] = dict(tied_pair_share_small=round(tied_small, 3), DA_repo_convention=round(decision_acc(s0, g0), 3), DA_untied_pairs_only=round(float((sd[nt] == gd[nt]).mean()), 3) if nt.any() else None, n_untied=int(nt.sum()))
    tie[nm] = out
res["ties_at_150M"] = tie

# 3. "30과제 평균" 결정 정확도의 값이 표마다 다르다
res["all30_DA_across_tables"] = dict(table1_final_bpb=T1L["All 30-Task Avg."][0], table1_both_bpb=T1L["All 30-Task Avg."][3], table6_final_bpb=T6["All 30-Task Avg."][0], table6_both_bpb=T6["All 30-Task Avg."][3],
                                     table6_final_primary=T6["All 30-Task Avg."][4], table6_both_primary=T6["All 30-Task Avg."][7], table17_primary=T17["All 30-Task Avg."][4], table17_bpb=T17["All 30-Task Avg."][5])

# 4. 표 4 산술 SNR = 신호/잡음 (반올림 오차 안인가)
bad = []
for n, rows in T4.items():
    for j, (snr, sg, nz) in enumerate(rows):
        lo = (sg - 0.0005) / (nz + 0.0005); hi = (sg + 0.0005) / max(nz - 0.0005, 1e-9)
        if not (lo - 0.005 <= snr <= hi + 0.005):
            bad.append((n, ["1.5B", "7B", "13B", "32B"][j], snr, round(sg / nz, 2), round(lo, 2), round(hi, 2)))
res["table4_arith"] = dict(n_cells=sum(len(v) for v in T4.values()), n_outside_rounding=len(bad), cells=bad)
# 표 4: 같은 과제의 규모에 따른 SNR 단조성 (포화 서사 점검)
res["table4_nonmonotone"] = {n: [r[0] for r in rows] for n, rows in T4.items() if n in ("MMLU", "TriviaQA", "HellaSwag", "SocialIQA", "ARC Easy")}
# 다중과제 평균의 잡음이 구성 과제 잡음의 최댓값보다 큰가 (식 정의상 불가능에 가까움)
ks = ["HellaSwag", "TriviaQA", "Jeopardy", "AutoBencher", "MMLU Pro", "MMLU", "PIQA", "WinoGrande", "CommonsenseQA", "DROP", "ARC Challenge", "SocialIQA", "MedMCQA", "ARC Easy", "SQuAD", "AGI Eval", "BoolQ", "OpenBookQA"]
res["table4_multitask_noise_vs_max_component"] = {}
for j, sz in enumerate(["1.5B", "7B", "13B", "32B"]):
    comp = max(T4[n][j][2] for n in ks)
    res["table4_multitask_noise_vs_max_component"][sz] = dict(max_component_noise=comp, knowledge_avg_noise=T4["Knowledge Tasks"][j][2], all_tasks_noise=T4["All Tasks"][j][2],
                                                             knowledge_exceeds=bool(T4["Knowledge Tasks"][j][2] > comp))

# 5. 켄달 타우와 결정 정확도 항등식 (실제 점수, 동률 없음 확인)
dd = load_core(["datadecide"]); ok = []
for t in ["arc_easy", "hellaswag", "mmlu", "piqa"]:
    _, A = dd_array(dd, t, "150M"); _, B = dd_array(dd, t, "1B")
    s, g = A[:, -1], B[:, -1]
    tau = kendalltau(s, g).statistic; da = decision_acc(s, g)
    ok.append(dict(task=t, tau=float(tau), two_da_minus_1=2 * da - 1, ties=bool(len(set(s)) < len(s) or len(set(g)) < len(g))))
res["kendall_identity"] = ok
# 6. 표 3: 신호 척도 사이 R^2 차이
res["table3_top3"] = dict(rel_dispersion=0.5687, rel_std=0.5657, rel_mean_pairwise=0.5458, diff_top2=0.5687 - 0.5657)
json.dump(res, open(ROOT / "analysis" / "table_checks_results.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
