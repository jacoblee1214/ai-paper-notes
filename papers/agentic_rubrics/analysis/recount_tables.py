"""표 산술 재계산: 본문 주장 대 표, 비용 합, 무작위-오라클 구간 안 위치, 값의 격자 점검, 그림 3 히스토그램의 AUC·문턱 혼동.
입력은 table_data.py의 전사값과 fig3_extract_results.json. 결과: recount_tables_results.json
실행: 이 폴더에서 python3 -I recount_tables.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from math import comb
import numpy as np
from table_data import *

HERE = os.path.dirname(os.path.abspath(__file__))
res = {}

# 1. 본문 주장 대 표
claims = {
 "Q32B 루브릭 - 패치 분류기 (본문 +3.5)": round(FIG2["Agentic Rubrics"][0] - FIG2["Patch Classifier"][0], 1),
 "Q32B 루브릭 - 에이전트 패치 유사도 (본문 +4.6)": round(FIG2["Agentic Rubrics"][0] - FIG2["Agentic Patch Similarity"][0], 1),
 "Coder 루브릭 - 패치 분류기 (본문 +4.0)": round(FIG2["Agentic Rubrics"][1] - FIG2["Patch Classifier"][1], 1),
 "Coder 루브릭 - 에이전트 패치 유사도 (본문 +4.6)": round(FIG2["Agentic Rubrics"][1] - FIG2["Agentic Patch Similarity"][1], 1),
 "Q32B 루브릭 - 표 4의 패치 유사도 36.6": round(40.6 - 36.6, 1),
}
res["claims"] = claims
res["margin_to_strongest_baseline"] = {
    "Qwen3-32B": round(FIG2["Agentic Rubrics"][0] - max(FIG2[b][0] for b in BASELINES), 1),
    "Qwen3-Coder": round(FIG2["Agentic Rubrics"][1] - max(FIG2[b][1] for b in BASELINES), 1)}

# 2. 비용 합과 비율
cost = {}
for k, (a, g, calls, b16) in TABLE4.items():
    tot = a + 16 * g
    cost[k] = {"artifact": a, "grading_per_rollout": g, "total_16": round(tot, 3), "text_total": TABLE4_TOTAL_TEXT[k],
               "match": abs(tot - TABLE4_TOTAL_TEXT[k]) < 0.0006, "best16": b16,
               "usd_per_pp_over_random": round(tot / (b16 - FIG2["Random Pass@16"][0]), 4)}
res["cost"] = cost
res["cost_rubric_vs_patchsim_ratio"] = round(cost["Rubrics"]["total_16"] / cost["Patch Sim."]["total_16"], 3)
res["cost_rubric_vs_tests_ratio"] = round(cost["Rubrics"]["total_16"] / cost["Tests"]["total_16"], 3)
# 패치 분류기(산출물 없음)의 비용은 논문에 없다. 판정 호출 16회 x 루브릭 판정 비용(0.003)을 하한 근사로 두면:
res["patch_classifier_cost_not_reported"] = {"rough_16_calls_at_rubric_grading_cost": round(16 * 0.003, 3),
                                             "rubric_extra_per_instance": round(cost["Rubrics"]["total_16"] - 16 * 0.003, 3)}

# 3. 무작위-오라클 구간 안의 위치 (정규화 이득)
pos = {}
for gi, g in enumerate(["Qwen3-32B", "Qwen3-Coder"]):
    r, o = FIG2["Random Pass@16"][gi], FIG2["Oracle Pass@16"][gi]
    pos[g] = {"random": r, "oracle": o, "gap": round(o - r, 1)}
    for name in ["Self-Consistency", "Patch Classifier", "Agentic Tests", "Agentic Patch Similarity", "Agentic Rubrics"]:
        v = FIG2[name][gi]
        pos[g][name] = {"gain_pp": round(v - r, 1), "fraction_of_gap": round((v - r) / (o - r), 3),
                        "tasks_to_oracle": round((o - v) * N_TASKS / 100, 1)}
res["position_in_random_oracle_gap"] = pos

# 4. 비에이전트 루브릭 절제를 표와 맞대 본다
na = {"Qwen3-32B": round(40.6 - NONAGENTIC_DROP["Qwen3-32B"], 1), "Qwen3-Coder": round(54.2 - NONAGENTIC_DROP["Qwen3-Coder"], 1)}
res["nonagentic_rubric_implied"] = na
res["nonagentic_vs_patch_classifier"] = {"Qwen3-32B": round(na["Qwen3-32B"] - 37.1, 1), "Qwen3-Coder": round(na["Qwen3-Coder"] - 50.2, 1)}
res["nonagentic_drop_in_tasks"] = {k: v * N_TASKS / 100 for k, v in NONAGENTIC_DROP.items()}
res["judge_sensitivity_tasks"] = {"gpt5mini_to_high_pp": round(55.0 - 52.6, 1), "tasks": round((55.0 - 52.6) * 5, 1)}

# 5. 500문항에서 나올 수 있는 값의 격자(0.2%p 배수) 점검: 선택 규칙의 Best@16 값만(무작위는 8000롤아웃 평균이라 제외)
sel = {"Oracle Q": 51.4, "Oracle C": 65.6, "SC Q": 33.2, "SC C": 47.6, "PC Q": 37.1, "PC C": 50.2, "Tests Q": 33.6, "Tests C": 49.0,
       "PS Q": 35.0, "PS C": 49.6, "Rub Q": 40.6, "Rub C": 54.2, "PS(T4) Q": 36.6, "mini": 52.6, "med": 54.3, "high": 55.0}
off = {k: v for k, v in sel.items() if abs(v * 5 - round(v * 5)) > 1e-6}
n = len(sel); m_off = len(off)
# 한 자리 소수가 임의 값이라면 0.2의 배수일 확률은 1/2. 배수가 아닌 값이 m_off개 이하일 확률
p_grid = sum(comb(n, k) for k in range(0, m_off + 1)) / 2 ** n
res["grid_check"] = {"n_values": n, "off_grid": off, "p_if_random_tenths": p_grid}

# 6. 부분 오류: 판정 불안정(flaky) Fisher 정확 검정, Wilson 구간
def wilson(x, n, z=1.959964):
    p = x / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 4), round(c + h, 4)
from scipy.stats import fisher_exact
f = fisher_exact([[2, 98], [9, 91]])
res["flaky"] = {"sonnet": [2, 100, wilson(2, 100)], "qwen32b": [9, 100, wilson(9, 100)], "fisher_p": round(f[1], 4),
                "caveat": "항목 100개는 과제 20개 x 5항목이라 군집, 판정한 패치가 어느 것인지 불명"}
res["parse_text_vs_figure"] = {"sonnet_text": PARSE_OK_TEXT_SONNET, "sonnet_figure": PARSE_OK["Sonnet-4.5"]}

# 7. 그림 3 히스토그램(우리가 픽셀에서 읽음)으로 AUC와 문턱 혼동
d = json.load(open(os.path.join(HERE, "fig3_extract_results.json")))
fail = np.array(d["fail_pct"]); pas_raw = np.array(d["pass_pct"])
fail = fail / fail.sum()
# 초록 막대의 합이 97.5라 2.5%p가 빠졌다(0.2%p 이하의 낮은 막대는 테두리에 가려 색이 안 잡힘). 두 가지로 본다:
#  (가) 합이 1이 되게 비례 정규화, (나) 빠진 질량을 0.32-0.60 구간에 고르게 둠(낮은 점수 쪽 꼬리)
pas = pas_raw / pas_raw.sum()
pas_b = pas_raw / 100.0
miss = 1.0 - pas_b.sum()
pas_b = pas_b.copy(); pas_b[8:15] += miss / 7
edges = np.array(d["bin_edges"])
auc = float(sum(pas[i] * (fail[:i].sum() + 0.5 * fail[i]) for i in range(25)))
auc_b = float(sum(pas_b[i] * (fail[:i].sum() + 0.5 * fail[i]) for i in range(25)))
prev = FIG2["Random Pass@16"][0] / 100       # Qwen3-32B 롤아웃의 해결률 = 해결 비율(양성 비율)

def tail(w, t):   # 점수 >= t 인 비율 (구간 안은 균등 가정)
    s = 0.0
    for i in range(25):
        lo, hi = edges[i], edges[i + 1]
        if lo >= t - 1e-9: s += w[i]
        elif hi > t: s += w[i] * (hi - t) / (hi - lo)
    return s
conf = {}
for t in [0.5, 0.6, 0.7, 0.8, 0.9]:
    tpr, fpr = tail(pas, t), tail(fail, t)
    prec = prev * tpr / (prev * tpr + (1 - prev) * fpr)
    conf[str(t)] = {"TPR(해결 패치 수용)": round(tpr, 3), "FPR(실패 패치 수용)": round(fpr, 3),
                    "정밀도(수용 중 실제 해결)": round(prec, 3), "수용 중 실패 비율": round(1 - prec, 3),
                    "전체 롤아웃 중 거짓 수용": round((1 - prev) * fpr, 3), "전체 롤아웃 중 거짓 기각": round(prev * (1 - tpr), 3)}
conf_b = {}
for t in [0.7]:
    tpr, fpr = tail(pas_b, t), tail(fail, t)
    conf_b[str(t)] = {"TPR": round(tpr, 3), "FPR": round(fpr, 3), "정밀도": round(prev * tpr / (prev * tpr + (1 - prev) * fpr), 3)}
res["fig3"] = {"AUC_from_binned_histogram": round(auc, 3), "AUC_missing_mass_variant": round(auc_b, 3), "variant_0.7": conf_b, "missing_pass_mass": round(miss, 3), "AUC_reported": ROC_AUC, "prevalence": prev, "threshold_table": conf,
               "bin_sums_raw": [d["fail_sum"], d["pass_sum"]],
               "caveat": "막대 높이를 픽셀에서 읽은 근사(막대당 +-0.2%p). 과제 간 난이도와 섞인 풀링 분포이고 과제 안 선택 정확도와 다름"}
# 같은 히스토그램의 중앙값과 GT 통과 패치의 점수 분포
cdf_p = np.cumsum(pas); cdf_f = np.cumsum(fail)
res["fig3"]["pass_rollouts_below_0.7"] = round(1 - tail(pas, 0.7), 3)
res["fig3"]["fail_rollouts_at_or_above_0.7"] = round(tail(fail, 0.7), 3)
res["fig3"]["fail_rollouts_above_0.9"] = round(tail(fail, 0.9), 3)
res["fig3"]["pass_rollouts_above_0.9"] = round(tail(pas, 0.9), 3)

# 8. 그림 5(b) 저효용 범주 묶음: 논문 분류 중 "구현·규칙 요구"에 해당하는 것의 합
unw = ["Over-Specified Fix", "Test Rules Mismatch", "Ref Patch Conflict", "Spec Clash", "Irrelevant Rule"]
res["fig5b_unwarranted_like"] = {"items": unw, "sum_pct_of_rejections": round(sum(FIG5B[k] for k in unw), 1),
                                 "redundant_or_eval": round(FIG5B["Redundant Signal"] + FIG5B["Eval Bug"], 1)}
res["fig5b_highutility_sum_check"] = round(sum(FIG5B[k] for k in ["Root Cause Missed", "Missing Edges", "API Break", "Rule Break", "Wrong Layer", "Scope Creep", "Other(Valid)", "Band-Aid Fix"]), 1)
res["fig5b_lowutility_sum_check"] = round(sum(FIG5B[k] for k in ["Over-Specified Fix", "Redundant Signal", "Test Rules Mismatch", "Ref Patch Conflict", "Eval Bug", "Spec Clash", "Irrelevant Rule", "Other(Spurious)"]), 1)
res["fig5a_sum_check"] = [round(sum(FIG5A[k] for k in ["Core Semantics", "API/Compat", "Structure/Scope", "Edge Coverage", "Other(Valid)"]), 1),
                          round(sum(FIG5A[k] for k in ["Low-Signal", "Over-Specified", "Spec Conflict", "Test Mismatch", "Other(Spurious)"]), 1)]

# 9. 루브릭 에이전트별 선택 성능과 패치 분류기 (Coder 롤아웃)
res["rubric_agent_vs_baselines_coder"] = {
    "text_frontier_54": 54, "text_qwen_coder_cwm_45": 45, "text_qwen32b_43": 43,
    "patch_classifier": 50.2, "agentic_tests": 49.0, "sft_q32b_rubric_read": FIG7_READ["Agentic Rubrics SFT"],
    "open_weight_vs_PC_pp": [round(45 - 50.2, 1), round(43 - 50.2, 1)],
    "sft_q32b_rubric_vs_PC_pp_on_q32b_rollouts": round(FIG7_READ["Agentic Rubrics SFT"] - 37.1, 1)}

json.dump(res, open(os.path.join(HERE, "recount_tables_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
