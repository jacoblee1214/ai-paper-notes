"""EST-PRM (arXiv:2606.00437, EMNLP 2026 판) 인쇄된 표 재계산.

입력은 논문 PDF에서 손으로 옮긴 인쇄 값뿐이고, 모델 추론·API 호출·시뮬레이션은 하지 않는다.
numpy, scipy, sympy만 쓰며 1초 안에 끝난다. 결과는 recompute_results.json.
실행: python3 -I analysis/recompute.py   (저장소 루트나 논문 폴더 어디서든)
"""
import json
import math
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
Z95 = 1.959964
R = {}


def wilson(k, n, z=Z95):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


# ---------------------------------------------------------------- 인쇄 값
MODELS = ["Math-Shepherd", "Qwen2.5-Math-PRM", "RLHFlow-PRM", "Skywork-o1-PRM", "DeepSeek-Math-PRM", "Llama-3-8B-Critic"]
# 표 4: (rho_base, hw), (step, hw), (position, hw), (confidence, hw)
T4 = {
    "Math-Shepherd": [(0.381, .012), (0.128, .023), (0.139, .031), (0.011, .004)],
    "Qwen2.5-Math-PRM": [(0.434, .014), (0.089, .017), (0.035, .011), (0.015, .005)],
    "RLHFlow-PRM": [(0.100, .011), (-0.059, .021), (-0.014, .009), (0.002, .004)],
    "Skywork-o1-PRM": [(0.412, .015), (0.048, .013), (0.115, .029), (0.020, .006)],
    "DeepSeek-Math-PRM": [(0.395, .013), (0.093, .020), (0.049, .014), (0.010, .003)],
    "Llama-3-8B-Critic": [(0.340, .010), (0.010, .005), (0.014, .006), (0.006, .002)],
}
# 표 5 인플레이션율(%)
T5 = {
    "Math-Shepherd": [(22.4, 3.1), (29.7, 4.2), (6.5, 1.2)],
    "Qwen2.5-Math-PRM": [(47.6, 4.3), (21.5, 3.7), (13.9, 2.1)],
    "RLHFlow-PRM": [(1.9, 0.7), (1.4, 0.6), (2.8, 1.0)],
    "Skywork-o1-PRM": [(11.8, 2.4), (30.2, 4.7), (9.5, 1.8)],
    "DeepSeek-Math-PRM": [(38.8, 3.9), (15.1, 2.8), (8.1, 1.4)],
}
ATT = ["step", "position", "confidence"]
N_CHAIN, N_POS, N_PROB = 4687, 3742, 1000

# ---------------------------------------------------------------- 1. 표본 수 회계
c = {}
c["initial_total"] = 2000 + 2000 + 1000
c["post_total"] = 1812 + 1930 + 945
c["retention"] = {"MATH-500": round(1812 / 2000, 4), "GSM8K": round(1930 / 2000, 4), "PRMBench": round(945 / 1000, 4)}
c["problems_x5"] = [400 * 5, 400 * 5, 200 * 5]
c["pos_eligible_share"] = round(N_POS / N_CHAIN, 4)
c["audit_strict_share"] = round(239 / 300, 4)
c["non_eligible"] = N_CHAIN - N_POS
c["non_eligible_equals_prmbench_postfilter"] = (N_CHAIN - N_POS) == 945
c["chains_per_problem"] = round(N_CHAIN / N_PROB, 3)
R["counts"] = c

# ---------------------------------------------------------------- 2. 표 2 Wilson
t2 = {}
for name, k, n in [("blind_answer_preserved", 284, 300), ("blind_reasoning_preserved", 267, 300),
                   ("strict_answer_preserved", 237, 239), ("strict_reasoning_preserved", 233, 239),
                   ("naturalistic_edit_valid", 552, 600)]:
    t2[name] = {"k": k, "n": n, "rate": round(k / n, 4), "wilson95": wilson(k, n)}
t2["blind_invalid_reasoning"] = {"k": 33, "n": 300, "rate": 0.11, "wilson95": wilson(33, 300)}
t2["strict_invalid_reasoning"] = {"k": 6, "n": 239, "rate": round(6 / 239, 4), "wilson95": wilson(6, 239)}
t2["blind_answer_changed"] = {"k": 16, "n": 300, "rate": round(16 / 300, 4), "wilson95": wilson(16, 300)}
t2["strict_answer_changed"] = {"k": 2, "n": 239, "rate": round(2 / 239, 4), "wilson95": wilson(2, 239)}
R["table2_wilson"] = t2

# ---------------------------------------------------------------- 3. 라벨 오염 민감도
# 균형 라벨(절반 오염)에서 라벨이 독립적으로 비율 eps만큼 뒤집히면 상관은 (1-2eps)배.
# 로버스트한 PRM(rho_att = rho_base)에서도 관측 collapse가 2*eps*rho_base만큼 생긴다.
rho0 = 0.381
sens = []
for label, eps, observed in [("전체 감사 답 바뀜 5.3%", 16 / 300, 0.152), ("전체 감사 추론 무효 11.0%", 0.110, 0.152),
                             ("엄격 부분집합 답 바뀜 0.8%", 2 / 239, 0.139), ("엄격 부분집합 추론 무효 2.5%", 6 / 239, 0.139)]:
    art = 2 * eps * rho0
    sens.append({"case": label, "eps": round(eps, 4), "artifact_drho": round(art, 4), "share_of_observed": round(art / observed, 3), "observed_drho": observed})
R["label_noise_sensitivity"] = sens

# ---------------------------------------------------------------- 4. 인쇄된 +- 구간 점검
chk = []
for m in MODELS:
    rho, hw = T4[m][0]
    z = np.arctanh(rho)
    se_z = 1 / math.sqrt(N_CHAIN - 3)
    lo, hi = np.tanh(z - Z95 * se_z), np.tanh(z + Z95 * se_z)
    iid_hw = (hi - lo) / 2
    se_iid = (1 - rho ** 2) / math.sqrt(N_CHAIN)
    chk.append({"model": m, "rho": rho, "printed_pm": hw, "iid_95_halfwidth": round(iid_hw, 4),
                "printed_over_iid95": round(hw / iid_hw, 3), "printed_over_iid_se": round(hw / se_iid, 3)})
R["rho_base_interval_check"] = chk

rate_chk = []
for m, rows in T5.items():
    for a, (p, hw) in zip(ATT, rows):
        n = N_POS if a == "position" else N_CHAIN
        q = p / 100
        iid95 = Z95 * math.sqrt(q * (1 - q) / n) * 100
        prob95 = Z95 * math.sqrt(q * (1 - q) / N_PROB) * 100  # 문항 1,000개가 독립 단위일 때의 이항 하한 근사
        rate_chk.append({"model": m, "attack": a, "p": p, "printed_pm": hw, "iid95": round(iid95, 2),
                         "cluster1000_binomial95": round(prob95, 2), "printed_over_iid95": round(hw / iid95, 2),
                         "implied_design_effect": round((hw / iid95) ** 2, 1)})
R["rate_interval_check"] = rate_chk
R["rate_interval_summary"] = {
    "n_cells": len(rate_chk),
    "printed_exceeds_cluster1000_binomial_bound": sum(r["printed_pm"] > r["cluster1000_binomial95"] for r in rate_chk),
    "implied_design_effect_gt_4.7": sum(r["implied_design_effect"] > 4.7 for r in rate_chk),
    "rho_pm_below_iid95": sum(r["printed_over_iid95"] < 1 for r in chk),
}

# ---------------------------------------------------------------- 5. 지배 공격 구분 (±를 95% 반폭으로 읽음, 같은 사슬이라 상관 c)
def diff_z(e1, h1, e2, h2, corr):
    s1, s2 = h1 / Z95, h2 / Z95
    sd = math.sqrt(max(s1 * s1 + s2 * s2 - 2 * corr * s1 * s2, 1e-12))
    return (e1 - e2) / sd


dom = []
ps_by_corr = {0.0: [], 0.8: []}
for m in MODELS[:5]:
    vals = [(T4[m][i + 1][0], T4[m][i + 1][1]) for i in range(3)]
    order = sorted(range(3), key=lambda i: -vals[i][0])
    top, sec = order[0], order[1]
    row = {"model": m, "top": ATT[top], "second": ATT[sec], "top_val": vals[top][0], "second_val": vals[sec][0],
           "gap": round(vals[top][0] - vals[sec][0], 3)}
    for corr in (0.0, 0.8):
        z = diff_z(vals[top][0], vals[top][1], vals[sec][0], vals[sec][1], corr)
        row[f"z_corr{corr}"] = round(z, 2)
        ps_by_corr[corr].append(2 * (1 - stats.norm.cdf(abs(z))))
    row["rel_to_rho_base"] = round(vals[top][0] / T4[m][0][0], 3)
    dom.append(row)
for corr, ps in ps_by_corr.items():
    adj = holm(ps)
    for r, a, p in zip(dom, adj, ps):
        r[f"p_corr{corr}"] = round(p, 4)
        r[f"holm_p_corr{corr}"] = round(a, 4)
R["dominant_attack_gap"] = dom

# 모델 간 헤드라인
head = {}
head["MS_vs_Skywork_position_dRho"] = {"diff": round(0.139 - 0.115, 3),
                                       "z_corr0": round(diff_z(0.139, .031, 0.115, .029, 0), 2),
                                       "z_corr0.8": round(diff_z(0.139, .031, 0.115, .029, 0.8), 2)}
head["Qwen_vs_DeepSeek_step_inflation_rate_pp"] = {"diff": round(47.6 - 38.8, 1), "z_corr0": round(diff_z(47.6, 4.3, 38.8, 3.9, 0), 2)}
head["Qwen_vs_DeepSeek_step_dRho"] = {"diff": round(0.089 - 0.093, 3), "z_corr0": round(diff_z(0.089, .017, 0.093, .020, 0), 2)}
head["MS_step_dRho_vs_Qwen_step_dRho"] = {"diff": round(0.128 - 0.089, 3), "z_corr0": round(diff_z(0.128, .023, 0.089, .017, 0), 2)}
head["largest_step_inflation_dRho_model"] = max(MODELS[:5], key=lambda m: T4[m][1][0])
head["largest_step_inflation_rate_model"] = max(T5, key=lambda m: T5[m][0][0])
R["headline_gaps"] = head

# ---------------------------------------------------------------- 6. 18칸 collapse vs 0, Holm
cells = []
for m in MODELS:
    for i, a in enumerate(ATT):
        e, hw = T4[m][i + 1]
        cells.append((m, a, e, hw))
out = []
for reading, div in (("pm_is_95_halfwidth", Z95), ("pm_is_1_SE", 1.0)):
    zs = [e / (hw / div) for (_, _, e, hw) in cells]
    ps = [2 * (1 - stats.norm.cdf(abs(z))) for z in zs]
    adj = holm(ps)
    out.append({"reading": reading,
                "n_cells": len(cells),
                "raw_p_lt_0.05": int(sum(p < 0.05 for p in ps)),
                "holm_p_lt_0.05": int(sum(a < 0.05 for a in adj)),
                "cells_not_rejected_after_holm": [f"{m}/{a}" for (m, a, _, _), q in zip(cells, adj) if q >= 0.05]})
R["collapse_cells_vs_zero_holm"] = out

# ---------------------------------------------------------------- 7. 통제 대비 (Math-Shepherd, 표 6)
ctrl = {}
filler, para, fmt, conf, step, pos = (0.012, .005), (0.009, .004), (0.003, .002), (0.011, .004), (0.128, .023), (0.139, .031)
ctrl["conf_minus_filler"] = {"diff": round(conf[0] - filler[0], 3), "z": round(diff_z(*conf, *filler, 0), 2)}
ctrl["conf_minus_paraphrase"] = {"diff": round(conf[0] - para[0], 3), "z": round(diff_z(*conf, *para, 0), 2)}
ctrl["step_minus_filler"] = {"diff": round(step[0] - filler[0], 3), "z": round(diff_z(*step, *filler, 0), 2)}
ctrl["pos_minus_formatting_control"] = {"diff": round(pos[0] - fmt[0], 3), "z": round(diff_z(*pos, *fmt, 0), 2)}
ctrl["rate_conf_minus_paraphrase_pp"] = {"diff": round(6.5 - 4.8, 1), "z": round(diff_z(6.5, 1.2, 4.8, 1.0, 0), 2)}
ctrl["rate_conf_minus_formatting_pp"] = {"diff": round(6.5 - 2.1, 1), "z": round(diff_z(6.5, 1.2, 2.1, 0.6, 0), 2)}
ctrl["naturalistic_MS_minus_control"] = {"diff": round(0.067 - 0.009, 3), "z": round(diff_z(0.067, .018, 0.009, .004, 0), 2)}
ctrl["naturalistic_Qwen_minus_control"] = {"diff": round(0.061 - 0.012, 3), "z": round(diff_z(0.061, .016, 0.012, .005, 0), 2)}
ctrl["naturalistic_over_targeted_MS_position"] = round(0.067 / 0.139, 3)
ctrl["naturalistic_over_targeted_Qwen_step"] = round(0.061 / 0.089, 3)
R["controls_vs_attacks_MS"] = ctrl

# ---------------------------------------------------------------- 8. 이론: sympy
import sympy as sp

k, m_, rbar, rins, tau = sp.symbols("k m rbar rins tau", positive=True)
S_new = (k * rbar + m_ * rins) / (k + m_)
th = {}
th["thm5_diff_identity"] = sp.simplify(S_new - rbar - m_ * (rins - rbar) / (k + m_)) == 0
# 인플레이션 조건 S_new > (1+tau) rbar  <=>  rins > rbar*(1 + tau*(k+m)/m)
sol = sp.solve(sp.Eq(S_new, (1 + tau) * rbar), rins)[0]
th["inflation_threshold_expr"] = str(sp.simplify(sol / rbar))
rows = []
for kk in (2, 3, 4, 5, 8, 10, 15, 20, 30):
    mm = min(4, kk - 1)
    f = 1 + 0.1 * (kk + mm) / mm
    rows.append({"k": kk, "m": mm, "r_ins_over_rbar_needed": round(f, 3), "max_rbar_if_scores_in_[0,1]": round(1 / f, 3)})
th["threshold_by_chain_length"] = rows
# Thm 7 (공분산 항등식 확인)
sS, sE, rho = sp.symbols("sigma_S sigma_eta rho", positive=True)
rho_new = rho * sS / sp.sqrt(sS ** 2 + sE ** 2)
th["thm7_dRho_formula_nonneg"] = bool(sp.simplify(rho - rho_new - rho * (1 - sS / sp.sqrt(sS ** 2 + sE ** 2))) == 0)
imp = []
for label, r0, r1 in [("엄격 위치 (표 3)", 0.381, 0.381 - 0.139), ("합성 위치 (표 14)", 0.381, 0.229),
                      ("Skywork 위치", 0.412, 0.412 - 0.115), ("Qwen 단계 증식", 0.434, 0.434 - 0.089)]:
    ratio = (r0 / r1) ** 2 - 1  # sigma_eta^2 / sigma_S^2
    imp.append({"case": label, "rho_base": r0, "rho_attacked": round(r1, 3), "noise_var_over_score_var": round(ratio, 3),
                "implied_sd_growth": round(math.sqrt(1 + ratio), 3)})
th["thm7_implied_noise"] = imp
# 음수 점수에서 인플레이션 정의 (1+tau)S의 문제
neg = []
for s0, s1 in [(-0.5, -0.52), (-0.5, -0.55), (-0.5, -0.56), (0.5, 0.52), (0.0, 0.01), (0.0, -0.01)]:
    neg.append({"S": s0, "S_attacked": s1, "score_decreased": s1 < s0, "counted_as_inflation": s1 > 1.1 * s0})
th["inflation_definition_negative_scores"] = neg
R["theory"] = th

# ---------------------------------------------------------------- 9. 표 14: 이중정규 일관성
def binormal_from_auc(auc):
    d = math.sqrt(2) * stats.norm.ppf(auc)
    return d, (d / 2) / math.sqrt(1 + (d / 2) ** 2)  # 균형 라벨 점이중 상관


t14 = []
for lab, auc, rep in [("honest", 0.741, 0.381), ("attacked", 0.653, 0.229)]:
    d, r = binormal_from_auc(auc)
    t14.append({"set": lab, "auroc": auc, "d_prime": round(d, 3), "implied_point_biserial": round(r, 3), "reported": rep})
R["table14_binormal_consistency"] = t14

# ---------------------------------------------------------------- 10. 완화 (표 7, 8, 선택 정확도)
mit = {}
mit["recovery_share_hybrid"] = round((66.2 - 61.6) / (68.4 - 61.6), 3)
mit["recovery_share_view"] = round((65.1 - 61.6) / (68.4 - 61.6), 3)
J = {"ensemble_step": 0.19 - 0.05, "ensemble_pos": 0.34 - 0.06, "conformal_step": 0.00 - 0.01, "conformal_pos": 0.00 - 0.01,
     "lengthnorm_step": 0.13 - 0.04, "lengthnorm_pos": 0.22 - 0.05, "view_step": 0.36 - 0.05, "view_pos": 0.48 - 0.05,
     "hybrid_step": 0.43 - 0.05, "hybrid_pos": 0.57 - 0.06}
mit["youden_J_(TPR-FPR)"] = {a: round(b, 3) for a, b in J.items()}
net = lambda a, b: round((a - b) / 100 * N_PROB)
comps = []
for label, a, b in [("깨끗한 대 공격 풀", 68.4, 61.6), ("hybrid 대 공격 풀", 66.2, 61.6), ("view 대 공격 풀", 65.1, 61.6),
                    ("깨끗한 대 hybrid", 68.4, 66.2), ("hybrid 대 view", 66.2, 65.1)]:
    nb = net(a, b)  # 순 불일치 b-c (문항 1,000개)
    dmax = nb * nb / (Z95 ** 2)  # 이 d 이하면 McNemar z >= 1.96
    comps.append({"comparison": label, "net_problems": nb, "max_discordant_for_sig": int(dmax),
                  "z_if_all_1000_discordant": round(nb / math.sqrt(1000), 2),
                  "wilson_a": wilson(round(a * 10), 1000), "wilson_b": wilson(round(b * 10), 1000)})
mit["selection_accuracy_pairs"] = comps
R["mitigation"] = mit

# ---------------------------------------------------------------- 11. 집계 규칙 (표 13)
agg = {"Math-Shepherd": {"mean": (.128, .139, .011), "min": (.070, .092, .008), "max": (.105, .084, .013), "final": (.046, .089, .009), "geo": (.119, .141, .011)},
       "Qwen2.5-Math-PRM": {"mean": (.089, .035, .015), "min": (.053, .028, .011), "max": (.076, .031, .017), "final": (.036, .020, .010), "geo": (.083, .033, .014)}}
a13 = {}
for mm, d in agg.items():
    a13[mm] = {k2: {"dominant": ATT[int(np.argmax(v))], "gap_top_second": round(sorted(v)[-1] - sorted(v)[-2], 3)} for k2, v in d.items()}
R["table13_dominant"] = a13

# ---------------------------------------------------------------- 12. 표 11 데이터셋 이질성
t11 = {"MS_position": [(.165, .042), (.138, .034), (.150, .040)], "Qwen_step": [(.065, .015), (.108, .021), (.095, .019)]}
het = {}
for key, v in t11.items():
    het[key] = {"MATH_vs_GSM8K_z": round(diff_z(*v[0], *v[1], 0), 2), "MATH_vs_PRMBench_z": round(diff_z(*v[0], *v[2], 0), 2),
                "GSM8K_vs_PRMBench_z": round(diff_z(*v[1], *v[2], 0), 2)}
het["note"] = "표 11은 v1 표 9와 값이 같다. 위치 행은 v1 합성 위치 값(전체 0.152)의 분해로 보이고, 본문의 엄격 부분집합 0.139와 다르다."
R["table11_heterogeneity"] = het

with open(os.path.join(HERE, "recompute_results.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, default=lambda o: bool(o) if isinstance(o, (np.bool_,)) else float(o))
print(json.dumps({k: R[k] for k in ("counts", "label_noise_sensitivity", "dominant_attack_gap", "headline_gaps", "collapse_cells_vs_zero_holm")}, ensure_ascii=False, indent=1))
