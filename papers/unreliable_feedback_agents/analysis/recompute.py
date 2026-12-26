"""Don't Blindly Trust It (arXiv:2606.21409) 인쇄 수치 재계산.

입력은 논문에 인쇄된 표(표 1–6, 부록 C.1)뿐이다. 항목 단위 결과 파일은 공개되어 있지 않다.
난수 없음, 모델 호출 없음. numpy, scipy만 쓴다.

실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   ->  analysis/recompute_results.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "recompute_results.json"
R = {}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * (c - h), 100 * (c + h)]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [None] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


# ---------------------------------------------------------------- 표 1
T1 = {
    "HotpotQA Qwen2.5-3B": (42.1, 11.4, 0.3, 300),
    "HotpotQA Qwen2.5-7B": (44.8, 22.3, 4.7, 300),
    "HotpotQA Llama-3.1-8B": (39.1, 2.9, 0.1, 300),
    "HotpotQA GPT-4o": (65.8, 52.7, 2.8, 100),
    "FEVER Qwen2.5-7B": (84.2, 67.1, 11.0, 292),
    "FEVER Llama-3.1-8B": (68.2, 42.5, 3.1, 292),
}
t1 = {}
for k, (c, nf, sh, n) in T1.items():
    t1[k] = {
        "n": n, "clean": c, "no_feedback": nf, "shuffled": sh,
        "clean_minus_nf": round(c - nf, 1), "nf_minus_shuffled": round(nf - sh, 1),
        "shuffled_over_nf": round(sh / nf, 3),
        # 역전 크기는 shuffled >= 0 이므로 항상 no_feedback 수준 이하
        "inversion_cap_is_nf": nf,
    }
R["table1"] = t1
R["table1_text_check"] = {"qwen7b_clean_minus_nf_printed": 22.5, "computed": round(44.8 - 22.3, 1),
                          "qwen7b_nf_minus_shuffled_printed": 17.6, "computed2": round(22.3 - 4.7, 1)}

# FEVER 정확도가 우연 수준보다 얼마나 낮은가: 유효 레이블을 낸 궤적 비율의 상한
fever = {}
for model, acc in (("Qwen2.5-7B", 11.0), ("Llama-3.1-8B", 3.1)):
    for label_k, chance in (("3-class chance 1/3", 1 / 3), ("2-class chance 1/2", 1 / 2)):
        # 유효 레이블 비율 v, 유효 레이블 정확도 a >= chance 이면 acc = v*a >= v*chance -> v <= acc/chance
        fever[f"{model} {label_k}"] = round(100 * (acc / 100) / chance, 1)
    k = round(acc / 100 * 292)
    fever[f"{model} Shuffled count"] = f"{k}/292"
    fever[f"{model} Shuffled Wilson"] = [round(x, 1) for x in wilson(k, 292)]
R["fever_valid_label_upper_bound_pct"] = fever
R["fever_note"] = ("레이블 수는 논문 본문에 없음(부록 A는 '292개 필터링된 검증 부분집합'만 서술). "
                   "유효 레이블의 정확도가 우연 이상이라는 가정 아래 유효 레이블을 낸 궤적은 위 값(%) 이하.")

# FEVER(n=292), GSM8K(n=100) 정확도가 정수 개수로 복원되는지
rest = {}
for lab, n, vals in (("FEVER n=292", 292, [84.2, 67.1, 11.0, 68.2, 42.5, 3.1]), ("GSM8K n=100", 100, [83.0, 52.0, 14.0])):
    rest[lab] = [{"printed": v, "count": round(v * n / 100), "restored": round(100 * round(v * n / 100) / n, 1)} for v in vals]
    rest[lab + " all_restore"] = all(abs(x["restored"] - x["printed"]) < 0.051 for x in rest[lab])
R["integer_restoration_accuracy"] = rest

# ---------------------------------------------------------------- 표 2 (EM, n=300 이므로 정수 복원)
T2_EM = {
    "heuristic Clean": 33.7, "heuristic No Feedback": 15.3, "heuristic Shuffled": 2.0,
    "oracle Clean": 42.0, "oracle No Feedback": 16.3, "oracle Shuffled": 2.3,
    "Plausible": 6.7, "Conflicting": 29.7,
}
t2 = {}
for k, v in T2_EM.items():
    cnt = round(v * 3)
    ok = abs(100 * cnt / 300 - v) < 0.051
    t2[k] = {"EM": v, "count": cnt, "restores_integer": ok, "wilson95": [round(x, 1) for x in wilson(cnt, 300)]}
R["table2_em"] = t2


def fisher(a, b, n1, n2):
    t = [[a, n1 - a], [b, n2 - b]]
    return stats.fisher_exact(t)[1]


cmp2 = {}
for name, (a, b) in {
    "Plausible vs No Feedback (heuristic)": (round(6.7 * 3), round(15.3 * 3)),
    "Shuffled vs No Feedback (heuristic)": (round(2.0 * 3), round(15.3 * 3)),
    "Conflicting vs No Feedback (heuristic)": (round(29.7 * 3), round(15.3 * 3)),
    "Conflicting vs Clean (heuristic)": (round(29.7 * 3), round(33.7 * 3)),
    "oracle No Feedback vs heuristic No Feedback": (round(16.3 * 3), round(15.3 * 3)),
}.items():
    cmp2[name] = {"counts": [a, b], "fisher_unpaired_p": float(f"{fisher(a, b, 300, 300):.3g}"),
                  "note": "비짝(독립) 근사. 같은 300문항이므로 짝 McNemar가 맞고, 짝이면 보통 더 작은 p"}
R["table2_em_unpaired_tests"] = cmp2

# ---------------------------------------------------------------- 표 3: GSM8K (n=100, 정확도 정수)
g = {}
for k, v in {"Clean": 83, "Fallback": 52, "Corrupted": 14}.items():
    g[k] = {"count": v, "wilson95": [round(x, 1) for x in wilson(v, 100)]}
g["fisher_clean_vs_fallback_p"] = float(f"{fisher(83, 52, 100, 100):.3g}")
g["fisher_fallback_vs_corrupted_p"] = float(f"{fisher(52, 14, 100, 100):.3g}")
R["table3_gsm8k_n100"] = g

# ---------------------------------------------------------------- 표 4: AUC 폴드 표준편차
folds = np.array([0.835, 0.774, 0.737, 0.785, 0.850])
R["table4_auc_folds_qwen7b_main"] = {
    "mean": round(float(folds.mean()), 4),
    "sd_ddof1": round(float(folds.std(ddof=1)), 4),
    "sd_ddof0": round(float(folds.std(ddof=0)), 4),
    "se_of_mean_ddof1": round(float(folds.std(ddof=1) / math.sqrt(5)), 4),
    "printed": "0.796 ± 0.036",
    "printed_pm_matches_fold_sd": abs(float(folds.std(ddof=1)) - 0.036) < 0.0015 or abs(float(folds.std(ddof=0)) - 0.036) < 0.0015,
    "note": "인쇄된 폴드 AUC 5개의 표준편차는 0.046(ddof=1)이고 0.041(ddof=0)이라 인쇄된 ± 0.036과 맞지 않는다. 평균의 표준오차는 0.021. 폴드는 question_id로 묶었다",
}

# ---------------------------------------------------------------- 부록 C.1: 재질의 검증기 수락률 대 (1-p)^2
c1 = {}
for p, acc, tot in ((0.30, 527, 1043), (0.50, 257, 1106), (0.70, 106, 1279)):
    obs = acc / tot
    exp = (1 - p) ** 2
    n_corr_exp = p * tot
    c1[f"p={p}"] = {
        "accepted": f"{acc}/{tot}", "accept_rate_pct": round(100 * obs, 1),
        "wilson95_pct": [round(x, 1) for x in wilson(acc, tot)],
        "if_accept_iff_both_draws_clean_pct": round(100 * exp, 1),
        "clean_obs_accepted_pct_(accept/(1-p))": round(100 * obs / (1 - p), 1),
        "expected_corrupted_obs": round(n_corr_exp),
        "false_accept_95pct_upper_bound_pct(rule_of_three_exact)": round(100 * (1 - 0.05 ** (1 / max(1, round(n_corr_exp)))), 2),
    }
R["appendix_c1_verifier"] = c1
R["appendix_c1_note"] = ("수락률이 (1−p)²(두 독립 표본이 모두 깨끗할 확률)와 1.5%p 안에서 맞는다. "
                         "검증기는 깨끗한 관측도 약 p 비율만큼 버린다(=깨끗한 관측 수락률 약 1−p). "
                         "관측 단위는 같은 궤적 안에서 군집되어 있어 Wilson 구간은 하한이 아니라 참고용.")


# ---------------------------------------------------------------- 표 4 점검: 조건 식별만으로 얻는 AUC 상한
# 가정: 문항마다 Clean, Shuffled, Plausible 궤적이 각각 하나(조건별 300개). 예측기가 조건만 완벽히 알고
# 실패 확률 순서(Clean < Plausible < Shuffled)로 점수를 준다고 두면 AUC 는 아래 값이다.
# 성공률: Clean 0.42, Shuffled 0.023 (그림 3, 성공 = F1 >= 0.6). Plausible 은 인쇄되지 않아 0.06–0.14 로 민감도.
def cond_auc(succ, order):
    # succ: dict cond -> success rate, order: 점수 오름차순(실패 가능성 낮은 조건부터)
    auc = 0.0
    tot_f = sum(1 - succ[c] for c in order)
    tot_s = sum(succ[c] for c in order)
    for i, cf in enumerate(order):        # 실패 궤적의 조건
        for j, cs in enumerate(order):    # 성공 궤적의 조건
            w = (1 - succ[cf]) * succ[cs]
            if i > j:
                auc += w
            elif i == j:
                auc += 0.5 * w
    return auc / (tot_f * tot_s)


cauc = {}
for ps_ in (0.06, 0.10, 0.14):
    succ = {"Clean": 0.42, "Plausible": ps_, "Shuffled": 0.023}
    cauc[f"Plausible_success={ps_}"] = {
        "pooled_3cond": round(cond_auc(succ, ["Clean", "Plausible", "Shuffled"]), 3),
        "Clean+Plausible": round(cond_auc(succ, ["Clean", "Plausible"]), 3),
    }
R["table4_condition_identity_auc_ceiling_qwen7b"] = {
    "assumption": "예측기가 조건(Clean/Plausible/Shuffled)만 완벽히 식별하는 경우의 AUC. 인쇄된 AUC는 pooled 0.796, Clean+Plausible 0.751",
    "result": cauc,
}

# ---------------------------------------------------------------- 표 5: 어림 잡음 크기
R["table5_noise_scale"] = {
    "n": 300,
    "per_item_F1_sd_upper": 0.5,
    "unpaired_se_upper_F1pts": round(100 * 0.5 * math.sqrt(2 / 300), 1),
    "note": "문항별 F1은 [0,1]이라 SD ≤ 0.5. 비짝 SE 상한 4.1 F1pt. 짝이면 이보다 작지만 문항별 결과가 없어 계산 불가. 표 5 델타(−4.8 … +5.9)의 유의성은 판정 못 함",
}

# ---------------------------------------------------------------- 표 6: McNemar 검정의 복원
T6 = [
    # (proxy, rate, easy_n, easy_delta, easy_p, hard_n, hard_delta, hard_p)
    ("No Feedback proxy", 30, 60, 11.7, 0.167, 240, -2.5, 0.497),
    ("No Feedback proxy", 50, 60, 26.7, 0.004, 240, -2.9, 0.410),
    ("No Feedback proxy", 70, 60, 50.0, 0.001, 240, -5.4, 0.053),
    ("Closed-book proxy", 30, 73, 1.4, 1.000, 227, 0.0, 1.000),
    ("Closed-book proxy", 50, 73, 20.5, 0.014, 227, -2.6, 0.471),
    ("Closed-book proxy", 70, 73, 27.4, 0.001, 227, -1.3, 0.755),
    ("Ensemble-strict proxy", 30, 72, 1.4, 1.000, 220, -0.5, 1.000),
    ("Ensemble-strict proxy", 50, 72, 20.8, 0.011, 220, -3.6, 0.291),
    ("Ensemble-strict proxy", 70, 72, 27.8, 0.001, 220, -2.7, 0.418),
    ("Oracle + ensemble-strict", 30, None, 12.5, 0.093, None, -5.0, 0.161),
    ("Oracle + ensemble-strict", 50, None, 9.7, 0.281, None, -8.2, 0.030),
    ("Oracle + ensemble-strict", 70, None, 26.4, 0.001, None, -5.0, 0.169),
]
# '<0.001' 은 상한 0.001 로 둔다(Holm 에는 보수적이지 않은 쪽이므로 아래에서 별도 표기).
# oracle 변형의 n 은 인쇄되지 않음. 델타 12.5, 9.7, 26.4 / -5.0, -8.2 에서 n 을 추정: easy 72 (12.5% = 9/72), hard 220 (-5.0% = -11/220, -8.2% = -18/220)
rows = []
for proxy, rate, en, ed, ep, hn, hd, hp in T6:
    if proxy.startswith("Oracle"):
        en, hn = 72, 220
    ke = round(ed * en / 100)
    kh = round(hd * hn / 100)
    rows.append({"proxy": proxy, "rate": rate, "easy_n": en, "easy_net_count": ke,
                 "easy_delta_restored": round(100 * ke / en, 1), "easy_delta_printed": ed, "easy_p": ep,
                 "hard_n": hn, "hard_net_count": kh, "hard_delta_restored": round(100 * kh / hn, 1),
                 "hard_delta_printed": hd, "hard_p": hp})
R["table6_integer_restoration"] = rows
R["table6_oracle_n_note"] = "oracle 변형의 n 은 인쇄되지 않아 앙상블 엄격 분할의 72/220 을 가정(델타가 정수로 복원되는지로만 확인)"


def mcnemar_exact_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))


# 순이익 net = b - c 이고 보고된 p 를 만드는 불일치 쌍 수 n_d 를 찾는다
implied = []
for r in rows:
    for side in ("easy", "hard"):
        net = abs(r[f"{side}_net_count"])
        pr = r[f"{side}_p"]
        cand = []
        for nd in range(net, 400):
            if (nd - net) % 2:
                continue
            c_ = (nd - net) // 2
            b_ = c_ + net
            p = mcnemar_exact_p(b_, c_)
            lim = pr if pr > 0.001 else 0.0011
            if (pr > 0.001 and abs(p - pr) < 0.0006 + 0.005 * pr) or (pr <= 0.001 and p <= 0.0011):
                cand.append(nd)
        implied.append({"proxy": r["proxy"], "rate": r["rate"], "side": side, "net": net, "reported_p": pr,
                        "min_possible_p_when_all_discordant_same_sign": float(f"{mcnemar_exact_p(net, 0):.3g}") if net else 1.0,
                        "implied_discordant_pairs": (cand[:3] if cand else None)})
R["table6_implied_discordance"] = implied

# Holm: 24개 검정(easy 12 + hard 12). p<0.001 은 0.001 로 둬 보수적 아님을 표기
ps = []
labels = []
for r in rows:
    for side in ("easy", "hard"):
        ps.append(max(r[f"{side}_p"], 0.001))
        labels.append(f"{r['proxy']} {r['rate']}% {side}")
adj = holm(ps)
R["table6_holm_24tests"] = {
    "n_tests": len(ps),
    "significant_after_holm_at_0.05": [labels[i] for i in range(len(ps)) if adj[i] < 0.05],
    "hard_side_min_raw_p": min(r["hard_p"] for r in rows),
    "hard_side_holm_min_adj_p_over_12_hard_tests": round(min(holm([r["hard_p"] for r in rows])), 3),
    "preregistered_threshold": "p<0.01 양쪽(논문 부록 C.3). 충족 셀 수(easy<0.01 and hard<0.01): "
                               + str(sum(1 for r in rows if r["easy_p"] < 0.01 and r["hard_p"] < 0.01)),
    "note": "p<0.001 은 0.001 로 치환(조정 p 의 하한, 실제는 더 작음)",
}

# ---------------------------------------------------------------- 단계 수 / 분모 일관성
R["table6_n_checks"] = {"no_feedback_proxy": 60 + 240, "closed_book": 73 + 227, "ensemble_strict": 72 + 220,
                        "ensemble_strict_excluded_ambiguous": 300 - (72 + 220)}

# ---------------------------------------------------------------- 정합 점검: 조건별 단조성
R["ordering_check"] = {k: (v[0] > v[1] > v[2]) for k, v in T1.items()}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1))
print("saved", OUT)
