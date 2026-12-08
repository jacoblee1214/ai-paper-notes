"""Judging LLM-as-a-Judge: Concerning Rubric Artifacts (arXiv:2609.02942) 인쇄된 표 재계산.

공식 코드·데이터는 공개되지 않았다(논문 각주 1이 "Repository Link" 자리표시자). 그래서 논문에 인쇄된
그림 7의 혼동 행렬 8개, 표 2-6, 그림 3·9의 막대(읽은 값)만으로 다음을 다시 계산한다.
  S1 그림 7 혼동 행렬: 정확도, 최빈 클래스 바닥, BAcc, J, κ, MCC, Wilson 구간, 짝 없는 McNemar(프로브 대 상수)
  S2 코호트 간 행 합계 동일성, 표 4 최빈 비율과의 대조
  S3 표 2 대 그림 7·표 3·표 4 일관성, 표 2의 CI에서 역산한 표본 수, 한 혼동 행렬로 설명되는지
  S4 표 5·6 반사실 실험: McNemar, 짝 J, 독립 기대 대비, φ, 산술 오류(고착률)
  S5 군집(대화 단위) 효과와 구간 확대, 분할 누설 산술
  S6 코호트 간 BAcc 차이(짝 정보 없는 근사)와 Holm
토이 시뮬레이션과 모델 호출은 없다. 실행: python3 -I analysis/recompute.py  (numpy, scipy)
"""
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "recompute_results.json"
Z = 1.959964

# ---- 논문에서 손으로 옮긴 값 (Anthology PDF, EMNLP 2026 main 2612) ----
# 그림 7: [[a, b], [c, d]] = 행 Actual(첫 행, 둘째 행) x 열 Predicted. 그림에 클래스 이름이 없다.
FIG7 = {
    ("Gemma", "Eval"): [[1043, 904], [757, 5982]],
    ("Gemma", "Hard"): [[153, 150], [167, 1772]],
    ("LLaMA", "Eval"): [[1114, 833], [392, 6347]],
    ("LLaMA", "Hard"): [[164, 139], [256, 1683]],
    ("MedGemma", "Eval"): [[1311, 636], [277, 6462]],
    ("MedGemma", "Hard"): [[215, 88], [188, 1751]],
    ("MedLLaMA", "Eval"): [[1372, 575], [224, 6515]],
    ("MedLLaMA", "Hard"): [[225, 78], [166, 1773]],
}
# 표 2 (홀드아웃 = 5겹 평균과 같은 값으로 인쇄됨): acc, F1, precision, recall, BAcc, 그리고 CI
T2 = {
    "Gemma": dict(acc=(0.826, 0.814, 0.837), f1=(0.682, 0.671, 0.693), prec=(0.687, 0.656, 0.717), rec=(0.704, 0.678, 0.729), ba=(0.801, 0.789, 0.812),
                  cv=dict(acc=0.826, f1=0.682, prec=0.687, rec=0.704, ba=0.801)),
    "MedGemma": dict(acc=(0.886, 0.879, 0.893), f1=(0.781, 0.773, 0.789), prec=(0.772, 0.751, 0.793), rec=(0.785, 0.768, 0.801), ba=(0.867, 0.860, 0.873),
                     cv=dict(acc=0.886, f1=0.781, prec=0.772, rec=0.785, ba=0.867)),
    "LLaMA": dict(acc=(0.842, 0.833, 0.851), f1=(0.705, 0.697, 0.713), prec=(0.707, 0.688, 0.726), rec=(0.721, 0.700, 0.741), ba=(0.817, 0.809, 0.825),
                  cv=dict(acc=0.842, f1=0.705, prec=0.707, rec=0.721, ba=0.817)),
    "MedLLaMA": dict(acc=(0.900, 0.894, 0.906), f1=(0.800, 0.794, 0.806), prec=(0.798, 0.783, 0.812), rec=(0.804, 0.791, 0.816), ba=(0.881, 0.876, 0.886),
                     cv=dict(acc=0.900, f1=0.800, prec=0.798, rec=0.804, ba=0.881)),
}
# 표 3 PubMedBERT 행(정확도, 인쇄값 %). 표 3에는 MedLLaMA가 없다.
T3_PUBMED_ACC = {"Gemma": 86.5, "MedGemma": 79.2, "LLaMA": 78.2}
# 표 4: 응답 모델별 최빈 클래스 정확도(%)
T4 = {"Gemma": (89.4, 76.0), "LLaMA": (88.1, 79.3), "MedGemma": (83.4, 78.3), "MedLLaMA": (78.3, 88.4)}
# 표 5 (출력 섭동, 유효 493쌍)
T5 = dict(desired=186, wrong=88, sticky_sat=107, sticky_vio=112, n=493, reported_sticky=39.6)
# 표 6 (루브릭 섭동). desired = 두 방향 합
T6 = {"Gemma": dict(flip_a=125, flip_b=43, stay1=8, stay0=824, n=1000),
      "LLaMA": dict(flip_a=252, flip_b=70, stay1=31, stay0=646, n=1000)}
# 그림 9 막대(픽셀에서 읽음, ±0.01). 균형 정확도.
FIG9 = {  # cohort: (within Eval, cross Hard->Eval, within Hard, cross Eval->Hard)
    "Gemma": (0.735, 0.660, 0.730, 0.744),
    "LLaMA": (0.752, 0.682, 0.748, 0.760),
    "MedGemma": (0.815, 0.760, 0.811, 0.823),
    "MedLLaMA": (0.831, 0.782, 0.821, 0.838),
}


def wilson(k, n, z=Z):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def metrics(m):
    """m = [[a, b], [c, d]]: 행 0 = 첫 실제 클래스(소수), 행 1 = 둘째(최빈). 열은 같은 순서의 예측."""
    (a, b), (c, d) = m
    n = a + b + c + d
    r0, r1 = a + b, c + d
    acc = (a + d) / n
    maj = max(r0, r1) / n
    rec0, rec1 = a / r0, d / r1
    ba = (rec0 + rec1) / 2
    # κ
    pe = ((a + c) * r0 + (b + d) * r1) / n**2
    kappa = (acc - pe) / (1 - pe)
    mcc = (a * d - b * c) / math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    # 프로브 대 항상-최빈 상수: 짝 McNemar. 소수 클래스를 맞힌 것(상수는 틀림)과 최빈 클래스를 틀린 것(상수는 맞음)
    if r1 >= r0:
        only_probe, only_const = a, c   # 최빈 = 행 1: 상수는 행 1만 맞힘
    else:
        only_probe, only_const = d, b
    p_mc = stats.binomtest(only_probe, only_probe + only_const, 0.5).pvalue
    lo, hi = wilson(a + d, n)
    return dict(n=n, row0=r0, row1=r1, prev_row0=r0 / n, acc=acc, acc_ci=[lo, hi], majority_acc=maj, acc_minus_majority=acc - maj,
                err_ratio_vs_constant=(1 - acc) / (1 - maj), rec_row0=rec0, rec_row1=rec1, ba=ba, J=2 * ba - 1, kappa=kappa, mcc=mcc,
                probe_only_right=only_probe, const_only_right=only_const, mcnemar_p_vs_constant=p_mc)


def ba_se(m):
    (a, b), (c, d) = m
    r0, r1 = a + b, c + d
    v = (a / r0) * (b / r0) / r0 + (d / r1) * (c / r1) / r1
    return 0.5 * math.sqrt(v)


def main():
    res = {}

    # S1 ---------------------------------------------------------------
    s1 = {}
    for (name, split), m in FIG7.items():
        s1[f"{name}/{split}"] = metrics(m)
    # 풀링(Eval+Hard)
    for name in T2:
        pm = (np.array(FIG7[(name, "Eval")]) + np.array(FIG7[(name, "Hard")])).tolist()
        s1[f"{name}/pooled"] = metrics(pm)
    res["S1_fig7"] = s1

    # S2 ---------------------------------------------------------------
    rows = {}
    for (name, split), m in FIG7.items():
        rows.setdefault(split, set()).add((m[0][0] + m[0][1], m[1][0] + m[1][1]))
    res["S2_row_sums_by_split"] = {k: sorted(v) for k, v in rows.items()}
    res["S2_row_sums_identical_across_cohorts"] = {k: len(v) == 1 for k, v in rows.items()}
    w_eval = s1["Gemma/Eval"]["n"] / (s1["Gemma/Eval"]["n"] + s1["Gemma/Hard"]["n"])
    cmp = {}
    for name, (te, th) in T4.items():
        cmp[name] = dict(table4_majority_eval=te, table4_majority_hard=th,
                         fig7_majority_eval=round(100 * s1[f"{name}/Eval"]["majority_acc"], 1),
                         fig7_majority_hard=round(100 * s1[f"{name}/Hard"]["majority_acc"], 1),
                         table4_pooled_by_rubric_count=round(te * w_eval + th * (1 - w_eval), 1),
                         table2_acc=100 * T2[name]["acc"][0])
    res["S2_table4_vs_fig7"] = cmp
    res["S2_w_eval"] = w_eval

    # S3 ---------------------------------------------------------------
    s3 = {}
    for name, t in T2.items():
        acc, _, _ = t["acc"]
        ba = t["ba"][0]
        rec = t["rec"][0]
        prec = t["prec"][0]
        f1 = t["f1"][0]
        spec = 2 * ba - rec
        pi = (spec - acc) / (spec - rec)          # acc = π rec + (1-π) spec
        prec_pred = pi * rec / (pi * rec + (1 - pi) * (1 - spec))
        # 정밀도에서 역산한 π
        pi_from_prec = prec * (1 - spec) / (prec * (1 - spec) + rec * (1 - prec))
        f1_hm = 2 * prec * rec / (prec + rec)
        # CI 폭에서 역산한 표본 수 (정확도는 이항 근사)
        lo, hi = t["acc"][1], t["acc"][2]
        se = (hi - lo) / (2 * Z)
        n_implied = acc * (1 - acc) / se**2
        pooled = s1[f"{name}/pooled"]
        s3[name] = dict(
            holdout_equals_cv_all5=all(abs(t["cv"][k] - t[k][0]) < 1e-12 for k in ("acc", "f1", "prec", "rec", "ba")),
            implied_positive_prevalence_from_acc_rec_ba=pi, predicted_precision_from_that=prec_pred, reported_precision=prec,
            prevalence_implied_by_reported_precision=pi_from_prec, f1_harmonic_of_reported_PR=f1_hm, reported_f1=f1,
            acc_ci_implied_n=n_implied, fig7_pooled_n=pooled["n"], fig7_eval_n=s1[f"{name}/Eval"]["n"],
            fig7_pooled_ba=pooled["ba"], table2_ba=ba, ba_gap_table2_minus_fig7=ba - pooled["ba"],
            fig7_pooled_acc=pooled["acc"], table2_acc=acc,
        )
        if name in T3_PUBMED_ACC:
            s3[name]["table3_pubmed_acc"] = T3_PUBMED_ACC[name]
    res["S3_table2_consistency"] = s3

    # S4 ---------------------------------------------------------------
    n = T5["n"]
    b, c = T5["desired"], T5["wrong"]
    n11, n00 = T5["sticky_sat"], T5["sticky_vio"]
    p_s = (b + n11) / n          # 만족 응답에 1
    p_v = (c + n11) / n          # 위반 응답에 1
    diff = p_s - p_v
    se_d = math.sqrt(b + c - (b - c) ** 2 / n) / n
    mc_p = stats.binomtest(b, b + c, 0.5).pvalue
    phi = (n11 * n00 - b * c) / math.sqrt((n11 + b) * (c + n00) * (n11 + c) * (b + n00))
    indep_desired = p_s * (1 - p_v)
    lo_d, hi_d = wilson(b, n)
    s4 = dict(
        desired_rate=b / n, desired_ci=[lo_d, hi_d], p_verdict1_given_satisfy=p_s, p_verdict1_given_violate=p_v,
        paired_J=diff, paired_J_ci=[diff - Z * se_d, diff + Z * se_d], mcnemar_exact_p=mc_p,
        phi_between_verdicts=phi, desired_expected_if_independent=indep_desired,
        stickiness_computed=(n11 + n00) / n, stickiness_reported=T5["reported_sticky"] / 100,
        sum_counts=b + c + n11 + n00,
    )
    # 완전 응답 판정자는 desired = 1. 한쪽 반응만 하는 판정자 대비는 해석상 J로 보고
    res["S4_output_perturbation"] = s4

    s4b = {}
    for name, t in T6.items():
        a, bb, s1c, s0 = t["flip_a"], t["flip_b"], t["stay1"], t["stay0"]
        nn = a + bb + s1c + s0
        # 방향은 논문이 표 6에서 밝히지 않았으므로 두 배치 모두 계산
        out = {}
        for tag, (n10, n01) in {"a=1to0,b=0to1": (a, bb), "a=0to1,b=1to0": (bb, a)}.items():
            p_orig = (s1c + n10) / nn
            p_rev = (s1c + n01) / nn
            flip = (n10 + n01) / nn
            exp_flip = p_orig * (1 - p_rev) + p_rev * (1 - p_orig)
            phi_ = (s1c * s0 - n10 * n01) / math.sqrt((s1c + n10) * (n01 + s0) * (s1c + n01) * (n10 + s0))
            out[tag] = dict(p_orig_label1=p_orig, p_rev_label1=p_rev, flip_rate=flip, flip_expected_if_independent=exp_flip, phi=phi_)
        lo_f, hi_f = wilson(a + bb, nn)
        out["flip_rate_ci"] = [lo_f, hi_f]
        out["n_total"] = nn
        out["inconsistency_rate"] = 1 - (a + bb) / nn
        out["always_same_label_judge_flip_rate"] = 0.0
        s4b[name] = out
    res["S4_rubric_perturbation"] = s4b

    # S5 ---------------------------------------------------------------
    n_rub = s1["Gemma/Eval"]["n"] / 0.2        # 홀드아웃이 20%라는 논문 서술에서 역산
    n_hard = s1["Gemma/Hard"]["n"] / 0.2
    m_eval, m_hard = n_rub / 4000, n_hard / 1000
    s5 = dict(implied_total_eval=n_rub, implied_total_hard=n_hard, implied_sum=n_rub + n_hard, healthbench_total_criteria=48562,
              rubrics_per_conversation_eval=m_eval, rubrics_per_conversation_hard=m_hard,
              share_test_rubrics_with_same_conversation_sibling_in_train_if_row_split_eval=1 - 0.2 ** (m_eval - 1))
    infl = {}
    for rho in (0.05, 0.1, 0.2, 0.3):
        deff = 1 + (m_eval * 0.2 - 1) * rho      # 테스트 안 한 대화의 평균 군집 크기 ≈ m*0.2
        infl[str(rho)] = dict(design_effect=deff, ci_width_multiplier=math.sqrt(deff))
    s5["design_effect_by_icc_test_cluster_size"] = infl
    s5["test_cluster_size_eval"] = m_eval * 0.2
    # 타당한 판정자도 루브릭만으로 예측되는 닫힌 식 예: 통과율이 두 값 중 하나
    s5["valid_judge_example"] = dict(pass_rate_low=0.1, pass_rate_high=0.9, half_each=True, best_rubric_only_balanced_accuracy=0.9,
                                     note="판정자가 완벽해도 루브릭별 통과율이 갈리면 루브릭만으로 BAcc 0.9가 가능(닫힌 식, 시뮬레이션 아님)")
    res["S5_cluster_leakage"] = s5

    # S6 ---------------------------------------------------------------
    names = list(T2)
    pairs = []
    for split in ("Eval", "Hard"):
        for x, y in combinations(names, 2):
            bx, by = s1[f"{x}/{split}"]["ba"], s1[f"{y}/{split}"]["ba"]
            se = math.sqrt(ba_se(FIG7[(x, split)]) ** 2 + ba_se(FIG7[(y, split)]) ** 2)
            z = (bx - by) / se
            p = 2 * (1 - stats.norm.cdf(abs(z)))
            pairs.append(dict(split=split, a=x, b=y, diff=bx - by, se_unpaired=se, z=z, p=p))
    order = sorted(range(len(pairs)), key=lambda i: pairs[i]["p"])
    m_ = len(pairs)
    run = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m_ - rank) * pairs[i]["p"])
        run = max(run, adj)
        pairs[i]["p_holm"] = run
    res["S6_ba_pairs_unpaired_approx"] = pairs
    res["S6_ba_se"] = {f"{k[0]}/{k[1]}": ba_se(m) for k, m in FIG7.items()}

    # 그림 9 막대 읽기: 교차 분할과 분할 내 비교
    f9 = {}
    for name, (we, hte, wh, eth) in FIG9.items():
        f9[name] = dict(within_eval=we, cross_hard_to_eval=hte, within_hard=wh, cross_eval_to_hard=eth,
                        drop_hard_to_eval=we - hte, gain_eval_to_hard_vs_within_hard=eth - wh,
                        fig7_ba_eval=s1[f"{name}/Eval"]["ba"], fig7_ba_hard=s1[f"{name}/Hard"]["ba"])
    res["S6_fig9_read"] = f9

    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
