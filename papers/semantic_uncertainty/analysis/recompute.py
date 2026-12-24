"""논문 표의 인쇄된 수치 재계산과 작은 통계 점검(표본 오차 근사). 난수·표집 없음.
실행: python semantic_uncertainty/analysis/recompute.py  -> recompute_results.json
문항 수는 논문 본문(6절): TriviaQA 8,000문항(훈련 분할 부분집합), CoQA 개발 분할 약 8,000문항.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import minimal_impl as m  # noqa: E402

out = {}


def wilson(k, n, z=1.959964):
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# R1. 부록 B.2: 양방향 함의 분류기 정확도, 수동 라벨 300개씩
r1 = {}
for name, pct in [("TriviaQA_B2", 92.7), ("CoQA_B2", 95.3), ("CoQA_main_text", 95.5)]:
    ks = [k for k in range(301) if round(100 * k / 300, 1) == pct]      # 소수 첫째 자리 퍼센트로 반올림해 pct가 되는 정수 개수
    r1[name] = {"reported_pct": pct, "integer_counts_matching": ks, "consistent_with_n300": bool(ks),
                "wilson95": wilson(ks[0], 300) if ks else None}
out["R1_B2_nli_accuracy_n300"] = r1

# R2. 표 5: 자동 정답 판정 대 사람 판정(200개)
r2 = {}
for name, acc in [("CoQA", 0.89), ("TriviaQA", 0.96)]:
    k = acc * 200
    r2[name] = {"reported": acc, "count": k, "integer": abs(k - round(k)) < 1e-9, "wilson95": wilson(round(k), 200)}
out["R2_table5_label_accuracy_n200"] = r2

# R3. 본문 정확도 대 표 6·7 정확도 표기
out["R3_accuracy_text_vs_tables"] = {"CoQA_text_pct": 82.3, "CoQA_table7": 0.8239, "TriviaQA_text_pct": 50.6, "TriviaQA_table6": 0.506}

# R4. 표 2에서 계산되는 전체 평균 군집 수(정확도로 가중)
r4 = {}
for name, acc, c_ok, c_bad in [("CoQA", 0.8239, 1.27, 1.77), ("TriviaQA", 0.506, 1.89, 3.89)]:
    r4[name] = {"mean_clusters_all": acc * c_ok + (1 - acc) * c_bad, "ratio_incorrect_over_correct": c_bad / c_ok}
out["R4_table2_weighted_mean_clusters"] = r4

# R5. AUROC 표준오차 근사(Hanley-McNeil)와 짝 비교 감도표: 표 6(TriviaQA), 표 7(CoQA)
N = 8000
rows = {
    "TriviaQA": (0.506, [("RougeL>0.3", 0.828, 0.802), ("RougeL>0.5", 0.835, 0.810), ("Rouge1>0.5", 0.835, 0.810), ("Exact", 0.828, 0.808)]),
    "CoQA": (0.8239, [("RougeL>0.3", 0.7672, 0.7533), ("RougeL>0.5", 0.7379, 0.7290), ("Rouge1>0.5", 0.7397, 0.7309), ("Exact", 0.6749, 0.6727)]),
}
r5 = {}
for ds, (acc, lst) in rows.items():
    n_correct = round(acc * N)
    n_wrong = N - n_correct
    items = []
    for name, se_auc, ne_auc in lst:
        s1 = m.hanley_mcneil_se(se_auc, n_wrong, n_correct)
        s2 = m.hanley_mcneil_se(ne_auc, n_wrong, n_correct)
        d = se_auc - ne_auc
        z = {}
        for r in (0.0, 0.5, 0.8, 0.9):
            sd = math.sqrt(max(s1 * s1 + s2 * s2 - 2 * r * s1 * s2, 1e-18))
            z[f"r={r}"] = d / sd
        items.append({"criterion": name, "auroc_SE": se_auc, "auroc_normalised": ne_auc, "diff": d,
                      "se_auroc_SE": s1, "ci95_SE": [se_auc - 1.96 * s1, se_auc + 1.96 * s1], "z_by_pair_correlation": z})
    r5[ds] = {"n_wrong": n_wrong, "n_correct": n_correct, "rows": items}
out["R5_hanley_mcneil_paired_sensitivity"] = r5

# R6. Rouge-1 > 0.3 과 Rouge-L > 0.3 이 표 7에서 네 자리까지 같음(Rouge-L <= Rouge-1 이므로 Rouge-1 쪽이 더 관대)
out["R6_table7_rouge1_vs_rougeL_at_0.3"] = {"auroc_equal": 0.7672 == 0.7672, "accuracy_equal": 0.8239 == 0.8239,
                                            "at_0.5": {"RougeL": [0.7379, 0.7657], "Rouge1": [0.7397, 0.7677]}}

# R7. 1문항 표본에서 유효 표본: CoQA는 한 지문에 여러 문항이 묶여 있다(개발 분할 500개 안팎 지문). 지문 수만으로 상한 추정.
out["R7_clustering_note"] = {"CoQA_questions": 8000, "approx_stories": 500, "questions_per_story": 16,
                             "design_effect_if_icc_0.1": 1 + (16 - 1) * 0.1, "effective_n_if_icc_0.1": 8000 / (1 + 15 * 0.1)}

# R8. 본문 5절 "Deberta-large ... (1.5B parameters)": 공식 코드가 쓰는 microsoft/deberta-large-mnli의 config(24층, 은닉 1024, FFN 4096, 어휘 50,265)로 센 대략의 파라미터 수
L, d, ff, V = 24, 1024, 4096, 50265
per_layer = 4 * d * d + 2 * d * ff                    # 어텐션 투영 4개 + FFN 2개(편향·LayerNorm·상대 위치 투영 제외)
approx = L * per_layer + V * d
out["R8_deberta_large_param_arithmetic"] = {"layers": L, "hidden": d, "ffn": ff, "vocab": V,
                                           "approx_params_without_bias_and_relpos": approx,
                                           "paper_claim": 1.5e9, "ratio_claim_over_arithmetic": 1.5e9 / approx}

here = os.path.dirname(__file__)
json.dump(out, open(os.path.join(here, "recompute_results.json"), "w"), indent=1, ensure_ascii=False, default=str)
print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
