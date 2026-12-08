"""논문 본문과 부록의 수치 산술 일관성 검사 (arXiv:2606.09809 v2).

입력 없음(논문 표의 값을 코드에 옮김). 출력: analysis/recompute_paper_arith_results.json
실행: python3 -I analysis/recompute_paper_arith.py   (numpy, scipy)
"""
import json
import pathlib
from math import sqrt
from scipy import stats

OUT = pathlib.Path(__file__).resolve().parent / "recompute_paper_arith_results.json"
r = {}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# 1. 본문 §5 헤드라인 비율
r["headline"] = {
    "repro_gap": {"k": 48698, "n": 50461, "pct": 100 * 48698 / 50461, "paper": 96.5, "wilson": wilson(48698, 50461)},
    "cross_party_groups": {"k": 94, "n": 181, "pct": 100 * 94 / 181, "paper": 51.9, "wilson": wilson(94, 181)},
    "multi_party_pairs_implied": {"pairs": 49865, "multi_1.8pct": 49865 * 0.018, "divergent_7.2pct_of_multi": 49865 * 0.018 * 0.072},
}
# 2. 해석기 정확도: n=200이면 0.5%p 단위여야 함
res = {}
for name, pct in [("models", 98.3), ("benchmarks", 77.4), ("metrics", 86.7)]:
    ks = [k for k in range(201) if abs(100 * k / 200 - pct) < 0.05]
    nearest = min(range(201), key=lambda k: abs(100 * k / 200 - pct))
    res[name] = {"paper_pct": pct, "k_over_200_matches": ks, "nearest_k": nearest, "nearest_pct": 100 * nearest / 200,
                 "wilson_at_nearest": wilson(nearest, 200)}
r["entity_resolver_n200"] = res
# 3. 부록 H.4 벤치마크 수
r["benchmark_count_H4"] = {"exported": 518, "hierarchy_extra": 37, "sum": 518 + 37, "paper_says_combined": 555,
                           "collapsed_pairs": 15, "after_dedup": 555 - 15, "paper_final": 635, "gap": 635 - (555 - 15)}
# 4. 문헌 검토 PRISMA 흐름
r["prisma"] = {"sources": 50 + 612 + 50 + 27 + 9, "paper_748": 748, "after_title_abstract": 15 + 42 + 10 + 27 + 9, "paper_103": 103,
               "excluded_full_text": 24 + 10 + 7 + 6 + 1, "paper_48": 48, "final_cohort": 103 - 48, "paper_55": 55, "unique": 55 - 3, "paper_52": 52}
# 5. 항목 730개의 비율 (J.3.2)
n = 730
art = {"Process": 534, "Outputs": 263, "System": 259, "Data/Prompts": 146, "Model": 139, "Environment": 77}
paper_art = {"Process": 73, "Outputs": 19, "System": 36, "Data/Prompts": 20, "Model": 19, "Environment": 11}
r["artifact_shares"] = {k: {"count": v, "pct": round(100 * v / n, 1), "paper_pct": paper_art[k], "match": round(100 * v / n) == paper_art[k]} for k, v in art.items()}
r["artifact_labels_sum"] = {"sum": sum(art.values()), "paper": 1418}
obj = {"Transparency": 568, "Performance": 389, "Compliance": 196, "Safety": 132, "Fairness": 66, "Security": 59, "Sustainability": 33, "Privacy": 18}
r["objective_labels_sum"] = {"sum": sum(obj.values()), "paper": 1461}
wf = [320, 186, 176, 160, 154, 91, 85, 81, 63, 43, 39, 15]
r["workflow_labels_sum"] = {"sum": sum(wf), "paper": 1413}
r["agreement_text_vs_table"] = {"text_alpha_range": [0.916, 0.954], "table14_alpha": [0.916, 0.952, 0.964], "main_text_range": [0.916, 0.964]}
# 6. 인터뷰·코퍼스 수 불일치
r["count_inconsistency"] = {"interviews": {"abstract": 10, "intro": 12, "sec3.1": 12, "appendix_C_text": 12, "table4_rows": 12, "C3_limitations": 10, "B_limitations": 10},
                            "results_corpus": {"abstract": 101843, "intro_and_sec5_and_A2": 101955, "diff": 101955 - 101843}}
# 7. 부록 A.3·A.4 산술
r["appendix_A"] = {"gpt5_repro": [202, 213, 202 / 213], "gpt5_prov": [27 + 186, 213],
                   "mmlupro_src": [383 + 6 + 12, 401, 166 / 401], "mmlupro_repro": [5079 - 4975, 104, 4975 / 5079]}
json.dump(r, open(OUT, "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps(r, indent=1, ensure_ascii=False, default=float))
