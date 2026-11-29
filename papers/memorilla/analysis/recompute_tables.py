"""Memorilla 표 10·11 재계산: 평균, 압축률, 집계 방식 민감도, 벤치마크별 표본 오차.

입력은 논문 표 10(문서 토큰)과 표 11(성능)을 옮긴 상수이고, 결과는 recompute_tables_results.json.
numpy와 scipy만 쓰며 수 초에 끝난다.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).with_name("recompute_tables_results.json")
METHODS = ["Closed", "RAG-1", "RAG-5", "RAG-50", "Full", "LLMLingua-2", "xRAG", "Mem0", "MemoRAG", "Memorilla"]

# 표 11. (벤치마크, 지표) -> 방법 10개 순서대로. 단위 %
T11 = {
    ("PMv2", "Acc"): [25.64, 26.10, 25.92, 26.72, 27.92, 26.92, 30.90, 27.48, 28.76, 44.60],
    ("PV4", "Acc"): [58.30, 62.21, 64.98, 65.78, 59.12, 52.14, 62.64, 65.07, 67.88, 66.65],
    ("PV4", "Acc-hard"): [31.96, 38.00, 39.27, 41.97, 36.57, None, 34.98, 44.20, 45.95, 41.97],
    ("PubMedQA", "Acc"): [21.00, 34.00, 67.00, 67.00, 67.00, 69.00, 36.00, 24.00, 67.00, 59.00],
    ("NQA", "BLEU-1"): [7.09, 7.36, 7.85, 8.29, 5.89, 6.87, 16.86, 7.77, 9.14, 16.36],
    ("NQA", "ROUGE-1"): [11.54, 13.32, 15.60, 18.45, 19.12, 7.26, 17.33, 14.24, 21.80, 19.68],
    ("NQA", "ROUGE-L"): [10.71, 12.44, 14.59, 17.23, 17.99, 7.18, 16.92, 13.80, 20.51, 19.31],
    ("NQA", "F1"): [9.87, 10.51, 11.64, 13.27, 13.50, 5.76, 15.22, 11.58, 15.03, 16.56],
    ("TriviaQA", "EM"): [36.00, 51.80, 55.20, 55.60, 52.60, 42.40, 47.00, 44.60, 56.60, 57.00],
    ("TriviaQA", "BLEU-1"): [29.12, 40.29, 39.09, 43.07, 35.56, 29.28, 46.54, 29.09, 45.00, 58.66],
    ("TriviaQA", "BLEU-4"): [3.74, 8.45, 7.54, 10.94, 9.15, 4.30, 11.31, 5.54, 10.35, 14.79],
    ("TriviaQA", "F1"): [37.68, 52.06, 54.99, 58.05, 56.49, 39.74, 50.37, 42.74, 57.55, 60.60],
    ("FactKG", "Acc"): [65.97, 73.93, 76.95, 78.39, 80.43, 71.65, 78.98, 72.79, 80.38, 84.33],
    ("LaMP-4", "ROUGE-1"): [14.24, 16.15, 16.98, 16.98, 16.21, 14.98, 18.12, 14.72, 17.08, 20.30],
    ("LaMP-4", "ROUGE-L"): [12.24, 14.31, 14.94, 15.09, 14.21, 12.98, 16.10, 12.70, 15.02, 18.15],
    ("LaMP-4", "F1"): [8.98, 11.21, 12.15, 12.15, 11.32, 8.71, 13.46, 9.05, 12.41, 15.54],
    ("LaMP-4", "METEOR"): [7.13, 9.78, 10.95, 10.95, 9.85, 6.99, 10.11, 7.28, 11.21, 11.41],
    ("LaMP-7", "ROUGE-1"): [48.73, 49.80, 49.80, 49.65, 49.57, 49.61, 52.78, 49.58, 49.92, 54.40],
    ("LaMP-7", "ROUGE-L"): [43.13, 44.11, 43.81, 43.77, 43.71, 43.73, 46.84, 43.68, 44.00, 48.37],
    ("LaMP-7", "F1"): [36.10, 37.28, 37.28, 37.26, 37.14, 37.17, 42.99, 36.87, 37.55, 44.96],
    ("LaMP-7", "METEOR"): [32.31, 33.70, 33.78, 33.73, 33.55, 33.74, 38.35, 33.30, 34.12, 40.37],
}
PRIMARY = {"PMv2": "Acc", "PV4": "Acc", "PubMedQA": "Acc", "NQA": "ROUGE-L", "TriviaQA": "EM",
           "FactKG": "Acc", "LaMP-4": "ROUGE-L", "LaMP-7": "ROUGE-L"}
BENCH = list(PRIMARY)
N_TEST = {"PMv2": 5000, "PV4": 4237, "PubMedQA": 100, "NQA": 10557, "TriviaQA": 500,
          "FactKG": 9041, "LaMP-4": 1925, "LaMP-7": 1500}
ACC_BENCH = ["PMv2", "PV4", "PubMedQA", "TriviaQA", "FactKG"]

# 표 10. Docs/q 제외, 문서 토큰/질의. RAG-1, RAG-5, RAG-50, Full, LLMLingua-2, xRAG, Mem0, MemoRAG, Memorilla
T10 = {
    "PMv2": [125, 652, 9009, 31587, 250, 1, 665, 9254, 16],
    "PV4": [201, 1021, 10832, 50455, 180, 1, 978, 11046, 16],
    "PubMedQA": [69, 321, 324, 324, 290, 1, 8, 324, 16],
    "NQA": [69, 354, 3612, 67385, 596, 1, 493, 800, 16],
    "TriviaQA": [51, 226, 2357, 11888, 243, 1, 269, 303, 16],
    "FactKG": [13, 64, 568, 1727, 279, 1, 300, 573, 16],
    "LaMP-4": [45, 227, 1715, 7580, 227, 1, 251, 230, 16],
    "LaMP-7": [25, 125, 435, 459, 299, 1, 81, 135, 16],
}
T10_GEO_PAPER = [55, 273, 1808, 6301, 278, 1, 212, 784, 16]
T10_NAMES = ["RAG-1", "RAG-5", "RAG-50", "Full", "LLMLingua-2", "xRAG", "Mem0", "MemoRAG", "Memorilla"]
T11_COMPRESSION_PAPER = {"PMv2": 1974, "PV4": 3153, "PubMedQA": 20, "NQA": 4212, "TriviaQA": 743,
                         "FactKG": 108, "LaMP-4": 474, "LaMP-7": 29}
TOK_PAPER_FIG1 = {"Full": 394, "RAG-50": 113, "MemoRAG": 49}  # 본문 4절
AVG_PAPER = {"Memorilla": 49.68, "xRAG": 41.92, "LLMLingua-2": 40.75, "Mem0": 38.02}

M = {m: i for i, m in enumerate(METHODS)}


def col(bench, metric, method):
    return T11[(bench, metric)][M[method]]


def primary_vec(method):
    return np.array([col(b, PRIMARY[b], method) for b in BENCH])


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def p_paired(diff, n, disc):
    """두 분류기의 정확도 차이(분수) diff, 불일치 비율 disc, 표본 n일 때 쌍체 z 검정 양측 p."""
    var = (disc - diff ** 2) / n
    return 2 * (1 - stats.norm.cdf(abs(diff) / math.sqrt(var)))


def main():
    res = {}

    # 1. 표 10 기하평균과 압축률
    geo = [float(np.exp(np.mean([math.log(T10[b][j]) for b in BENCH]))) for j in range(9)]
    res["t10_geomean_recomputed"] = dict(zip(T10_NAMES, [round(g, 1) for g in geo]))
    res["t10_geomean_paper"] = dict(zip(T10_NAMES, T10_GEO_PAPER))
    full_geo, ours = geo[3], geo[8]
    res["fig1_token_ratio_recomputed"] = {
        "Full": round(full_geo / ours, 1), "RAG-50": round(geo[2] / ours, 1), "MemoRAG": round(geo[7] / ours, 1)}
    res["fig1_token_ratio_paper"] = TOK_PAPER_FIG1
    comp = {b: round(T10[b][3] / 16, 1) for b in BENCH}
    res["t11_compression_recomputed"] = comp
    res["t11_compression_paper"] = T11_COMPRESSION_PAPER
    res["compression_range_paper_conclusion"] = "20 to 4,212x (결론) ; 재계산 범위 %.1f-%.1f" % (min(comp.values()), max(comp.values()))

    # 2. 평균 재계산 (논문 49.68 등)
    avg = {m: round(float(primary_vec(m).mean()), 2) for m in METHODS}
    res["avg_primary_recomputed"] = avg
    res["avg_primary_paper"] = AVG_PAPER
    res["avg_primary_match"] = {m: abs(avg[m] - v) < 0.006 for m, v in AVG_PAPER.items()}

    # 3. "Full이 21개 중 20개에서 Memorilla보다 낮다", "RAG-50이 Full을 15개에서 이긴다"
    keys = list(T11)
    full_lt_mem = sum(col(*k, "Full") < col(*k, "Memorilla") for k in keys)
    rag50_gt_full = sum(col(*k, "RAG-50") > col(*k, "Full") for k in keys)
    res["n_metric_rows"] = len(keys)
    res["full_trails_memorilla_rows"] = full_lt_mem
    res["rag50_exceeds_full_rows"] = rag50_gt_full
    res["rag50_exceeds_full_rows_excluding_pv4hard"] = sum(
        col(*k, "RAG-50") > col(*k, "Full") for k in keys if k != ("PV4", "Acc-hard"))

    # 4. 벤치마크별 1위, 2위
    rank_primary = {}
    for b in BENCH:
        vals = {m: col(b, PRIMARY[b], m) for m in METHODS}
        order = sorted(vals, key=lambda m: -vals[m])
        rank_primary[b] = {"first": order[0], "second": order[1], "memorilla_rank": order.index("Memorilla") + 1,
                           "memorilla_minus_best_other": round(vals["Memorilla"] - max(v for m, v in vals.items() if m != "Memorilla"), 2),
                           "best_other": max((m for m in METHODS if m != "Memorilla"), key=lambda m: vals[m])}
    res["primary_rank"] = rank_primary

    # 5. 평균 격차의 출처: 벤치마크별 Memorilla - MemoRAG, - RAG-50
    for base in ("MemoRAG", "RAG-50", "xRAG"):
        d = primary_vec("Memorilla") - primary_vec(base)
        res[f"gap_vs_{base}"] = {
            "per_bench": dict(zip(BENCH, [round(float(x), 2) for x in d])),
            "mean": round(float(d.mean()), 3),
            "mean_without_PMv2": round(float(np.delete(d, BENCH.index("PMv2")).mean()), 3),
            "share_of_mean_from_PMv2": round(float(d[BENCH.index("PMv2")] / d.sum()), 3),
            "wins": int((d > 0).sum()),
        }
    # 가장 센 기준선 평균(MemoRAG)과의 leave-one-out
    d = primary_vec("Memorilla") - primary_vec("MemoRAG")
    res["loo_gap_vs_MemoRAG"] = {b: round(float(np.delete(d, i).mean()), 3) for i, b in enumerate(BENCH)}
    # 벤치마크 8개 부트스트랩 (벤치마크가 모집단에서 뽑혔다고 가정한 거친 상한)
    rng = np.random.default_rng(0)
    boots = [d[rng.integers(0, 8, 8)].mean() for _ in range(20000)]
    res["bootstrap_over_benchmarks_gap_vs_MemoRAG"] = {
        "mean": round(float(np.mean(boots)), 3), "ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
        "share_negative": round(float(np.mean(np.array(boots) <= 0)), 4)}
    res["sign_test_vs_MemoRAG"] = {"wins": int((d > 0).sum()), "n": 8, "p_two_sided": round(float(stats.binomtest(int((d > 0).sum()), 8, 0.5).pvalue), 3)}

    # 6. 집계 방식 민감도 (주 지표 8개)
    P = np.array([primary_vec(m) for m in METHODS])  # 방법 x 벤치마크
    agg = {}
    agg["raw_mean"] = P.mean(axis=1)
    mn, mx = P.min(axis=0), P.max(axis=0)
    agg["minmax_mean"] = ((P - mn) / (mx - mn)).mean(axis=1) * 100
    z = (P - P.mean(axis=0)) / P.std(axis=0, ddof=1)
    agg["zscore_mean"] = z.mean(axis=1)
    closed = P[0]
    agg["gain_over_closed_mean"] = (P - closed).mean(axis=1)
    ranks = np.array([stats.rankdata(-P[:, j]) for j in range(P.shape[1])]).T
    agg["mean_rank"] = ranks.mean(axis=1)
    agg["geomean_raw"] = np.exp(np.log(P).mean(axis=1))
    res["aggregations"] = {}
    for name, v in agg.items():
        order = list(np.argsort(-v if name != "mean_rank" else v))
        res["aggregations"][name] = {
            "values": {m: round(float(x), 3) for m, x in zip(METHODS, v)},
            "memorilla_rank": order.index(M["Memorilla"]) + 1,
            "second": METHODS[order[1]] if order[0] == M["Memorilla"] else METHODS[order[0]]}
    # 닫힌 책 대비 이득에서 LaMP-7 비중
    gain = P[M["Memorilla"]] - closed
    res["memorilla_gain_over_closed_per_bench"] = dict(zip(BENCH, [round(float(x), 2) for x in gain]))
    # 가장 센 기준선도 같은 방식으로
    gain_mrag = P[M["MemoRAG"]] - closed
    res["memorag_gain_over_closed_per_bench"] = dict(zip(BENCH, [round(float(x), 2) for x in gain_mrag]))

    # 6b. PMv2를 빼면: 같은 집계를 7개 벤치마크로
    keep = [i for i, b in enumerate(BENCH) if b != "PMv2"]
    Q = P[:, keep]
    q_raw = Q.mean(axis=1)
    q_z = ((Q - Q.mean(axis=0)) / Q.std(axis=0, ddof=1)).mean(axis=1)
    q_rank = np.array([stats.rankdata(-Q[:, j]) for j in range(Q.shape[1])]).T.mean(axis=1)
    res["without_PMv2"] = {
        "raw_mean": {m: round(float(x), 2) for m, x in zip(METHODS, q_raw)},
        "memorilla_rank_raw": int(stats.rankdata(-q_raw)[M["Memorilla"]]),
        "memorilla_rank_zscore": int(stats.rankdata(-q_z)[M["Memorilla"]]),
        "mean_rank": {m: round(float(x), 3) for m, x in zip(METHODS, q_rank)},
        "memorilla_rank_meanrank": int(stats.rankdata(q_rank)[M["Memorilla"]])}

    # 7. 지표 선택 512조합 민감도: 벤치마크마다 가능한 지표 중 하나를 골라 평균 격차(대 MemoRAG, 대 최고 기준선) 분포
    options = {
        "PMv2": [("PMv2", "Acc")], "PV4": [("PV4", "Acc"), ("PV4", "Acc-hard")], "PubMedQA": [("PubMedQA", "Acc")],
        "NQA": [("NQA", k) for k in ("BLEU-1", "ROUGE-1", "ROUGE-L", "F1")],
        "TriviaQA": [("TriviaQA", k) for k in ("EM", "BLEU-1", "BLEU-4", "F1")],
        "FactKG": [("FactKG", "Acc")],
        "LaMP-4": [("LaMP-4", k) for k in ("ROUGE-1", "ROUGE-L", "F1", "METEOR")],
        "LaMP-7": [("LaMP-7", k) for k in ("ROUGE-1", "ROUGE-L", "F1", "METEOR")],
    }
    others = [m for m in METHODS if m != "Memorilla"]
    combos = list(itertools.product(*[options[b] for b in BENCH]))
    gaps_mrag, gaps_best, n_rank1 = [], [], 0
    for c in combos:
        if any(col(*k, "LLMLingua-2") is None for k in c):
            continue
        means = {m: np.mean([col(*k, m) for k in c]) for m in METHODS}
        best_other = max(others, key=lambda m: means[m])
        gaps_best.append(means["Memorilla"] - means[best_other])
        gaps_mrag.append(means["Memorilla"] - means["MemoRAG"])
        n_rank1 += means["Memorilla"] >= max(means.values())
    res["metric_choice_sensitivity"] = {
        "n_combos": len(gaps_best), "memorilla_first_in": n_rank1,
        "gap_vs_best_other_min": round(float(min(gaps_best)), 2), "gap_vs_best_other_max": round(float(max(gaps_best)), 2),
        "gap_vs_MemoRAG_min": round(float(min(gaps_mrag)), 2), "gap_vs_MemoRAG_max": round(float(max(gaps_mrag)), 2)}

    # 8. 벤치마크별 표본 오차: 정확도형(5개)
    best_other_name = {b: rank_primary[b]["best_other"] for b in BENCH}
    acc_rows = {}
    for b in ACC_BENCH:
        n = N_TEST[b]
        pm = col(b, PRIMARY[b], "Memorilla") / 100
        pb = col(b, PRIMARY[b], best_other_name[b]) / 100
        diff = pm - pb
        d_ind = pm * (1 - pb) + pb * (1 - pm)  # 독립일 때 불일치 비율 (쌍체 상관이 없다고 본 보수적 값)
        d_min = abs(diff)                       # 한쪽이 다른 쪽을 포함할 때의 최소 불일치
        row = {"n": n, "memorilla": pm * 100, "best_other": best_other_name[b], "best_other_acc": pb * 100,
               "diff_pp": round(diff * 100, 2),
               "wilson95_memorilla": [round(100 * x, 1) for x in wilson(round(pm * n), n)],
               "wilson95_best_other": [round(100 * x, 1) for x in wilson(round(pb * n), n)],
               "p_unpaired_conservative": float(p_paired(diff, n, d_ind)),
               "p_paired_disc_half_of_independent": float(p_paired(diff, n, max(0.5 * d_ind, abs(diff) + 1e-9))),
               "p_paired_best_case": float(p_paired(diff, n, d_min + 1e-9)),
               "questions_equivalent": round(diff * n, 1)}
        acc_rows[b] = row
    # PV4: 사용자 30명 군집(문항 약 141/명). 설계 효과 sensitivity
    n, m_per = 4237, 141.3
    pm, pb = 0.6665, 0.6788
    diff = pm - pb
    d_ind = pm * (1 - pb) + pb * (1 - pm)
    acc_rows["PV4"]["clustered_p_unpaired"] = {
        f"icc={rho}": float(2 * (1 - stats.norm.cdf(abs(diff) / math.sqrt((d_ind - diff ** 2) / n * (1 + (m_per - 1) * rho)))))
        for rho in (0.02, 0.05, 0.1)}
    res["accuracy_benchmarks"] = acc_rows
    # PubMedQA: 다수 클래스(yes) 기준선. PQA-L 라벨 비율은 PubMedQA 논문(Jin 2019)에서 yes 55.2%, no 33.8%, maybe 11.0%.
    res["pubmedqa_majority_baseline_pct_note"] = "PQA-L yes 55.2% (Jin 2019, 기억 기반이므로 데이터로 재확인 필요). 테스트 100개의 라벨 분포는 미공개"
    res["pubmedqa_wilson_memorilla"] = [round(100 * x, 1) for x in wilson(59, 100)]
    res["pubmedqa_wilson_best"] = [round(100 * x, 1) for x in wilson(69, 100)]

    # 9. 연속형 지표(NQA, LaMP-4, LaMP-7): 쌍체 차이의 문항별 SD가 얼마 이하여야 유의한가
    cont = {}
    for b in ("NQA", "LaMP-4", "LaMP-7"):
        n = N_TEST[b]
        diff = col(b, PRIMARY[b], "Memorilla") - col(b, PRIMARY[b], best_other_name[b])
        sd_crit = abs(diff) * math.sqrt(n) / 1.96
        cont[b] = {"n": n, "best_other": best_other_name[b], "diff": round(diff, 2),
                   "max_paired_sd_for_p05": round(sd_crit, 1),
                   "p_if_sd_15": float(2 * (1 - stats.norm.cdf(abs(diff) / (15 / math.sqrt(n))))),
                   "p_if_sd_25": float(2 * (1 - stats.norm.cdf(abs(diff) / (25 / math.sqrt(n))))),
                   "p_if_sd_35": float(2 * (1 - stats.norm.cdf(abs(diff) / (35 / math.sqrt(n)))))}
    res["continuous_benchmarks"] = cont
    # Holm: 8개 벤치마크 검정 (정확도형은 보수적 쌍체 없음 p, 연속형은 SD=25 가정)
    ps = {b: acc_rows[b]["p_unpaired_conservative"] for b in ACC_BENCH}
    ps.update({b: cont[b]["p_if_sd_25"] for b in cont})
    order = sorted(ps, key=lambda b: ps[b])
    holm, running = {}, 0.0
    for i, b in enumerate(order):
        running = max(running, min(1.0, ps[b] * (len(order) - i)))
        holm[b] = {"p": ps[b], "holm_p": running, "reject_05": running < 0.05}
    res["holm_8_benchmarks"] = holm
    res["holm_note"] = "대 최고 기준선(주 지표)의 양측 검정. 정확도형은 불일치 비율을 독립으로 둔 보수적 p, 연속형은 문항별 쌍체 SD 25를 가정한 값이라 가정에 의존. PV4, NQA, PubMedQA는 기준선이 위인 벤치마크"

    # 10. 어디까지가 학습 효과인가: 잡음 문서 시험(표 13 근처 본문 수치)
    res["noise_docs_note"] = {"FactKG_drop_memorilla": 5.93, "FactKG_drop_qformer": 5.11, "documents_only_delta": 0.04,
                              "memorilla_4b_factkg": 82.56, "memorilla_4b_factkg_with_noise_docs": round(82.56 - 5.93, 2),
                              "closed_book_8b_factkg_table11": 65.97, "rag50_8b_factkg": 78.39,
                              "caveat": "4B 디코더, 처음부터 학습한 절제용 수치라 표 11과 직접 비교 불가. 4B 닫힌 책 FactKG는 미보고"}

    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
