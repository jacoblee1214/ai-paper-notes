"""재계산 스크립트와 결과 JSON의 불변식 시험. 실행: pytest -p no:cacheprovider analysis/test_checks.py
(recompute_paths.py, theory_check.py, table_checks.py를 먼저 실행해 *_results.json을 만들어 둔다.)"""
import json
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import theory_check as T  # noqa: E402
import table_checks as C  # noqa: E402


def load(name):
    path = HERE / name
    if not path.exists():
        pytest.skip(f"{name} 없음")
    return json.load(open(path))


def test_sum_identity():
    for n in range(2, 16):
        for s in range(2, n + 1):
            lhs = sum(math.comb(n, i) * math.comb(n - i, s - i) for i in range(1, s))
            assert lhs == math.comb(n, s) * (2 ** s - 2)


def test_closed_form_matches_enumeration():
    assert abs(T.brute_force_expected(4, 0.3) - T.exact_evals(4, 0.3)) < 1e-9


def test_extreme_p():
    for n in (3, 8, 14):
        assert abs(T.exact_evals(n, 0.0) - (2 ** n - 1)) < 1e-9  # 아무것도 인과가 아니면 전부 평가
        assert abs(T.exact_evals(n, 1.0) - n) < 1e-9  # 단일 노드가 모두 인과면 크기 1만 평가


def test_first_order_is_below_exact_at_paper_values():
    for _, n, p in T.PAIRS:
        assert T.first_order(n, p) < T.exact_evals(n, p)


def test_exponent_grows_with_n():
    a = T.log_exact_evals(200, 0.05) / math.log(200)
    b = T.log_exact_evals(10 ** 5, 0.05) / math.log(10 ** 5)
    assert b > a + 1.0 and b > math.floor(math.log2(1 / 0.05 + 2))


def test_wilson_contains_point_estimate():
    for k, n in ((0, 83), (79, 83), (18, 18), (1, 5)):
        lo, hi = C.wilson(k, n)
        assert 0 <= lo <= k / n <= hi <= 1


def test_s_star_and_p_reproduce_table_fg():
    r = load("recompute_paths_results.json")["table_FG_comparison"]
    for m, v in r.items():
        assert abs(v["overall_s_paper"] - v["overall_s_recomputed"]) <= 0.005 + 1e-9, m
        assert abs(v["overall_p_paper"] - v["overall_p_recomputed"]) <= 0.0003, m


def test_sample_counts_and_hit_consistency():
    r = load("recompute_paths_results.json")
    assert sum(v["N"] for v in r["settings"].values()) == 5787
    assert r["hit_rate_consistency"]["cells_checked"] == 70
    assert len(r["hit_rate_consistency"]["cells_not_k_over_N"]) == 5


def test_table3_recomputed_from_table_a():
    r = load("table_checks_results.json")
    assert r["table3_worst_abs_diff"] <= 0.0011


def test_table5_vision_fst_reduction_mismatch():
    r = load("table_checks_results.json")["table5_recompute"]
    assert abs(r["GPT2-xs"]["paper_F_pct"] - r["GPT2-xs"]["recomp_F_pct"]) < 0.2
    assert r["ViT-tiny"]["paper_F_pct"] - r["ViT-tiny"]["recomp_F_pct"] < -2.5


def test_theorem2_eq4_is_far_below_observed_hit_for_most_settings():
    t2 = load("theory_check_results.json")["T2"]
    low = [k for k, v in t2.items() if v["reliability_eq4"] < 0.3]
    assert len(low) == 8
