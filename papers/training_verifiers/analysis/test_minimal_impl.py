"""minimal_impl.py 시험. 실행: python3 -m pytest analysis -q  (데이터 파일이 없으면 data/ 시험은 건너뛴다)"""
import itertools
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import minimal_impl as mi  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")

LEVELS = [
    ([0.1, 0.3, 0.6], [0.6, 0.3, 0.1]),  # 정답이 높은 점수 쪽
    ([0.2, 0.3, 0.5], [0.5, 0.3, 0.2]),
    ([0.0, 0.5, 0.5], [0.5, 0.5, 0.0]),
]


# ---------- 1. 풀이 파싱 ----------
EX = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips altogether.\n#### 72"


def test_parse_example():
    steps, ans = mi.split_solution(EX)
    assert len(steps) == 2 and ans == "72"
    assert mi.step_count(EX) == 2
    assert mi.calc_annotations(EX) == [("48/2", "24"), ("48+24", "72")]
    assert mi.final_answer(EX) == 72.0


def test_final_answer_comma_and_missing():
    assert mi.final_answer("x\n#### 1,250") == 1250.0
    assert mi.final_answer("no marker") is None
    assert mi.final_answer("x\n#### -3.5") == -3.5


def test_eval_annotation_allows_only_arithmetic():
    assert mi.eval_annotation("20+10") == 30.0
    assert mi.eval_annotation("(3+4)*2/7") == 2.0
    assert mi.eval_annotation("__import__('os')") is None
    assert mi.eval_annotation("1/0") is None


@pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "train.jsonl")), reason="data/ 없음")
def test_gsm8k_counts():
    import json
    for name, n in (("train", 7473), ("test", 1319)):
        rows = [json.loads(l) for l in open(os.path.join(DATA, f"{name}.jsonl"))]
        assert len(rows) == n
        assert all(mi.final_answer(r["answer"]) is not None for r in rows)
        # 계산기 주석이 맞는 식이면 값이 일치한다(부록 C: 주석은 거의 틀리지 않는다)
        bad = 0
        tot = 0
        for r in rows[:500]:
            for expr, val in mi.calc_annotations(r["answer"]):
                v = mi.eval_annotation(expr)
                if v is None:
                    continue
                tot += 1
                try:
                    bad += abs(v - float(val.replace(",", ""))) > 0.01 * max(1.0, abs(v))
                except ValueError:
                    pass
        assert tot > 100 and bad / tot < 0.02


# ---------- 2. best-of-N 이산 정확식 ----------
@pytest.mark.parametrize("c,w", LEVELS)
@pytest.mark.parametrize("p", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("N", [1, 2, 3, 4])
def test_discrete_closed_form_matches_enumeration(c, w, p, N):
    assert mi.best_of_n_discrete(p, c, w, N) == pytest.approx(mi.best_of_n_discrete_enum(p, c, w, N), abs=1e-12)


@pytest.mark.parametrize("c,w", LEVELS)
def test_n1_equals_base_rate(c, w):
    for p in (0.0, 0.2, 0.7, 1.0):
        assert mi.best_of_n_discrete(p, c, w, 1) == pytest.approx(p)


def test_uninformative_verifier_stays_at_base_rate():
    c = w = [0.2, 0.3, 0.5]
    for N in (1, 5, 50):
        assert mi.best_of_n_discrete(0.3, c, w, N) == pytest.approx(0.3)


def test_perfect_verifier_equals_pass_at_n():
    # 정답은 최고 레벨에만, 오답은 낮은 레벨에만 있으면 best-of-N = 1-(1-p)^N
    c, w = [0, 0, 1.0], [0.5, 0.5, 0]
    for p in (0.1, 0.3):
        for N in (1, 3, 10):
            assert mi.best_of_n_discrete(p, c, w, N) == pytest.approx(1 - (1 - p) ** N)


# ---------- 3. 단조 정리: q(s)가 단조면 N에 대해 비감소 ----------
def test_expected_max_posterior_equals_best_of_n():
    for c, w in LEVELS:
        for p in (0.2, 0.6):
            for N in (1, 2, 5, 9):
                assert mi.expected_max_posterior(p, c, w, N) == pytest.approx(mi.best_of_n_discrete(p, c, w, N), abs=1e-12)


def test_monotone_posterior_implies_nondecreasing_in_N():
    c, w = [0.1, 0.3, 0.6], [0.6, 0.3, 0.1]  # q 단조 증가
    for p in (0.05, 0.3, 0.7):
        q = mi.posterior_correct(p, c, w)
        assert np.all(np.diff(q) >= 0)
        vals = [mi.best_of_n_discrete(p, c, w, N) for N in range(1, 40)]
        assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))


def test_nonmonotone_posterior_can_decline():
    # 가장 높은 레벨이 오답으로 가득 찬 검증기(속는 꼭대기): q가 마지막 레벨에서 꺾인다
    c, w = [0.2, 0.7, 0.1], [0.5, 0.2, 0.3]
    p = 0.3
    q = mi.posterior_correct(p, c, w)
    assert q[2] < q[1]
    vals = [mi.best_of_n_discrete(p, c, w, N) for N in range(1, 60)]
    peak = int(np.argmax(vals))
    assert 0 < peak < len(vals) - 1 and vals[-1] < vals[peak] - 0.01


# ---------- 4. 연속(정규) 점수 정확식 ----------
def test_gauss_n1_is_p():
    for d, r in ((1.0, 1.0), (2.0, 1.5)):
        assert mi.best_of_n_gauss(0.37, 1, d, r) == pytest.approx(0.37, abs=1e-6)


def test_gauss_matches_fine_discretization():
    # 정규 점수를 촘촘한 이산 레벨로 바꾸면 이산 정확식과 같은 값에 수렴한다
    d, r, p = 1.2, 1.3, 0.25
    s = np.linspace(-12, 12, 6001)
    edges = np.concatenate([[-np.inf], (s[:-1] + s[1:]) / 2, [np.inf]])
    c = np.diff(mi.norm_cdf(edges - d))
    w = np.diff(mi.norm_cdf(edges / r))
    for N in (2, 10, 100):
        assert mi.best_of_n_gauss(p, N, d, r) == pytest.approx(mi.best_of_n_discrete(p, c, w, N), abs=2e-4)


def test_equal_variance_is_monotone_and_tends_to_one():
    vals = mi.best_of_n_curve(0.2, [1, 2, 4, 16, 64, 256, 4096], 1.5, 1.0)
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))
    assert vals[-1] > 0.98


def test_heavier_wrong_tail_has_interior_peak_then_falls_to_zero():
    Ns = [1, 4, 16, 64, 256, 1024, 4096, 16384, 10 ** 6]
    vals = mi.best_of_n_curve(0.3, Ns, 1.5, 1.3)
    peak = int(np.argmax(vals))
    assert 0 < peak < len(Ns) - 1
    assert vals[peak] > vals[0] + 0.3 and vals[-1] < vals[peak] - 0.3


def test_peak_moves_right_when_tails_match_better():
    Ns = [2 ** i for i in range(0, 20)]
    peaks = []
    for r in (1.5, 1.3, 1.2, 1.1):
        v = mi.best_of_n_curve(0.3, Ns, 1.5, r)
        peaks.append(Ns[int(np.argmax(v))])
    assert peaks == sorted(peaks) and peaks[-1] > peaks[0]


# ---------- 5. 문항 집합 ----------
def test_pass_at_n_bounds_and_values():
    a, b = 2.0, 3.0
    assert mi.pass_at_n(a, b, 1) == pytest.approx(a / (a + b), abs=1e-9)
    assert mi.beta_cdf(0.3, 1.0, 1.0) == pytest.approx(0.3)
    assert mi.beta_cdf(0.5, 2.0, 2.0) == pytest.approx(0.5)
    assert mi.beta_cdf(0.25, 2.0, 1.0) == pytest.approx(0.0625)
    assert mi.pass_at_n(a, b, 100) > mi.pass_at_n(a, b, 10)
    a2, b2 = mi.beta_for_mean_pass(0.2, 0.83, 100)
    assert a2 / (a2 + b2) == pytest.approx(0.2)
    assert mi.pass_at_n(a2, b2, 100) == pytest.approx(0.83, abs=1e-6)
    # 닫힌 식과 비교: 균일 분포 Beta(1,1)에서 pass@N = N/(N+1)
    assert mi.pass_at_n(1.0, 1.0, 9) == pytest.approx(0.9, abs=2e-3)


def test_dataset_curve_below_pass_at_n():
    a, b = mi.beta_for_mean_pass(0.2, 0.83, 100)
    cur = mi.dataset_best_of_n([1, 10, 100], 1.5, 1.2, a, b, n_p=20)
    assert cur[0] == pytest.approx(0.2, abs=2e-3)
    for N, v in zip([1, 10, 100], cur):
        assert v <= mi.pass_at_n(a, b, N) + 1e-3


# ---------- 6. 상위 k개 다수결 ----------
def test_topk_vote_basic():
    assert mi.topk_vote([7, 3, 3, 9], 1) == 7
    assert mi.topk_vote([7, 3, 3, 9], 3) == 3
    assert mi.topk_vote([7, 3, 9, 3], 2) == 7  # 1표씩이면 더 높은 순위
    assert mi.topk_vote([7, 3, 3, 3], 4) == 3
    assert mi.topk_vote([1, 2, 2, 1], 4) == 1  # 2표 대 2표: 더 높은 순위(1)


def test_topk_k1_equals_best_of_n():
    c, w = [0.1, 0.3, 0.6], [0.6, 0.3, 0.1]
    p, N = 0.3, 4
    ex = mi.topk_accuracy_exact(p, c, w, N, 1, n_wrong=2)
    assert ex == pytest.approx(mi.best_of_n_discrete(p, c, w, N), abs=1e-12)


def test_topk_exact_vs_monte_carlo():
    c, w = [0.1, 0.3, 0.6], [0.6, 0.3, 0.1]
    p, N = 0.35, 4
    mc = mi.topk_accuracy_mc(p, c, w, N, [1, 2, 3, 4], n_problems=300000, seed=1, n_wrong=2)
    for k in (1, 2, 3, 4):
        assert mc[k] == pytest.approx(mi.topk_accuracy_exact(p, c, w, N, k, n_wrong=2), abs=0.004)


def test_topk_mc_is_deterministic():
    c, w = [0.1, 0.3, 0.6], [0.6, 0.3, 0.1]
    a = mi.topk_accuracy_mc(0.3, c, w, 20, [1, 5], n_problems=2000, seed=3)
    b = mi.topk_accuracy_mc(0.3, c, w, 20, [1, 5], n_problems=2000, seed=3)
    assert a == b


def test_topk_vote_helps_when_verifier_is_weak():
    # 검증기가 약하고 오답이 흩어져 있으면 상위 몇 개의 다수결이 최고 1개보다 낫다(그림 7b의 k=3-5 최적과 같은 방향)
    c, w = [0.2, 0.3, 0.5], [0.4, 0.3, 0.3]
    r = mi.topk_accuracy_mc(0.3, c, w, 100, [1, 5, 100], n_problems=20000, seed=0, n_wrong=8, rho=0.9)
    assert r[5] > r[1]


def test_topk_all_candidates_equals_plain_majority_when_wrong_answers_scattered():
    # k = N이면 점수는 동점 처리에만 쓰인다. 오답이 아주 많이 흩어지면 다수결은 거의 정답 확률의 단조 함수
    c = w = [0.5, 0.5]
    r = mi.topk_accuracy_mc(0.4, c, w, 15, [15], n_problems=20000, seed=0, n_wrong=30, rho=1.0)
    assert r[15] > 0.9


# ---------- 7. 통과하면 멈추는 재시도 ----------
@pytest.mark.parametrize("p,sens,fpr", [(0.3, 0.9, 0.2), (0.1, 0.5, 0.5), (0.6, 1.0, 0.0)])
@pytest.mark.parametrize("N", [1, 2, 3, 5])
def test_first_pass_matches_enumeration(p, sens, fpr, N):
    for a, b in zip(mi.first_pass_outcomes(p, sens, fpr, N), mi.first_pass_enum(p, sens, fpr, N)):
        assert a == pytest.approx(b, abs=1e-12)


def test_first_pass_false_acceptance_converges_to_one_minus_precision():
    p, sens, fpr = 0.3, 0.9, 0.2
    prec = p * sens / (p * sens + (1 - p) * fpr)
    acc, good, bad = mi.first_pass_outcomes(p, sens, fpr, 10_000)
    assert acc == pytest.approx(1.0) and bad == pytest.approx(1 - prec) and good == pytest.approx(prec)
    # N을 늘려도 수락된 것 중 틀린 비율은 그대로이고 수락만 늘어난다
    r = [mi.first_pass_outcomes(p, sens, fpr, N) for N in (1, 2, 4, 8)]
    assert all(abs(b / a - (1 - prec)) < 1e-12 for a, g, b in r)
    assert all(r[i][2] < r[i + 1][2] for i in range(3))
