"""minimal_impl.py의 결정적 성질 시험. 난수 없음, 몬테카를로 없음, NLI·LLM 없음.
실행: python -m pytest semantic_uncertainty/analysis -q   (저장소 루트에서)
"""
import itertools
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import minimal_impl as m  # noqa: E402

E, N, C = m.ENTAILMENT, m.NEUTRAL, m.CONTRADICTION
TOL = 1e-12


# ---------------------------------------------------------------- 고정 예
def ent_from_equiv_pairs(n, pairs, other=C):
    """pairs에 든 쌍은 양방향 함의, 나머지는 other(모순 또는 중립) 라벨."""
    M = np.full((n, n), other)
    for i in range(n):
        M[i, i] = E
    for i, j in pairs:
        M[i, j] = M[j, i] = E
    return M


def matrix_equiv(M, rule):
    return lambda i, j: rule(M, i, j)


def mass_logp(probs):
    return np.log(np.asarray(probs, dtype=float))


# ---------------------------------------------------------------- 표 1 (논문 숫자)
def test_table1_scenario1_entropy_equals_semantic_entropy():
    p = [0.5, 0.4, 0.1]
    labels = [0, 1, 2]                       # 모두 다른 의미
    assert m.shannon(p) == pytest.approx(0.9433, abs=5e-5)
    assert m.se_shannon(mass_logp(p), labels) == pytest.approx(m.shannon(p), abs=TOL)
    assert round(m.shannon(p), 2) == 0.94    # 표 1(a)


def test_table1_scenario2_semantic_entropy_drops():
    p = [0.5, 0.4, 0.1]
    labels = [0, 0, 1]                       # Paris, It's Paris 가 같은 군집
    assert m.shannon(p) == pytest.approx(0.9433, abs=5e-5)
    se = m.se_shannon(mass_logp(p), labels)
    assert se == pytest.approx(0.3251, abs=5e-5)
    assert round(se, 2) == 0.33              # 표 1(b)


# ---------------------------------------------------------------- 성질 1: 모두 같은 의미면 0
@pytest.mark.parametrize("logp", [[-0.1, -2.0, -3.0], [-1.0] * 5, [-0.3]])
def test_all_same_meaning_gives_zero_for_normalised_forms(logp):
    labels = [0] * len(logp)
    assert m.se_shannon(logp, labels) == pytest.approx(0.0, abs=TOL)
    assert m.se_discrete(labels) == 0.0


def test_eq4_is_not_zero_when_masses_are_not_normalised():
    """식 4는 정규화하지 않는다. 길이 정규화 확률(기하 평균)을 쓰면 군집 질량이 1을 넘어
    -log p(c)가 음수가 되어 한 군집이어도 0이 아니다. 공식 코드의 shift 5는 이를 상수만큼 올린다."""
    avg_logp = np.log([0.5] * 10)            # 표본 10개가 같은 문장, 기하 평균 확률 0.5
    labels = [0] * 10
    assert m.se_eq4(avg_logp, labels) == pytest.approx(-math.log(5.0), abs=TOL)   # 질량 5, 로그 +1.609
    assert m.se_official_code(avg_logp, labels) == pytest.approx(5.0 - math.log(5.0), abs=TOL)
    assert m.se_shannon(avg_logp, labels) == pytest.approx(0.0, abs=TOL)           # 정규화하면 0


def test_official_code_shift_is_a_constant_offset():
    """shift는 모든 행에 같은 상수를 더하므로 순위와 AUROC를 바꾸지 않는다."""
    rows = [([-0.2, -1.0, -2.5], [0, 0, 1]), ([-0.5, -0.5, -0.5], [0, 1, 2]), ([-0.1, -3.0, -3.0], [0, 1, 1])]
    a = np.array([m.se_official_code(lp, lab, 5.0) for lp, lab in rows])
    b = np.array([m.se_official_code(lp, lab, 0.0) for lp, lab in rows])
    assert np.allclose(a - b, 5.0, atol=TOL)
    y = np.array([0, 1, 1])
    assert m.auroc_uncertainty(a, 1 - y) == m.auroc_uncertainty(b, 1 - y)


# ---------------------------------------------------------------- 성질 2: 군집을 합치면 줄거나 같다
def test_merging_clusters_never_increases_shannon_entropy_exhaustive():
    """표본 6개의 모든 분할(Bell 수 203) 쌍에서, 정제 관계에 있으면 거친 쪽의 엔트로피가 작거나 같다."""
    w = np.array([0.31, 0.22, 0.17, 0.14, 0.11, 0.05])
    logp = np.log(w)
    parts = [p for p in m.set_partitions(range(6))]
    assert len(parts) == 203

    def labels_of(part):
        lab = np.zeros(6, dtype=int)
        for k, blk in enumerate(part):
            lab[blk] = k
        return lab

    def refines(fine, coarse):
        return all(any(set(f) <= set(c) for c in coarse) for f in fine)

    ent = [m.se_shannon(logp, labels_of(p)) for p in parts]
    checked = 0
    for i, pf in enumerate(parts):
        for j, pc in enumerate(parts):
            if refines(pf, pc):
                assert ent[j] <= ent[i] + 1e-12
                checked += 1
    assert checked > 203                       # 자기 자신 포함, 실제 정제 쌍이 있다


def test_eq4_merging_can_increase_the_estimate():
    """식 4(서로 다른 군집 균등 평균)는 합치기에 단조가 아니다. 큰 두 군집을 합치면 값이 오른다."""
    logp = mass_logp([0.45, 0.45, 0.05, 0.05])
    before = m.se_eq4(logp, [0, 1, 2, 3])
    after = m.se_eq4(logp, [0, 0, 1, 2])
    assert after > before                       # 2.0323 > 1.8971
    assert before == pytest.approx(1.8971, abs=5e-5)
    assert after == pytest.approx(2.0323, abs=5e-5)
    # 같은 분할에서 Shannon 판은 단조(1.018 -> 0.394)
    assert m.se_shannon(logp, [0, 0, 1, 2]) < m.se_shannon(logp, [0, 1, 2, 3])


def test_semantic_entropy_at_most_sequence_entropy_with_equality_iff_singletons():
    w = np.array([0.4, 0.3, 0.2, 0.1])
    logp = np.log(w)
    pe = m.sequence_entropy_normalised(logp)
    assert m.se_shannon(logp, [0, 1, 2, 3]) == pytest.approx(pe, abs=TOL)
    assert m.se_shannon(logp, [0, 0, 1, 2]) < pe
    # 사슬 규칙: H(S) = H(C) + H(S | C)
    labels = np.array([0, 0, 1, 1])
    lm = m.cluster_log_mass(logp, labels)
    pc = np.exp(lm)
    h_s_given_c = sum(pc[c] * m.shannon(w[labels == c] / pc[c]) for c in range(2))
    assert pe == pytest.approx(m.se_shannon(logp, labels) + h_s_given_c, abs=TOL)


# ---------------------------------------------------------------- 성질 3: 비추이 함의에서 군집이 순서에 따라 달라진다
def nontransitive_matrix():
    # a=0, b=1, c=2: a~b, b~c, 그러나 a와 c는 모순
    return ent_from_equiv_pairs(3, [(0, 1), (1, 2)], other=C)


def test_greedy_clustering_depends_on_order_when_equivalence_is_not_transitive():
    M = nontransitive_matrix()
    eq = matrix_equiv(M, m.equivalent_paper)
    abc = m.cluster_first_member(3, eq, order=[0, 1, 2])
    bac = m.cluster_first_member(3, eq, order=[1, 0, 2])
    assert abc == frozenset({frozenset({0, 1}), frozenset({2})})
    assert bac == frozenset({frozenset({0, 1, 2})})
    assert len(abc) != len(bac)                 # 군집 수가 2 대 1
    # 같은 확률이면 의미 엔트로피도 달라진다
    logp = np.log([0.5, 0.3, 0.2])
    se_abc = m.se_shannon(logp, m.labels_from_clusters(abc, 3))
    se_bac = m.se_shannon(logp, m.labels_from_clusters(bac, 3))
    assert se_abc == pytest.approx(m.shannon([0.8, 0.2]), abs=TOL)
    assert se_bac == pytest.approx(0.0, abs=TOL)


def test_greedy_clustering_is_order_free_when_equivalence_is_transitive():
    M = ent_from_equiv_pairs(4, [(0, 1), (2, 3)])           # 두 덩어리, 추이적
    eq = matrix_equiv(M, m.equivalent_paper)
    results = {m.cluster_first_member(4, eq, order=o) for o in itertools.permutations(range(4))}
    assert results == {frozenset({frozenset({0, 1}), frozenset({2, 3})})}


def test_three_algorithms_give_three_answers_on_one_graph():
    """같은 동치 그래프 {(0,3),(2,3)}에서 논문 의도, 공식 코드, 연결 성분이 모두 다르다."""
    M = ent_from_equiv_pairs(4, [(0, 3), (2, 3)])
    eq = matrix_equiv(M, m.equivalent_paper)
    first = m.cluster_first_member(4, eq)
    code = m.cluster_pairwise_overwrite(4, eq)
    comp = m.cluster_components(4, eq)
    assert first == frozenset({frozenset({0, 3}), frozenset({1}), frozenset({2})})
    assert code == frozenset({frozenset({0}), frozenset({1}), frozenset({2, 3})})
    assert comp == frozenset({frozenset({0, 2, 3}), frozenset({1})})
    assert len({first, code, comp}) == 3


def test_pairwise_overwrite_chains_where_first_member_does_not():
    """경로 그래프 0-1-2: 논문 의도는 2를 첫 구성원 0과만 비교해 떼어 놓지만 공식 코드는 사슬로 합친다."""
    M = ent_from_equiv_pairs(3, [(0, 1), (1, 2)])
    eq = matrix_equiv(M, m.equivalent_paper)
    assert m.cluster_first_member(3, eq) == frozenset({frozenset({0, 1}), frozenset({2})})
    assert m.cluster_pairwise_overwrite(3, eq) == frozenset({frozenset({0, 1, 2})})


def test_algorithm1_as_printed_is_not_a_partition():
    """Algorithm 1을 인쇄된 대로(break 없음, 단독 군집을 조건 없이 추가) 실행하면 분할이 아니다."""
    M = ent_from_equiv_pairs(3, [(0, 1)])
    eq = matrix_equiv(M, m.equivalent_paper)
    sets, is_partition = m.cluster_as_printed(3, eq)
    assert not is_partition
    assert frozenset({0, 1}) in sets and frozenset({1}) in sets    # 표본 1이 두 군집에 속함


def test_overwrite_depends_on_processing_order():
    """공식 코드는 list(set(...)) 순서로 처리한다. 순서만 바꿔도 군집이 달라지는 그래프가 있다."""
    M = ent_from_equiv_pairs(4, [(0, 3), (2, 3)])
    eq = matrix_equiv(M, m.equivalent_paper)
    outs = {m.cluster_pairwise_overwrite(4, eq, order=o) for o in itertools.permutations(range(4))}
    assert len(outs) > 1


# ---------------------------------------------------------------- 동치 판정 규칙: 논문 대 공식 코드
def test_neutral_is_equivalent_under_code_rule_but_not_under_paper_rule():
    M = ent_from_equiv_pairs(2, [], other=N)                # 두 방향 모두 중립
    assert m.equivalent_paper(M, 0, 1) is False
    assert m.equivalent_code(M, 0, 1) is True
    M2 = ent_from_equiv_pairs(2, [], other=C)               # 모순이면 둘 다 다름
    assert m.equivalent_paper(M2, 0, 1) is False and m.equivalent_code(M2, 0, 1) is False
    M3 = ent_from_equiv_pairs(2, [(0, 1)])                  # 양방향 함의면 둘 다 같음
    assert m.equivalent_paper(M3, 0, 1) is True and m.equivalent_code(M3, 0, 1) is True


def test_one_way_entailment_is_not_equivalence():
    M = np.array([[E, E], [N, E]])                           # 0 => 1 만 함의("Paris." 대 "Paris is the capital")
    assert m.equivalent_paper(M, 0, 1) is False
    assert m.equivalent_code(M, 0, 1) is True                # 코드는 중립이면 같게 본다


def test_label_ids_match_deberta_large_mnli():
    assert (m.CONTRADICTION, m.NEUTRAL, m.ENTAILMENT) == (0, 1, 2)


# ---------------------------------------------------------------- 식 4의 "불편 추정량" 주장: 정확한 열거
def test_draw_mean_is_exactly_unbiased_for_every_M():
    p = np.array([0.5, 0.3, 0.2])
    for M in (1, 2, 3, 4, 5):
        r = m.exact_expectations(p, M)
        assert r["draw_mean"] == pytest.approx(r["H"], abs=1e-12)


@pytest.mark.parametrize("p", [[0.5, 0.3, 0.2], [0.7, 0.2, 0.1], [0.45, 0.45, 0.05, 0.05]])
def test_eq4_distinct_mean_is_unbiased_for_M_le_2(p):
    for M in (1, 2):
        r = m.exact_expectations(p, M)
        assert r["eq4_distinct"] == pytest.approx(r["H"], abs=1e-12)


def test_eq4_distinct_mean_is_biased_for_M3_two_classes_except_at_half():
    # K=2, M=3 닫힌 식: p^3 + 1.5pq = p  <=>  p in {0, 0.5, 1}
    r_half = m.exact_expectations([0.5, 0.5], 3)
    assert r_half["eq4_distinct"] == pytest.approx(r_half["H"], abs=1e-12)
    r = m.exact_expectations([0.8, 0.2], 3)
    assert abs(r["eq4_distinct"] - r["H"]) > 1e-3
    p, q = 0.8, 0.2
    closed = -(p**3 + 1.5 * p * q) * math.log(p) - (q**3 + 1.5 * p * q) * math.log(q)
    assert r["eq4_distinct"] == pytest.approx(closed, abs=1e-12)


def test_eq4_overestimates_and_bias_grows_with_M():
    """p=(0.8, 0.2): 식 4의 기댓값은 H=0.5004를 웃돌고 M이 커질수록 더 웃돈다(M=3,5,10: 0.567, 0.689, 0.842).
    정확한 p(c)를 줘도 그렇다. 서로 다른 군집만 균등 평균하므로 드문 군집의 큰 -log p가 과대 반영된다."""
    vals = [m.exact_expectations([0.8, 0.2], M)["eq4_distinct"] for M in (3, 5, 10)]
    assert vals == pytest.approx([0.5669, 0.6894, 0.8419], abs=5e-5)
    assert vals[0] < vals[1] < vals[2]
    assert all(v > 0.5004 for v in vals)


def test_eq4_limit_is_log_geometric_mean_not_entropy():
    """M -> infinity이면 |D| -> K라서 식 4의 기댓값은 -(1/K) sum_c log p(c)로 간다(균등할 때만 H와 같다)."""
    p = np.array([0.8, 0.2])
    r = m.exact_expectations(p, 400)
    assert r["eq4_distinct"] == pytest.approx(-np.log(p).mean(), abs=1e-6)     # 0.9163
    assert r["eq4_distinct"] > r["H"] + 0.4
    u = m.exact_expectations([0.25] * 4, 3)                                      # 균등 분포는 M=3에서도 거의 H
    assert u["eq4_distinct"] <= -np.log(0.25) + 1e-12


def test_discrete_plugin_is_downward_biased():
    r = m.exact_expectations([0.6, 0.3, 0.1], 5)
    assert r["plugin_disc"] < r["H"]


# ---------------------------------------------------------------- 성질 4: AUROC
def test_auroc_fixed_array_matches_hand_count():
    score = np.array([0.1, 0.4, 0.35, 0.8])
    pos = np.array([0, 0, 1, 1])
    # 양성(0.35, 0.8) 대 음성(0.1, 0.4): 쌍 4개 중 3개가 양성 > 음성 -> 0.75
    assert m.auroc(score, pos) == pytest.approx(0.75, abs=TOL)
    assert m.auroc_bruteforce(score, pos) == pytest.approx(0.75, abs=TOL)


def test_auroc_ties_count_half():
    assert m.auroc([1, 1, 1, 1], [1, 0, 1, 0]) == 0.5
    assert m.auroc([2, 1, 1, 0], [1, 1, 0, 0]) == pytest.approx(3.5 / 4, abs=TOL)


def test_auroc_rank_matches_bruteforce_on_fixed_grid():
    scores = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8], dtype=float)
    for mask in range(1, 2**12 - 1, 97):
        pos = np.array([(mask >> k) & 1 for k in range(12)])
        if pos.sum() in (0, 12):
            continue
        assert m.auroc(scores, pos) == pytest.approx(m.auroc_bruteforce(scores, pos), abs=1e-12)


def test_auroc_flip_and_monotone_invariance():
    score = np.array([0.2, 0.9, 0.4, 0.7, 0.1, 0.5])
    pos = np.array([0, 1, 0, 1, 0, 1])
    a = m.auroc(score, pos)
    assert m.auroc(-score, pos) == pytest.approx(1 - a, abs=TOL)
    assert m.auroc(np.exp(3 * score), pos) == pytest.approx(a, abs=TOL)
    assert m.auroc(score + 5.0, pos) == pytest.approx(a, abs=TOL)       # shift 불변


def test_auroc_uncertainty_orientation():
    """불확실성이 높을수록 틀린 답이면 AUROC가 1. 논문 6절의 서술(맞는 답이 더 높은 불확실성)은 반대 방향이다."""
    unc = np.array([0.1, 0.2, 0.8, 0.9])
    correct = np.array([1, 1, 0, 0])
    assert m.auroc_uncertainty(unc, correct) == 1.0
    assert m.auroc(unc, correct) == 0.0                                 # 논문 문장 그대로 읽으면 0


def test_auroc_semantic_entropy_beats_predictive_entropy_on_paraphrase_example():
    """토이 4문항: 정답 문항은 같은 뜻의 표현만 갈리고(어휘 불확실성), 오답 문항은 뜻이 갈린다.
    확률만 보는 PE는 둘을 못 가르고 의미 군집을 쓰면 완전히 가른다."""
    logp = np.log([0.25, 0.25, 0.25, 0.25])                              # 네 표본 모두 같은 질량
    correct_labels = [0, 0, 0, 0]                                        # 한 뜻
    wrong_labels = [0, 1, 2, 3]                                          # 네 뜻
    pe = [m.sequence_entropy_normalised(logp)] * 4
    se = [m.se_shannon(logp, correct_labels)] * 2 + [m.se_shannon(logp, wrong_labels)] * 2
    correct = np.array([1, 1, 0, 0])
    assert m.auroc_uncertainty(pe, correct) == 0.5
    assert m.auroc_uncertainty(se, correct) == 1.0


# ---------------------------------------------------------------- 표본 수 성질
def test_discrete_se_is_invariant_to_label_names_and_sample_order():
    a = [0, 0, 1, 2, 2, 2]
    b = [7, 7, 7, 3, 9, 9][::-1]                                         # 이름과 순서가 달라도 같은 군집 크기 (3,2,1)
    assert m.se_discrete(a) == pytest.approx(m.se_discrete(b), abs=TOL)


def test_duplicates_inflate_cluster_mass_in_code_style_sum():
    """공식 코드는 표본 중복을 중복대로 logsumexp한다. 같은 문장이 2번이면 질량이 2배."""
    lp = np.log([0.2, 0.2, 0.3])
    lm = m.cluster_log_mass(lp, [0, 0, 1])
    assert np.exp(lm) == pytest.approx([0.4, 0.3], abs=TOL)


def test_hanley_mcneil_known_value():
    # 8000 문항, 정확도 0.506인 TriviaQA(오답 3,952, 정답 4,048)에서 AUROC 0.828
    se = m.hanley_mcneil_se(0.828, 3952, 4048)
    assert se == pytest.approx(0.00464, abs=5e-5)
