"""minimal_impl.py 시험. 학습 없음, CPU, 작은 크기는 입력 전부 열거, 시드 고정(선형 attention 항등식만 무작위).

실행: PYTHONDONTWRITEBYTECODE=1 python3 -m pytest analysis/test_minimal_impl.py -q -p no:cacheprovider
"""
import math
import os
import sys
from fractions import Fraction

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimal_impl import (  # noqa: E402
    FuncCompTask, HandWeightedTransformer, Thm11Constants, condition_12_lhs, counting_threshold_n,
    covered_by_theorem_1_1, depth_needed_by_construction, eva_min_bits, eva_min_states, eva_readout_exact,
    eva_state_report, eva_tables, evaluate_exhaustive, final_margin, final_margin_closed, induction_excess,
    induction_gap, linear_attention_parallel, linear_attention_recurrent, linear_state_bits,
    paper_intermediate_bound, parse_hybrid, phi_binary, phi_onehot, sparse_bits_lower_bound,
    twosum_linear_bits, twosum_prefix_classes,
)

# 입력을 전부 열거할 수 있는 작은 설정 (m, [n_1..n_{L-1}]) -> 입력 수
SMALL = [(2, [2]), (3, [1]), (1, [3]), (2, [1, 1]), (2, [1, 2])]


# ---------------------------------------------------------------- 1. 과제 정의
def test_sizes_and_token_count():
    t = FuncCompTask(2, [2, 1])
    assert t.L == 3 and t.N == [2, 4, 4]
    assert t.table_sizes == [2, 4, 4]
    assert t.n_tokens == 2 + 2 + 4 + 4  # 보조정리 B.1의 n = 2 + N_0 + ... + N_{L-1}
    assert t.n_inputs == 2 * 2 * (2 ** 2) * (4 ** 4) * (4 ** 4)  # z0, w, z1, z2, z3


def test_hand_computed_instance():
    # L = 2, m = 2, n_1 = 2: N_0 = 2, N_1 = 4. z_0 = 1, z_1 = (1, 0), w_1 = 1, z_2 = (3, 2, 1, 0).
    t = FuncCompTask(2, [2])
    # i_1 = z_1[1] = 0, 색인 = w_1 * N_0 + i_1 = 2, i_2 = z_2[2] = 1
    assert t.solve([1], 1, [(1, 0), (3, 2, 1, 0)]) == 1
    # w_1 = 0이면 색인 = 0 + 0 = 0, z_2[0] = 3
    assert t.solve([0], 1, [(1, 0), (3, 2, 1, 0)]) == 3


@pytest.mark.parametrize("m,ns", SMALL)
def test_decode_inputs_is_bijection(m, ns):
    t = FuncCompTask(m, ns)
    idx = np.arange(t.n_inputs)
    w, z0, zs = t.decode_inputs(idx)
    rows = np.concatenate([z0[:, None], w] + zs, axis=1)
    assert np.unique(rows, axis=0).shape[0] == t.n_inputs  # 서로 다른 입력이 정확히 n_inputs개
    assert z0.max() == m - 1
    for l, tab in enumerate(zs, start=1):
        assert tab.min() == 0 and tab.max() == t.N[l - 1] - 1


@pytest.mark.parametrize("m,ns", SMALL)
def test_solve_batch_matches_scalar(m, ns):
    t = FuncCompTask(m, ns)
    w, z0, zs = t.decode_inputs(np.arange(t.n_inputs))
    gold = t.solve_batch(w, z0, zs)
    for b in range(0, t.n_inputs, max(1, t.n_inputs // 500)):
        assert gold[b] == t.solve(list(w[b]), int(z0[b]), [tuple(z[b]) for z in zs])


def test_w_code_roundtrip():
    t = FuncCompTask(2, [2, 3, 2])
    for code in range(t.nw):
        assert t.w_code(t.w_digits(code)) == code


def test_task_depends_on_every_table():
    """각 표 z_l이 정말 답에 영향을 주는지: z_l의 항목 하나를 바꿔 답이 바뀌는 입력이 있다."""
    t = FuncCompTask(2, [2, 1])
    w, z0, zs = t.decode_inputs(np.arange(0, t.n_inputs, 997))
    gold = t.solve_batch(w, z0, zs)
    for l in range(t.L):
        changed = [z.copy() for z in zs]
        changed[l] = (changed[l] + 1) % t.N[l]
        assert (t.solve_batch(w, z0, changed) != gold).any()


# ---------------------------------------------------------------- 2. (L+1)층 손으로 짠 구성
@pytest.mark.parametrize("m,ns", SMALL)
def test_construction_correct_on_all_inputs(m, ns):
    t = FuncCompTask(m, ns)
    total, correct, dev = evaluate_exhaustive(t, HandWeightedTransformer(t))
    assert total == t.n_inputs and correct == total
    assert dev < 1e-12  # 읽은 값이 원-핫에서 벗어난 최대 크기


def test_construction_layer_count_is_L_plus_1():
    for m, ns in SMALL:
        t = FuncCompTask(m, ns)
        assert HandWeightedTransformer(t).n_layers == t.L + 1 == depth_needed_by_construction(t.L)
        assert HandWeightedTransformer(t, ablate_copy=True).n_layers == t.L


@pytest.mark.parametrize("m,ns", [(2, [2]), (2, [1, 2])])
def test_each_layer_reads_the_partial_composition(m, ns):
    """층 1은 i_0 = z_0, 층 l+1은 i_l을 읽는다(조회 L번 + 복사 1번)."""
    t = FuncCompTask(m, ns)
    w, z0, zs = t.decode_inputs(np.arange(t.n_inputs))
    _, _, reads = HandWeightedTransformer(t).forward(w, z0, zs, trace=True)
    assert reads.shape == (t.n_inputs, t.L + 1)
    assert (reads == t.partials_batch(w, z0, zs)).all()


def test_attention_is_causal_and_concentrated():
    t = FuncCompTask(2, [2])
    model = HandWeightedTransformer(t)
    w, z0, zs = t.decode_inputs(np.arange(0, t.n_inputs, 41))
    x = model.embed(w, z0, zs)
    _, a = model.attention(x)
    assert torch.triu(a, diagonal=1).abs().max().item() == 0.0  # 인과 마스크
    last = a[:, -1]  # 마지막 위치가 z_0 토큰(뒤에서 둘째)에 모은 질량
    T = t.n_tokens
    assert last[:, T - 2].min().item() >= 1 - T * math.exp(-model.beta)


def test_keys_are_unique_per_role_and_position():
    t = FuncCompTask(2, [2, 1])
    model = HandWeightedTransformer(t)
    w, z0, zs = t.decode_inputs(np.array([0]))
    x = model.embed(w, z0, zs)[0]
    key = x[:, : model.R + model.P]
    assert len({tuple(r.tolist()) for r in key}) == t.n_tokens  # 조회는 키가 하나일 때만 정확하다


def test_control_dropping_copy_layer_fails():
    """통제: z_0를 가져오는 층을 빼면(층 수 L) 이 구성은 틀린다. 하한 증명이 아니라 구성이 L+1층을 쓴다는 확인."""
    t = FuncCompTask(2, [2])
    total, correct, _ = evaluate_exhaustive(t, HandWeightedTransformer(t, ablate_copy=True))
    assert 0 < correct < total


def test_control_low_temperature_fails():
    """통제: 역온도가 낮으면 attention이 번져 틀린다(시험이 오류를 잡는다는 확인)."""
    t = FuncCompTask(2, [2])
    total, correct, dev = evaluate_exhaustive(t, HandWeightedTransformer(t, beta=0.5))
    assert correct < total and dev > 0.1


def test_precision_requirement_grows_with_length():
    """읽기 오차 상한 (T-1) e^{-beta}: beta = log2(n)^2 꼴이면 n^{-log n}에 해당(부록 C의 정밀도 논거)."""
    for n in (8, 64, 1024):
        beta = math.log2(n) ** 2
        assert (n - 1) * math.exp(-beta) < 1e-3


# ---------------------------------------------------------------- 3. 선형 attention = RNN
@pytest.mark.parametrize("d,T,seed", [(4, 16, 0), (8, 33, 1), (16, 64, 2)])
def test_linear_attention_parallel_equals_recurrent(d, T, seed):
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(T, d, generator=g, dtype=torch.float64) for _ in range(3))
    y1 = linear_attention_parallel(q, k, v)
    y2, state_size = linear_attention_recurrent(q, k, v)
    assert torch.allclose(y1, y2, atol=1e-12, rtol=1e-12)
    assert state_size == d * d + d  # 보조정리 2.2: 은닉 차원 d^2 + d


def test_linear_state_does_not_grow_with_length():
    d = 8
    g = torch.Generator().manual_seed(3)
    sizes = set()
    for T in (4, 32, 128):
        q, k, v = (torch.randn(T, d, generator=g, dtype=torch.float64) for _ in range(3))
        sizes.add(linear_attention_recurrent(q, k, v)[1])
    assert sizes == {d * d + d}


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_eva_onehot_features_exact(n):
    """d_k = n이면 선형 attention 상태가 함수 표 전체를 담아 모든 (표, 질의)에서 정확하다."""
    assert eva_readout_exact(n, phi_onehot(n))
    rep = eva_state_report(n, phi_onehot(n))
    assert rep["distinct_states"] == n ** n and rep["certificate"] is None


@pytest.mark.parametrize("n", [3, 4, 5])
def test_eva_small_state_collides_with_certificate(n):
    """d_k = ceil(log2 n)이면 서로 다른 표가 같은 상태를 가지고, 같은 상태에서 답이 다른 질의가 있다."""
    rep = eva_state_report(n, phi_binary(n))
    assert rep["distinct_states"] < n ** n
    f, g, x = rep["certificate"]
    assert f != g and f[x] != g[x]
    from minimal_impl import eva_linear_state
    assert eva_linear_state(f, phi_binary(n), n) == eva_linear_state(g, phi_binary(n), n)


# ---------------------------------------------------------------- 4. 정보량 산술
@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_eva_state_classes_equal_n_to_the_n(n):
    assert eva_min_states(n) == n ** n == len(eva_tables(n))
    assert math.isclose(eva_min_bits(n), math.log2(n ** n))


def test_eva_bits_example():
    assert eva_min_bits(4) == 8.0  # 4^4 = 2^8


def test_linear_state_bits_formula():
    assert linear_state_bits(1, 2, 3) == 1 * 2 * 3 * 3
    assert linear_state_bits(32, 128, 16) == 8_454_144


def test_counting_threshold_is_first_n_exceeding_bits():
    for bits in (10, 1000, 8_454_144, 4_227_072):
        n = counting_threshold_n(bits)
        assert n * math.log2(n) > bits >= (n - 1) * math.log2(n - 1)
    assert counting_threshold_n(linear_state_bits(32, 128, 16)) == 450_166
    assert counting_threshold_n(linear_state_bits(16, 128, 16)) == 236_770


def test_counting_threshold_scales_with_layers():
    """층이 L개면 좌변이 L배(정리 A.3). 손익분기 n은 L에 거의(약간 덜) 비례해 늘어난다."""
    b = linear_state_bits(16, 128, 16)
    n1, n8 = counting_threshold_n(b), counting_threshold_n(8 * b)
    assert 6 < n8 / n1 < 8  # n log n 꼴이라 8배보다 조금 덜 늘어난다(6.9배)


@pytest.mark.parametrize("M,B", [(4, 2), (5, 3), (6, 3), (7, 2)])
def test_twosum_prefix_classes_are_sets(M, B):
    assert twosum_prefix_classes(M, B) == sum(math.comb(M, j) for j in range(1, B + 1))


@pytest.mark.parametrize("n,B", [(64, 4), (1024, 8), (4096, 16), (100, 1)])
def test_sparse_bound_at_least_B_log_n_over_B(n, B):
    assert sparse_bits_lower_bound(n, B) >= B * math.log2(n / B) - 1e-9


@pytest.mark.parametrize("n", [64, 256, 1024])
def test_twosum_linear_bound_needs_M_equal_n_squared(n):
    """정리 A.9의 증명은 M = n^2으로 n log n 비트를 얻는다. 정의 2.6의 M = O(n)이면 상수배 n 비트뿐이다."""
    assert twosum_linear_bits(n * n, n) > n * math.log2(n)
    assert twosum_linear_bits(2 * n, n) < 2 * n
    assert twosum_linear_bits(4 * n, n) < 4 * n


def test_sparse_vs_full_attention_gap_grows_with_B():
    n = 1 << 16
    gaps = [sparse_bits_lower_bound(n, B) for B in (1, 8, 64)]
    assert gaps[0] < gaps[1] < gaps[2]
    assert gaps[2] > 8 * gaps[1] * 0.7  # B에 거의 비례(정리 1.2의 Omega(B log n))


# ---------------------------------------------------------------- 5. 정리 1.1 증명의 상수
@pytest.mark.parametrize("L", [2, 3, 4])
@pytest.mark.parametrize("q", [2, 3, 16, 1000])
def test_lemma_B1_input_length_bound(L, q):
    c = Thm11Constants(L, q)
    assert c.input_length() <= c.length_bound()
    assert c.sqrtK ** 2 == c.K


def test_theorem_exponent_identity():
    for L in range(2, 9):
        assert 4 * 16 ** L == 2 ** (4 * L + 2)  # n^{2^{-4L-2}} = (n)^{1/(4 16^L)}


def test_length_bound_holds_for_larger_L_in_log_scale():
    for L in range(2, 13):
        for q in (2, 2 ** 16):
            assert Thm11Constants(L, q).log2_length() <= 4 * 16 ** L * math.log2(q)


def test_pad_threshold_equivalence():
    """Hdp <= n^{2^{-4L-2}} 는 n >= (Hdp)^{2^{4L+2}} 와 같다. 정수 경계에서 확인한다."""
    L, q = 2, 5
    n_min = q ** (2 ** (4 * L + 2))
    assert q ** (2 ** (4 * L + 2)) <= n_min
    assert not q ** (2 ** (4 * L + 2)) <= n_min - 1


@pytest.mark.parametrize("L", [2, 3, 4])
def test_condition_12_holds_on_grid(L):
    for H in (1, 2, 8, 32):
        for d in (1, 2, 16, 128, 1024):
            for p in (1, 16):
                if H * d * p < 2:
                    continue
                c = Thm11Constants(L, H * d * p)
                for u in range(1, L):
                    assert condition_12_lhs(H, d, p, L, u) <= c.sqrtK


def test_lemma_B3_written_intermediate_step_drops_a_factor_of_d():
    """보조정리 B.3의 중간 식 2 H d p L 2^{3L^2}은 d(d+1)을 2d로 줄여 d >= 2... 에서 좌변보다 작아질 수 있다.
    결론(식 12)은 성립한다."""
    L, H, d, p = 2, 1, 16, 1
    lhs = condition_12_lhs(H, d, p, L, L - 1)
    assert lhs > paper_intermediate_bound(H, d, p, L)
    assert lhs <= Thm11Constants(L, H * d * p).sqrtK


@pytest.mark.parametrize("L", [2, 3])
def test_base_case_inequality_15(L):
    for q in (2, 16):
        c = Thm11Constants(L, q)
        H, d, p = 1, 1, q
        n_prod = c.prod_n()
        loss = 8 * q * L * c.x_l(0) * n_prod + H * d * (d + 1) * p * (1 + 2 ** (3 * L * L))
        assert loss <= 4 * c.sqrtK * c.x_l(0) * n_prod


@pytest.mark.parametrize("L,q", [(3, 2), (3, 16), (4, 2), (4, 3)])
def test_induction_step_bookkeeping_has_a_small_gap_at_coefficient_4(L, q):
    """보조정리 B.9의 손실 Delta_l^{2 x_l}을 더하면 식 (10)의 계수 4로는 귀납이 정확히 닫히지 않는다.
    부족분은 8 sqrtK x_l P_{l-1}로 상대적으로 2^-500 이하이고, 계수 5이면 닫힌다(우리 계산)."""
    c = Thm11Constants(L, q)
    for l in range(2, L):
        diff, rel_log2 = induction_excess(c, l)
        assert diff > 0
        assert rel_log2 < -400
        req5, allowed5 = induction_gap(c, l, 5)
        assert req5 <= allowed5


@pytest.mark.parametrize("L,q", [(2, 2), (2, 1000), (3, 2), (3, 16)])
def test_final_counting_margin(L, q):
    c = Thm11Constants(L, q)
    m = final_margin(c)
    assert m > 1  # 복원한 마지막 개수 세기에서 모순이 나는 데 필요한 여유
    assert m == final_margin_closed(c)
    assert m / Fraction(5, 4) > 1  # 계수가 4 대신 5여도 모순


def test_final_counting_margin_would_fail_without_the_n_Lminus1_factor():
    """도달 항목 수에 w_{L-1}의 선택 수 n_{L-1}을 곱하지 않으면 모순이 안 난다. K의 정의가 이 곱을 전제함을 보여 준다."""
    c = Thm11Constants(2, 2)
    m = final_margin(c)
    assert m / c.n_l(1) < 1


# ---------------------------------------------------------------- 하이브리드 꼴과 경계
def test_parse_hybrid():
    assert parse_hybrid("FLLFLL") == (2, [2, 2], 0)
    assert parse_hybrid("LLFLLF") == (2, [2, 0], 2)
    assert parse_hybrid("FFF") == (3, [0, 0, 0], 0)


def test_theorem_covers_only_patterns_starting_with_full_attention():
    L = 4
    ok = covered_by_theorem_1_1("FLLLLLLLFLLLLLLLFLLLLLLL", L)  # full 3 = L-1
    assert ok["literal_def_2_3"] and ok["full_layers_le_L_minus_1"] and ok["each_a_le_2^(3L^2)"]
    lead = covered_by_theorem_1_1("LLFLLLFLLLFLLL", L)  # 첫 층이 선형
    assert not lead["literal_def_2_3"]  # 정의 2.3에 그대로는 들지 않는다(우리 읽기)


def test_theorem_gives_no_bound_when_full_layer_count_reaches_L():
    L = 3
    assert covered_by_theorem_1_1("FLFL", L)["full_layers_le_L_minus_1"]
    assert not covered_by_theorem_1_1("FLFLFL", L)["full_layers_le_L_minus_1"]  # full 3층 >= L: 정리가 말하지 않음


def test_number_of_linear_layers_needed_is_astronomical():
    """2^{3 L^2}: L = 2는 4096, L = 3은 1.3e8, L = 4는 2.8e14. 실제 모델의 층 수(수십~백)와 비교."""
    assert 2 ** (3 * 2 * 2) == 4096
    assert 2 ** (3 * 3 * 3) == 134_217_728
    assert 2 ** (3 * 4 * 4) > 2.8e14
    for layers in (32, 118):
        assert layers < 2 ** (3 * 2 * 2)


# ---------------------------------------------------------------------------
# 하이브리드 config의 이론 열 (05 A2). hybrid_config_table.CONFIGS는 HF config.json에서 읽은 값.
# ---------------------------------------------------------------------------
def test_hybrid_config_table_patterns_and_scope():
    from hybrid_config_table import CONFIGS, results
    for r in results():
        p = CONFIGS[r["model"]]["pattern"]
        assert len(p) == r["n_layers"] and r["full_layers"] + r["linear_layers"] == len(p)
        assert p[-1] == "F"                                   # 다섯 모델 모두 마지막 층이 full
        assert r["leading_linear"] == 3 and not r["literal_def_2_3"]  # 정의 2.3 꼴이 아님: 정리 1.1은 침묵
        assert r["a_first"] == 3 and not r["a_le_1_first"]    # 정리 B.2의 a_1 <= 1도 넘음
        assert r["hops_by_construction"] == r["full_layers"] - 1
        # 선형 층만의 개수 세기 길이: n log2 n > 선형 층 수 x 층당 비트의 가장 작은 n
        n = r["n_star_linear_only"]
        bits = r["linear_layers"] * r["state_bits_per_layer"]
        assert n * math.log2(n) > bits >= (n - 1) * math.log2(n - 1)


def test_hybrid_config_table_matches_downloaded_configs():
    from hybrid_config_table import verify
    assert verify(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")) == []
