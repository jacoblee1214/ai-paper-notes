"""minimal_impl.py의 결정적 성질 시험. 난수 표집 없음(고정 시드 초기화 한 번, 고정 입력)."""
from fractions import Fraction as F

import pytest
import torch

import minimal_impl as m
import recompute as rc

TOL = 1e-12


# ---- 고정 환경 ---------------------------------------------------------------
@pytest.fixture(scope="module")
def pp():
    net = m.ResidualNet(seed=0)
    g = torch.Generator().manual_seed(123)
    xa = torch.randn(net.d, generator=g, dtype=m.DT)
    xap = torch.randn(net.d, generator=g, dtype=m.DT)
    return m.PatchPair(net, xa, xap)


# ---- 1. 명제 3.1: 네 값의 대수 -----------------------------------------------
FIXED_FOUR = (F(7), F(3), F(-2), F(1))  # y11, y10, y01, y00 (정확 분수)


def test_nie_equals_pie_plus_int_exact():
    f = m.four_way(*FIXED_FOUR)
    assert f["nie"] == f["pie"] + f["int"]
    assert f["int"] == 7 - 3 - (-2) + 1 == 7


def test_total_effect_three_way_exact():
    f = m.four_way(*FIXED_FOUR)
    assert f["te"] == f["pie"] + f["pde"] + f["int"] == 6


def test_int_is_symmetric_under_swapping_clean_and_corrupt():
    f, g = m.four_way(*FIXED_FOUR), m.swapped_direction(*FIXED_FOUR)
    assert g["int"] == f["int"]  # 식 (1)은 a와 a'에 대해 대칭
    assert g["nie"] == -f["pie"]  # 역할을 바꾼 noising 효과 = -(원래 denoising 효과)
    assert g["pie"] == -f["nie"]


def test_int_zero_if_mediator_or_bypass_unchanged():
    # 조건 (i): 매개(또는 우회)가 바뀌지 않으면 두 꼭짓점이 겹쳐 INT = 0
    y = {(1, 1): F(5), (1, 0): F(5), (0, 1): F(2), (0, 0): F(2)}  # 매개 좌표(첫째)가 달라도 결과가 같다
    assert m.four_way(y[(1, 1)], y[(1, 0)], y[(0, 1)], y[(0, 0)])["int"] == 0


def test_net_four_outcomes_are_psi_at_corners(pp):
    # 증명의 핵심: 네 결과는 Ψ를 z' + {0, dM, dB, dM+dB}에서 평가한 값이다
    for i in pp.heads():
        y11, y10, y01, y00 = pp.single(i)
        zp, dM, dB, psi = pp.mediator_bypass(i)
        for got, want in ((psi(zp + dM + dB), y11), (psi(zp + dM), y10), (psi(zp + dB), y01), (psi(zp), y00)):
            assert abs(float(got - want)) < 1e-12


def test_net_proposition_31_identities(pp):
    for i in pp.heads():
        f = m.four_way(*pp.single(i))
        assert abs(float(f["nie"] - f["pie"] - f["int"])) < TOL
        assert abs(float(f["te"] - f["pie"] - f["pde"] - f["int"])) < TOL
        assert abs(float(f["te"]) - float(pp.ya - pp.yap)) < TOL


# ---- 2. 게이트: 논문의 두 가지 실패 양상 -----------------------------------------
def test_and_gate_exact_values():
    Y, per = m.effects_table(m.and_gate())
    assert [Y[s] for s in m.subsets((0, 1))] == [1, 0, 0, 0]
    for i in (0, 1):
        assert (per[i]["nie"], per[i]["pie"], per[i]["int"], per[i]["pde"]) == (1, 0, 1, 0)
    assert m.xint(Y, {0, 1}) == -1


def test_or_gate_exact_values():
    Y, per = m.effects_table(m.or_gate())
    for i in (0, 1):
        assert (per[i]["nie"], per[i]["pie"], per[i]["int"], per[i]["pde"]) == (0, 1, -1, 1)
    assert m.xint(Y, {0, 1}) == 1


def test_denoising_pie_misses_conditionally_important_component():
    # 두 성분이 모두 필요한데(AND) PIE는 둘 다 0이다: Duplicate/Previous Token head가 PIE에서 사라지는 양상
    _, per = m.effects_table(m.and_gate())
    assert all(per[i]["pie"] == 0 and per[i]["nie"] == 1 for i in (0, 1))
    assert max(m.rank_desc({i: per[i]["pie"] for i in (0, 1)}).values()) == 2  # 동률, 구분 불가


def test_noising_nie_misses_backup_component():
    # 하나만 있어도 되는데(OR) NIE는 둘 다 0이다: Backup Name Mover가 NIE에서 사라지는 양상
    _, per = m.effects_table(m.or_gate())
    assert all(per[i]["nie"] == 0 and per[i]["pie"] == 1 for i in (0, 1))


def test_group_effect_cannot_tell_and_from_or_without_xint():
    # 단위를 묶어도(성분 둘을 한 번에 패치) AND와 OR의 묶음 효과는 둘 다 1이다. 구분은 xINT의 부호가 한다.
    ya, yo = m.and_gate().table(), m.or_gate().table()
    full = frozenset((0, 1))
    assert m.noising_effect(ya, full) == m.noising_effect(yo, full) == 1
    assert m.xint(ya, full) == -1 and m.xint(yo, full) == 1


def test_neither_estimand_is_additive_credit():
    # AND: 성분별 NIE 합 2 > TE 1, OR: PIE 합 2 > TE 1. 식 (2)가 어긋남(xINT)을 정확히 메운다
    Ya, per_a = m.effects_table(m.and_gate())
    assert sum(per_a[i]["nie"] for i in (0, 1)) == 2 and per_a[0]["te"] == 1
    Yo, per_o = m.effects_table(m.or_gate())
    assert sum(per_o[i]["pie"] for i in (0, 1)) == 2 and per_o[0]["te"] == 1
    assert sum(per_a[i]["nie"] for i in (0, 1)) + m.xint(Ya, {0, 1}) == 1


def test_conditional_nie_shifts_by_xint():
    # 부분 NIE: A를 지운 뒤 B의 효과 = NIE(B) + xINT(A,B)
    for g in (m.and_gate(), m.or_gate(), m.knockout_gate()):
        Y = g.table()
        e = frozenset()
        nie_b = Y[e] - Y[frozenset({1})]
        cond = Y[frozenset({0})] - Y[frozenset({0, 1})]
        assert cond == nie_b + m.xint(Y, {0, 1})


def test_and3_higher_order_terms_exact():
    Y = m.and3_gate().table()
    assert {m.xint(Y, T) for T in m.subsets(range(3)) if len(T) == 2} == {-1}
    assert m.xint(Y, {0, 1, 2}) == 1
    assert m.theorem41_residual(Y, {0, 1, 2}) == 0
    assert sum(Y[frozenset()] - Y[frozenset({i})] for i in range(3)) == 3  # NIE 합 3 대 TE 1


def test_knockout_all_less_than_circuit_alone():
    # 논문 §4: 전부 지운 효과가 회로만 지운 효과보다 작다
    Y = m.knockout_gate().table()
    drop = lambda S: Y[frozenset()] - Y[frozenset(S)]  # noqa: E731
    assert (drop({0}), drop({1}), drop({0, 1})) == (5, 1, 4)
    assert drop({0, 1}) < drop({0})
    assert m.xint(Y, {0, 1}) == -2
    # B는 A가 있으면 돕고(+1) 없으면 방해한다(-1)
    assert drop({1}) == 1 and (Y[frozenset({0})] - Y[frozenset({0, 1})]) == -1


# ---- 3. 정리 4.1: 임의의 집합 함수에 대한 뫼비우스 항등식 -------------------------
FIXED_Y3 = {  # 고정 배열 (정수), 성분 0,1,2
    frozenset(): F(10), frozenset({0}): F(4), frozenset({1}): F(7), frozenset({2}): F(9),
    frozenset({0, 1}): F(1), frozenset({0, 2}): F(6), frozenset({1, 2}): F(8), frozenset({0, 1, 2}): F(-3),
}


def test_theorem41_fixed_array_every_subset_exact():
    for C in m.subsets(range(3)):
        assert m.theorem41_residual(FIXED_Y3, C) == 0


def test_xint_pair_matches_formula_and_triple_by_hand():
    Y = FIXED_Y3
    assert m.xint(Y, {0, 1}) == Y[frozenset({0})] + Y[frozenset({1})] - Y[frozenset({0, 1})] - Y[frozenset()]
    # |T| = 3: -(Y(012) - Y(01) - Y(02) - Y(12) + Y(0) + Y(1) + Y(2) - Y(empty))
    want = -(Y[frozenset({0, 1, 2})] - Y[frozenset({0, 1})] - Y[frozenset({0, 2})] - Y[frozenset({1, 2})]
             + Y[frozenset({0})] + Y[frozenset({1})] + Y[frozenset({2})] - Y[frozenset()])
    assert m.xint(Y, {0, 1, 2}) == want


def test_dividends_sum_to_total_change():
    d = m.dividends(FIXED_Y3, range(3))
    assert d[frozenset()] == FIXED_Y3[frozenset()]  # 정의상 d(empty) = Y(empty)
    for S in m.subsets(range(3)):
        assert sum(v for T, v in d.items() if T <= S) == FIXED_Y3[S]  # 뫼비우스 반전


def test_xint_vanishes_iff_additive():
    add = {S: F(10) - sum(F(c) for c in S) for S in m.subsets(range(4))}  # 성분별 효과의 합
    assert all(m.xint(add, T) == 0 for T in m.subsets(range(4)) if len(T) >= 2)
    bumped = dict(add)
    bumped[frozenset({1, 3})] += 1
    assert m.xint(bumped, {1, 3}) == -1


def test_theorem41_on_residual_net_all_64_subsets(pp):
    Y = pp.noising_table()
    assert len(Y) == 64
    for C in m.subsets(pp.heads()):
        assert abs(float(m.theorem41_residual(Y, C))) < 1e-11


def test_equation3_on_residual_net(pp):
    # 식 (3): Y(empty)-Y(C) = sum PIE + sum INT + sum xINT (성분별 PIE, INT는 재계산 방식의 네 번 순전파에서)
    Y = pp.noising_table()
    per = {i: m.four_way(*pp.single(i)) for i in pp.heads()}
    for C in m.subsets(pp.heads()):
        lhs = m.noising_effect(Y, C)
        rhs = (sum(per[i]["pie"] + per[i]["int"] for i in C)
               + sum(m.xint(Y, T) for T in m.subsets(C) if len(T) >= 2))
        assert abs(float(lhs - rhs)) < 1e-11


def test_cross_interaction_count():
    assert m.n_xint_terms(2) == 1 and m.n_xint_terms(3) == 4 and m.n_xint_terms(6) == 57
    assert m.n_xint_terms(26) == 2**26 - 27 == 67108837
    assert m.n_xint_terms(144) > 10**43


# ---- 4. 이 논문 밖의 유도 확인: 고정(clamped) 모형에서 INT = -sum xINT ---------------
def test_clamped_int_equals_minus_cross_terms_on_gates():
    for g in (m.and_gate(), m.or_gate(), m.and3_gate(), m.knockout_gate()):
        Y = g.table()
        for i in g.comps:
            assert m.four_way(*g.single(i))["int"] == m.int_from_cross(Y, g.comps, i)


def test_clamped_total_effect_identity(pp):
    # TE = sum PIE - sum_T (|T|-1) xINT(T) (임베딩 포함 전 성분, 고정 모형)
    cl = pp.clamped()
    Y = cl.table()
    per = {i: m.four_way(*cl.single(i)) for i in cl.comps}
    te = Y[frozenset()] - Y[frozenset(cl.comps)]
    rhs = sum(per[i]["pie"] for i in cl.comps) - sum((len(T) - 1) * m.xint(Y, T) for T in m.subsets(cl.comps) if len(T) >= 2)
    assert abs(float(te - rhs)) < 1e-11
    for i in cl.comps:
        assert abs(float(per[i]["int"] - m.int_from_cross(Y, cl.comps, i))) < 1e-11


def test_recompute_semantics_breaks_the_clamped_relation(pp):
    # 하류 성분을 다시 계산하는 활성 패칭에서는 같은 관계가 성립하지 않는다(뒤 층 성분이 새 입력에 적응)
    Y = pp.noising_table()
    gaps = [abs(float(m.four_way(*pp.single(i))["int"] - m.int_from_cross(Y, pp.heads(), i))) for i in pp.heads()]
    assert max(gaps) > 1e-3


# ---- 5. 명제 3.2: 곡률 ------------------------------------------------------
def test_int_by_hessian_matches_corner_difference(pp):
    for i in pp.heads():
        zp, dM, dB, psi = pp.mediator_bypass(i)
        corner = m.int_by_corners(psi, zp, dM, dB)
        hess, _ = m.int_by_hessian(psi, zp, dM, dB, n=16)
        assert abs(float(corner - hess)) < 1e-7


def test_curvature_bound_holds(pp):
    for i in pp.heads():
        zp, dM, dB, psi = pp.mediator_bypass(i)
        hess, hmax = m.int_by_hessian(psi, zp, dM, dB, n=10)
        assert abs(float(hess)) <= float(dM.norm() * dB.norm()) * hmax + 1e-12


def test_embedding_has_no_bypass_so_int_is_zero(pp):
    zp, dM, dB, psi = pp.mediator_bypass(0)
    assert float(dB.norm()) == 0.0
    f = m.four_way(*pp.single(0))
    assert abs(float(f["int"])) < TOL and abs(float(f["nie"] - f["pie"])) < TOL


def test_int_zero_when_model_is_affine():
    net = m.ResidualNet(seed=0, linear=True)
    g = torch.Generator().manual_seed(5)
    p = m.PatchPair(net, torch.randn(net.d, generator=g, dtype=m.DT), torch.randn(net.d, generator=g, dtype=m.DT))
    for i in p.heads():
        assert abs(float(m.four_way(*p.single(i))["int"])) < 1e-12


def test_cross_interaction_survives_in_affine_net_through_path_overlap():
    # 논문 §4는 xINT를 "공유 비선형을 거쳐 합쳐지는" 효과로 설명하지만, 완전 아핀 모형에서도 서로 다른 층의
    # 두 헤드는 xINT != 0이다. 아래 층 헤드 i의 효과 중 위 층 헤드 j를 거치는 경로가 j를 함께 덮어쓰면 끊기기 때문이다.
    # 같은 층 두 헤드(병렬)는 0이다. 닫힌 식: xINT(i, j) = v^T R (h_j(z with i patched) - h_j(z)).
    net = m.ResidualNet(seed=0, linear=True)
    g = torch.Generator().manual_seed(5)
    p = m.PatchPair(net, torch.randn(net.d, generator=g, dtype=m.DT), torch.randn(net.d, generator=g, dtype=m.DT))
    Y = p.noising_table()
    low, high = [1, 2, 3], [4, 5, 6]
    for i in low:
        for j in high:
            z1 = p.streams_a[1]
            z1_i = z1 - p.outs_a[i] + p.outs_ap[i]
            want = net.v @ net.R @ (net.head(j, z1_i) - net.head(j, z1))
            assert abs(float(m.xint(Y, {i, j}) - want)) < 1e-11
    assert any(abs(float(m.xint(Y, {i, j}))) > 1e-3 for i in low for j in high)
    for group in (low, high):
        for i in group:
            for j in group:
                if i < j:
                    assert abs(float(m.xint(Y, {i, j}))) < 1e-11


def test_int_zero_when_psi_is_additively_separable():
    # 직교 부분공간(Tracr식)에서 읽기 함수가 좌표별 합이면 비선형이어도 INT = 0
    sep = m._gate(lambda z: z[0] ** 2 + torch.tanh(torch.tensor(float(z[1]), dtype=m.DT)), 2, as_fraction=False)
    for i in (0, 1):
        assert abs(float(m.four_way(*sep.single(i))["int"])) < 1e-15
    # 좌표를 곱하는 순간 INT != 0
    prod = m._gate(lambda z: z[0] * z[1], 2, as_fraction=False)
    assert prod.single(0)[0] - prod.single(0)[2] == 1.0 and m.four_way(*prod.single(0))["int"] == 1.0


def test_int_grows_with_distance_then_vanishes_at_zero(pp):
    zp, dM, dB, psi = pp.mediator_bypass(pp.heads()[-1])
    assert float(m.int_interpolated(psi, zp, dM, dB, 0.0)) == 0.0
    # 작은 거리에서 INT(s)/s가 수렴(1차 의존): s = 1e-2와 1e-3의 몫이 1% 이내
    r2 = float(m.int_interpolated(psi, zp, dM, dB, 1e-2)) / 1e-2
    r3 = float(m.int_interpolated(psi, zp, dM, dB, 1e-3)) / 1e-3
    assert abs(r2 - r3) < 0.01 * abs(r3)
    # 극한은 s = 0에서 t 방향으로 평균한 혼합 도함수
    xs, ws = m.np.polynomial.legendre.leggauss(16)
    xs, ws = (xs + 1) / 2, ws / 2
    lim = 0.0
    for t, w in zip(xs, ws):
        H = torch.autograd.functional.hessian(psi, (zp + float(t) * dB).detach())
        lim += float(w) * float(dM @ H @ dB)
    assert abs(lim - r3) < 1e-2 * abs(lim)


def test_quadratic_psi_gives_exactly_linear_int_in_distance():
    A = torch.tensor([[1.0, 2.0, 0.5], [2.0, -1.0, 0.0], [0.5, 0.0, 3.0]], dtype=m.DT)
    psi = lambda z: 0.5 * z @ A @ z  # noqa: E731
    zp = torch.tensor([0.3, -0.2, 0.1], dtype=m.DT)
    dM = torch.tensor([1.0, 0.0, 0.5], dtype=m.DT)
    dB = torch.tensor([0.2, 1.0, -1.0], dtype=m.DT)
    exact = float(dM @ A @ dB)
    for s in (0.25, 0.5, 1.0, 2.0):
        assert abs(float(m.int_interpolated(psi, zp, dM, dB, s)) - s * exact) < 1e-12


def test_int_shrinks_as_the_network_becomes_affine():
    g = torch.Generator().manual_seed(123)
    xa = torch.randn(6, generator=g, dtype=m.DT)
    xap = torch.randn(6, generator=g, dtype=m.DT)
    peaks = []
    for gain in (0.05, 0.1, 0.2, 0.4, 0.8):
        p = m.PatchPair(m.ResidualNet(seed=0, gain=gain), xa, xap)
        peaks.append(max(abs(float(m.four_way(*p.single(i))["int"])) for i in p.heads()))
    assert all(a < b for a, b in zip(peaks, peaks[1:]))
    assert peaks[0] < 1e-4


def test_corner_identity_holds_without_smoothness():
    # ReLU 읽기 함수는 C^2가 아니어도 식 (1)의 네 꼭짓점 항등식은 정확하다
    relu = lambda z: torch.relu(z[0] + z[1] - 1.0)  # noqa: E731
    zp = torch.zeros(2, dtype=m.DT)
    dM, dB = torch.tensor([1.0, 0.0], dtype=m.DT), torch.tensor([0.0, 1.0], dtype=m.DT)
    y11, y10, y01, y00 = relu(zp + dM + dB), relu(zp + dM), relu(zp + dB), relu(zp)
    f = m.four_way(y11, y10, y01, y00)
    assert float(f["int"]) == 1.0 and float(f["nie"] - f["pie"] - f["int"]) == 0.0


# ---- 6. 논문 인쇄 수치와의 정합 ---------------------------------------------------
def test_table1_nie_equals_pie_plus_int_within_rounding():
    t = rc.table1_checks()
    assert t["all_within_rounding"] and t["max_abs_resid"] <= 0.0015


def test_table1_rank_claims_of_section_52():
    c = rc.table1_claims()
    assert c["four_name_mover_like_backups_pie_ranks"] == [4, 5, 6, 12]
    assert min(c["four_name_mover_like_backups_nie_ranks"]) == 15 and max(c["four_name_mover_like_backups_nie_ranks"]) == 128
    assert c["context_nine_nie_ranks"][0] == 2 and c["context_nine_nie_ranks"][-1] == 26
    assert c["context_nine_nie_in_top_half_of_26"] == 5
    assert c["context_nine_pie_in_top26"] == 1
    assert c["sinh_pie_range"] == [-0.021, 0.254]
    assert not any(c["int_sign_by_group"]["NMH"])
    assert all(c["int_sign_by_group"][g] for g in ("S-Inh", "DTH", "Induction", "PTH", "NNMH"))


def test_backup_rank_fall_of_l9h0_is_a_tenth_of_a_logit():
    # NIE 순위 128은 PIE와 0.1 logit 차이이고, 이는 NIE의 95% CI 반폭(0.008)의 10배 이상이지만 순위 폭락은 0 근처 밀집 탓이다
    assert rc.table1_claims()["l9h0_pie_nie_gap_logit"] == 0.1


def test_table2_text_values():
    n = rc.table2_checks()["nie_after_nmh_ablated"]
    assert n["L10H2"] == pytest.approx(0.31, abs=0.005) and n["L11H2"] == pytest.approx(0.24, abs=0.005)


def test_table3_signs_and_halving_claim():
    t = rc.table3_checks()
    assert t["36_dth_ind_pth_pairs_all_negative"] and t["8_nnmh_pairs_all_positive"]
    assert t["l10h7_nie_without_l8h6"] == pytest.approx(-0.62, abs=0.005)
    assert t["l11h10_nie_without_l8h6"] == pytest.approx(-0.41, abs=0.005)


def test_section4_knockout_arithmetic_and_table4():
    k = rc.knockout_checks()
    assert abs(k["xINT_from_eq2"] - k["paper_xINT"]) <= 0.011  # 3.68, 4.75, 1.44를 각각 반올림한 값의 합
    assert rc.table4_checks()["xINT_1x2_from_eq2"] == rc.table4_checks()["paper_1x2"]
