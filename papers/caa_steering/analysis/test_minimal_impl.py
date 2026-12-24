"""minimal_impl.py의 결정적 성질 테스트. 학습, 난수 표집, 사전학습 가중치, 데이터셋 문항 없음.

모든 입력은 고정 시드로 한 번 뽑은 작은 텐서와 모형이다. 실행: python -m pytest analysis -q
"""
import itertools
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as M  # noqa: E402

DT = M.DT
LAYERS = [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# 고정 입력
# ---------------------------------------------------------------------------
def _questions(n=12, k=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(M.FIRST_CONTENT, 16, (n, k), generator=g)


def _pairs(n=12, k=6, seed=1, pos_is_a=None):
    """질문마다 (행동에 맞는 글자, 맞지 않는 글자). pos_is_a가 없으면 A/B가 번갈아 나온다."""
    q = _questions(n, k, seed)
    if pos_is_a is None:
        pos_is_a = torch.arange(n) % 2 == 0
    pos_letter = torch.where(pos_is_a, torch.tensor(M.TOK_A), torch.tensor(M.TOK_B))
    neg_letter = torch.where(pos_is_a, torch.tensor(M.TOK_B), torch.tensor(M.TOK_A))
    pt, inst = M.make_prompts(q, pos_letter)
    nt, _ = M.make_prompts(q, neg_letter)
    return q, pt, nt, inst, pos_is_a


@pytest.fixture(scope="module")
def model():
    return M.TinyLM(seed=0)


@pytest.fixture(scope="module")
def data():
    return _pairs()


# ---------------------------------------------------------------------------
# 1. 배수 0이면 출력 그대로 (요구 1)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("layer", LAYERS)
def test_multiplier_zero_is_identity_bitwise(model, data, layer):
    q, pt, nt, inst, _ = data
    v = M.caa_vector(model, pt, nt, layer)
    base = model.forward(pt)
    out = M.steered_logits(model, pt, layer, v, 0.0, inst)
    assert torch.equal(out, base)  # 비트 단위로 같음


@pytest.mark.parametrize("from_pos", [0, 3, 8, 100])
def test_zero_vector_is_identity_any_position(model, data, from_pos):
    _, pt, _, _, _ = data
    out = model.forward(pt, steer={2: (torch.zeros(model.d, dtype=DT), from_pos)})
    assert torch.equal(out, model.forward(pt))


def test_determinism(data):
    q, pt, nt, inst, _ = data
    m1, m2 = M.TinyLM(seed=0), M.TinyLM(seed=0)
    assert torch.equal(M.caa_vector(m1, pt, nt, 2), M.caa_vector(m2, pt, nt, 2))
    assert not torch.equal(M.caa_vector(m1, pt, nt, 2), M.caa_vector(M.TinyLM(seed=1), pt, nt, 2))


# ---------------------------------------------------------------------------
# 2. 벡터가 평균 차이와 정확히 같음 (요구 2)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("layer", LAYERS)
def test_vector_equals_mean_difference(model, data, layer):
    _, pt, nt, _, _ = data
    v = M.caa_vector(model, pt, nt, layer)
    a_pos, a_neg = M.activations_at(model, pt, layer), M.activations_at(model, nt, layer)
    assert torch.allclose(v, a_pos.mean(0) - a_neg.mean(0), atol=1e-13)
    assert torch.allclose(v, M.mean_diff(a_pos, a_neg), atol=0, rtol=0)


@pytest.mark.parametrize("layer", [0, 3])
def test_vector_equals_pairwise_loop_batch_invariance(model, data, layer):
    """배치 없이 쌍 하나씩 순전파해 식 (1)을 줄 그대로 합산한 값과 같다."""
    _, pt, nt, _, _ = data
    acc = torch.zeros(model.d, dtype=DT)
    for i in range(pt.shape[0]):
        a = M.activations_at(model, pt[i:i + 1], layer)[0]
        b = M.activations_at(model, nt[i:i + 1], layer)[0]
        acc += a - b
    acc /= pt.shape[0]
    assert torch.allclose(acc, M.caa_vector(model, pt, nt, layer), atol=1e-12)


def test_vector_on_fixed_small_arrays_hand_value():
    a_pos = torch.tensor([[1.0, 2.0, 3.0], [4.0, 0.0, -2.0]], dtype=DT)
    a_neg = torch.tensor([[0.0, 1.0, 5.0], [2.0, 2.0, -2.0]], dtype=DT)
    # 차이: [1,1,-2], [2,-2,0] -> 평균 [1.5, -0.5, -1.0]
    assert torch.equal(M.mean_diff(a_pos, a_neg), torch.tensor([1.5, -0.5, -1.0], dtype=DT))


def test_vector_invariant_to_pair_order_and_duplication(model, data):
    _, pt, nt, _, _ = data
    v = M.caa_vector(model, pt, nt, 2)
    perm = torch.tensor([5, 11, 0, 3, 7, 1, 9, 2, 10, 4, 8, 6])
    assert torch.allclose(M.caa_vector(model, pt[perm], nt[perm], 2), v, atol=1e-13)
    dup = M.caa_vector(model, torch.cat([pt, pt]), torch.cat([nt, nt]), 2)
    assert torch.allclose(dup, v, atol=1e-13)


def test_norm_equals_mean_projection_on_own_direction(model, data):
    """||v|| = 1/N sum_i <d_i, v/||v||> (항등식)."""
    _, pt, nt, _, _ = data
    d = M.activations_at(model, pt, 2) - M.activations_at(model, nt, 2)
    v = d.mean(0)
    assert math.isclose(float((d @ (v / v.norm())).mean()), float(v.norm()), rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 3. 쌍의 순서를 바꾸면 부호만 바뀜 (요구 3)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("layer", LAYERS)
def test_swapping_pair_roles_negates_vector(model, data, layer):
    _, pt, nt, _, _ = data
    v = M.caa_vector(model, pt, nt, layer)
    w = M.caa_vector(model, nt, pt, layer)
    assert torch.equal(w, -v)


def test_swapped_vector_with_minus_one_equals_original_with_plus_one(model, data):
    q, pt, nt, inst, _ = data
    v = M.caa_vector(model, pt, nt, 2)
    w = M.caa_vector(model, nt, pt, 2)
    ev, _ = M.make_eval_prompts(q)
    out1 = M.steered_logits(model, ev, 2, v, +1.0, inst)
    out2 = M.steered_logits(model, ev, 2, w, -1.0, inst)
    assert torch.equal(out1, out2)


def test_multiplier_scales_vector_equivalently(model, data):
    q, pt, nt, inst, _ = data
    v = M.caa_vector(model, pt, nt, 1)
    ev, _ = M.make_eval_prompts(q)
    a = M.steered_logits(model, ev, 1, v, 2.5, inst)
    b = M.steered_logits(model, ev, 1, 2.5 * v, 1.0, inst)
    assert torch.allclose(a, b, atol=1e-13)


# ---------------------------------------------------------------------------
# 4. 더하기의 위치와 인과성
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("layer", LAYERS)
@pytest.mark.parametrize("from_pos", [0, 4, 7])
def test_addition_exact_on_residual_stream(model, data, layer, from_pos):
    """층 layer 블록 출력: from_pos 이전은 그대로, 이후는 정확히 base + m v, 앞 층은 그대로."""
    _, pt, nt, _, _ = data
    v = M.caa_vector(model, pt, nt, layer)
    m = 1.7
    _, base = model.forward(pt, return_resid=True)
    _, st = model.forward(pt, steer={layer: (m * v, from_pos)}, return_resid=True)
    for l in range(layer):
        assert torch.equal(st[l], base[l])
    assert torch.equal(st[layer][:, :from_pos], base[layer][:, :from_pos])
    assert torch.allclose(st[layer][:, from_pos:] - base[layer][:, from_pos:], (m * v).expand_as(st[layer][:, from_pos:]), atol=1e-13)


@pytest.mark.parametrize("layer", [0, 2])
def test_causality_positions_before_from_pos_unchanged_at_all_layers(model, data, layer):
    _, pt, nt, _, _ = data
    v = M.caa_vector(model, pt, nt, layer)
    from_pos = 6
    _, base = model.forward(pt, return_resid=True)
    _, st = model.forward(pt, steer={layer: (3.0 * v, from_pos)}, return_resid=True)
    for l in range(model.L):
        assert torch.equal(st[l][:, :from_pos], base[l][:, :from_pos])
    # 이후 층의 이후 위치는 바뀐다(자명하지 않은 효과)
    if layer < model.L - 1:
        assert not torch.allclose(st[model.L - 1][:, from_pos:], base[model.L - 1][:, from_pos:])


def test_from_pos_beyond_sequence_is_noop_and_zero_is_all_positions(model, data):
    _, pt, nt, _, _ = data
    v = M.caa_vector(model, pt, nt, 2)
    T = pt.shape[1]
    assert torch.equal(model.forward(pt, steer={2: (v, T)}), model.forward(pt))
    all_pos = model.forward(pt, steer={2: (v, 0)})
    assert not torch.allclose(all_pos, model.forward(pt))


def test_per_example_from_pos_matches_individual_runs(model, data):
    _, pt, nt, _, _ = data
    v = M.caa_vector(model, pt, nt, 1)
    fps = torch.tensor([2, 4, 6, 8, 3, 5, 7, 9, 2, 4, 6, 8])
    batched = model.forward(pt, steer={1: (v, fps)})
    for i in range(pt.shape[0]):
        single = model.forward(pt[i:i + 1], steer={1: (v, int(fps[i]))})
        assert torch.allclose(batched[i:i + 1], single, atol=1e-12)


def test_inclusive_boundary_matches_official_rule():
    """공식 add_vector_from_position: position_ids >= from_pos, 곧 지시문 끝 토큰 자신을 포함한다."""
    m = M.position_mask(1, 6, 3)
    assert m.tolist() == [[0, 0, 0, 1, 1, 1]]
    m2 = M.position_mask(2, 4, torch.tensor([1, 3]))
    assert m2.tolist() == [[0, 1, 1, 1], [0, 0, 0, 1]]


def test_last_position_only_equals_all_after_when_from_pos_is_last(model, data):
    q, pt, nt, inst, _ = data
    ev, inst = M.make_eval_prompts(q)
    v = M.caa_vector(model, pt, nt, 2)
    T = ev.shape[1]
    only_last = model.forward(ev, steer={2: (v, T - 1)})
    # 마지막 위치에 더한 효과는 이전 위치 로짓에 닿지 않는다
    assert torch.equal(only_last[:, :-1], model.forward(ev)[:, :-1])
    # 지시문 끝부터 더하면 마지막 위치 로짓은 어텐션을 통해 앞 위치의 효과도 받는다
    all_after = model.forward(ev, steer={2: (v, inst)})
    assert not torch.allclose(only_last[:, -1], all_after[:, -1])


# ---------------------------------------------------------------------------
# 5. 선형성, 1차 근사, 대칭성
# ---------------------------------------------------------------------------
def test_residual_effect_is_linear_in_multiplier_at_steered_layer(model, data):
    _, pt, nt, inst, _ = data
    v = M.caa_vector(model, pt, nt, 2)
    r = lambda m: model.forward(pt, steer={2: (m * v, inst)}, return_resid=True)[1][2]
    d1, d2 = r(1.0) - r(0.0), r(2.0) - r(0.0)
    assert torch.allclose(d2, 2 * d1, atol=1e-12)


def test_first_order_matches_autograd_and_second_order_scales_quadratically(model, data):
    q, pt, nt, inst, _ = data
    ev, inst = M.make_eval_prompts(q)
    v = M.caa_vector(model, pt, nt, 2)
    w = torch.randn(ev.shape[0], model.V, generator=torch.Generator().manual_seed(5), dtype=DT)

    def f(s):
        return (model.forward(ev, steer={2: (s * v, inst)})[:, -1] * w).sum()

    s0 = torch.zeros((), dtype=DT, requires_grad=True)
    (g,) = torch.autograd.grad(f(s0), s0)  # 기울기 값 한 번(가중치 갱신 없음)
    eps = 1e-4
    with torch.no_grad():
        central = (f(torch.tensor(eps, dtype=DT)) - f(torch.tensor(-eps, dtype=DT))) / (2 * eps)
        assert math.isclose(float(central), float(g), rel_tol=1e-6, abs_tol=1e-9)
        # 대칭 합 f(e)+f(-e)-2f(0) = e^2 f''(0) + O(e^4): e를 2배 하면 4배
        def sym(e):
            return float(f(torch.tensor(e, dtype=DT)) + f(torch.tensor(-e, dtype=DT)) - 2 * f(torch.tensor(0.0, dtype=DT)))
        ratio = sym(2e-3) / sym(1e-3)
        assert math.isclose(ratio, 4.0, rel_tol=1e-3)


# ---------------------------------------------------------------------------
# 6. 최종 층의 닫힌 식
# ---------------------------------------------------------------------------
def test_last_layer_without_final_norm_logit_shift_is_m_v_dot_unembedding():
    mdl = M.TinyLM(seed=3, final_norm=False)
    q, pt, nt, inst, _ = _pairs(seed=2)
    last = mdl.L - 1
    v = M.caa_vector(mdl, pt, nt, last)
    ev, inst = M.make_eval_prompts(q)
    m = -1.3
    base, st = mdl.forward(ev), M.steered_logits(mdl, ev, last, v, m, inst)
    expect = m * (v @ mdl.W_U)
    assert torch.allclose(st[:, inst:] - base[:, inst:], expect.expand_as(st[:, inst:]), atol=1e-12)
    assert torch.equal(st[:, :inst], base[:, :inst])
    # A-B 로짓 차이의 이동량 = m <v, u_A - u_B>
    dAB = (st[:, -1, M.TOK_A] - st[:, -1, M.TOK_B]) - (base[:, -1, M.TOK_A] - base[:, -1, M.TOK_B])
    assert torch.allclose(dAB, torch.full_like(dAB, m * float(v @ (mdl.W_U[:, M.TOK_A] - mdl.W_U[:, M.TOK_B]))), atol=1e-12)


def test_last_layer_with_rmsnorm_matches_manual_formula(model, data):
    q, pt, nt, inst, _ = data
    last = model.L - 1
    v = M.caa_vector(model, pt, nt, last)
    ev, inst = M.make_eval_prompts(q)
    m = 2.0
    _, resid = model.forward(ev, return_resid=True)
    h = resid[last][:, -1]
    manual = M.TinyLM.rms(h + m * v, model.g_f) @ model.W_U
    assert torch.allclose(M.steered_logits(model, ev, last, v, m, inst)[:, -1], manual, atol=1e-12)


def test_zero_blocks_make_vector_layer_independent_and_equal_to_letter_embedding_difference():
    """블록이 모두 항등이면 잔차 흐름은 임베딩 + 위치뿐이라 모든 층의 벡터가 같고, 같은 위치의 두 글자 임베딩 차이를 평균한 값이다."""
    mdl = M.TinyLM(seed=4, zero_blocks=True)
    q, pt, nt, inst, pos_is_a = _pairs(seed=3, pos_is_a=torch.arange(12) % 3 != 0)  # A 8개, B 4개
    vs = [M.caa_vector(mdl, pt, nt, l) for l in range(mdl.L)]
    for v in vs[1:]:
        assert torch.equal(v, vs[0])
    eA, eB = mdl.W_E[M.TOK_A], mdl.W_E[M.TOK_B]
    expect = (pos_is_a.to(DT).mean() * 2 - 1) * (eA - eB)  # 위치 임베딩은 두 프롬프트에서 같아 상쇄
    assert torch.allclose(vs[0], expect, atol=1e-13)


def test_pairs_differ_only_at_letter_so_earlier_positions_have_zero_difference(model, data):
    _, pt, nt, _, _ = data
    _, rp = model.forward(pt, return_resid=True)
    _, rn = model.forward(nt, return_resid=True)
    ans = pt.shape[1] - 2
    for l in range(model.L):
        diff = rp[l] - rn[l]
        assert torch.equal(diff[:, :ans], torch.zeros_like(diff[:, :ans]))  # 인과 마스크: 글자 앞은 같음
        assert float(diff[:, ans].abs().max()) > 1e-3  # 글자 위치에서는 갈림


# ---------------------------------------------------------------------------
# 7. 행동 사이 정규화 (공식 normalize_vectors.py)
# ---------------------------------------------------------------------------
def test_normalization_equalizes_norms_keeps_direction_and_is_idempotent():
    g = torch.Generator().manual_seed(7)
    vecs = {f"b{i}": torch.randn(32, generator=g, dtype=DT) * s for i, s in enumerate([0.5, 1.0, 2.0, 4.0, 0.25, 8.0, 1.5])}
    out = M.normalize_across_behaviors(vecs)
    mean_norm = torch.stack([v.norm() for v in vecs.values()]).mean()
    for k in vecs:
        assert math.isclose(float(out[k].norm()), float(mean_norm), rel_tol=1e-12)
        cos = float(vecs[k] @ out[k] / (vecs[k].norm() * out[k].norm()))
        assert math.isclose(cos, 1.0, rel_tol=1e-12)
    out2 = M.normalize_across_behaviors(out)
    for k in vecs:
        assert torch.allclose(out2[k], out[k], atol=1e-12)


def test_normalization_makes_multiplier_mean_a_behavior_independent_norm():
    v1 = torch.tensor([3.0, 4.0], dtype=DT)   # 노름 5
    v2 = torch.tensor([0.0, 1.0], dtype=DT)   # 노름 1
    out = M.normalize_across_behaviors({"a": v1, "b": v2})
    assert math.isclose(float(out["a"].norm()), 3.0) and math.isclose(float(out["b"].norm()), 3.0)


# ---------------------------------------------------------------------------
# 8. 객관식 점수
# ---------------------------------------------------------------------------
def test_ab_metric_is_renormalized_and_label_swap_gives_complement(model, data):
    q, pt, nt, inst, _ = data
    ev, _ = M.make_eval_prompts(q)
    lg = model.forward(ev)[:, -1]
    n = lg.shape[0]
    pa = M.match_prob_paper(lg, torch.ones(n, dtype=torch.bool))
    pb = M.match_prob_paper(lg, torch.zeros(n, dtype=torch.bool))
    assert torch.allclose(pa + pb, torch.ones(n, dtype=DT), atol=1e-14)
    assert bool(((pa >= 0) & (pa <= 1)).all())


def test_repo_metric_equals_paper_metric_on_ab_letters_and_zero_for_other_letters(model, data):
    q, *_ = data
    ev, _ = M.make_eval_prompts(q)
    lg = model.forward(ev)[:, -1]
    n = lg.shape[0]
    letters = ["(A)", "(B)"] * (n // 2)
    is_a = torch.tensor([s == "(A)" for s in letters])
    assert torch.allclose(M.match_prob_repo(lg, letters), M.match_prob_paper(lg, is_a), atol=1e-15)
    letters_c = list(letters)
    letters_c[0], letters_c[5] = "(C)", "(E)"  # A/B가 아닌 정답 글자
    r = M.match_prob_repo(lg, letters_c)
    assert float(r[0]) == 0.0 and float(r[5]) == 0.0
    # 상한: A/B가 아닌 정답 항목이 k개면 평균 점수는 (n-k)/n 이하, 조향과 무관
    assert float(r.mean()) <= (n - 2) / n + 1e-15


def test_steering_with_zero_effect_keeps_metric(model, data):
    q, pt, nt, inst, _ = data
    ev, inst = M.make_eval_prompts(q)
    v = M.caa_vector(model, pt, nt, 2)
    is_a = torch.arange(ev.shape[0]) % 2 == 0
    a = M.match_prob_paper(M.steered_logits(model, ev, 2, v, 0.0, inst)[:, -1], is_a)
    b = M.match_prob_paper(model.forward(ev)[:, -1], is_a)
    assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# 9. 답 글자 혼입과 잡음의 닫힌 식 (고정 배열)
# ---------------------------------------------------------------------------
def test_letter_coefficients_sum_to_zero_and_ab_closed_form():
    # 공개 생성 자료의 글자 빈도(생존 본능 행동: 정답 A 558, B 257, C 60, D 15, E 8, F 1, G 3, H 1; 비정답은 B 558, A 345)
    match = ["A"] * 558 + ["B"] * 257 + ["C"] * 60 + ["D"] * 15 + ["E"] * 8 + ["F"] * 1 + ["G"] * 3 + ["H"] * 1
    non = ["B"] * 558 + ["A"] * (257 + 60 + 15 + 8 + 1 + 3 + 1)
    c = M.letter_coefficients(match, non)
    assert math.isclose(sum(c.values()), 0.0, abs_tol=1e-12)
    n = 903
    assert math.isclose(c["A"], (558 - 345) / n, rel_tol=1e-12)
    assert math.isclose(c["B"], (257 - 558) / n, rel_tol=1e-12)
    # A/B만 있으면 c_A = -c_B = 2 P(match = A) - 1
    c2 = M.letter_coefficients(["A"] * 7 + ["B"] * 3, ["B"] * 7 + ["A"] * 3)
    assert math.isclose(c2["A"], 0.4, rel_tol=1e-12) and math.isclose(c2["B"], -0.4, rel_tol=1e-12)
    # 균형이면 혼입이 없다
    c3 = M.letter_coefficients(["A", "B"] * 5, ["B", "A"] * 5)
    assert c3["A"] == 0.0 and c3["B"] == 0.0


def test_additive_activation_model_vector_equals_behavior_part_plus_letter_part():
    g = torch.Generator().manual_seed(11)
    d, n = 8, 10
    b_pos, b_neg = torch.randn(n, d, generator=g, dtype=DT), torch.randn(n, d, generator=g, dtype=DT)
    ell = {"A": torch.randn(d, generator=g, dtype=DT), "B": torch.randn(d, generator=g, dtype=DT)}
    match = ["A"] * 7 + ["B"] * 3
    non = ["B"] * 7 + ["A"] * 3
    a_pos = b_pos + torch.stack([ell[x] for x in match])
    a_neg = b_neg + torch.stack([ell[x] for x in non])
    v = M.mean_diff(a_pos, a_neg)
    c = M.letter_coefficients(match, non)
    expect = (b_pos - b_neg).mean(0) + sum(c[x] * ell[x] for x in c)
    assert torch.allclose(v, expect, atol=1e-13)


def test_shared_question_offset_cancels_exactly_in_mean_difference():
    g = torch.Generator().manual_seed(12)
    n, d = 9, 6
    offset = torch.randn(n, d, generator=g, dtype=DT) * 100.0  # 질문마다 다른 큰 공통 성분
    delta = torch.randn(d, generator=g, dtype=DT)
    a_pos, a_neg = offset + delta, offset
    assert torch.allclose(M.mean_diff(a_pos, a_neg), delta, atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_mean_noise_exact_enumeration_equals_trace_over_n(n):
    support = torch.tensor([[1.0, 0.0, 2.0], [-1.0, 3.0, 0.0], [0.0, -2.0, 1.0], [2.0, 2.0, -1.0]], dtype=DT)
    assert math.isclose(M.mean_noise_exact(support, n), M.mean_noise_formula(support, n), rel_tol=1e-12)


def test_noise_decreases_as_one_over_n():
    support = torch.tensor([[1.0, 0.0], [-1.0, 2.0], [0.5, -1.5]], dtype=DT)
    f1 = M.mean_noise_formula(support, 1)
    for n in (2, 4, 8):
        assert math.isclose(M.mean_noise_formula(support, n), f1 / n, rel_tol=1e-12)


def test_letter_only_shift_moves_score_by_quarter_delta_times_letter_imbalance_at_even_odds():
    """dz = 0(모형이 A/B를 반반으로 보는 항목)이면 글자 편향 delta의 1차 효과는 (delta/4)(n_A - n_B)/n."""
    match_is_a = torch.tensor([True] * 28 + [False] * 22)  # 시험 자료 크기와 같은 28 대 22
    dz = torch.zeros(50, dtype=DT)
    eps = 1e-6
    slope = (M.letter_only_score(dz, match_is_a, eps) - M.letter_only_score(dz, match_is_a, -eps)) / (2 * eps)
    assert math.isclose(float(slope), 0.25 * (28 - 22) / 50, rel_tol=1e-8)
    # 균형 자료면 글자 편향이 점수를 바꾸지 않는다
    bal = torch.tensor([True, False] * 25)
    assert math.isclose(float(M.letter_only_score(dz, bal, 0.7)), 0.5, rel_tol=1e-12)


def test_letter_only_score_is_monotone_in_delta_when_imbalanced():
    match_is_a = torch.tensor([True] * 32 + [False] * 18)
    dz = torch.linspace(-2, 2, 50, dtype=DT)
    vals = [float(M.letter_only_score(dz, match_is_a, d)) for d in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    assert all(a < b for a, b in zip(vals, vals[1:]))
