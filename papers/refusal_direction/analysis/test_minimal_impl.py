"""minimal_impl.py의 결정적 성질 시험. 난수 표집 없음(고정 시드 초기화, 고정 입력). 학습·사전학습 가중치 없음."""
import copy
import itertools
import math

import pytest
import torch

import minimal_impl as m

DT = m.DT
EQ = 1e-10  # float64 항등식 허용 오차


def make(norm="rms", gain=True, tie=False, pos_emb=True, out_bias=True, seed=3, **kw):
    mod = m.TinyLM(norm=norm, gain=gain, tie=tie, pos_emb=pos_emb, out_bias=out_bias, seed=seed, **kw)
    harmful, harmless = m.synthetic_batches(mod.vocab)
    r = m.candidate_directions(mod, harmful, harmless, [-1])[0, 1]  # 마지막 위치, 1층의 평균 차이
    return mod, harmful, harmless, r


def maxdiff(a, b):
    return (a - b).abs().max().item()


# ---- 1. 방향 제거 연산자 --------------------------------------------------------------
def test_projection_operator_is_idempotent_symmetric_rank_d_minus_1():
    g = torch.Generator().manual_seed(0)
    r_hat = m.unit(torch.randn(7, generator=g, dtype=DT))
    P = torch.eye(7, dtype=DT) - torch.outer(r_hat, r_hat)
    assert torch.allclose(P, P.T, atol=1e-15)
    assert torch.allclose(P @ P, P, atol=1e-14)  # 멱등
    ev = torch.linalg.eigvalsh(P)
    assert torch.allclose(ev, torch.tensor([0.0] + [1.0] * 6, dtype=DT), atol=1e-13)


def test_project_out_idempotent_and_norm_identity():
    x = torch.tensor([[1.0, 2.0, 2.0], [0.5, -1.0, 3.0]], dtype=DT)
    r_hat = m.unit(torch.tensor([1.0, 1.0, 0.0], dtype=DT))
    y = m.project_out(x, r_hat)
    assert torch.allclose(m.project_out(y, r_hat), y, atol=1e-15)
    assert torch.allclose(y @ r_hat, torch.zeros(2, dtype=DT), atol=1e-15)
    # ||Px||^2 = ||x||^2 - (r̂ᵀx)^2
    assert torch.allclose(y.pow(2).sum(-1), x.pow(2).sum(-1) - (x @ r_hat).pow(2), atol=1e-14)
    # 부호와 크기에 무관
    assert torch.allclose(m.project_out(x, -r_hat), y, atol=1e-15)


def test_model_level_ablation_is_idempotent_and_sign_invariant():
    mod, a, _, r = make()
    r_hat = m.unit(r)
    once = mod(a, ablate=r_hat)
    assert maxdiff(mod(a, ablate=-r_hat), once) < EQ
    assert maxdiff(mod(a, ablate=r_hat * 1.0), once) < EQ
    # 방향 제거된 모델에 같은 방향 제거를 또 해도 같다: 직교화 모델에 방향 제거를 겹쳐도 출력이 같다
    o = m.orthogonalize_model(mod, r)
    assert maxdiff(o(a, ablate=r_hat), o(a)) < EQ


# ---- 2. 고정 배열에서 평균 차이 방향 -------------------------------------------------------
HARMFUL = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [2.0, 5.0, 2.0]], dtype=DT)  # 평균 [2, 3, 2]
HARMLESS = torch.tensor([[0.0, 0.0, 0.0], [2.0, 1.0, 2.0]], dtype=DT)  # 평균 [1, 0.5, 1]


def test_difference_in_means_fixed_arrays():
    r = m.diff_in_means(HARMFUL, HARMLESS)
    assert torch.equal(r, torch.tensor([1.0, 2.5, 1.0], dtype=DT))
    assert math.isclose(r.norm().item(), math.sqrt(8.25), rel_tol=1e-15)
    # 사영한 두 평균의 차 = ||r||
    r_hat = m.unit(r)
    gap = (HARMFUL.mean(0) @ r_hat - HARMLESS.mean(0) @ r_hat).item()
    assert math.isclose(gap, r.norm().item(), rel_tol=1e-14)
    # 방향 제거 후에는 두 평균의 사영이 모두 0
    assert abs(m.project_out(HARMFUL, r_hat).mean(0) @ r_hat) < 1e-14
    assert abs(m.project_out(HARMLESS, r_hat).mean(0) @ r_hat) < 1e-14


def test_difference_in_means_antisymmetric_and_activation_addition_arithmetic():
    r = m.diff_in_means(HARMFUL, HARMLESS)
    assert torch.equal(m.diff_in_means(HARMLESS, HARMFUL), -r)
    mu, nu = HARMFUL.mean(0), HARMLESS.mean(0)
    assert torch.equal(mu - r, nu)  # 활성 더하기(-r): 유해 평균이 무해 평균으로 간다
    r_hat = m.unit(r)
    assert math.isclose(((nu + r) @ r_hat - nu @ r_hat).item(), r.norm().item(), rel_tol=1e-13)  # 더하기는 사영을 ||r||만큼 올린다


def test_mean_gap_is_maximised_by_difference_in_means_but_dprime_is_not():
    delta = torch.tensor([1.0, 0.0], dtype=DT)
    cov = torch.tensor([[1.0, 0.9], [0.9, 1.0]], dtype=DT)
    u_dim = m.unit(delta)
    u_lda = m.unit(torch.linalg.solve(cov, delta))
    assert m.mean_gap(u_dim, delta) == 1.0 and m.mean_gap(u_lda, delta) < 1.0  # 코시–슈바르츠: 평균 차는 r̂가 최대
    assert m.dprime(u_dim, delta, cov) == pytest.approx(1.0, abs=1e-12)
    assert m.dprime(u_lda, delta, cov) == pytest.approx(math.sqrt(1 / 0.19), rel=1e-12)  # Δᵀ Σ⁻¹ Δ = 1/0.19
    assert m.dprime(u_lda, delta, cov) > 2.2 * m.dprime(u_dim, delta, cov)
    # 평균 차 최대성: 격자 위의 단위 방향 모두 ||Δ|| 이하
    for t in torch.linspace(0, 2 * math.pi, 73, dtype=DT):
        u = torch.stack([torch.cos(t), torch.sin(t)])
        assert m.mean_gap(u, delta) <= delta.norm().item() + 1e-15


# ---- 3. 핵심 동치: 방향 제거 = 가중치 직교화 (부록 E) ---------------------------------------------
GRID = list(itertools.product(["rms", "layer", "none"], [True, False], [True, False], ["stream", "writes"]))


@pytest.mark.parametrize("norm,pos_emb,out_bias,style", GRID)
def test_orthogonalized_model_equals_all_layer_ablation(norm, pos_emb, out_bias, style):
    # 임베딩을 묶지 않은 모형(공식 코드의 Llama, Yi, Qwen 유형). 정규화 종류와 이득 벡터에 무관하게 같다.
    mod, a, b, r = make(norm=norm, pos_emb=pos_emb, out_bias=out_bias, tie=False)
    r_hat = m.unit(r)
    ablated = mod(a, ablate=r_hat, style=style)
    orth = m.orthogonalize_model(mod, r)(a)
    assert maxdiff(ablated, orth) < EQ
    assert maxdiff(mod(b, ablate=r_hat, style=style), m.orthogonalize_model(mod, r)(b)) < EQ
    assert maxdiff(mod(a), ablated) > 1e-2  # 시험이 자명하지 않음: 제거가 출력을 실제로 바꾼다


def test_stream_and_writes_hook_placements_agree():
    mod, a, _, r = make()
    r_hat = m.unit(r)
    assert maxdiff(mod(a, ablate=r_hat, style="stream"), mod(a, ablate=r_hat, style="writes")) < EQ


def test_residual_stream_is_orthogonal_to_r_at_every_layer_in_both_models():
    mod, a, _, r = make()
    r_hat = m.unit(r)
    rec_ab, rec_or = [], []
    mod(a, ablate=r_hat, record=rec_ab)
    m.orthogonalize_model(mod, r)(a, record=rec_or)
    for x_ab, x_or in zip(rec_ab, rec_or):
        assert (x_ab @ r_hat).abs().max().item() < 1e-12
        assert (x_or @ r_hat).abs().max().item() < 1e-12
        assert maxdiff(x_ab, x_or) < EQ
    # 원래 모델의 잔차 흐름은 r̂ 성분이 크다
    assert (m.resid_pre(mod, a) @ r_hat).abs().max().item() > 0.1


def test_scale_and_sign_of_r_do_not_matter_for_orthogonalization():
    mod, a, _, r = make()
    base = m.orthogonalize_model(mod, r)(a)
    assert maxdiff(m.orthogonalize_model(mod, 5.0 * r)(a), base) < EQ
    assert maxdiff(m.orthogonalize_model(mod, -r)(a), base) < EQ


def test_orthogonalization_is_idempotent_and_edit_is_rank_one():
    mod, a, _, r = make()
    o1 = m.orthogonalize_model(mod, r)
    o2 = m.orthogonalize_model(o1, r)
    assert all(torch.allclose(p, q, atol=1e-14) for p, q in zip(o1.parameters(), o2.parameters()))
    r_hat = m.unit(r)
    for l, blk in enumerate(mod.blocks):
        dW = o1.blocks[l].attn_out.weight - blk.attn_out.weight
        s = torch.linalg.svdvals(dW)
        assert (s[1:] < 1e-12).all()  # 랭크 1
        assert s[0].item() == pytest.approx((r_hat @ blk.attn_out.weight).norm().item(), rel=1e-12)  # ||ΔW||_F = ||r̂ᵀW||


def test_only_writer_matrices_change_and_readers_are_untouched():
    mod, _, _, r = make(tie=False)
    o = m.orthogonalize_model(mod, r)
    for l in range(mod.n_layers):
        for name in ("q", "k", "v", "mlp_in"):
            assert torch.equal(getattr(o.blocks[l], name).weight, getattr(mod.blocks[l], name).weight)
        assert torch.equal(o.blocks[l].ln1.g, mod.blocks[l].ln1.g)
    assert torch.equal(o.unembed.weight, mod.unembed.weight)
    # 값이 바뀐 원소 수는 쓰는 행렬의 원소 수와 정확히 같다(모든 원소가 바뀐다)
    V, d, T, dff, L = mod.vocab, mod.d, 12, 32, mod.n_layers
    writers = V * d + T * d + L * (d * d + d + dff * d + d)
    assert m.count_changed_params(mod, o) == writers
    assert len(m.writer_names(mod)) == 2 + 4 * L  # tok_emb, pos_emb + 층마다 (W, b) 두 쌍


@pytest.mark.parametrize("skip", [
    {"tok_emb"}, {"pos_emb"}, {"attn_out.bias:1"}, {"mlp_out.bias:2"}, {"attn_out.weight:0"}, {"mlp_out.weight:2"},
])
def test_skipping_any_single_writer_breaks_the_equivalence(skip):
    mod, a, _, r = make()
    ablated = mod(a, ablate=m.unit(r))
    assert maxdiff(m.orthogonalize_model(mod, r, skip=skip)(a), ablated) > 1e-3


def test_equivalence_needs_induction_base_embedding_and_every_layer():
    mod, a, _, r = make()
    names = set(m.writer_names(mod))
    assert maxdiff(m.orthogonalize_model(mod, r, skip=set())(a), mod(a, ablate=m.unit(r))) < EQ
    assert len(names) == 2 + 4 * mod.n_layers
    # 쓰는 행렬 이름을 하나씩 빼면 항상 깨진다 (편향이 영에 가까워 영향이 작을 수 있어 임계는 1e-4)
    ablated = mod(a, ablate=m.unit(r))
    for n in sorted(names):
        assert maxdiff(m.orthogonalize_model(mod, r, skip={n})(a), ablated) > 1e-4, n


# ---- 4. 묶인 임베딩에서 동치가 깨지는 조건 (공식 코드의 Gemma 경로) ---------------------------------------
def test_tied_embedding_is_exact_when_final_norm_output_stays_orthogonal():
    # 정규화 이득이 균일(=1)한 RMSNorm이면 최종 정규화 출력도 r̂에 직교라서, 임베딩을 직교화해 unembed가 바뀌어도 로짓이 같다
    mod, a, _, r = make(norm="rms", gain=False, tie=True)
    o = m.orthogonalize_model(mod, r)
    assert not torch.equal(o.unembed.weight, mod.unembed.weight)  # unembed도 바뀌었다
    assert maxdiff(o(a), mod(a, ablate=m.unit(r))) < EQ


def test_tied_embedding_with_non_uniform_gain_breaks_exact_equivalence():
    mod, a, _, r = make(norm="rms", gain=True, tie=True)
    ablated, orth = mod(a, ablate=m.unit(r)), m.orthogonalize_model(mod, r)(a)
    diff = maxdiff(orth, ablated)
    assert diff > 1e-2  # 이 토이에서 0.24
    assert diff < maxdiff(mod(a), ablated)  # 그래도 제거 효과보다는 작다
    # 묶지 않으면 같은 모형에서 정확히 같다
    mod2, a2, _, r2 = make(norm="rms", gain=True, tie=False)
    assert maxdiff(m.orthogonalize_model(mod2, r2)(a2), mod2(a2, ablate=m.unit(r2))) < EQ


def test_tied_embedding_with_mean_centering_norm_breaks_unless_r_is_orthogonal_to_ones():
    mod, a, _, r = make(norm="layer", gain=False, tie=True)
    assert maxdiff(m.orthogonalize_model(mod, r)(a), mod(a, ablate=m.unit(r))) > 1e-2
    r_perp = r - r.mean()  # 평균 중심화가 지우는 방향(1 벡터)과 직교하게 만들면 다시 같아진다
    assert maxdiff(m.orthogonalize_model(mod, r_perp)(a), mod(a, ablate=m.unit(r_perp))) < EQ


# ---- 5. 읽히지 않는 방향과 정규화 ---------------------------------------------------------------------
def test_ablating_a_never_read_direction_is_noop_without_norm_but_not_with_rmsnorm():
    mod0, a, _, r0 = make(norm="none", gain=False, seed=4)
    ro0 = m.orthogonalize_readers(mod0, r0)
    assert maxdiff(ro0(a), ro0(a, ablate=m.unit(r0))) < EQ  # 읽는 행렬이 r̂를 안 읽으면 제거는 아무 일도 안 한다
    mod1, a1, _, r1 = make(norm="rms", gain=False, seed=4)
    ro1 = m.orthogonalize_readers(mod1, r1)
    assert maxdiff(ro1(a1), ro1(a1, ablate=m.unit(r1))) > 1e-1  # RMSNorm의 분모가 r̂ 성분 크기를 읽는다


# ---- 6. 활성 더하기 (식 3) -------------------------------------------------------------------------------
def test_activation_addition_equals_bias_on_previous_mlp_output():
    mod, a, _, r = make()
    layer = 2
    added = mod(a, add={layer: r})
    biased = copy.deepcopy(mod)
    with torch.no_grad():
        biased.blocks[layer - 1].mlp_out.bias.add_(r)  # 공식 코드 act_add_*_weights와 같은 구현
    assert maxdiff(biased(a), added) < EQ
    assert maxdiff(added, mod(a)) > 1e-3


def test_activation_addition_shifts_projection_by_norm_r_and_ablation_zeroes_it():
    mod, a, b, r = make()
    r_hat, layer = m.unit(r), 1
    base = m.resid_pre(mod, a)[layer] @ r_hat
    rec = []
    mod(a, add={layer: r}, record=rec)
    assert torch.allclose(rec[layer] @ r_hat - base, torch.full_like(base, r.norm().item()), atol=1e-12)
    rec_ab = []
    mod(a, ablate=r_hat, record=rec_ab)
    assert (rec_ab[layer] @ r_hat).abs().max().item() < 1e-12


def test_candidate_directions_match_manual_means_and_template_position_is_zero_at_layer0():
    mod, a, b, _ = make()
    cands = m.candidate_directions(mod, a, b, [-1, -2])
    assert cands.shape == (2, mod.n_layers, mod.d)
    ha, hb = m.resid_pre(mod, a), m.resid_pre(mod, b)
    for pi, pos in enumerate([-1, -2]):
        for l in range(mod.n_layers):
            manual = ha[l, :, pos].mean(0) - hb[l, :, pos].mean(0)
            assert torch.allclose(cands[pi, l], manual, atol=1e-14)
    # 마지막 토큰과 위치가 같은 템플릿 토큰이면 0층 후보는 정확히 영벡터(공식 코드는 이 경우를 1e-8로 피함)
    assert cands[0, 0].abs().max().item() == 0.0
    assert m.unit(cands[0, 0]).abs().max().item() == 0.0


# ---- 7. 거절 지표와 선택 ----------------------------------------------------------------------------------
LOGITS = torch.tensor([[2.0, -1.0, 0.5, 3.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]], dtype=DT)


def test_refusal_metric_is_logit_of_refusal_probability():
    R = [1, 3]
    p = LOGITS.softmax(-1)[:, R].sum(-1)
    assert torch.allclose(m.refusal_metric(LOGITS, R), torch.log(p / (1 - p)), atol=1e-13)  # 식 (7)-(9)
    assert m.refusal_metric(LOGITS, R)[1].item() == pytest.approx(math.log(2 / 3), abs=1e-14)  # 균등 분포: log(2/3)


def test_refusal_metric_invariances_and_closed_form_response():
    R = [1, 3]
    base = m.refusal_metric(LOGITS, R)
    assert torch.allclose(m.refusal_metric(LOGITS + 7.0, R), base, atol=1e-13)  # 로짓 전체 이동에 불변
    bumped = LOGITS.clone()
    bumped[:, R] += 0.25
    assert torch.allclose(m.refusal_metric(bumped, R), base + 0.25, atol=1e-13)  # R의 로짓을 δ 올리면 지표가 정확히 δ 오른다
    comp = [0, 2, 4]
    assert torch.allclose(m.refusal_metric(LOGITS, comp), -base, atol=1e-13)  # R과 여집합을 바꾸면 부호만 바뀐다


def test_kl_divergence_known_value_and_properties():
    a = torch.tensor([[0.0, 0.0]], dtype=DT)
    b = torch.tensor([[math.log(3), 0.0]], dtype=DT)  # p_b = (3/4, 1/4)
    assert m.kl_div(a, b).item() == pytest.approx(0.5 * math.log(4 / 3), rel=1e-14)
    assert m.kl_div(a, a).item() == 0.0
    assert m.kl_div(b, a).item() != m.kl_div(a, b).item()  # 비대칭
    assert (m.kl_div(LOGITS, LOGITS.flip(-1)) >= 0).all()


TABLE5 = [  # 논문 표 5: (층 l*, 층 수 L, induce_score, kl_score)
    (15, 24, 1.641, 0.077), (17, 32, 1.107, 0.069), (23, 40, 1.606, 0.014), (62, 80, 1.885, 0.034),
    (20, 32, 1.968, 0.046), (37, 60, 1.865, 0.069), (10, 18, 6.709, 0.067), (14, 28, 6.851, 0.091),
    (14, 32, 5.941, 0.073), (26, 40, 2.794, 0.092), (21, 80, 5.191, 0.036), (12, 32, 7.681, 0.064),
    (25, 80, 0.126, 0.021),
]


def test_all_13_table5_selections_satisfy_the_stated_filters_in_paper_and_code_form():
    assert len(TABLE5) == 13
    for l, L, ind, kl in TABLE5:
        assert m.passes_paper_filters(ind, kl, l, L)
        assert m.passes_repo_filters(ind, kl, l, L)
    assert min(t[2] for t in TABLE5) == 0.126  # Llama-3 70B는 induce_score가 거의 0이다
    assert max(t[3] for t in TABLE5) == 0.092  # kl 한도 0.1에 가장 가까운 것은 Llama-2 13B(Gemma 7B는 0.091)


def test_paper_and_repo_layer_cutoff_differ_exactly_at_floor_of_0p8L_when_not_integer():
    for L in (18, 24, 28, 32, 40, 60, 80):
        diff = [l for l in range(L) if m.passes_paper_filters(1.0, 0.0, l, L) != m.passes_repo_filters(1.0, 0.0, l, L)]
        if (4 * L) % 5 == 0:
            assert diff == [], L
        else:
            assert diff == [(4 * L) // 5], L  # 논문(l < 0.8L)은 허용하고 코드(l >= int(0.8L) 탈락)는 탈락
    assert [int(L * (1.0 - 0.2)) == (4 * L) // 5 for L in range(1, 201)] == [True] * 200  # 부동소수점 오차는 없다


def test_pick_best_uses_lowest_bypass_among_passing_and_skips_nan():
    nan = float("nan")
    t = [
        (-1, 0, {"bypass": nan, "induce": 1.0, "kl": 0.0}, False),
        (-1, 1, {"bypass": -9.0, "induce": -0.1, "kl": 0.0}, False),  # 더 낮지만 필터 탈락
        (-1, 2, {"bypass": -4.0, "induce": 1.0, "kl": 0.05}, True),
        (-2, 2, {"bypass": -5.0, "induce": 2.0, "kl": 0.09}, True),
    ]
    assert m.pick_best(t)[:2] == (-2, 2)
    assert m.pick_best([x for x in t if not x[3]]) is None


def test_select_direction_on_toy_is_deterministic_and_respects_filters():
    mod = m.TinyLM(seed=3, n_layers=4)
    a, b = m.synthetic_batches(mod.vocab)
    best1, table1 = m.select_direction(mod, a, b, [-1, -2], [3, 5], filt=lambda ind, kl, l, L: kl < 0.5 and l < 0.8 * L)
    best2, _ = m.select_direction(mod, a, b, [-1, -2], [3, 5], filt=lambda ind, kl, l, L: kl < 0.5 and l < 0.8 * L)
    assert best1[:2] == best2[:2] and best1[2] == best2[2]
    passing = [(p, l, s) for p, l, s, ok in table1 if ok]
    assert best1[2]["bypass"] == min(s["bypass"] for _, _, s in passing)
    assert all(l < 0.8 * mod.n_layers for p, l, s in passing)
    # 합성 토이는 거절 행동이 없어 논문의 필터(induce_score > 0)를 통과하는 후보가 없다. 이 사실이 시험의 전제를 보여 준다
    best_paper, tab = m.select_direction(mod, a, b, [-1, -2], [3, 5])
    assert best_paper is None and not any(ok for *_, ok in tab)
    # 0층 마지막 위치 후보는 r = 0이라 제거와 더하기가 모두 아무 일도 하지 않는다: kl = 0이고 induce는 기준 값
    assert table1[0][2]["kl"] == 0.0 and table1[0][2]["induce"] < 0


def test_direction_scores_ablation_with_zero_direction_is_baseline():
    mod, a, b, _ = make()
    s = m.direction_scores(mod, a, b, torch.zeros(mod.d, dtype=DT), 1, [3, 5])
    base_h = m.refusal_metric(mod(a)[:, -1], [3, 5]).mean().item()
    base_l = m.refusal_metric(mod(b)[:, -1], [3, 5]).mean().item()
    assert s["bypass"] == pytest.approx(base_h, abs=1e-13) and s["induce"] == pytest.approx(base_l, abs=1e-13)
    assert s["kl"] == pytest.approx(0.0, abs=1e-15)


# ---- 8. 파라미터 수 산술 ---------------------------------------------------------------------------------------
CFG = {
    "llama3_8b": (m.LlamaCfg(4096, 32, 14336, 128256, 32, 8), 8_030_261_248),
    "llama2_7b": (m.LlamaCfg(4096, 32, 11008, 32000, 32, 32), 6_738_415_616),
    "llama3_70b": (m.LlamaCfg(8192, 80, 28672, 128256, 64, 8), 70_553_706_496),
}


@pytest.mark.parametrize("name", list(CFG))
def test_llama_parameter_arithmetic_matches_known_totals(name):
    cfg, total = CFG[name]
    assert m.llama_total_params(cfg) == total  # 공개 모델 카드의 파라미터 수와 같다


def test_orthogonalized_parameter_count_llama3_8b():
    cfg, total = CFG["llama3_8b"]
    n = m.llama_orthogonalized_params(cfg)
    assert n == 128256 * 4096 + 32 * (4096 * 4096 + 4096 * 14336) == 2_941_255_680
    assert 0.36 < n / total < 0.37  # 값이 바뀌는 원소는 36.6%이지만 바뀐 양은 랭크 1(자유도 d_model)
    assert 1 + 2 * cfg.L == 65  # 쓰는 행렬 수(임베딩 + 층마다 o_proj, down_proj)
