"""H2O 최소 구현의 결정적 성질 확인. 학습·가중치·데이터 없음. 실행: pytest h2o_kv/analysis -q"""
import math

import pytest
import torch

import minimal_impl as M

torch.set_num_threads(1)
T = 40


def make(seed=0, B=2, zero_q=False, layers=2, qk=3.0, xseed=1, T_=T):
    model = M.TinyDecoder(n_layers=layers, d=32, heads=4, ff=64, seed=seed, qk_scale=qk, zero_q=zero_q)
    g = torch.Generator().manual_seed(xseed)
    return model, torch.randn(B, T_, 32, generator=g, dtype=M.DTYPE)


def run(model, x, P, budget, r, mode="accum", masked=False, record=True):
    if masked:
        mk = lambda: M.MaskedCache(budget, r, mode, total=x.shape[1])
    else:
        mk = lambda: M.CompactCache(budget, r, mode)
    return M.cached_forward(model, x, P, mk, record=record)


MODES = list(M.MODES)


# ---------------------------------------------------------------- 예산이 길이 이상이면 전체 어텐션과 같다
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("r", [0, 4])
@pytest.mark.parametrize("P", [10, T])
def test_budget_covers_length_equals_dense(mode, r, P):
    model, x = make()
    y, _, _ = run(model, x, P, budget=T, r=r, mode=mode)
    assert torch.allclose(y, M.dense_forward(model, x), atol=1e-12)


# ---------------------------------------------------------------- 캐시 크기는 늘 예산 이하(차면 정확히 예산)
@pytest.mark.parametrize("P", [6, 20])
@pytest.mark.parametrize("mode", MODES)
def test_cache_size_never_exceeds_budget(P, mode):
    model, x = make()
    budget, r = 12, 4
    _, caches, hist = run(model, x, P, budget, r, mode)
    for c in caches:
        assert c.positions().shape[-1] == budget
    for i, layers in enumerate(hist):
        t = P + i
        for pos in layers:
            assert pos.shape[-1] == min(t + 1, budget)
    # prefill 직후: prompt가 예산 이하면 안 버리고, 넘으면 정확히 예산만 남긴다
    _, c3, _ = M.cached_forward(model, x[:, :P], P, lambda: M.CompactCache(budget, r, mode))
    assert c3[0].positions().shape[-1] == min(P, budget)


# ---------------------------------------------------------------- 최근 창은 늘 남는다
@pytest.mark.parametrize("r", [0, 1, 4, 12])
@pytest.mark.parametrize("mode", MODES)
def test_recent_window_always_kept(r, mode):
    model, x = make()
    P, budget = 16, 12
    _, _, hist = run(model, x, P, budget, r, mode)
    for i, layers in enumerate(hist):
        t = P + i
        want = torch.arange(max(t - r + 1, 0), t + 1)
        for pos in layers:
            if r:
                assert (pos[..., -r:] == want).all()
            assert (pos[..., :-r or None].lt(t - r + 1)).all() if r else True


# ---------------------------------------------------------------- 같은 입력이면 같은 결과, 배치 순서에 등변
@pytest.mark.parametrize("mode", MODES)
def test_determinism_and_batch_equivariance(mode):
    model, x = make(B=3)
    y1, _, h1 = run(model, x, 16, 12, 4, mode)
    y2, _, h2 = run(model, x, 16, 12, 4, mode)
    assert torch.equal(y1, y2)
    assert all(torch.equal(a, b) for l1, l2 in zip(h1, h2) for a, b in zip(l1, l2))
    perm = torch.tensor([2, 0, 1])
    y3, _, h3 = run(model, x[perm], 16, 12, 4, mode)
    assert torch.allclose(y3, y1[perm], atol=1e-12)
    assert all(torch.equal(a[perm], b) for l1, l3 in zip(h1, h3) for a, b in zip(l1, l3))


def test_tie_rule_keeps_older_token():
    """점수가 모두 같을 때(균등 어텐션의 instant 점수) 오래된 토큰을 남긴다."""
    model, x = make(zero_q=True, layers=1)
    budget, r = 10, 3
    _, _, hist = run(model, x, 12, budget, r, "instant")
    for i, (pos,) in enumerate(hist):
        t = 12 + i
        want = torch.cat([torch.arange(budget - r), torch.arange(t - r + 1, t + 1)])
        assert (pos == want).all()


# ---------------------------------------------------------------- 압축판과 마스크판(정의 2.2)이 같다
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("r", [0, 3, 6])
@pytest.mark.parametrize("P", [8, 24])
def test_compact_equals_masked_reference(mode, r, P):
    model, x = make(seed=3)
    y1, _, h1 = run(model, x, P, 12, r, mode, masked=False)
    y2, _, h2 = run(model, x, P, 12, r, mode, masked=True)
    assert torch.allclose(y1, y2, atol=1e-10)
    assert all(torch.equal(a, b) for l1, l2 in zip(h1, h2) for a, b in zip(l1, l2))


# ---------------------------------------------------------------- 누적 점수의 기록
def test_accumulated_score_equals_dense_column_sum_without_eviction():
    """예산이 충분하면 누적 점수 = 전체 인과 어텐션 행렬의 열 합(첫 층, 입력에만 의존)."""
    model, x = make()
    _, caches, _ = run(model, x, 10, budget=T, r=0)
    pos = torch.arange(T)
    q, k, _ = model.qkv(0, M.ln(x), pos)
    col = M._causal_probs(q, k).sum(2)
    assert torch.allclose(caches[0].scores(), col, atol=1e-12)


def test_uniform_attention_score_closed_form_and_early_bias():
    """q=0이면 j번째 토큰의 누적 점수 = sum_{i>=j} 1/(i+1) = H_T - H_j. 내용과 무관하게 앞 토큰이 크다."""
    model, x = make(zero_q=True, layers=1)
    _, caches, _ = run(model, x, 10, budget=T, r=0)
    j = torch.arange(T)
    want = torch.tensor([sum(1.0 / (i + 1) for i in range(jj, T)) for jj in range(T)], dtype=M.DTYPE)
    assert torch.allclose(caches[0].scores()[0, 0], want, atol=1e-12)
    assert (want[1:] < want[:-1]).all()


def test_kept_keys_are_rotated_by_original_position():
    """RoPE는 저장 전에 원래 위치로 걸려 있어 축출해도 남은 키는 전체 계산의 키와 같다."""
    model, x = make()
    _, caches, _ = run(model, x, 16, 12, 4)
    q, k, _ = model.qkv(0, M.ln(x), torch.arange(T))
    c = caches[0]
    g = c.pos.unsqueeze(-1).expand(*c.pos.shape, k.shape[-1])
    assert torch.allclose(c.k, k.gather(2, g), atol=1e-12)


# ---------------------------------------------------------------- 균등 어텐션의 닫힌 식: H2O는 싱크 + 창 구조가 된다
@pytest.mark.parametrize("P", [6, 12, 30])
@pytest.mark.parametrize("mode", ["accum", "instant"])
def test_uniform_attention_reduces_to_initial_tokens_plus_window(P, mode):
    """어텐션이 균등하면 남는 집합 = 처음 hh개 + 최근 r개. (StreamingLLM의 sink + 창과 같은 모양)"""
    model, x = make(zero_q=True, layers=1)
    budget, r = 10, 4
    hh = budget - r
    _, _, hist = run(model, x, P, budget, r, mode)
    for i, (pos,) in enumerate(hist):
        t = P + i
        if t + 1 <= budget:
            continue
        want = torch.cat([torch.arange(hh), torch.arange(t - r + 1, t + 1)])
        assert (pos == want).all(), (t, pos[0, 0])


def test_literal_algorithm1_freezes_cache():
    """최근 창 없이(r=0) 누적 점수로 새 토큰까지 후보에 넣으면, 새 토큰의 점수는 한 행뿐이라 곧바로 버려진다.
    균등 어텐션에서는 캐시가 처음 k개로 영원히 고정된다."""
    model, x = make(zero_q=True, layers=1)
    budget = 10
    _, _, hist = run(model, x, 6, budget, 0, "accum")
    for i, (pos,) in enumerate(hist):
        t = 6 + i
        if t + 1 > budget:
            assert (pos == torch.arange(budget)).all()


def test_heads_keep_different_tokens():
    """헤드마다 독립으로 고르므로 같은 층 안에서도 남은 집합이 다르다(SpAtten과의 차이, 부록 C.9)."""
    model, x = make(seed=2)
    _, caches, _ = run(model, x, 24, 12, 4)
    pos = caches[1].positions()[0]
    assert any(not torch.equal(pos[0], pos[h]) for h in range(1, pos.shape[0]))


# ---------------------------------------------------------------- 버려진 질량과 출력 오차의 항등식
def test_evicted_mass_error_identity_and_bound():
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        n, dh = 30, 8
        p = torch.softmax(torch.randn(n, generator=g, dtype=M.DTYPE) * 2, 0)
        V = torch.randn(n, dh, generator=g, dtype=M.DTYPE)
        ev = torch.randperm(n, generator=g)[:7]
        o, ot, mE, bound = M.evicted_error(p, V, ev)
        mask = torch.zeros(n, dtype=torch.bool)
        mask[ev] = True
        mean_e = (p[mask] / p[mask].sum()) @ V[mask]
        mean_s = (p[~mask] / p[~mask].sum()) @ V[~mask]
        assert torch.allclose(o - ot, mE * (mean_e - mean_s), atol=1e-12)
        assert (o - ot).norm() <= bound + 1e-12


def test_evicting_zero_mass_tokens_is_exact():
    p = torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=M.DTYPE)
    V = torch.randn(4, 3, dtype=M.DTYPE, generator=torch.Generator().manual_seed(1))
    o, ot, mE, _ = M.evicted_error(p, V, torch.tensor([2, 3]))
    assert mE == 0 and torch.allclose(o, ot, atol=1e-15)


# ---------------------------------------------------------------- 부분 모듈러 성질(정리 4.4의 전제)
def test_modular_score_is_submodular_and_top_k_is_exactly_optimal():
    """F_score(T) = sum 점수는 모듈러 함수라 부분 모듈러이고, 탐욕(점수 상위 k개)이 정확한 최적이다(비율 1)."""
    w = [3.0, 0.5, 2.0, 1.0, 0.1, 4.0]
    f = lambda S: sum(w[i] for i in S)
    assert M.is_submodular(f, 6)
    for k in (1, 2, 3):
        assert M.greedy_subset(f, 6, k)[0] == pytest.approx(M.best_subset(f, 6, k)[0])


@pytest.mark.parametrize("h", [lambda z: math.sqrt(z + 1), lambda z: math.log(z + 1)])
def test_concave_of_modular_is_submodular_and_greedy_is_exact(h):
    """부록 D.6의 h(z) = sqrt(z+1), log(z+1): 모듈러 함수의 단조 오목 변환. 이때도 상위 k개가 최적."""
    w = [3.0, 0.5, 2.0, 1.0, 0.1, 4.0]
    f = lambda S: h(sum(w[i] for i in S))
    assert M.is_submodular(f, 6)
    for k in (2, 4):
        assert M.greedy_subset(f, 6, k)[0] == pytest.approx(M.best_subset(f, 6, k)[0])


def test_convex_transform_breaks_submodularity():
    w = [3.0, 0.5, 2.0, 1.0]
    assert not M.is_submodular(lambda S: sum(w[i] for i in S) ** 2, 4)


def test_greedy_is_not_exact_for_coverage_but_meets_one_minus_inv_e():
    """(1-1/e) 보장이 의미 있는 일반 부분 모듈러 예: 커버리지. 그러나 H2O의 점수 함수에서는 비율이 항상 1이라 느슨하다."""
    sets = [{1, 2, 3, 4}, {1, 2, 5}, {3, 4, 6}]
    f = lambda S: len(set().union(*[sets[i] for i in S])) if S else 0
    assert M.is_submodular(f, 3)
    g, _ = M.greedy_subset(f, 3, 2)
    opt, _ = M.best_subset(f, 3, 2)
    assert (g, opt) == (5, 6) and g >= (1 - 1 / math.e) * opt


# ---------------------------------------------------------------- 메모리 산술
def test_kv_memory_arithmetic():
    s30 = M.MODEL_SHAPES["opt-30b"]
    # 서론의 "30B, 배치 128, 길이 1024 -> 180GB" (십진 GB)
    assert M.kv_bytes(s30["L"], s30["d"], 1024, 128) / 1e9 == pytest.approx(180.39, abs=0.01)
    # 공식 FlexGen 로그의 cache size (GiB)
    s67 = M.MODEL_SHAPES["opt-6.7b"]
    assert M.kv_bytes(s67["L"], s67["d"], 4096, 24) / 2**30 == pytest.approx(48.0)
    assert M.kv_bytes(s67["L"], s67["d"], 4096, 64) / 2**30 == pytest.approx(128.0)
    assert M.kv_bytes(s30["L"], s30["d"], 7000 + 1024, 1) / 2**30 == pytest.approx(10.285, abs=0.001)
    # 한 토큰의 KV: 6.7B fp16은 512 KiB
    assert M.kv_bytes(s67["L"], s67["d"], 1) == 512 * 1024


def test_budget_accounting():
    assert M.flexgen_cache_tokens(2048, 0.2) == 818          # int(409.6) = 409, 2배
    assert M.flexgen_cache_tokens(512, 0.1) == 102
    assert M.flexgen_cache_tokens(512, 0.3) == 306
    # 이 "20%"는 prompt+gen 최종 길이의 약 20%다
    for p, g, ratio in [(2048, 2048, 0.2), (512, 512, 0.2), (512, 1024, 0.3), (5000, 5000, 0.2)]:
        assert M.flexgen_cache_tokens(p, ratio) / (p + g) == pytest.approx(0.2, abs=0.01)


def test_sparsity_definition_worst_case_tail_mass():
    vals = [M.sparsity_worst_tail_mass(n) for n in (128, 512, 2048, 8192)]
    assert all(a < b for a, b in zip(vals, vals[1:]))        # 길수록 정의가 질량을 덜 보장한다
    assert vals[2] == pytest.approx(0.906, abs=0.001)
    assert vals[0] == pytest.approx(0.536, abs=0.001)
