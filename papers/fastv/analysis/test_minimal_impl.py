"""FastV 최소 구현의 결정적 성질 확인. 학습·가중치·데이터 없음. 실행: pytest fastv/analysis -q"""
import math

import pytest
import torch

import minimal_impl as M

torch.set_num_threads(1)
D, HEADS, FF, T = 32, 4, 64, 6
S, N, L = 4, 24, 6          # 시스템 4, 이미지 24, 텍스트 6
n = S + N + L
S0, S1 = S, S + N


def make(seed=0, qk=3.0, B=2, xseed=1):
    model = M.TinyDecoder(d=D, heads=HEADS, m=FF, T=T, seed=seed, qk_scale=qk)
    g = torch.Generator().manual_seed(xseed)
    x = torch.randn(B, n, D, generator=g, dtype=M.DTYPE)
    return model, x


KR = [(1, 0.25), (2, 0.5), (3, 0.75), (5, 0.9)]
SCORES = ["last_row", "recv_mean", "recv_sum"]


# ---------------------------------------------------------------- R=0과 등가성
@pytest.mark.parametrize("mode", ["drop", "mask"])
@pytest.mark.parametrize("K", [0, 1, 3, 5])
@pytest.mark.parametrize("score", SCORES)
def test_r0_equals_full(mode, K, score):
    model, x = make()
    with torch.no_grad():
        ref = M.fastv_forward(model, x, S0, S1, K=K, R=0.0, mode="full")
        out = M.fastv_forward(model, x, S0, S1, K=K, R=0.0, score=score, mode=mode)
    assert out.h.shape == ref.h.shape
    assert torch.allclose(out.h, ref.h, atol=1e-12, rtol=0)
    assert out.flops == ref.flops


@pytest.mark.parametrize("K,R", KR)
@pytest.mark.parametrize("score", SCORES)
def test_drop_equals_mask_on_kept_tokens(K, R, score):
    """토큰을 지우는 구현과 열만 가리는 구현은 남은 토큰에서 같은 값(공식 README가 마스크판으로 절제 실험을 했다는 점의 근거)."""
    model, x = make()
    with torch.no_grad():
        d = M.fastv_forward(model, x, S0, S1, K=K, R=R, score=score, mode="drop")
        m = M.fastv_forward(model, x, S0, S1, K=K, R=R, score=score, mode="mask")
    assert torch.equal(d.keep, m.keep)
    gathered = m.h.gather(1, m.keep[:, :, None].expand(-1, -1, D))
    assert torch.allclose(d.h, gathered, atol=1e-11, rtol=0)
    assert d.tokens_per_layer == m.tokens_per_layer


def test_original_positions_matter():
    """남은 토큰의 위치 번호를 압축해 다시 매기면(RoPE) 결과가 달라진다. 원래 번호를 유지한 것이 마스크판과 같은 쪽."""
    model, x = make()
    with torch.no_grad():
        orig = M.fastv_forward(model, x, S0, S1, K=2, R=0.5, mode="drop", pos_mode="orig")
        comp = M.fastv_forward(model, x, S0, S1, K=2, R=0.5, mode="drop", pos_mode="compact")
    assert (orig.h - comp.h).abs().max() > 1e-4


# ---------------------------------------------------------------- 남기는 토큰 수와 FLOPs 산술
@pytest.mark.parametrize("n_img,R,expect", [(576, 0.5, 288), (576, 0.75, 144), (576, 0.9, 58), (576, 0.25, 432),
                                            (576, 0.875, 72), (256, 0.5, 128), (24, 0.5, 12), (24, 0.9, 2)])
def test_n_keep_image(n_img, R, expect):
    assert M.n_keep_image(n_img, R) == expect


@pytest.mark.parametrize("K,R", KR)
def test_kept_set_structure(K, R):
    model, x = make()
    with torch.no_grad():
        o = M.fastv_forward(model, x, S0, S1, K=K, R=R, mode="drop")
    k = M.n_keep_image(N, R)
    assert o.keep.shape == (2, S + k + L)
    for b in range(2):
        idx = o.keep[b].tolist()
        assert idx == sorted(idx) and len(set(idx)) == len(idx)
        assert idx[:S] == list(range(S))                     # 시스템 토큰은 전부 남음
        assert idx[-L:] == list(range(S1, n))                # 텍스트 토큰은 전부 남음
        assert all(S0 <= i < S1 for i in idx[S:S + k])       # 버리는 대상은 이미지 토큰뿐


@pytest.mark.parametrize("mode", ["drop", "mask"])
@pytest.mark.parametrize("K,R", KR)
def test_flops_counted_equal_eq5(mode, K, R):
    """구현이 실제로 돌린 층별 토큰 수로 센 FLOPs가 식 (5)의 분자와 정수로 일치(이미지 토큰만 버리는 n_hat)."""
    model, x = make()
    with torch.no_grad():
        o = M.fastv_forward(model, x, S0, S1, K=K, R=R, mode=mode)
        full = M.fastv_forward(model, x, S0, S1, K=K, R=R, mode="full")
    n_hat = n - N + M.n_keep_image(N, R)
    assert o.tokens_per_layer == [n] * K + [n_hat] * (T - K)
    num = K * M.layer_flops(n, D, FF) + (T - K) * M.layer_flops(n_hat, D, FF)
    assert o.flops == num
    assert o.flops / full.flops == pytest.approx(M.eq5_ratio(n, n_hat, D, FF, T, K), rel=1e-14)


def test_eq5_limits_and_monotonicity():
    d, m, Tt, nn_ = 4096, 11008, 32, 611
    assert M.eq5_ratio(nn_, nn_, d, m, Tt, 2) == 1.0                    # R=0
    assert M.eq5_ratio(nn_, 100, d, m, Tt, Tt) == 1.0                   # K=T: 아무것도 안 버림
    r = [M.eq5_ratio(nn_, nn_ - 576 * R, d, m, Tt, 2) for R in (0.1, 0.3, 0.5, 0.7, 0.9)]
    assert all(a > b for a, b in zip(r, r[1:]))                         # R이 커지면 비율 감소
    rk = [M.eq5_ratio(nn_, nn_ - 288, d, m, Tt, K) for K in (0, 1, 2, 5, 10, 20)]
    assert all(a < b for a, b in zip(rk, rk[1:]))                       # K가 커지면 비율 증가


def test_eq5_linear_limit():
    """n^2 d 항을 무시할 수 있으면(n << 12 d^2 / ... ) 비율은 (K + (T-K) n_hat/n) / T."""
    d, m, Tt = 8192, 22016, 32
    nn_, nh = 64, 32
    lin = (2 + 30 * nh / nn_) / Tt
    assert M.eq5_ratio(nn_, nh, d, m, Tt, 2) == pytest.approx(lin, rel=2e-3)


def test_eq5_matches_printed_table1_llava7b():
    """표 1: LLaVA-1.5-7B, n=611(576 이미지 + 35), 이미지만 버림. K=2,R=50% -> 55%, 층 평균 54.6B."""
    d, m, Tt = 4096, 11008, 32
    assert M.layer_flops(611, d, m) / 1e9 == pytest.approx(99.3, rel=2e-3)
    r = M.eq5_ratio(611, 611 - 288, d, m, Tt, 2)
    assert round(100 * r) == 55
    assert (M.layer_flops(611, d, m) * r) / 1e9 == pytest.approx(54.6, rel=2e-3)


def test_eq5_literal_all_token_pruning_differs():
    """식 (5) 글자 그대로(n_hat=(1-R)n, 모든 토큰에 R)이면 표의 비율보다 낮게 나온다(47.6% 대 44.9% 감소)."""
    d, m, Tt = 4096, 11008, 32
    img_only = 1 - M.eq5_ratio(611, 611 - 288, d, m, Tt, 2)
    literal = 1 - M.eq5_ratio(611, 305.5, d, m, Tt, 2)
    assert img_only == pytest.approx(0.449, abs=2e-3)
    assert literal == pytest.approx(0.476, abs=2e-3)


# ---------------------------------------------------------------- 버려진 토큰은 영향이 없다, 인과성
@pytest.mark.parametrize("K,R", [(2, 0.5), (3, 0.75)])
def test_dropped_columns_have_zero_gradient_and_effect(K, R):
    model, x = make()
    with torch.no_grad():
        o = M.fastv_forward(model, x, S0, S1, K=K, R=R, mode="mask")
        pos = torch.arange(n).expand(2, n).clone()
        h = x
        for l in range(K):
            h, _, _ = model.layers[l](h, pos)
    dm = o.drop_mask
    h1 = h.clone().requires_grad_(True)
    # 층 K부터만 돌리는 부분 경로
    hh = h1
    for l in range(K, T):
        hh, _, _ = model.layers[l](hh, pos, col_drop=dm)
    kept_loss = (hh * (~dm)[:, :, None]).sum()
    kept_loss.backward()
    g = h1.grad
    assert (g[dm] == 0).all()                                # 버려진 행으로 가는 기울기는 정확히 0
    assert (g[~dm] != 0).any()
    # 값도 그대로: 버려진 행을 무작위로 바꿔도 남은 행 출력은 비트 단위로 같다
    h2 = h.clone()
    h2[dm] = torch.randn_like(h2[dm])
    hh2 = h2
    with torch.no_grad():
        for l in range(K, T):
            hh2, _, _ = model.layers[l](hh2, pos, col_drop=dm)
    assert torch.equal(hh2[~dm], hh.detach()[~dm])


def test_causal_after_drop():
    """남긴 토큰 집합을 고정하면, 뒤쪽 토큰의 입력을 바꿔도 앞쪽 토큰의 출력은 비트 단위로 같다."""
    model, x = make()
    fk = (S0 + torch.tensor([1, 5, 6, 12, 20])).expand(2, -1)
    with torch.no_grad():
        a = M.fastv_forward(model, x, S0, S1, K=2, R=0.5, mode="drop", forced_keep=fk)
        x2 = x.clone()
        t = S1 + 3                                           # 텍스트 토큰 하나를 바꾼다
        x2[:, t] = torch.randn(2, D, dtype=M.DTYPE)
        b = M.fastv_forward(model, x2, S0, S1, K=2, R=0.5, mode="drop", forced_keep=fk)
    assert torch.equal(a.keep, b.keep)
    before = a.keep[0] < t
    assert before.sum() > S
    assert torch.equal(a.h[:, before], b.h[:, before])
    assert not torch.equal(a.h[:, ~before], b.h[:, ~before])


# ---------------------------------------------------------------- 점수, 동률, 결정성
def test_attention_rows_sum_to_one_and_last_row_score_bounded():
    model, x = make()
    pos = torch.arange(n).expand(2, n).clone()
    with torch.no_grad():
        _, a, _ = model.layers[0](x, pos, need_attn=True)
    assert torch.allclose(a.sum(-1), torch.ones(2, HEADS, n, dtype=M.DTYPE), atol=1e-12)
    assert torch.equal(a.triu(1), torch.zeros_like(a))      # 인과 마스크
    sc = M.scores_from_attn(a, S0, S1, "last_row")
    assert sc.shape == (2, N) and (sc >= 0).all() and (sc.sum(-1) <= 1 + 1e-12).all()


def test_topk_stable_ties_and_determinism():
    sc = torch.ones(1, 10, dtype=M.DTYPE)
    assert M.select_topk_stable(sc, 4).tolist() == [[0, 1, 2, 3]]   # 동률이면 앞 인덱스
    sc2 = torch.tensor([[0.1, 0.5, 0.5, 0.2, 0.5]], dtype=M.DTYPE)
    assert M.select_topk_stable(sc2, 2).tolist() == [[1, 2]]
    assert M.select_topk_stable(sc2, 3).tolist() == [[1, 2, 4]]
    assert torch.equal(M.select_topk_stable(sc2, 3), M.select_topk_stable(sc2.clone(), 3))
    assert M.select_topk_stable(sc2, 5).tolist() == [[0, 1, 2, 3, 4]]


def test_deterministic_across_calls_and_random_k0_seed():
    model, x = make()
    with torch.no_grad():
        a = M.fastv_forward(model, x, S0, S1, K=2, R=0.5, mode="drop")
        b = M.fastv_forward(model, x, S0, S1, K=2, R=0.5, mode="drop")
        r1 = M.fastv_forward(model, x, S0, S1, K=0, R=0.5, mode="drop", seed=3)
        r2 = M.fastv_forward(model, x, S0, S1, K=0, R=0.5, mode="drop", seed=3)
        r3 = M.fastv_forward(model, x, S0, S1, K=0, R=0.5, mode="drop", seed=4)
    assert torch.equal(a.h, b.h) and torch.equal(a.keep, b.keep)
    assert torch.equal(r1.keep, r2.keep) and torch.equal(r1.h, r2.h)
    assert not torch.equal(r1.keep, r3.keep)
    assert r1.tokens_per_layer == [S + L + 12] * T


def _harmonic(a, b):
    return sum(1.0 / (i + 1) for i in range(a, b))


def test_uniform_attention_closed_form_positional_bias():
    """질의·키가 0이면 어텐션은 균등: a[i,j] = 1/(i+1) (j<=i).
    열 합 = H_n - H_j (닫힌 식)이라 '받은 어텐션' 점수는 토큰 내용과 무관하게 앞 토큰일수록 크다.
    마지막 행 점수는 전부 1/n의 동률이라 안정 정렬이면 이미지의 앞쪽(위쪽 줄) 토큰이 남는다."""
    model, x = make(qk=0.0)
    pos = torch.arange(n).expand(2, n).clone()
    with torch.no_grad():
        _, a, _ = model.layers[0](x, pos, need_attn=True)
    col = a.mean(1).sum(1)[0]
    for j in range(n):
        assert col[j].item() == pytest.approx(_harmonic(j, n), rel=1e-12)
    rs = M.scores_from_attn(a, S0, S1, "recv_sum")[0]
    rm = M.scores_from_attn(a, S0, S1, "recv_mean")[0]
    lr = M.scores_from_attn(a, S0, S1, "last_row")[0]
    assert (rs[:-1] > rs[1:]).all() and (rm[:-1] > rm[1:]).all()     # 순수 위치 편향
    assert torch.allclose(lr, torch.full((N,), 1.0 / n, dtype=M.DTYPE), atol=1e-14)
    with torch.no_grad():
        for sc in ("last_row", "recv_sum", "recv_mean"):
            o = M.fastv_forward(model, x, S0, S1, K=2, R=0.5, score=sc, mode="drop")
            img = o.keep[0][(o.keep[0] >= S0) & (o.keep[0] < S1)]
            assert img.tolist() == list(range(S0, S0 + 12))             # 앞쪽 12개


def test_score_definitions_give_different_kept_sets():
    """같은 모델·입력에서 점수 정의에 따라 남는 집합이 다르다(고정 시드의 회귀 확인)."""
    model, x = make(qk=3.0)
    keeps = {}
    with torch.no_grad():
        for sc in SCORES:
            keeps[sc] = M.fastv_forward(model, x, S0, S1, K=3, R=0.5, score=sc, mode="drop").keep[0].tolist()
    assert keeps["last_row"] != keeps["recv_mean"]


# ---------------------------------------------------------------- 정적 KV 캐시 디코딩
@pytest.mark.parametrize("K,R", [(2, 0.5), (3, 0.75), (1, 0.25)])
def test_static_kv_decode_equals_recompute_with_fixed_mask(K, R):
    """prefill에서 한 번 버리고 이후 토큰이 같은 집합만 보는 정적 캐시 디코딩 = 같은 열 마스크의 전체 재계산."""
    model, x = make(B=1)
    g = torch.Generator().manual_seed(7)
    new = torch.randn(1, 3, D, generator=g, dtype=M.DTYPE)
    with torch.no_grad():
        pre = M.fastv_forward(model, x, S0, S1, K=K, R=R, mode="drop", keep_cache=True)
        cache = list(pre.cache)
        outs = []
        for t in range(3):
            p = torch.tensor([[n + t]])
            outs.append(M.decode_step(model, new[:, t:t + 1], p, cache))
        inc = torch.cat(outs, 1)
        # 참조: 길이 n+3 전체를 돌리되 prefill에서 고른 열을 층 K부터 가림
        xs = torch.cat([x, new], 1)
        pos = torch.arange(n + 3).expand(1, n + 3).clone()
        dm = torch.cat([pre.drop_mask, torch.zeros(1, 3, dtype=torch.bool)], 1)
        ref = M.full_pass(model, xs, pos, col_drop=dm, K=K)[:, n:]
    assert torch.allclose(inc, ref, atol=1e-11, rtol=0)


@pytest.mark.parametrize("K,R", [(2, 0.5), (3, 0.75)])
def test_static_cache_sizes_and_bytes(K, R):
    model, x = make(B=1)
    with torch.no_grad():
        pre = M.fastv_forward(model, x, S0, S1, K=K, R=R, mode="drop", keep_cache=True)
    n_hat = n - N + M.n_keep_image(N, R)
    sizes = [c[0].shape[2] for c in pre.cache]
    assert sizes == M.kv_tokens_per_layer(n, n_hat, T, K)
    full = M.kv_bytes([n] * T, D, 8)
    assert M.kv_bytes(sizes, D, 8) / full == pytest.approx((K + (T - K) * n_hat / n) / T, rel=1e-14)


def test_kv_bytes_llava7b_fp16():
    # 토큰 하나, 32층, d=4096, fp16: 2 * 32 * 4096 * 2 = 512 KiB
    assert M.kv_bytes([1] * 32, 4096, 2) == 512 * 1024
    full = M.kv_bytes([611] * 32, 4096, 2) / 2 ** 20
    fv = M.kv_bytes(M.kv_tokens_per_layer(611, 323, 32, 2), 4096, 2) / 2 ** 20
    assert full == pytest.approx(305.5, rel=1e-12)
    assert fv / full == pytest.approx(0.5581, abs=1e-3)
