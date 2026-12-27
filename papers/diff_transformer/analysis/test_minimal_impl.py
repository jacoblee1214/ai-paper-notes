"""Differential Transformer 최소 구현의 성질 시험. 학습 없음, 무작위 초기화, float64, CPU, 시드 고정.

실행: python3 -m pytest analysis/test_minimal_impl.py -q
"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimal_impl import (  # noqa: E402
    DiffAttention, StdAttention, attn_core_flops, attn_param_count, common_mode_ratio, diff_attention, diff_maps,
    diff_v2, flash_attn_ref, flash_diff_1, flash_diff_2, kv_cache_elems_per_token, lambda_init_fn, layer_flops,
    model_param_count, negative_mass, rms_norm, softmax_attention, softmax_map,
)

torch.set_default_dtype(torch.float64)


def qkv(B=2, H=3, N=37, d=8, dv=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    return r(B, H, N, d), r(B, H, N, d), r(B, H, N, d), r(B, H, N, d), r(B, H, N, dv)


# ---------------------------------------------------------------------------
# 1. 지도의 성질: 행 합, 특수한 lambda
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lam", [0.0, 0.2, 0.5, 0.8, 1.0, 1.7, -0.3])
@pytest.mark.parametrize("causal", [True, False])
def test_row_sum_is_one_minus_lambda(lam, causal):
    q1, k1, q2, k2, _ = qkv(seed=1)
    a, _, _ = diff_maps(q1, k1, q2, k2, lam, causal)
    assert torch.allclose(a.sum(-1), torch.full(a.shape[:-1], 1 - lam), atol=1e-12)


def test_first_token_only_sees_itself():
    """인과 마스크에서 첫 행은 두 softmax가 모두 1이라 차분 가중치가 1 - lambda이고 출력은 (1 - lambda) v_0이다."""
    q1, k1, q2, k2, v = qkv(seed=2)
    lam = 0.37
    a, _, _ = diff_maps(q1, k1, q2, k2, lam)
    assert torch.allclose(a[..., 0, 0], torch.tensor(1 - lam))
    assert torch.allclose(diff_attention(q1, k1, q2, k2, v, lam)[..., 0, :], (1 - lam) * v[..., 0, :])


@pytest.mark.parametrize("N,d,dv", [(1, 4, 8), (16, 8, 16), (64, 16, 32), (200, 32, 64)])
def test_lambda_zero_is_standard_attention_with_half_dim_qk(N, d, dv):
    """lambda = 0이면 두 번째 지도가 사라져 qk 차원 d(2d의 절반), v 차원 2d인 표준 attention이 된다."""
    q1, k1, q2, k2, v = qkv(N=N, d=d, dv=dv, seed=N)
    assert torch.allclose(diff_attention(q1, k1, q2, k2, v, 0.0), softmax_attention(q1, k1, v), atol=1e-12)


def test_lambda_zero_module_matches_standard_attention_on_first_chunks():
    torch.manual_seed(0)
    m = DiffAttention(32, 2, layer=3).double()
    m.set_lambda(0.0)
    assert abs(m.lambda_full().item()) < 1e-12
    x = torch.randn(2, 20, 32)
    q1, k1, _, _, v = m.split(x)
    assert torch.allclose(m.heads_raw(x), softmax_attention(q1, k1, v), atol=1e-12)


def test_identical_maps_and_lambda_one_give_zero():
    q1, k1, _, _, v = qkv(seed=4)
    assert torch.allclose(diff_attention(q1, k1, q1, k1, v, 1.0), torch.zeros_like(v), atol=1e-14)


def test_identical_maps_module_lambda_one_gives_zero():
    torch.manual_seed(1)
    m = DiffAttention(32, 2, layer=2).double()
    with torch.no_grad():
        wq = m.wq.weight.view(2, 2, 8, 32)
        wk = m.wk.weight.view(2, 2, 8, 32)
        wq[:, 1] = wq[:, 0]
        wk[:, 1] = wk[:, 0]
    m.set_lambda(1.0)
    assert m.heads_raw(torch.randn(1, 16, 32)).abs().max().item() < 1e-12


def test_identical_maps_scale_output_by_one_minus_lambda():
    q1, k1, _, _, v = qkv(seed=5)
    lam = 0.6
    assert torch.allclose(diff_attention(q1, k1, q1, k1, v, lam), (1 - lam) * softmax_attention(q1, k1, v), atol=1e-12)


def test_generic_difference_has_negative_entries_but_lambda_zero_does_not():
    q1, k1, q2, k2, _ = qkv(seed=6)
    a, _, _ = diff_maps(q1, k1, q2, k2, 0.8)
    assert float(negative_mass(a).max()) > 0
    a0, _, _ = diff_maps(q1, k1, q2, k2, 0.0)
    assert float(negative_mass(a0).max()) == 0


# ---------------------------------------------------------------------------
# 2. lambda 재매개변수화와 초기값
# ---------------------------------------------------------------------------
def test_lambda_init_schedule():
    assert lambda_init_fn(1) == pytest.approx(0.2)
    vals = [lambda_init_fn(l) for l in range(1, 41)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    assert vals[-1] < 0.8 and vals[-1] > 0.79999
    assert lambda_init_fn(2) == pytest.approx(0.8 - 0.6 * math.exp(-0.3))


def test_lambda_equals_init_when_vectors_zero_and_is_one_scalar_per_layer():
    m = DiffAttention(64, 4, layer=5)
    with torch.no_grad():
        for p in (m.lq1, m.lk1, m.lq2, m.lk2):
            p.zero_()
    assert m.lambda_full().item() == pytest.approx(m.lambda_init)
    assert m.lambda_full().dim() == 0  # head마다가 아니라 층마다 스칼라 하나(논문 2.1절)


def test_set_lambda_reaches_target():
    m = DiffAttention(32, 2, layer=4)
    for t in (0.0, 0.3, 0.9, 1.4):
        m.set_lambda(t)
        assert m.lambda_full().item() == pytest.approx(t, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. 모듈 구조: 논문 식 (3)의 head별 정의와 일치, 인과성
# ---------------------------------------------------------------------------
def test_module_matches_per_head_definition_with_paper_weights():
    """W_i^Q in R^{d_model x 2d}를 열로 잘라 head마다 따로 식 (1), (3)을 계산한 것과 모듈이 같다."""
    torch.manual_seed(2)
    d_model, h = 48, 3
    d = d_model // (2 * h)
    m = DiffAttention(d_model, h, layer=2).double()
    x = torch.randn(2, 25, d_model)
    lam, init = m.lambda_full(), m.lambda_init
    WQ, WK, WV = (w.weight.T for w in (m.wq, m.wk, m.wv))  # (d_model, d_model), x @ W
    heads = []
    for i in range(h):
        sl = slice(i * 2 * d, (i + 1) * 2 * d)
        Q, K, V = x @ WQ[:, sl], x @ WK[:, sl], x @ WV[:, sl]
        o = diff_attention(Q[..., :d], K[..., :d], Q[..., d:], K[..., d:], V, lam)
        heads.append((1 - init) * rms_norm(o, m.norm_weight, m.eps))
    ref = torch.cat(heads, -1) @ m.wo.weight.T
    assert torch.allclose(m(x), ref, atol=1e-12)


def test_module_is_causal():
    torch.manual_seed(3)
    m = DiffAttention(32, 2).double()
    x = torch.randn(1, 30, 32)
    y1 = m(x)
    x2 = x.clone()
    x2[:, 17:] = torch.randn(1, 13, 32)
    y2 = m(x2)
    assert torch.allclose(y1[:, :17], y2[:, :17], atol=1e-12) and not torch.allclose(y1[:, 17:], y2[:, 17:])


def test_head_norm_removes_the_one_minus_lambda_row_sum_scale():
    """RMSNorm은 입력의 전체 배율을 지운다(eps = 0이면 정확히). 그래서 (1 - lambda)의 행 합 축소는 정규화 뒤에 남지 않는다."""
    o = torch.randn(2, 3, 20, 16)
    for c in (0.01, 0.4, 7.0):
        assert torch.allclose(rms_norm(c * o, None, 0.0), rms_norm(o, None, 0.0), atol=1e-12)


# ---------------------------------------------------------------------------
# 4. 파라미터 수와 산술
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("d_model,h", [(32, 2), (64, 4), (128, 4), (256, 8)])
def test_param_count_matches_standard_with_double_heads(d_model, h):
    diff, std = DiffAttention(d_model, h), StdAttention(d_model, 2 * h)
    n_diff, n_std = sum(p.numel() for p in diff.parameters()), sum(p.numel() for p in std.parameters())
    d = d_model // (2 * h)
    proj = lambda m: sum(p.numel() for n, p in m.named_parameters() if n.startswith("w"))
    assert proj(diff) == proj(std) == 4 * d_model ** 2          # 투영 파라미터는 정확히 같다
    assert n_diff - n_std == 4 * d + 2 * d                        # lambda 4d + 정규화 2d만 더 든다
    assert n_diff == attn_param_count(d_model, "diff", d) and n_std == attn_param_count(d_model, "std")


def test_heads_halved_with_same_total_width():
    """Table 6 행 2: Transformer를 head 8개 d=256으로 바꿔도 파라미터는 같다."""
    a, b = StdAttention(256, 16), StdAttention(256, 8)
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())


def test_paper_table10_sizes_match_nominal():
    """부록 E Table 10 구성(FFN = 8/3 d_model, 어휘 100,288, 임베딩 공유)이 이름 크기와 1.5% 안에서 맞는다."""
    for name, d_model, L, nominal in [("830M", 1536, 24, 0.83e9), ("1.4B", 2048, 24, 1.4e9), ("2.8B", 2560, 32, 2.8e9),
                                      ("6.8B", 4096, 32, 6.8e9), ("13.1B", 5120, 40, 13.1e9)]:
        ffn = round(8 * d_model / 3)
        n = model_param_count(d_model, L, ffn, 100288, "std", 128)
        assert abs(n / nominal - 1) < 0.015, (name, n)


def test_paper_section31_3b_config_is_larger_than_stated_2p8b():
    """3.1절 구성(hidden 3072, 28층, FFN 8192, 어휘 100,288)은 계산상 약 3.5B(임베딩 포함)이고 본문의 '약 2.8B'와 다르다."""
    n = model_param_count(3072, 28, 8192, 100288, "diff", 128)
    non_emb = n - 100288 * 3072
    assert 3.4e9 < n < 3.6e9 and 3.1e9 < non_emb < 3.25e9


def test_kv_cache_same_as_standard():
    assert kv_cache_elems_per_token(3072, "diff") == kv_cache_elems_per_token(3072, "std") == 2 * 3072
    # diff: K = 2h heads x d, V = h heads x 2d. 표준: K = V = (d_model/d) heads x d
    d_model, h, d = 3072, 12, 128
    assert 2 * h * d + h * 2 * d == 2 * d_model


def test_attention_core_flops_ratios():
    n, dm = 2048, 3072
    std = attn_core_flops(n, dm, "std")
    assert attn_core_flops(n, dm, "diff_direct") == std
    assert attn_core_flops(n, dm, "flash1") == pytest.approx(1.5 * std)
    assert attn_core_flops(n, dm, "flash2") == pytest.approx(2.0 * std)


def test_layer_flops_flash1_increase_is_small_at_2k():
    """3B 구성, 길이 2K: attention 행렬곱이 1.5배여도 층 전체 FLOPs는 5% 안팎만 는다."""
    r = layer_flops(2048, 3072, 8192, "flash1") / layer_flops(2048, 3072, 8192, "std")
    assert 1.03 < r < 1.07


# ---------------------------------------------------------------------------
# 5. FlashAttention 호환 분해
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N,block", [(1, 8), (17, 8), (64, 64), (100, 16), (130, 33)])
@pytest.mark.parametrize("causal", [True, False])
def test_flash_reference_equals_direct_softmax(N, block, causal):
    q1, k1, _, _, v = qkv(N=N, seed=N)
    assert torch.allclose(flash_attn_ref(q1, k1, v, causal, block), softmax_attention(q1, k1, v, causal), atol=1e-12)


@pytest.mark.parametrize("N,block", [(1, 8), (33, 8), (96, 32), (200, 64)])
@pytest.mark.parametrize("lam", [0.0, 0.35, 0.8, 1.2])
def test_flash_diff_decompositions_equal_direct(N, block, lam):
    q1, k1, q2, k2, v = qkv(N=N, d=8, dv=16, seed=N + 7)
    direct = diff_attention(q1, k1, q2, k2, v, lam)
    f1 = flash_diff_1(q1, k1, q2, k2, v, lam)
    f2 = flash_diff_2(q1, k1, q2, k2, v, lam)
    assert torch.allclose(direct, f1, atol=1e-11) and torch.allclose(direct, f2, atol=1e-11)


def test_flash_diff_with_tiled_kernel_equals_direct():
    """분해에 타일 커널(block 16)을 넣어도 직접 계산과 같다."""
    q1, k1, q2, k2, v = qkv(N=70, seed=9)
    lam = 0.55
    out = flash_attn_ref(q1, k1, v, True, 16) - lam * flash_attn_ref(q2, k2, v, True, 16)
    assert torch.allclose(out, diff_attention(q1, k1, q2, k2, v, lam), atol=1e-11)


# ---------------------------------------------------------------------------
# 6. 부록 G: 기울기 식
# ---------------------------------------------------------------------------
def test_appendix_g_gradient_formula_for_wq1_and_wq2():
    """부록 G 식 (7): dL/dW^Q1 = (1/sqrt d) X^T [A1 o (G V^T - ((A1 o (G V^T)) J))] K1, dL/dW^Q2는 -lambda 배.
    여기서 G = dL/d(head 출력). head 하나, 정규화 없음, 마스크 없음. autograd와 비교한다(가중치 갱신 없음)."""
    g = torch.Generator().manual_seed(11)
    r = lambda *s: torch.randn(*s, generator=g)
    N, dm, d = 12, 10, 4
    X = r(N, dm)
    WQ1, WQ2, WK1, WK2 = (r(dm, d).requires_grad_() for _ in range(4))
    WV = r(dm, 2 * d)
    lam = 0.45
    G = r(N, 2 * d)  # dL/dO for L = sum(O * G), O = (A1 - lam A2) V
    Q1, Q2, K1, K2, V = X @ WQ1, X @ WQ2, X @ WK1, X @ WK2, X @ WV
    A1 = torch.softmax(Q1 @ K1.T / math.sqrt(d), -1)
    A2 = torch.softmax(Q2 @ K2.T / math.sqrt(d), -1)
    ((A1 - lam * A2) @ V * G).sum().backward()
    J = torch.ones(N, N)

    def formula(A, K):
        T = G @ V.T
        return X.T @ (A * (T - (A * T) @ J)) @ K / math.sqrt(d)

    assert torch.allclose(WQ1.grad, formula(A1.detach(), K1.detach()), atol=1e-10)
    assert torch.allclose(WQ2.grad, -lam * formula(A2.detach(), K2.detach()), atol=1e-10)


# ---------------------------------------------------------------------------
# 7. "잡음 상쇄"의 닫힌 식(공통 잡음 모형). 학습된 모델이 이렇게 동작한다는 증거는 아니다.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N,s,delta", [(20, 3, 2.0), (50, 49, 4.0), (8, 0, 1.0)])
def test_common_mode_noise_cancels_exactly_at_lambda_equals_ratio(N, s, delta):
    g = torch.Generator().manual_seed(N)
    z = torch.randn(N, generator=g)
    w = torch.exp(z)
    z1 = z.clone(); z1[s] += delta                       # 지도 1: 공통 잡음 + 위치 s의 신호
    A1, A2 = torch.softmax(z1, 0), torch.softmax(z, 0)
    r = common_mode_ratio(w, s, delta)
    noise = torch.arange(N) != s
    assert torch.allclose(A1[noise] / A2[noise], torch.full((N - 1,), r), atol=1e-12)   # 비는 j에 무관
    d = A1 - r * A2
    assert float(d[noise].abs().max()) < 1e-14          # lambda = r이면 잡음 위치가 정확히 0
    assert float(d[s]) > 0                               # 신호 위치는 양수로 남는다
    assert float(A1[s]) > float(A2[s])


def test_independent_noise_is_not_cancelled_correlation_formula():
    """잡음 벡터 u1, u2(단위 노름)의 상관이 rho이면 |u1 - lam u2|^2 = 1 + lam^2 - 2 lam rho.
    rho = 1이면 (1 - lam)^2로 줄고, rho = 0이면 1 + lam^2로 오히려 커지며, rho = -1이면 (1 + lam)^2이다."""
    lam = 0.8
    u1 = torch.tensor([1.0, 0.0])
    for rho in (1.0, 0.0, -1.0, 0.5):
        u2 = torch.tensor([rho, math.sqrt(1 - rho * rho)])
        assert float(((u1 - lam * u2) ** 2).sum()) == pytest.approx(1 + lam ** 2 - 2 * lam * rho, abs=1e-12)
    assert 1 + lam ** 2 > 1  # 독립 잡음에서는 상쇄가 아니라 증폭


# ---------------------------------------------------------------------------
# 8. 후속 DIFF V2의 연산(참고)
# ---------------------------------------------------------------------------
def test_diff_v2_row_sum_is_one_minus_sigmoid_and_positive():
    g = torch.Generator().manual_seed(21)
    B, h, N, d = 2, 3, 24, 8
    q = torch.randn(B, 2 * h, N, d, generator=g)
    k, v = torch.randn(B, h, N, d, generator=g), torch.ones(B, h, N, d)
    lam = torch.randn(B, h, N, 1, generator=g)
    out = diff_v2(q, k, v, lam)
    # v = 1이면 출력은 행 합 1 - sigmoid(lam) 이고 (0, 1) 안이다(V1과 달리 lambda가 1을 넘을 수 없다)
    assert torch.allclose(out, (1 - torch.sigmoid(lam)).expand_as(out), atol=1e-12)
    assert float(out.min()) > 0 and float(out.max()) < 1


# ---------------------------------------------------------------------------
# 9. 공식 코드 정적 대조(04 D3): GQA를 쓰면 naive 경로와 flash 경로의 K 덩이 대응이 다르다
# ---------------------------------------------------------------------------
def test_official_paths_agree_without_gqa():
    from minimal_impl import gqa_key_chunk_index as idx
    assert idx(8, 8, "naive") == idx(8, 8, "flash") == [(2 * i, 2 * i + 1) for i in range(8)]


def test_official_naive_gqa_path_gives_both_maps_the_same_keys():
    from minimal_impl import gqa_key_chunk_index as idx
    pairs = idx(8, 4, "naive")                      # example.py의 GQA 구성(8 head, 4 kv head)
    assert all(a == b for a, b in pairs)             # naive 경로: K1 = K2
    assert all(a != b for a, b in idx(8, 4, "flash"))  # flash 경로: K1 != K2
    assert idx(8, 4, "naive") != idx(8, 4, "flash")
