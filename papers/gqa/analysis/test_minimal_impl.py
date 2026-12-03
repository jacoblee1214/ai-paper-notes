"""minimal_impl.py 시험. 모두 무작위 초기화 순전파(필요하면 기울기 값 한 번)이고 학습은 없다."""
import math

import pytest
import torch
import torch.nn.functional as F

import minimal_impl as M

torch.set_default_dtype(torch.float64)


def rand_x(B=2, T=9, d=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, d, generator=g)


def reference_mha(x, Wq, Wk, Wv, Wo, H):
    """head마다 따로 도는 가장 단순한 MHA. Wk, Wv는 (d, H*dh)."""
    B, T, d = x.shape
    dh = Wq.shape[1] // H
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    outs = []
    for h in range(H):
        sl = slice(h * dh, (h + 1) * dh)
        q, k, v = x @ Wq[:, sl], x @ Wk[:, sl], x @ Wv[:, sl]
        s = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
        s = s.masked_fill(~mask, float("-inf"))
        outs.append(torch.softmax(s, -1) @ v)
    return torch.cat(outs, dim=-1) @ Wo


# ------------------------------------------------ G = H는 MHA, G = 1은 MQA
@pytest.mark.parametrize("impl", ["repeat", "grouped"])
def test_G_equals_H_is_mha(impl):
    H = 8
    m = M.GQAAttention(32, H, H, seed=1)
    x = rand_x()
    y = m(x, impl=impl)
    ref = reference_mha(x, m.Wq, m.Wk, m.Wv, m.Wo, H)
    assert torch.allclose(y, ref, atol=1e-12)


@pytest.mark.parametrize("impl", ["repeat", "grouped"])
def test_G_equals_1_is_mqa(impl):
    H = 8
    m = M.GQAAttention(32, H, 1, seed=2)
    x = rand_x()
    # MQA 참조: 단일 K, V 투영을 모든 head가 쓴다 = 같은 열을 H번 타일링한 MHA
    Wk, Wv = m.Wk.repeat(1, H), m.Wv.repeat(1, H)
    ref = reference_mha(x, m.Wq, Wk, Wv, m.Wo, H)
    assert torch.allclose(m(x, impl=impl), ref, atol=1e-12)


@pytest.mark.parametrize("H,G", [(8, 8), (8, 4), (8, 2), (8, 1), (12, 3), (6, 6), (6, 1)])
def test_repeat_equals_grouped(H, G):
    m = M.GQAAttention(48, H, G, seed=3)
    x = rand_x(d=48)
    assert torch.allclose(m(x, impl="repeat"), m(x, impl="grouped"), atol=1e-12)


@pytest.mark.parametrize("H,G", [(8, 2), (8, 4)])
def test_matches_torch_sdpa(H, G):
    m = M.GQAAttention(32, H, G, seed=4)
    x = rand_x()
    q, (k, v) = m.project_q(x), m.project_kv(x)
    ref = F.scaled_dot_product_attention(q, M.repeat_kv(k, H // G), M.repeat_kv(v, H // G), is_causal=True)
    assert torch.allclose(M.attention_grouped(q, k, v), ref, atol=1e-12)


def test_repeat_kv_group_assignment():
    G, m = 3, 4
    k = torch.arange(G, dtype=torch.float64).view(1, G, 1, 1).expand(1, G, 2, 2)
    r = M.repeat_kv(k, m)
    assert r.shape == (1, G * m, 2, 2)
    for h in range(G * m):
        assert (r[0, h] == h // m).all()  # head h는 그룹 h // m


# ------------------------------------------------ 가중치 공유의 의미: 타일링 MHA와 같고, 기울기는 합
def test_gqa_equals_mha_with_tiled_kv_weights():
    H, G = 8, 2
    m = M.GQAAttention(32, H, G, seed=5)
    Wk, Wv = M.gqa_to_mha_weights(m.Wk.data, m.Wv.data, H, G)
    x = rand_x()
    ref = reference_mha(x, m.Wq, Wk, Wv, m.Wo, H)
    assert torch.allclose(m(x), ref, atol=1e-12)


def test_gqa_gradient_is_sum_of_tied_mha_gradients():
    """공유된 K 투영의 기울기 = 그 그룹에 타일링된 head들의 기울기 합 (가중치는 갱신하지 않는다)."""
    H, G = 8, 2
    m = M.GQAAttention(32, H, G, seed=6)
    x = rand_x()
    w = torch.randn(2, 9, 32, generator=torch.Generator().manual_seed(9))
    (m(x) * w).sum().backward()
    gk = m.Wk.grad.clone()
    Wk_t, Wv_t = M.gqa_to_mha_weights(m.Wk.data, m.Wv.data, H, G)
    Wk_t.requires_grad_(True)
    (reference_mha(x, m.Wq.data, Wk_t, Wv_t, m.Wo.data, H) * w).sum().backward()
    dh, mm = m.dh, H // G
    summed = Wk_t.grad.view(32, G, mm, dh).sum(dim=2).reshape(32, G * dh)
    assert torch.allclose(gk, summed, atol=1e-10)


# ------------------------------------------------ 체크포인트 변환 (§2.1)
def test_mean_pooling_is_exact_when_heads_in_group_identical():
    H, G = 8, 2
    mha = M.GQAAttention(32, H, H, seed=7)
    # 그룹 안 head의 K, V 투영을 같게 만든다 (Wk를 그룹 대표로 타일링)
    rep_k, rep_v = M.mha_to_gqa(mha.Wk.data, mha.Wv.data, H, G, "first")
    Wk, Wv = M.gqa_to_mha_weights(rep_k, rep_v, H, G)
    mha.Wk.data, mha.Wv.data = Wk.clone(), Wv.clone()
    x = rand_x()
    y0 = mha(x)
    for method in ("mean", "first"):
        g = M.make_gqa_from_mha(mha, G, method)
        assert torch.allclose(g(x), y0, atol=1e-12), method
    g_rand = M.make_gqa_from_mha(mha, G, "random", torch.Generator().manual_seed(0))
    assert not torch.allclose(g_rand(x), y0, atol=1e-3)


def test_mean_pooling_commutes_with_projection():
    """투영은 선형이라 '투영 행렬을 평균'한 K = '각 head의 K를 평균'한 것."""
    H, G = 8, 4
    mha = M.GQAAttention(32, H, H, seed=8)
    x = rand_x()
    Wk, _ = M.mha_to_gqa(mha.Wk.data, mha.Wv.data, H, G, "mean")
    k_pooled = (x @ Wk).view(2, 9, G, mha.dh)
    k_heads = (x @ mha.Wk.data).view(2, 9, G, H // G, mha.dh).mean(dim=3)
    assert torch.allclose(k_pooled, k_heads, atol=1e-12)


def test_mean_is_l2_optimal_single_head():
    """그룹 대표 하나로 head들을 가장 잘 근사(제곱오차 최소)하는 것은 평균이다. first와 random은 그보다 크다."""
    H, G = 8, 2
    d = 32
    Wk = torch.randn(d, H * 16, generator=torch.Generator().manual_seed(10))
    Wv = torch.randn(d, H * 16, generator=torch.Generator().manual_seed(11))

    def err(rep):
        full = Wk.view(d, G, H // G, 16)
        return ((full - rep.view(d, G, 1, 16)) ** 2).sum().item()

    e = {meth: err(M.mha_to_gqa(Wk, Wv, H, G, meth, torch.Generator().manual_seed(12))[0])
         for meth in ("mean", "first", "random")}
    assert e["mean"] < e["first"] and e["mean"] < e["random"]


def test_information_ordering_mean_first_random():
    """논문 §3.3의 직관 '정보가 보존되는 정도 순서'를 순전파 오차로 본다.
    head들이 공통 성분을 가진(사전학습 모델처럼 상관된) 가중치에서 MQA로 바꾼 출력의 상대 오차 평균이
    mean < first < random이어야 한다. 품질(과제 성능)이 아니라 출력 재현 오차다."""
    H, G, d, dh = 8, 1, 32, 8
    errs = {"mean": [], "first": [], "random": []}
    for seed in range(40):
        g = torch.Generator().manual_seed(100 + seed)
        mha = M.GQAAttention(d, H, H, d_head=dh, seed=seed)
        common_k = torch.randn(d, 1, dh, generator=g) / math.sqrt(d)
        common_v = torch.randn(d, 1, dh, generator=g) / math.sqrt(d)
        noise = 0.5
        mha.Wk.data = (common_k + noise * mha.Wk.data.view(d, H, dh)).reshape(d, H * dh)
        mha.Wv.data = (common_v + noise * mha.Wv.data.view(d, H, dh)).reshape(d, H * dh)
        x = rand_x(d=d, seed=seed)
        y0 = mha(x)
        for meth in errs:
            gq = M.make_gqa_from_mha(mha, G, meth, torch.Generator().manual_seed(seed))
            errs[meth].append(((gq(x) - y0).norm() / y0.norm()).item())
    mean = {k: sum(v) / len(v) for k, v in errs.items()}
    assert mean["mean"] < mean["first"] < mean["random"], mean


# ------------------------------------------------ 인과 마스크
@pytest.mark.parametrize("G", [1, 2, 8])
def test_causality(G):
    m = M.GQAAttention(32, 8, G, seed=13)
    x = rand_x()
    y1 = m(x)
    x2 = x.clone()
    x2[:, 5:] += torch.randn_like(x2[:, 5:])
    y2 = m(x2)
    assert torch.allclose(y1[:, :5], y2[:, :5], atol=1e-12)
    assert not torch.allclose(y1[:, 5:], y2[:, 5:], atol=1e-6)


def test_attention_weights_rows_sum_to_one_and_lower_triangular():
    m = M.GQAAttention(32, 8, 2, seed=14)
    x = rand_x()
    q, (k, v) = m.project_q(x), m.project_kv(x)
    s = q @ M.repeat_kv(k, 4).transpose(-1, -2) / math.sqrt(m.dh)
    s = s.masked_fill(~M._causal_mask(9, 9), float("-inf"))
    p = torch.softmax(s, -1)
    assert torch.allclose(p.sum(-1), torch.ones_like(p.sum(-1)))
    assert (p.triu(1) == 0).all()


# ------------------------------------------------ KV 캐시
@pytest.mark.parametrize("G", [1, 2, 4, 8])
@pytest.mark.parametrize("impl", ["repeat", "grouped"])
def test_cached_decode_equals_full_forward(G, impl):
    m = M.GQAAttention(32, 8, G, seed=15)
    x = rand_x()
    assert torch.allclose(m.decode(x, impl=impl), m(x, impl=impl), atol=1e-12)


@pytest.mark.parametrize("H,G", [(8, 8), (8, 4), (8, 2), (8, 1)])
def test_kv_cache_size_formula(H, G):
    m = M.GQAAttention(32, H, G, seed=16)
    x = rand_x(B=3, T=11)
    m.decode(x)
    k, v = m.last_cache
    assert k.numel() + v.numel() == M.kv_cache_elems_per_token(1, G, m.dh) * 11 * 3
    mha_elems = M.kv_cache_elems_per_token(1, H, m.dh) * 11 * 3
    assert (k.numel() + v.numel()) * (H // G) == mha_elems  # 캐시는 H/G배 줄어든다


def test_kv_cache_bytes_known_value():
    # Llama 2 7B(MHA 32층, 32 head, 128), 4096 토큰, fp16: 2 * 32 * 32 * 128 * 4096 * 2 B = 2 GiB
    assert M.kv_cache_bytes(32, 32, 128, 4096) == 2 * 1024 ** 3
    # Llama 2 70B(80층, KV head 8, 128), 4096 토큰, fp16: 1.25 GiB
    assert M.kv_cache_bytes(80, 8, 128, 4096) == 1280 * 1024 ** 2


# ------------------------------------------------ 파라미터 산술(공개 config 값)
def test_param_count_formula_matches_known_totals():
    assert M.llama_style_params(4096, 32, 32, 32, 128, 11008, 32000) == 6_738_415_616     # Llama 2 7B
    assert M.llama_style_params(8192, 80, 64, 8, 128, 28672, 32000) == 68_976_648_192     # Llama 2 70B
    assert M.llama_style_params(4096, 32, 32, 8, 128, 14336, 32000) == 7_241_732_096      # Mistral 7B
    assert M.llama_style_params(4096, 32, 32, 8, 128, 14336, 128256) == 8_030_261_248     # Llama 3 8B
    assert M.llama_style_params(8192, 80, 64, 8, 128, 28672, 128256) == 70_553_706_496    # Llama 3 70B


def test_gqa_param_saving_is_kv_projection_only():
    full = M.llama_style_params(8192, 80, 64, 64, 128, 28672, 32000)
    gqa = M.llama_style_params(8192, 80, 64, 8, 128, 28672, 32000)
    assert full - gqa == 80 * 2 * 8192 * (64 - 8) * 128


# ------------------------------------------------ 디코딩 시간 모델
def test_decode_time_ratio_limits():
    H = 64
    assert M.decode_step_time_ratio(5.0, H, H) == pytest.approx(1.0)
    assert M.decode_step_time_ratio(0.0, H, 1) == pytest.approx(1.0)          # KV 비용이 없으면 차이 없음
    assert M.decode_step_time_ratio(1e9, H, 8) == pytest.approx(8 / H, rel=1e-6)  # KV가 지배하면 G/H
    ts = [M.decode_step_time_ratio(5.9, H, G) for G in (1, 2, 4, 8, 16, 32, 64)]
    assert all(a < b for a, b in zip(ts, ts[1:]))
