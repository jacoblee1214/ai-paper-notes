"""minimal_impl.py 검증. 학습 없음. 무작위 초기화 모듈(d_model <= 64, 길이 <= 64, 배치 <= 4)의 순전파 성질만 본다.
실행: python3 -m pytest analysis -q
"""
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import minimal_impl as m

torch.set_grad_enabled(False)


def seed(s=0):
    torch.manual_seed(s)


# ---------------------------------------------------------------- 식 (1)
@pytest.mark.parametrize("dk", [4, 16, 64])
def test_sdpa_matches_torch(dk):
    seed()
    q, k, v = torch.randn(2, 3, 7, dk), torch.randn(2, 3, 9, dk), torch.randn(2, 3, 9, 11)
    out, p = m.scaled_dot_product_attention(q, k, v)
    ref = F.scaled_dot_product_attention(q, k, v)  # 기본 scale = 1/sqrt(dk)
    assert torch.allclose(out, ref, atol=1e-6)
    assert torch.allclose(p.sum(-1), torch.ones(2, 3, 7), atol=1e-6)


def test_sdpa_mask_matches_torch_and_unscaled_differs():
    seed()
    q, k, v = torch.randn(1, 2, 8, 16), torch.randn(1, 2, 8, 16), torch.randn(1, 2, 8, 16)
    mask = m.causal_mask(8)
    out, _ = m.scaled_dot_product_attention(q, k, v, mask)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, attn_mask=mask), atol=1e-6)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-6)
    out_un, _ = m.scaled_dot_product_attention(q, k, v, mask, scale=False)
    assert not torch.allclose(out, out_un, atol=1e-3)  # 1/sqrt(dk)는 값을 바꾼다


def test_scale_is_softmax_temperature():
    """1/sqrt(d_k)로 나눈 softmax는 온도 sqrt(d_k)의 softmax와 같다(식 (1)의 해석)."""
    seed()
    s = torch.randn(5, 12) * 3
    dk = 64
    assert torch.allclose(torch.softmax(s / math.sqrt(dk), -1), torch.softmax(s / 8.0, -1))


def test_output_in_convex_hull_of_values():
    """각 출력 행은 V 행들의 볼록 결합이므로 열별로 V의 최소~최대 사이."""
    seed()
    q, k, v = torch.randn(6, 8), torch.randn(10, 8), torch.randn(10, 5)
    out, p = m.scaled_dot_product_attention(q, k, v)
    assert (p >= 0).all()
    assert (out <= v.max(0).values + 1e-6).all() and (out >= v.min(0).values - 1e-6).all()


# ---------------------------------------------------------------- 다중 머리
@pytest.mark.parametrize("bias", [False, True])
def test_mha_matches_nn_multihead_attention(bias):
    seed()
    d, h = 32, 4
    mine = m.MultiHeadAttention(d, h, bias=bias)
    ref = nn.MultiheadAttention(d, h, bias=bias, batch_first=True)
    ref.in_proj_weight.copy_(torch.cat([mine.w_q.weight, mine.w_k.weight, mine.w_v.weight]))
    ref.out_proj.weight.copy_(mine.w_o.weight)
    if bias:
        ref.in_proj_bias.copy_(torch.cat([mine.w_q.bias, mine.w_k.bias, mine.w_v.bias]))
        ref.out_proj.bias.copy_(mine.w_o.bias)
    q, k, v = torch.randn(2, 6, d), torch.randn(2, 9, d), torch.randn(2, 9, d)
    out, p = mine(q, k, v, return_weights=True)
    ref_out, ref_p = ref(q, k, v, need_weights=True, average_attn_weights=False)
    assert torch.allclose(out, ref_out, atol=1e-5)
    assert torch.allclose(p, ref_p, atol=1e-6)
    # 가려진 경우: nn은 True = 가림, 우리는 True = 봄
    x = torch.randn(2, 6, d)
    mask = m.causal_mask(6)
    assert torch.allclose(mine(x, x, x, mask), ref(x, x, x, attn_mask=~mask, need_weights=False)[0], atol=1e-5)


def test_mha_is_concat_of_independent_heads():
    """Concat(head_1..head_h) W^O 를 머리별 행렬(논문 방향)로 따로 계산한 것과 비교. 또 W^O 블록별 합과 같다."""
    seed()
    d, h = 32, 4
    mha = m.MultiHeadAttention(d, h)
    q, k, v = torch.randn(1, 5, d), torch.randn(1, 7, d), torch.randn(1, 7, d)
    heads, summed = [], 0
    for i in range(h):
        Wq, Wk, Wv, Wo = mha.head_weights(i)
        assert Wq.shape == (d, d // h) and Wv.shape == (d, d // h) and Wo.shape == (d // h, d)
        head, _ = m.scaled_dot_product_attention(q @ Wq, k @ Wk, v @ Wv)
        heads.append(head)
        summed = summed + head @ Wo
    WO = torch.cat([mha.head_weights(i)[3] for i in range(h)])  # (h*dv, d_model)
    assert torch.allclose(torch.cat(heads, -1) @ WO, mha(q, k, v), atol=1e-6)
    assert torch.allclose(summed, mha(q, k, v), atol=1e-6)  # 연결 후 투영 = 머리별 투영의 합


def test_multihead_parameter_equivalence_hdk_eq_dmodel():
    """h * d_k = d_model 이면 h에 관계없이 attention 파라미터 수가 같다(4 d_model^2)."""
    d = 64
    counts = {h: sum(p.numel() for p in m.MultiHeadAttention(d, h).parameters()) for h in (1, 2, 4, 8, 16)}
    assert set(counts.values()) == {4 * d * d}
    assert m.attention_params(d, 8, 8, 8) == 4 * d * d


def test_single_head_is_special_case_rank():
    """머리 하나의 Q K^T 쌍선형 형식은 rank <= d_model, 머리 h개 각각은 rank <= d_k = d_model/h."""
    seed()
    d, h = 64, 8
    mha = m.MultiHeadAttention(d, h)
    for i in range(h):
        Wq, Wk, _, _ = mha.head_weights(i)
        assert torch.linalg.matrix_rank(Wq @ Wk.T) == d // h


# ---------------------------------------------------------------- 가려진 self-attention
def test_causal_future_invariance():
    seed()
    model = m.Transformer(50, d_model=32, h=4, d_ff=64, n_layers=2, max_len=32).eval()
    src = torch.randint(0, 50, (2, 9))
    tgt = torch.randint(0, 50, (2, 12))
    mem = model.encode(src)
    out = model.decode(tgt, mem)
    t = 5
    tgt2 = tgt.clone()
    tgt2[:, t + 1:] = torch.randint(0, 50, (2, 12 - t - 1))  # 미래 토큰만 바꿈
    out2 = model.decode(tgt2, mem)
    assert torch.allclose(out[:, : t + 1], out2[:, : t + 1], atol=1e-6)  # 위치 <= t 출력은 불변
    assert not torch.allclose(out[:, t + 1:], out2[:, t + 1:], atol=1e-3)
    # 과거를 바꾸면 미래 출력이 바뀐다
    tgt3 = tgt.clone()
    tgt3[:, 0] = (tgt3[:, 0] + 1) % 50
    assert not torch.allclose(model.decode(tgt3, mem)[:, 1:], out[:, 1:], atol=1e-3)


def test_unmasked_attention_leaks_future():
    """마스크가 없으면 미래가 샌다(마스크가 하는 일의 반대 확인)."""
    seed()
    layer = m.EncoderLayer(32, 4, 64).eval()
    x = torch.randn(1, 8, 32)
    x2 = x.clone()
    x2[:, 5:] = torch.randn(1, 3, 32)
    assert not torch.allclose(layer(x)[:, :5], layer(x2)[:, :5], atol=1e-3)
    assert torch.allclose(layer(x, m.causal_mask(8))[:, :5], layer(x2, m.causal_mask(8))[:, :5], atol=1e-6)


# ---------------------------------------------------------------- 순열 등변성
def test_encoder_permutation_equivariance_without_pe():
    seed()
    model = m.Transformer(50, d_model=32, h=4, d_ff=64, n_layers=3, max_len=32).eval()
    src = torch.randint(0, 50, (3, 10))
    perm = torch.randperm(10)
    out = model.encode(src, use_pe=False)
    out_p = model.encode(src[:, perm], use_pe=False)
    assert torch.allclose(out[:, perm], out_p, atol=1e-5)  # enc(P x) = P enc(x)
    # PE를 켜면 깨진다
    out = model.encode(src)
    out_p = model.encode(src[:, perm])
    assert not torch.allclose(out[:, perm], out_p, atol=1e-3)


def test_cross_attention_invariant_to_memory_order():
    """디코더의 인코더-디코더 attention은 메모리(키·값) 행 순서에 불변이다."""
    seed()
    layer = m.DecoderLayer(32, 4, 64).eval()
    x, mem = torch.randn(2, 6, 32), torch.randn(2, 9, 32)
    perm = torch.randperm(9)
    assert torch.allclose(layer(x, mem, m.causal_mask(6)), layer(x, mem[:, perm], m.causal_mask(6)), atol=1e-5)


# ---------------------------------------------------------------- 위치 인코딩
def test_pe_definition():
    d = 16
    pe = m.sinusoidal_pe(50, d, torch.float64)
    p, i = 7, 3
    assert pe[p, 2 * i].item() == pytest.approx(math.sin(p / 10000 ** (2 * i / d)))
    assert pe[p, 2 * i + 1].item() == pytest.approx(math.cos(p / 10000 ** (2 * i / d)))
    assert torch.allclose(pe[0], torch.tensor([0.0, 1.0] * (d // 2), dtype=torch.float64))
    # 파장: 2*pi (i=0)에서 10000 * 2*pi 쪽으로 기하급수
    w = m.pe_frequencies(512)
    assert (2 * math.pi / w[0]).item() == pytest.approx(2 * math.pi)
    assert (2 * math.pi / w[-1]).item() == pytest.approx(2 * math.pi * 10000 ** (510 / 512))


@pytest.mark.parametrize("k", [1, 5, 37, -3])
def test_pe_shift_matrix(k):
    """PE(pos+k) = M_k PE(pos): 모든 pos에서, pos와 무관한 M_k."""
    d, L = 64, 300
    pe = m.sinusoidal_pe(L, d, torch.float64)
    M = m.shift_matrix(k, d)
    lo, hi = max(0, -k), min(L, L - k)
    pos = torch.arange(lo, hi)
    assert torch.allclose(pe[pos + k], pe[pos] @ M.T, atol=1e-10)


def test_shift_matrix_group_and_orthogonality():
    d = 64
    M = m.shift_matrix
    assert torch.allclose(M(4, d) @ M(9, d), M(13, d), atol=1e-12)
    assert torch.allclose(M(5, d).T, M(-5, d), atol=1e-12)
    assert torch.allclose(M(5, d) @ M(5, d).T, torch.eye(d, dtype=torch.float64), atol=1e-12)
    assert torch.linalg.det(M(11, d)).item() == pytest.approx(1.0, abs=1e-9)
    assert torch.allclose(M(0, d), torch.eye(d, dtype=torch.float64))


def test_pe_dot_product_depends_only_on_offset_and_is_symmetric():
    """PE(p)·PE(p+k) = sum_i cos(w_i k): p에 무관, k의 부호에도 무관(방향을 못 구분)."""
    d, L = 64, 400
    pe = m.sinusoidal_pe(L, d, torch.float64)
    w = m.pe_frequencies(d)
    for k in (1, 7, 50):
        dots = (pe[: L - k] * pe[k:]).sum(-1)
        assert torch.allclose(dots, torch.cos(k * w).sum().expand_as(dots), atol=1e-10)
    p, k = 120, 13
    assert (pe[p] @ pe[p + k]).item() == pytest.approx((pe[p] @ pe[p - k]).item())


def test_relative_attention_needs_commuting_bilinear_form():
    """선형 이동 성질은 필요조건일 뿐이다. PE(p)^T A PE(p+k)가 p에 무관하려면 A가 (sin, cos) 쌍별 aI + bJ 꼴이어야 한다."""
    torch.manual_seed(0)
    d, L, k = 32, 200, 6
    pe = m.sinusoidal_pe(L, d, torch.float64)
    A_rand = torch.randn(d, d, dtype=torch.float64)
    A = torch.zeros(d, d, dtype=torch.float64)
    a, b = torch.randn(d // 2, dtype=torch.float64), torch.randn(d // 2, dtype=torch.float64)
    for i in range(d // 2):
        A[2 * i:2 * i + 2, 2 * i:2 * i + 2] = torch.tensor([[a[i], b[i]], [-b[i], a[i]]])
    s_struct = ((pe[: L - k] @ A) * pe[k:]).sum(-1)
    s_rand = ((pe[: L - k] @ A_rand) * pe[k:]).sum(-1)
    assert s_struct.std().item() < 1e-10  # p 무관
    assert s_rand.std().item() > 0.1  # p 의존
    # 그 값은 sum_i (a_i cos(w_i k) - b_i sin(w_i k)): 닫힌 식과 일치
    w = m.pe_frequencies(d)
    assert s_struct[0].item() == pytest.approx((a * torch.cos(k * w) - b * torch.sin(k * w)).sum().item(), abs=1e-9)


# ---------------------------------------------------------------- Post-LN
def test_post_ln_placement_encoder_layer():
    """층 출력 = LN2(y + FFN(y)), y = LN1(x + Attn(x)) (§3.1: LayerNorm(x + Sublayer(x)))."""
    seed()
    d = 32
    layer = m.EncoderLayer(d, 4, 64).eval()
    x = torch.randn(2, 7, d) * 3 + 1.0
    y = F.layer_norm(x + layer.attn(x, x, x), (d,), layer.norm1.weight, layer.norm1.bias, layer.norm1.eps)
    z = F.layer_norm(y + layer.ffn(y), (d,), layer.norm2.weight, layer.norm2.bias, layer.norm2.eps)
    assert torch.allclose(layer(x), z, atol=1e-6)
    # Post-LN 출력은 토큰마다 평균 0, 분산 1 (LN 이득 1, 편향 0)
    assert layer(x).mean(-1).abs().max() < 1e-5
    assert torch.allclose(layer(x).var(-1, unbiased=False), torch.ones(2, 7), atol=1e-3)
    # Pre-LN(대조)은 다르다
    pre = m.EncoderLayer(d, 4, 64, norm_first=True).eval()
    pre.load_state_dict(layer.state_dict())
    assert not torch.allclose(pre(x), layer(x), atol=1e-3)
    assert not torch.allclose(pre(x).var(-1, unbiased=False), torch.ones(2, 7), atol=1e-2)


def test_post_ln_placement_decoder_layer():
    seed()
    d = 32
    layer = m.DecoderLayer(d, 4, 64).eval()
    x, mem = torch.randn(2, 6, d), torch.randn(2, 9, d)
    mask = m.causal_mask(6)
    ln = lambda n, t: F.layer_norm(t, (d,), n.weight, n.bias, n.eps)
    a = ln(layer.norm1, x + layer.self_attn(x, x, x, mask))
    b = ln(layer.norm2, a + layer.cross_attn(a, mem, mem))
    c = ln(layer.norm3, b + layer.ffn(b))
    assert torch.allclose(layer(x, mem, mask), c, atol=1e-6)


# ---------------------------------------------------------------- §3.4 가중치 공유
def test_weight_tying_shape_identity_and_unscaled_projection():
    seed()
    V, d = 60, 32
    model = m.Transformer(V, d_model=d, h=4, d_ff=64, n_layers=2, max_len=16).eval()
    assert model.src_embed is model.tgt_embed and model.out_proj is None
    assert model.src_embed.weight is model.tgt_embed.weight and model.src_embed.weight.shape == (V, d)
    names = [n for n, _ in model.named_parameters()]
    assert sum("embed" in n for n in names) == 1  # 파라미터로는 한 번만 센다
    src, tgt = torch.randint(0, V, (2, 7)), torch.randint(0, V, (2, 5))
    h = model.decode(tgt, model.encode(src))
    E = model.src_embed.weight
    assert torch.allclose(model(src, tgt), h @ E.T, atol=1e-6)  # 선형 변환 = 임베딩 행렬의 전치
    assert not torch.allclose(model(src, tgt), h @ (math.sqrt(d) * E).T, atol=1e-3)  # sqrt(d)는 입력 쪽에만
    # 입력 임베딩에는 sqrt(d_model) 배: PE를 빼면 E[tokens] * sqrt(d)
    assert torch.allclose(model.embed(model.src_embed, src, use_pe=False), E[src] * math.sqrt(d), atol=1e-6)
    # 공유하지 않으면 세 행렬
    untied = m.Transformer(V, d_model=d, h=4, d_ff=64, n_layers=2, max_len=16, tie=False)
    assert untied.src_embed is not untied.tgt_embed and untied.out_proj.weight.shape == (V, d)


def test_init_makes_scaled_embedding_unit_variance():
    seed()
    model = m.Transformer(2000, d_model=64, h=4, d_ff=64, n_layers=1)
    x = model.embed(model.src_embed, torch.arange(2000)[None], use_pe=False)
    assert x.var().item() == pytest.approx(1.0, rel=0.1)


# ---------------------------------------------------------------- 파라미터 수
@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("cfg", [dict(d_model=32, h=4, d_ff=64, n_layers=2), dict(d_model=48, h=6, d_ff=96, n_layers=3)])
def test_param_formula_matches_numel(cfg, tie):
    V = 100
    model = m.Transformer(V, max_len=16, tie=tie, **cfg)
    got = sum(p.numel() for p in model.parameters())
    want = m.count_params(cfg["d_model"], cfg["d_ff"], cfg["n_layers"], V, h=cfg["h"], tie=tie)
    assert got == want


def test_param_formula_with_unequal_dk_dv_and_bias():
    d, h, dk, dv = 32, 4, 4, 16
    att = m.MultiHeadAttention(d, h, d_k=dk, d_v=dv)
    assert sum(p.numel() for p in att.parameters()) == m.attention_params(d, h, dk, dv)
    att_b = m.MultiHeadAttention(d, h, d_k=dk, d_v=dv, bias=True)
    assert sum(p.numel() for p in att_b.parameters()) == m.attention_params(d, h, dk, dv, bias=True)


@pytest.mark.parametrize("name,kw", [("base", dict(d_model=512, h=8, d_ff=2048)), ("big", dict(d_model=1024, h=16, d_ff=4096))])
def test_param_formula_on_meta_device_base_and_big(name, kw):
    """메모리를 쓰지 않는 meta 장치에서 base·big 크기를 만들어 공식과 비교(값은 없음)."""
    V = 37000
    with torch.device("meta"):
        model = m.Transformer(V, n_layers=6, max_len=8, **kw)
    got = sum(p.numel() for p in model.parameters())
    assert got == m.count_params(kw["d_model"], kw["d_ff"], 6, V, h=kw["h"])
    lo, hi = (60e6, 70e6) if name == "base" else (200e6, 215e6)
    assert lo < got < hi


def test_paper_table3_rows_nonembedding_part():
    """Table 3의 B행(d_k 변화)은 어텐션 파라미터 식만으로 논문 값(58, 60)과 맞는다(어휘 크기 무관한 차이)."""
    base = m.count_params(512, 2048, 6, 37000)
    dk16 = m.count_params(512, 2048, 6, 37000, h=8, d_k=16, d_v=64)
    dk32 = m.count_params(512, 2048, 6, 37000, h=8, d_k=32, d_v=64)
    assert round((base - dk16) / 1e6, 1) == 7.1 and round((base - dk32) / 1e6, 1) == 4.7
    # 논문: 65 -> 58 (-7), 65 -> 60 (-5)
    assert abs((65 - 58) - (base - dk16) / 1e6) < 0.5 and abs((65 - 60) - (base - dk32) / 1e6) < 0.5


# ---------------------------------------------------------------- 전체 순전파 sanity
def test_forward_shapes_and_finite():
    seed()
    model = m.Transformer(80, d_model=32, h=4, d_ff=64, n_layers=2, max_len=32).eval()
    src, tgt = torch.randint(0, 80, (4, 11)), torch.randint(0, 80, (4, 6))
    out = model(src, tgt)
    assert out.shape == (4, 6, 80) and torch.isfinite(out).all()


def test_tied_logits_have_unit_scale_at_init():
    """Post-LN 출력(토큰당 노름 sqrt(d))에 N(0, 1/d) 임베딩 행을 내적하면 로짓 표준편차가 약 1 (우리의 정합성 설명, §3.4는 이유를 적지 않음)."""
    seed()
    V, d = 400, 64
    model = m.Transformer(V, d_model=d, h=4, d_ff=128, n_layers=2, max_len=16).eval()
    out = model(torch.randint(0, V, (4, 10)), torch.randint(0, V, (4, 8)))
    assert 0.7 < out.std().item() < 1.4
