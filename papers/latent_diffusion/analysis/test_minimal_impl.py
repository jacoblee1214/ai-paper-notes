"""minimal_impl.py의 성질 검사. 학습과 표본 추출은 없고, 무작위 초기화한 작은 모듈(float64, CPU)의 순전파와 닫힌 식만 쓴다."""
import math

import numpy as np
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

import minimal_impl as M

torch.set_default_dtype(torch.float64)
D, HEADS, DH = 16, 2, 8


def make_ca(ctx=12, seed=0):
    torch.manual_seed(seed)
    return M.CrossAttention(D, ctx, HEADS, DH)


def rand(*shape, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g)


# ---- B. 교차 어텐션 ----

def test_cross_attention_context_permutation_invariance():
    ca, x, c = make_ca(), rand(2, 9, D), rand(2, 5, 12, seed=2)
    perm = torch.tensor([3, 0, 4, 1, 2])
    assert torch.allclose(ca(x, c), ca(x, c[:, perm]), atol=1e-12)


def test_cross_attention_duplicating_whole_context_is_invariant_but_one_token_is_not():
    ca, x, c = make_ca(), rand(2, 9, D), rand(2, 5, 12, seed=2)
    assert torch.allclose(ca(x, c), ca(x, torch.cat([c, c], dim=1)), atol=1e-12)
    assert not torch.allclose(ca(x, c), ca(x, torch.cat([c, c[:, :1]], dim=1)), atol=1e-6)


def test_cross_attention_mask_equals_removal_and_blocks_influence():
    ca, x, c = make_ca(), rand(2, 9, D), rand(2, 5, 12, seed=2)
    mask = torch.tensor([[1, 1, 0, 1, 0]] * 2, dtype=torch.bool)
    out_masked = ca(x, c, mask=mask)
    c2 = c.clone()
    c2[:, 2] += 100.0  # 가려진 토큰을 바꿔도
    c2[:, 4] -= 50.0
    assert torch.allclose(out_masked, ca(x, c2, mask=mask), atol=1e-12)
    assert torch.allclose(out_masked, ca(x, c[:, [0, 1, 3]]), atol=1e-12)  # 토큰을 지운 것과 같다


def test_cross_attention_rows_sum_to_one_and_shape():
    ca, x, c = make_ca(), rand(2, 9, D), rand(2, 5, 12, seed=2)
    _, a = ca(x, c, return_attn=True)
    assert a.shape == (2, HEADS, 9, 5)
    assert torch.allclose(a.sum(-1), torch.ones(2, HEADS, 9))


def test_single_token_context_makes_output_independent_of_query():
    """조건이 토큰 1개(클래스 라벨, M=1)이면 softmax가 항상 1이라 교차 어텐션 출력이 x에 상관없이 같다(공간 상수)."""
    ca, c = make_ca(), rand(2, 1, 12, seed=3)
    x1, x2 = rand(2, 9, D, seed=4), rand(2, 9, D, seed=5)
    o1, a1 = ca(x1, c, return_attn=True)
    assert torch.equal(a1, torch.ones_like(a1))
    assert torch.allclose(o1, ca(x2, c), atol=1e-12)
    assert torch.allclose(o1, o1[:, :1].expand_as(o1), atol=1e-12)  # 모든 위치에서 같은 벡터


def test_two_token_context_does_depend_on_query():
    ca, c = make_ca(), rand(2, 2, 12, seed=3)
    assert not torch.allclose(ca(rand(2, 9, D, seed=4), c), ca(rand(2, 9, D, seed=5), c), atol=1e-6)


def test_no_context_is_self_attention():
    torch.manual_seed(0)
    ca = M.CrossAttention(D, None, HEADS, DH)
    x = rand(2, 9, D)
    assert torch.equal(ca(x, None), ca(x, x))


def test_context_length_is_free_and_params_do_not_depend_on_it():
    ca, x = make_ca(), rand(1, 9, D)
    for m in (1, 5, 77):
        assert ca(x, rand(1, m, 12, seed=m)).shape == (1, 9, D)
    assert sum(p.numel() for p in ca.parameters()) == 3 * D * 0 + (D * HEADS * DH + 2 * 12 * HEADS * DH + HEADS * DH * D + D)


def test_cross_attention_macs_scale_as_n_times_m():
    """점수와 가중합 MAC은 2 N M inner. FlopCounterMode의 bmm 항과 일치."""
    ca, x = make_ca(), rand(1, 9, D)
    for m in (1, 2, 5, 77):
        c = rand(1, m, 12, seed=m)
        with FlopCounterMode(display=False) as fc:
            ca(x, c)
        inner = HEADS * DH
        macs = D * inner * 9 + 2 * 12 * inner * m + 2 * 9 * m * inner + inner * D * 9
        if m == 1:  # einsum이 원소곱으로 퇴화해 FlopCounterMode가 두 항 중 하나를 세지 않는다(산술은 그대로 2 N M inner)
            macs -= 9 * m * inner
        assert fc.get_total_flops() == 2 * macs


def test_spatial_transformer_is_identity_at_zero_init_whatever_the_context():
    torch.manual_seed(0)
    st = M.SpatialTransformer(16, 2, 8, depth=2, context_dim=12, groups=2)
    x = rand(2, 16, 4, 4)
    for s in (1, 2, 3):
        assert torch.equal(st(x, rand(2, 5, 12, seed=s)), x)
    st_uncond = M.SpatialTransformer(16, 2, 8, depth=2, context_dim=None, groups=2)  # 무조건 모델: context_dim 없음
    assert torch.equal(st_uncond(x, None), x)


def test_first_gradient_of_zero_initialised_transformer_reaches_only_proj_out():
    """가중치 갱신 없이 역전파 한 번: 0 초기화된 proj_out만 기울기를 받고 교차 어텐션을 포함한 나머지는 정확히 0."""
    torch.manual_seed(0)
    st = M.SpatialTransformer(16, 2, 8, depth=1, context_dim=12, groups=2)
    x, c = rand(2, 16, 4, 4), rand(2, 5, 12, seed=2)
    (st(x, c) ** 2).sum().backward()
    nonzero = {n for n, p in st.named_parameters() if p.grad is not None and p.grad.abs().max() > 0}
    assert nonzero == {"proj_out.weight", "proj_out.bias"}
    # 여기서 바로 proj_out 가중치를 무작위로 바꾸면(갱신 아님, 성질 확인용) 조건이 출력에 닿는다
    torch.nn.init.normal_(st.proj_out.weight)
    assert not torch.allclose(st(x, c), st(x, rand(2, 5, 12, seed=9)), atol=1e-6)


def test_spatial_transformer_context_permutation_invariance():
    torch.manual_seed(0)
    st = M.SpatialTransformer(16, 2, 8, depth=1, context_dim=12, groups=2, zero_out=False)
    x, c = rand(2, 16, 4, 4), rand(2, 5, 12, seed=2)
    assert torch.allclose(st(x, c), st(x, c[:, [4, 2, 0, 3, 1]]), atol=1e-12)
    st_un = M.SpatialTransformer(16, 2, 8, depth=1, context_dim=None, groups=2, zero_out=False)
    assert not torch.allclose(st(x, c), st_un(x, None), atol=1e-6)


# ---- C. U-Net 비용 닫힌 식 ----

SPECS = [
    M.UNetSpec(3, 3, 8, (1, 2), 1, (1, 2), 6, ctx_len=5, depth=1, groups=2),
    M.UNetSpec(4, 4, 8, (1, 2, 2), 2, (2,), 6, ctx_len=2, depth=2, groups=2),
    M.UNetSpec(3, 3, 8, (1, 1, 2), 1, (1, 2, 4), None, depth=1, groups=2),  # 조건 없음(자기 어텐션)
    M.UNetSpec(4, 4, 16, (1, 2), 2, (), 6, ctx_len=77, depth=1, groups=4),  # 중간 블록만 어텐션
]


@pytest.mark.parametrize("spec", SPECS)
def test_unet_closed_form_matches_flop_counter_and_param_count(spec):
    torch.manual_seed(0)
    net = M.TinyUNet(spec)
    side = 8
    x, t = rand(1, spec.in_ch, side, side), torch.tensor([3.0])
    ctx = None if spec.ctx_dim is None else rand(1, spec.ctx_len, spec.ctx_dim, seed=2)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        y = net(x, t, ctx)
    assert y.shape == x.shape[:1] + (spec.out_ch, side, side)
    cost = M.unet_cost(spec, side)
    assert fc.get_total_flops() == 2 * cost["macs"]
    assert sum(p.numel() for p in net.parameters()) == cost["params"]


def test_unet_weights_accept_other_latent_sizes_and_cost_follows_closed_form():
    """합성곱 U-Net은 학습 해상도와 다른 잠재 크기도 받는다(논문 4.3.2절의 합성곱 표집). 어텐션의 N^2 항 때문에 비용은 선형이 아니다."""
    spec = SPECS[0]
    torch.manual_seed(0)
    net = M.TinyUNet(spec)
    ctx = rand(1, spec.ctx_len, spec.ctx_dim, seed=2)
    for side in (8, 16):
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            net(rand(1, 3, side, side), torch.tensor([1.0]), ctx)
        assert fc.get_total_flops() == 2 * M.unet_cost(spec, side)["macs"]
    r = M.unet_cost(spec, 16)["macs"] / M.unet_cost(spec, 8)["macs"]
    assert r > 4.0  # 화소 4배보다 크다(어텐션 N^2)


def test_unet_condition_reaches_output_only_through_nonzero_transformer_out():
    spec = SPECS[0]
    torch.manual_seed(0)
    net = M.TinyUNet(spec, zero_st_out=True)
    x, t = rand(1, 3, 8, 8), torch.tensor([3.0])
    with torch.no_grad():
        assert torch.equal(net(x, t, rand(1, 5, 6, seed=1)), net(x, t, rand(1, 5, 6, seed=2)))


def test_timestep_embedding_shape_and_bounds():
    e = M.timestep_embedding(torch.tensor([0.0, 10.0]), 8)
    assert e.shape == (2, 8) and torch.allclose(e[0], torch.tensor([1.0] * 4 + [0.0] * 4))


# ---- D. 복호기 ----

def test_decoder_closed_form_matches_flop_counter_and_param_count():
    for spec, side in ((M.DecSpec(8, (1, 2), 1, 4, groups=2), 8), (M.DecSpec(8, (1, 2, 2), 2, 3, attn_res=(4,), groups=2), 4)):
        torch.manual_seed(0)
        net = M.TinyDecoder(spec, side)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            y = net(rand(1, spec.z_ch, side, side))
        assert y.shape[-1] == side * 2 ** (len(spec.mult) - 1)
        cost = M.decoder_cost(spec, side)
        assert fc.get_total_flops() == 2 * cost["macs"]
        assert sum(p.numel() for p in net.parameters()) == cost["params"]


# ---- A. 산술 ----

def test_latent_shape_and_element_ratio_from_table13():
    for f, cfg in M.TABLE13.items():
        h, w, c = M.latent_shape(256, 256, f, cfg["c"])
        assert h == 256 // f and c == cfg["c"]
    assert M.element_ratio(256, 256, 4, 3) == 16
    assert M.element_ratio(256, 256, 8, 4) == 48
    assert M.element_ratio(256, 256, 32, 32) == 96
    assert M.element_ratio(256, 256, 1, 3) == 1
    with pytest.raises(ValueError):
        M.latent_shape(250, 250, 8, 4)


def test_attn_levels_converts_resolutions_to_downsample_factors():
    assert M.attn_levels(32, (32, 16, 8)) == (1, 2, 4)  # LDM-8
    assert M.attn_levels(64, (32, 16, 8)) == (2, 4, 8)  # LDM-4
    assert M.attn_levels(256, (32, 16, 8)) == (8, 16, 32)  # LDM-1
    assert M.attn_levels(8, (8, 4, 2)) == (1, 2, 4)  # LDM-32


def test_table13_unet_has_bottleneck_of_8_for_f_up_to_8():
    for f, cfg in M.TABLE13.items():
        bottleneck = (256 // f) // 2 ** (len(cfg["mult"]) - 1)
        assert bottleneck == {1: 8, 2: 8, 4: 8, 8: 8, 16: 4, 32: 2}[f]


# ---- E. KL, VQ, 배율 ----

def test_kl_matches_torch_distributions_and_is_zero_at_standard_normal():
    mom = rand(3, 8, 4, 4)
    post = M.DiagGaussian(mom)
    ref = torch.distributions.kl_divergence(
        torch.distributions.Normal(post.mean, post.std), torch.distributions.Normal(torch.zeros(1), torch.ones(1))
    ).sum(dim=(1, 2, 3))
    assert torch.allclose(post.kl(), ref, atol=1e-10)
    zero = M.DiagGaussian(torch.zeros(2, 8, 4, 4))
    assert torch.allclose(zero.kl(), torch.zeros(2))


def test_logvar_is_clamped():
    mom = torch.cat([torch.zeros(1, 2, 2, 2), torch.full((1, 2, 2, 2), 100.0)], dim=1)
    assert M.DiagGaussian(mom).logvar.max() == 20.0


def test_std_scale_factor_gives_unit_std_on_the_estimation_batch_and_scales_variance_quadratically():
    z = 5.49 * rand(4, 4, 32, 32, seed=7) + 0.3
    k = M.std_scale_factor(z)
    assert abs(float((k * z).flatten().std()) - 1.0) < 1e-12
    assert abs(float((k * z).flatten().var()) * float(k ** -2) - float(z.flatten().var())) < 1e-9
    # 평균은 빼지 않는다: 배율만 곱하면 평균은 k * 평균으로 남는다(부록 G의 σ̂는 평균을 빼고 잰 표준편차이지만 변환은 나누기만)
    assert abs(float((k * z).mean()) - float(k) * float(z.mean())) < 1e-12


def test_released_scale_constant_implies_latent_std():
    assert abs(1 / 0.18215 - 5.4900) < 1e-3
    assert abs(1 / 0.13025 - 7.6775) < 1e-3


def test_std_estimate_relative_sd_matches_asymptotic_formula():
    for n in (16384, 4 * 4 * 32 * 32):
        assert abs(M.std_estimate_rel_sd(n) * math.sqrt(2 * (n - 1)) - 1.0) < 1e-3
    assert M.std_estimate_rel_sd(2) > M.std_estimate_rel_sd(100) > M.std_estimate_rel_sd(10000)


def test_quantize_is_idempotent_and_lands_on_codebook():
    torch.manual_seed(0)
    cb = torch.randn(16, 4)
    z = rand(2, 4, 3, 3)
    q = M.quantize(z, cb)
    assert torch.equal(M.quantize(q, cb), q)
    flat = q.permute(0, 2, 3, 1).reshape(-1, 4)
    assert all(bool((cb == row).all(dim=1).any()) for row in flat)
    assert not torch.equal(q, z)  # 양자화 전 잠재는 코드북 위에 있지 않다


# ---- F. SNR ----

def test_schedule_is_linear_in_sqrt_beta_and_abar_monotone():
    b = M.linear_betas(1000, 0.00085, 0.012)
    assert abs(b[0] - 0.00085) < 1e-15 and abs(b[-1] - 0.012) < 1e-15
    assert np.allclose(np.sqrt(b), np.linspace(math.sqrt(0.00085), math.sqrt(0.012), 1000))
    ab = M.alphas_cumprod(b)
    assert (np.diff(ab) < 0).all() and 0 < ab[-1] < 0.01


def test_eps_mmse_closed_form_equals_quadrature_and_increases_with_latent_std():
    ab = M.alphas_cumprod(M.linear_betas(1000, 0.00085, 0.012))
    for t in (0, 100, 500, 999):
        for s in (0.3, 1.0, 5.49):
            assert abs(M.eps_mmse(ab[t], s) - M.eps_mmse_quadrature(ab[t], s)) < 1e-10
    assert (M.eps_mmse(ab, 5.49) > M.eps_mmse(ab, 1.0)).all()
    assert np.allclose(M.snr_eff(ab, 2.0), 4 * M.snr_eff(ab, 1.0))
