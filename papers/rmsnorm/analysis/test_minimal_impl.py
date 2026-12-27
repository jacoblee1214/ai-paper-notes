"""RMSNorm 최소 구현의 성질 시험. 학습 없음, float64, 무작위 텐서(차원 <= 256, 배치 <= 4)."""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import minimal_impl as M  # noqa: E402

DT = torch.float64
TOL = 1e-12


def rnd(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=DT)


# ------------------------------------------------------------ 1. 정의와 정규화 크기
def test_rms_norm_matches_definition():
    a = rnd(4, 64)
    g = rnd(64, seed=1)
    ref = a / torch.sqrt((a ** 2).sum(-1, keepdim=True) / 64) * g
    assert torch.allclose(M.rms_norm(a, g), ref, atol=TOL)


def test_output_on_sqrt_n_sphere():
    """논문 4절: 출력(g=1)은 sqrt(n)-반지름 구 위에 있고 RMS가 1이다."""
    for n in (8, 64, 256):
        y = M.rms_norm(rnd(4, n, seed=n))
        assert torch.allclose(y.norm(dim=-1), torch.full((4,), math.sqrt(n), dtype=DT), atol=1e-10)
        assert torch.allclose(M.rms(y), torch.ones(4, 1, dtype=DT), atol=1e-12)


def test_layer_norm_matches_torch():
    a = rnd(4, 64)
    g, b = rnd(64, seed=1), rnd(64, seed=2)
    ref = torch.nn.functional.layer_norm(a, (64,), g, b, eps=0.0)
    assert torch.allclose(M.layer_norm(a, g, b), ref, atol=1e-12)


def test_layer_norm_output_zero_mean_unit_var():
    y = M.layer_norm(rnd(4, 64))
    assert torch.allclose(y.mean(-1), torch.zeros(4, dtype=DT), atol=1e-13)
    assert torch.allclose((y ** 2).mean(-1), torch.ones(4, dtype=DT), atol=1e-12)


# ------------------------------------------------------------ 2. 재척도 불변, 재중심 비불변
@pytest.mark.parametrize("delta", [1e-3, 0.37, 5.0, 1e3])
def test_input_rescale_invariance(delta):
    """식 (6): 양의 배율에 불변. LayerNorm도 같다."""
    a = rnd(4, 64)
    g = rnd(64, seed=1)
    assert torch.allclose(M.rms_norm(delta * a, g), M.rms_norm(a, g), atol=1e-10)
    assert torch.allclose(M.layer_norm(delta * a, g), M.layer_norm(a, g), atol=1e-10)


def test_negative_scale_flips_sign():
    """식 (6)은 alpha > 0에서만 선형: RMS(-a) = RMS(a)이므로 출력이 부호만 바뀐다."""
    a = rnd(4, 64)
    assert torch.allclose(M.rms_norm(-a), -M.rms_norm(a), atol=TOL)
    assert not torch.allclose(M.rms_norm(-a), M.rms_norm(a))


def test_recentering_not_invariant_for_rms_but_invariant_for_layernorm():
    a = rnd(4, 64)
    c = 2.5
    assert torch.allclose(M.layer_norm(a + c), M.layer_norm(a), atol=1e-10)
    diff = (M.rms_norm(a + c) - M.rms_norm(a)).abs().max()
    assert diff > 0.1


def test_recentering_shift_closed_form():
    """a + c*1의 RMSNorm 출력은 ((a-mu) + (mu+c)) / sqrt(sigma^2 + (mu+c)^2)."""
    a = rnd(4, 64)
    c = 1.7
    mu = a.mean(-1, keepdim=True)
    sig2 = ((a - mu) ** 2).mean(-1, keepdim=True)
    ref = ((a - mu) + (mu + c)) / torch.sqrt(sig2 + (mu + c) ** 2)
    assert torch.allclose(M.rms_norm(a + c), ref, atol=1e-12)


# ------------------------------------------------------------ 3. 평균 0이면 LayerNorm과 같다
def test_equals_layernorm_when_mean_zero():
    a = rnd(4, 64)
    a = a - a.mean(-1, keepdim=True)
    g, b = rnd(64, seed=1), rnd(64, seed=2)
    assert torch.allclose(M.rms_norm(a, g), M.layer_norm(a, g), atol=1e-12)
    assert torch.allclose(M.rms_norm(a, g, b), M.layer_norm(a, g, b), atol=1e-12)


def test_layernorm_is_center_then_rmsnorm():
    a = rnd(4, 64) + 3.0
    assert torch.allclose(M.layer_norm(a), M.rms_norm(a - a.mean(-1, keepdim=True)), atol=1e-12)


def test_rmsnorm_in_terms_of_layernorm_and_moments():
    """RMS^2 = sigma^2 + mu^2이므로 RMSNorm(a) = (sigma LN(a) + mu) / sqrt(sigma^2 + mu^2)."""
    a = rnd(4, 64) + 0.8
    mu = a.mean(-1, keepdim=True)
    sig = ((a - mu) ** 2).mean(-1, keepdim=True).sqrt()
    ref = (sig * M.layer_norm(a) + mu) / torch.sqrt(sig ** 2 + mu ** 2)
    assert torch.allclose(M.rms_norm(a), ref, atol=1e-12)


def test_rmsnorm_output_mean_is_mu_over_rms():
    """RMSNorm은 출력 평균을 0으로 만들지 않는다. 평균은 mu / RMS(a)."""
    a = rnd(4, 64) + 0.8
    mu = a.mean(-1)
    assert torch.allclose(M.rms_norm(a).mean(-1), mu / M.rms(a).squeeze(-1), atol=1e-13)
    assert (M.rms_norm(a).mean(-1).abs() > 0.1).all()


def test_deviation_from_layernorm_grows_with_mean_to_std_ratio():
    """||RMS - LN||_rms = 1 - sigma/sqrt(sigma^2+mu^2) 형태로 mu/sigma에 따라 커진다(g=1)."""
    base = rnd(1, 128)
    base = (base - base.mean()) / ((base - base.mean()) ** 2).mean().sqrt()  # mu=0, sigma=1
    errs = []
    for m in (0.0, 0.1, 1.0, 10.0):
        a = base + m
        errs.append(float((M.rms_norm(a) - M.layer_norm(a)).norm() / math.sqrt(128)))
        closed = math.sqrt((1 - 1 / math.sqrt(1 + m * m)) ** 2 + (m / math.sqrt(1 + m * m)) ** 2)
        assert abs(errs[-1] - closed) < 1e-10
    assert errs[0] < 1e-12 and errs == sorted(errs)


# ------------------------------------------------------------ 4. 가중치·입력 재척도 (표 1)
def _layer(W, x, norm, **kw):
    return norm(x @ W.T, **kw)


@pytest.mark.parametrize("norm", [M.rms_norm, M.layer_norm])
def test_table1_weight_matrix_rescale_invariant(norm):
    W, x = rnd(32, 16), rnd(4, 16, seed=1)
    for delta in (0.1, 7.0):
        assert torch.allclose(_layer(delta * W, x, norm), _layer(W, x, norm), atol=1e-10)


@pytest.mark.parametrize("norm", [M.rms_norm, M.layer_norm])
def test_table1_weight_vector_rescale_not_invariant(norm):
    """행(뉴런)마다 다른 배율이면 RMS(또는 분산)의 선형성이 깨진다. 표 1 '가중치 벡터 재척도' 칸."""
    W, x = rnd(32, 16), rnd(4, 16, seed=1)
    d = torch.ones(32, 1, dtype=DT)
    d[0] = 5.0
    assert (_layer(d * W, x, norm) - _layer(W, x, norm)).abs().max() > 0.1


def test_table1_weight_recentering_layernorm_only():
    """W' = W + 1 gamma^T(모든 뉴런에 같은 벡터를 더함)은 a를 모든 성분에 같은 양만큼 밀어 LN은 불변, RMSNorm은 불변이 아니다."""
    W, x = rnd(32, 16), rnd(4, 16, seed=1)
    gam = rnd(16, seed=3)
    W2 = W + torch.ones(32, 1, dtype=DT) * gam
    assert torch.allclose(_layer(W2, x, M.layer_norm), _layer(W, x, M.layer_norm), atol=1e-10)
    assert (_layer(W2, x, M.rms_norm) - _layer(W, x, M.rms_norm)).abs().max() > 0.05


@pytest.mark.parametrize("norm", [M.rms_norm, M.layer_norm])
def test_table1_dataset_recentering_not_invariant(norm):
    """x -> x + c (모든 표본에 같은 이동)은 a를 W c만큼 밀고, 이는 뉴런마다 달라 둘 다 불변이 아니다."""
    W, x = rnd(32, 16), rnd(4, 16, seed=1)
    c = rnd(16, seed=4)
    assert (_layer(W, x + c, norm) - _layer(W, x, norm)).abs().max() > 0.05


def test_l2norm_is_rmsnorm_with_gain_over_sqrt_n():
    """4절: 'L2-Norm은 RMS와 sqrt(n)배만 다르다'. 함수족은 같고 gain의 매개변수화(초기값 1 -> 1/sqrt(n))만 다르다."""
    a, g = rnd(4, 64), rnd(64, seed=1) + 1.0
    l2 = a / a.norm(dim=-1, keepdim=True) * g
    assert torch.allclose(l2, M.rms_norm(a, g / math.sqrt(64)), atol=1e-12)
    assert torch.allclose((a / a.norm(dim=-1, keepdim=True)).norm(dim=-1), torch.ones(4, dtype=DT), atol=1e-12)


def test_coordinate_bound_sqrt_n_and_spike_suppresses_others():
    """g=1이면 sum(y_i^2) = n이므로 |y_i| <= sqrt(n), 등호는 원-핫 입력. 큰 spike 하나가 노름을 지배하면 나머지 좌표는 눌린다."""
    n = 64
    a = rnd(4, n)
    assert (M.rms_norm(a).abs() <= math.sqrt(n) + 1e-12).all()
    onehot = torch.zeros(1, n, dtype=DT)
    onehot[0, 3] = 2.0
    assert abs(float(M.rms_norm(onehot)[0, 3]) - math.sqrt(n)) < 1e-12
    base = rnd(1, n)
    base[0, 0] = 0.0
    spiked = base.clone()
    spiked[0, 0] = 1000.0
    ratio = (M.rms_norm(spiked)[0, 1:].norm() / M.rms_norm(base)[0, 1:].norm())
    assert ratio < 0.02  # 나머지 63개 좌표가 약 2% 미만으로 눌림


# ------------------------------------------------------------ 5. 기울기 (4.2절)
def _loss_fn(W, x, g, b, wout, norm=M.rms_norm):
    v = norm(x @ W.T) * g + b
    return (torch.tanh(v) * wout).sum()


def _grads(W, x, g, b, wout):
    W = W.clone().requires_grad_(True)
    g = g.clone().requires_grad_(True)
    b = b.clone().requires_grad_(True)
    L = _loss_fn(W, x, g, b, wout)
    return torch.autograd.grad(L, (W, g, b))


def _setup():
    return rnd(24, 16), rnd(4, 16, seed=1), rnd(24, seed=2) + 1.0, rnd(24, seed=3), rnd(4, 24, seed=4)


@pytest.mark.parametrize("delta", [0.25, 3.0])
def test_grad_g_and_b_invariant_to_weight_and_input_scale(delta):
    """식 (8)의 설명: dL/dg, dL/db는 W와 x의 재척도에 불변."""
    W, x, g, b, wout = _setup()
    gW, gg, gb = _grads(W, x, g, b, wout)
    for W2, x2 in ((delta * W, x), (W, delta * x)):
        _, gg2, gb2 = _grads(W2, x2, g, b, wout)
        assert torch.allclose(gg2, gg, atol=1e-10) and torch.allclose(gb2, gb, atol=1e-10)


def test_grad_g_proportional_to_normalized_input():
    """식 (8): dL/dg = dL/dv * (Wx / RMS(a))."""
    W, x, g, b, wout = _setup()
    _, gg, _ = _grads(W, x, g, b, wout)
    abar = M.rms_norm(x @ W.T)
    v = abar * g + b
    dLdv = (1 - torch.tanh(v) ** 2) * wout
    assert torch.allclose(gg, (dLdv * abar).sum(0), atol=1e-12)


@pytest.mark.parametrize("delta", [0.25, 3.0])
def test_grad_W_input_scale_invariant_weight_scale_inverse(delta):
    """식 (10): R' = R / delta. 입력 배율에서는 x^T의 delta와 상쇄되어 불변, 가중치 배율에서는 1/delta."""
    W, x, g, b, wout = _setup()
    gW = _grads(W, x, g, b, wout)[0]
    gW_x = _grads(W, delta * x, g, b, wout)[0]
    gW_w = _grads(delta * W, x, g, b, wout)[0]
    assert torch.allclose(gW_x, gW, atol=1e-10)
    assert torch.allclose(gW_w, gW / delta, atol=1e-10)


def test_eq9_matches_autograd_single_sample():
    W, x, g, b, wout = _setup()
    x1, wo1 = x[0], wout[0]
    Wr = W.clone().requires_grad_(True)
    v = M.rms_norm(Wr @ x1) * g + b
    L = (torch.tanh(v) * wo1).sum()
    auto = torch.autograd.grad(L, Wr)[0]
    dLdv = (1 - torch.tanh(v.detach()) ** 2) * wo1
    assert torch.allclose(M.grad_W_eq9(W, x1, g, dLdv), auto, atol=1e-12)


def test_eq9_R_scaling_eq10():
    a = rnd(16)
    R = M.rms_jacobian(a)
    for delta in (0.5, 4.0):
        assert torch.allclose(M.rms_jacobian(delta * a), R / delta, atol=1e-12)


def test_jacobian_annihilates_input_direction():
    """J a = 0: 입력 방향의 변화는 출력에 영향이 없다(재척도 불변의 미분 형태). LN의 J는 1도 지운다."""
    a = rnd(32)
    J = M.rms_jacobian(a)
    assert torch.allclose(J @ a, torch.zeros(32, dtype=DT), atol=1e-12)
    assert (J @ torch.ones(32, dtype=DT)).abs().max() > 0.01  # RMSNorm은 1 방향을 지우지 못한다
    Jln = torch.autograd.functional.jacobian(M.layer_norm, a)
    assert torch.allclose(Jln @ torch.ones(32, dtype=DT), torch.zeros(32, dtype=DT), atol=1e-12)


def test_weight_gradient_orthogonal_to_weights_and_sgd_norm_growth():
    """W 전체의 재척도 불변 -> Euler 정리로 <W, dL/dW> = 0. 한 스텝 SGD 뒤 ||W||^2 = ||W||^2 + lr^2 ||grad||^2."""
    W, x, g, b, wout = _setup()
    gW = _grads(W, x, g, b, wout)[0]
    assert abs(float((W * gW).sum())) < 1e-11
    lr = 0.1
    W1 = W - lr * gW
    assert abs(float((W1 ** 2).sum() - (W ** 2).sum() - lr ** 2 * (gW ** 2).sum())) < 1e-10


def test_effective_learning_rate_scales_inverse_square_of_weight_norm():
    """||grad||는 1/delta, ||W||는 delta배: 한 스텝의 상대 크기 lr||grad||/||W||는 1/delta^2."""
    W, x, g, b, wout = _setup()
    gW = _grads(W, x, g, b, wout)[0]
    rel = float(gW.norm() / W.norm())
    for delta in (0.5, 2.0, 8.0):
        gW_d = _grads(delta * W, x, g, b, wout)[0]
        assert abs(float(gW_d.norm() / (delta * W).norm()) * delta ** 2 - rel) < 1e-10


# ------------------------------------------------------------ 6. pRMSNorm (5절)
def test_prms_p1_equals_rmsnorm():
    a = rnd(4, 64)
    assert torch.allclose(M.prms_norm(a, 1.0), M.rms_norm(a), atol=TOL)


def test_prms_is_rescale_invariant():
    a = rnd(4, 64)
    for delta in (0.01, 9.0):
        assert torch.allclose(M.prms_norm(delta * a, 0.0625), M.prms_norm(a, 0.0625), atol=1e-10)


def test_prms_uses_first_k_only():
    a = rnd(4, 64)
    k = M.partial_k(64, 0.0625)
    assert k == 4
    a2 = a.clone()
    a2[:, k:] = rnd(4, 60, seed=9)  # 뒤쪽을 바꿔도 통계는 같다
    assert torch.allclose(M.prms(a, 0.0625), M.prms(a2, 0.0625), atol=TOL)
    a3 = a.clone()
    a3[:, 0] += 1.0  # 앞쪽을 바꾸면 달라진다
    assert (M.prms(a, 0.0625) - M.prms(a3, 0.0625)).abs().max() > 1e-3


def test_prms_k_is_ceil_and_official_torch_floors():
    assert M.partial_k(256, 0.0625) == 16 and M.partial_k(100, 0.0625) == 7  # ceil(6.25) = 7
    a = rnd(4, 100)
    ours = M.prms_norm(a, 0.0625)
    off = M.rms_norm_official_torch(a, torch.ones(100, dtype=DT), p=0.0625, eps=0.0)  # int(6.25) = 6
    assert (ours - off).abs().max() > 1e-3
    # n p가 정수이면 둘이 같다
    a = rnd(4, 64)
    assert torch.allclose(M.prms_norm(a, 0.0625), M.rms_norm_official_torch(a, torch.ones(64, dtype=DT), p=0.0625, eps=0.0), atol=1e-12)


def test_prms_jacobian_block_structure():
    """j > k인 입력은 통계에 들어가지 않으므로 d abar_i / d a_j는 i = j에서만 0이 아니다(대각 1/pRMS)."""
    n, p = 32, 0.25
    k = M.partial_k(n, p)
    a = rnd(n)
    J = torch.autograd.functional.jacobian(lambda z: M.prms_norm(z, p), a)
    off = J[:, k:].clone()
    off[torch.arange(k, n), torch.arange(n - k)] = 0.0
    assert off.abs().max() < 1e-13
    assert (J[:k, :k] - torch.diag(torch.diagonal(J[:k, :k]))).abs().max() > 1e-3


def test_prms_not_permutation_equivariant_rms_is():
    """pRMSNorm은 어느 뉴런이 앞 k개인지에 의존한다(iid 가정에 기댄 근사)."""
    a = rnd(4, 64)
    perm = torch.randperm(64, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(M.rms_norm(a)[:, perm], M.rms_norm(a[:, perm]), atol=TOL)
    assert (M.prms_norm(a, 0.0625)[:, perm] - M.prms_norm(a[:, perm], 0.0625)).abs().max() > 1e-3


def test_prms_output_not_bounded_by_sqrt_n_when_spike_outside_first_k():
    """RMSNorm의 |y_i| <= sqrt(n) 경계가 pRMSNorm에는 없다: 큰 값이 앞 k개 밖에 있으면 통계에 안 잡힌다."""
    n, p = 64, 0.0625
    a = rnd(1, n)
    a[0, 40] = 1000.0
    assert M.rms_norm(a)[0, 40] <= math.sqrt(n) + 1e-12
    y = M.prms_norm(a, p)[0, 40]
    assert float(y) > 50 * math.sqrt(n)  # 약 725 대 경계 8
    a[0, 1] = 1000.0  # 앞 k = 4개 안에 있으면 통계에 잡혀 출력이 작아진다(약 2)
    assert abs(float(M.prms_norm(a, p)[0, 1])) < 2 * math.sqrt(n)


def test_prms_closed_form_gauss_moments_match_quadrature():
    """a_i ~ N(0,1)일 때 E[RMS_k], E[1/RMS_k]를 카이 분포 적분으로 확인(표본 추출 없음)."""
    from scipy import integrate, stats

    for k in (2, 4, 16, 64):
        pdf = stats.chi(k).pdf
        e1 = integrate.quad(lambda r: r / math.sqrt(k) * pdf(r), 0, 50)[0]
        e2 = integrate.quad(lambda r: math.sqrt(k) / r * pdf(r), 0, 50)[0]
        assert abs(e1 - M.expected_prms_gauss(k)) < 1e-8
        assert abs(e2 - M.expected_inv_prms_gauss(k)) < 1e-6
    assert M.expected_inv_prms_gauss(1) == math.inf
    assert abs(M.expected_prms_gauss(1) - math.sqrt(2 / math.pi)) < 1e-14
    # 편향: 항상 1보다 작고 k가 클수록 1에 접근
    vals = [M.expected_prms_gauss(k) for k in (1, 4, 16, 64, 256)]
    assert all(v < 1 for v in vals) and vals == sorted(vals)


def test_prms_small_k_tail_probability():
    """P(RMS_k < 0.1): k = 1이면 약 8%, k = 16이면 1e-10보다 작다. 작은 k에서 1/RMS가 폭주하는 근거."""
    assert abs(M.prob_prms_below(1, 0.1) - math.erf(0.1 / math.sqrt(2))) < 1e-12
    assert M.prob_prms_below(16, 0.1) < 1e-10
    assert M.prob_prms_below(1, 0.1) > 0.07


# ------------------------------------------------------------ 7. eps와 수치 경계
def test_eps_inside_sqrt_breaks_exact_rescale_invariance_at_small_scale():
    """RMS_eps(delta a) = sqrt(delta^2 RMS^2 + eps): 출력 크기 = delta RMS / sqrt(delta^2 RMS^2 + eps)."""
    a = rnd(4, 64)
    a = a / M.rms(a)  # RMS = 1
    eps = 1e-6
    for delta in (1e-1, 1e-3, 1e-4):
        out = M.rms_norm(delta * a, eps=eps)
        ref = M.rms_norm(a) * (delta / math.sqrt(delta ** 2 + eps))
        assert torch.allclose(out, ref, atol=1e-12)
    # 큰 배율에서는 사실상 불변
    assert torch.allclose(M.rms_norm(1e2 * a, eps=eps), M.rms_norm(a), atol=1e-9)
    assert (M.rms_norm(1e-3 * a, eps=eps) - M.rms_norm(a)).abs().max() > 1e-4


def test_llama_style_matches_formula_and_bf16_error_scale():
    """LlamaRMSNorm(= T5LayerNorm) 식은 eps를 안쪽에 둔 RMSNorm이다. float32 입력에서 float64 기준과 1e-6 이내,
    bfloat16 입력(반올림된 값을 기준)에서는 출력 반올림 때문에 상대 2^-8 크기의 오차가 난다."""
    a32 = rnd(4, 64).to(torch.float32)
    w = (rnd(64, seed=1) + 1.0).to(torch.float32)
    ref = M.rms_norm(a32.to(DT), w.to(DT), eps=1e-6)
    assert (M.rms_norm_llama_style(a32, w).to(DT) - ref).abs().max() < 1e-5
    abf = a32.to(torch.bfloat16)
    wbf = w.to(torch.bfloat16)
    ref = M.rms_norm(abf.to(DT), wbf.to(DT), eps=1e-6)
    err = ((M.rms_norm_llama_style(abf, wbf).to(DT) - ref).abs() / ref.abs().clamp_min(1e-3)).max()
    assert 1e-4 < err < 0.1


def test_zero_input_nan_without_eps_zero_with_eps():
    z = torch.zeros(2, 8, dtype=DT)
    assert torch.isnan(M.rms_norm(z)).all()
    assert (M.rms_norm(z, eps=1e-8) == 0).all()


def test_official_torch_eps_outside_sqrt_closed_form():
    """공식 PyTorch 코드: x / (rms + eps). 크기 delta배 입력의 출력은 delta rms / (delta rms + eps)배."""
    a = rnd(4, 64)
    a = a / M.rms(a)
    s = torch.ones(64, dtype=DT)
    eps = 1e-3
    for delta in (1e-1, 1e-3):
        out = M.rms_norm_official_torch(delta * a, s, eps=eps)
        assert torch.allclose(out, a * (delta / (delta + eps)), atol=1e-12)
    # eps -> 0이면 우리 식과 같다
    assert torch.allclose(M.rms_norm_official_torch(a, s, eps=0.0), M.rms_norm(a), atol=1e-12)


# ------------------------------------------------------------ 8. 연산 수와 논문 표 산술
def test_op_counts_and_ratios():
    n = 1024
    ln, rm, pr = M.ops_layer_norm(n, bias=False), M.ops_rms_norm(n), M.ops_prms_norm(n, 0.0625)
    assert ln == 6 * n + 2 and rm == 4 * n + 2 and pr == 2 * n + 2 * 64 + 2
    assert abs(1 - rm / ln - 1 / 3) < 1e-3  # 연산 수 기준 약 1/3 감소
    assert 0.63 < 1 - pr / ln < 0.67  # pRMSNorm(6.25%)은 약 65%
    assert abs(1 - M.ops_rms_norm(n) / M.ops_layer_norm(n, bias=True) - 3 / 7) < 1e-3  # LN에 bias를 세면 3/7


def test_paper_speedup_percentages_recomputed():
    """표의 괄호 값 (T_LN - T)/T_LN을 시간으로 다시 계산해 소수 첫째 자리 +-0.1 안에서 맞는지."""
    bad = []
    for name, rows in M.PAPER_TIMES.items():
        t_ln = rows["LN"][0]
        for k in ("RMS", "pRMS"):
            printed = rows[k][2]
            if printed is None:
                continue
            got = 100 * M.time_reduction(t_ln, rows[k][0])
            if abs(got - printed) > 0.11:
                bad.append((name, k, got, printed))
    assert bad == []


def test_abstract_range_mixes_rmsnorm_and_prmsnorm():
    """초록의 '7%~64%': 낮은 쪽 6.9는 RMSNorm(표 4), 높은 쪽 63.9는 pRMSNorm(표 8). RMSNorm만 보면 6.9–40.8."""
    rms_vals = [r["RMS"][2] for r in M.PAPER_TIMES.values()]
    prms_vals = [r["pRMS"][2] for r in M.PAPER_TIMES.values()]
    assert min(rms_vals) == 6.9 and max(rms_vals) == 40.8
    assert max(prms_vals) == 63.9 and min(prms_vals) == 9.3


def test_overhead_removed_fraction_exceeds_op_count_ratio_in_most_rows():
    """정규화가 더한 시간 중 RMSNorm이 없앤 비율이 연산 수 비율(1/3)보다 큰 행이 있다: 시간이 연산 수만으로 정해지지 않는다."""
    fr = {n: M.overhead_removed(r["baseline"][0], r["LN"][0], r["RMS"][0])
          for n, r in M.PAPER_TIMES.items() if "baseline" in r}
    assert len(fr) == 6
    assert min(fr.values()) > 0.2 and max(fr.values()) > 0.8
    assert sum(v > 1 / 3 for v in fr.values()) >= 5
