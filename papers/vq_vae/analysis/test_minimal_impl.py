"""minimal_impl.py의 결정적 성질 확인 (pytest). 학습, 데이터셋, 표본 평균 없음. 시드 고정, float64, CPU.

실행: python -m pytest analysis -q   (약 1초)
"""
import math

import pytest
import torch

from minimal_impl import (DTYPE, EMAState, TinyVQVAE, VectorQuantizer, compression_ratio, conv_out_len,
                          elbo_kl_deterministic, ema_init_paper, ema_init_sonnet, ema_update_paper,
                          ema_update_sonnet, ema_init_sonnet_v2, ema_update_sonnet_v2, nearest_code, pairwise_sqdist, perplexity, quantize_ste, rate_bits)

torch.set_num_threads(1)


def rnd(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=DTYPE)


# ---------------------------------------------------------------- 식 (1), (2): 최근접 코드
def test_nearest_code_matches_bruteforce():
    z, e = rnd(50, 8, seed=1), rnd(16, 8, seed=2)
    k = nearest_code(z, e)
    brute = torch.tensor([min(range(16), key=lambda j: float(((z[i] - e[j]) ** 2).sum())) for i in range(50)])
    assert torch.equal(k, brute)


def test_expanded_distance_equals_direct_distance():
    z, e = rnd(30, 8, seed=3), rnd(12, 8, seed=4)
    assert torch.allclose(pairwise_sqdist(z, e), torch.cdist(z, e) ** 2, atol=1e-12)


def test_tie_goes_to_lowest_index_and_is_deterministic():
    # 정수 값이라 계산이 정확하다. 코드 3과 7이 같은 벡터.
    e = torch.tensor([[0., 0.], [5., 5.], [9., 0.], [1., 2.], [0., 9.], [7., 7.], [3., 8.], [1., 2.]], dtype=DTYPE)
    z = torch.tensor([[1., 2.]], dtype=DTYPE)
    assert int(nearest_code(z, e)[0]) == 3
    assert torch.equal(nearest_code(z, e), nearest_code(z, e))


def test_codes_quantize_to_themselves_and_voronoi_property():
    e = rnd(16, 8, seed=5)
    assert torch.equal(nearest_code(e, e), torch.arange(16))          # 멱등: 코드는 자기 자신으로
    z = rnd(200, 8, seed=6)
    k = nearest_code(z, e)
    d = torch.cdist(z, e)
    assert torch.all(d[torch.arange(200), k] <= d.min(1).values + 1e-12)


def test_forward_value_is_the_codebook_vector():
    z = rnd(10, 8, seed=7).requires_grad_()
    e = rnd(16, 8, seed=8)
    zq, k, e_k = quantize_ste(z, e)
    assert torch.allclose(zq, e[k], atol=1e-14)


# ---------------------------------------------------------------- straight-through
def test_ste_encoder_gradient_equals_decoder_input_gradient():
    """3.2절: 기울기를 z_q에서 z_e로 그대로 복사한다. 디코더는 선형 W로 두고 autograd 한 번."""
    z = rnd(6, 4, seed=9).requires_grad_()
    e = torch.nn.Parameter(rnd(8, 4, seed=10))
    zq, _, _ = quantize_ste(z, e)
    zq.retain_grad()
    W, x = rnd(4, 3, seed=11), rnd(6, 3, seed=12)
    ((x - zq @ W) ** 2).sum().backward()
    assert torch.equal(z.grad, zq.grad)                                # 정확히 같음
    assert e.grad is None                                              # 재구성 손실은 코드북에 기울기를 주지 않음
    assert float(z.grad.norm()) > 0


def test_ste_is_not_the_true_gradient():
    """식 (2)의 진짜 도함수는 거의 어디서나 0이다: 같은 셀 안에서 z를 조금 움직여도 손실은 비트 단위로 같지만 STE 기울기는 0이 아니다."""
    e = rnd(8, 4, seed=13)
    z = (e[2] + 1e-3 * rnd(1, 4, seed=14)).clone().requires_grad_()
    W, x = rnd(4, 3, seed=15), rnd(1, 3, seed=16)

    def loss(zz):
        zq, k, _ = quantize_ste(zz, e)
        return ((x - zq @ W) ** 2).sum(), int(k[0])

    l0, k0 = loss(z)
    l0.backward()
    l1, k1 = loss(z.detach() + 1e-7)
    assert k0 == k1 == 2
    assert abs(float(l0.detach()) - float(l1.detach())) < 1e-12                          # 유한 차분 = 0 (반올림 수준)
    assert float(z.grad.norm()) > 1e-3                                 # STE 기울기 != 0


# ---------------------------------------------------------------- 식 (3): 항별 기울기 경로
def _vq(reduction="paper", swap=False, beta=0.25, K=6, D=4):
    return VectorQuantizer(K, D, beta, reduction=reduction, swap_beta=swap, seed=3)


def test_codebook_loss_moves_only_the_codebook():
    vq = _vq()
    z = rnd(6, 4, seed=17).requires_grad_()
    out = vq(z)
    out["codebook_loss"].backward()
    assert z.grad is None
    k, N = out["indices"], 6
    want = torch.zeros_like(vq.embedding)
    for i in range(N):
        want[k[i]] += 2.0 * (vq.embedding[k[i]] - z[i]).detach() / N
    assert torch.allclose(vq.embedding.grad, want, atol=1e-12)


def test_commitment_loss_moves_only_the_encoder():
    vq = _vq()
    z = rnd(6, 4, seed=17).requires_grad_()
    out = vq(z)
    out["commit_loss"].backward()
    assert vq.embedding.grad is None
    e_k = vq.embedding.detach()[out["indices"]]
    assert torch.allclose(z.grad, 2.0 * (z.detach() - e_k) / 6, atol=1e-12)


def test_codebook_and_commit_terms_have_equal_value_and_opposite_gradients_scaled_by_beta():
    vq = _vq()
    z = rnd(1, 4, seed=18).requires_grad_()
    out = vq(z)
    assert torch.equal(out["codebook_loss"].detach(), out["commit_loss"].detach())      # 순전파 값은 같다
    k = int(out["indices"][0])
    g_e, = torch.autograd.grad(out["codebook_loss"], vq.embedding, retain_graph=True)
    g_z, = torch.autograd.grad(vq.beta * out["commit_loss"], z)
    assert torch.allclose(g_z[0], -vq.beta * g_e[k], atol=1e-12)                         # dL/dz = -beta dL/de_k
    assert torch.count_nonzero(g_e.abs().sum(1)).item() == 1                                 # 쓰인 코드 하나만 움직임


def test_total_encoder_gradient_closed_form():
    """전체 손실 ||x - z_q W||^2 + codebook + beta*commit 의 z 기울기 = -2 (x - z_q W) W^T + 2 beta (z - e_k)."""
    vq = _vq(beta=0.25)
    z = rnd(1, 4, seed=19).requires_grad_()
    W, x = rnd(4, 3, seed=20), rnd(1, 3, seed=21)
    out = vq(z)
    loss = ((x - out["z_q"] @ W) ** 2).sum() + out["vq_loss"]
    g_e, = torch.autograd.grad(loss, vq.embedding, retain_graph=True)
    loss.backward()
    k = int(out["indices"][0])
    e_k = vq.embedding.detach()[k]
    zq = e_k[None, :]
    want_z = -2.0 * (x - zq @ W) @ W.t() + 2 * 0.25 * (z.detach() - e_k[None, :])
    assert torch.allclose(z.grad, want_z, atol=1e-12)
    assert torch.allclose(g_e[k], 2.0 * (e_k - z.detach()[0]), atol=1e-12)             # 코드북은 재구성 항을 못 봄


def test_unused_codes_receive_exactly_zero_gradient():
    """코드북 붕괴의 기계적 원인: 배정되지 않은 코드는 기울기가 정확히 0이라 끌려오지 않는다."""
    vq = VectorQuantizer(6, 4, seed=3)
    with torch.no_grad():
        vq.embedding[:2] = torch.tensor([[0., 0, 0, 0], [3., 3, 3, 3]], dtype=DTYPE)
        vq.embedding[2:] = 100.0 + torch.arange(16, dtype=DTYPE).reshape(4, 4)
    z = (torch.tensor([[0.1, 0, 0, 0], [0, 0.2, 0, 0], [3, 3, 3.1, 3]], dtype=DTYPE)).requires_grad_()
    out = vq(z)
    assert out["indices"].tolist() == [0, 0, 1]
    out["vq_loss"].backward()
    assert torch.count_nonzero(vq.embedding.grad[2:]).item() == 0
    assert torch.count_nonzero(vq.embedding.grad[:2]).item() > 0


def test_mean_reduction_of_official_code_is_paper_reduction_divided_by_D():
    z = rnd(10, 4, seed=22).requires_grad_()
    a, b = _vq("paper"), _vq("mean")
    oa, ob = a(z), b(z)
    assert torch.allclose(oa["vq_loss"], ob["vq_loss"] * 4, atol=1e-12)
    ga, = torch.autograd.grad(oa["commit_loss"], z)
    gb, = torch.autograd.grad(ob["commit_loss"], z)
    assert torch.allclose(ga, gb * 4, atol=1e-12)


def test_swapped_beta_swaps_the_gradient_scales():
    z = rnd(1, 4, seed=23).requires_grad_()
    n, s = _vq(swap=False), _vq(swap=True)
    on, os_ = n(z), s(z)
    ge_n, = torch.autograd.grad(on["vq_loss"], n.embedding, retain_graph=True)
    gz_n, = torch.autograd.grad(on["vq_loss"], z)
    ge_s, = torch.autograd.grad(os_["vq_loss"], s.embedding, retain_graph=True)
    gz_s, = torch.autograd.grad(os_["vq_loss"], z)
    assert torch.allclose(ge_s, 0.25 * ge_n, atol=1e-12)               # 코드북 쪽이 beta배로 약해짐
    assert torch.allclose(gz_s, gz_n / 0.25, atol=1e-12)               # 인코더 쪽이 1/beta배(4배)로 강해짐


def test_perplexity_bounds():
    assert math.isclose(float(perplexity(torch.full((16,), 5.0, dtype=DTYPE))), 16.0, rel_tol=1e-7)
    c = torch.zeros(16, dtype=DTYPE)
    c[3] = 7
    assert math.isclose(float(perplexity(c)), 1.0, rel_tol=1e-6)


# ---------------------------------------------------------------- 작은 전체 모델
def test_tiny_model_shapes_and_gradient_routes():
    x = rnd(2, 3, 16, 16, seed=24)
    m = TinyVQVAE(seed=0)
    out = m(x)
    assert out["z_e"].shape == (2, 8, 4, 4) and out["x_hat"].shape == x.shape
    assert out["indices"].shape == (2, 4, 4) and int(out["indices"].max()) < 16
    assert conv_out_len(conv_out_len(16, 4, 2, 1), 4, 2, 1) == 4
    assert math.isfinite(float(out["loss"].detach()))
    assert torch.equal(out["loss"], m(x)["loss"])                      # 결정적

    out["recon"].backward()                                           # 재구성 항: 디코더와 인코더(STE)만
    assert float(m.enc[0].weight.grad.norm()) > 0 and float(m.dec[0].weight.grad.norm()) > 0
    assert m.vq.embedding.grad is None

    m.zero_grad(set_to_none=True)
    m(x)["codebook_loss"].backward()                                   # 코드북 항: 코드북만
    assert m.vq.embedding.grad is not None and float(m.vq.embedding.grad.norm()) > 0
    assert m.enc[0].weight.grad is None and m.dec[0].weight.grad is None

    m.zero_grad(set_to_none=True)
    m(x)["commit_loss"].backward()                                     # commitment 항: 인코더만
    assert float(m.enc[0].weight.grad.norm()) > 0
    assert m.vq.embedding.grad is None and m.dec[0].weight.grad is None


# ---------------------------------------------------------------- ELBO와 비트율 산술
def test_kl_of_deterministic_posterior_with_uniform_prior_is_log_K():
    for K in (2, 16, 512):
        assert math.isclose(elbo_kl_deterministic(K), math.log(K), rel_tol=1e-12)
    assert math.isclose(elbo_kl_deterministic(512, 640), 640 * math.log(512), rel_tol=1e-12)


def test_marginal_likelihood_bound_is_monotonicity_not_jensen():
    """log p(x) = log sum_k p(x|z_k) p(z_k) >= log p(x|z_j) p(z_j) 은 합이 한 항보다 크다는 것(양수 항의 단조성)이다."""
    lik = torch.tensor([0.02, 0.5, 0.11], dtype=DTYPE)                 # p(x|z_k), 임의의 양수
    prior = torch.full((3,), 1 / 3, dtype=DTYPE)
    log_px = torch.log((lik * prior).sum())
    for j in range(3):
        assert float(log_px) >= float(torch.log(lik[j] * prior[j]))
    j = int(lik.argmax())
    elbo = torch.log(lik[j]) - math.log(3)                              # 식 3의 ELBO(결정적 q): log p(x|z_j) - log K
    assert float(elbo) <= float(log_px) + 1e-15
    assert math.isclose(float(elbo), float(torch.log(lik[j] * prior[j])), rel_tol=1e-12)


def test_rate_and_compression_arithmetic_of_the_paper():
    r = compression_ratio(128, 128, 3, 8, 32, 32, 1, 512)               # 4.2절
    assert math.isclose(r, 393216 / 9216, rel_tol=1e-12) and math.isclose(r, 42.6667, abs_tol=1e-4)
    assert math.floor(r * 10) / 10 == 42.6 and round(r, 1) == 42.7     # 논문 "≈ 42.6"은 버림
    assert rate_bits(512, 3) == 27 and 27 < 32                          # DM-Lab 2단계: float32보다 작음
    assert rate_bits(512, 8 * 8 * 10) == 5760
    assert math.isclose(5760 / (32 * 32 * 3), 1.875)                    # CIFAR10, K=512일 때 격자의 비트/차원
    assert 2 ** 6 == 64 and 40960 // 128 == 320 and math.isclose(40960 / 16000, 2.56)
    assert 16000 / 640 == 25 and math.isclose(25 * math.log2(128), 175.0)   # 음소 실험: 25 Hz, 7비트


# ---------------------------------------------------------------- 부록 A.1: EMA
def _clusters():
    e0 = torch.tensor([[0., 0.], [10., 0.], [0., 10.]], dtype=DTYPE)
    z = torch.tensor([[0.5, 0.2], [-0.3, 0.4], [0.1, -0.2],             # 코드 0: 3점
                      [10.4, 0.3], [9.4, -0.6],                         # 코드 1: 2점
                      [0.2, 10.5]], dtype=DTYPE)                        # 코드 2: 1점
    return e0, z


def test_ema_with_zero_init_gives_cluster_mean_at_every_step():
    """고정된 배치를 반복하면 N_t = (1-g^t) n, m_t = (1-g^t) S 이므로 e_t = S/n (모든 t에서 정확히 평균)."""
    e0, z = _clusters()
    g = 0.99
    s = ema_init_paper(3, 2, e0)
    n = torch.tensor([3., 2., 1.], dtype=DTYPE)
    means = torch.stack([z[:3].mean(0), z[3:5].mean(0), z[5:].mean(0)])
    for t in range(1, 31):
        s = ema_update_paper(s, z, g)
        assert torch.allclose(s.N, (1 - g ** t) * n, atol=1e-13)
        assert torch.allclose(s.e, means, atol=1e-10)


def test_ema_gamma_zero_is_one_kmeans_step_and_equals_one_sgd_step_on_the_codebook_loss():
    e0, z = _clusters()
    s = ema_update_paper(ema_init_paper(3, 2, e0), z, 0.0)
    means = torch.stack([z[:3].mean(0), z[3:5].mean(0), z[5:].mean(0)])
    assert torch.allclose(s.e, means, atol=1e-12)
    # 같은 결과: 항 sum_j ||z_j - e_i||^2 에 학습률 1/(2 n_i)로 경사 한 걸음 (식 5의 닫힌 해)
    e = torch.nn.Parameter(e0.clone())
    k = nearest_code(z, e0)
    loss = ((z - e[k]) ** 2).sum()
    loss.backward()
    n = torch.bincount(k, minlength=3).to(DTYPE)
    stepped = e.detach() - e.grad / (2 * n[:, None])
    assert torch.allclose(stepped, means, atol=1e-12)


def test_ema_unused_code_is_frozen_in_paper_form():
    """식 (8)은 N과 m이 같은 비율(g)로 줄어 e = m/N 이 변하지 않는다: 쓰이지 않는 코드는 그 자리에 머문다."""
    e0, z = _clusters()
    s = ema_update_paper(ema_init_paper(3, 2, e0), z, 0.9)
    e_before, N_before = s.e[2].clone(), float(s.N[2])
    z_no2 = z[:5]
    for _ in range(20):
        s = ema_update_paper(s, z_no2, 0.9)
    assert float(s.N[2]) < N_before * 0.9 ** 20 * 1.0000001
    assert torch.allclose(s.e[2], e_before, atol=1e-12)


def test_ema_official_init_transient_closed_form():
    """공식 구현 v1 브랜치의 초기화 N0=0, m0=e0 (평활 없음, eps=0): e_t = 평균 + g^t/(1-g^t) * e0 / n_i. 첫 스텝에서 e0의 99/n_i배가 얹힌다."""
    e0, z = _clusters()
    e0 = e0 + 1.0                                                      # 0이 아닌 초기 임베딩
    g, n = 0.99, torch.tensor([3., 2., 1.], dtype=DTYPE)
    means = torch.stack([z[:3].mean(0), z[3:5].mean(0), z[5:].mean(0)])
    s = ema_init_sonnet(e0)
    # 평균에 가까운 배정이 유지되도록 코드가 크게 움직이지 않는 구간만 본다 (배정이 바뀌면 닫힌 식이 적용되지 않음)
    for t in range(1, 6):
        z_fixed = z
        s_new = ema_update_sonnet(s, z_fixed, g, eps=0.0)
        s = EMAState(s_new.N, s_new.m, s_new.e)
        want = means + (g ** t / (1 - g ** t)) * e0 / n[:, None]
        assert nearest_code(z, e0).tolist() == [0, 0, 0, 1, 1, 2]       # 닫힌 식은 e0 기준 배정이 유지될 때의 값
        assert torch.allclose(s.m / s.N[:, None], want, atol=1e-9)
        # 이 단계에서는 m/N 이 갱신된 임베딩이지만 다음 스텝의 배정은 s.e로 한다: e0 고정 배정을 위해 s.e를 e0로 되돌림
        s = EMAState(s.N, s.m, e0)
    assert float(((g / (1 - g)) * e0[0] / 3).norm()) > 30 * float(e0[0].norm())          # 첫 스텝의 얹힘이 e0의 33배


def test_ema_official_laplace_smoothing_throws_a_never_used_code_far_away():
    """v1 브랜치: 평활(eps=1e-5)이 있으면 한 번도 안 쓰인 코드는 m/N 의 분모가 약 eps라 첫 갱신에서 e0의 약 1e5배로 튀어 나간다."""
    e0 = torch.tensor([[0., 0.], [10., 0.], [0., 10.], [40., 40.]], dtype=DTYPE) + 0.5
    z = torch.tensor([[0.5, 0.2], [0.3, 0.4], [10.4, 0.3], [0.2, 10.5], [0.6, 0.5], [10.1, 0.2]], dtype=DTYPE)
    s = ema_update_sonnet(ema_init_sonnet(e0), z, 0.99)
    assert int(torch.bincount(nearest_code(z, e0), minlength=4)[3]) == 0
    ratio = float(s.e[3].norm() / e0[3].norm())
    assert 5e4 < ratio < 2e5                                           # 약 0.99/1e-5
    assert float(s.e[0].norm()) < 100 * float(e0[0].norm())             # 쓰인 코드는 e0의 수십 배 이내


def test_ema_official_v2_debiased_has_no_transient_and_sends_unused_code_to_the_origin():
    """v2 브랜치는 숨은 값을 0에서 시작해 1-g^t로 나눈다: 평활이 없으면 모든 t에서 군집 평균, 평활이 있으면
    한 번도 배정되지 않은 코드는 m=0이라 e = 0/N^ = 0 (원점)이 된다."""
    e0 = torch.tensor([[0., 0.], [10., 0.], [0., 10.], [40., 40.]], dtype=DTYPE) + 0.5
    z = torch.tensor([[0.5, 0.2], [0.3, 0.4], [10.4, 0.3], [0.2, 10.5], [0.6, 0.5], [10.1, 0.2]], dtype=DTYPE)
    means = torch.stack([z[[0, 1, 4]].mean(0), z[[2, 5]].mean(0), z[[3]].mean(0)])
    s = ema_init_sonnet_v2(e0)
    for _ in range(5):
        s = ema_update_sonnet_v2(s, z, 0.99, eps=0.0)
        assert torch.allclose(s.e[:3], means, atol=1e-10)
        s = type(s)(s.hN, s.hm, s.t, torch.cat([e0[:3], s.e[3:]]))      # 배정을 e0 기준으로 고정
    s = ema_update_sonnet_v2(ema_init_sonnet_v2(e0), z, 0.99)           # 평활 eps = 1e-5
    assert torch.count_nonzero(s.e[3]).item() == 0
    assert torch.allclose(s.e[:3], means, rtol=1e-4)


def test_determinism_of_everything():
    z, e = rnd(20, 4, seed=30), rnd(7, 4, seed=31)
    assert torch.equal(nearest_code(z, e), nearest_code(z.clone(), e.clone()))
    assert _vq()(z)["vq_loss"].item() == _vq()(z)["vq_loss"].item()
