"""minimal_impl.py 검산. 학습 없음: 무작위 초기화, 순전파, 손실, autograd 기울기 값 한 번.

실행: python -m pytest analysis -q   (CPU, 스레드 1, 1 GB 미만)
"""
import math

import pytest
import torch
import torch.nn.functional as F

import minimal_impl as M


def rand_z(n2=16, d=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n2, d, generator=g, dtype=torch.float64)


def equal_cosine_vectors(n2, c):
    """모든 쌍의 코사인이 정확히 c인 n2개 단위 벡터(차원 n2 + 1)."""
    e = torch.eye(n2 + 1, dtype=torch.float64)
    return math.sqrt(c) * e[n2] + math.sqrt(1 - c) * e[:n2]


# ---------------------------------------------------------------- 손실 (식 1, 알고리즘 1)
def test_positive_index_pairs_even_odd():
    assert M.positive_index(6).tolist() == [1, 0, 3, 2, 5, 4]


@pytest.mark.parametrize("tau", [0.05, 0.1, 0.5, 1.0])
def test_nt_xent_equals_2n_minus_1_class_cross_entropy(tau):
    z = rand_z()
    assert M.nt_xent_loss(z, tau).item() == pytest.approx(M.nt_xent_as_cross_entropy(z, tau).item(), rel=1e-12)


def test_nt_xent_matches_explicit_eq1_sum():
    z = rand_z(8, 5)
    tau = 0.2
    zn = F.normalize(z, dim=1)
    tot = 0.0
    for i in range(8):
        j = i ^ 1
        den = sum(math.exp((zn[i] @ zn[k]).item() / tau) for k in range(8) if k != i)
        tot += -math.log(math.exp((zn[i] @ zn[j]).item() / tau) / den)
    assert M.nt_xent_loss(z, tau).item() == pytest.approx(tot / 8, rel=1e-12)


def test_algorithm1_loss_is_mean_over_both_directions():
    z = rand_z(10, 7)
    l = M.nt_xent_per_anchor(z, 0.3)
    n = 5
    alg1 = sum(l[2 * k] + l[2 * k + 1] for k in range(n)) / (2 * n)
    assert alg1.item() == pytest.approx(M.nt_xent_loss(z, 0.3).item(), rel=1e-12)


@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("tau", [0.1, 1.0])
@pytest.mark.parametrize("c", [0.0, 0.5, 0.9])
def test_all_similarities_equal_gives_log_2n_minus_1(n, tau, c):
    """모든 유사도가 같으면 softmax가 균등이라 손실은 log(2N-1). tau, c와 무관."""
    z = equal_cosine_vectors(2 * n, c)
    assert M.nt_xent_loss(z, tau).item() == pytest.approx(math.log(2 * n - 1), abs=1e-12)


def test_official_two_view_form_is_twice_paper_loss():
    z = rand_z(16, 12)
    two = M.nt_xent_two_view_form(z[0::2], z[1::2], 0.1)
    assert two.item() == pytest.approx(2 * M.nt_xent_loss(z, 0.1).item(), rel=1e-12)


def test_interleave_layout():
    a, b = torch.arange(6.0).view(3, 2), 10 + torch.arange(6.0).view(3, 2)
    z = M.interleave(a, b)
    assert torch.equal(z[0::2], a) and torch.equal(z[1::2], b)


def test_loss_is_scale_invariant_with_l2_normalization():
    z = rand_z()
    assert M.nt_xent_loss(3.7 * z, 0.1).item() == pytest.approx(M.nt_xent_loss(z, 0.1).item(), rel=1e-12)


def test_loss_bounds_with_normalization():
    """코사인은 [-1, 1]이므로 loss의 하한은 s+=1, s-=-1, 상한은 s+=-1, s-=+1일 때."""
    n2, tau = 8, 0.5
    lo = math.log(1 + (n2 - 2) * math.exp(-2 / tau))
    hi = math.log(1 + (n2 - 2) * math.exp(2 / tau))
    # 하한: 양성 쌍만 같은 방향, 나머지는 서로 가능한 한 반대(완전히 -1은 불가하므로 하한은 닫혀 있지 않다)
    for seed in range(5):
        v = M.nt_xent_loss(rand_z(n2, 16, seed), tau).item()
        assert lo <= v <= hi
    # 하한에 가까운 구성: 양성은 같은 벡터, 서로 다른 쌍은 정사각 직교
    z = torch.repeat_interleave(torch.eye(4, dtype=torch.float64), 2, dim=0)
    assert M.nt_xent_loss(z, tau).item() == pytest.approx(math.log(1 + (n2 - 2) * math.exp(-1 / tau)), rel=1e-12)


def test_without_normalization_loss_can_go_to_zero_by_scaling():
    """표 5 'No' 행의 직관: 정규화가 없으면 노름을 키워 로짓 격차를 얼마든지 키울 수 있다. 정규화 있으면 불가."""
    n = 4
    zs = []
    u = torch.eye(8, dtype=torch.float64)
    base = torch.repeat_interleave(u[:n], 2, dim=0)  # 양성은 같고 서로 다른 쌍은 직교
    prev = None
    for lam in [1.0, 3.0, 10.0, 30.0]:
        v = M.nt_xent_loss(lam * base, tau=10.0, normalize=False).item()
        assert prev is None or v < prev
        prev = v
    assert prev < 1e-6
    assert M.nt_xent_loss(30 * base, tau=10.0, normalize=True).item() > 0.1


# ---------------------------------------------------------------- 표 2 기울기와 음성 가중치
def _setup(tau, m=12, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    u = F.normalize(torch.randn(d, generator=g, dtype=torch.float64), dim=0)
    vp = F.normalize(u + 0.5 * torch.randn(d, generator=g, dtype=torch.float64), dim=0)
    vn = F.normalize(torch.randn(m, d, generator=g, dtype=torch.float64), dim=1)
    return u, vp, vn


@pytest.mark.parametrize("tau", [0.05, 0.1, 0.5, 1.0])
def test_table2_gradient_matches_autograd(tau):
    """표 2: 입력이 이미 정규화된 벡터라고 보고 u에 대한 (-loss)의 기울기. 정규화 층을 거치지 않는 u로 확인."""
    u, vp, vn = _setup(tau)
    u = u.clone().requires_grad_(True)
    cand = torch.cat([vp[None], vn], 0)
    neg_loss = u @ vp / tau - torch.logsumexp(cand @ u / tau, 0)
    (g,) = torch.autograd.grad(neg_loss, u)
    assert torch.allclose(g, M.table2_grad(u.detach(), vp, vn, tau), atol=1e-12)


def test_gradient_through_l2_normalization_is_projected_table2():
    """z에 대한 실제 기울기는 표 2의 기울기를 접평면에 사영하고 1/|z|를 곱한 것(정규화 층의 야코비안)."""
    tau = 0.2
    u, vp, vn = _setup(tau)
    z = (2.5 * u).clone().requires_grad_(True)
    un = F.normalize(z, dim=0)
    cand = torch.cat([vp[None], vn], 0)
    neg_loss = un @ vp / tau - torch.logsumexp(cand @ un / tau, 0)
    (g,) = torch.autograd.grad(neg_loss, z)
    t2 = M.table2_grad(u, vp, vn, tau)
    expect = (t2 - (t2 @ u) * u) / z.norm()
    assert torch.allclose(g, expect, atol=1e-12)
    assert abs((g @ z).item()) < 1e-12  # 노름 방향 기울기는 0


def test_negative_weight_is_softmax_of_similarity_over_tau():
    u, vp, vn = _setup(0.1)
    p = M.pos_neg_weights(u, vp, vn, 0.1)
    assert p.sum().item() == pytest.approx(1.0)
    s = torch.cat([(vp @ u)[None], vn @ u])
    assert torch.allclose(p, torch.softmax(s / 0.1, 0))
    # 음성끼리의 상대 가중치는 exp((s_a - s_b)/tau)
    a, b = 3, 7
    assert (p[1 + a] / p[1 + b]).item() == pytest.approx(math.exp(((vn[a] - vn[b]) @ u).item() / 0.1), rel=1e-10)


def test_hard_negatives_dominate_as_tau_shrinks():
    """음성 가중치의 유효 개수(1/sum q^2)가 tau가 작을수록 단조롭게 줄어든다(어려운 음성에 몰림)."""
    u, vp, vn = _setup(1.0, m=200, d=16, seed=3)
    eff = []
    for tau in [10.0, 1.0, 0.5, 0.1, 0.05, 0.01]:
        p = M.pos_neg_weights(u, vp, vn, tau)[1:]
        eff.append(M.effective_count(p).item())
    assert all(a > b for a, b in zip(eff, eff[1:]))
    assert eff[0] > 0.95 * 200 and eff[-1] < 5


def test_gradient_weight_on_hardest_negative_grows_as_tau_shrinks():
    u, vp, vn = _setup(1.0, m=100, d=16, seed=5)
    hard = (vn @ u).argmax().item()
    shares = []
    for tau in [10.0, 1.0, 0.1, 0.02]:
        p = M.pos_neg_weights(u, vp, vn, tau)[1:]
        shares.append((p[hard] / p.sum()).item())
    assert all(a < b for a, b in zip(shares, shares[1:]))


def test_margin_loss_gradient_has_no_negative_reweighting_but_ntxent_does():
    """표 2: margin의 음성 기울기는 -v- (계수 1, 활성일 때). NT-Xent는 어려운 음성에 큰 계수 p_k/tau."""
    u, vp, vn = _setup(0.1, m=2)
    s = vn @ u
    hard, easy = (0, 1) if s[0] > s[1] else (1, 0)
    p = M.pos_neg_weights(u, vp, vn, 0.1)[1:]
    assert p[hard] > p[easy]  # NT-Xent: 계수가 다름
    # margin: 두 음성의 계수는 둘 다 1(활성이면)로 같다 -> 비율 1
    assert (p[hard] / p[easy]).item() == pytest.approx(math.exp((s[hard] - s[easy]).item() / 0.1), rel=1e-10)


def test_random_unit_embeddings_entropy_close_to_log_k_at_tau_1():
    """표 5의 Entropy 열(tau=1에서 8.3): 코사인 퍼짐이 작으면 softmax 엔트로피는 log K에 가깝다.
    d=128 무작위 단위 벡터에서 K=4096후보의 엔트로피 ~ log K - var(s)/(2 tau^2)."""
    g = torch.Generator().manual_seed(0)
    d, k = 128, 4096
    c = F.normalize(torch.randn(k, d, generator=g, dtype=torch.float64), dim=1)
    u = F.normalize(torch.randn(d, generator=g, dtype=torch.float64), dim=0)
    s = c @ u
    p = torch.softmax(s / 1.0, 0)
    ent = -(p * p.log()).sum().item()
    assert math.log(k) - 0.02 < ent <= math.log(k)
    p = torch.softmax(s / 0.05, 0)
    assert -(p * p.log()).sum().item() < math.log(k) - 1.0


# ---------------------------------------------------------------- 정렬·균일성
def test_nt_xent_equals_alignment_plus_uniformity_form_exactly():
    z = rand_z(24, 16)
    for tau in [0.1, 0.5, 1.0]:
        assert M.nt_xent_loss(z, tau).item() == pytest.approx(
            M.nt_xent_alignment_uniformity_form(z, tau).item(), rel=1e-11)


def test_alignment_is_zero_for_identical_views_and_two_for_orthogonal():
    z = F.normalize(rand_z(8, 16), dim=1)
    assert M.alignment(z, z).item() == 0.0
    a = torch.eye(4, dtype=torch.float64)
    b = torch.roll(a, 1, 0)
    assert M.alignment(a, b).item() == pytest.approx(2.0)


def test_uniformity_collapse_vs_spread():
    d = 64
    collapsed = F.normalize(torch.ones(50, d, dtype=torch.float64), dim=1)
    assert M.uniformity(collapsed).item() == pytest.approx(0.0, abs=1e-12)
    spread = F.normalize(rand_z(400, d), dim=1)
    # 단위 구에서 ||x-y||^2 ~ 2 이므로 log E exp(-2 * 2) ~ -4
    assert M.uniformity(spread).item() == pytest.approx(-4.0, abs=0.15)
    # 저랭크(차원 붕괴)는 균일성이 나쁘다
    low = F.normalize(rand_z(400, 3) @ torch.randn(3, d, dtype=torch.float64), dim=1)
    assert M.uniformity(low).item() > M.uniformity(spread).item()


# ---------------------------------------------------------------- 모델: f, g, 두 뷰 배치
def test_projection_head_shapes_and_modes():
    h = torch.randn(5, 64)
    assert M.ProjectionHead(64, 32, "nonlinear")(h).shape == (5, 32)
    assert M.ProjectionHead(64, 32, "linear")(h).shape == (5, 32)
    assert torch.equal(M.ProjectionHead(64, 32, "none")(h), h)
    with pytest.raises(ValueError):
        M.ProjectionHead(64, 32, "mlp3")


def test_projection_head_is_relu_two_layer():
    torch.manual_seed(0)
    g = M.ProjectionHead(8, 4)
    h = torch.randn(3, 8)
    assert torch.allclose(g(h), F.relu(h @ g.l1.weight.T) @ g.l2.weight.T)
    assert g.l1.bias is None and g.l2.bias is None  # W(2) sigma(W(1) h)


def test_nonlinear_head_is_not_linear_and_linear_head_is():
    torch.manual_seed(0)
    h1, h2 = torch.randn(3, 8), torch.randn(3, 8)
    for mode, lin in [("linear", True), ("nonlinear", False)]:
        g = M.ProjectionHead(8, 4, mode)
        assert torch.allclose(g(h1 + h2), g(h1) + g(h2), atol=1e-6) == lin


def test_forward_shapes_and_two_view_batch_layout():
    torch.manual_seed(0)
    x = torch.rand(3, 3, 32, 32)
    gen = torch.Generator().manual_seed(1)
    b = M.two_view_batch(x, gen)
    assert b.shape == (6, 3, 32, 32)
    h, z = M.SimCLR(d_h=16, d_z=8)(b)
    assert h.shape == (6, 16) and z.shape == (6, 8)
    assert M.nt_xent_loss(z, 0.1).isfinite()
    # 같은 이미지의 두 뷰는 서로 다른 증강
    assert not torch.allclose(b[0], b[1])


def test_random_init_two_views_of_same_image_are_not_more_similar_than_chance():
    """학습 전이라 양성 쌍이 특별히 가깝지 않음: 초기 손실이 log(2N-1) 근처(유사도 퍼짐이 작을 때)."""
    torch.manual_seed(0)
    x = torch.rand(4, 3, 32, 32)
    gen = torch.Generator().manual_seed(2)
    _, z = M.SimCLR(16, 8)(M.two_view_batch(x, gen))
    assert abs(M.nt_xent_loss(z, 1.0).item() - math.log(7)) < 0.5


def test_autograd_gradient_of_loss_exists_and_has_no_update():
    """가중치 갱신 없이 기울기 값만 한 번 계산. 가중치는 변하지 않는다."""
    torch.manual_seed(0)
    m = M.SimCLR(16, 8)
    before = [p.detach().clone() for p in m.parameters()]
    x = torch.rand(2, 3, 16, 16)
    _, z = m(M.two_view_batch(x, torch.Generator().manual_seed(0)))
    M.nt_xent_loss(z, 0.5).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, m.parameters()))


# ---------------------------------------------------------------- 증강 (부록 A)
def _gen(s=0):
    return torch.Generator().manual_seed(s)


def test_crop_identity_when_full_box_no_flip():
    x = torch.rand(2, 3, 16, 16)
    p = {"w": torch.ones(2), "h": torch.ones(2), "cx": torch.zeros(2), "cy": torch.zeros(2),
         "flip": torch.zeros(2, dtype=torch.bool)}
    assert torch.allclose(M.apply_crop(x, p), x, atol=1e-5)


def test_crop_flip_mirrors_horizontally():
    x = torch.rand(1, 3, 16, 16)
    p = {"w": torch.ones(1), "h": torch.ones(1), "cx": torch.zeros(1), "cy": torch.zeros(1),
         "flip": torch.ones(1, dtype=torch.bool)}
    assert torch.allclose(M.apply_crop(x, p), x.flip(-1), atol=1e-5)


def test_crop_params_area_and_aspect_ranges():
    p = M.sample_crop_params(20000, _gen())
    area, ratio = p["w"] * p["h"], p["w"] / p["h"]
    # 한 변을 1로 자르면 넓이가 줄 수 있다. 하한 0.08은 종횡비 범위에서 최대 0.75배까지만 줄어든다.
    assert (area >= 0.08 * 0.75).all()
    assert ratio.min() >= 0.5 and ratio.max() <= 2.0
    assert 0.45 < p["flip"].float().mean() < 0.55
    # 상자가 이미지 안에 있다
    assert ((p["cx"].abs() + p["w"]) <= 1 + 1e-6).all() and ((p["cy"].abs() + p["h"]) <= 1 + 1e-6).all()


def test_crop_scale_distribution_mean():
    """scale ~ U(0.08, 1)이고 자름이 드물게 생기므로 평균 넓이는 약 0.54 근방(0.54 이하)."""
    p = M.sample_crop_params(50000, _gen(1))
    assert 0.45 < (p["w"] * p["h"]).mean() < 0.56


def test_color_jitter_strength_zero_is_identity():
    x = torch.rand(4, 3, 8, 8)
    assert torch.allclose(M.color_jitter(x, _gen(), strength=0.0), x, atol=1e-5)


def test_color_jitter_stays_in_unit_range_and_changes_image():
    x = torch.rand(8, 3, 16, 16)
    y = M.color_jitter(x, _gen(), strength=1.0)
    assert y.min() >= 0 and y.max() <= 1
    assert (y - x).abs().mean() > 0.01


def test_hue_rotation_preserves_luma_and_zero_is_identity():
    x = torch.rand(3, 3, 8, 8)
    assert torch.allclose(M._hue_rotate(x, torch.zeros(3)), x, atol=1e-5)
    y = M._hue_rotate(x, torch.tensor([0.1, -0.2, 0.15]))
    assert torch.allclose(M._gray(y), M._gray(x), atol=1e-4)  # YIQ의 Y는 보존


def test_color_distortion_probabilities():
    """jitter 확률 0.8, 회색조 확률 0.2: 회색조가 된 비율을 센다(jitter 뒤 회색조라 채널 동일)."""
    x = torch.rand(4000, 3, 4, 4)
    y = M.color_distortion(x, _gen(), strength=1.0)
    is_gray = ((y[:, 0] - y[:, 1]).abs().amax(dim=(1, 2)) < 1e-6) & ((y[:, 1] - y[:, 2]).abs().amax(dim=(1, 2)) < 1e-6)
    assert 0.17 < is_gray.float().mean() < 0.23


def test_gaussian_kernel_normalized_and_symmetric():
    k = M.gaussian_kernel(torch.tensor([0.1, 1.0, 2.0]), 9)
    assert torch.allclose(k.sum(1), torch.ones(3))
    assert torch.allclose(k, k.flip(1))
    assert k[0, 4] > 0.999  # sigma=0.1이면 거의 항등


def test_blur_preserves_constant_image_interior_and_reduces_variance():
    x = torch.rand(64, 3, 40, 40)
    y = M.random_blur(x, _gen(), p=1.0)
    assert y[:, :, 8:-8, 8:-8].var() < x[:, :, 8:-8, 8:-8].var()
    c = torch.full((2, 3, 40, 40), 0.3)
    assert torch.allclose(M.random_blur(c, _gen(), p=1.0)[:, :, 8:-8, 8:-8], c[:, :, 8:-8, 8:-8], atol=1e-5)
    # p=0이면 변화 없음
    assert torch.equal(M.random_blur(x, _gen(), p=0.0), x)


def test_augment_output_shape_range_and_determinism():
    x = torch.rand(4, 3, 32, 32)
    a = M.simclr_augment(x, _gen(7))
    b = M.simclr_augment(x, _gen(7))
    assert a.shape == x.shape and a.min() >= -1e-6 and a.max() <= 1 + 1e-6
    assert torch.equal(a, b)


# ---------------------------------------------------------------- 산술 (2.2, 2.3절, 표 6)
def test_negatives_per_positive_matches_paper():
    assert M.negatives_per_positive(8192) == 16382  # 2.2절
    assert M.negatives_per_positive(4096) == 8190


def test_lr_scaling_matches_default_setting():
    assert M.scaled_lr(4096) == pytest.approx(4.8)  # 2.3절


def test_similarity_matrix_memory():
    assert M.sim_matrix_bytes(4096) == 8192 ** 2 * 4  # 약 268 MB
    assert M.sim_matrix_bytes(8192) == 16384 ** 2 * 4  # 약 1.07 GB


def test_resnet50_params_match_table6():
    """표 6의 Param(M): ResNet-50 24, 2x 94, 4x 375 (분류층 제외)."""
    p = [M.resnet50_stats(w)[0] / 1e6 for w in (1, 2, 4)]
    assert [round(x) for x in p] == [24, 94, 375]


def test_resnet50_with_fc_is_25_6M_and_macs_about_4_1G():
    assert M.resnet50_stats(1, with_fc=True)[0] == 25_557_032  # 잘 알려진 ResNet-50 파라미터 수
    macs = M.resnet50_stats(1)[1]
    assert 4.0e9 < macs < 4.2e9
    # 원판(He 외 2016)은 첫 1x1에 stride: 약 3.8e9
    assert 3.7e9 < M.resnet50_stats(1, stride_on_3x3=False)[1] < 3.95e9


def test_width_multiplier_scales_macs_roughly_quadratically():
    m1, m2, m4 = (M.resnet50_stats(w)[1] for w in (1, 2, 4))
    assert 3.8 < m2 / m1 < 4.0 and 15 < m4 / m1 < 16.5


def test_training_cost_arithmetic_for_footnote_2():
    """각주 2: 128 TPU v3 코어, 배치 4096, 100에폭에 약 1.5시간. 총 FLOPs와 초당 처리량."""
    fl = M.training_cost(epochs=100, macs_per_image=4.1e9)
    assert 6.0e18 < fl < 6.6e18
    thr = 100 * 1_281_167 * 2 / (1.5 * 3600)
    assert 47_000 < thr < 48_000  # 이미지-뷰 / 초
