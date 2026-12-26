"""minimal_impl.py의 결정적 성질 테스트. 무작위 초기화는 시드 고정, 표본 평균 없음, 가중치 갱신 없음."""
import math

import pytest
import torch
import torch.nn.functional as Fn

import minimal_impl as M

torch.set_num_threads(1)
D = M.DTYPE
T = M.T
B, F, H, W, C = 2, 4, 4, 4, 16


def rand_x(seed=0, b=B, f=F, h=H, w=W, c=C):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, f, h, w, c, generator=g, dtype=D)


@pytest.fixture(scope="module")
def blk():
    return M.STBlock(C, 2, seed=3)


# ---------------------------------------------------------------- 1x3x3 합성곱
def test_conv_1x3x3_equals_framewise_conv2d(blk):
    x = rand_x(1)
    w3 = blk.conv_w[:, :, None]                                   # (O, I, 1, 3, 3)
    y3 = Fn.conv3d(x.permute(0, 4, 1, 2, 3), w3, blk.conv_b, padding=(0, 1, 1)).permute(0, 2, 3, 4, 1)
    assert torch.allclose(blk.conv(x), y3, atol=1e-12)


def test_conv_does_not_mix_frames(blk):
    x = rand_x(2)
    x2 = x.clone()
    x2[:, 1] += torch.linspace(-1, 1, C, dtype=D) ** 3
    d = (blk.conv(x2) - blk.conv(x)).abs().amax(dim=(0, 2, 3, 4))
    assert d[1] > 1e-3 and torch.all(d[[0, 2, 3]] == 0)


# ---------------------------------------------------------------- 시간 attention을 끄면 프레임별 독립
def test_temporal_off_is_framewise_independent(blk):
    x = rand_x(3)
    y = blk(x, temporal="off")
    for f in range(F):
        yf = blk(x[:, f:f + 1], temporal="off")
        assert torch.allclose(y[:, f:f + 1], yf, atol=1e-12)


def test_temporal_off_perturbation_stays_in_frame(blk):
    x = rand_x(4)
    x2 = x.clone()
    x2[:, 2] += 0.5
    d = (blk(x2, "off") - blk(x, "off")).abs().amax(dim=(0, 2, 3, 4))
    assert d[2] > 1e-3 and torch.all(d[[0, 1, 3]] == 0)


def test_temporal_off_equals_out_of_value_projection(blk):
    """주의 행렬 = 단위행렬이면 시간 attention 출력은 wo(wv(LN(x)))."""
    x = rand_x(5)
    t = blk.ln2(x)
    expect = t @ blk.attn_t.wv @ blk.attn_t.wo
    assert torch.allclose(blk.temporal(x, "off"), expect, atol=1e-12)
    assert blk.attn_t.last_score_entries == 0


def test_single_frame_video_equals_image_mode(blk):
    """프레임 하나인 영상에서는 softmax가 원소 하나라 'full'과 'off'가 같다."""
    x = rand_x(6, f=1)
    assert torch.allclose(blk(x, "full"), blk(x, "off"), atol=1e-12)


def test_temporal_full_differs_from_off(blk):
    x = rand_x(7)
    assert (blk(x, "full") - blk(x, "off")).abs().max() > 1e-3


# ---------------------------------------------------------------- 시간 attention은 같은 공간 위치만 섞는다
def test_temporal_mixes_only_same_spatial_location(blk):
    x = rand_x(8)
    x2 = x.clone()
    x2[:, 1, 2, 3] += torch.linspace(-1, 1, C, dtype=D) ** 3        # 프레임 1의 (h=2, w=3). 상수 이동은 LayerNorm이 지우므로 채널마다 다르게
    d = (blk.temporal(x2) - blk.temporal(x)).abs().amax(dim=(0, 4))  # (F, H, W)
    mask = torch.zeros(H, W, dtype=torch.bool)
    mask[2, 3] = True
    assert torch.all(d[:, ~mask] == 0)
    assert torch.all(d[:, mask] > 1e-6)                            # 모든 프레임의 그 위치가 영향을 받음


def test_spatial_attention_mixes_only_within_frame(blk):
    x = rand_x(9)
    x2 = x.clone()
    x2[:, 1, 2, 3] += torch.linspace(-1, 1, C, dtype=D) ** 3
    d = (blk.spatial(x2) - blk.spatial(x)).abs().amax(dim=(0, 2, 3, 4))
    assert d[1] > 1e-6 and torch.all(d[[0, 2, 3]] == 0)


# ---------------------------------------------------------------- 프레임 순서에 대한 등변성
@pytest.mark.parametrize("mode", ["full", "off"])
def test_frame_permutation_equivariance_without_position_encoding(blk, mode):
    x = rand_x(10)
    perm = torch.tensor([2, 0, 3, 1])
    assert torch.allclose(blk(x[:, perm], mode), blk(x, mode)[:, perm], atol=1e-12)


def test_relative_position_breaks_permutation_equivariance_but_keeps_flip_with_flipped_table():
    b = M.STBlock(C, 2, seed=3, max_rel=F - 1)
    x = rand_x(11)
    perm = torch.tensor([2, 0, 3, 1])
    assert (b(x[:, perm]) - b(x)[:, perm]).abs().max() > 1e-4          # 일반 순열에는 등변이 아님
    flip = torch.arange(F - 1, -1, -1)
    y = b(x)
    b.attn_t.rel.data = b.attn_t.rel.data.flip(0)                      # a_r -> a_{-r}
    assert torch.allclose(b(x[:, flip]), y[:, flip], atol=1e-12)       # 뒤집은 표와 함께면 시간 뒤집기에 등변


def test_relative_position_logits_depend_only_on_offset():
    """상대 위치 키 항은 (i, j) 와 (i+1, j+1) 에서 같은 임베딩 a_{j-i}를 쓴다 (절대 시각 불필요)."""
    a = M.Attn(16, 2, seed=1, max_rel=3)
    L = 6
    i = torch.arange(L)
    idx = (i[None, :] - i[:, None]).clamp(-3, 3) + 3
    assert torch.equal(idx[:-1, :-1], idx[1:, 1:])


# ---------------------------------------------------------------- 영상 + 독립 이미지 프레임 (4.3.1)
def test_joint_mask_structure():
    m = M.joint_mask(3, 2)
    allowed = torch.isfinite(m)
    expect = torch.zeros(5, 5, dtype=torch.bool)
    expect[:3, :3] = True
    expect[3, 3] = expect[4, 4] = True
    assert torch.equal(allowed, expect)


def test_joint_training_video_part_unchanged_by_appended_images(blk):
    xv = rand_x(12, f=4)
    xi = rand_x(13, f=2)
    x = torch.cat([xv, xi], dim=1)
    y = blk(x, temporal=M.joint_mask(4, 2))
    assert torch.allclose(y[:, :4], blk(xv, "full"), atol=1e-12)


def test_joint_training_image_part_equals_single_frame_processing(blk):
    xv = rand_x(14, f=4)
    xi = rand_x(15, f=2)
    y = blk(torch.cat([xv, xi], dim=1), temporal=M.joint_mask(4, 2))
    for k in range(2):
        yi = blk(xi[:, k:k + 1], "off")
        assert torch.allclose(y[:, 4 + k:5 + k], yi, atol=1e-12)


def test_without_mask_images_contaminate_video(blk):
    xv = rand_x(16, f=4)
    xi = rand_x(17, f=2)
    y = blk(torch.cat([xv, xi], dim=1), "full")
    assert (y[:, :4] - blk(xv, "full")).abs().max() > 1e-3


# ---------------------------------------------------------------- 수용 영역
def _influence_count(fn, x, token):
    xx = x.clone().requires_grad_(True)
    y = fn(xx)
    f, h, w = token
    (g,) = torch.autograd.grad((y[:, f, h, w] * torch.linspace(0.3, 1.1, C, dtype=D)).sum(), xx)
    return int((g[0].abs().amax(dim=-1) > 0).sum())


def test_receptive_field_of_factorized_block_is_all_space_time(blk):
    x = rand_x(18)
    assert _influence_count(lambda t: blk(t, "full"), x, (1, 2, 1)) == F * H * W


def test_receptive_field_without_temporal_is_one_frame(blk):
    x = rand_x(19)
    assert _influence_count(lambda t: blk(t, "off"), x, (1, 2, 1)) == H * W


def test_temporal_only_receptive_field_is_one_spatial_location(blk):
    x = rand_x(20)
    assert _influence_count(lambda t: blk.temporal(t), x, (1, 2, 1)) == F


# ---------------------------------------------------------------- 계산량 산술
def test_score_entries_match_formulas(blk):
    x = rand_x(21)
    blk(x)
    heads = 2
    assert blk.attn_s.last_score_entries == B * F * heads * (H * W) ** 2
    assert blk.attn_t.last_score_entries == B * H * W * heads * F ** 2
    full = M.Attn(C, heads, seed=9)
    M.full3d_attention(full, x)
    assert full.last_score_entries == B * heads * (F * H * W) ** 2


@pytest.mark.parametrize("F_,HW", [(16, 1024), (16, 256), (16, 64), (9, 1024), (9, 256), (4, 16)])
def test_full_over_factorized_pairs_ratio_formula(F_, HW):
    r = M.pairs_full(F_, HW) / M.pairs_factorized(F_, HW)
    assert r == pytest.approx(F_ * HW / (F_ + HW), rel=1e-12)
    assert r < min(F_, HW)                                           # 항상 min(F, HW)보다 작다


def test_paper_scale_numbers():
    # 16x64x64 모델, 특징 맵 한 변 32, 16, 8에서 attention (부록 A.1의 'attention resolutions 8, 16, 32'를 한 변 길이로 읽음)
    r = {s: M.pairs_full(16, s * s) / M.pairs_factorized(16, s * s) for s in (32, 16, 8)}
    assert r[32] == pytest.approx(15.7538, abs=1e-3)
    assert r[16] == pytest.approx(15.0588, abs=1e-3)
    assert r[8] == pytest.approx(12.8, abs=1e-9)
    assert M.pairs_full(16, 1024) == 268435456
    assert M.pairs_factorized(16, 1024) == 16 * 1024 ** 2 + 1024 * 256


def test_joint_training_extra_cost():
    # 16프레임 영상에 독립 이미지 8장: 공간 attention은 프레임 수에 비례해 1.5배, 시간 attention 점수는 마스크로 막아도
    # 구현이 24x24를 모두 계산하면 (24/16)^2 = 2.25배, 영상 블록만 계산하면 그대로
    HW = 1024
    assert M.pairs_spatial(24, HW) / M.pairs_spatial(16, HW) == 1.5
    assert M.pairs_temporal(24, HW) / M.pairs_temporal(16, HW) == 2.25
    assert (16 ** 2 + 8) / 24 ** 2 == pytest.approx(0.4583, abs=1e-4)   # 실제로 필요한 쌍의 비율


def test_attn_flops_formula():
    assert M.attn_flops(10, 16) == 640


# ---------------------------------------------------------------- 식 (1)–(6) 스칼라 점검
@pytest.mark.parametrize("t,s_", [(0.7, 0.5), (0.9, 0.2), (0.3, 0.1)])
def test_eq3_posterior_equals_gaussian_product(t, s_):
    a_t, s_t = M.alpha_sigma(t)
    a_s, s_s = M.alpha_sigma(s_)
    c_z, c_x, var = M.posterior_params_eq3(a_s, s_s, a_t, s_t)
    c_z2, c_x2, var2 = M.posterior_params_product(a_s, s_s, a_t, s_t)
    assert (c_z - c_z2).abs() < 1e-12 and (c_x - c_x2).abs() < 1e-12 and (var - var2).abs() < 1e-12


def test_cfg_epsilon_conversion_printed_form_needs_alpha_one():
    a, s = M.alpha_sigma(0.6)
    z, xh = T(0.8), T(0.3)
    eps_true = (z - a * xh) / s
    # x̂ = (z - s eps)/a 로 되돌려 보면 올바른 식만 왕복이 맞는다
    assert abs((z - s * eps_true) / a - xh) < 1e-14
    assert abs(M.eps_from_xhat_correct(z, xh, a, s) - eps_true) < 1e-15
    assert abs(M.eps_from_xhat_as_printed(z, xh, a, s) - eps_true) > 0.05       # 인쇄된 식은 a != 1이면 다름
    a1 = T(1.0)
    assert abs(M.eps_from_xhat_as_printed(z, xh, a1, s) - M.eps_from_xhat_correct(z, xh, a1, s)) < 1e-15


def test_langevin_step_matches_score_form():
    """식 5: z - (1/2) d s eps + sqrt(d) s eps' 는 단계 크기 eta = d s^2 의 랑주뱅 갱신 z + (eta/2) score + sqrt(eta) eps' (score = -eps/s)."""
    a, s = M.alpha_sigma(0.4)
    delta = T(0.1)
    z, eps = T(0.7), T(-0.3)
    score = -eps / s
    eta = delta * s ** 2
    assert abs((z - 0.5 * delta * s * eps) - (z + 0.5 * eta * score)) < 1e-15
    assert abs(math.sqrt(delta) * s - math.sqrt(eta)) < 1e-15


# ---------------------------------------------------------------- 재구성 유도 (식 7)
TS = [0.9, 0.7, 0.5, 0.3, 0.1, 0.02]


@pytest.fixture(scope="module")
def gv():
    return M.GaussianVideo(da=2, db=3, seed=4)


def _zxa(gv, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(gv.d, generator=g, dtype=D), torch.randn(gv.da, generator=g, dtype=D)


@pytest.mark.parametrize("t", TS)
def test_exact_conditional_mean_is_xhat_plus_score_term(gv, t):
    """E[xb|z,xa] = x̂b(z) + (s^2/a) ∇_{zb} log q(xa|z) (3.1절 본문의 항등식)을 결합 가우스 조건화와 비교."""
    z, xa = _zxa(gv, 1)
    exact = gv.exact_conditional_mean_b(z, xa, t)
    rhs = gv.xhat(z, t)[gv.da:] + gv.exact_correction(z, xa, t)
    assert torch.allclose(exact, rhs, atol=1e-10)


@pytest.mark.parametrize("t", TS)
def test_closed_form_score_term_matches_autograd(gv, t):
    z, xa = _zxa(gv, 2)
    zz = z.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(gv.log_q_xa_given_z(zz, xa, t), zz)
    assert torch.allclose(g[gv.da:], gv.grad_log_q_xa_zb(z, xa, t), atol=1e-10)


@pytest.mark.parametrize("t", TS)
def test_eq7_closed_form_matches_autograd(gv, t):
    z, xa = _zxa(gv, 3)
    for wr in (1.0, 5.0):
        assert torch.allclose(M.eq7_gradient_autograd(gv, z, xa, t, wr), gv.eq7_correction(z, xa, t, wr), atol=1e-11)


@pytest.mark.parametrize("t", TS)
def test_eq7_is_exact_with_gaussian_approx_cov(gv, t):
    """식 7(wr=1)은 정확한 보정에서 P_aa를 (s^2/a^2) I로 바꾼 것과 같다."""
    a, s, _, A, P = gv.parts(t)
    z, xa = _zxa(gv, 4)
    r = xa - (A @ z)[:gv.da]
    approx_exact = (s * s / a) * A[:gv.da, gv.da:].T @ torch.linalg.solve((s * s / (a * a)) * torch.eye(gv.da, dtype=D), r)
    assert torch.allclose(approx_exact, gv.eq7_correction(z, xa, t, 1.0), atol=1e-11)


@pytest.mark.parametrize("t", TS)
def test_posterior_precision_ratio_at_least_one(gv, t):
    """사후 공분산이 s^2/a^2 I 보다 작아서 (s^2/a^2) P_aa^-1 의 고윳값이 모두 >= 1: 식 7(wr=1)은 보정을 모자라게 한다."""
    a, s, _, _, P = gv.parts(t)
    Paa = P[:gv.da, :gv.da]
    ev = torch.linalg.eigvalsh((s * s / (a * a)) * torch.linalg.inv(Paa))
    assert ev.min() >= 1 - 1e-12


def test_eq7_approximation_error_shrinks_as_noise_vanishes(gv):
    errs = []
    for t in TS:                                           # t가 작아질수록 (TS는 내림차순)
        z, xa = _zxa(gv, 5)
        ex = gv.exact_correction(z, xa, t)
        ap = gv.eq7_correction(z, xa, t, 1.0)
        errs.append(((ex - ap).norm() / ex.norm()).item())
    assert all(errs[i + 1] < errs[i] for i in range(len(errs) - 1))
    assert errs[-1] < 5e-3


def test_eq7_error_vanishes_for_flat_prior(gv):
    """사전분포를 크게 하면(C -> k C, 평평한 극한) 고정 t에서도 정확해진다."""
    errs = []
    for k in (1.0, 10.0, 1e3, 1e5):
        g2 = M.GaussianVideo(da=2, db=3, seed=4, scale=k)
        z, xa = _zxa(g2, 6)
        ex = g2.exact_correction(z, xa, 0.5)
        ap = g2.eq7_correction(z, xa, 0.5, 1.0)
        errs.append(((ex - ap).norm() / ex.norm()).item())
    assert all(errs[i + 1] < errs[i] for i in range(3)) and errs[-1] < 1e-3


def test_reconstruction_guidance_vs_replacement_gaussian(gv):
    """replacement(보정 없음)의 영(0) 보정 대비 식 7의 오차가 작다 (t=0.3): 보정 항이 정확한 보정과 같은 방향."""
    t = 0.3
    z, xa = _zxa(gv, 7)
    ex = gv.exact_correction(z, xa, t)
    ap = gv.eq7_correction(z, xa, t, 1.0)
    assert (ex - ap).norm() < ex.norm()                    # replacement의 오차는 ex.norm()
    assert float(ex @ ap) > 0


# ---------------------------------------------------------------- 식 8: 다운샘플
@pytest.mark.parametrize("k,expect", [(2, 2.0), (4, 4.0)])
def test_eq8_underweights_by_inverse_DDt_for_average_pooling(k, expect):
    Dm = M.avg_pool_matrix(4, k)
    exact, eq8, _ = M.eq8_ratio_flat_prior(Dm, 0.4)
    # exact = D^T (D D^T)^-1 r, eq8 = D^T r. (D D^T) = I/k 이므로 exact = k * eq8
    assert torch.allclose(exact, expect * eq8, atol=1e-10)


def test_eq8_2d_pooling_factor_four():
    D1 = M.avg_pool_matrix(3, 2)
    D2 = torch.kron(D1, D1)                                 # 2x2 평균 풀링 (3x3 <- 6x6)
    exact, eq8, _ = M.eq8_ratio_flat_prior(D2, 0.6)
    assert torch.allclose(exact, 4.0 * eq8, atol=1e-10)


def test_eq8_exact_for_frame_selection():
    """프레임(좌표)을 고르는 조건(영상 연장·보간)은 D D^T = I 라 식 7·8의 Gaussian 근사 공분산이 맞는다."""
    Dm = M.selection_matrix([0, 2, 5], 8)
    exact, eq8, _ = M.eq8_ratio_flat_prior(Dm, 0.4)
    assert torch.allclose(exact, eq8, atol=1e-12)
