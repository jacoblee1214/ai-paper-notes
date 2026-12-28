"""VideoMAE 최소 구현의 성질 테스트. 학습 없음, 무작위 초기화한 작은 모듈(차원 64, 토큰 64, 배치 2-4), CPU.

실행: python3 -m pytest analysis/test_minimal_impl.py -q
"""
import itertools
import math
from fractions import Fraction

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

import minimal_impl as M


def make(**kw):
    torch.manual_seed(0)
    return M.VideoMAE(**kw).eval()


def video(B=2, T=8, img=32, seed=1):
    return torch.randn(B, 3, T, img, img, generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- 튜브 마스크
@pytest.mark.parametrize("ratio", [0.75, 0.9, 0.95])
def test_tube_mask_is_identical_across_time(ratio):
    m = M.tube_mask(4, 8, 196, ratio, torch.Generator().manual_seed(0))
    assert M.is_tube(m, 8, 196)
    assert m.shape == (4, 8 * 196)


def test_tube_mask_differs_across_videos_and_random_mask_is_not_tube():
    g = torch.Generator().manual_seed(0)
    m = M.tube_mask(4, 8, 196, 0.9, g).reshape(4, 8, 196)[:, 0]
    assert not all((m[0] == m[i]).all() for i in range(1, 4))
    r = M.random_mask(2, 8, 196, 0.9, torch.Generator().manual_seed(0))
    assert not M.is_tube(r, 8, 196)


@pytest.mark.parametrize("ratio,masked,visible_total", [(0.9, 176, 160), (0.95, 186, 80), (0.75, 147, 392)])
def test_visible_token_counts_16x224(ratio, masked, visible_total):
    """16프레임 224 영상, 큐브 2x16x16이면 시간 칸 8개, 칸당 196개. 칸당 int(ratio*196)개를 가리므로
    90%는 176개(실제 비율 0.898), 보이는 토큰은 8 x 20 = 160."""
    assert M.n_masked_per_frame(ratio, 196) == masked
    m = M.tube_mask(3, 8, 196, ratio, torch.Generator().manual_seed(0))
    assert (m.sum(1) == 8 * masked).all()
    assert ((~m).sum(1) == visible_total).all()


def test_actual_ratio_is_floor_of_requested():
    for ratio in (0.9, 0.95):
        k = M.n_masked_per_frame(ratio, 196)
        assert k / 196 <= ratio < (k + 1) / 196


def test_bernoulli_tube_mask_counts_vary_so_batching_needs_exact_count():
    """논문 식(공간 위치마다 Bernoulli)은 영상마다 가린 수가 다르다. 평균은 ratio * S 근처, 그러나 같지 않다."""
    m = M.bernoulli_tube_mask(64, 8, 196, 0.9, torch.Generator().manual_seed(0))
    assert M.is_tube(m, 8, 196)
    per_video = m.reshape(64, 8, 196)[:, 0].sum(1)
    assert per_video.min() < per_video.max()
    assert abs(per_video.float().mean().item() - 0.9 * 196) < 3
    # 그래서 보이는 토큰을 [B, -1, C]로 모으는 공식 코드는 정확한 개수 판을 쓴다
    x = torch.randn(64, 8 * 196, 4)
    with pytest.raises(RuntimeError):
        x[~m].reshape(64, -1, 4)


def test_int_ratio_times_S_has_no_float_truncation_for_standard_ratios():
    """MAE의 int(L(1-r))는 L = 100, 400에서 어긋났다(`../mae/`). VideoMAE의 int(ratio * S)는 ratio = 0.75, 0.9, 0.95와
    S = 1..1024 전부에서 정확한 정수 나눗셈의 몫과 같다(S = 196 포함)."""
    for ratio, num, den in ((0.9, 9, 10), (0.95, 19, 20), (0.75, 3, 4)):
        bad = [S for S in range(1, 1025) if M.n_masked_per_frame(ratio, S) != (num * S) // den]
        assert bad == [], (ratio, bad[:5])


# ---------------------------------------------------------------- 정보 누출 (같은 위치의 보이는 짝)
def test_tube_masking_leaks_nothing_at_same_position_but_random_does():
    T, S = 8, 196
    g = torch.Generator().manual_seed(0)
    tube = M.tube_mask(4, T, S, 0.9, g)
    rnd = M.random_mask(4, T, S, 0.9, g)
    assert M.same_position_visible_fraction(tube, T, S) == 0.0
    assert M.adjacent_visible_fraction(tube, T, S) == 0.0
    assert M.same_position_visible_fraction(rnd, T, S) > 0.4  # 닫힌 식은 약 0.53
    assert M.adjacent_visible_fraction(rnd, T, S) > 0.1


def _enumerate_masks(N, M_):
    for ids in itertools.combinations(range(N), M_):
        m = torch.zeros(N, dtype=torch.bool)
        m[list(ids)] = True
        yield m


def test_random_leak_closed_forms_match_exact_enumeration():
    """작은 격자(시간 칸 3, 공간 위치 4, 토큰 12개, 9개 가림)의 모든 마스크 220개를 세어 닫힌 식과 정확히 같은지 본다."""
    T, S, N, M_ = 3, 4, 12, 9
    same_num = same_den = adj_num = adj_den = 0
    for m in _enumerate_masks(N, M_):
        mm = m[None]
        masked = int(m.sum())
        same_num += round(M.same_position_visible_fraction(mm, T, S) * masked) * 1
        same_den += masked
        adj_num += round(M.adjacent_visible_fraction(mm, T, S) * masked)
        adj_den += masked
    assert Fraction(same_num, same_den) == M.p_same_position_leak_random(N, M_, T)
    assert Fraction(adj_num, adj_den) == M.p_adjacent_leak_random(N, M_, T)


def test_leak_closed_form_values_for_16x224():
    N, T = 8 * 196, 8
    for ratio in (0.75, 0.9, 0.95):
        Mn = int(ratio * N)
        leak = float(M.p_same_position_leak_random(N, Mn, T))
        assert abs(leak - (1 - ratio ** (T - 1))) < 0.01  # N이 크면 1 - ratio^(T-1)에 가깝다
    assert abs(float(M.p_same_position_leak_random(N, int(0.9 * N), T)) - 0.5217) < 0.005


def test_frame_masking_leaves_adjacent_frames_for_masked_tokens():
    T, S = 8, 4
    m = M.frame_mask(1, T, S, 3, torch.Generator().manual_seed(0))
    mm = m.reshape(1, T, S)
    assert (mm == mm[:, :, :1]).all()  # 칸 안의 모든 위치가 같이 가려진다
    assert M.same_position_visible_fraction(m, T, S) == 1.0  # 가린 칸의 모든 토큰은 다른 칸에 같은 위치의 짝이 보인다


# ---------------------------------------------------------------- 인코더는 보이는 토큰만 본다
def test_encoder_input_length_and_independence_from_masked_cubes():
    m = make()
    mask = M.tube_mask(2, m.Tp, m.S, 0.75, torch.Generator().manual_seed(0))
    v = video()
    out = m.encoder(v, mask)
    assert out.shape == (2, int((~mask[0]).sum()), 64)
    # 가린 큐브의 픽셀을 모두 바꿔도 인코더 출력은 정확히 같다
    v2 = v.clone()
    cube_mask = mask.reshape(2, m.Tp, 4, 4)  # [B, t', h', w']
    for b in range(2):
        for t, h, w in cube_mask[b].nonzero().tolist():
            v2[b, :, 2 * t : 2 * t + 2, 8 * h : 8 * h + 8, 8 * w : 8 * w + 8] = torch.randn(3, 2, 8, 8)
    assert torch.equal(m.encoder(v2, mask), out)


def test_visible_only_encoder_equals_full_sequence_with_masked_keys_disabled():
    """보이는 토큰만 통과시키는 것은, 모든 토큰을 넣되 가린 토큰이 키가 되지 못하게 한 것과 같은 계산이다(1e-5)."""
    m = make()
    mask = M.tube_mask(2, m.Tp, m.S, 0.75, torch.Generator().manual_seed(1))
    v = video()
    a, b = m.encoder(v, mask), m.encoder.forward_full_masked_keys(v, mask)
    assert (a - b).abs().max() < 1e-5


def test_decoder_output_independent_of_visible_token_order():
    """공식 코드는 보이는 토큰을 원래 순서로 되돌리지 않고 위치 부호만 같은 순서로 뽑는다. 보이는 토큰의 순서를
    (위치 부호와 함께) 바꿔도 마스크 위치의 예측이 같음을 확인한다."""
    m = make()
    mask = M.tube_mask(1, m.Tp, m.S, 0.75, torch.Generator().manual_seed(2))
    v = video(B=1)
    x_vis = m.enc_to_dec(m.encoder(v, mask))
    pos = m.dec_pos.expand(1, -1, -1)
    pv, pm = pos[~mask].reshape(1, -1, 32), pos[mask].reshape(1, -1, 32)
    perm = torch.randperm(x_vis.shape[1], generator=torch.Generator().manual_seed(0))
    x1 = torch.cat([x_vis + pv, m.mask_token + pm], 1)
    x2 = torch.cat([(x_vis + pv)[:, perm], m.mask_token + pm], 1)
    n = pm.shape[1]
    assert (m.decoder(x1, n) - m.decoder(x2, n)).abs().max() < 1e-5


# ---------------------------------------------------------------- 손실은 가린 큐브에서만
def test_pred_has_only_masked_positions_and_loss_ignores_visible_targets():
    m = make()
    mask = M.tube_mask(2, m.Tp, m.S, 0.75, torch.Generator().manual_seed(0))
    v = video()
    pred = m(v, mask)
    assert pred.shape == (2, int(mask[0].sum()), m.out_dim)
    tgt = M.normalized_target(v, 2, 8)
    base = M.masked_mse(pred, tgt, mask)
    t2 = tgt.clone()
    t2[~mask] += 5.0  # 보이는 큐브의 목표를 바꿔도 손실은 그대로
    assert torch.equal(M.masked_mse(pred, t2, mask), base)
    t3 = tgt.clone()
    t3[mask] += 5.0  # 가린 큐브의 목표를 바꾸면 손실이 달라진다
    assert (M.masked_mse(pred, t3, mask) - base).abs() > 1.0


def test_gradient_of_dense_loss_is_zero_on_visible_positions():
    """모든 위치의 예측 텐서에 대해 같은 마스크 손실을 쓰면 보이는 위치의 기울기는 정확히 0이다."""
    B, N, D = 2, 64, 6
    mask = M.tube_mask(B, 4, 16, 0.75, torch.Generator().manual_seed(0))
    pred = torch.randn(B, N, D, requires_grad=True)
    tgt = torch.randn(B, N, D)
    loss = ((pred - tgt) ** 2)[mask].mean()
    loss.backward()
    assert (pred.grad[~mask] == 0).all() and (pred.grad[mask] != 0).any()


def test_model_loss_is_finite_and_uses_masked_cubes_gradient_path():
    m = make()
    mask = M.tube_mask(2, m.Tp, m.S, 0.75, torch.Generator().manual_seed(0))
    v = video()
    v.requires_grad_(True)
    loss = m.loss(v, mask)
    loss.backward()  # 기울기 값만 본다(가중치 갱신 없음)
    assert torch.isfinite(loss)
    assert v.grad is not None and torch.isfinite(v.grad).all()


def test_normalized_target_is_affine_invariant_and_standardized():
    v = video(B=1)
    a = M.normalized_target(v, 2, 8)
    b = M.normalized_target(3.0 * v + 0.7, 2, 8)
    assert (a - b).abs().max() < 1e-4
    x = M.cube_pixels(v, 2, 8)  # [1, N, 128, 3]
    n = (x - x.mean(-2, keepdim=True)) / x.var(-2, unbiased=True, keepdim=True).sqrt()
    assert n.mean(-2).abs().max() < 1e-5
    assert (n.var(-2, unbiased=True) - 1).abs().max() < 1e-4
    assert a.shape == (1, 4 * 16, 2 * 8 * 8 * 3)


def test_cube_pixels_matches_conv_embedding_grouping():
    """큐브 임베딩(Conv3d)의 토큰 순서와 정규화 목표의 큐브 순서가 같다: 토큰 n의 픽셀이 곧 목표 n의 픽셀."""
    v = video(B=1)
    emb = M.CubeEmbed(5, 2, 8)
    with torch.no_grad():
        emb.proj.weight.zero_()
        emb.proj.bias.zero_()
        emb.proj.weight[0, 0, 0, 0, 0] = 1.0  # 큐브의 첫 픽셀(채널 0)만 읽는다
    tok = emb(v)[0, :, 0]
    first_pixel = M.cube_pixels(v, 2, 8)[0, :, 0, 0]  # 큐브마다 (tub=0, 0, 0), 채널 0
    assert torch.equal(tok, first_pixel)


def test_sinusoid_table_properties():
    tab = M.sinusoid_table(64, 32)[0]
    assert tab.shape == (64, 32)
    assert torch.allclose(tab[0, 0::2], torch.zeros(16)) and torch.allclose(tab[0, 1::2], torch.ones(16))
    assert (tab.abs() <= 1).all()
    assert torch.allclose(tab[:, 0], torch.sin(torch.arange(64).float()), atol=1e-5)  # 첫 짝은 각도 = position


# ---------------------------------------------------------------- MAC 닫힌 식
def test_mac_formula_matches_flop_counter():
    """FlopCounterMode가 센 FLOPs(= 2 x MAC)와 닫힌 식이 정확히 같다(작은 모듈, 마스킹 0.75와 0.5)."""
    for ratio in (0.75, 0.5):
        m = make()
        mask = M.tube_mask(1, m.Tp, m.S, ratio, torch.Generator().manual_seed(0))
        v = video(B=1)
        with FlopCounterMode(display=False) as fc:
            m(v, mask)
        mac = M.videomae_pretrain_macs(m.Tp, m.S, 64, 2, 32, 2, ratio, tub=2, p=8)
        assert fc.get_total_flops() == 2 * mac["total"]


def test_visible_token_count_in_formula_matches_model():
    m = make()
    for ratio in (0.5, 0.75, 0.9):
        mask = M.tube_mask(1, m.Tp, m.S, ratio, torch.Generator().manual_seed(0))
        assert M.videomae_pretrain_macs(m.Tp, m.S, 64, 2, 32, 2, ratio, 2, 8)["N_visible"] == int((~mask).sum())


def test_encoder_saving_ratio_closed_form():
    """인코더 단독 비용비 = [N d c + D b(N, d)] / [D b(Nv, d)] 에서 어텐션 n²항이 작으면 N/Nv에 가깝고 항상 그보다 크다."""
    Tp, S, d, depth = 8, 196, 768, 12
    N = Tp * S
    for ratio in (0.75, 0.9, 0.95):
        Nv = Tp * (S - int(ratio * S))
        enc_only_full = depth * M.block_macs(N, d)
        enc_only_vis = depth * M.block_macs(Nv, d)
        r = enc_only_full / enc_only_vis
        assert r > N / Nv
        # 정확한 식: (12 N d² + 2 N² d) / (12 Nv d² + 2 Nv² d)
        assert math.isclose(r, (12 * N * d * d + 2 * N * N * d) / (12 * Nv * d * d + 2 * Nv * Nv * d), rel_tol=1e-12)


def test_pretrain_cost_ratio_saturates_because_decoder_sees_all_tokens():
    """디코더는 모든 토큰을 처리하므로 마스킹 비율을 올려도 전체 비용은 디코더 하한에서 멈춘다."""
    kw = dict(Tp=8, S=196, d=768, depth=12, dd=384, ddepth=4)
    full = M.videomae_pretrain_macs(ratio=0.9, visible_only=False, **kw)["total"]
    prev = None
    for ratio in (0.5, 0.75, 0.9, 0.95, 0.99):
        t = M.videomae_pretrain_macs(ratio=ratio, **kw)
        assert prev is None or t["total"] < prev
        prev = t["total"]
        assert t["total"] > t["decoder"]
    floor_cost = t["decoder"] + t["patch_embed"]  # 비율 0.99에서의 값: 디코더와 큐브 임베딩은 마스킹과 무관하다
    assert full / t["total"] < full / floor_cost
    assert t["encoder"] < 0.08 * t["total"]


@pytest.mark.parametrize(
    "name,Tp,S,d,depth,paper_gflops,paper_params_m",
    [
        ("ViT-S", 8, 196, 384, 12, 57, 22),
        ("ViT-B", 8, 196, 768, 12, 180, 87),
        ("ViT-L", 8, 196, 1024, 24, 597, 305),
        ("ViT-H", 8, 196, 1280, 32, 1192, 633),
        ("ViT-L 32f", 16, 196, 1024, 24, 1436, 305),
        ("ViT-L 32f 320", 16, 400, 1024, 24, 3958, 305),
        ("ViT-H 32f 320", 16, 400, 1280, 32, 7397, 633),
    ],
)
def test_paper_table_gflops_and_params_are_reproduced_by_mac_formula(name, Tp, S, d, depth, paper_gflops, paper_params_m):
    """논문 표 5-7의 GFLOPs 열은 FLOPs가 아니라 MAC 수와 맞는다(1% 안). 파라미터는 큐브 임베딩 포함 인코더 수와 맞는다."""
    g = M.encoder_macs_all_tokens(Tp, S, d, depth) / 1e9
    assert abs(g / paper_gflops - 1) < 0.01, (name, g)
    pm = M.count_params(d, depth, 0, 0, Tp, S) / 1e6
    assert abs(pm / paper_params_m - 1) < 0.01, (name, pm)
