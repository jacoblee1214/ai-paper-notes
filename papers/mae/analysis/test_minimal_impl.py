"""minimal_impl.py 검산. 학습하지 않는다(무작위 초기화, 순전파와 autograd 기울기 값 확인만).

실행: python -m pytest analysis -q   (CPU, 스레드 1, 1 GB 미만)
"""
import math

import numpy as np
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

import minimal_impl as M

torch.manual_seed(0)


def make(**kw):
    torch.manual_seed(0)
    return TinyModel(**kw)


def TinyModel(**kw):
    return M.TinyMAE(**kw).eval()


def imgs(n=2, s=32, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, s, s, generator=g)


# ---------------------------------------------------------------- 패치 나누기, 마스킹
def test_patchify_roundtrip():
    x = imgs(3, 32)
    assert torch.equal(M.unpatchify(M.patchify(x, 4), 4), x)


def test_patchify_layout_matches_manual_slice():
    x = imgs(1, 8)
    t = M.patchify(x, 4)  # [1, 4, 48], 패치 순서는 행 우선
    manual = x[0, :, 0:4, 4:8].permute(1, 2, 0).reshape(-1)  # 패치 (h=0, w=1), 값 순서 (p, q, c)
    assert torch.equal(t[0, 1], manual)


@pytest.mark.parametrize("L,r,expect", [(196, 0.75, 49), (196, 0.8, 39), (256, 0.75, 64), (64, 0.75, 16)])
def test_len_keep_matches_paper_numbers(L, r, expect):
    """그림 2의 '80% 가림, 196개 중 39개 남음'과 75%에서 49개."""
    assert M.len_keep_official(L, r) == expect


def test_mask_ratio_exact_per_image():
    x = torch.randn(4, 196, 8)
    _, mask, _, _ = M.random_masking(x, 0.75, torch.Generator().manual_seed(0))
    assert mask.sum(dim=1).tolist() == [147.0] * 4  # 이미지마다 정확히 75%
    assert set(mask.unique().tolist()) == {0.0, 1.0}


def test_shuffle_unshuffle_restores_order():
    x = torch.arange(2 * 16 * 3, dtype=torch.float32).reshape(2, 16, 3)
    xm, mask, ids_restore, ids_keep = M.random_masking(x, 0.75, torch.Generator().manual_seed(3))
    # 보이는 토큰은 원래 위치의 값과 같다
    for n in range(2):
        assert torch.equal(xm[n], x[n, ids_keep[n]])
    # 가린 자리에 -1을 넣은 전체 열을 셔플 되돌리기로 정렬하면 원래 순서의 [값, -1] 배치가 된다
    filler = torch.full((2, 16 - xm.shape[1], 3), -1.0)
    full = torch.gather(torch.cat([xm, filler], 1), 1, ids_restore.unsqueeze(-1).repeat(1, 1, 3))
    vis = mask == 0
    assert torch.equal(full[vis], x[vis])
    assert (full[~vis] == -1).all()
    # ids_restore는 ids_shuffle의 역순열이다
    ids_shuffle = torch.argsort(ids_restore, dim=1)
    assert torch.equal(torch.argsort(ids_shuffle, dim=1), ids_restore)


def test_different_permutation_per_image():
    x = torch.randn(8, 196, 4)
    _, _, ids_restore, _ = M.random_masking(x, 0.75, torch.Generator().manual_seed(0))
    assert len({tuple(r.tolist()) for r in ids_restore}) == 8


def test_uniform_marginal_masking_probability():
    """각 패치가 가려질 확률이 0.75로 균일하다(중앙 편향이 없다, §3 'Mask sampling')."""
    N, L = 4000, 64
    _, mask, _, _ = M.random_masking(torch.zeros(N, L, 1), 0.75, torch.Generator().manual_seed(0))
    freq = mask.mean(dim=0).numpy()
    se = math.sqrt(0.75 * 0.25 / N)
    assert np.abs(freq - 0.75).max() < 5 * se


def test_official_int_truncation_quirk():
    """int(L * (1 - r))는 부동소수점 때문에 한 개 모자랄 수 있다. L=100, r=0.9에서 10이 아니라 9."""
    assert int(100 * (1 - 0.9)) == 9
    x = torch.zeros(1, 100, 1)
    _, mask, _, _ = M.random_masking(x, 0.9, torch.Generator().manual_seed(0))
    assert mask.sum().item() == 91  # 요청은 90%인데 91%가 가려진다


def test_official_quirk_scan_on_grids():
    """5% 간격 비율에서 어긋나는 격자(L)와 비율. 논문의 224/16(L=196), 224/14(L=256)은 1% 간격 전부 정확하다."""
    def bad(L, step):
        return [r / 100 for r in range(step, 100, step) if M.len_keep_official(L, r / 100) != math.floor(L * (1 - r / 100) + 1e-9)]
    assert bad(196, 1) == [] and bad(256, 1) == []
    assert bad(100, 5) == [0.55, 0.8, 0.9] and bad(400, 5) == [0.55, 0.8, 0.9]


# ---------------------------------------------------------------- 인코더는 보이는 패치만 본다
def test_encoder_output_independent_of_masked_pixels():
    m = make(img_size=32, patch=4, dim=64, depth=2, heads=4, dec_dim=32, dec_depth=2)
    x = imgs(2)
    lat1, mask, ids_restore, _ = m.forward_encoder(x, 0.75, torch.Generator().manual_seed(5))
    x2 = x.clone()
    patches = M.patchify(x2, 4)
    patches[mask.bool()] = torch.randn_like(patches[mask.bool()])  # 가린 패치만 바꾼다
    lat2, mask2, _, _ = m.forward_encoder(M.unpatchify(patches, 4), 0.75, torch.Generator().manual_seed(5))
    assert torch.equal(mask, mask2)
    assert torch.allclose(lat1, lat2, atol=1e-6)
    # 같은 이유로 디코더 예측도 가린 패치의 원래 값에 의존하지 않는다
    assert torch.allclose(m.forward_decoder(lat1, ids_restore), m.forward_decoder(lat2, ids_restore), atol=1e-6)


def test_visible_only_equals_full_length_with_key_masking():
    """보이는 토큰만 쓰는 것은, 전체 길이에서 가린 토큰을 키에서 지우는 것과 보이는 위치에서 같다(희소 연산이 필요 없다는 §3 주장의 확인)."""
    m = make(img_size=32, patch=4, dim=64, depth=2, heads=4)
    x = imgs(2)
    g = torch.Generator().manual_seed(2)
    tokens = m.patch_embed(M.patchify(x, 4)) + m.pos[:, 1:]
    xm, mask, _, ids_keep = M.random_masking(tokens, 0.75, g)
    cls = (m.cls_token + m.pos[:, :1]).expand(2, -1, -1)
    a = torch.cat([cls, xm], 1)
    for blk in m.blocks:
        a = blk(a)
    full = torch.cat([cls, tokens], 1)
    keep = torch.cat([torch.ones(2, 1, dtype=torch.bool), mask == 0], 1)
    for blk in m.blocks:
        full = blk(full, key_keep=keep)
    for n in range(2):
        want = torch.cat([full[n, :1], full[n, 1:][ids_keep[n]]])
        assert torch.allclose(a[n], want, atol=1e-5)


def test_mask_tokens_in_encoder_changes_visible_outputs():
    """마스크 토큰을 인코더에 넣으면(표 1c의 'w/ [M]') 보이는 토큰의 출력이 달라진다 = 학습과 배포의 입력 분포 차이."""
    m = make(img_size=32, patch=4, dim=64, depth=2, heads=4)
    x = imgs(1)
    tokens = m.patch_embed(M.patchify(x, 4)) + m.pos[:, 1:]
    _, mask, _, ids_keep = M.random_masking(tokens, 0.75, torch.Generator().manual_seed(2))
    mt = torch.randn(1, 1, 64)
    with_m = torch.where((mask == 1).unsqueeze(-1), mt.expand(1, tokens.shape[1], -1), tokens)
    a = torch.cat([m.cls_token + m.pos[:, :1], with_m], 1)
    b = torch.cat([m.cls_token + m.pos[:, :1], tokens[:, mask[0] == 0]], 1)
    for blk in m.blocks:
        a, b = blk(a), blk(b)
    assert not torch.allclose(a[:, 1:][:, mask[0] == 0], b[:, 1:], atol=1e-3)


# ---------------------------------------------------------------- 디코더
def test_decoder_needs_positional_embedding():
    """§3: 위치 임베딩이 없으면 마스크 토큰이 위치 정보를 갖지 못한다. 가린 자리의 예측이 모두 같아진다."""
    m = make(img_size=32, patch=4, dim=64, depth=1, heads=4, dec_dim=32, dec_depth=2)
    x = imgs(1)
    lat, mask, ids_restore, _ = m.forward_encoder(x, 0.75, torch.Generator().manual_seed(0))
    pred = m.forward_decoder(lat, ids_restore)[0][mask[0] == 1]
    assert not torch.allclose(pred[0], pred[1], atol=1e-4)
    m.dec_pos.zero_()
    pred0 = m.forward_decoder(lat, ids_restore)[0][mask[0] == 1]
    assert torch.allclose(pred0, pred0[0].expand_as(pred0), atol=1e-5)


def test_forward_shapes_and_loss_finite():
    m = make()
    loss, pred, mask = m(imgs(2), 0.75, torch.Generator().manual_seed(0))
    assert pred.shape == (2, 64, 48) and mask.shape == (2, 64)
    assert loss.dim() == 0 and torch.isfinite(loss)


# ---------------------------------------------------------------- 손실
def test_loss_matches_manual_masked_mean():
    m = make()
    x = imgs(2)
    loss, pred, mask = m(x, 0.75, torch.Generator().manual_seed(0))
    t = M.patchify(x, 4)
    sel = mask.bool()
    want = ((pred - t) ** 2)[sel].mean()  # 가린 패치 모든 원소의 평균(패치마다 값 수가 같아서 같은 값)
    assert torch.allclose(loss, want, atol=1e-6)


def test_loss_gradient_only_on_masked_patches():
    """손실의 pred에 대한 기울기: 가린 패치에서는 2(pred - target)/(D n_masked), 보이는 패치에서는 정확히 0."""
    m = make(norm_pix_loss=True)
    x = imgs(2)
    pred = torch.randn(2, 64, 48, requires_grad=True)
    mask = torch.zeros(2, 64)
    mask[:, 20:] = 1
    loss = m.forward_loss(x, pred, mask)
    loss.backward()
    g = pred.grad
    assert (g[:, :20] == 0).all()
    want = 2 * (pred - m.target(x)).detach() / (48 * mask.sum())
    assert torch.allclose(g[:, 20:], want[:, 20:], atol=1e-8)


def test_model_gradient_zero_on_visible_decoder_outputs():
    m = make(img_size=32, patch=4, dim=64, depth=1, heads=4, dec_dim=32, dec_depth=1)
    x = imgs(2)
    lat, mask, ids_restore, _ = m.forward_encoder(x, 0.75, torch.Generator().manual_seed(0))
    pred = m.forward_decoder(lat, ids_restore)
    pred.retain_grad()
    m.forward_loss(x, pred, mask).backward()
    vis = mask == 0
    assert (pred.grad[vis] == 0).all()
    assert (pred.grad[~vis].abs().sum(-1) > 0).all()


def test_loss_on_all_pixels_differs_from_masked_only():
    """§3 각주 1: 모든 픽셀에서 손실을 쓰면 값이 달라진다(논문은 정확도가 약 0.5% 낮아진다고 보고)."""
    m = make()
    x = imgs(2)
    _, pred, mask = m(x, 0.75, torch.Generator().manual_seed(0))
    all_px = ((pred - m.target(x)) ** 2).mean()
    assert not torch.allclose(all_px, m.forward_loss(x, pred, mask), atol=1e-4)


# ---------------------------------------------------------------- 정규화 픽셀 목표
def test_normalized_target_moments():
    t = torch.randn(3, 10, 48) * 5 + 2
    n = M.normalize_patches(t)
    assert torch.allclose(n.mean(-1), torch.zeros(3, 10), atol=1e-5)
    assert torch.allclose(n.var(-1), torch.ones(3, 10), atol=1e-4)  # 표본 분산 기준
    # 모집단 분산(1/N)은 (N-1)/N 이다: 논문 문장 'mean and standard deviation'과 상수 배 차이
    assert torch.allclose(n.var(-1, unbiased=False), torch.full((3, 10), 47 / 48), atol=1e-4)


def test_normalized_target_invariant_to_patch_affine():
    t = torch.randn(2, 5, 48)
    assert torch.allclose(M.normalize_patches(t), M.normalize_patches(3.0 * t + 7.0), atol=1e-4)
    # 대비 반전(a < 0)은 부호가 뒤집힌다
    assert torch.allclose(M.normalize_patches(t), -M.normalize_patches(-2.0 * t + 1.0), atol=1e-4)


def test_flat_patch_target_is_zero_not_nan():
    n = M.normalize_patches(torch.full((1, 3, 48), 0.7))
    assert torch.isfinite(n).all() and n.abs().max() < 1e-3


def test_zero_predictor_loss_with_normalized_target_is_47_over_48():
    m = make(norm_pix_loss=True)
    x = imgs(2)
    mask = torch.zeros(2, 64)
    mask[:, 16:] = 1
    loss = m.forward_loss(x, torch.zeros(2, 64, 48), mask)
    assert abs(loss.item() - 47 / 48) < 2e-3  # 평균 제곱 = (N-1)/N · var/(var+eps)


def test_unnormalized_target_loss_depends_on_patch_scale():
    m = make(norm_pix_loss=False)
    x = imgs(1)
    mask = torch.ones(1, 64)
    l1 = m.forward_loss(x, torch.zeros(1, 64, 48), mask)
    l2 = m.forward_loss(3 * x, torch.zeros(1, 64, 48), mask)
    assert torch.allclose(l2, 9 * l1, rtol=1e-5)  # 정규화하지 않으면 대비가 큰 패치가 손실을 지배한다


# ---------------------------------------------------------------- 연산량과 파라미터 수
def test_param_formula_matches_module():
    m = M.TinyMAE(img_size=32, patch=4, dim=64, depth=3, heads=4, dec_dim=32, dec_depth=2)
    got = sum(p.numel() for p in m.parameters())
    want = M.mae_params(p=4, d=64, depth=3, dd=32, ddepth=2)["total"]
    assert got == want


def test_paper_param_counts_vit_b_l_h():
    """표 12의 파라미터 수 86M, 304M, 632M (분류용 ViT, 분류기 포함)."""
    b = M.vit_params_with_head(16, 768, 12) / 1e6
    l = M.vit_params_with_head(16, 1024, 24) / 1e6
    h = M.vit_params_with_head(14, 1280, 32) / 1e6
    assert (round(b), round(l), round(h)) == (86, 304, 632)


@pytest.mark.parametrize("r", [0.5, 0.75])
def test_mac_formula_matches_flop_counter(r):
    """FlopCounterMode가 센 FLOPs(= 2 x MAC)와 닫힌 식이 같다. 단 softmax, LayerNorm, GELU는 센 대상이 아니다."""
    cfg = dict(img_size=32, patch=4, dim=64, depth=2, heads=4, dec_dim=32, dec_depth=2)
    m = make(**cfg)
    x = imgs(1)
    with FlopCounterMode(display=False) as fc:
        m(x, r, torch.Generator().manual_seed(0))
    got = fc.get_total_flops()
    mac = M.mae_macs(L=64, p=4, d=64, depth=2, dd=32, ddepth=2, mask_ratio=r)
    assert got == 2 * mac["total"]


def test_encoder_cost_drops_with_visible_fraction():
    cfg = dict(L=196, p=16, d=1024, depth=24, dd=512, ddepth=8)
    full = M.mae_macs(mask_ratio=0.75, enc_all_tokens=True, **cfg)
    vis = M.mae_macs(mask_ratio=0.75, **cfg)
    assert vis["n_enc_tokens"] == 50 and full["n_enc_tokens"] == 197
    assert full["encoder"] / vis["encoder"] > 197 / 50  # 주의의 n²항 때문에 선형 비율(3.94)보다 크다


def test_paper_flops_claims_vit_l():
    """표 1c: 인코더에 마스크 토큰을 넣으면 전체 FLOPs가 3.3배. 디코더 8블록 512폭은 ViT-L의 토큰당 FLOPs의 9%(§4.1)."""
    cfg = dict(L=196, p=16, d=1024, depth=24, dd=512, ddepth=8)
    full = M.mae_macs(mask_ratio=0.75, enc_all_tokens=True, **cfg)["total"]
    vis = M.mae_macs(mask_ratio=0.75, **cfg)["total"]
    ratio = full / vis
    assert 3.0 < ratio < 3.6  # 우리 계산은 3.2 근처(03 §3에서 표로 정리)
    dec_tok = M.block_macs(197, 512) * 8 / 197
    enc_tok = M.block_macs(197, 1024) * 24 / 197
    assert 0.07 < dec_tok / enc_tok < 0.10


def test_cost_monotone_in_mask_ratio():
    cfg = dict(L=196, p=16, d=1024, depth=24, dd=512, ddepth=8)
    t = [M.mae_macs(mask_ratio=r / 10, **cfg)["total"] for r in range(1, 10)]
    assert all(a > b for a, b in zip(t, t[1:]))
