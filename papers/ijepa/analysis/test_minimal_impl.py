"""I-JEPA 최소 구현의 성질 테스트. 학습 없음, 고정 시드, 갱신은 EMA 식(10스텝 이하)과 수동 SGD 한 스텝뿐.

마스크 테스트는 공식 코드(src/masks/multiblock.py)의 논리를 정적으로 읽고 다시 짠 구현에 대한 것이다.
공식 코드를 실행해 얻은 값이 아니다.
"""
import statistics

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

import minimal_impl as M
from minimal_impl import DTYPE

G16 = M.MaskCfg(grid=(16, 16))          # ViT-H/14, 224 입력 (공식 in1k_vith14_ep300.yaml)
G14 = M.MaskCfg(grid=(14, 14))          # ViT-B/16, 224 입력
GRID = 14                               # 토이 모델: 112 입력, 패치 8
IMG, PATCH, DIM = 112, 8, 64


# ---------------------------------------------------------------- 마스크: 크기와 비율
@pytest.mark.parametrize("cfg,side", [(G16, 15), (G14, 13)])
def test_context_block_is_constant_square_because_of_cap(cfg, side):
    """enc_mask_scale (0.85, 1.0) 이어도 h, w >= 격자면 1씩 줄이는 상한 때문에 크기가 격자 - 1 로 고정된다.

    16x16: int(256*0.85) = 217 -> round(sqrt) = 15, 1.0 -> 16 -> 15. 14x14: int(196*0.85) = 166 -> 13, 1.0 -> 14 -> 13.
    """
    sizes = {M.multiblock_masks(cfg, 2, s)["enc_size"] for s in range(60)}
    assert sizes == {(side, side)}


@pytest.mark.parametrize("cfg,side", [(G16, 15), (G14, 13)])
def test_context_block_position_is_also_constant_top_left(cfg, side):
    """크기가 격자 - 1 이면 torch.randint(0, 1) = 0 이라 위치도 항상 왼쪽 위다. 겹침 제거 전 문맥은 매번 같은 정사각형."""
    n = cfg.height
    square = {r * n + c for r in range(side) for c in range(side)}
    c2 = M.MaskCfg(grid=(n, n), allow_overlap=True)
    for seed in range(10):
        r = M.multiblock_masks(c2, 3, seed)
        for m in r["raw_enc"]:
            assert set(m.tolist()) == square
    # 위치를 상한 포함으로 뽑는 변형에서는 위치가 달라진다
    c3 = M.MaskCfg(grid=(n, n), allow_overlap=True, inclusive_positions=True)
    sets = {frozenset(m.tolist()) for s in range(10) for m in M.multiblock_masks(c3, 3, s)["raw_enc"]}
    assert len(sets) > 1


@pytest.mark.parametrize("cfg", [G16, G14])
def test_target_block_area_and_aspect_ranges(cfg):
    n = cfg.height * cfg.width
    areas, ars = [], []
    for s in range(100):
        h, w = M.multiblock_masks(cfg, 1, s)["pred_size"]
        areas.append(h * w / n)
        ars.append(h / w)
    # 논문: scale (0.15, 0.2), aspect (0.75, 1.5). 정수 반올림 때문에 약간 벗어난다.
    assert 0.13 <= min(areas) and max(areas) <= 0.23
    assert 0.65 <= min(ars) and max(ars) <= 1.65
    assert max(areas) - min(areas) > 0.03          # 크기는 실제로 변한다


def test_four_targets_share_one_size_inside_an_image_and_batch():
    r = M.multiblock_masks(G16, 8, seed=5)
    h, w = r["pred_size"]
    for masks in r["raw_pred"]:
        assert len(masks) == 4
        assert all(len(m) == h * w for m in masks)
    assert r["pred"].shape[:2] == (4, 8)


def test_scale_and_aspect_share_one_random_number_in_code_behavior():
    """코드는 scale 과 aspect 를 같은 난수로 뽑는다(상관 거의 1). 따로 뽑으면 상관이 작다."""
    def stats(couple):
        cfg = M.MaskCfg(grid=(64, 64), couple_scale_aspect=couple)    # 큰 격자로 반올림 영향을 줄임
        xs, ys = [], []
        for s in range(300):
            gen = torch.Generator().manual_seed(s)
            h, w, _ = M.sample_block_size(gen, cfg, cfg.pred_scale, cfg.aspect)
            xs.append(h * w)
            ys.append(h / w)
        return torch.corrcoef(torch.tensor([xs, ys], dtype=DTYPE))[0, 1].item()

    assert stats(True) > 0.9
    assert abs(stats(False)) < 0.25


# ---------------------------------------------------------------- 마스크: 배치, 겹침, 가장자리
def test_context_and_targets_do_not_overlap_per_image():
    for seed in range(30):
        r = M.multiblock_masks(G16, 6, seed)
        for b in range(6):
            ctx = set(r["enc"][b].tolist())
            for i in range(4):
                assert ctx.isdisjoint(r["pred"][i, b].tolist())


def test_with_allow_overlap_context_may_contain_target_patches():
    cfg = M.MaskCfg(allow_overlap=True)
    hit = 0
    for seed in range(10):
        r = M.multiblock_masks(cfg, 4, seed)
        for b in range(4):
            ctx = set(r["enc"][b].tolist())
            hit += any(not ctx.isdisjoint(r["pred"][i, b].tolist()) for i in range(4))
    assert hit > 0


def test_target_blocks_may_overlap_each_other():
    """논문: 'M (possibly overlapping) blocks'."""
    over = 0
    for seed in range(20):
        r = M.multiblock_masks(G16, 8, seed)
        for masks in r["raw_pred"]:
            sets = [set(m.tolist()) for m in masks]
            union = set().union(*sets)
            over += len(union) < sum(len(s) for s in sets)
    assert over > 0


def test_code_positions_never_cover_last_row_and_column():
    """torch.randint(0, H - h) 는 상한을 포함하지 않아 블록의 마지막 행이 H - 2 를 넘지 못한다."""
    gen = torch.Generator().manual_seed(0)
    rows, cols = set(), set()
    for h, w in [(7, 7), (5, 9), (3, 12), (9, 4)]:
        for _ in range(300):
            idx, _ = M.sample_block_mask(gen, G16, (h, w))
            rows |= {int(i) // 16 for i in idx}
            cols |= {int(i) % 16 for i in idx}
    assert max(rows) == 14 and max(cols) == 14           # 15 번째 행·열(색인 15)은 한 번도 안 나옴
    assert min(rows) == 0 and min(cols) == 0

    cfg = M.MaskCfg(inclusive_positions=True)
    gen = torch.Generator().manual_seed(0)
    rows = set()
    for _ in range(300):
        idx, _ = M.sample_block_mask(gen, cfg, (7, 7))
        rows |= {int(i) // 16 for i in idx}
    assert 15 in rows


def test_blocks_never_cover_last_row_even_in_full_masks():
    for seed in range(20):
        r = M.multiblock_masks(G16, 4, seed)
        every = torch.cat([r["enc"].flatten(), r["pred"].flatten()])
        assert (every // 16).max().item() <= 14 and (every % 16).max().item() <= 14


# ---------------------------------------------------------------- 마스크: 자르기와 비율
def test_truncation_keeps_raster_prefix_and_drops_bottom_right():
    r = M.multiblock_masks(G16, 32, seed=1)
    lengths = [len(m) for m in r["raw_enc"]]
    k = r["enc"].shape[1]
    assert k == min(lengths) and max(lengths) > k          # 실제로 자른다
    for b, m in enumerate(r["raw_enc"]):
        assert torch.equal(r["enc"][b], m[:k])             # 앞쪽 k 개만 남김
        assert torch.equal(m, torch.sort(m).values)         # 래스터 순서이므로 잘리는 것은 뒤(아래·오른쪽)


def test_mask_ratio_depends_on_batch_size_through_truncation():
    """표 6의 평균 비율 0.25 는 이미지별 평균(약 0.43)이 아니라 배치 최솟값으로 자른 뒤의 값에 가깝다."""
    def mean_ratio(B):
        vals = [M.multiblock_masks(G14, B, s)["enc"].shape[1] / 196 for s in range(8)]
        return statistics.mean(vals)

    small, large = mean_ratio(4), mean_ratio(128)
    assert small > large
    assert 0.24 <= large <= 0.30                       # 배치 128(공식 설정의 GPU당 배치)
    raw = statistics.mean(len(m) / 196 for s in range(8) for m in M.multiblock_masks(G14, 16, s)["raw_enc"])
    assert 0.38 <= raw <= 0.47                         # 자르기 전


def test_target_fraction_about_17_percent_and_four_blocks():
    r = M.multiblock_masks(G16, 16, 0)
    frac = r["pred"].shape[2] / 256
    assert 0.13 <= frac <= 0.21
    assert r["pred"].shape[0] == 4


def test_masks_are_deterministic_given_seed():
    a = M.multiblock_masks(G16, 4, seed=7)
    b = M.multiblock_masks(G16, 4, seed=7)
    c = M.multiblock_masks(G16, 4, seed=8)
    assert torch.equal(a["enc"], b["enc"]) and torch.equal(a["pred"], b["pred"])
    assert not (a["enc"].shape == c["enc"].shape and torch.equal(a["enc"], c["enc"]) and torch.equal(a["pred"], c["pred"]))


# ---------------------------------------------------------------- 모델 준비
def build(seed=0, B=2):
    torch.manual_seed(seed)
    ctx = M.Encoder(IMG, PATCH, DIM, 2, 4).to(DTYPE)
    pred = M.Predictor(DIM, GRID, 32, 2, 4).to(DTYPE)
    tgt = M.make_target_encoder(ctx)
    img = torch.randn(B, 3, IMG, IMG, dtype=DTYPE)
    masks = M.multiblock_masks(G14, B, seed=seed + 3)
    return ctx, pred, tgt, img, masks


def pixels_of_patch(img, p):
    r, c = divmod(p, GRID)
    return slice(r * PATCH, (r + 1) * PATCH), slice(c * PATCH, (c + 1) * PATCH)


# ---------------------------------------------------------------- 인코더와 예측기의 입력 범위
def test_context_encoder_depends_only_on_context_patches():
    ctx, pred, tgt, img, masks = build()
    enc = [masks["enc"]]
    base = ctx(img, enc)
    assert base.shape == (2, masks["enc"].shape[1], DIM)
    outside = [p for p in range(GRID * GRID) if p not in set(masks["enc"][0].tolist())][0]
    img2 = img.clone()
    ys, xs = pixels_of_patch(img, outside)
    img2[0, :, ys, xs] += 5.0
    assert torch.equal(ctx(img2, enc), base)            # 가려진 패치 픽셀을 바꿔도 출력이 똑같다
    inside = int(masks["enc"][0][0])
    img3 = img.clone()
    ys, xs = pixels_of_patch(img, inside)
    img3[0, :, ys, xs] += 5.0
    assert not torch.allclose(ctx(img3, enc), base)


def test_target_encoder_sees_full_image_and_masking_is_on_output_not_input():
    ctx, pred, tgt, img, masks = build()
    mp = [masks["pred"][i] for i in range(4)]
    h = M.target_representations(tgt, img, mp, layer_norm=False)
    # 타깃 블록 밖 패치의 픽셀을 바꾸면 타깃 블록 위치의 표현이 바뀐다(전역 어텐션)
    in_target = set(torch.cat([m[0] for m in mp]).tolist())
    outside = [p for p in range(GRID * GRID) if p not in in_target][0]
    img2 = img.clone()
    ys, xs = pixels_of_patch(img, outside)
    img2[0, :, ys, xs] += 5.0
    h2 = M.target_representations(tgt, img2, mp, layer_norm=False)
    assert (h2[:, :, :].reshape(4, 2, -1, DIM)[:, 0] - h.reshape(4, 2, -1, DIM)[:, 0]).abs().max() > 1e-6
    # 입력을 가린 변형(표 11 'Input')은 같은 위치에서 다른 값
    with torch.no_grad():
        masked_input = torch.cat([tgt(img, [m]) for m in mp], dim=0)
    assert not torch.allclose(masked_input, h)


def test_predictor_output_has_one_token_per_target_patch():
    ctx, pred, tgt, img, masks = build()
    enc, mp = [masks["enc"]], [masks["pred"][i] for i in range(4)]
    z = pred(ctx(img, enc), enc, mp)
    assert z.shape == (4 * 2, masks["pred"].shape[2], DIM)


def test_each_target_block_is_predicted_independently():
    """블록마다 따로 시퀀스를 만들므로 다른 블록의 마스크 토큰을 바꿔도 이 블록의 예측은 그대로다."""
    ctx, pred, tgt, img, masks = build()
    enc = [masks["enc"]]
    mp = [masks["pred"][i] for i in range(4)]
    c = ctx(img, enc)
    z = pred(c, enc, mp)
    mp2 = [mp[0]] + [masks["pred"][3]] * 3
    z2 = pred(c, enc, mp2)
    assert torch.allclose(z[:2], z2[:2])                 # 블록 0 은 같음
    assert not torch.allclose(z[2:4], z2[2:4])           # 블록 1 은 다름


# ---------------------------------------------------------------- 잠재 공간 손실
def test_loss_lives_in_latent_space_not_pixel_space():
    ctx, pred, tgt, img, masks = build()
    value, z, h = M.jepa_step(ctx, pred, tgt, img, masks)
    pixel_dim = 3 * PATCH * PATCH
    assert z.shape[-1] == h.shape[-1] == DIM != pixel_dim
    # 출력 쪽 층은 표현 차원(64)으로 나가고 패치 픽셀 차원(192)으로 나가는 디코더 머리가 없다
    assert pred.proj.out_features == DIM and ctx.norm.normalized_shape == (DIM,)
    assert not any("decoder" in n for n, _ in list(ctx.named_modules()) + list(pred.named_modules()))
    # 타깃은 이미지가 아니라 타깃 인코더 출력(층 정규화됨): 평균 0, 분산 1
    assert torch.allclose(h.mean(-1), torch.zeros_like(h.mean(-1)), atol=1e-12)
    assert torch.allclose(h.var(-1, unbiased=False), torch.ones_like(h.var(-1)), atol=1e-4)


def test_loss_depends_on_target_encoder_weights():
    ctx, pred, tgt, img, masks = build()
    v1, _, _ = M.jepa_step(ctx, pred, tgt, img, masks)
    ctx.zero_grad(), pred.zero_grad()
    with torch.no_grad():
        for p in tgt.parameters():
            p.add_(0.05 * torch.randn_like(p))
    v2, _, _ = M.jepa_step(ctx, pred, tgt, img, masks)
    assert abs(v1.item() - v2.item()) > 1e-6


def test_smooth_l1_equals_half_paper_l2_over_elements_when_residuals_small():
    torch.manual_seed(0)
    h = torch.randn(8, 5, 6, dtype=DTYPE)
    z = h + 0.1 * torch.randn_like(h)
    n, D = 5, 6
    code = M.loss_code_smooth_l1(z, h)
    paper = M.loss_paper_l2(z, h)
    assert torch.allclose(code, 0.5 * paper / (n * D))
    assert M.loss_paper_l2(h, h).item() == 0.0


def test_smooth_l1_gradient_is_clipped_but_l2_gradient_is_not():
    torch.manual_seed(1)
    h = torch.zeros(4, 3, 2, dtype=DTYPE)
    z = torch.tensor([0.3, -0.5, 2.0, -3.0] * 6, dtype=DTYPE).reshape(4, 3, 2).clone().requires_grad_(True)
    M.loss_code_smooth_l1(z, h).backward()
    assert torch.allclose(z.grad, z.detach().clamp(-1, 1) / z.numel())
    z2 = z.detach().clone().requires_grad_(True)
    M.loss_paper_l2(z2, h).backward()
    assert torch.allclose(z2.grad, 2 * z2.detach() / z2.shape[0])
    assert z2.grad.abs().max() > 10 * z.grad.abs().max()


# ---------------------------------------------------------------- 기울기 차단과 EMA
def grad_norm(mod):
    return sum(float(p.grad.norm()) for p in mod.parameters() if p.grad is not None)


def test_no_gradient_reaches_target_encoder():
    ctx, pred, tgt, img, masks = build()
    M.jepa_step(ctx, pred, tgt, img, masks)
    assert all(p.grad is None for p in tgt.parameters())
    assert grad_norm(ctx) > 0 and grad_norm(pred) > 0
    assert all(p.grad is not None for p in ctx.parameters() if p.requires_grad)


def test_stop_gradient_comes_from_no_grad_not_only_from_requires_grad_false():
    ctx, pred, tgt, img, masks = build()
    for p in tgt.parameters():
        p.requires_grad_(True)
    M.jepa_step(ctx, pred, tgt, img, masks, stop_grad=True)
    assert all(p.grad is None for p in tgt.parameters())      # 켜 놔도 no_grad 가 막는다
    ctx.zero_grad(), pred.zero_grad()
    M.jepa_step(ctx, pred, tgt, img, masks, stop_grad=False)
    assert grad_norm(tgt) > 0                                 # 차단을 빼면 기울기가 간다(테스트 감도 확인)


def test_target_encoder_starts_equal_to_context_encoder_and_ema_formula_one_step():
    ctx, pred, tgt, img, masks = build()
    for a, b in zip(ctx.parameters(), tgt.parameters()):
        assert torch.equal(a, b)
    with torch.no_grad():
        for p in ctx.parameters():
            p.add_(0.1 * torch.randn_like(p))
    old = [p.clone() for p in tgt.parameters()]
    M.ema_update(tgt, ctx, 0.996)
    for o, pk, pq in zip(old, tgt.parameters(), ctx.parameters()):
        assert torch.allclose(pk, 0.996 * o + 0.004 * pq)


def test_ema_edges_m1_freezes_and_m0_copies():
    ctx, pred, tgt, img, masks = build()
    with torch.no_grad():
        for p in ctx.parameters():
            p.add_(0.1 * torch.randn_like(p))
    old = [p.clone() for p in tgt.parameters()]
    M.ema_update(tgt, ctx, 1.0)
    assert all(torch.equal(a, b) for a, b in zip(old, tgt.parameters()))
    M.ema_update(tgt, ctx, 0.0)
    assert all(torch.equal(a, b) for a, b in zip(ctx.parameters(), tgt.parameters()))


def test_ema_ten_steps_matches_product_closed_form_and_schedule_is_linear():
    ctx, pred, tgt, img, masks = build()
    theta0 = [p.clone() for p in tgt.parameters()]
    with torch.no_grad():
        for p in ctx.parameters():
            p.add_(0.3 * torch.randn_like(p))
    total = 10
    ms = [M.ema_momentum(i, total) for i in range(total)]
    assert ms[0] == 0.996 and M.ema_momentum(total, total) == 1.0
    assert all(b > a for a, b in zip(ms, ms[1:]))
    for m in ms:
        M.ema_update(tgt, ctx, m)
    prod = 1.0
    for m in ms:
        prod *= m
    for t0, pk, pq in zip(theta0, tgt.parameters(), ctx.parameters()):
        assert torch.allclose(pk, pq + (t0 - pq) * prod)      # theta_bar_k = theta + (theta_bar_0 - theta) * prod(m)


def test_one_manual_sgd_step_lowers_loss_then_target_lags_by_ema():
    ctx, pred, tgt, img, masks = build()
    v0, _, _ = M.jepa_step(ctx, pred, tgt, img, masks)
    with torch.no_grad():
        for p in list(ctx.parameters()) + list(pred.parameters()):
            if p.grad is not None:
                p.sub_(1e-3 * p.grad)
    ctx.zero_grad(), pred.zero_grad()
    v1, _, _ = M.jepa_step(ctx, pred, tgt, img, masks)
    assert v1.item() < v0.item()
    ema_update_before = [p.clone() for p in tgt.parameters()]
    M.ema_update(tgt, ctx, 0.996)
    diff_ctx = max(float((a - b).detach().abs().max()) for a, b in zip(ctx.parameters(), ema_update_before))
    diff_tgt = max(float((a - b).detach().abs().max()) for a, b in zip(tgt.parameters(), ema_update_before))
    assert 0 < diff_tgt <= 0.004 * diff_ctx + 1e-15


# ---------------------------------------------------------------- 붕괴 해는 고정점
def test_constant_output_collapse_is_a_zero_loss_zero_gradient_fixed_point():
    """모든 입력에 같은 표현을 내는 인코더·예측기는 손실 0이고 기울기도 0이다. 손실만으로는 붕괴를 막지 못한다."""
    ctx, pred, tgt, img, masks = build()
    torch.manual_seed(5)
    b = torch.randn(DIM, dtype=DTYPE)
    with torch.no_grad():
        for enc in (ctx, tgt):
            for blk in enc.blocks:
                for p in blk.parameters():
                    p.zero_()
            enc.norm.weight.zero_()
            enc.norm.bias.copy_(b)
        pred.proj.weight.zero_()
        pred.proj.bias.copy_(F.layer_norm(b, (DIM,)))
    value, z, h = M.jepa_step(ctx, pred, tgt, img, masks, loss="l2")
    assert value.item() == 0.0
    assert grad_norm(ctx) == 0.0 and grad_norm(pred) == 0.0
    # 그리고 이 상태의 출력은 이미지와 무관(분산 0)
    assert h.reshape(-1, DIM).std(dim=0).max() < 1e-12


# ---------------------------------------------------------------- 파라미터 수와 FLOPs 닫힌 식
def test_param_count_closed_forms_match_modules():
    ctx = M.Encoder(IMG, PATCH, DIM, 2, 4)
    pred = M.Predictor(DIM, GRID, 32, 2, 4)
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(ctx) == M.encoder_params(DIM, 2, 3 * PATCH * PATCH)
    assert count(pred) == M.predictor_params(DIM, 32, 2)


def test_block_macs_matches_flop_counter():
    B, n, d = 2, 50, DIM
    blk = M.Block(d, 4).to(DTYPE)
    x = torch.randn(B, n, d, dtype=DTYPE)
    with FlopCounterMode(display=False) as fc:
        blk(x)
    assert fc.get_total_flops() == 2 * B * M.block_macs(n, d)


def test_vit_h14_encoder_is_about_632m_params():
    """ViT-H/14: 폭 1280, 깊이 32, MLP 4, 패치 14. 머리 없는 인코더 630.4M, 1000-클래스 선형 머리를 더하면 631.7M(표기 632M)."""
    p = M.encoder_params(1280, 32, 3 * 14 * 14)
    assert 630e6 < p < 631e6
    assert 631.5e6 < p + 1280 * 1000 + 1000 < 632e6
