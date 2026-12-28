"""minimal_impl.py 성질 시험. 실행: python -m pytest analysis/test_minimal_impl.py -q  (CPU, 학습 없음, 수 초)"""
import torch
from torch.utils.flop_counter import FlopCounterMode

import minimal_impl as mi

torch.set_num_threads(1)

IMG, DIM = 128, 32  # 임베딩 격자 8x8 = 64 칸, 저해상도 마스크 32x32


def make_sam(seed=0, window=2):
    return mi.TinySAM(img=IMG, patch=16, enc_dim=32, dim=DIM, window=window, seed=seed)


def rand_image(h, w, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(3, h, w, generator=g)


# ---- 출력 토큰 구조 ---------------------------------------------------------------------------


def test_output_token_structure():
    """토큰 = IoU 1 + 마스크 4 + 프롬프트. 다중 마스크는 3개(토큰 1-3), 단일 마스크는 토큰 0 하나."""
    sam = make_sam()
    dec = sam.decoder
    assert dec.iou_token.weight.shape == (1, DIM) and dec.mask_tokens.weight.shape == (4, DIM)
    emb = torch.randn(1, DIM, 8, 8)
    pe = sam.prompt_encoder.dense_pe()
    sparse, dense = sam.prompt_encoder((torch.tensor([[[10.0, 20.0]]]), torch.tensor([[1]])), None, None)
    assert sparse.shape == (1, 2, DIM)  # 점 1개 + 상자가 없어서 덧붙는 빈 점
    all_m, all_iou = dec.forward_all(emb, pe, sparse, dense)
    assert all_m.shape == (1, 4, 32, 32) and all_iou.shape == (1, 4)
    m3, i3 = dec(emb, pe, sparse, dense, multimask=True)
    m1, i1 = dec(emb, pe, sparse, dense, multimask=False)
    assert m3.shape == (1, 3, 32, 32) and i3.shape == (1, 3)
    assert m1.shape == (1, 1, 32, 32) and i1.shape == (1, 1)
    assert torch.equal(m3, all_m[:, 1:]) and torch.equal(m1, all_m[:, :1])


def test_prompt_token_counts():
    """점 n개 -> n+1개(빈 점), 점 n개와 상자 -> n+2개, 상자 -> 2개, 프롬프트 없음 -> 0개. 총 토큰은 5를 더한다."""
    pe = make_sam().prompt_encoder
    p = (torch.rand(1, 3, 2) * 100, torch.tensor([[1, 0, 1]]))
    b = torch.tensor([[10.0, 10.0, 50.0, 60.0]])
    assert pe(p, None, None)[0].shape[1] == 4
    assert pe(p, b, None)[0].shape[1] == 5
    assert pe(None, b, None)[0].shape[1] == 2
    assert pe(None, None, None)[0].shape[1] == 0


def test_unused_mask_token_gets_no_hypernet_gradient():
    """다중 마스크 손실만 걸면 마스크 토큰 0(단일 마스크용)의 하이퍼넷과 IoU 머리 0번 열은 기울기가 정확히 0.
    토큰 자체는 자기 어텐션으로 다른 토큰에 영향을 주므로 임베딩의 기울기는 0이 아니다."""
    sam = make_sam()
    dec = sam.decoder
    emb = torch.randn(1, DIM, 8, 8)
    sparse, dense = sam.prompt_encoder((torch.tensor([[[30.0, 40.0]]]), torch.tensor([[1]])), None, None)
    m, iou = dec(emb, sam.prompt_encoder.dense_pe(), sparse, dense, multimask=True)
    gt = (torch.rand(1, 32, 32) > 0.5).float()
    loss, _ = mi.ambiguity_aware_loss(m, iou, gt)
    loss.backward()
    assert all(p.grad is None or float(p.grad.abs().max()) == 0.0 for p in dec.hyper[0].parameters())
    assert float(dec.iou_head.layers[-1].weight.grad[0].abs().max()) == 0.0
    assert float(dec.mask_tokens.weight.grad[0].abs().max()) > 0.0
    assert float(dec.hyper[1].layers[-1].weight.grad.abs().max()) > 0.0 or float(dec.hyper[2].layers[-1].weight.grad.abs().max()) > 0.0


# ---- 프롬프트 인코더 ----------------------------------------------------------------------------


def test_fourier_pe_properties():
    pe = mi.RandomFourierPE(16)
    c = torch.rand(7, 2)
    e = pe.encode01(c)
    assert e.shape == (7, 32)
    assert torch.allclose(e[:, :16] ** 2 + e[:, 16:] ** 2, torch.ones(7, 16), atol=1e-5)  # sin^2 + cos^2 = 1
    g = pe.grid(8, 8)
    assert g.shape == (32, 8, 8)
    # 격자 (i, j)는 칸 중심 ((j+.5)/8, (i+.5)/8)의 부호화다
    assert torch.allclose(g[:, 3, 5], pe.encode01(torch.tensor([5.5 / 8, 3.5 / 8])), atol=1e-6)


def test_point_label_embeddings():
    """같은 좌표의 전경 점과 배경 점은 학습 임베딩 차이만큼만 다르다. 빈 점은 위치와 무관."""
    pe = make_sam().prompt_encoder
    xy = torch.tensor([[[33.0, 71.0]]])
    fg = pe.embed_points(xy, torch.tensor([[1]]), pad=False)
    bg = pe.embed_points(xy, torch.tensor([[0]]), pad=False)
    d = pe.point_embeddings[1].weight - pe.point_embeddings[0].weight
    assert torch.allclose(fg - bg, d.expand_as(fg), atol=1e-6)
    pad1 = pe.embed_points(torch.tensor([[[5.0, 5.0]]]), torch.tensor([[-1]]), pad=False)
    pad2 = pe.embed_points(torch.tensor([[[90.0, 20.0]]]), torch.tensor([[-1]]), pad=False)
    assert torch.allclose(pad1, pad2) and torch.allclose(pad1[0, 0], pe.not_a_point.weight[0])


def test_box_equals_two_labeled_corners():
    """상자 임베딩 = 두 모서리 점의 위치 부호화 + 왼쪽 위/오른쪽 아래 학습 임베딩."""
    pe = make_sam().prompt_encoder
    box = torch.tensor([[12.0, 20.0, 80.0, 99.0]])
    e = pe.embed_boxes(box)
    corners = torch.tensor([[[12.0, 20.0], [80.0, 99.0]]])
    ref = pe.pe.with_coords(corners + 0.5, pe.input_hw)
    assert torch.allclose(e[0, 0], ref[0, 0] + pe.point_embeddings[2].weight[0], atol=1e-6)
    assert torch.allclose(e[0, 1], ref[0, 1] + pe.point_embeddings[3].weight[0], atol=1e-6)


def test_dense_prompt_default_and_mask():
    pe = make_sam().prompt_encoder
    _, d0 = pe(None, None, None)
    assert d0.shape == (1, DIM, 8, 8)
    assert torch.allclose(d0, pe.no_mask.weight.reshape(1, -1, 1, 1).expand_as(d0))
    mask = torch.rand(2, 1, 32, 32)  # 임베딩 격자의 4배 해상도 마스크를 4배 줄여 격자와 맞춘다
    _, d1 = pe(None, None, mask)
    assert d1.shape == (2, DIM, 8, 8)


# ---- 좌표 변환 일관성 ---------------------------------------------------------------------------


def test_preprocess_shape_matches_longest_side_rule():
    assert mi.preprocess_shape(480, 640, 1024) == (768, 1024)
    assert mi.preprocess_shape(1500, 2250, 1024) == (683, 1024)
    assert mi.preprocess_shape(300, 100, 128) == (128, 43)


def test_point_embedding_invariant_to_image_scale():
    """같은 상대 위치의 점은 원본 영상이 몇 배든 같은 임베딩이다(리사이즈 뒤 같은 좌표가 되므로)."""
    pe = make_sam().prompt_encoder
    for s in (1, 2, 5):
        h, w = 40 * s, 60 * s
        pt = torch.tensor([[[20.0 * s, 30.0 * s]]]) * 1.0
        e = pe.embed_points(mi.apply_coords(pt, (h, w), IMG), torch.tensor([[1]]), pad=False)
        if s == 1:
            ref = e
        assert torch.allclose(e, ref, atol=1e-5)


def test_box_path_matches_corner_points_after_transform():
    """상자를 변환한 뒤 모서리와, 모서리 점을 하나씩 변환한 값이 같다."""
    h, w = 90, 150
    box = torch.tensor([[10.0, 5.0, 120.0, 70.0]])
    tb = mi.apply_boxes(box, (h, w), IMG)
    tc = mi.apply_coords(torch.tensor([[[10.0, 5.0], [120.0, 70.0]]]), (h, w), IMG)
    assert torch.allclose(tb.reshape(1, 2, 2), tc)


def test_pixel_center_offset_error_closed_form():
    """공식 코드 방식은 (x * s) + 0.5 이고, 엄밀한 화소 중심 대응은 (x + 0.5) * s 이다. 차이는 정확히 0.5 * (1 - s) 리사이즈 화소다.
    s < 1(축소)이면 0.5 화소 미만, 작은 영상을 키울 때(s > 1)는 음수 쪽으로 커진다."""
    for (h, w) in [(1000, 1500), (60, 90), (20, 30)]:
        nh, nw = mi.preprocess_shape(h, w, IMG)
        s = nw / w
        x = torch.tensor([[7.0, 5.0]])
        code = mi.apply_coords(x, (h, w), IMG) + 0.5
        exact = (x + 0.5) * torch.tensor([nw / w, nh / h])
        assert torch.allclose(code - exact, 0.5 * (1 - torch.tensor([nw / w, nh / h])).expand(1, 2), atol=1e-5)


def test_normalization_uses_padded_square():
    """정규화는 리사이즈된 영상 크기가 아니라 패딩된 정사각 크기로 한다. 가로로 긴 영상의 오른쪽 끝은 1.0, 세로 끝은 1.0 미만."""
    h, w = 50, 100
    nh, nw = mi.preprocess_shape(h, w, IMG)
    assert (nh, nw) == (64, 128)
    c = mi.apply_coords(torch.tensor([[w, h]]), (h, w), IMG)
    assert torch.allclose(c, torch.tensor([[float(nw), float(nh)]]))
    assert float(c[0, 0]) / IMG == 1.0 and float(c[0, 1]) / IMG == 0.5


def test_mask_roundtrip_peak_lands_on_prompt():
    """점 프롬프트가 변환된 저해상도 격자 칸에 봉우리를 둔 마스크를 후처리하면, 원본 좌표계의 봉우리가 점 근처다."""
    for (h, w) in [(90, 150), (200, 60), (128, 128), (37, 211)]:
        pt = torch.tensor([[0.6 * w, 0.4 * h]])
        t = mi.apply_coords(pt, (h, w), IMG)[0]
        low = torch.zeros(1, 1, 32, 32)
        cx, cy = int(float(t[0]) / 4), int(float(t[1]) / 4)  # 저해상도 격자(입력의 1/4)
        low[0, 0, cy, cx] = 1.0
        nh, nw = mi.preprocess_shape(h, w, IMG)
        out = mi.postprocess_masks(low, (nh, nw), (h, w), IMG)
        assert out.shape == (1, 1, h, w)  # 패딩이 사라지고 원본 크기로 복원
        y, x = divmod(int(out.flatten().argmax()), w)
        tol = 4 * max(h, w) / IMG * 1.5  # 저해상도 한 칸 = 입력 4화소 = 원본 4*max/img 화소
        assert abs(x - float(pt[0, 0])) <= tol and abs(y - float(pt[0, 1])) <= tol


def test_postprocess_crops_padding():
    """패딩 영역의 로짓은 출력에 들어오지 않는다: 패딩 쪽에만 큰 값을 둬도 출력은 그 영향이 작다."""
    h, w = 40, 128
    nh, nw = mi.preprocess_shape(h, w, IMG)  # (40, 128), 아래쪽 88행이 패딩
    low = torch.zeros(1, 1, 32, 32)
    low[0, 0, 12:, :] = 100.0  # 입력 좌표 y >= 48 (패딩)
    out = mi.postprocess_masks(low, (nh, nw), (h, w), IMG)
    assert float(out[0, 0, : h - 4].abs().max()) < 1e-6


# ---- 모호성 인식 손실 ---------------------------------------------------------------------------


def test_min_loss_gradient_only_to_argmin():
    torch.manual_seed(3)
    logits = torch.randn(3, 3, 16, 16, requires_grad=True)
    iou = torch.rand(3, 3, requires_grad=True)
    gt = (torch.rand(3, 16, 16) > 0.5).float()
    L = mi.per_mask_loss(logits.detach(), gt)
    loss, idx = mi.ambiguity_aware_loss(logits, iou, gt)
    assert torch.equal(idx, L.argmin(1))
    loss.backward()
    g = logits.grad.flatten(2).abs().sum(-1)  # (B, K)
    for b in range(3):
        for k in range(3):
            assert (float(g[b, k]) > 0) == (k == int(idx[b]))
    assert float(iou.grad.abs().min()) > 0  # IoU 머리는 모든 마스크에서 학습


def test_min_loss_value_and_k1_reduces_to_plain_loss():
    torch.manual_seed(4)
    gt = (torch.rand(2, 12, 12) > 0.5).float()
    lg = torch.randn(2, 1, 12, 12)
    iou = torch.rand(2, 1)
    a, _ = mi.ambiguity_aware_loss(lg, iou, gt)
    plain = mi.per_mask_loss(lg, gt)[:, 0].mean() + ((iou - mi.mask_iou(lg, gt)) ** 2).mean()
    assert torch.allclose(a, plain, atol=1e-6)
    lg3 = torch.randn(2, 3, 12, 12)
    iou3 = torch.rand(2, 3)
    m, _ = mi.ambiguity_aware_loss(lg3, iou3, gt, min_only=True)
    a3, _ = mi.ambiguity_aware_loss(lg3, iou3, gt, min_only=False)
    assert m <= a3 + 1e-9  # 최솟값은 평균 이하


def test_ambiguity_gap_closed_form():
    """정답이 두 가지(A 또는 B, 같은 확률)일 때 마스크 1개의 최적 확률은 불일치 화소에서 0.5로 평균이 되고,
    K=2 최솟값 손실은 각 정답에 맞춘 두 마스크로 0에 가깝다. 최적 로짓은 닫힌 식이라 학습이 필요 없다."""
    A = torch.zeros(8, 8)
    A[:, :5] = 1
    B = torch.zeros(8, 8)
    B[:, 3:] = 1
    mean_p = (A + B) / 2  # 단일 출력의 BCE 최적: 화소별 정답 평균
    big = 12.0
    single = torch.logit(mean_p.clamp(1e-6, 1 - 1e-6))[None, None]
    two = torch.stack([(2 * A - 1) * big, (2 * B - 1) * big])[None]  # (1, 2, 8, 8)
    L_single = (torch.stack([mi.per_mask_loss(single, A[None])[0, 0], mi.per_mask_loss(single, B[None])[0, 0]])).mean()
    L_min = torch.stack([mi.per_mask_loss(two, A[None]).min(), mi.per_mask_loss(two, B[None]).min()]).mean()
    assert float(L_single) > 100 * float(L_min) and float(L_min) < 1e-3


# ---- 영상 임베딩 재사용 등가성 ---------------------------------------------------------------------


def test_embedding_reuse_equals_full_recompute():
    """영상 임베딩을 한 번만 계산하고 프롬프트마다 디코더만 돌린 결과 = 프롬프트마다 인코더까지 다시 돌린 결과."""
    sam = make_sam(seed=1)
    img = rand_image(90, 120, seed=5)
    prompts = [(torch.tensor([[[30.0, 40.0]]]), torch.tensor([[1]])), (torch.tensor([[[100.0, 20.0], [50.0, 60.0]]]), torch.tensor([[1, 0]]))]
    boxes = [torch.tensor([[10.0, 10.0, 90.0, 70.0]]), torch.tensor([[40.0, 5.0, 110.0, 85.0]])]
    sam.set_image(img)
    assert sam.encoder.calls == 1
    reused = [sam.predict(p[0], p[1], multimask=True) for p in prompts] + [sam.predict(box=b, multimask=True) for b in boxes]
    assert sam.encoder.calls == 1  # 프롬프트 4개를 돌려도 인코더는 한 번
    fresh = []
    for p in prompts:
        sam.set_image(img)
        fresh.append(sam.predict(p[0], p[1], multimask=True))
    for b in boxes:
        sam.set_image(img)
        fresh.append(sam.predict(box=b, multimask=True))
    assert sam.encoder.calls == 5
    for (m1, i1), (m2, i2) in zip(reused, fresh):
        assert torch.equal(m1, m2) and torch.equal(i1, i2)


def test_decoder_does_not_mutate_cached_embedding_and_is_order_independent():
    sam = make_sam(seed=2)
    sam.set_image(rand_image(100, 100, seed=6))
    snap = sam.embedding.clone()
    pts = [torch.tensor([[[20.0, 20.0]]]), torch.tensor([[[70.0, 80.0]]]), torch.tensor([[[50.0, 50.0]]])]
    lab = torch.tensor([[1]])
    fwd = [sam.predict(p, lab)[0] for p in pts]
    bwd = [sam.predict(p, lab)[0] for p in reversed(pts)][::-1]
    assert torch.equal(sam.embedding, snap)
    for a, b in zip(fwd, bwd):
        assert torch.equal(a, b)


def test_batched_prompts_equal_sequential():
    """프롬프트 3개를 한 배치로 디코딩한 것 = 하나씩 디코딩한 것. 한 프롬프트가 다른 프롬프트에 영향을 주지 않는다."""
    sam = make_sam(seed=3)
    sam.set_image(rand_image(128, 96, seed=7))
    pts = torch.tensor([[[20.0, 20.0]], [[70.0, 80.0]], [[50.0, 110.0]]])
    lab = torch.ones(3, 1, dtype=torch.long)
    mb, ib = sam.predict(pts, lab)
    for i in range(3):
        ms, is_ = sam.predict(pts[i:i + 1], lab[i:i + 1])
        assert torch.allclose(mb[i:i + 1], ms, atol=1e-5) and torch.allclose(ib[i:i + 1], is_, atol=1e-6)


def test_prompt_changes_output_but_embedding_does_not():
    sam = make_sam(seed=4)
    sam.set_image(rand_image(100, 100, seed=8))
    a, _ = sam.predict(torch.tensor([[[20.0, 20.0]]]), torch.tensor([[1]]))
    b, _ = sam.predict(torch.tensor([[[80.0, 80.0]]]), torch.tensor([[1]]))
    assert float((a - b).abs().max()) > 1e-4
    assert a.shape == (1, 3, 100, 100)


# ---- MAC과 파라미터 닫힌 식 ----------------------------------------------------------------------


def count_macs(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() / 2


def test_decoder_macs_closed_form_matches_flop_counter():
    for dim, hw, n_pts in [(32, 8, 1), (32, 8, 3), (64, 6, 1), (48, 10, 5), (16, 12, 2)]:
        torch.manual_seed(dim + hw)
        dec = mi.MaskDecoder(dim, depth=2, heads=4, mlp_dim=8 * dim, iou_hidden=dim)
        emb = torch.randn(1, dim, hw, hw)
        pe = torch.randn(1, dim, hw, hw)
        sparse = torch.randn(1, n_pts, dim)
        dense = torch.randn(1, dim, hw, hw)
        macs = count_macs(lambda: dec.forward_all(emb, pe, sparse, dense))
        ref = mi.decoder_macs(dim, hw * hw, 5 + n_pts, depth=2, mlp_dim=8 * dim, iou_hidden=dim)["total"]
        assert macs == ref, (dim, hw, n_pts, macs, ref)


def test_encoder_macs_and_params_closed_form():
    for cfg in [dict(img=64, patch=16, dim=32, depth=4, heads=4, window=2, global_idx=(1, 3), out_dim=16),
                dict(img=96, patch=16, dim=32, depth=4, heads=4, window=4, global_idx=(3,), out_dim=16),  # 6x6 격자를 창 4로 -> 8x8 패딩
                dict(img=128, patch=16, dim=48, depth=3, heads=6, window=3, global_idx=(2,), out_dim=24)]:
        torch.manual_seed(0)
        enc = mi.TinyImageEncoder(**{k: v for k, v in cfg.items()})
        x = torch.randn(1, 3, cfg["img"], cfg["img"])
        macs = count_macs(lambda: enc(x))
        ref = mi.vit_encoder_macs(cfg["img"], cfg["patch"], cfg["dim"], cfg["depth"], cfg["window"], cfg["global_idx"], cfg["out_dim"])["total"]
        assert macs == ref, (cfg, macs, ref)
        p = mi.vit_encoder_params(cfg["img"], cfg["patch"], cfg["dim"], cfg["depth"], cfg["heads"], cfg["window"], cfg["global_idx"], cfg["out_dim"])
        norm_extra = 2 * 2 * cfg["out_dim"] * 0  # LayerNorm2d의 weight, bias는 식에 이미 들어 있다
        assert p == mi.count_params(enc) + norm_extra


def test_decoder_cost_is_dominated_by_image_side_and_grows_slowly_with_tokens():
    """디코더 MAC의 대부분은 영상 칸 수 s에 비례하는 항이고, 프롬프트 토큰을 늘려도 크게 늘지 않는다."""
    base = mi.decoder_macs(256, 4096, 6)["total"]
    more = mi.decoder_macs(256, 4096, 26)["total"]
    assert more / base < 1.10  # 토큰이 6개에서 26개로 늘어도 +9%
    half = mi.decoder_macs(256, 2048, 6)["total"]
    assert 0.48 < half / base < 0.52
