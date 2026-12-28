"""minimal_impl.py의 성질 시험. 학습 없음, 무작위 초기화한 작은 모듈의 순전파(와 기울기 값 한 번)만 쓴다."""
import math

import pytest
import torch
import torch.nn.functional as F

from minimal_impl import (
    MiniDETR,
    box_cxcywh_to_xyxy,
    brute_force_assignment,
    cost_components,
    decoder_layer_params,
    detr_nonbackbone_params,
    encoder_layer_params,
    ffn_params,
    hungarian,
    match,
    matching_cost,
    pairwise_giou,
    resnet_stats,
    set_loss,
    sine_pos_2d,
    transformer_macs,
)

torch.set_num_threads(1)
K = 5  # 클래스 수 (no-object는 인덱스 K)


def rand_boxes(n, g):
    cxcy = torch.rand(n, 2, generator=g) * 0.6 + 0.2
    wh = torch.rand(n, 2, generator=g) * 0.3 + 0.1
    return torch.cat([cxcy, wh], dim=1)


def make_case(B=2, N=7, ms=(3, 2), seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, N, K + 1, generator=g)
    boxes = torch.stack([rand_boxes(N, g) for _ in range(B)])
    targets = [{"labels": torch.randint(0, K, (m,), generator=g), "boxes": rand_boxes(m, g)} for m in ms]
    return logits, boxes, targets


def outputs_of(logits, boxes, aux=()):
    return {"pred_logits": logits, "pred_boxes": boxes, "aux_outputs": list(aux)}


# ---------------------------------------------------------------- GIoU
def test_giou_identity_range_symmetry_and_far_boxes():
    g = torch.Generator().manual_seed(1)
    a = box_cxcywh_to_xyxy(rand_boxes(6, g))
    b = box_cxcywh_to_xyxy(rand_boxes(4, g))
    assert torch.allclose(pairwise_giou(a, a).diagonal(), torch.ones(6), atol=1e-6)
    m = pairwise_giou(a, b)
    assert (m <= 1 + 1e-6).all() and (m >= -1 - 1e-6).all()
    assert torch.allclose(m, pairwise_giou(b, a).T, atol=1e-6)  # 대칭
    far = pairwise_giou(torch.tensor([[0.0, 0, 0.01, 0.01]]), torch.tensor([[0.99, 0.99, 1.0, 1.0]]))
    assert far.item() < -0.95  # 겹치지 않아도 기울기가 있는 음수 (IoU는 0으로 평평)


def test_giou_is_scale_invariant_but_l1_is_not():
    """3.1절 박스 손실 논거: L1은 같은 상대 오차에서 큰 상자가 더 크게 벌받는다. GIoU는 같다."""
    small_t, small_p = torch.tensor([[0.1, 0.1, 0.2, 0.2]]), torch.tensor([[0.11, 0.11, 0.21, 0.21]])
    s = 4.0
    big_t, big_p = small_t * s, small_p * s
    assert torch.allclose(pairwise_giou(small_t, small_p), pairwise_giou(big_t, big_p), atol=1e-6)
    assert (big_t - big_p).abs().sum() == pytest.approx(s * (small_t - small_p).abs().sum().item(), rel=1e-5)


def test_giou_gradient_matches_finite_difference():
    t = torch.tensor([[0.2, 0.2, 0.6, 0.7]], dtype=torch.float64)
    p = torch.tensor([[0.3, 0.1, 0.8, 0.5]], dtype=torch.float64, requires_grad=True)
    pairwise_giou(p, t).sum().backward()
    num = torch.zeros(4, dtype=torch.float64)
    eps = 1e-6
    for k in range(4):
        d = torch.zeros(1, 4, dtype=torch.float64)
        d[0, k] = eps
        num[k] = (pairwise_giou(p.detach() + d, t) - pairwise_giou(p.detach() - d, t)).item() / (2 * eps)
    assert torch.allclose(p.grad[0], num, atol=1e-6)


# ---------------------------------------------------------------- 매칭 비용
def test_cost_components_match_definitions():
    logits, boxes, targets = make_case()
    t = targets[0]
    cls, l1, giou = cost_components(logits[0], boxes[0], t["labels"], t["boxes"])
    prob = logits[0].softmax(-1)
    assert torch.allclose(cls, -prob[:, t["labels"]])  # 확률(로그 아님), 부호는 음수
    assert torch.allclose(l1[2, 1], (boxes[0, 2] - t["boxes"][1]).abs().sum(), atol=1e-6)
    ref = -pairwise_giou(box_cxcywh_to_xyxy(boxes[0, 2:3]), box_cxcywh_to_xyxy(t["boxes"][1:2]))
    assert torch.allclose(giou[2, 1], ref[0, 0], atol=1e-6)
    total = matching_cost(logits[0], boxes[0], t["labels"], t["boxes"])
    assert torch.allclose(total, 1 * cls + 5 * l1 + 2 * giou, atol=1e-6)  # 공식 가중치 1/5/2


def test_each_component_alone_changes_the_assignment():
    """세 성분이 서로 다른 질의를 고르도록 손으로 짠 사례: 가중치를 하나씩만 남기면 매칭이 달라진다."""
    # 정답 하나(클래스 2, 박스 B). 질의 0은 클래스만 맞고, 질의 1은 L1만 가깝고, 질의 2는 GIoU만 좋은 구성은
    # 한 성분만 켜서 각각 다른 질의를 고르는지로 확인한다.
    tgt_box = torch.tensor([[0.5, 0.5, 0.4, 0.4]])
    boxes = torch.tensor([[0.1, 0.1, 0.2, 0.2],      # 질의 0: 박스는 멀다
                          [0.5, 0.5, 0.2, 0.2],      # 질의 1: 중심이 같고 작다
                          [0.5, 0.5, 0.4, 0.4]])     # 질의 2: 정확
    logits = torch.tensor([[0.0, 0.0, 9.0, 0.0, 0.0, 0.0],  # 질의 0: 클래스 2에 확신
                           [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                           [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    labels = torch.tensor([2])
    pick = lambda **w: hungarian(matching_cost(logits, boxes, labels, tgt_box, **w))[0].item()
    assert pick(w_cls=1, w_l1=0, w_giou=0) == 0
    assert pick(w_cls=0, w_l1=1, w_giou=0) == 2
    assert pick(w_cls=0, w_l1=0, w_giou=1) == 2
    # 클래스 성분이 박스 성분을 이기는 가중치 비: 질의 0 (확률 ~1) 선택
    assert pick(w_cls=100, w_l1=1, w_giou=1) == 0
    assert pick(w_cls=1, w_l1=5, w_giou=2) == 2  # 공식 가중치에서는 박스가 이긴다


def test_hungarian_equals_brute_force_and_beats_per_target_argmax():
    g = torch.Generator().manual_seed(3)
    cost = torch.rand(5, 3, generator=g, dtype=torch.float64)
    r, c = hungarian(cost)
    tot_h = cost[r, c].sum().item()
    tot_b, assign = brute_force_assignment(cost)
    assert tot_h == pytest.approx(tot_b, abs=1e-12)
    # 정답마다 따로 argmin을 고르면 같은 질의를 두 번 고를 수 있다 (3.1절 "중복 없는 일대일")
    cost2 = torch.tensor([[0.0, 0.1], [0.9, 0.9], [0.8, 0.8]], dtype=torch.float64)
    assert cost2.argmin(0).tolist() == [0, 0]  # 중복
    r2, c2 = hungarian(cost2)
    assert len(set(r2.tolist())) == 2


def test_matching_is_invariant_to_target_order_and_equivariant_in_queries():
    logits, boxes, targets = make_case(B=1, N=8, ms=(4,), seed=5)
    t = targets[0]
    base = dict(zip(*[x.tolist() for x in match(logits, boxes, [t])[0][::-1]]))  # {정답: 질의}
    # 정답 순서를 섞는다
    perm = torch.tensor([2, 0, 3, 1])
    t2 = {"labels": t["labels"][perm], "boxes": t["boxes"][perm]}
    qi, tj = match(logits, boxes, [t2])[0]
    mapped = {perm[j].item(): i for i, j in zip(qi.tolist(), tj.tolist())}  # 원래 정답 번호로 되돌림
    assert mapped == base
    # 질의 순서를 섞는다
    qperm = torch.randperm(8, generator=torch.Generator().manual_seed(9))
    qi, tj = match(logits[:, qperm], boxes[:, qperm], [t])[0]
    mapped_q = {j: qperm[i].item() for i, j in zip(qi.tolist(), tj.tolist())}
    assert mapped_q == base


# ---------------------------------------------------------------- 집합 손실
@pytest.mark.parametrize("ce_norm", ["weighted_mean", "num_boxes"])
def test_loss_is_invariant_to_permuting_targets_and_queries(ce_norm):
    logits, boxes, targets = make_case(B=2, N=7, ms=(3, 2), seed=2)
    base = set_loss(outputs_of(logits, boxes), targets, K, ce_norm=ce_norm)["total"]
    tp = [{"labels": t["labels"].flip(0), "boxes": t["boxes"].flip(0)} for t in targets]
    assert torch.allclose(set_loss(outputs_of(logits, boxes), tp, K, ce_norm=ce_norm)["total"], base, atol=1e-5)
    qp = torch.tensor([3, 6, 0, 5, 1, 4, 2])
    assert torch.allclose(set_loss(outputs_of(logits[:, qp], boxes[:, qp]), targets, K, ce_norm=ce_norm)["total"],
                          base, atol=1e-5)


def test_fewer_targets_than_queries_unmatched_queries_are_no_object():
    logits, boxes, targets = make_case(B=2, N=7, ms=(3, 2), seed=4)
    res = set_loss(outputs_of(logits, boxes), targets, K)
    for (qi, tj), t in zip(res["indices"][-1], targets):
        assert len(qi) == len(t["labels"])
        assert len(set(qi.tolist())) == len(qi)  # 질의 하나는 정답 하나에만
    # 박스 손실은 매칭된 쌍에만: 매칭되지 않은 질의의 박스를 바꿔도 손실이 같다
    unmatched = [sorted(set(range(7)) - set(qi.tolist())) for qi, _ in res["indices"][-1]]
    boxes2 = boxes.clone()
    for b, u in enumerate(unmatched):
        boxes2[b, u[:1]] = torch.tensor([0.5, 0.5, 0.9, 0.9])
    res2 = set_loss(outputs_of(logits, boxes2), targets, K)
    # 비용이 바뀌어도 이 질의들은 이미 비용이 커서 매칭이 유지되는지부터 확인한다
    if all(torch.equal(a[0], b[0]) for a, b in zip(res["indices"][-1], res2["indices"][-1])):
        assert torch.allclose(res["layer0"]["loss_bbox"], res2["layer0"]["loss_bbox"])
        assert torch.allclose(res["layer0"]["loss_giou"], res2["layer0"]["loss_giou"])


def test_unmatched_queries_get_class_gradient_but_no_box_gradient():
    logits, boxes, targets = make_case(B=1, N=6, ms=(2,), seed=6)
    logits, boxes = logits.clone().requires_grad_(True), boxes.clone().requires_grad_(True)
    res = set_loss(outputs_of(logits, boxes), targets, K)
    res["total"].backward()
    matched = set(res["indices"][-1][0][0].tolist())
    for q in range(6):
        gb, gl = boxes.grad[0, q].abs().sum().item(), logits.grad[0, q].abs().sum().item()
        assert gl > 0  # 모든 질의가 분류 손실을 받는다 (no-object 쪽으로)
        assert (gb > 0) == (q in matched)  # 박스 기울기는 매칭된 질의만


def test_zero_targets_loss_is_finite_and_eos_coef_cancels_in_weighted_mean():
    """정답이 0개면 모든 질의가 no-object. 공식 코드의 가중 평균은 분자·분모의 eos_coef가 약분되어 eos_coef와 무관하다.
    num_boxes 정규화(부록 A.2 서술)는 eos_coef에 비례한다."""
    logits, boxes, _ = make_case(B=2, N=7, ms=(0, 0), seed=7)
    targets = [{"labels": torch.zeros(0, dtype=torch.long), "boxes": torch.zeros(0, 4)} for _ in range(2)]
    a = set_loss(outputs_of(logits, boxes), targets, K, eos_coef=0.1)
    b = set_loss(outputs_of(logits, boxes), targets, K, eos_coef=0.5)
    assert torch.isfinite(a["total"]) and a["layer0"]["loss_bbox"] == 0
    assert torch.allclose(a["total"], b["total"], atol=1e-6)  # 약분
    expect = F.cross_entropy(logits.transpose(1, 2), torch.full((2, 7), K))
    assert torch.allclose(a["layer0"]["loss_ce"], expect, atol=1e-6)
    c = set_loss(outputs_of(logits, boxes), targets, K, eos_coef=0.1, ce_norm="num_boxes")["layer0"]["loss_ce"]
    d = set_loss(outputs_of(logits, boxes), targets, K, eos_coef=0.5, ce_norm="num_boxes")["layer0"]["loss_ce"]
    assert torch.allclose(d / c, torch.tensor(5.0), atol=1e-4)


def test_ce_normalizations_differ_and_match_closed_forms():
    logits, boxes, targets = make_case(B=2, N=7, ms=(3, 2), seed=8)
    out = outputs_of(logits, boxes)
    wm = set_loss(out, targets, K, ce_norm="weighted_mean")
    nb = set_loss(out, targets, K, ce_norm="num_boxes")
    idx = wm["indices"][-1]
    cls = torch.full((2, 7), K)
    for i, (qi, tj) in enumerate(idx):
        cls[i, qi] = targets[i]["labels"][tj]
    w = torch.where(cls == K, torch.tensor(0.1), torch.tensor(1.0))
    nll = F.cross_entropy(logits.transpose(1, 2), cls, reduction="none")
    assert torch.allclose(wm["layer0"]["loss_ce"], (w * nll).sum() / w.sum(), atol=1e-6)
    assert torch.allclose(nb["layer0"]["loss_ce"], (w * nll).sum() / 5, atol=1e-6)  # 객체 5개
    # 공식 torch weight 인자와도 같다
    wt = torch.ones(K + 1)
    wt[-1] = 0.1
    assert torch.allclose(wm["layer0"]["loss_ce"], F.cross_entropy(logits.transpose(1, 2), cls, wt), atol=1e-6)
    # 5개 객체, 질의 14개: 분모 sum(w) = 5 + 9 * 0.1 = 5.9 대 5
    assert w.sum().item() == pytest.approx(5.9)


def test_more_targets_than_queries_extra_targets_are_dropped():
    """정답이 질의보다 많으면 min(N, M)쌍만 매칭하고 나머지 정답은 손실에 들어가지 않는다 (N >> M 가정이 깨진 경우)."""
    logits, boxes, _ = make_case(B=1, N=4, ms=(1,), seed=10)
    g = torch.Generator().manual_seed(11)
    t = {"labels": torch.randint(0, K, (6,), generator=g), "boxes": rand_boxes(6, g)}
    res = set_loss(outputs_of(logits, boxes), [t], K)
    qi, tj = res["indices"][-1][0]
    assert len(qi) == 4 and len(set(tj.tolist())) == 4
    assert torch.isfinite(res["total"])
    # 매칭되지 않은 두 정답의 박스를 바꿔도 (그 정답이 계속 매칭되지 않으면) 손실이 같다
    dropped = sorted(set(range(6)) - set(tj.tolist()))
    t2 = {"labels": t["labels"].clone(), "boxes": t["boxes"].clone()}
    t2["boxes"][dropped[0]] = torch.tensor([0.9, 0.9, 0.05, 0.05])
    res2 = set_loss(outputs_of(logits, boxes), [t2], K)
    if set(res2["indices"][-1][0][1].tolist()) == set(tj.tolist()):
        assert torch.allclose(res["total"], res2["total"])


def test_aux_losses_match_each_layer_separately_and_sum_with_weights():
    logits, boxes, targets = make_case(B=2, N=7, ms=(3, 2), seed=12)
    l2, b2, _ = make_case(B=2, N=7, ms=(3, 2), seed=13)
    l3, b3, _ = make_case(B=2, N=7, ms=(3, 2), seed=14)
    aux = [{"pred_logits": l2, "pred_boxes": b2}, {"pred_logits": l3, "pred_boxes": b3}]
    res = set_loss(outputs_of(logits, boxes, aux), targets, K)
    assert len(res["indices"]) == 3  # 층 3개: 보조 2개 + 마지막 1개
    # 층마다 따로 매칭한 결과가 단독으로 계산한 것과 같다
    for l, o in enumerate([aux[0], aux[1], outputs_of(logits, boxes)]):
        single = set_loss({"pred_logits": o["pred_logits"], "pred_boxes": o["pred_boxes"]}, targets, K)
        for a, b in zip(res["indices"][l], single["indices"][0]):
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        for k in ("loss_ce", "loss_bbox", "loss_giou"):
            assert torch.allclose(res[f"layer{l}"][k], single["layer0"][k])
    # 서로 다른 층의 매칭은 일반적으로 다르다 (보조 손실이 마지막 층의 매칭을 재사용하지 않음)
    assert any(not torch.equal(res["indices"][0][i][0], res["indices"][2][i][0]) for i in range(2))
    tot = sum(res[f"layer{l}"]["loss_ce"] + 5 * res[f"layer{l}"]["loss_bbox"] + 2 * res[f"layer{l}"]["loss_giou"]
              for l in range(3))
    assert torch.allclose(tot, res["total"], atol=1e-5)


# ---------------------------------------------------------------- 위치 인코딩과 Transformer
def test_sine_pos_shape_normalization_and_distinct_positions():
    p = sine_pos_2d(6, 9, 32)
    assert p.shape == (1, 32, 6, 9)
    assert p.abs().max() <= 1 + 1e-6
    flat = p[0].flatten(1).T
    assert torch.cdist(flat, flat).fill_diagonal_(1).min() > 1e-3  # 위치마다 다른 벡터
    # normalize=True면 영상 크기가 달라도 끝 좌표가 같은 각도 2π: 마지막 열의 x 인코딩이 같다
    q = sine_pos_2d(6, 20, 32)
    assert torch.allclose(p[0, 16:, 0, -1], q[0, 16:, 0, -1], atol=1e-5)
    # 정규화 없으면 좌표 자체(절대 위치)라서 같지 않다
    pa, qa = sine_pos_2d(6, 9, 32, normalize=False), sine_pos_2d(6, 20, 32, normalize=False)
    assert not torch.allclose(pa[0, 16:, 0, -1], qa[0, 16:, 0, -1], atol=1e-3)


def small_model(**kw):
    torch.manual_seed(0)
    return MiniDETR(**kw).eval()


def test_decoder_is_equivariant_to_query_permutation():
    m = small_model()
    feat = torch.randn(2, 16, 4, 5, generator=torch.Generator().manual_seed(1))
    out = m(feat)
    perm = torch.randperm(8, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        m.query_embed.weight.copy_(m.query_embed.weight[perm])
    out2 = m(feat)
    assert torch.allclose(out2["pred_logits"], out["pred_logits"][:, perm], atol=1e-5)
    assert torch.allclose(out2["pred_boxes"], out["pred_boxes"][:, perm], atol=1e-5)


def test_identical_object_queries_give_identical_predictions():
    """3.2절: 디코더가 순열 불변이라 N개 입력 임베딩이 달라야 서로 다른 결과가 나온다."""
    m = small_model()
    with torch.no_grad():
        m.query_embed.weight.copy_(m.query_embed.weight[:1].expand_as(m.query_embed.weight))
    feat = torch.randn(1, 16, 4, 5, generator=torch.Generator().manual_seed(3))
    out = m(feat)
    assert torch.allclose(out["pred_logits"], out["pred_logits"][:, :1].expand_as(out["pred_logits"]), atol=1e-5)
    assert torch.allclose(out["pred_boxes"], out["pred_boxes"][:, :1].expand_as(out["pred_boxes"]), atol=1e-5)


def test_without_spatial_positional_encoding_output_ignores_pixel_layout():
    """표 3 첫 행(공간 위치 인코딩 없음)의 구조적 이유: 인코더·디코더 모두 토큰 순열에 대해 집합 함수가 된다."""
    m = small_model()
    feat = torch.randn(1, 16, 4, 5, generator=torch.Generator().manual_seed(4))
    flat = feat.flatten(2)
    perm = torch.randperm(20, generator=torch.Generator().manual_seed(5))
    shuffled = flat[:, :, perm].view_as(feat)
    a, b = m(feat, pos_scale=0.0), m(shuffled, pos_scale=0.0)
    assert torch.allclose(a["pred_boxes"], b["pred_boxes"], atol=1e-5)
    c, d = m(feat), m(shuffled)  # 위치 인코딩을 쓰면 배치가 결과를 바꾼다
    assert not torch.allclose(c["pred_boxes"], d["pred_boxes"], atol=1e-3)


def test_padding_mask_blocks_padded_positions():
    m = small_model()
    g = torch.Generator().manual_seed(6)
    feat = torch.randn(1, 16, 4, 6, generator=g)
    mask = torch.zeros(1, 4, 6, dtype=torch.bool)
    mask[:, :, 4:] = True
    feat2 = feat.clone()
    feat2[:, :, :, 4:] = torch.randn(1, 16, 4, 2, generator=g) * 50
    a, b = m(feat, mask), m(feat2, mask)
    assert torch.allclose(a["pred_logits"], b["pred_logits"], atol=1e-4)


def test_shared_heads_and_intermediate_outputs_are_layer_normed():
    m = small_model(dec=4)
    out = m(torch.randn(2, 16, 4, 5, generator=torch.Generator().manual_seed(7)))
    assert len(out["aux_outputs"]) == 3  # 마지막 층 외 보조 3개
    assert out["pred_boxes"].min() >= 0 and out["pred_boxes"].max() <= 1  # 시그모이드
    # 헤드는 하나(모든 층 공유): 파라미터 수는 층 수와 무관
    n_head = sum(p.numel() for n, p in m.named_parameters() if n.startswith(("class_embed", "bbox_embed")))
    n_head2 = sum(p.numel() for n, p in small_model(dec=2).named_parameters() if n.startswith(("class_embed", "bbox_embed")))
    assert n_head == n_head2
    # 디코더 끝 LayerNorm이 모든 중간 층에 적용: 기본 감마 1, 베타 0이면 토큰별 평균 0
    m.eval()
    src = torch.randn(1, 20, 32)
    hs = m.transformer(src, torch.zeros(1, 20, 32), m.query_embed.weight)
    assert torch.allclose(hs.mean(-1), torch.zeros(4, 1, 8), atol=1e-5)


# ---------------------------------------------------------------- 파라미터 수와 MAC
def test_resnet_param_counts_match_torchvision_constants():
    r50 = resnet_stats(224, 224)
    assert r50["conv_params"] + r50["bn_params"] == 25_557_032 - 2_049_000  # fc 제외
    r101 = resnet_stats(224, 224, (3, 4, 23, 3))
    assert r101["conv_params"] + r101["bn_params"] == 44_549_160 - 2_049_000
    assert r50["feat_hw"] == (7, 7)
    assert abs(r50["macs"] - 4.087e9) / 4.087e9 < 0.01  # 흔히 쓰는 ResNet-50 4.09 GMAC (fc 제외)


def test_transformer_param_formula_equals_instantiated_modules():
    d, f = 256, 2048
    m = MiniDETR(in_ch=2048, d=d, heads=8, enc=6, dec=6, ffn=f, num_queries=100, num_classes=91)
    got = sum(p.numel() for p in m.parameters())
    assert got == detr_nonbackbone_params()
    assert sum(p.numel() for p in m.transformer.enc[0].parameters()) == encoder_layer_params(d, f) == 1_315_072
    assert sum(p.numel() for p in m.transformer.dec[0].parameters()) == decoder_layer_params(d, f) == 1_578_752
    assert ffn_params(d, f) == 1_050_880


def test_detr_41m_is_the_trainable_parameter_count_and_table2_rows_follow():
    s = resnet_stats(224, 224)
    assert s["frozen_stem_layer1_params"] == 222_400  # conv1 9,408 + layer1 212,992
    bb_all = s["conv_params"]  # 동결 BN은 버퍼라 파라미터에 안 들어감
    assert 41.5e6 < bb_all + detr_nonbackbone_params() < 41.6e6  # 모든 파라미터: 41.52M
    trainable = bb_all - s["frozen_stem_layer1_params"] + detr_nonbackbone_params()
    assert trainable == 41_302_368  # 공식 main.py가 출력하는 "number of params"(requires_grad만) = 논문의 41.3M
    # 표 2의 네 행: 인코더 층 수만 바꿔서 33.4, 37.4, 41.3, 49.2M
    for L, paper in {0: 33.4, 3: 37.4, 6: 41.3, 12: 49.2}.items():
        n = bb_all - s["frozen_stem_layer1_params"] + detr_nonbackbone_params(enc=L)
        assert round(n / 1e6, 1) == paper
    # FFN 12개를 빼면 12.6M 감소 (논문 41.3 -> 28.7)
    assert 12 * ffn_params(256, 2048) / 1e6 == pytest.approx(12.6, abs=0.02)


def test_first_decoder_self_attention_only_adds_a_constant():
    """부록 A.3 "첫 디코더 층의 자기 어텐션은 건너뛸 수 있다"의 이유: 디코더 입력이 0이라 값 V는 편향뿐이고,
    어텐션 가중치가 어떻든 모든 질의에 같은 벡터가 더해진다. 질의 위치 임베딩에도 의존하지 않는다."""
    torch.manual_seed(0)
    from minimal_impl import DecoderLayer
    layer = DecoderLayer(32, 4, 64).eval()
    with torch.no_grad():
        for p in (layer.sa.in_proj_bias, layer.sa.out_proj.bias):
            p.copy_(torch.randn_like(p))  # 학습 뒤에는 편향이 0이 아니다
    tgt = torch.zeros(1, 8, 32)
    outs = []
    for seed in (1, 2):
        qpos = torch.randn(1, 8, 32, generator=torch.Generator().manual_seed(seed))
        qk = tgt + qpos
        sa = layer.sa(qk, qk, tgt, need_weights=False)[0]
        outs.append(sa)
        assert torch.allclose(sa, sa[:, :1].expand_as(sa), atol=1e-6)  # 질의마다 같다
    assert torch.allclose(outs[0], outs[1], atol=1e-6)  # 위치 임베딩과 무관


def test_macs_encoder_cost_and_dc5_attention_scaling():
    S = 850
    t = transformer_macs(S)
    per_layer = 4 * 256 * 256 * S + 2 * 256 * S * S + 2 * 256 * 2048 * S
    assert t["encoder"] == 6 * per_layer
    t0, t12 = transformer_macs(S, enc=0), transformer_macs(S, enc=12)
    assert t12["encoder"] - t0["encoder"] == 12 * per_layer
    # 토큰 4배면 인코더 점수 행렬(HW)^2는 16배, 선형 항은 4배
    a, b = 2 * 256 * S * S, 2 * 256 * (4 * S) ** 2
    assert b / a == 16
    # 디코더 교차 어텐션은 HW에 선형 (N HW), 인코더 자기 어텐션은 이차
    d1, d2 = transformer_macs(S)["decoder"], transformer_macs(2 * S)["decoder"]
    assert d2 < 2 * d1 and d2 > d1
