"""DETR(arXiv:2005.12872)의 핵심 계산을 PyTorch로 작게 구현한 토이.

학습하지 않는다. 무작위 초기화한 작은 모듈(d <= 256, 질의 <= 100, 배치 <= 4)로 순전파 성질만 확인한다.
구현한 것:
  - 헝가리안 매칭 비용(식 1): 분류 -p(c) + L1 + GIoU. 공식 설정 가중치 1/5/2. scipy 해와 전수 열거 해를 함께 둔다.
  - 집합 손실(식 2): 매칭된 쌍의 -log p + 박스 손실, no-object 가중치 eos_coef = 0.1, 보조 디코딩 손실(층마다 따로 매칭).
    분류 손실의 정규화 방식 두 가지(공식 코드의 가중 평균, 부록 A.2의 "객체 수로 나눔")를 모두 둔다.
  - 인코더-디코더 Transformer(3.2절, 부록 A.3 그림 10): 위치 임베딩을 모든 어텐션의 q, k에만 더하고, 디코더 입력은 0,
    객체 질의는 학습 가능한 위치 임베딩, 공유 LayerNorm과 공유 예측 헤드로 모든 디코더 층의 출력을 낸다.
  - 파라미터 수와 곱셈-덧셈(MAC) 산술: ResNet 합성곱 목록, 인코더·디코더 층별 닫힌 식.
공식 코드(facebookresearch/detr, models/matcher.py, detr.py, transformer.py)는 읽기만 했고 복사하지 않았다.
"""
import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------- 박스
def box_cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def pairwise_giou(a, b):
    """식 10. a (N,4), b (M,4), xyxy. 반환 (N,M) GIoU = IoU - |B \\ (A u B)| / |B|."""
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None] - inter
    lt_c = torch.min(a[:, None, :2], b[None, :, :2])
    rb_c = torch.max(a[:, None, 2:], b[None, :, 2:])
    whc = (rb_c - lt_c).clamp(min=0)
    hull = whc[..., 0] * whc[..., 1]
    return inter / union - (hull - union) / hull


# ---------------------------------------------------------------- 매칭 비용과 헝가리안 매칭
def cost_components(logits, boxes, tgt_labels, tgt_boxes):
    """질의 N개 x 정답 M개의 비용 세 성분. logits (N,K+1), boxes (N,4) cxcywh, tgt_labels (M,), tgt_boxes (M,4).
    분류 -p(c)(확률, 로그 아님: 논문 3.1절), 박스 L1, -GIoU."""
    prob = logits.softmax(-1)
    cls = -prob[:, tgt_labels]
    l1 = torch.cdist(boxes, tgt_boxes, p=1)
    giou = -pairwise_giou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(tgt_boxes))
    return cls, l1, giou


def matching_cost(logits, boxes, tgt_labels, tgt_boxes, w_cls=1.0, w_l1=5.0, w_giou=2.0):
    """식 1의 L_match 행렬. 가중치 1/5/2는 공식 설정(set_cost_class, set_cost_bbox, set_cost_giou)."""
    cls, l1, giou = cost_components(logits, boxes, tgt_labels, tgt_boxes)
    return w_cls * cls + w_l1 * l1 + w_giou * giou


def hungarian(cost):
    """(N,M) 비용 -> (질의 인덱스, 정답 인덱스). 쌍의 수는 min(N,M). 정답 순서로 정렬해 돌려준다."""
    r, c = linear_sum_assignment(cost.detach().numpy())
    order = c.argsort()
    return torch.as_tensor(r[order]), torch.as_tensor(c[order])


def brute_force_assignment(cost):
    """전수 열거로 최소 비용 대응. 반환 (최소 합, {정답 j: 질의 i}). N >= M인 작은 크기만."""
    N, M = cost.shape
    best = None
    for rows in itertools.permutations(range(N), M):
        tot = sum(cost[r, j].item() for j, r in enumerate(rows))
        if best is None or tot < best[0]:
            best = (tot, {j: r for j, r in enumerate(rows)})
    return best


def match(logits, boxes, targets, **cost_w):
    """배치 전체 매칭. logits (B,N,K+1), boxes (B,N,4), targets = [{'labels','boxes'}, ...]."""
    out = []
    with torch.no_grad():
        for i, t in enumerate(targets):
            c = matching_cost(logits[i], boxes[i], t["labels"], t["boxes"], **cost_w)
            out.append(hungarian(c))
    return out


# ---------------------------------------------------------------- 집합 손실 (식 2)
def _layer_loss(logits, boxes, targets, indices, num_classes, eos_coef, ce_norm, num_boxes):
    B, N, _ = logits.shape
    tgt_cls = torch.full((B, N), num_classes, dtype=torch.long)  # 마지막 클래스 = no-object
    for i, (qi, tj) in enumerate(indices):
        tgt_cls[i, qi] = targets[i]["labels"][tj]
    weight = torch.ones(num_classes + 1)
    weight[-1] = eos_coef
    nll = F.cross_entropy(logits.transpose(1, 2), tgt_cls, reduction="none")  # (B,N)
    w = weight[tgt_cls]
    if ce_norm == "weighted_mean":  # 공식 코드: F.cross_entropy(weight=...)의 평균 = sum(w nll)/sum(w)
        loss_ce = (w * nll).sum() / w.sum()
    elif ce_norm == "num_boxes":  # 부록 A.2 서술: 객체 수로 나눔
        loss_ce = (w * nll).sum() / num_boxes
    else:
        raise ValueError(ce_norm)
    src = torch.cat([boxes[i, qi] for i, (qi, _) in enumerate(indices)]) if indices else boxes.new_zeros(0, 4)
    tgt = torch.cat([targets[i]["boxes"][tj] for i, (_, tj) in enumerate(indices)])
    if src.shape[0]:
        loss_l1 = (src - tgt).abs().sum() / num_boxes
        giou = pairwise_giou(box_cxcywh_to_xyxy(src), box_cxcywh_to_xyxy(tgt)).diagonal()
        loss_giou = (1 - giou).sum() / num_boxes
    else:
        loss_l1 = loss_giou = boxes.sum() * 0.0
    return {"loss_ce": loss_ce, "loss_bbox": loss_l1, "loss_giou": loss_giou}


def set_loss(outputs, targets, num_classes, eos_coef=0.1, ce_norm="weighted_mean",
             w_loss=(1.0, 5.0, 2.0), cost_w=None):
    """outputs = {'pred_logits','pred_boxes','aux_outputs':[...]}. 마지막 층과 보조 층마다 따로 매칭한다.
    반환 dict: 'layer{l}': 층별 손실 성분, 'indices': 층별 매칭, 'total': 가중합."""
    cost_w = cost_w or {}
    num_boxes = float(max(sum(len(t["labels"]) for t in targets), 1))  # 부록 A.2: 배치 전체 객체 수, 최소 1
    layers = list(outputs.get("aux_outputs", [])) + [outputs]
    res = {"indices": []}
    total = 0.0
    for l, o in enumerate(layers):
        idx = match(o["pred_logits"], o["pred_boxes"], targets, **cost_w)
        comp = _layer_loss(o["pred_logits"], o["pred_boxes"], targets, idx, num_classes, eos_coef, ce_norm, num_boxes)
        res[f"layer{l}"] = comp
        res["indices"].append(idx)
        total = total + w_loss[0] * comp["loss_ce"] + w_loss[1] * comp["loss_bbox"] + w_loss[2] * comp["loss_giou"]
    res["total"] = total
    return res


# ---------------------------------------------------------------- 위치 인코딩
def sine_pos_2d(h, w, d, mask=None, normalize=True):
    """DETR의 2차원 사인 위치 인코딩 (B,d,h,w) (mask None이면 B=1). 좌표마다 d/2 채널, 사인·코사인 교차.
    mask (B,h,w) True = 패딩. normalize면 패딩을 뺀 유효 영역 끝이 2π가 되게 정규화한다(공식 코드 기본)."""
    if mask is None:
        mask = torch.zeros(1, h, w, dtype=torch.bool)
    not_mask = ~mask
    y = not_mask.cumsum(1, dtype=torch.float32)
    x = not_mask.cumsum(2, dtype=torch.float32)
    if normalize:
        y = y / (y[:, -1:, :] + 1e-6) * 2 * math.pi
        x = x / (x[:, :, -1:] + 1e-6) * 2 * math.pi
    n = d // 2
    dim_t = 10000 ** (2 * (torch.arange(n, dtype=torch.float32) // 2) / n)
    px, py = x[..., None] / dim_t, y[..., None] / dim_t
    px = torch.stack([px[..., 0::2].sin(), px[..., 1::2].cos()], dim=4).flatten(3)
    py = torch.stack([py[..., 0::2].sin(), py[..., 1::2].cos()], dim=4).flatten(3)
    return torch.cat([py, px], dim=3).permute(0, 3, 1, 2)


# ---------------------------------------------------------------- Transformer
class EncoderLayer(nn.Module):
    def __init__(self, d, heads, ffn):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, dropout=0.0, batch_first=True)
        self.l1, self.l2 = nn.Linear(d, ffn), nn.Linear(ffn, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x, pos, kpm):
        qk = x + pos  # 위치는 q, k에만 (식 7)
        x = self.n1(x + self.attn(qk, qk, x, key_padding_mask=kpm, need_weights=False)[0])
        return self.n2(x + self.l2(F.relu(self.l1(x))))


class DecoderLayer(nn.Module):
    def __init__(self, d, heads, ffn):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, heads, dropout=0.0, batch_first=True)
        self.ca = nn.MultiheadAttention(d, heads, dropout=0.0, batch_first=True)
        self.l1, self.l2 = nn.Linear(d, ffn), nn.Linear(ffn, d)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, tgt, mem, pos, qpos, kpm):
        qk = tgt + qpos
        tgt = self.n1(tgt + self.sa(qk, qk, tgt, need_weights=False)[0])
        tgt = self.n2(tgt + self.ca(tgt + qpos, mem + pos, mem, key_padding_mask=kpm, need_weights=False)[0])
        return self.n3(tgt + self.l2(F.relu(self.l1(tgt))))


class DETRTransformer(nn.Module):
    """인코더 끝 LayerNorm 없음, 디코더 끝 공유 LayerNorm(모든 층의 중간 출력에도 적용)."""

    def __init__(self, d=32, heads=4, enc=2, dec=3, ffn=64):
        super().__init__()
        self.enc = nn.ModuleList(EncoderLayer(d, heads, ffn) for _ in range(enc))
        self.dec = nn.ModuleList(DecoderLayer(d, heads, ffn) for _ in range(dec))
        self.dec_norm = nn.LayerNorm(d)

    def forward(self, src, pos, query_pos, kpm=None):
        """src, pos (B,S,d), query_pos (N,d), kpm (B,S) True=패딩. 반환 (층 수, B, N, d)."""
        mem = src
        for layer in self.enc:
            mem = layer(mem, pos, kpm)
        tgt = torch.zeros(src.shape[0], query_pos.shape[0], src.shape[-1])  # 디코더 입력 0
        qpos = query_pos[None].expand(src.shape[0], -1, -1)
        outs = []
        for layer in self.dec:
            tgt = layer(tgt, mem, pos, qpos, kpm)
            outs.append(self.dec_norm(tgt))
        return torch.stack(outs)


class MiniDETR(nn.Module):
    """백본 없이 특징 맵 (B,C,h,w)을 받는 DETR. 예측 헤드는 모든 디코더 층이 공유한다."""

    def __init__(self, in_ch=16, d=32, heads=4, enc=2, dec=3, ffn=64, num_queries=8, num_classes=5):
        super().__init__()
        self.d = d
        self.input_proj = nn.Conv2d(in_ch, d, 1)
        self.transformer = DETRTransformer(d, heads, enc, dec, ffn)
        self.query_embed = nn.Embedding(num_queries, d)
        self.class_embed = nn.Linear(d, num_classes + 1)
        self.bbox_embed = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 4))

    def forward(self, feat, mask=None, pos_scale=1.0):
        B, _, h, w = feat.shape
        src = self.input_proj(feat).flatten(2).transpose(1, 2)
        pos = pos_scale * sine_pos_2d(h, w, self.d, mask).expand(B, -1, -1, -1).flatten(2).transpose(1, 2)
        kpm = mask.flatten(1) if mask is not None else None
        hs = self.transformer(src, pos, self.query_embed.weight, kpm)
        logits, boxes = self.class_embed(hs), self.bbox_embed(hs).sigmoid()
        out = {"pred_logits": logits[-1], "pred_boxes": boxes[-1]}
        out["aux_outputs"] = [{"pred_logits": a, "pred_boxes": b} for a, b in zip(logits[:-1], boxes[:-1])]
        return out


# ---------------------------------------------------------------- 파라미터 수와 MAC 산술
def attn_params(d):
    return 4 * d * d + 4 * d  # in_proj(3 d^2 + 3d) + out_proj(d^2 + d)


def ffn_params(d, f):
    return 2 * d * f + f + d


def encoder_layer_params(d, f):
    return attn_params(d) + ffn_params(d, f) + 2 * 2 * d


def decoder_layer_params(d, f):
    return 2 * attn_params(d) + ffn_params(d, f) + 3 * 2 * d


def detr_nonbackbone_params(in_ch=2048, d=256, f=2048, enc=6, dec=6, num_queries=100, num_classes=91):
    """입력 1x1 합성곱 + 질의 임베딩 + 인코더 + 디코더(+끝 LayerNorm) + 분류 헤드 + 박스 MLP(3층)."""
    return (in_ch * d + d + num_queries * d + enc * encoder_layer_params(d, f) + dec * decoder_layer_params(d, f)
            + 2 * d + d * (num_classes + 1) + (num_classes + 1) + 2 * (d * d + d) + d * 4 + 4)


def _conv_out(n, k, s, p, dil=1):
    return (n + 2 * p - dil * (k - 1) - 1) // s + 1


def resnet_stats(H, W, blocks=(3, 4, 6, 3), dilate_c5=False):
    """torchvision 방식(v1.5, 3x3에 stride) ResNet 합성곱 몸통(fc 제외). 반환 dict:
    conv_params, bn_params(affine 2*채널), macs(합성곱만), feat_hw(마지막 특징 맵 크기),
    frozen_stem_layer1_params(conv1 + layer1 합성곱 가중치)."""
    cp = bp = macs = 0

    def conv(cin, cout, k, hw, s, p, dil=1):
        nonlocal cp, bp, macs
        ho, wo = _conv_out(hw[0], k, s, p, dil), _conv_out(hw[1], k, s, p, dil)
        cp += cin * cout * k * k
        bp += 2 * cout
        macs += cin * cout * k * k * ho * wo
        return ho, wo

    hw = conv(3, 64, 7, (H, W), 2, 3)
    hw = (_conv_out(hw[0], 3, 2, 1), _conv_out(hw[1], 3, 2, 1))  # maxpool
    cin, prev_dil, dil = 64, 1, 1
    for li, (planes, n) in enumerate(zip((64, 128, 256, 512), blocks)):
        stride = 1 if li == 0 else 2
        if li == 3 and dilate_c5:
            dil *= stride
            stride = 1
        for b in range(n):
            s = stride if b == 0 else 1
            d3 = prev_dil if b == 0 else dil
            h1 = conv(cin, planes, 1, hw, 1, 0)
            h2 = conv(planes, planes, 3, h1, s, d3, d3)
            h3 = conv(planes, planes * 4, 1, h2, 1, 0)
            if b == 0 and (s != 1 or cin != planes * 4):
                conv(cin, planes * 4, 1, hw, s, 0)
            hw, cin = h3, planes * 4
        prev_dil = dil
        if li == 0:
            frozen = cp  # 공식 코드는 conv1과 layer1을 얼려서 requires_grad=False (backbone.py)
    return {"conv_params": cp, "bn_params": bp, "macs": macs, "feat_hw": hw, "frozen_stem_layer1_params": frozen}


def transformer_macs(S, N=100, d=256, f=2048, enc=6, dec=6, in_ch=2048, num_classes=91, heads_on_all_layers=True):
    """인코더·디코더·입력 투영·예측 헤드의 곱셈-덧셈 수. S = H*W 토큰 수. softmax, LayerNorm 등 원소별 연산은 뺀다."""
    enc_layer = 4 * d * d * S + 2 * d * S * S + 2 * d * f * S
    dec_layer = (4 * d * d * N + 2 * d * N * N            # 자기 어텐션
                 + 2 * d * d * N + 2 * d * d * S + 2 * d * N * S  # 교차 어텐션: q, out 투영(N), k, v 투영(S), 점수·값
                 + 2 * d * f * N)
    head = N * (d * (num_classes + 1) + 2 * d * d + 4 * d)
    heads = head * (dec if heads_on_all_layers else 1)
    return {"input_proj": in_ch * d * S, "encoder": enc * enc_layer, "decoder": dec * dec_layer, "heads": heads}
