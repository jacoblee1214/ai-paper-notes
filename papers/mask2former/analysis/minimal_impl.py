"""Mask2Former(arXiv:2112.01527)의 핵심 계산을 PyTorch로 작게 구현한 토이.

학습하지 않는다. 무작위 초기화한 작은 모듈(C <= 64, 질의 <= 20, 배치 <= 4)로 순전파 성질만 확인한다.
구현한 것:
  - masked attention (논문 식 1-3): 이전 층 마스크 예측을 이진화해 교차 어텐션의 허용 위치를 정한다.
    마스크가 한 행 전체를 가리면 전체 어텐션으로 되돌린다(공식 코드의 동작, 논문 식에는 없음).
  - 다중 해상도 라운드 로빈 디코더: 1/32, 1/16, 1/8 특징을 층마다 돌려 가며 쓰고 3L층을 쌓는다.
    층 순서는 마스크 교차 어텐션 -> 자기 어텐션 -> FFN, 학습 가능한 질의 특징, dropout 없음(3.2.3절).
  - 헝가리안 매칭 비용: 분류 + 이진 교차 엔트로피 + dice, 모든 질의와 정답이 같은 K개 점을 공유(3.3절).
  - 점 샘플링: 균일 점, 불확실도 기반 중요도 샘플링(PointRend), 정답 마스크의 점 샘플링 값.
공식 코드(facebookresearch/Mask2Former, mask2former_transformer_decoder.py, matcher.py)는 읽기만 했고 복사하지 않았다.
"""
import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------- masked attention
def binarize_mask_logits(mask_logits, size):
    """식 3: 이전 층 마스크 로짓 (B,N,H,W)를 (h,w)로 줄이고 0.5에서 이진화한다.
    반환: (B,N,h*w) bool, True = 가려진(attention 불허) 위치. 기울기는 흐르지 않는다."""
    m = F.interpolate(mask_logits.detach(), size=size, mode="bilinear", align_corners=False)
    return m.sigmoid().flatten(2) < 0.5


def attention(q, k, v, blocked=None, fallback=True):
    """q (B,h,N,d), k,v (B,h,S,d), blocked (B,N,S) bool 또는 None. 반환 (출력, 가중치 (B,h,N,S)).
    fallback=True면 한 질의의 모든 위치가 가려진 행은 가림을 풀어 전체 어텐션을 한다(공식 코드).
    fallback=False는 논문 식 2-3 그대로라서 그런 행이 NaN이 된다(softmax 안이 전부 -inf)."""
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if blocked is not None:
        if fallback:
            blocked = blocked & ~blocked.all(-1, keepdim=True)
        scores = scores.masked_fill(blocked[:, None], float("-inf"))
    w = scores.softmax(-1)
    return w @ v, w


def attention_additive(q, k, v, blocked):
    """식 2 그대로: softmax(M + QK^T) V, M은 0 또는 -inf인 가산 마스크. (대조용)"""
    add = torch.zeros(blocked.shape, dtype=q.dtype).masked_fill(blocked, float("-inf"))[:, None]
    w = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]) + add).softmax(-1)
    return w @ v, w


def _split(x, heads):
    B, L, C = x.shape
    return x.view(B, L, heads, C // heads).transpose(1, 2)


class MaskedCrossAttention(nn.Module):
    """식 1-2 + 잔차 + LayerNorm(post-norm). 질의 위치 임베딩은 q에만, 영상 위치 임베딩은 k에만 더한다."""

    def __init__(self, C, heads):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = (nn.Linear(C, C) for _ in range(4))
        self.norm = nn.LayerNorm(C)

    def forward(self, x, mem, blocked, query_pos, mem_pos, fallback=True):
        q = _split(self.q(x + query_pos), self.heads)
        k = _split(self.k(mem + mem_pos), self.heads)
        v = _split(self.v(mem), self.heads)
        out, w = attention(q, k, v, blocked, fallback)
        out = self.o(out.transpose(1, 2).reshape(x.shape))
        return self.norm(x + out), w


class SelfAttention(nn.Module):
    def __init__(self, C, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(C, heads, dropout=0.0, batch_first=True)
        self.norm = nn.LayerNorm(C)

    def forward(self, x, query_pos):
        qk = x + query_pos
        return self.norm(x + self.attn(qk, qk, x, need_weights=False)[0])


class FFN(nn.Module):
    def __init__(self, C, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(C, hidden), nn.ReLU(), nn.Linear(hidden, C))
        self.norm = nn.LayerNorm(C)

    def forward(self, x):
        return self.norm(x + self.net(x))


def sine_pos_2d(h, w, C):
    """DETR식 2차원 사인 위치 임베딩 (h*w, C). C는 4의 배수."""
    d = C // 4
    freq = 10000 ** (torch.arange(d, dtype=torch.float32) / d)
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    ys, xs = (ys.flatten()[:, None] / freq), (xs.flatten()[:, None] / freq)
    return torch.cat([ys.sin(), ys.cos(), xs.sin(), xs.cos()], dim=1)


class MultiScaleMaskedDecoder(nn.Module):
    """Mask2Former의 Transformer 디코더(그림 2 오른쪽). 3L층, 층 i는 해상도 i % 3의 특징을 쓴다.
    feats: [1/32, 1/16, 1/8] 특징 (B,C,h_i,w_i), mask_features: (B,C,H,W) 픽셀 임베딩(1/4)."""

    def __init__(self, C=32, heads=4, num_queries=8, num_classes=5, rounds=2, ffn=64, num_levels=3):
        super().__init__()
        self.C, self.num_levels, self.num_layers = C, num_levels, rounds * num_levels
        self.query_feat = nn.Embedding(num_queries, C)  # 학습 가능한 질의 특징 X0 (0 초기화 아님)
        self.query_pos = nn.Embedding(num_queries, C)
        self.level_embed = nn.Embedding(num_levels, C)
        self.cross = nn.ModuleList(MaskedCrossAttention(C, heads) for _ in range(self.num_layers))
        self.self_attn = nn.ModuleList(SelfAttention(C, heads) for _ in range(self.num_layers))
        self.ffn = nn.ModuleList(FFN(C, ffn) for _ in range(self.num_layers))
        self.norm = nn.LayerNorm(C)
        self.class_embed = nn.Linear(C, num_classes + 1)
        self.mask_embed = nn.Sequential(nn.Linear(C, C), nn.ReLU(), nn.Linear(C, C), nn.ReLU(), nn.Linear(C, C))

    def predict(self, x, mask_features):
        x = self.norm(x)
        return self.class_embed(x), torch.einsum("bqc,bchw->bqhw", self.mask_embed(x), mask_features)

    def forward(self, feats, mask_features, fallback=True, use_mask=True):
        B = mask_features.shape[0]
        sizes = [tuple(f.shape[-2:]) for f in feats]
        mem = [f.flatten(2).transpose(1, 2) + self.level_embed.weight[i] for i, f in enumerate(feats)]
        pos = [sine_pos_2d(*s, self.C).expand(B, -1, -1) for s in sizes]
        x = self.query_feat.weight.expand(B, -1, -1)
        qpos = self.query_pos.weight.expand(B, -1, -1)

        logits, masks, trace = [], [], []
        cls, msk = self.predict(x, mask_features)  # M0: 학습 가능한 질의에서 바로 예측 (영상 특징을 아직 안 봄)
        logits.append(cls), masks.append(msk)
        for i in range(self.num_layers):
            lvl = i % self.num_levels  # 라운드 로빈
            blocked = binarize_mask_logits(masks[-1], sizes[lvl]) if use_mask else None
            x, w = self.cross[i](x, mem[lvl], blocked, qpos, pos[lvl], fallback)
            x = self.self_attn[i](x, qpos)
            x = self.ffn[i](x)
            cls, msk = self.predict(x, mask_features)
            logits.append(cls), masks.append(msk)
            trace.append({"layer": i, "level": lvl, "size": sizes[lvl], "blocked": blocked, "weights": w})
        return {"pred_logits": logits, "pred_masks": masks, "trace": trace}


# ---------------------------------------------------------------- 점 샘플링과 매칭
def point_sample(masks, coords):
    """masks (N,H,W), coords (N,K,2) 또는 (K,2), 값은 [0,1]의 (x,y). 이중선형 보간 값 (N,K)."""
    N = masks.shape[0]
    if coords.dim() == 2:
        coords = coords[None].expand(N, -1, -1)
    out = F.grid_sample(masks[:, None].float(), coords[:, :, None, :] * 2 - 1, mode="bilinear", align_corners=False)
    return out[:, 0, :, 0]


def pixel_center_coords(H, W):
    """(H*W,2) 모든 픽셀 중심의 (x,y) 좌표. 이 점들로 point_sample하면 원래 마스크 값이 정확히 나온다."""
    ys, xs = torch.meshgrid((torch.arange(H) + 0.5) / H, (torch.arange(W) + 0.5) / W, indexing="ij")
    return torch.stack([xs.flatten(), ys.flatten()], dim=1)


def uncertain_point_coords(mask_logits, K, oversample=3.0, importance=0.75, generator=None):
    """PointRend식 중요도 샘플링. 균일 점 oversample*K개를 뽑아 |로짓|이 작은(불확실한) importance*K개를 고르고
    나머지 (1-importance)*K개는 균일 점으로 채운다. mask_logits (N,H,W) -> (N,K,2)와 불확실 점 수."""
    N = mask_logits.shape[0]
    cand = torch.rand(N, int(K * oversample), 2, generator=generator)
    unc = -point_sample(mask_logits, cand).abs()
    n_unc = int(importance * K)
    idx = unc.topk(n_unc, dim=1).indices
    chosen = torch.gather(cand, 1, idx[..., None].expand(-1, -1, 2))
    rand = torch.rand(N, K - n_unc, 2, generator=generator)
    return torch.cat([chosen, rand], dim=1), n_unc


def matching_cost(pred_logits, pred_masks, tgt_labels, tgt_masks, coords, w_cls=2.0, w_mask=5.0, w_dice=5.0):
    """질의 Q개 x 정답 M개 비용 행렬. pred_logits (Q,C+1), pred_masks (Q,H,W), tgt_masks (M,H,W),
    coords (K,2)는 모든 질의와 정답이 공유한다. 가중치 2/5/5는 공식 설정(CLASS/MASK/DICE_WEIGHT)."""
    prob = pred_logits.softmax(-1)
    cost_cls = -prob[:, tgt_labels]
    pm, tm = point_sample(pred_masks, coords), point_sample(tgt_masks.float(), coords)
    K = pm.shape[1]
    pos, neg = F.softplus(-pm), F.softplus(pm)  # 정답 1, 0일 때의 BCE
    cost_mask = (pos @ tm.T + neg @ (1 - tm).T) / K
    s = pm.sigmoid()
    cost_dice = 1 - (2 * s @ tm.T + 1) / (s.sum(-1)[:, None] + tm.sum(-1)[None] + 1)
    return w_cls * cost_cls + w_mask * cost_mask + w_dice * cost_dice


def hungarian(cost):
    """(Q,M) 비용 -> (질의 인덱스, 정답 인덱스), 합이 최소인 일대일 대응(M <= Q)."""
    r, c = linear_sum_assignment(cost.detach().numpy())
    return torch.as_tensor(r), torch.as_tensor(c)


def brute_force_assignment(cost):
    """전수 열거로 최소 비용 대응을 찾는다(작은 크기 검산용). 반환 (최소 합, {정답 j: 질의 i})."""
    Q, M = cost.shape
    best = None
    for rows in itertools.permutations(range(Q), M):
        tot = sum(cost[r, j].item() for j, r in enumerate(rows))
        if best is None or tot < best[0]:
            best = (tot, {j: r for j, r in enumerate(rows)})
    return best


# ---------------------------------------------------------------- 메모리 산술 (점 손실)
def mask_loss_bytes(num_masks, H, W, num_layers, tensors_per_mask=4, bytes_per=4):
    """마스크 손실이 역전파용으로 들고 있는 텐서의 바이트 수 근사.
    num_masks개 마스크를 H x W에서 계산하고, 층마다(보조 손실 포함) tensors_per_mask개 중간 텐서
    (확대한 로짓, sigmoid, BCE 항, dice 항)를 보관한다고 가정한다."""
    return num_masks * H * W * num_layers * tensors_per_mask * bytes_per


def point_loss_bytes(num_masks, K, num_layers, tensors_per_mask=4, bytes_per=4):
    return num_masks * K * num_layers * tensors_per_mask * bytes_per


def sample_mean_relative_se(values, K):
    """유한 모집단에서 값 하나를 균일하게 K번 복원 추출한 표본 평균의 상대 표준오차 = (표준편차/평균)/sqrt(K).
    닫힌 식이라 몬테카를로 없이 점 샘플 BCE의 정확도를 가늠한다."""
    v = values.double().flatten()
    return (v.std(unbiased=False) / v.mean() / math.sqrt(K)).item()
