"""Segment Anything (arXiv:2304.02643)의 핵심 연산을 작게 구현한 PyTorch 토이. 학습하지 않는다.

구현 범위(모두 무작위 초기화, 순전파 성질 확인용)
  - 프롬프트 인코더: 무작위 푸리에 위치 부호화(점, 상자 모서리), 마스크 프롬프트 합성곱
  - 양방향(two-way) 어텐션 마스크 디코더: 출력 토큰 = IoU 토큰 1 + 마스크 토큰 4(다중 마스크 3 + 단일 마스크 1)
  - 모호성 인식 손실: 마스크 K개 중 손실이 가장 작은 하나에만 마스크 기울기를 보냄
  - 좌표 변환: 가장 긴 변 기준 리사이즈, 정사각 패딩, 마스크 후처리(업샘플, 패딩 제거, 원본 크기)
  - 영상 임베딩을 한 번만 계산하고 프롬프트마다 디코더만 도는 예측기
  - 창 어텐션 + 전역 어텐션 ViT 인코더(상대 위치 포함)와, 인코더·디코더 MAC·파라미터 닫힌 식

공식 코드(facebookresearch/segment-anything)를 정적으로 읽고 논문 설명으로 직접 짠 것이다. 가중치는 쓰지 않는다.
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

# ---------------------------------------------------------------------------------------------
# 공통 부품
# ---------------------------------------------------------------------------------------------


class LayerNorm2d(nn.Module):
    """채널 축 LayerNorm (B, C, H, W)."""

    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class MLP(nn.Module):
    def __init__(self, i: int, h: int, o: int, n: int):
        super().__init__()
        dims = [i] + [h] * (n - 1) + [o]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x):
        for k, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if k < len(self.layers) - 1 else layer(x)
        return x


class Attention(nn.Module):
    """q/k/v를 dim/downsample로 줄여 쓰는 어텐션. 행렬곱을 명시적으로 써서 FLOPs를 셀 수 있게 한다."""

    def __init__(self, dim: int, heads: int, downsample: int = 1):
        super().__init__()
        self.heads = heads
        self.inner = dim // downsample
        assert self.inner % heads == 0
        self.q = nn.Linear(dim, self.inner)
        self.k = nn.Linear(dim, self.inner)
        self.v = nn.Linear(dim, self.inner)
        self.out = nn.Linear(self.inner, dim)

    def _split(self, x):
        b, n, c = x.shape
        return x.reshape(b, n, self.heads, c // self.heads).transpose(1, 2)

    def forward(self, q, k, v):
        q, k, v = self._split(self.q(q)), self._split(self.k(k)), self._split(self.v(v))
        a = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1]), dim=-1)
        o = (a @ v).transpose(1, 2).reshape(q.shape[0], -1, self.inner)
        return self.out(o)


# ---------------------------------------------------------------------------------------------
# 프롬프트 인코더
# ---------------------------------------------------------------------------------------------


class RandomFourierPE(nn.Module):
    """무작위 푸리에 특징 위치 부호화. coords in [0,1]^2 -> [sin(2π(2c-1)G), cos(...)], G ~ N(0, scale²)."""

    def __init__(self, num_pos_feats: int, scale: float = 1.0):
        super().__init__()
        self.register_buffer("G", scale * torch.randn(2, num_pos_feats))

    def encode01(self, c01: torch.Tensor) -> torch.Tensor:
        x = 2 * math.pi * ((2 * c01 - 1) @ self.G)
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)

    def with_coords(self, px: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
        """px는 (x, y) 화소 좌표, image_size는 (H, W). 정사각 패딩된 입력 크기로 나눈다."""
        h, w = image_size
        c = px.clone().float()
        c[..., 0] = c[..., 0] / w
        c[..., 1] = c[..., 1] / h
        return self.encode01(c)

    def grid(self, h: int, w: int) -> torch.Tensor:
        """(C, h, w): 임베딩 격자 각 칸 중심의 부호화."""
        ys = (torch.arange(h) + 0.5) / h
        xs = (torch.arange(w) + 0.5) / w
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return self.encode01(torch.stack([xx, yy], dim=-1)).permute(2, 0, 1)


class PromptEncoder(nn.Module):
    """점(전경/배경), 상자(두 모서리), 마스크(밀집)를 D차원 임베딩으로 바꾼다."""

    def __init__(self, dim: int, embed_hw: Tuple[int, int], input_hw: Tuple[int, int], mask_chans: int = 16):
        super().__init__()
        self.dim, self.embed_hw, self.input_hw = dim, embed_hw, input_hw
        self.pe = RandomFourierPE(dim // 2)
        self.point_embeddings = nn.ModuleList(nn.Embedding(1, dim) for _ in range(4))  # 배경, 전경, 왼쪽 위, 오른쪽 아래
        self.not_a_point = nn.Embedding(1, dim)
        self.no_mask = nn.Embedding(1, dim)
        self.mask_down = nn.Sequential(
            nn.Conv2d(1, mask_chans // 4, 2, 2), LayerNorm2d(mask_chans // 4), nn.GELU(),
            nn.Conv2d(mask_chans // 4, mask_chans, 2, 2), LayerNorm2d(mask_chans), nn.GELU(),
            nn.Conv2d(mask_chans, dim, 1),
        )

    def dense_pe(self) -> torch.Tensor:
        return self.pe.grid(*self.embed_hw).unsqueeze(0)

    def embed_points(self, pts, labels, pad: bool):
        pts = pts + 0.5  # 화소 중심
        if pad:  # 상자가 없으면 레이블 -1의 빈 점 하나를 덧붙인다
            pts = torch.cat([pts, torch.zeros(pts.shape[0], 1, 2)], dim=1)
            labels = torch.cat([labels, -torch.ones(labels.shape[0], 1, dtype=labels.dtype)], dim=1)
        e = self.pe.with_coords(pts, self.input_hw)
        e = torch.where((labels == -1)[..., None], self.not_a_point.weight.expand_as(e), e)
        e = e + (labels == 0)[..., None] * self.point_embeddings[0].weight
        e = e + (labels == 1)[..., None] * self.point_embeddings[1].weight
        return e

    def embed_boxes(self, boxes):
        c = (boxes + 0.5).reshape(-1, 2, 2)
        e = self.pe.with_coords(c, self.input_hw)
        return torch.stack([e[:, 0] + self.point_embeddings[2].weight, e[:, 1] + self.point_embeddings[3].weight], dim=1)

    def forward(self, points=None, boxes=None, masks=None):
        if points is not None:
            bs = points[0].shape[0]
        elif boxes is not None:
            bs = boxes.shape[0]
        elif masks is not None:
            bs = masks.shape[0]
        else:
            bs = 1
        sparse = torch.empty(bs, 0, self.dim)
        if points is not None:
            sparse = torch.cat([sparse, self.embed_points(points[0], points[1], pad=boxes is None)], dim=1)
        if boxes is not None:
            sparse = torch.cat([sparse, self.embed_boxes(boxes)], dim=1)
        if masks is not None:
            dense = self.mask_down(masks)
        else:
            dense = self.no_mask.weight.reshape(1, -1, 1, 1).expand(bs, -1, *self.embed_hw)
        return sparse, dense


# ---------------------------------------------------------------------------------------------
# 양방향 어텐션 마스크 디코더
# ---------------------------------------------------------------------------------------------


class TwoWayBlock(nn.Module):
    """(1) 토큰 자기 어텐션 (2) 토큰 -> 영상 (3) 토큰 MLP (4) 영상 -> 토큰."""

    def __init__(self, dim, heads, mlp_dim, down=2, skip_first_pe=False):
        super().__init__()
        self.self_attn = Attention(dim, heads)
        self.n1 = nn.LayerNorm(dim)
        self.t2i = Attention(dim, heads, down)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_dim), nn.ReLU(), nn.Linear(mlp_dim, dim))
        self.n3 = nn.LayerNorm(dim)
        self.n4 = nn.LayerNorm(dim)
        self.i2t = Attention(dim, heads, down)
        self.skip_first_pe = skip_first_pe

    def forward(self, queries, keys, query_pe, key_pe):
        if self.skip_first_pe:
            queries = self.self_attn(queries, queries, queries)
        else:
            q = queries + query_pe
            queries = queries + self.self_attn(q, q, queries)
        queries = self.n1(queries)
        q, k = queries + query_pe, keys + key_pe
        queries = self.n2(queries + self.t2i(q, k, keys))
        queries = self.n3(queries + self.mlp(queries))
        q, k = queries + query_pe, keys + key_pe
        keys = self.n4(keys + self.i2t(k, q, queries))
        return queries, keys


class TwoWayTransformer(nn.Module):
    def __init__(self, depth, dim, heads, mlp_dim, down=2):
        super().__init__()
        self.layers = nn.ModuleList(TwoWayBlock(dim, heads, mlp_dim, down, skip_first_pe=(i == 0)) for i in range(depth))
        self.final = Attention(dim, heads, down)
        self.norm_final = nn.LayerNorm(dim)

    def forward(self, image_emb, image_pe, tokens):
        b, c, h, w = image_emb.shape
        keys = image_emb.flatten(2).permute(0, 2, 1)
        key_pe = image_pe.flatten(2).permute(0, 2, 1)
        queries = tokens
        for layer in self.layers:
            queries, keys = layer(queries, keys, tokens, key_pe)
        attn = self.final(queries + tokens, keys + key_pe, keys)
        return self.norm_final(queries + attn), keys


class MaskDecoder(nn.Module):
    """토큰 순서: [IoU, 마스크0(단일 마스크용), 마스크1, 마스크2, 마스크3(다중 마스크용)] + 프롬프트 토큰."""

    NUM_MULTI = 3

    def __init__(self, dim, depth=2, heads=8, mlp_dim=None, iou_hidden=None):
        super().__init__()
        self.dim = dim
        self.transformer = TwoWayTransformer(depth, dim, heads, mlp_dim or 8 * dim)
        self.iou_token = nn.Embedding(1, dim)
        self.num_mask_tokens = self.NUM_MULTI + 1
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, dim)
        self.up = nn.Sequential(
            nn.ConvTranspose2d(dim, dim // 4, 2, 2), LayerNorm2d(dim // 4), nn.GELU(),
            nn.ConvTranspose2d(dim // 4, dim // 8, 2, 2), nn.GELU(),
        )
        self.hyper = nn.ModuleList(MLP(dim, dim, dim // 8, 3) for _ in range(self.num_mask_tokens))
        self.iou_head = MLP(dim, iou_hidden or dim, self.num_mask_tokens, 3)

    def forward_all(self, image_emb, image_pe, sparse, dense):
        """모든 마스크 토큰의 마스크 로짓과 IoU 예측. (B, 4, 4h, 4w), (B, 4)."""
        out_tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)
        tokens = torch.cat([out_tokens.unsqueeze(0).expand(sparse.shape[0], -1, -1), sparse], dim=1)
        src = torch.repeat_interleave(image_emb, tokens.shape[0] // image_emb.shape[0], dim=0) + dense
        pos = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
        b, c, h, w = src.shape
        hs, src = self.transformer(src, pos, tokens)
        iou_out, mask_out = hs[:, 0], hs[:, 1:1 + self.num_mask_tokens]
        up = self.up(src.transpose(1, 2).reshape(b, c, h, w))
        hyper = torch.stack([self.hyper[i](mask_out[:, i]) for i in range(self.num_mask_tokens)], dim=1)
        _, c2, h2, w2 = up.shape
        masks = (hyper @ up.reshape(b, c2, h2 * w2)).reshape(b, -1, h2, w2)
        return masks, self.iou_head(iou_out)

    def forward(self, image_emb, image_pe, sparse, dense, multimask: bool):
        masks, iou = self.forward_all(image_emb, image_pe, sparse, dense)
        sl = slice(1, None) if multimask else slice(0, 1)
        return masks[:, sl], iou[:, sl]


# ---------------------------------------------------------------------------------------------
# 모호성 인식 손실
# ---------------------------------------------------------------------------------------------


def focal_loss(logits, target, gamma: float = 2.0):
    """화소 평균 focal loss(알파 가중 없음, 논문이 알파를 적지 않아 가정). logits, target: (..., H, W)."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = p * target + (1 - p) * (1 - target)
    return (ce * (1 - pt) ** gamma).flatten(-2).mean(-1)


def dice_loss(logits, target, eps: float = 1.0):
    p = torch.sigmoid(logits).flatten(-2)
    t = target.flatten(-2)
    return 1 - (2 * (p * t).sum(-1) + eps) / (p.sum(-1) + t.sum(-1) + eps)


def per_mask_loss(logits, gt, focal_weight: float = 20.0, dice_weight: float = 1.0):
    """logits (B, K, H, W), gt (B, H, W) -> (B, K). 논문 부록 A: focal : dice = 20 : 1."""
    t = gt.unsqueeze(1).expand_as(logits).float()
    return focal_weight * focal_loss(logits, t) + dice_weight * dice_loss(logits, t)


def mask_iou(logits, gt):
    """임계값 0으로 이진화한 예측과 정답의 IoU. (B, K)."""
    pred = (logits > 0).flatten(-2).float()
    t = gt.flatten(-2).unsqueeze(1).float()
    inter = (pred * t).sum(-1)
    union = pred.sum(-1) + t.sum(-1) - inter
    return inter / union.clamp_min(1.0)


def ambiguity_aware_loss(mask_logits, iou_pred, gt, min_only: bool = True):
    """마스크 K개 중 손실이 가장 작은 하나만 마스크 기울기를 받는다(min_only=False면 평균, 비교용).
    IoU 머리는 모든 마스크의 실제 IoU(기울기 없음)에 MSE로 맞춘다(가중 1.0). 논문 §A, 학습 코드는 비공개라 일부는 가정.
    반환: 배치 평균 총손실, 선택된 인덱스 (B,)."""
    L = per_mask_loss(mask_logits, gt)
    idx = L.argmin(dim=1)
    chosen = L.gather(1, idx[:, None])[:, 0] if min_only else L.mean(1)
    iou_target = mask_iou(mask_logits.detach(), gt)
    iou_loss = ((iou_pred - iou_target) ** 2).mean(1)
    return (chosen + iou_loss).mean(), idx


# ---------------------------------------------------------------------------------------------
# 좌표 변환 (가장 긴 변 기준 리사이즈, 정사각 패딩)
# ---------------------------------------------------------------------------------------------


def preprocess_shape(h: int, w: int, target: int) -> Tuple[int, int]:
    s = target / max(h, w)
    return int(h * s + 0.5), int(w * s + 0.5)


def apply_coords(coords: torch.Tensor, original_hw: Tuple[int, int], target: int) -> torch.Tensor:
    """(x, y) 원본 화소 좌표를 리사이즈된 영상의 좌표로."""
    h, w = original_hw
    nh, nw = preprocess_shape(h, w, target)
    c = coords.clone().float()
    c[..., 0] = c[..., 0] * (nw / w)
    c[..., 1] = c[..., 1] * (nh / h)
    return c


def apply_boxes(boxes: torch.Tensor, original_hw, target: int) -> torch.Tensor:
    """boxes (B, 4) = x0, y0, x1, y1."""
    return apply_coords(boxes.reshape(-1, 2, 2), original_hw, target).reshape(-1, 4)


def postprocess_masks(low_res, input_hw: Tuple[int, int], original_hw: Tuple[int, int], target: int):
    """(B, K, h, w) 저해상도 로짓 -> 패딩된 target x target으로 업샘플 -> 패딩 제거 -> 원본 크기."""
    m = F.interpolate(low_res, (target, target), mode="bilinear", align_corners=False)
    m = m[..., : input_hw[0], : input_hw[1]]
    return F.interpolate(m, original_hw, mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------------------------
# 이미지 인코더 (창 어텐션 + 전역 어텐션 ViT, 상대 위치)
# ---------------------------------------------------------------------------------------------


def window_partition(x, ws):
    b, h, w, c = x.shape
    ph, pw = (ws - h % ws) % ws, (ws - w % ws) % ws
    if ph or pw:
        x = F.pad(x, (0, 0, 0, pw, 0, ph))
    hp, wp = h + ph, w + pw
    x = x.view(b, hp // ws, ws, wp // ws, ws, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, ws, ws, c)
    return x, (hp, wp)


def window_unpartition(x, ws, pad_hw, hw):
    hp, wp = pad_hw
    b = x.shape[0] // (hp * wp // ws // ws)
    x = x.view(b, hp // ws, wp // ws, ws, ws, -1).permute(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, -1)
    return x[:, : hw[0], : hw[1]].contiguous()


class RelPosAttention(nn.Module):
    """분해된 상대 위치 편향(행, 열)을 쓰는 어텐션. 입력 (B, H, W, C), 격자 크기 input_hw에 맞춘 표를 쓴다."""

    def __init__(self, dim, heads, input_hw):
        super().__init__()
        self.heads = heads
        self.hd = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.rel_h = nn.Parameter(torch.zeros(2 * input_hw[0] - 1, self.hd))
        self.rel_w = nn.Parameter(torch.zeros(2 * input_hw[1] - 1, self.hd))
        nn.init.trunc_normal_(self.rel_h, std=0.02)
        nn.init.trunc_normal_(self.rel_w, std=0.02)

    @staticmethod
    def _rel(q_size, k_size, table):
        qc = torch.arange(q_size)[:, None]
        kc = torch.arange(k_size)[None, :]
        return table[(qc - kc + (k_size - 1)).long()]

    def forward(self, x):
        b, h, w, c = x.shape
        qkv = self.qkv(x).reshape(b, h * w, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4).reshape(3, b * self.heads, h * w, self.hd)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.hd ** -0.5) @ k.transpose(-2, -1)
        rq = q.reshape(b * self.heads, h, w, self.hd)
        rh, rw = self._rel(h, h, self.rel_h), self._rel(w, w, self.rel_w)
        eh = torch.einsum("bhwc,hkc->bhwk", rq, rh)
        ew = torch.einsum("bhwc,wkc->bhwk", rq, rw)
        attn = (attn.view(-1, h, w, h, w) + eh[:, :, :, :, None] + ew[:, :, :, None, :]).view(-1, h * w, h * w)
        out = (torch.softmax(attn, dim=-1) @ v).view(b, self.heads, h, w, self.hd).permute(0, 2, 3, 1, 4).reshape(b, h, w, c)
        return self.proj(out)


class ViTBlock(nn.Module):
    def __init__(self, dim, heads, grid, window):
        super().__init__()
        self.window = window
        self.norm1 = nn.LayerNorm(dim)
        self.attn = RelPosAttention(dim, heads, (window, window) if window > 0 else grid)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        s = x
        x = self.norm1(x)
        if self.window > 0:
            hw = x.shape[1:3]
            x, pad_hw = window_partition(x, self.window)
        x = self.attn(x)
        if self.window > 0:
            x = window_unpartition(x, self.window, pad_hw, hw)
        x = s + x
        return x + self.mlp(self.norm2(x))


class TinyImageEncoder(nn.Module):
    """ViT-H/16과 같은 구조(창 어텐션 + 몇 개의 전역 블록 + 1x1, 3x3 합성곱 목)를 줄인 것."""

    def __init__(self, img=64, patch=16, dim=32, depth=4, heads=4, window=2, global_idx=(1, 3), out_dim=16):
        super().__init__()
        self.cfg = dict(img=img, patch=patch, dim=dim, depth=depth, heads=heads, window=window, global_idx=tuple(global_idx), out_dim=out_dim)
        g = img // patch
        self.grid = (g, g)
        self.patch_embed = nn.Conv2d(3, dim, patch, patch)
        self.pos_embed = nn.Parameter(torch.zeros(1, g, g, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(ViTBlock(dim, heads, self.grid, 0 if i in global_idx else window) for i in range(depth))
        self.neck = nn.Sequential(
            nn.Conv2d(dim, out_dim, 1, bias=False), LayerNorm2d(out_dim),
            nn.Conv2d(out_dim, out_dim, 3, padding=1, bias=False), LayerNorm2d(out_dim),
        )
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        x = self.patch_embed(x).permute(0, 2, 3, 1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.neck(x.permute(0, 3, 1, 2))


# ---------------------------------------------------------------------------------------------
# 예측기: 영상 임베딩 한 번, 프롬프트마다 디코더만
# ---------------------------------------------------------------------------------------------


class TinySAM(nn.Module):
    def __init__(self, img=64, patch=16, enc_dim=32, dim=32, window=2, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.img = img
        g = img // patch
        self.encoder = TinyImageEncoder(img, patch, enc_dim, 4, 4, window, (1, 3), dim)
        self.prompt_encoder = PromptEncoder(dim, (g, g), (img, img))
        self.decoder = MaskDecoder(dim, depth=2, heads=4)
        self.embedding = None
        self.orig_hw = None
        self.input_hw = None

    def preprocess(self, image: torch.Tensor):
        """(3, H, W) 원본 -> 가장 긴 변이 img가 되게 리사이즈, 정사각 패딩 -> (1, 3, img, img)."""
        _, h, w = image.shape
        nh, nw = preprocess_shape(h, w, self.img)
        x = F.interpolate(image[None], (nh, nw), mode="bilinear", align_corners=False)
        return F.pad(x, (0, self.img - nw, 0, self.img - nh)), (nh, nw)

    @torch.no_grad()
    def set_image(self, image: torch.Tensor):
        x, self.input_hw = self.preprocess(image)
        self.orig_hw = tuple(image.shape[1:])
        self.embedding = self.encoder(x)

    def decode(self, emb, points=None, boxes=None, masks=None, multimask=True):
        sparse, dense = self.prompt_encoder(points, boxes, masks)
        return self.decoder(emb, self.prompt_encoder.dense_pe(), sparse, dense, multimask)

    @torch.no_grad()
    def predict(self, point_coords=None, point_labels=None, box=None, mask_input=None, multimask=True):
        """원본 좌표 프롬프트 -> 원본 크기 마스크 로짓 (B, K, H, W), IoU 예측 (B, K). set_image 뒤에만 부른다."""
        assert self.embedding is not None, "set_image 먼저"
        pts = bxs = None
        if point_coords is not None:
            pts = (apply_coords(point_coords, self.orig_hw, self.img), point_labels)
        if box is not None:
            bxs = apply_boxes(box, self.orig_hw, self.img)
        low, iou = self.decode(self.embedding, pts, bxs, mask_input, multimask)
        return postprocess_masks(low, self.input_hw, self.orig_hw, self.img), iou


# ---------------------------------------------------------------------------------------------
# 닫힌 식: 디코더·인코더의 MAC과 파라미터 수
# ---------------------------------------------------------------------------------------------


def attn_macs(nq, nk, dim, down=1, project_q=True, project_kv=True, project_out=True, nq_proj=None, nk_proj=None):
    """어텐션 한 층의 MAC. 헤드 수는 영향이 없다. nq, nk: 어텐션 행렬의 질의·키 개수,
    nq_proj, nk_proj: 사영이 적용되는 토큰 수(기본은 nq, nk)."""
    inner = dim // down
    nq_proj = nq if nq_proj is None else nq_proj
    nk_proj = nk if nk_proj is None else nk_proj
    m = 0
    m += nq_proj * dim * inner if project_q else 0
    m += 2 * nk_proj * dim * inner if project_kv else 0
    m += nq_proj * inner * dim if project_out else 0
    return m + 2 * nq * nk * inner  # QK^T, AV


def decoder_macs(dim: int, s: int, t: int, depth: int = 2, mlp_dim: Optional[int] = None, down: int = 2,
                 iou_hidden: Optional[int] = None, num_mask_tokens: int = 4) -> dict:
    """프롬프트 하나(배치 1)를 디코딩하는 MAC. s = 영상 임베딩 칸 수(h*w), t = 토큰 수(출력 5 + 프롬프트).
    프롬프트 인코더와 마스크 프롬프트 합성곱은 제외한다."""
    mlp_dim = mlp_dim or 8 * dim
    iou_hidden = iou_hidden or dim
    self_a = attn_macs(t, t, dim)
    t2i = attn_macs(t, s, dim, down)
    i2t = attn_macs(s, t, dim, down)
    mlp = 2 * t * dim * mlp_dim
    per_layer = self_a + t2i + mlp + i2t
    final = attn_macs(t, s, dim, down)
    up1 = s * dim * dim  # 전치 합성곱 2x2 stride 2: 입력 칸마다 dim * dim/4 * 4
    up2 = 4 * s * (dim // 4) * (dim // 8) * 4
    hyper = num_mask_tokens * (2 * dim * dim + dim * (dim // 8))
    dot = num_mask_tokens * (dim // 8) * (16 * s)
    iou = dim * iou_hidden + iou_hidden * iou_hidden + iou_hidden * num_mask_tokens
    parts = dict(layers=depth * per_layer, final_attn=final, upscale=up1 + up2, hypernet=hyper, mask_dot=dot, iou_head=iou)
    parts["total"] = sum(parts.values())
    return parts


def vit_encoder_macs(img: int, patch: int, dim: int, depth: int, window: int, global_idx, out_dim: int, in_ch: int = 3) -> dict:
    """창+전역 ViT(상대 위치) 인코더의 MAC. 창 블록은 격자를 창 배수로 패딩한 토큰 수에서 qkv·proj를 계산한다(공식 코드)."""
    g = img // patch
    n = g * g
    pad = -(-g // window) * window if window > 0 else g
    npad = pad * pad
    patch_embed = n * in_ch * patch * patch * dim
    glob = loc = relpos = 0
    for i in range(depth):
        is_g = i in global_idx
        tok = n if is_g else npad  # 어텐션 블록 안에서 사영이 적용되는 토큰 수
        lin = tok * dim * 3 * dim + tok * dim * dim
        if is_g:
            att = 2 * n * n * dim
            rel = dim * n * g * 2  # einsum 두 번: 토큰 수 x 키 길이 x head_dim x heads
        else:
            nwin = npad // (window * window)
            att = nwin * 2 * (window * window) ** 2 * dim
            rel = dim * npad * window * 2
        mlp = 2 * n * dim * 4 * dim
        if is_g:
            glob += lin + att + mlp
        else:
            loc += lin + att + mlp
        relpos += rel
    neck = n * dim * out_dim + n * out_dim * out_dim * 9
    parts = dict(patch_embed=patch_embed, global_blocks=glob, window_blocks=loc, rel_pos=relpos, neck=neck)
    parts["total"] = sum(parts.values())
    return parts


def vit_encoder_params(img, patch, dim, depth, heads, window, global_idx, out_dim, in_ch=3) -> int:
    g = img // patch
    hd = dim // heads
    p = in_ch * patch * patch * dim + dim + g * g * dim  # patch embed, 절대 위치 임베딩
    for i in range(depth):
        k = g if i in global_idx else window
        p += 2 * dim * 2  # norm1, norm2
        p += dim * 3 * dim + 3 * dim + dim * dim + dim  # qkv, proj
        p += 2 * (2 * k - 1) * hd  # rel_pos_h, rel_pos_w
        p += dim * 4 * dim + 4 * dim + 4 * dim * dim + dim  # mlp
    p += dim * out_dim + 2 * out_dim + out_dim * out_dim * 9 + 2 * out_dim  # neck
    return p


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
