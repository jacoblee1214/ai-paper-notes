"""I-JEPA (Assran 외, arXiv:2301.08243) 최소 구현. 학습하지 않는다.

담는 것
  - 멀티블록 마스킹(문맥 블록 1개, 타깃 블록 4개, 문맥에서 타깃 겹침 제거). 공식 코드(src/masks/multiblock.py)의
    논리를 정적으로 읽고 같은 순서로 다시 짠 것이다(실행하지 않음). 논문과 다른 코드의 동작은 플래그로 켜고 끈다.
    출처: github.com/facebookresearch/ijepa (CC BY-NC 4.0). 코드 자체는 옮기지 않았고 동작 논리만 비상업 분석 목적으로 다시 썼다.
  - 문맥 인코더(보이는 패치만 처리), 타깃 인코더(전체 이미지, 기울기 차단, 출력에 층 정규화 뒤 타깃 블록만 취함),
    좁은 예측기(마스크 토큰 + 위치 임베딩), 잠재 공간 손실(논문 L2, 공식 코드 smooth-L1), EMA 갱신 식.
  - 작은 ViT(차원 64, 깊이 2, 패치 8, 14x14 격자)와 무작위 텐서 이미지만 쓴다. 데이터셋, 사전학습 가중치 없음.
  - FLOPs와 파라미터 수의 닫힌 식(원문 ViT-H/14 설정 계산용).

float64, CPU. 갱신은 EMA 식과 수동 SGD 한 스텝뿐이다.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DTYPE = torch.float64


# =====================================================================================
# 1. 멀티블록 마스킹 (논문 §3 Context/Targets, 부록 A.1 Masking; 코드 src/masks/multiblock.py)
# =====================================================================================
class MaskCfg:
    """기본값은 공식 설정 in1k_vith14_ep300.yaml 의 mask 절(ViT-H/14, 224 입력, 16x16 격자)."""

    def __init__(self, grid=(16, 16), pred_scale=(0.15, 0.2), enc_scale=(0.85, 1.0), aspect=(0.75, 1.5),
                 npred=4, min_keep=10, allow_overlap=False,
                 couple_scale_aspect=True, inclusive_positions=False):
        self.height, self.width = grid
        self.pred_scale, self.enc_scale, self.aspect = pred_scale, enc_scale, aspect
        self.npred, self.min_keep, self.allow_overlap = npred, min_keep, allow_overlap
        # 코드는 scale 과 aspect ratio 를 같은 난수 하나로 뽑는다(True). 논문 서술은 따로 뽑는 것처럼 읽힌다(False).
        self.couple_scale_aspect = couple_scale_aspect
        # 코드의 torch.randint(0, H - h) 는 상한을 포함하지 않아 마지막 행·열을 덮을 수 없다(False).
        # True 는 위치를 0..H-h 에서 뽑는 "의도에 가까운" 변형이다.
        self.inclusive_positions = inclusive_positions


def sample_block_size(gen, cfg, scale, aspect_range):
    """코드의 _sample_block_size. (h, w, u) 를 돌려준다(u = 쓴 난수, 결합 확인용)."""
    u = torch.rand(1, generator=gen).item()
    mask_scale = scale[0] + u * (scale[1] - scale[0])
    max_keep = int(cfg.height * cfg.width * mask_scale)
    u_ar = u if cfg.couple_scale_aspect else torch.rand(1, generator=gen).item()
    ar = aspect_range[0] + u_ar * (aspect_range[1] - aspect_range[0])
    h = int(round(math.sqrt(max_keep * ar)))
    w = int(round(math.sqrt(max_keep / ar)))
    while h >= cfg.height:
        h -= 1
    while w >= cfg.width:
        w -= 1
    return h, w, u


def _randint(gen, lo, hi):
    return int(torch.randint(lo, hi, (1,), generator=gen).item())


def sample_block_mask(gen, cfg, size, acceptable_regions=None):
    """코드의 _sample_block_mask. 블록 하나의 패치 번호(래스터 순서)와 그 여집합 격자를 돌려준다."""
    h, w = size
    H, W = cfg.height, cfg.width
    extra = 1 if cfg.inclusive_positions else 0
    tries, timeout = 0, 20
    while True:
        top = _randint(gen, 0, H - h + extra)
        left = _randint(gen, 0, W - w + extra)
        mask = torch.zeros((H, W), dtype=torch.int32)
        mask[top:top + h, left:left + w] = 1
        if acceptable_regions is not None:
            n = max(int(len(acceptable_regions) - tries), 0)
            for k in range(n):
                mask *= acceptable_regions[k]
        idx = torch.nonzero(mask.flatten()).squeeze(-1)
        if len(idx) > cfg.min_keep:
            break
        timeout -= 1
        if timeout == 0:
            tries += 1
            timeout = 20
    comp = torch.ones((H, W), dtype=torch.int32)
    comp[top:top + h, left:left + w] = 0
    return idx, comp


def multiblock_masks(cfg, batch_size, seed):
    """코드의 MaskCollator.__call__. 크기는 배치 전체가 공유하고(시드 하나) 위치는 이미지마다 따로 뽑는다.

    돌려주는 것: dict(enc=(B,n_enc) 텐서, pred=(npred,B,n_pred) 텐서, raw_enc, raw_pred=자르기 전 목록,
                      pred_size, enc_size)
    pred 의 첫 축이 블록 번호이고 배치 축이 그 다음이다(코드의 default_collate 뒤 [블록][배치] 순서와 같은 쓰임).
    """
    gen_size = torch.Generator().manual_seed(seed)
    p_size = sample_block_size(gen_size, cfg, cfg.pred_scale, cfg.aspect)[:2]
    e_size = sample_block_size(gen_size, cfg, cfg.enc_scale, (1.0, 1.0))[:2]
    gen_pos = torch.Generator().manual_seed(seed + 10_000)
    raw_pred, raw_enc = [], []
    for _ in range(batch_size):
        masks_p, comps = [], []
        for _ in range(cfg.npred):
            m, c = sample_block_mask(gen_pos, cfg, p_size)
            masks_p.append(m)
            comps.append(c)
        raw_pred.append(masks_p)
        acceptable = None if cfg.allow_overlap else comps
        m, _ = sample_block_mask(gen_pos, cfg, e_size, acceptable_regions=acceptable)
        raw_enc.append(m)
    keep_p = min(len(m) for ms in raw_pred for m in ms)
    keep_e = min(len(m) for m in raw_enc)
    # 코드의 cm[:min_keep]: 래스터 순서로 정렬된 번호의 앞쪽만 남기므로 뒤쪽(아래·오른쪽) 패치가 잘린다.
    pred = torch.stack([torch.stack([raw_pred[b][i][:keep_p] for b in range(batch_size)]) for i in range(cfg.npred)])
    enc = torch.stack([raw_enc[b][:keep_e] for b in range(batch_size)])
    return dict(enc=enc, pred=pred, raw_enc=raw_enc, raw_pred=raw_pred, pred_size=p_size, enc_size=e_size)


# =====================================================================================
# 2. 작은 ViT 인코더·예측기 (논문 §3 Prediction; 코드 src/models/vision_transformer.py)
# =====================================================================================
def sincos_2d(dim, grid):
    """고정 2D sin-cos 위치 임베딩(코드와 같은 종류). 반환 (grid*grid, dim)."""
    assert dim % 4 == 0
    h = w = grid

    def one_d(d, pos):
        omega = 1.0 / 10000 ** (torch.arange(d // 2, dtype=DTYPE) / (d / 2.0))
        out = pos.reshape(-1, 1).to(DTYPE) * omega.reshape(1, -1)
        return torch.cat([out.sin(), out.cos()], dim=1)

    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    return torch.cat([one_d(dim // 2, ys.flatten()), one_d(dim // 2, xs.flatten())], dim=1)


class Attention(nn.Module):
    """qkv, 어텐션, 투영. 행렬곱으로 직접 써서 FlopCounterMode 가 모두 센다."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(D // self.heads)
        o = (a.softmax(-1) @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(o)


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.fc1, self.fc2 = nn.Linear(dim, dim * mlp_ratio), nn.Linear(dim * mlp_ratio, dim)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


def apply_masks(x, masks):
    """코드의 apply_masks. x (B,N,D), masks 는 (B,n) 정수 텐서의 목록. 목록 순서대로 배치 축에 이어 붙인다."""
    out = []
    for m in masks:
        out.append(torch.gather(x, 1, m.unsqueeze(-1).expand(-1, -1, x.size(-1))))
    return torch.cat(out, dim=0)


def patchify(img, p):
    """(B,3,H,W) -> (B,N,3*p*p) 래스터 순서."""
    B, C, H, W = img.shape
    x = img.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(B, (H // p) * (W // p), C * p * p)


class Encoder(nn.Module):
    """ViT 인코더. [cls] 없음. masks 가 있으면 그 패치만 블록에 넣는다(보이는 패치만 처리)."""

    def __init__(self, img=112, patch=8, dim=64, depth=2, heads=4):
        super().__init__()
        self.patch, self.dim = patch, dim
        self.grid = img // patch
        self.patch_embed = nn.Linear(3 * patch * patch, dim)
        self.register_buffer("pos", sincos_2d(dim, self.grid))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, img, masks=None):
        x = self.patch_embed(patchify(img, self.patch)) + self.pos
        if masks is not None:
            x = apply_masks(x, masks)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class Predictor(nn.Module):
    """좁은 ViT. 문맥 토큰 + 타깃 위치의 마스크 토큰(공유 학습 벡터 + 위치 임베딩) -> 타깃 위치의 표현.

    코드와 같이 타깃 블록마다 따로 시퀀스를 만든다(블록끼리는 서로 보지 않는다).
    """

    def __init__(self, enc_dim=64, grid=14, dim=32, depth=2, heads=4):
        super().__init__()
        self.embed = nn.Linear(enc_dim, dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.register_buffer("pos", sincos_2d(dim, grid))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.proj = nn.Linear(dim, enc_dim)

    def forward(self, ctx, masks_enc, masks_pred):
        B = ctx.shape[0]
        x = self.embed(ctx)
        pos = self.pos.unsqueeze(0).expand(B, -1, -1)
        x = x + apply_masks(pos, masks_enc)
        n_ctx = x.shape[1]
        tgt_pos = apply_masks(pos, masks_pred)                       # (npred*B, n_pred, dim)
        tokens = self.mask_token.expand(tgt_pos.shape[0], tgt_pos.shape[1], -1) + tgt_pos
        x = torch.cat([x.repeat(len(masks_pred), 1, 1), tokens], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.proj(self.norm(x)[:, n_ctx:])


# =====================================================================================
# 3. 손실, 기울기 차단, EMA (논문 식 L, §3 Loss; 코드 src/train.py)
# =====================================================================================
def make_target_encoder(encoder):
    """초기에는 문맥 인코더와 같은 가중치. 코드는 requires_grad = False 로 둔다."""
    tgt = copy.deepcopy(encoder)
    for p in tgt.parameters():
        p.requires_grad = False
    return tgt


def target_representations(target_encoder, img, masks_pred, stop_grad=True, layer_norm=True):
    """전체 이미지를 타깃 인코더에 넣고 **출력**에서 타깃 블록을 취한다(입력을 가리지 않음, 부록 C 표 11).

    코드는 torch.no_grad() 안에서 F.layer_norm(h, (D,)) 를 먼저 적용한다(논문 본문에 없음).
    """
    def run():
        h = target_encoder(img)
        if layer_norm:
            h = F.layer_norm(h, (h.shape[-1],))
        return apply_masks(h, masks_pred)

    if stop_grad:
        with torch.no_grad():
            return run()
    return run()


def loss_paper_l2(pred, target):
    """논문의 식: (1/M) sum_i sum_{j in B_i} ||s_hat_j - s_j||_2^2, 이미지에 대해 평균.

    pred, target: (M*B, n, D). 이미지당 합을 M 으로 나눈 것을 배치 평균한다 = 전체 제곱합 / (M*B)
    이고 M*B 는 pred.shape[0] 이다.
    """
    return ((pred - target) ** 2).sum() / pred.shape[0]


def loss_code_smooth_l1(pred, target):
    """공식 코드의 F.smooth_l1_loss(z, h): 원소 평균, beta = 1."""
    return F.smooth_l1_loss(pred, target)


def jepa_step(context_encoder, predictor, target_encoder, img, masks, loss="smooth_l1",
              stop_grad=True, layer_norm=True):
    """순전파 + backward. 가중치 갱신은 하지 않는다. (loss 값, pred, target) 반환."""
    masks_enc = [masks["enc"]]
    masks_pred = [masks["pred"][i] for i in range(masks["pred"].shape[0])]
    h = target_representations(target_encoder, img, masks_pred, stop_grad, layer_norm)
    z = predictor(context_encoder(img, masks_enc), masks_enc, masks_pred)
    value = loss_code_smooth_l1(z, h) if loss == "smooth_l1" else loss_paper_l2(z, h)
    value.backward()
    return value, z, h


@torch.no_grad()
def ema_update(target_encoder, context_encoder, m):
    """theta_bar <- m theta_bar + (1 - m) theta (코드의 param_k.mul_(m).add_((1-m) * param_q))."""
    for pk, pq in zip(target_encoder.parameters(), context_encoder.parameters()):
        pk.mul_(m).add_((1.0 - m) * pq.detach())


def ema_momentum(i, total, start=0.996, end=1.0):
    """코드의 momentum_scheduler: 선형 증가. i = 0..total."""
    return start + i * (end - start) / total


# =====================================================================================
# 4. 닫힌 식: 파라미터 수와 FLOPs (원문 설정 계산용)
# =====================================================================================
def vit_block_params(d, mlp_ratio=4):
    """블록 하나: qkv(3d^2+3d) + proj(d^2+d) + MLP(2*r*d^2 + (r+1)d) + LayerNorm 2개(4d)."""
    return 4 * d * d + 4 * d + 2 * mlp_ratio * d * d + (mlp_ratio + 1) * d + 4 * d


def encoder_params(d, depth, patch_dim, mlp_ratio=4):
    return patch_dim * d + d + depth * vit_block_params(d, mlp_ratio) + 2 * d


def predictor_params(enc_d, d, depth, mlp_ratio=4):
    return (enc_d * d + d) + d + depth * vit_block_params(d, mlp_ratio) + 2 * d + (d * enc_d + enc_d)


def block_macs(n, d, mlp_ratio=4):
    """MAC: qkv 3nd^2 + proj nd^2 + MLP 2*r*nd^2 + QK^T, AV 각 n^2 d (MAE 폴더와 같은 식)."""
    return n * (4 + 2 * mlp_ratio) * d * d + 2 * n * n * d


def ijepa_iteration_macs(n_total, n_ctx, n_pred_tokens, n_blocks, d_enc, depth_enc,
                         d_pred, depth_pred, patch_dim, mlp_ratio=4):
    """이미지 한 장의 한 반복 MAC(순전파 1, 역전파 2로 센 학습 총량 = 순전파의 3배).

    타깃 인코더: 전체 n_total 토큰 순전파만. 문맥 인코더: n_ctx 토큰 순전파 + 역전파.
    예측기: 타깃 블록마다 (n_ctx + n_pred_tokens) 토큰 시퀀스 n_blocks 개의 순전파 + 역전파.
    패치 임베딩은 두 인코더 모두 전체 토큰에 적용한다(코드가 마스킹 전에 임베딩).
    """
    emb = n_total * patch_dim * d_enc
    tgt = emb + depth_enc * block_macs(n_total, d_enc, mlp_ratio)
    ctx = emb + depth_enc * block_macs(n_ctx, d_enc, mlp_ratio)
    n_seq = n_ctx + n_pred_tokens
    pred = n_blocks * (n_seq * d_enc * d_pred + depth_pred * block_macs(n_seq, d_pred, mlp_ratio)
                       + n_pred_tokens * d_pred * d_enc)
    return dict(target_fwd=tgt, context_train=3 * ctx, predictor_train=3 * pred,
                total=tgt + 3 * ctx + 3 * pred)
