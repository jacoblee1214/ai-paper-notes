"""MAE(Masked Autoencoders Are Scalable Vision Learners, arXiv:2111.06377)의 최소 구현.

학습하지 않는다. 무작위 초기화한 작은 ViT로 순전파 성질만 확인한다.
  - 이미지마다 다른 순열로 패치 75%를 가리는 마스킹(argsort 셔플과 되돌리기)
  - 보이는 패치만 받는 인코더, 마스크 토큰을 다시 넣는 가벼운 디코더
  - 가린 패치에서만 계산하는 픽셀 MSE 손실(패치별 정규화 목표 포함)
  - 인코더·디코더의 곱셈-덧셈(MAC) 수와 파라미터 수를 닫힌 식으로 세는 함수

공식 코드(facebookresearch/mae)의 구조를 따르되 timm 없이 직접 짠 것이다.
"""
import math

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------- 위치 임베딩 (고정 sin-cos)
def sincos_1d(dim, pos):
    assert dim % 2 == 0
    omega = 1.0 / 10000 ** (np.arange(dim // 2, dtype=np.float64) / (dim / 2.0))
    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def sincos_2d(dim, grid_size, cls_token=True):
    """공식 util/pos_embed.py와 같은 배치: 앞 절반은 grid[0], 뒤 절반은 grid[1] (meshgrid는 w가 먼저)."""
    gh = np.arange(grid_size, dtype=np.float64)
    gw = np.arange(grid_size, dtype=np.float64)
    grid = np.stack(np.meshgrid(gw, gh), axis=0).reshape(2, 1, grid_size, grid_size)
    emb = np.concatenate([sincos_1d(dim // 2, grid[0]), sincos_1d(dim // 2, grid[1])], axis=1)
    if cls_token:
        emb = np.concatenate([np.zeros([1, dim]), emb], axis=0)
    return emb


# ---------------------------------------------------------------- 트랜스포머 블록 (pre-LN)
class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0
        self.h, self.dh = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, key_keep=None):
        """key_keep: [N, L] bool, False인 키 위치는 주의를 받지 못한다(마스크 토큰을 인코더에 넣지 않는 것과 비교용)."""
        N, L, D = x.shape
        q, k, v = self.qkv(x).reshape(N, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)  # matmul로 명시해 FLOPs 계수기가 센다
        if key_keep is not None:
            a = a.masked_fill(~key_keep[:, None, None, :], float("-inf"))
        a = a.softmax(dim=-1)
        return self.proj((a @ v).transpose(1, 2).reshape(N, L, D))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.fc1, self.fc2 = nn.Linear(dim, mlp_ratio * dim), nn.Linear(mlp_ratio * dim, dim)

    def forward(self, x, key_keep=None):
        x = x + self.attn(self.n1(x), key_keep)
        return x + self.fc2(nn.functional.gelu(self.fc1(self.n2(x))))


# ---------------------------------------------------------------- 패치 나누기, 마스킹
def patchify(imgs, p):
    """[N, C, H, W] -> [N, L, p*p*C]. 공식 코드와 같은 순서(h, w, p, q, c)."""
    N, C, H, W = imgs.shape
    assert H == W and H % p == 0
    h = w = H // p
    x = imgs.reshape(N, C, h, p, w, p)
    return torch.einsum("nchpwq->nhwpqc", x).reshape(N, h * w, p * p * C)


def unpatchify(x, p, C=3):
    N, L, _ = x.shape
    h = w = int(L ** 0.5)
    assert h * w == L
    x = x.reshape(N, h, w, p, p, C)
    return torch.einsum("nhwpqc->nchpwq", x).reshape(N, C, h * p, h * p)


def len_keep_official(L, mask_ratio):
    """공식 코드의 `int(L * (1 - mask_ratio))`. 부동소수점 때문에 한 개 모자랄 수 있다."""
    return int(L * (1 - mask_ratio))


def random_masking(x, mask_ratio, generator=None, len_keep=None):
    """이미지마다 다른 무작위 순열로 셔플하고 앞 len_keep개만 남긴다(공식 random_masking과 같은 절차).

    x: [N, L, D]. 반환: x_masked [N, len_keep, D], mask [N, L] (0 = 보임, 1 = 가림, 원래 순서),
    ids_restore [N, L] (셔플을 되돌리는 순열), ids_keep [N, len_keep].
    """
    N, L, D = x.shape
    if len_keep is None:
        len_keep = len_keep_official(L, mask_ratio)
    noise = torch.rand(N, L, generator=generator)
    ids_shuffle = torch.argsort(noise, dim=1)  # 작은 값이 남는다
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    ids_keep = ids_shuffle[:, :len_keep]
    x_masked = torch.gather(x, 1, ids_keep.unsqueeze(-1).repeat(1, 1, D))
    mask = torch.ones(N, L)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, 1, ids_restore)
    return x_masked, mask, ids_restore, ids_keep


# ---------------------------------------------------------------- MAE
class TinyMAE(nn.Module):
    def __init__(self, img_size=32, patch=4, in_chans=3, dim=64, depth=2, heads=4,
                 dec_dim=32, dec_depth=1, dec_heads=4, mlp_ratio=4, norm_pix_loss=False):
        super().__init__()
        self.p, self.C = patch, in_chans
        self.L = (img_size // patch) ** 2
        g = img_size // patch
        # 인코더
        self.patch_embed = nn.Linear(patch * patch * in_chans, dim)  # 공식은 Conv2d지만 선형 사영과 같다
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.register_buffer("pos", torch.from_numpy(sincos_2d(dim, g)).float()[None])
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        # 디코더
        self.dec_embed = nn.Linear(dim, dec_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, dec_dim) * 0.02)
        self.register_buffer("dec_pos", torch.from_numpy(sincos_2d(dec_dim, g)).float()[None])
        self.dec_blocks = nn.ModuleList([Block(dec_dim, dec_heads, mlp_ratio) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(dec_dim, eps=1e-6)
        self.dec_pred = nn.Linear(dec_dim, patch * patch * in_chans)
        self.norm_pix_loss = norm_pix_loss
        for m in self.modules():  # 공식: 선형층 xavier_uniform, 편향 0
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_encoder(self, imgs, mask_ratio, generator=None, len_keep=None):
        x = self.patch_embed(patchify(imgs, self.p)) + self.pos[:, 1:]  # 전체 패치를 임베딩한 뒤
        x, mask, ids_restore, ids_keep = random_masking(x, mask_ratio, generator, len_keep)  # 보이는 것만 남긴다
        cls = (self.cls_token + self.pos[:, :1]).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x), mask, ids_restore, ids_keep

    def forward_decoder(self, x, ids_restore):
        x = self.dec_embed(x)
        n_mask = ids_restore.shape[1] + 1 - x.shape[1]
        x_ = torch.cat([x[:, 1:], self.mask_token.repeat(x.shape[0], n_mask, 1)], dim=1)
        x_ = torch.gather(x_, 1, ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # 셔플 되돌리기
        x = torch.cat([x[:, :1], x_], dim=1) + self.dec_pos
        for blk in self.dec_blocks:
            x = blk(x)
        return self.dec_pred(self.dec_norm(x))[:, 1:]

    def target(self, imgs):
        t = patchify(imgs, self.p)
        if self.norm_pix_loss:
            t = normalize_patches(t)
        return t

    def forward_loss(self, imgs, pred, mask):
        loss = ((pred - self.target(imgs)) ** 2).mean(dim=-1)  # 패치별 평균
        return (loss * mask).sum() / mask.sum()  # 가린 패치 평균

    def forward(self, imgs, mask_ratio=0.75, generator=None, len_keep=None):
        latent, mask, ids_restore, _ = self.forward_encoder(imgs, mask_ratio, generator, len_keep)
        pred = self.forward_decoder(latent, ids_restore)
        return self.forward_loss(imgs, pred, mask), pred, mask


def normalize_patches(t, eps=1e-6):
    """공식 forward_loss의 정규화 목표: 패치 안 모든 값(채널 포함)의 평균과 **표본 분산(N-1)**, eps는 분산 쪽에 더한다."""
    mean = t.mean(dim=-1, keepdim=True)
    var = t.var(dim=-1, keepdim=True)  # unbiased=True
    return (t - mean) / (var + eps) ** 0.5


# ---------------------------------------------------------------- 연산량과 파라미터 수 (닫힌 식)
def block_macs(n, d, mlp_ratio=4):
    """길이 n 토큰, 폭 d인 블록 하나의 곱셈-덧셈(MAC) 수: qkv 3nd² + proj nd² + MLP 2r·nd² + 주의 QK^T, AV 각 n²d."""
    return n * (4 + 2 * mlp_ratio) * d * d + 2 * n * n * d


def mae_macs(L, p, d, depth, dd, ddepth, mask_ratio, in_chans=3, mlp_ratio=4, enc_all_tokens=False):
    """MAE 순전파 한 번의 MAC 수를 구성 요소별로 센다(LayerNorm, softmax, GELU 같은 원소별 연산은 뺀다).

    enc_all_tokens=True는 인코더가 마스크 토큰까지 전부 처리하는 경우(원문 표 1c의 'encoder w/ [M]')다.
    """
    n_vis = len_keep_official(L, mask_ratio)
    n_e = (L if enc_all_tokens else n_vis) + 1  # + [CLS]
    patch_embed = L * p * p * in_chans * d  # 마스킹 전에 모든 패치를 임베딩한다
    enc = depth * block_macs(n_e, d, mlp_ratio)
    dec_embed = n_e * d * dd
    dec = ddepth * block_macs(L + 1, dd, mlp_ratio)
    dec_pred = (L + 1) * dd * p * p * in_chans  # 공식은 [CLS] 위치까지 계산한 뒤 버린다
    return dict(patch_embed=patch_embed, encoder=enc, dec_embed=dec_embed, decoder=dec, dec_pred=dec_pred,
                total=patch_embed + enc + dec_embed + dec + dec_pred, n_enc_tokens=n_e)


def block_params(d, mlp_ratio=4):
    return (4 + 2 * mlp_ratio) * d * d + (9 + mlp_ratio) * d  # 가중치 + 편향 + LayerNorm 둘


def mae_params(p, d, depth, dd, ddepth, in_chans=3, mlp_ratio=4):
    """고정 위치 임베딩은 파라미터에 넣지 않는다. encoder에는 [CLS]와 마지막 LayerNorm이 들어간다."""
    pe = p * p * in_chans * d + d
    enc = pe + d + depth * block_params(d, mlp_ratio) + 2 * d
    dec = (d * dd + dd) + dd + ddepth * block_params(dd, mlp_ratio) + 2 * dd + (dd * p * p * in_chans + p * p * in_chans)
    return dict(encoder=enc, decoder=dec, total=enc + dec)


def vit_params_with_head(p, d, depth, n_classes=1000, in_chans=3, mlp_ratio=4):
    """분류용 ViT(파라미터 수를 논문 표 12와 비교): 인코더 + 선형 분류기."""
    return mae_params(p, d, depth, 1, 0, in_chans, mlp_ratio)["encoder"] + d * n_classes + n_classes
