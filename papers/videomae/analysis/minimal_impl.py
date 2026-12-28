"""VideoMAE(arXiv:2203.12602)의 최소 구현.

학습하지 않는다. 무작위 초기화한 작은 모듈로 순전파 성질만 확인한다.
  - 튜브 마스킹: 한 영상의 공간 마스크 하나를 모든 시간 칸에 복제한다(3.3절). 공식 코드처럼 칸마다 정확히
    int(ratio * S)개를 가리는 판과, 논문 식 그대로 칸마다 Bernoulli(ratio)로 가리는 판을 둘 다 둔다.
  - 비교용 마스킹: 무작위(전 토큰에서 정확히 M개), 프레임 마스킹(시간 칸 통째로).
  - 큐브 임베딩(Conv3d 2x p x p), 고정 sin-cos 위치 부호(공식 코드와 같은 1차원 표), 보이는 토큰만 처리하는 인코더,
    인코더 출력 + 마스크 토큰을 받는 디코더(마스크 위치에서만 머리를 계산), 가린 큐브에서만 계산하는 정규화 픽셀 MSE.
  - 곱셈-덧셈(MAC) 수를 닫힌 식으로 세는 함수와, 마스크가 누출시키는 정보를 세는 닫힌 식.

공식 코드(MCG-NJU/VideoMAE)를 정적으로 읽고 구조를 따르되 timm, einops 없이 직접 짠 것이다.
"""
import math
from fractions import Fraction

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- 마스킹 (True = 가림, 토큰 순서는 (t, h, w))
def n_masked_per_frame(ratio, S):
    """공식 코드 masking_generator.py: int(mask_ratio * num_patches_per_frame)."""
    return int(ratio * S)


def tube_mask(B, T, S, ratio, gen=None):
    """튜브 마스크 [B, T*S]. 영상마다 공간 순열을 따로 뽑고, 앞 k = int(ratio*S)개를 모든 시간 칸에 복제한다."""
    k = n_masked_per_frame(ratio, S)
    ids = torch.rand(B, S, generator=gen).argsort(1)
    m = torch.zeros(B, S, dtype=torch.bool)
    m.scatter_(1, ids[:, :k], True)
    return m[:, None, :].expand(B, T, S).reshape(B, T * S)


def bernoulli_tube_mask(B, T, S, ratio, gen=None):
    """논문 3.3절의 식 그대로: 공간 위치마다 Bernoulli(ratio)를 뽑아 모든 시간 칸이 같은 값을 갖는다.
    가린 수가 영상마다 달라서 x[~mask].reshape(B, -1, C) 같은 배치 처리가 불가능하다."""
    m = torch.rand(B, S, generator=gen) < ratio
    return m[:, None, :].expand(B, T, S).reshape(B, T * S)


def random_mask(B, T, S, ratio, gen=None):
    """무작위 마스킹: 영상마다 전체 T*S 토큰에서 정확히 M = int(ratio*T*S)개를 가린다."""
    N = T * S
    ids = torch.rand(B, N, generator=gen).argsort(1)
    m = torch.zeros(B, N, dtype=torch.bool)
    m.scatter_(1, ids[:, : int(ratio * N)], True)
    return m


def frame_mask(B, T, S, n_frames, gen=None):
    """프레임 마스킹: 영상마다 시간 칸 n_frames개를 통째로 가린다."""
    ids = torch.rand(B, T, generator=gen).argsort(1)
    m = torch.zeros(B, T, dtype=torch.bool)
    m.scatter_(1, ids[:, :n_frames], True)
    return m[:, :, None].expand(B, T, S).reshape(B, T * S)


def is_tube(mask, T, S):
    """모든 시간 칸의 마스크가 같은가."""
    m = mask.reshape(mask.shape[0], T, S)
    return bool((m == m[:, :1]).all())


# ---------------------------------------------------------------- 정보 누출: 가린 토큰의 같은 위치 짝이 보이는가
def same_position_visible_fraction(mask, T, S):
    """가린 토큰 가운데, 같은 공간 위치의 다른 시간 칸에 보이는 토큰이 하나라도 있는 비율(영상 전체 평균)."""
    m = mask.reshape(mask.shape[0], T, S)
    visible_elsewhere = (~m).sum(1, keepdim=True) > 0  # 위치마다, 보이는 칸이 있다(자기 자신은 가려졌으므로 자동으로 다른 칸)
    leak = (m & visible_elsewhere).sum().item()
    return leak / m.sum().item()


def adjacent_visible_fraction(mask, T, S):
    """가린 토큰 가운데, 시간으로 바로 이웃한 칸(t-1, t+1)에 같은 위치의 보이는 토큰이 하나라도 있는 비율."""
    m = mask.reshape(mask.shape[0], T, S)
    vis = ~m
    nb = torch.zeros_like(m)
    nb[:, 1:] |= vis[:, :-1]
    nb[:, :-1] |= vis[:, 1:]
    return (m & nb).sum().item() / m.sum().item()


def p_same_position_leak_random(N, M, T):
    """무작위(전체에서 정확히 M개) 마스킹에서, 가린 토큰의 같은 위치 다른 T-1칸이 모두 가려질 확률의 여집합.
    = 1 - [(M-1)...(M-T+1)] / [(N-1)...(N-T+1)]. Fraction으로 정확히 센다."""
    p = Fraction(1)
    for i in range(1, T):
        p *= Fraction(M - i, N - i)
    return 1 - p


def p_adjacent_leak_random(N, M, T):
    """무작위 마스킹에서 가린 토큰의 시간 이웃 칸(안쪽 칸은 2개, 양끝 칸은 1개)에 보이는 짝이 하나라도 있을 확률.
    시간 칸 t가 균일하게 뽑힌다고 평균한다."""
    p1 = 1 - Fraction(M - 1, N - 1)
    p2 = 1 - Fraction((M - 1) * (M - 2), (N - 1) * (N - 2))
    if T == 1:
        return Fraction(0)
    return (2 * p1 + (T - 2) * p2) / T


# ---------------------------------------------------------------- 정규화 픽셀 목표
def cube_pixels(video, tub, p):
    """영상 [B, C, T, H, W] -> [B, N, tub*p*p, C]. 토큰 순서 (t', h', w'), 큐브 안 순서 (tub, p, p)."""
    B, C, T, H, W = video.shape
    x = video.reshape(B, C, T // tub, tub, H // p, p, W // p, p)
    x = x.permute(0, 2, 4, 6, 3, 5, 7, 1)  # B t' h' w' tub p p C
    return x.reshape(B, (T // tub) * (H // p) * (W // p), tub * p * p, C)


def normalized_target(video, tub, p, normalize=True):
    """공식 engine_for_pretraining.py: 큐브마다, 채널마다 큐브 안 픽셀의 평균과 표본 표준편차(+1e-6)로 정규화하고,
    (픽셀, 채널) 순으로 펼친다. 반환 [B, N, tub*p*p*C]."""
    x = cube_pixels(video, tub, p)
    if normalize:
        x = (x - x.mean(dim=-2, keepdim=True)) / (x.var(dim=-2, unbiased=True, keepdim=True).sqrt() + 1e-6)
    B, N, P, C = x.shape
    return x.reshape(B, N, P * C)


def masked_mse(pred_masked, target_full, mask):
    """가린 큐브에서만 MSE. pred_masked [B, N_mask, D], target_full [B, N, D], mask [B, N] bool."""
    B, N, D = target_full.shape
    tgt = target_full[mask].reshape(B, -1, D)
    return F.mse_loss(pred_masked, tgt)


# ---------------------------------------------------------------- 고정 위치 부호 (공식 get_sinusoid_encoding_table)
def sinusoid_table(n_position, d_hid):
    """1차원 sin-cos 표. 차원 2j, 2j+1이 같은 각도(position / 10000^(2*(j//2)/d))를 쓰고 짝수는 sin, 홀수는 cos.
    큐브를 (t, h, w)로 펼친 순번 하나에 대한 표이지 시간·공간을 나눈 3차원 표가 아니다."""
    pos = np.arange(n_position, dtype=np.float64)[:, None]
    j = np.arange(d_hid)[None, :]
    ang = pos / np.power(10000.0, 2 * (j // 2) / d_hid)
    tab = np.empty_like(ang)
    tab[:, 0::2] = np.sin(ang[:, 0::2])
    tab[:, 1::2] = np.cos(ang[:, 1::2])
    return torch.tensor(tab, dtype=torch.float32)[None]


# ---------------------------------------------------------------- 트랜스포머 블록 (pre-LN, dropout 없음)
class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0
        self.h, self.dh = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, key_keep=None):
        """key_keep [B, L] bool: False인 위치는 키로 쓰이지 못한다(보이는 토큰만 처리하는 인코더와의 등가 비교용)."""
        B, L, D = x.shape
        q, k, v = self.qkv(x).reshape(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)  # matmul로 명시해 FLOPs 계수기가 센다
        if key_keep is not None:
            a = a.masked_fill(~key_keep[:, None, None, :], float("-inf"))
        a = a.softmax(-1)
        return self.proj((a @ v).transpose(1, 2).reshape(B, L, D))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.fc1, self.fc2 = nn.Linear(dim, mlp_ratio * dim), nn.Linear(mlp_ratio * dim, dim)

    def forward(self, x, key_keep=None):
        x = x + self.attn(self.n1(x), key_keep)
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class CubeEmbed(nn.Module):
    """2 x p x p 큐브를 Conv3d(stride = kernel)로 토큰 하나에 넣는다. 출력 [B, N, D], 순서 (t', h', w')."""

    def __init__(self, dim, tub=2, p=16, in_chans=3):
        super().__init__()
        self.proj = nn.Conv3d(in_chans, dim, kernel_size=(tub, p, p), stride=(tub, p, p))

    def forward(self, video):
        return self.proj(video).flatten(2).transpose(1, 2)


class Encoder(nn.Module):
    """공식 PretrainVisionTransformerEncoder: 모든 큐브를 임베딩하고 위치 부호를 더한 뒤 보이는 토큰만 블록에 통과."""

    def __init__(self, n_tokens, dim, depth, heads, tub=2, p=16):
        super().__init__()
        self.embed = CubeEmbed(dim, tub, p)
        self.register_buffer("pos", sinusoid_table(n_tokens, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def tokens(self, video):
        return self.embed(video) + self.pos

    def forward(self, video, mask):
        x = self.tokens(video)
        B, _, C = x.shape
        x = x[~mask].reshape(B, -1, C)  # 가린 토큰은 이 줄에서 사라진다
        for b in self.blocks:
            x = b(x)
        return self.norm(x)

    def forward_full_masked_keys(self, video, mask):
        """비교용: 모든 토큰을 블록에 넣되 가린 토큰은 키가 되지 못하게 한다. 보이는 행만 돌려준다."""
        x = self.tokens(video)
        B, _, C = x.shape
        for b in self.blocks:
            x = b(x, key_keep=~mask)
        return self.norm(x)[~mask].reshape(B, -1, C)


class Decoder(nn.Module):
    def __init__(self, dim, depth, heads, out_dim):
        super().__init__()
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, out_dim)

    def forward(self, x, n_return):
        """x [B, N, dim] = [보이는 토큰, 마스크 토큰]. 마지막 n_return개(마스크 토큰)에서만 머리를 계산한다."""
        for b in self.blocks:
            x = b(x)
        if n_return > 0:
            return self.head(self.norm(x[:, -n_return:]))
        return self.head(self.norm(x))


class VideoMAE(nn.Module):
    def __init__(self, T=8, img=32, p=8, tub=2, dim=64, depth=2, heads=4, dec_dim=32, dec_depth=2, dec_heads=2):
        super().__init__()
        self.tub, self.p = tub, p
        self.Tp, self.S = T // tub, (img // p) ** 2
        self.N = self.Tp * self.S
        self.out_dim = 3 * tub * p * p
        self.encoder = Encoder(self.N, dim, depth, heads, tub, p)
        self.enc_to_dec = nn.Linear(dim, dec_dim, bias=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.register_buffer("dec_pos", sinusoid_table(self.N, dec_dim))
        self.decoder = Decoder(dec_dim, dec_depth, dec_heads, self.out_dim)

    def forward(self, video, mask):
        """video [B, 3, T, H, W], mask [B, N] bool. 반환 예측 [B, N_mask, out_dim] (가린 큐브 것만)."""
        x_vis = self.enc_to_dec(self.encoder(video, mask))
        B, _, C = x_vis.shape
        pos = self.dec_pos.expand(B, -1, -1)
        pos_vis, pos_mask = pos[~mask].reshape(B, -1, C), pos[mask].reshape(B, -1, C)
        x = torch.cat([x_vis + pos_vis, self.mask_token + pos_mask], dim=1)
        return self.decoder(x, pos_mask.shape[1])

    def loss(self, video, mask, normalize=True):
        pred = self(video, mask)
        return masked_mse(pred, normalized_target(video, self.tub, self.p, normalize), mask)


# ---------------------------------------------------------------- 곱셈-덧셈(MAC) 닫힌 식
def block_macs(n, d, mlp_ratio=4):
    """pre-LN 블록 하나: qkv 3nd² + proj nd² + MLP 2*mlp*nd² + 어텐션 QK^T, AV 각 n²d.
    LayerNorm, softmax, GELU, 잔차 덧셈은 세지 않는다."""
    return (4 + 2 * mlp_ratio) * n * d * d + 2 * n * n * d


def encoder_macs_all_tokens(Tp, S, d, depth, tub=2, p=16, mlp_ratio=4):
    """모든 토큰을 인코더에 넣을 때(미세조정·추론, 논문 표 5-7의 GFLOPs 열이 센 것으로 보이는 값)."""
    N = Tp * S
    return N * d * (3 * tub * p * p) + depth * block_macs(N, d, mlp_ratio)


def videomae_pretrain_macs(Tp, S, d, depth, dd, ddepth, ratio, tub=2, p=16, mlp_ratio=4, visible_only=True):
    """사전학습 순전파 MAC. visible_only=False면 인코더가 마스크 토큰까지 처리하는 판(대조)."""
    N = Tp * S
    Nv = Tp * (S - n_masked_per_frame(ratio, S))
    Nm = N - Nv
    cube = 3 * tub * p * p
    n_enc = Nv if visible_only else N
    out = {
        "N": N,
        "N_visible": Nv,
        "patch_embed": N * d * cube,
        "encoder": depth * block_macs(n_enc, d, mlp_ratio),
        "enc_to_dec": n_enc * d * dd,
        "decoder": ddepth * block_macs(N, dd, mlp_ratio),
        "head": Nm * dd * cube,
    }
    out["total"] = sum(v for k, v in out.items() if k not in ("N", "N_visible"))
    return out


def count_params(d, depth, dd, ddepth, Tp, S, tub=2, p=16, mlp_ratio=4, with_decoder=False):
    """인코더(큐브 임베딩 + 블록 + 최종 LN) 파라미터 수. qkv 편향 포함, 위치 부호는 고정이라 제외."""
    blk = (3 * d * d + 3 * d) + (d * d + d) + (d * mlp_ratio * d + mlp_ratio * d) + (mlp_ratio * d * d + d) + 4 * d
    n = d * 3 * tub * p * p + d + depth * blk + 2 * d
    if with_decoder:
        dblk = (3 * dd * dd + 3 * dd) + (dd * dd + dd) + (dd * mlp_ratio * dd + mlp_ratio * dd) + (mlp_ratio * dd * dd + dd) + 4 * dd
        n += d * dd + dd + ddepth * dblk + 2 * dd + dd * 3 * tub * p * p + 3 * tub * p * p
    return n
