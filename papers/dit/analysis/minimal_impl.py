"""DiT(arXiv:2212.09748)의 최소 구현: 학습 없이 순전파 성질과 닫힌 식 산술만 확인합니다.

- 네 가지 조건 주입 블록(adaLN-Zero, adaLN, in-context, cross-attention)을 직접 짭니다.
- 패치화, 2차원 sin-cos 위치 임베딩, 분류기 없는 유도(CFG) 결합을 구현합니다.
- 파라미터 수와 순전파 곱셈-덧셈(MAC) 수를 닫힌 식으로 계산하고, 작은 모델의 실제 모듈
  (파라미터 수 직접 세기, torch FlopCounterMode)과 정확히 맞는지 테스트에서 확인합니다.

논문이 말하는 "Gflops"는 곱셈-덧셈 한 쌍을 1로 센 값(GMACs)임을 산술로 확인합니다(03 1.3절).
optimizer와 가중치 갱신은 없고, 모든 계산은 CPU입니다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

FREQ_DIM = 256  # 시간 스텝 주파수 임베딩 차원(부록 A)

# ---------------------------------------------------------------------------
# 패치화
# ---------------------------------------------------------------------------


def num_tokens(input_size: int, patch: int) -> int:
    """T = (I / p)^2 (그림 4)."""
    assert input_size % patch == 0
    return (input_size // patch) ** 2


def patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    """(N, C, H, W) -> (N, T, p*p*C). 토큰 안의 순서는 (p, q, c)."""
    n, c, h, w = x.shape
    assert h % p == 0 and w % p == 0
    x = x.reshape(n, c, h // p, p, w // p, p)
    x = torch.einsum("nchpwq->nhwpqc", x)
    return x.reshape(n, (h // p) * (w // p), p * p * c)


def unpatchify(x: torch.Tensor, p: int, c: int) -> torch.Tensor:
    """(N, T, p*p*c) -> (N, c, H, W). 공식 코드의 unpatchify와 같은 배치."""
    n, t, _ = x.shape
    h = w = int(round(t ** 0.5))
    assert h * w == t
    x = x.reshape(n, h, w, p, p, c)
    x = torch.einsum("nhwpqc->nchpwq", x)
    return x.reshape(n, c, h * p, w * p)


# ---------------------------------------------------------------------------
# 위치·시간 임베딩
# ---------------------------------------------------------------------------


def sincos_1d(dim: int, pos: torch.Tensor) -> torch.Tensor:
    assert dim % 2 == 0
    omega = torch.arange(dim // 2, dtype=torch.float64) / (dim / 2.0)
    omega = 1.0 / 10000 ** omega
    out = pos.reshape(-1).to(torch.float64)[:, None] * omega[None]
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


def sincos_2d(dim: int, grid: int) -> torch.Tensor:
    """(grid*grid, dim). 앞 절반은 열(w) 좌표, 뒤 절반은 행(h) 좌표(공식 코드와 같은 순서)."""
    assert dim % 4 == 0
    ys, xs = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    emb_w = sincos_1d(dim // 2, xs)
    emb_h = sincos_1d(dim // 2, ys)
    return torch.cat([emb_w, emb_h], dim=1)


def timestep_embedding(t: torch.Tensor, dim: int = FREQ_DIM, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float64) / half).to(t.dtype)
    args = t[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


# ---------------------------------------------------------------------------
# 블록
# ---------------------------------------------------------------------------


class MHA(nn.Module):
    """다중 헤드 어텐션. kv_src를 주면 교차 어텐션. 곱셈은 matmul로만 해서 FLOP을 센다."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        assert d % heads == 0
        self.h = heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x, kv_src=None):
        src = x if kv_src is None else kv_src
        n, t, d = x.shape
        s = src.shape[1]
        q = self.q(x).reshape(n, t, self.h, d // self.h).transpose(1, 2)
        k, v = self.kv(src).reshape(n, s, 2, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // self.h), dim=-1)
        out = (att @ v).transpose(1, 2).reshape(n, t, d)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, d: int, ratio: float = 4.0):
        super().__init__()
        self.fc1 = nn.Linear(d, int(d * ratio))
        self.fc2 = nn.Linear(int(d * ratio), d)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AdaLNBlock(nn.Module):
    """adaLN 또는 adaLN-Zero 블록. zero=True이면 게이트 α를 회귀하고 변조 MLP를 0으로 초기화한다."""

    def __init__(self, d: int, heads: int, zero: bool = True, ratio: float = 4.0):
        super().__init__()
        self.zero = zero
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = MHA(d, heads)
        self.mlp = MLP(d, ratio)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, (6 if zero else 4) * d))
        if zero:
            nn.init.zeros_(self.mod[-1].weight)
            nn.init.zeros_(self.mod[-1].bias)

    def forward(self, x, c):
        if self.zero:
            sh1, sc1, g1, sh2, sc2, g2 = self.mod(c).chunk(6, dim=1)
            x = x + g1.unsqueeze(1) * self.attn(modulate(self.norm1(x), sh1, sc1))
            x = x + g2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), sh2, sc2))
        else:
            sh1, sc1, sh2, sc2 = self.mod(c).chunk(4, dim=1)
            x = x + self.attn(modulate(self.norm1(x), sh1, sc1))
            x = x + self.mlp(modulate(self.norm2(x), sh2, sc2))
        return x


class InContextBlock(nn.Module):
    """표준 ViT 블록. 조건은 입력 시퀀스 뒤에 붙은 토큰 두 개(t, c)로만 들어온다."""

    def __init__(self, d: int, heads: int, ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, eps=1e-6)
        self.norm2 = nn.LayerNorm(d, eps=1e-6)
        self.attn = MHA(d, heads)
        self.mlp = MLP(d, ratio)

    def forward(self, x, c=None):  # x: (N, T+2, d), c는 쓰지 않는다(이미 x 안에 있음)
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class CrossAttnBlock(nn.Module):
    """자기 어텐션 뒤에 교차 어텐션(키·값 = 길이 2의 조건 시퀀스)을 더한 블록."""

    def __init__(self, d: int, heads: int, ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, eps=1e-6)
        self.norm2 = nn.LayerNorm(d, eps=1e-6)
        self.norm3 = nn.LayerNorm(d, eps=1e-6)
        self.attn = MHA(d, heads)
        self.cross = MHA(d, heads)
        self.mlp = MLP(d, ratio)

    def forward(self, x, cond_seq):  # cond_seq: (N, 2, d)
        x = x + self.attn(self.norm1(x))
        x = x + self.cross(self.norm2(x), kv_src=cond_seq)
        x = x + self.mlp(self.norm3(x))
        return x


# ---------------------------------------------------------------------------
# 전체 모델
# ---------------------------------------------------------------------------


@dataclass
class Cfg:
    input_size: int = 16
    patch: int = 2
    in_ch: int = 4
    d: int = 64
    depth: int = 4
    heads: int = 4
    ratio: float = 4.0
    num_classes: int = 10
    learn_sigma: bool = True
    block: str = "adaln_zero"  # adaln_zero | adaln | in_context | cross_attn
    zero_final_adaln: bool = False  # True이면 공식 코드처럼 최종 층의 변조 MLP도 0으로 초기화
    zero_final_linear: bool = True  # 논문 4절: 최종 선형 층 0 초기화


class FinalLayer(nn.Module):
    def __init__(self, d, p, out_ch, adaptive=True):
        super().__init__()
        self.adaptive = adaptive
        self.norm = nn.LayerNorm(d, elementwise_affine=adaptive is False, eps=1e-6)
        self.linear = nn.Linear(d, p * p * out_ch)
        if adaptive:
            self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))

    def forward(self, x, c):
        if self.adaptive:
            shift, scale = self.mod(c).chunk(2, dim=1)
            x = modulate(self.norm(x), shift, scale)
        else:
            x = self.norm(x)
        return self.linear(x)


class DiT(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        d, p, C = cfg.d, cfg.patch, cfg.in_ch
        self.out_ch = 2 * C if cfg.learn_sigma else C
        self.x_embed = nn.Linear(p * p * C, d)  # 합성곱 대신 같은 선형 사상
        self.t_embed = nn.Sequential(nn.Linear(FREQ_DIM, d), nn.SiLU(), nn.Linear(d, d))
        self.y_embed = nn.Embedding(cfg.num_classes + 1, d)  # 마지막 행은 CFG용 널 임베딩
        T = num_tokens(cfg.input_size, p)
        self.register_buffer("pos", sincos_2d(d, int(T ** 0.5)).float().unsqueeze(0))
        if cfg.block in ("adaln_zero", "adaln"):
            self.blocks = nn.ModuleList(
                [AdaLNBlock(d, cfg.heads, zero=cfg.block == "adaln_zero", ratio=cfg.ratio) for _ in range(cfg.depth)]
            )
        elif cfg.block == "in_context":
            self.blocks = nn.ModuleList([InContextBlock(d, cfg.heads, cfg.ratio) for _ in range(cfg.depth)])
        elif cfg.block == "cross_attn":
            self.blocks = nn.ModuleList([CrossAttnBlock(d, cfg.heads, cfg.ratio) for _ in range(cfg.depth)])
        else:
            raise ValueError(cfg.block)
        self.final = FinalLayer(d, p, self.out_ch, adaptive=cfg.block in ("adaln_zero", "adaln"))
        if cfg.zero_final_linear:
            nn.init.zeros_(self.final.linear.weight)
            nn.init.zeros_(self.final.linear.bias)
        if cfg.zero_final_adaln and self.final.adaptive:
            nn.init.zeros_(self.final.mod[-1].weight)
            nn.init.zeros_(self.final.mod[-1].bias)

    def embed_cond(self, t, y):
        return self.t_embed(timestep_embedding(t, FREQ_DIM)), self.y_embed(y)

    def forward(self, x, t, y):
        p, C = self.cfg.patch, self.cfg.in_ch
        h = self.x_embed(patchify(x, p)) + self.pos
        te, ye = self.embed_cond(t, y)
        c = te + ye
        T = h.shape[1]
        if self.cfg.block == "in_context":
            h = torch.cat([h, te.unsqueeze(1), ye.unsqueeze(1)], dim=1)
            for b in self.blocks:
                h = b(h)
            h = h[:, :T]  # 마지막 블록 뒤 조건 토큰 제거
        elif self.cfg.block == "cross_attn":
            seq = torch.stack([te, ye], dim=1)
            for b in self.blocks:
                h = b(h, seq)
        else:
            for b in self.blocks:
                h = b(h, c)
        return unpatchify(self.final(h, c), p, self.out_ch)


def cfg_combine(model_out: torch.Tensor, scale: float, guided_channels: int = 3) -> torch.Tensor:
    """공식 forward_with_cfg와 같은 결합. 앞 절반 배치가 조건부, 뒤 절반이 무조건부.

    eps_hat = eps_uncond + s (eps_cond - eps_uncond). 앞 `guided_channels`개 채널에만 적용하고
    나머지(공분산 채널 등)는 그대로 둔다. 두 절반에 같은 결과를 돌려준다.
    """
    eps, rest = model_out[:, :guided_channels], model_out[:, guided_channels:]
    cond, uncond = torch.chunk(eps, 2, dim=0)
    half = uncond + scale * (cond - uncond)
    return torch.cat([torch.cat([half, half], 0), rest], dim=1)


# ---------------------------------------------------------------------------
# 닫힌 식 산술: 파라미터 수와 순전파 MAC
# ---------------------------------------------------------------------------

CONFIGS = {  # 표 1: (깊이 N, 은닉 d, 헤드)
    "S": (12, 384, 6),
    "B": (12, 768, 12),
    "L": (24, 1024, 16),
    "XL": (28, 1152, 16),
}


def params_closed(d, depth, p, C=4, num_classes=1000, block="adaln_zero", learn_sigma=True,
                  ratio=4.0, input_size=32, count_pos=False):
    """파라미터 수(편향 포함). VAE는 제외(표 4 각주)."""
    hid = int(d * ratio)
    oc = 2 * C if learn_sigma else C
    mha = 4 * d * d + 4 * d
    mlp = d * hid + hid + hid * d + d
    if block == "adaln_zero":
        blk = mha + mlp + 6 * d * d + 6 * d
    elif block == "adaln":
        blk = mha + mlp + 4 * d * d + 4 * d
    elif block == "in_context":
        blk = mha + mlp + 2 * (2 * d)  # LayerNorm 두 개(가중치, 편향)
    elif block == "cross_attn":
        blk = mha + mha + mlp + 3 * (2 * d)
    else:
        raise ValueError(block)
    total = depth * blk
    total += p * p * C * d + d  # 패치 임베딩
    total += FREQ_DIM * d + d + d * d + d  # 시간 임베더
    total += (num_classes + 1) * d  # 라벨 임베더(널 토큰 포함)
    total += d * p * p * oc + p * p * oc  # 최종 선형
    if block in ("adaln_zero", "adaln"):
        total += 2 * d * d + 2 * d  # 최종 층 변조
    else:
        total += 2 * d  # 최종 LayerNorm(아핀)
    if count_pos:
        total += num_tokens(input_size, p) * d
    return total


def macs_closed(d, depth, p, C=4, input_size=32, block="adaln_zero", learn_sigma=True, ratio=4.0,
                include_embed=True):
    """한 샘플 한 번 순전파의 곱셈-덧셈 수(행렬곱만). 논문의 'Gflops'와 비교하는 값."""
    T = num_tokens(input_size, p)
    oc = 2 * C if learn_sigma else C
    hid = int(d * ratio)
    Ta = T + 2 if block == "in_context" else T  # 블록이 처리하는 토큰 수
    per_tok = 4 * d * d + 2 * d * hid  # qkv, proj, mlp
    blk = Ta * per_tok + 2 * Ta * Ta * d  # 자기 어텐션의 QK^T와 AV
    if block == "adaln_zero":
        blk += 6 * d * d  # 변조 MLP는 샘플당 한 번
    elif block == "adaln":
        blk += 4 * d * d
    elif block == "cross_attn":
        blk += T * 2 * d * d  # 교차 어텐션의 q와 출력 사영(토큰마다)
        blk += 2 * 2 * d * d  # 길이 2 조건 시퀀스의 k, v
        blk += 2 * T * 2 * d  # QK^T, AV (조건 길이 2)
    total = depth * blk
    if include_embed:
        total += T * p * p * C * d  # 패치 임베딩
        total += T * d * p * p * oc  # 최종 선형
        total += FREQ_DIM * d + d * d  # 시간 임베더
        if block in ("adaln_zero", "adaln"):
            total += 2 * d * d  # 최종 변조
    return total


def named_cfg(size: str, p: int):
    depth, d, heads = CONFIGS[size]
    return depth, d, heads


def gmacs(size, p, input_size=32, block="adaln_zero"):
    depth, d, _ = CONFIGS[size]
    return macs_closed(d, depth, p, input_size=input_size, block=block) / 1e9


def params_m(size, p, block="adaln_zero", count_pos=False, input_size=32):
    depth, d, _ = CONFIGS[size]
    return params_closed(d, depth, p, block=block, count_pos=count_pos, input_size=input_size) / 1e6


# 논문 표 4(부록): 256x256, 400K 스텝, adaLN-Zero의 (Gflops, 파라미터 M, FID-50K)
TABLE4 = {
    "S/8": (0.36, 33, 153.60), "S/4": (1.41, 33, 100.41), "S/2": (6.06, 33, 68.40),
    "B/8": (1.42, 131, 122.74), "B/4": (5.56, 130, 68.38), "B/2": (23.01, 130, 43.47),
    "L/8": (5.01, 459, 118.87), "L/4": (19.70, 458, 45.64), "L/2": (80.71, 458, 23.33),
    "XL/8": (7.39, 676, 106.41), "XL/4": (29.05, 675, 43.01), "XL/2": (118.64, 675, 19.47),
}
