"""Latent Diffusion Models(arXiv:2112.10752)의 학습 없는 최소 구현.

이 파일은 논문 식(식 3의 교차 어텐션, 부록 G의 잠재 배율)과 표(표 8, 13)를 직접 옮긴 것이고 공식 코드를 복사하지 않았다.
학습, 사전학습 가중치, 데이터셋은 쓰지 않는다. 무작위 초기화한 작은 모듈의 순전파와 닫힌 식 산술만 다룬다.

구성
  A. 잠재 크기와 압축률 산술 (논문 표 8, 13)
  B. 교차 어텐션 조건화: CrossAttention, BasicTransformerBlock, SpatialTransformer (식 3, 부록 E.2.1)
  C. U-Net 조각(ResBlock, TinyUNet)과 MAC·파라미터 닫힌 식 (torch FlopCounterMode와 대조)
  D. 오토인코더 복호기의 닫힌 식 비용
  E. KL 사후분포, 벡터 양자화, 잠재 표준편차 배율(부록 G)
  F. 잡음 일정과 잠재 배율이 신호 대 잡음비에 미치는 영향(닫힌 식)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# A. 잠재 크기와 압축률 산술
# ---------------------------------------------------------------------------


def latent_shape(H: int, W: int, f: int, c: int) -> tuple[int, int, int]:
    """이미지 H×W×3에 축소율 f, 잠재 채널 c를 적용한 잠재 모양 (h, w, c). 논문 3.1절의 h = H/f."""
    if H % f or W % f:
        raise ValueError("H, W는 f의 배수여야 한다")
    return H // f, W // f, c


def element_ratio(H: int, W: int, f: int, c: int) -> float:
    """원소 수 압축률 3HW / (hwc) = 3 f^2 / c. 축소율 f만으로는 압축률이 정해지지 않는다(c가 섞임)."""
    h, w, _ = latent_shape(H, W, f, c)
    return 3 * H * W / (h * w * c)


# 논문 표 13(ImageNet 조건부 LDM-f)의 설정. (f: c, 채널, 채널 배수, 교차 어텐션 해상도(특징 지도 한 변), 논문 표의 모델 크기)
TABLE13 = {
    1: dict(c=3, mc=192, mult=(1, 1, 2, 2, 4, 4), ca_res=(32, 16, 8), size_m=396),
    2: dict(c=2, mc=192, mult=(1, 2, 2, 4, 4), ca_res=(32, 16, 8), size_m=391),
    4: dict(c=3, mc=192, mult=(1, 2, 3, 5), ca_res=(32, 16, 8), size_m=391),
    8: dict(c=4, mc=256, mult=(1, 2, 4), ca_res=(32, 16, 8), size_m=395),
    16: dict(c=8, mc=256, mult=(1, 2, 4), ca_res=(16, 8, 4), size_m=395),
    32: dict(c=32, mc=256, mult=(1, 2, 4), ca_res=(8, 4, 2), size_m=395),
}

# 논문 표 8의 KL 정규화 행: (f, c, R-FID, PSNR). 표 8 아래쪽 KL 블록을 옮긴 값.
TABLE8_KL = [(32, 64, 2.04, 22.27), (32, 16, 7.3, 20.38), (16, 16, 0.87, 24.08), (16, 8, 2.63, 21.94),
             (8, 4, 0.90, 24.19), (4, 3, 0.27, 27.53), (2, 2, 0.086, 32.47)]
# 표 8의 VQ 행(위쪽 블록, |Z|, c, R-FID, PSNR). f=4† 행(주의 없는 오토인코더)은 별도 표기.
TABLE8_VQ = [(32, 16384, 16, 31.83, 17.45), (16, 16384, 8, 5.15, 20.83), (8, 16384, 4, 1.14, 23.07),
             (8, 256, 4, 1.49, 22.35), (4, 8192, 3, 0.58, 27.43), (4, 256, 3, 0.47, 26.43),
             (2, 2048, 2, 0.16, 30.85), (2, 64, 2, 0.40, 29.13)]


def attn_levels(latent_side: int, ca_res: Sequence[int]) -> tuple[int, ...]:
    """특징 지도 한 변이 ca_res에 속하는 다운샘플 배수 ds. 공식 설정 파일의 attention_resolutions는 해상도가 아니라
    이 ds 값이다(설정 파일 주석). 표 13의 CA-resolutions는 해상도이므로 변환이 필요하다."""
    out = []
    ds = 1
    while latent_side // ds >= 1:
        if (latent_side // ds) in ca_res:
            out.append(ds)
        ds *= 2
    return tuple(out)


# ---------------------------------------------------------------------------
# B. 교차 어텐션 조건화
# ---------------------------------------------------------------------------


class CrossAttention(nn.Module):
    """식 3: Attention(Q, K, V) = softmax(Q K^T / sqrt(d)) V, Q = W_Q phi(z_t), K = W_K tau(y), V = W_V tau(y).
    context가 None이면 자기 어텐션이 된다(무조건 모델 경로). 여러 헤드로 나누어 헤드당 sqrt(d_head)로 나눈다."""

    def __init__(self, query_dim: int, context_dim: Optional[int] = None, heads: int = 4, dim_head: int = 8):
        super().__init__()
        inner = heads * dim_head
        ctx = query_dim if context_dim is None else context_dim
        self.heads, self.dim_head = heads, dim_head
        self.to_q = nn.Linear(query_dim, inner, bias=False)
        self.to_k = nn.Linear(ctx, inner, bias=False)
        self.to_v = nn.Linear(ctx, inner, bias=False)
        self.to_out = nn.Linear(inner, query_dim)

    def forward(self, x, context=None, mask=None, return_attn: bool = False):
        b, n, _ = x.shape
        ctx = x if context is None else context
        m = ctx.shape[1]
        q = self.to_q(x).view(b, n, self.heads, self.dim_head)
        k = self.to_k(ctx).view(b, m, self.heads, self.dim_head)
        v = self.to_v(ctx).view(b, m, self.heads, self.dim_head)
        sim = torch.einsum("bnhd,bmhd->bhnm", q, k) / math.sqrt(self.dim_head)
        if mask is not None:  # mask: (b, m) 불리언, True인 토큰만 남긴다
            sim = sim.masked_fill(~mask[:, None, None, :], float("-inf"))
        attn = sim.softmax(dim=-1)
        out = torch.einsum("bhnm,bmhd->bnhd", attn, v).reshape(b, n, self.heads * self.dim_head)
        out = self.to_out(out)
        return (out, attn) if return_attn else out


class GEGLUFeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        inner = dim * mult
        self.proj = nn.Linear(dim, inner * 2)
        self.out = nn.Linear(inner, dim)

    def forward(self, x):
        a, gate = self.proj(x).chunk(2, dim=-1)
        return self.out(a * F.gelu(gate))


class BasicTransformerBlock(nn.Module):
    """부록 E.2.1, 표 16: 자기 어텐션, 교차 어텐션, 위치별 MLP를 잔차로 잇는다(층 정규화 선행)."""

    def __init__(self, dim, heads, dim_head, context_dim=None):
        super().__init__()
        self.attn1 = CrossAttention(dim, None, heads, dim_head)
        self.attn2 = CrossAttention(dim, context_dim, heads, dim_head)
        self.ff = GEGLUFeedForward(dim)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, x, context=None, mask=None):
        x = x + self.attn1(self.norm1(x))
        x = x + self.attn2(self.norm2(x), context=context, mask=mask)
        x = x + self.ff(self.norm3(x))
        return x


class SpatialTransformer(nn.Module):
    """U-Net의 자기 어텐션 자리를 대신하는 얕은 트랜스포머. 1x1 입력 사영, 블록 depth개, 0으로 초기화한 1x1 출력 사영."""

    def __init__(self, ch, heads, dim_head, depth=1, context_dim=None, groups=2, zero_out=True):
        super().__init__()
        inner = heads * dim_head
        self.norm = nn.GroupNorm(groups, ch)
        self.proj_in = nn.Conv2d(ch, inner, 1)
        self.blocks = nn.ModuleList([BasicTransformerBlock(inner, heads, dim_head, context_dim) for _ in range(depth)])
        self.proj_out = nn.Conv2d(inner, ch, 1)
        if zero_out:
            nn.init.zeros_(self.proj_out.weight)
            nn.init.zeros_(self.proj_out.bias)

    def forward(self, x, context=None, mask=None):
        b, c, h, w = x.shape
        y = self.proj_in(self.norm(x)).flatten(2).transpose(1, 2)  # (b, hw, inner)
        for blk in self.blocks:
            y = blk(y, context, mask)
        y = y.transpose(1, 2).reshape(b, -1, h, w)
        return self.proj_out(y) + x


# ---------------------------------------------------------------------------
# C. U-Net 조각과 닫힌 식 비용
# ---------------------------------------------------------------------------


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=t.dtype) / half)
    args = t[:, None].to(t.dtype) * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb, groups):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(groups, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.e = nn.Linear(emb, cout)
        self.n2, self.c2 = nn.GroupNorm(groups, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.e(F.silu(emb))[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return self.skip(x) + h


@dataclass
class UNetSpec:
    """공식 UNetModel의 구조 매개변수 중 비용을 정하는 것들. 헤드 수는 inner = 채널이라 비용에 들어가지 않는다."""
    in_ch: int
    out_ch: int
    mc: int
    mult: tuple
    nres: int
    attn_ds: tuple
    ctx_dim: Optional[int]
    ctx_len: int = 1
    depth: int = 1
    dim_head: int = 0  # 0이면 헤드 1개(inner = 채널). 토치 모듈을 만들 때만 쓴다.
    groups: int = 32


class TinyUNet(nn.Module):
    """UNetSpec대로 만든 토치 U-Net(입력 블록, 중간, 출력 블록에 건너뛰기 연결). 비용 닫힌 식 검증용이다."""

    def __init__(self, s: UNetSpec, zero_st_out: bool = False):
        super().__init__()
        self.s = s
        emb = 4 * s.mc
        g = s.groups
        self.temb = nn.Sequential(nn.Linear(s.mc, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.inp = nn.ModuleList([nn.Conv2d(s.in_ch, s.mc, 3, padding=1)])
        chans, ch, ds = [s.mc], s.mc, 1

        def st(c):
            dh = s.dim_head or c
            return SpatialTransformer(c, c // dh, dh, s.depth, s.ctx_dim, g, zero_st_out)

        for lvl, m in enumerate(s.mult):
            for _ in range(s.nres):
                layers = [ResBlock(ch, m * s.mc, emb, g)]
                ch = m * s.mc
                if ds in s.attn_ds:
                    layers.append(st(ch))
                self.inp.append(nn.ModuleList(layers))
                chans.append(ch)
            if lvl != len(s.mult) - 1:
                self.inp.append(nn.ModuleList([nn.Conv2d(ch, ch, 3, stride=2, padding=1)]))
                chans.append(ch)
                ds *= 2
        self.mid = nn.ModuleList([ResBlock(ch, ch, emb, g), st(ch), ResBlock(ch, ch, emb, g)])
        self.out_blocks = nn.ModuleList()
        for lvl, m in list(enumerate(s.mult))[::-1]:
            for i in range(s.nres + 1):
                ich = chans.pop()
                layers = [ResBlock(ch + ich, m * s.mc, emb, g)]
                ch = m * s.mc
                if ds in s.attn_ds:
                    layers.append(st(ch))
                if lvl and i == s.nres:
                    layers.append(nn.Conv2d(ch, ch, 3, padding=1))  # 최근접 2배 확대 뒤 합성곱
                    ds //= 2
                self.out_blocks.append(nn.ModuleList(layers))
        self.out_norm, self.out_conv = nn.GroupNorm(g, ch), nn.Conv2d(s.mc, s.out_ch, 3, padding=1)

    @staticmethod
    def _apply(layers, h, emb, ctx):
        for L in layers:
            if isinstance(L, ResBlock):
                h = L(h, emb)
            elif isinstance(L, SpatialTransformer):
                h = L(h, ctx)
            elif isinstance(L, nn.Conv2d) and L.stride == (2, 2):
                h = L(h)
            else:  # 확대 합성곱
                h = L(F.interpolate(h, scale_factor=2.0, mode="nearest"))
        return h

    def forward(self, x, t, context=None):
        emb = self.temb(timestep_embedding(t, self.s.mc))
        h = self.inp[0](x)
        hs = [h]
        for layers in self.inp[1:]:
            h = self._apply(layers, h, emb, context)
            hs.append(h)
        h = self._apply(self.mid, h, emb, context)
        for layers in self.out_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = self._apply(layers, h, emb, context)
        return self.out_conv(F.silu(self.out_norm(h)))


def _conv(cin, cout, k, npix):
    """(MAC, 파라미터). npix는 출력 화소 수."""
    return k * k * cin * cout * npix, k * k * cin * cout + cout


def _gn(c):
    return 0, 2 * c


def _res(cin, cout, emb, npix):
    m1, p1 = _conv(cin, cout, 3, npix)
    m2, p2 = _conv(cout, cout, 3, npix)
    me, pe = emb * cout, (emb * cout + cout if emb else 0)  # 시간 임베딩 선형(표본당 1회, 복호기는 없음)
    ms, ps = (0, 0) if cin == cout else _conv(cin, cout, 1, npix)
    return m1 + m2 + me + ms, p1 + p2 + pe + ps + _gn(cin)[1] + _gn(cout)[1]


def _st(ch, ctx_dim, ctx_len, depth, n, inner=None):
    """SpatialTransformer 한 개(n은 토큰 수). inner는 기본적으로 채널과 같다."""
    inner = ch if inner is None else inner
    ctx = inner if ctx_dim is None else ctx_dim
    m_ctx = n if ctx_dim is None else ctx_len
    mac = ch * inner * n  # proj_in
    par = ch * inner + inner + 2 * ch
    for _ in range(depth):
        # attn1(자기): q, k, v, 점수, 가중합, 출력
        mac += 3 * inner * inner * n + 2 * n * n * inner + inner * inner * n
        par += 3 * inner * inner + inner * inner + inner
        # attn2(교차): q는 화소 쪽, k와 v는 조건 쪽
        mac += inner * inner * n + 2 * ctx * inner * m_ctx + 2 * n * m_ctx * inner + inner * inner * n
        par += inner * inner + 2 * ctx * inner + inner * inner + inner
        # GEGLU 피드포워드(배수 4)와 층 정규화 3개
        mac += n * inner * 8 * inner + n * 4 * inner * inner
        par += inner * 8 * inner + 8 * inner + 4 * inner * inner + inner + 6 * inner
    mac += inner * ch * n  # proj_out
    par += inner * ch + ch
    return mac, par


def unet_cost(s: UNetSpec, side: int) -> dict:
    """정사각 잠재(한 변 side)에서 표본 1개의 U-Net 순전파 MAC과 파라미터(닫힌 식). 행렬곱과 합성곱만 센다."""
    emb = 4 * s.mc
    n = side * side
    mac = par = 0

    def add(mp):
        nonlocal mac, par
        mac += mp[0]
        par += mp[1]

    add((s.mc * emb + emb * emb, s.mc * emb + emb + emb * emb + emb))  # 시간 임베딩 MLP
    add(_conv(s.in_ch, s.mc, 3, n))
    chans, ch, ds = [s.mc], s.mc, 1
    st = lambda c, nn_: _st(c, s.ctx_dim, s.ctx_len, s.depth, nn_)  # noqa: E731
    for lvl, m in enumerate(s.mult):
        for _ in range(s.nres):
            add(_res(ch, m * s.mc, emb, n))
            ch = m * s.mc
            if ds in s.attn_ds:
                add(st(ch, n))
            chans.append(ch)
        if lvl != len(s.mult) - 1:
            n //= 4
            add(_conv(ch, ch, 3, n))
            chans.append(ch)
            ds *= 2
    add(_res(ch, ch, emb, n)); add(st(ch, n)); add(_res(ch, ch, emb, n))  # 중간 블록은 ds와 무관하게 어텐션을 쓴다
    for lvl, m in list(enumerate(s.mult))[::-1]:
        for i in range(s.nres + 1):
            ich = chans.pop()
            add(_res(ch + ich, m * s.mc, emb, n))
            ch = m * s.mc
            if ds in s.attn_ds:
                add(st(ch, n))
            if lvl and i == s.nres:
                n *= 4
                add(_conv(ch, ch, 3, n))
                ds //= 2
    add((0, _gn(ch)[1]))
    add(_conv(s.mc, s.out_ch, 3, n))
    return {"macs": mac, "params": par}


# ---------------------------------------------------------------------------
# D. 오토인코더 복호기의 닫힌 식 비용
# ---------------------------------------------------------------------------


@dataclass
class DecSpec:
    ch: int
    mult: tuple
    nres: int
    z_ch: int
    out_ch: int = 3
    attn_res: tuple = ()
    groups: int = 32


class _ResNet(nn.Module):
    def __init__(self, cin, cout, g):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(g, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(g, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return self.skip(x) + h


class _Attn(nn.Module):
    """1x1 합성곱 q, k, v와 출력 사영을 쓰는 화소 자기 어텐션(헤드 1개)."""

    def __init__(self, c, g):
        super().__init__()
        self.n = nn.GroupNorm(g, c)
        self.q, self.k, self.v, self.o = (nn.Conv2d(c, c, 1) for _ in range(4))

    def forward(self, x):
        h = self.n(x)
        b, c, hh, ww = h.shape
        q = self.q(h).flatten(2).transpose(1, 2)
        k = self.k(h).flatten(2)
        v = self.v(h).flatten(2)
        w = torch.bmm(q, k) / math.sqrt(c)
        out = torch.bmm(v, w.softmax(-1).transpose(1, 2)).reshape(b, c, hh, ww)
        return x + self.o(out)


class TinyDecoder(nn.Module):
    def __init__(self, s: DecSpec, side: int):
        super().__init__()
        self.s = s
        g = s.groups
        ch = s.ch * s.mult[-1]
        self.cin = nn.Conv2d(s.z_ch, ch, 3, padding=1)
        self.mid = nn.ModuleList([_ResNet(ch, ch, g), _Attn(ch, g), _ResNet(ch, ch, g)])
        self.levels = nn.ModuleList()
        res = side
        for lvl in reversed(range(len(s.mult))):
            blocks = nn.ModuleList()
            out = s.ch * s.mult[lvl]
            for _ in range(s.nres + 1):
                blocks.append(_ResNet(ch, out, g))
                ch = out
                if res in s.attn_res:
                    blocks.append(_Attn(ch, g))
            if lvl:
                blocks.append(nn.Conv2d(ch, ch, 3, padding=1))
                res *= 2
            self.levels.append(blocks)
        self.norm, self.cout = nn.GroupNorm(g, ch), nn.Conv2d(ch, s.out_ch, 3, padding=1)

    def forward(self, z):
        h = self.cin(z)
        for m in self.mid:
            h = m(h)
        for blocks in self.levels:
            for b in blocks:
                h = b(F.interpolate(h, scale_factor=2.0, mode="nearest")) if (isinstance(b, nn.Conv2d)) else b(h)
        return self.cout(F.silu(self.norm(h)))


def decoder_cost(s: DecSpec, side: int) -> dict:
    """복호기 1회 순전파의 MAC과 파라미터(닫힌 식). side는 잠재 한 변."""
    n = side * side
    ch = s.ch * s.mult[-1]
    mac, par = _conv(s.z_ch, ch, 3, n)

    def attn(c, npx):
        return 4 * c * c * npx + 2 * npx * npx * c, 4 * (c * c + c) + 2 * c

    for m_, p_ in (_res(ch, ch, 0, n), attn(ch, n), _res(ch, ch, 0, n)):
        mac += m_; par += p_
    res = side
    for lvl in reversed(range(len(s.mult))):
        out = s.ch * s.mult[lvl]
        for _ in range(s.nres + 1):
            m_, p_ = _res(ch, out, 0, n)
            mac += m_; par += p_
            ch = out
            if res in s.attn_res:
                m_, p_ = attn(ch, n)
                mac += m_; par += p_
        if lvl:
            n *= 4
            m_, p_ = _conv(ch, ch, 3, n)
            mac += m_; par += p_
            res *= 2
    par += 2 * ch
    m_, p_ = _conv(ch, s.out_ch, 3, n)
    return {"macs": mac + m_, "params": par + p_}


# ---------------------------------------------------------------------------
# E. KL 사후분포, 벡터 양자화, 잠재 배율
# ---------------------------------------------------------------------------


class DiagGaussian:
    """오토인코더 인코더의 출력(평균, 로그분산)을 채널로 반씩 나눈 대각 가우시안 사후분포."""

    def __init__(self, moments: torch.Tensor):
        self.mean, logvar = torch.chunk(moments, 2, dim=1)
        self.logvar = logvar.clamp(-30.0, 20.0)
        self.std = torch.exp(0.5 * self.logvar)

    def sample(self, gen: Optional[torch.Generator] = None):
        eps = torch.randn(self.mean.shape, generator=gen, dtype=self.mean.dtype)
        return self.mean + self.std * eps

    def kl(self):
        """표본별 KL(N(mean, var) || N(0, 1)), C, H, W에 대한 합."""
        return 0.5 * (self.mean ** 2 + self.logvar.exp() - 1.0 - self.logvar).sum(dim=(1, 2, 3))


def std_scale_factor(z: torch.Tensor) -> torch.Tensor:
    """첫 배치의 모든 원소(배치, 채널, 공간)에 대한 스칼라 표준편차의 역수. 부록 G의 σ̂ 정의와 같다."""
    return 1.0 / z.flatten().std()


def quantize(z: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """최근접 코드로 바꾼다(채널 축이 코드 차원). z: (B, D, H, W), codebook: (K, D)."""
    zf = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])
    idx = torch.cdist(zf, codebook).argmin(dim=1)
    q = codebook[idx].reshape(z.shape[0], z.shape[2], z.shape[3], z.shape[1]).permute(0, 3, 1, 2)
    return q


def std_estimate_rel_sd(n: int) -> float:
    """독립 정규 표본 n개로 추정한 표준편차 s의 상대 표준편차 sqrt(1 - c4(n)^2)(정확한 식).
    실제 잠재는 공간 상관이 있고 꼬리가 무거워 더 크다."""
    c4 = math.sqrt(2.0 / (n - 1)) * math.exp(math.lgamma(n / 2) - math.lgamma((n - 1) / 2))
    return math.sqrt(1.0 - c4 * c4)


# ---------------------------------------------------------------------------
# F. 잡음 일정과 잠재 배율이 SNR에 미치는 영향
# ---------------------------------------------------------------------------


def linear_betas(T: int, start: float, end: float) -> np.ndarray:
    """공식 코드의 'linear' 일정: 제곱근 공간에서 선형 보간한 뒤 제곱(식의 이름과 달리 β가 선형이 아니다)."""
    return np.linspace(start ** 0.5, end ** 0.5, T, dtype=np.float64) ** 2


def alphas_cumprod(betas: np.ndarray) -> np.ndarray:
    return np.cumprod(1.0 - betas)


def snr_eff(abar: np.ndarray, s: float) -> np.ndarray:
    """z0의 표준편차가 s일 때 시각 t의 유효 SNR = s^2 abar / (1 - abar)."""
    return s * s * abar / (1.0 - abar)


def eps_mmse(abar: np.ndarray, s: float) -> np.ndarray:
    """z0 ~ N(0, s^2)일 때 최적 ε 예측기의 평균제곱오차 Var(ε | z_t) = s^2 abar / (s^2 abar + 1 - abar) (닫힌 식)."""
    return s * s * abar / (s * s * abar + 1.0 - abar)


def eps_mmse_quadrature(abar: float, s: float, n: int = 48) -> float:
    """같은 값을 (z0, ε)에 대한 2차원 가우스-에르미트 구적으로 다시 계산(표본 추출 없음)."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    z0 = s * x[:, None]
    eps = x[None, :]
    zt = math.sqrt(abar) * z0 + math.sqrt(1 - abar) * eps
    pred = math.sqrt(1 - abar) * zt / (abar * s * s + 1 - abar)
    return float((w[:, None] * w[None, :] * (eps - pred) ** 2).sum())
