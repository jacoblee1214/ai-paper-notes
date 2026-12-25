"""Flamingo(arXiv:2204.14198)의 세 부품을 순전파만으로 다시 짠 최소 구현. 학습·사전학습 가중치·데이터 없음.

  PerceiverResampler : 부록 A.1.1 의사코드. 가변 개수의 시각 특징 -> 고정 R개 토큰
  GatedXAttnDense    : 그림 4. y += tanh(a_x)*xattn(y, x); y += tanh(a_d)*ffw(y), a는 0으로 초기화
  image_causal_mask  : §2.3, 부록 A.1.3. 텍스트 토큰은 바로 앞 이미지의 토큰만 본다 (phi 함수)
  ToyLM, Flamingo    : 얼려 둔 작은 디코더 LM의 블록 앞에 GatedXAttnDense를 끼운다 (표 4의 "every k")

논문에 없어서 내가 정한 것(03 §0): 입력 투영 Linear, 사전 LayerNorm, 편향 없음, 위치 임베딩 방식.
float64, CPU, 무작위 초기화(고정 시드). 실행: tools/memguard.sh 1024 .venv/bin/python -m pytest flamingo/analysis -q
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DT = torch.float64


def sq_relu(x):
    """표 4의 'Sq. ReLU' 활성화."""
    return F.relu(x) ** 2


class FFW(nn.Module):
    """hidden = mult * d (표 4 캡션: 4D). 편향 없음."""

    def __init__(self, d, mult=4, act=sq_relu):
        super().__init__()
        self.w1 = nn.Linear(d, mult * d, bias=False)
        self.w2 = nn.Linear(mult * d, d, bias=False)
        self.act = act

    def forward(self, x):
        return self.w2(self.act(self.w1(x)))


class MHA(nn.Module):
    """질의 d_q, 키·값 d_kv의 다중 헤드 어텐션. mask는 bool (B, Lq, Lk), True = 볼 수 있음.

    볼 수 있는 키가 하나도 없는 행(첫 이미지 앞의 텍스트 토큰)은 NaN이 아니라 0을 낸다.
    """

    def __init__(self, d_q, d_kv, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dh = n_heads, d_model // n_heads
        self.q = nn.Linear(d_q, d_model, bias=False)
        self.k = nn.Linear(d_kv, d_model, bias=False)
        self.v = nn.Linear(d_kv, d_model, bias=False)
        self.o = nn.Linear(d_model, d_q, bias=False)

    def forward(self, q_in, kv_in, mask=None, return_attn=False):
        B, Lq, _ = q_in.shape
        Lk = kv_in.shape[1]
        q = self.q(q_in).view(B, Lq, self.h, self.dh).transpose(1, 2)
        k = self.k(kv_in).view(B, Lk, self.h, self.dh).transpose(1, 2)
        v = self.v(kv_in).view(B, Lk, self.h, self.dh).transpose(1, 2)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        if mask is not None:
            s = s.masked_fill(~mask[:, None], torch.finfo(s.dtype).min)
        a = s.softmax(-1)
        if mask is not None:
            a = a * mask.any(-1)[:, None, :, None].to(a.dtype)  # 볼 키가 없는 행은 0
        out = (a @ v).transpose(1, 2).reshape(B, Lq, self.h * self.dh)
        out = self.o(out)
        return (out, a) if return_attn else out


# ---------------------------------------------------------------- Perceiver Resampler (부록 A.1.1)
class PerceiverResampler(nn.Module):
    """x_f: (B, T, S, d_vis) 시공간 특징 -> (B, R, d). R은 학습되는 잠재 질의 수.

    논문 의사코드: x_f += time_emb; x_f = flatten; 층마다 x += attn(q=x, kv=concat([x_f, x])); x += ffw(x).
    공간 위치 임베딩은 쓰지 않는다(A.1.1: 개선이 없었다). kv에 잠재를 이어 붙이는 것이 DETR·Perceiver와 다르다.
    patch_mask (B, T, S) bool로 패딩 패치를 가린다.
    """

    def __init__(self, d_vis, d, n_latents, n_layers, n_heads, max_frames=8, ffw_mult=4,
                 kv_include_latents=True):
        super().__init__()
        self.R, self.kv_include_latents = n_latents, kv_include_latents
        self.latents = nn.Parameter(torch.randn(n_latents, d) * 0.5)
        self.time_emb = nn.Parameter(torch.randn(max_frames, 1, d_vis) * 0.5)  # [T,1,d]
        self.proj_in = nn.Linear(d_vis, d, bias=False)  # [가정] 논문 의사코드는 d_vis = d
        self.norm_media = nn.LayerNorm(d)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(nn.ModuleDict(dict(
                ln_q=nn.LayerNorm(d), attn=MHA(d, d, d, n_heads), ln_f=nn.LayerNorm(d), ffw=FFW(d, ffw_mult))))
        self.norm_out = nn.LayerNorm(d)

    def forward(self, feats, patch_mask=None):
        B, T, S, _ = feats.shape
        x_f = feats + self.time_emb[:T][None]                       # 시간 임베딩만 더한다
        x_f = self.norm_media(self.proj_in(x_f)).reshape(B, T * S, -1)  # [T,S,d] -> [T*S,d]
        pm = (torch.ones(B, T * S, dtype=torch.bool) if patch_mask is None
              else patch_mask.reshape(B, T * S))
        x = self.latents[None].expand(B, -1, -1)
        for ly in self.layers:
            xq = ly["ln_q"](x)
            if self.kv_include_latents:
                kv = torch.cat([x_f, xq], 1)
                m = torch.cat([pm, torch.ones(B, self.R, dtype=torch.bool)], 1)
            else:
                kv, m = x_f, pm
            x = x + ly["attn"](xq, kv, m[:, None, :].expand(B, self.R, -1))
            x = x + ly["ffw"](ly["ln_f"](x))
        return self.norm_out(x)


# ---------------------------------------------------------------- 이미지별 마스킹 (§2.3, 부록 A.1.3)
def phi_from_tokens(tokens, image_token_id):
    """phi(l): 위치 l까지(자기 자신 포함) 나온 <image> 태그 수 = 마지막 이미지의 번호(1부터), 없으면 0.

    위치 l의 은닉 상태가 다음 토큰 y_{l+1}을 예측하므로 식 (1)의 x_{<=l+1 직전}과 같은 정렬이다(03 §2).
    """
    return (tokens == image_token_id).long().cumsum(-1)


def image_causal_mask(phi, n_images, tokens_per_image, mode="last", media_valid=None):
    """(B, L, N*R) bool. mode='last': 텍스트 토큰 l은 이미지 phi(l)의 R개 토큰만 본다.
    mode='all': 이전 이미지 전부(표 10 (ii)의 'All previous' 변형).
    media_valid (B, N): 배치 안에서 이미지 수가 다를 때 패딩 이미지를 가린다."""
    n = torch.arange(1, n_images + 1)[None, None, :]              # (1,1,N)
    p = phi[:, :, None]
    vis = (p == n) if mode == "last" else ((p >= n) & (n >= 1))
    if media_valid is not None:
        vis = vis & media_valid[:, None, :]
    return vis.repeat_interleave(tokens_per_image, dim=-1)


# ---------------------------------------------------------------- GATED XATTN-DENSE (그림 4)
class GatedXAttnDense(nn.Module):
    def __init__(self, d, d_vis_tok, n_heads, ffw_mult=4):
        super().__init__()
        self.ln_q = nn.LayerNorm(d)
        self.xattn = MHA(d, d_vis_tok, d, n_heads)
        self.ln_f = nn.LayerNorm(d)
        self.ffw = FFW(d, ffw_mult)
        self.alpha_xattn = nn.Parameter(torch.zeros(()))  # 0으로 초기화
        self.alpha_dense = nn.Parameter(torch.zeros(()))

    def forward(self, y, x, mask):
        y = y + torch.tanh(self.alpha_xattn) * self.xattn(self.ln_q(y), x, mask)
        y = y + torch.tanh(self.alpha_dense) * self.ffw(self.ln_f(y))
        return y


def xattn_dense_param_count(d, d_vis_tok, ffw_mult=4):
    """GatedXAttnDense 한 층의 파라미터 수 닫힌 식(편향 없음, LayerNorm 둘, 게이트 둘)."""
    return d * d + 2 * d_vis_tok * d + d * d + 2 * ffw_mult * d * d + 4 * d + 2


# ---------------------------------------------------------------- 얼린 LM과 결합
class LMBlock(nn.Module):
    def __init__(self, d, n_heads, ffw_mult=4):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(d), MHA(d, d, d, n_heads)
        self.ln2, self.ffw = nn.LayerNorm(d), FFW(d, ffw_mult, act=F.gelu)

    def forward(self, h, causal):
        a = self.ln1(h)
        h = h + self.attn(a, a, causal)
        return h + self.ffw(self.ln2(h))


class ToyLM(nn.Module):
    def __init__(self, vocab, d, n_layers, n_heads, max_len=128):
        super().__init__()
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(LMBlock(d, n_heads) for _ in range(n_layers))
        self.ln_f, self.unemb = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, tokens, pre_block=None):
        B, L = tokens.shape
        h = self.emb(tokens) + self.pos(torch.arange(L))[None]
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool))[None].expand(B, -1, -1)
        for i, blk in enumerate(self.blocks):
            if pre_block is not None:
                h = pre_block(i, h)
            h = blk(h, causal)
        return self.unemb(self.ln_f(h))


class Flamingo(nn.Module):
    """얼린 LM + 학습되는 Resampler + 'every'층마다 블록 앞에 GatedXAttnDense (맨 앞층부터, B.1.1)."""

    def __init__(self, lm, resampler, every, d_vis_tok, n_heads, image_token_id, mask_mode="last"):
        super().__init__()
        self.lm, self.resampler, self.image_token_id, self.mask_mode = lm, resampler, image_token_id, mask_mode
        for p in self.lm.parameters():
            p.requires_grad_(False)  # LM 고정
        d = lm.emb.embedding_dim
        self.insert_at = list(range(0, len(lm.blocks), every))
        self.xdense = nn.ModuleDict({str(i): GatedXAttnDense(d, d_vis_tok, n_heads) for i in self.insert_at})

    def visual_tokens(self, feats, patch_mask=None):
        """feats (B, N, T, S, d_vis) -> (B, N*R, d). 이미지마다 독립으로 resample한다."""
        B, N = feats.shape[:2]
        pm = None if patch_mask is None else patch_mask.flatten(0, 1)
        v = self.resampler(feats.flatten(0, 1), pm)
        return v.view(B, N * self.resampler.R, -1)

    def forward(self, tokens, feats, patch_mask=None, media_valid=None, return_mask=False):
        B, L = tokens.shape
        N = feats.shape[1]
        vis = self.visual_tokens(feats, patch_mask)
        phi = phi_from_tokens(tokens, self.image_token_id)
        mask = image_causal_mask(phi, N, self.resampler.R, self.mask_mode, media_valid)

        def pre(i, h):
            return self.xdense[str(i)](h, vis, mask) if str(i) in self.xdense else h

        logits = self.lm(tokens, pre_block=pre)
        return (logits, mask) if return_mask else logits


def count_params(module, trainable_only=False):
    return sum(p.numel() for p in module.parameters() if (p.requires_grad or not trainable_only))


def attended_pairs(phi, tokens_per_image, mode="last"):
    """텍스트 토큰 하나당 교차 어텐션 키 수의 합(닫힌 식). last: R x (phi>0 인 토큰 수), all: R x sum(phi)."""
    if mode == "last":
        return tokens_per_image * int((phi > 0).sum())
    return tokens_per_image * int(phi.sum())
