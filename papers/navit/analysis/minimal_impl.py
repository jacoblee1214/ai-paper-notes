"""Patch n' Pack (NaViT, arXiv:2307.06304)의 최소 구현. 순전파 성질 확인용 토이입니다(학습·사전학습 가중치 없음).

논문 §2의 구성 요소를 PyTorch(float64, CPU)로 짠다.
  - 패치화와 aspect ratio를 지키는 격자(`native_grid`, `patchify`), §2.2 해상도 샘플링의 격자 계산
  - 탐욕 시퀀스 패킹(부록 A.3)과 패딩 비율 산술(`greedy_pack`, `build_packed`, `padding_fraction`)
  - 블록 대각 self-attention 마스크와 예제별 attention pooling(§2.1 "Masked self attention and masked pooling")
  - 분해된(factorized) 위치 임베딩: 절대 좌표, 분수 좌표(§2.1, 부록 B.1), Pix2Struct식 학습 2D(비교용)
  - 토큰 버리기(§2.2): 이미지별 버리는 비율, Beta 표집 모수(부록 A.4), 해상도 의존 비율, 일정 식 (1)(부록 A.5)
  - 패킹 때문에 늘어나는 attention 연산량 닫힌 식(§2.3 그림 4)

모델은 무작위 초기화한 작은 ViT이고 결과 품질은 아무 의미가 없다. 이 파일이 확인하는 것은
"묶은 순전파 = 이미지별 개별 순전파" 같은 결정적 항등식과 불변량뿐이다.
`vit_forward_plain`은 마스크 코드를 전혀 쓰지 않는 독립 기준 경로다(묶은 경로와 비교하는 기준).
논문 구현은 JAX/Scenic이고 공개되지 않았다. 이 구현의 세부 선택(분수 좌표의 정의, 반올림)은
논문에 없는 곳을 우리가 정한 것이며 해당 곳에 적어 두었다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DTYPE = torch.float64
PAD_ID = -1


# ---------------------------------------------------------------------------
# 1. 패치화와 native aspect ratio 격자
# ---------------------------------------------------------------------------

def native_grid(h: int, w: int, side: float, patch: int) -> Tuple[int, int]:
    """종횡비를 지키며 넓이가 side^2이 되도록 줄이고 늘린 뒤의 패치 격자 (행, 열).

    §3.2: "'effective resolution'은 같은 넓이의 정사각 이미지의 한 변". 패치 수로 바꿀 때
    반올림하는 규칙은 논문에 없어 round(변/패치), 최소 1로 정했다(우리 선택).
    """
    s = side / math.sqrt(h * w)
    return max(1, round(h * s / patch)), max(1, round(w * s / patch))


def patchify(img: torch.Tensor, p: int):
    """(C, H, W) -> 패치 (gh*gw, C*p*p), 행 y, 열 x, 격자 (gh, gw). 행 우선 순서."""
    c, h, w = img.shape
    assert h % p == 0 and w % p == 0
    gh, gw = h // p, w // p
    x = img.reshape(c, gh, p, gw, p).permute(1, 3, 0, 2, 4).reshape(gh * gw, c * p * p)
    ys = torch.arange(gh).repeat_interleave(gw)
    xs = torch.arange(gw).repeat(gh)
    return x, ys, xs, (gh, gw)


@dataclass
class Example:
    """패치화된 이미지 하나(토큰 버리기 전후 모두 같은 형식).

    y, x는 **원래 이미지 안에서의 절대 패치 좌표**, gh, gw는 원래 격자 크기다.
    토큰을 버려도 좌표와 격자 크기는 그대로 둔다(분수 좌표가 원래 이미지 기준이어야 하므로).
    """
    patches: torch.Tensor  # (n, Din)
    y: torch.Tensor        # (n,)
    x: torch.Tensor        # (n,)
    gh: int
    gw: int

    @property
    def n(self) -> int:
        return self.patches.shape[0]


def make_example(img: torch.Tensor, p: int) -> Example:
    pt, ys, xs, (gh, gw) = patchify(img, p)
    return Example(pt, ys, xs, gh, gw)


# ---------------------------------------------------------------------------
# 2. 시퀀스 패킹 (부록 A.3)
# ---------------------------------------------------------------------------

def greedy_pack(lengths: Sequence[int], seq_len: int, num_seqs: int,
                e_max: Optional[int] = None) -> Tuple[List[List[int]], List[int]]:
    """부록 A.3: "예제를 남은 공간이 충분한 첫 번째 시퀀스에 넣는다"(first-fit).

    num_seqs개 시퀀스(길이 seq_len)가 고정이고, 어디에도 안 들어가는 예제는 leftover로 돌려준다.
    e_max는 시퀀스당 예제 수 상한(§2.3 "Padding examples")이다. 상한 때문에 못 들어간 예제도 leftover.
    """
    free = [seq_len] * num_seqs
    assign: List[List[int]] = [[] for _ in range(num_seqs)]
    leftover: List[int] = []
    for i, n in enumerate(lengths):
        for s in range(num_seqs):
            if free[s] >= n and (e_max is None or len(assign[s]) < e_max):
                assign[s].append(i)
                free[s] -= n
                break
        else:
            leftover.append(i)
    return assign, leftover


def first_fit_decreasing(lengths: Sequence[int], seq_len: int, num_seqs: int,
                         e_max: Optional[int] = None):
    """긴 예제부터 first-fit(논문이 "bin packing으로 패딩을 줄일 수 있다"고 언급한 방향의 가장 단순한 판)."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    assign_o, left_o = greedy_pack([lengths[i] for i in order], seq_len, num_seqs, e_max)
    return [[order[j] for j in s] for s in assign_o], [order[j] for j in left_o]


def padding_fraction(assign: List[List[int]], lengths: Sequence[int], seq_len: int) -> float:
    """패딩 토큰 비율 = 1 - 실제 토큰 / (시퀀스 수 * 시퀀스 길이)."""
    used = sum(lengths[i] for s in assign for i in s)
    return 1.0 - used / (len(assign) * seq_len)


@dataclass
class Packed:
    patches: torch.Tensor     # (B, L, Din)
    y: torch.Tensor           # (B, L) 절대 행 좌표(패딩은 0)
    x: torch.Tensor           # (B, L)
    gh: torch.Tensor          # (B, L) 토큰이 속한 이미지의 격자 높이(패딩은 1)
    gw: torch.Tensor          # (B, L)
    example_id: torch.Tensor  # (B, L) 시퀀스 안 예제 번호 0..E-1, 패딩은 -1
    num_examples: List[int]   # 시퀀스별 예제 수


def build_packed(examples: Sequence[Example], assign: List[List[int]], seq_len: int) -> Packed:
    din = examples[0].patches.shape[1]
    b = len(assign)
    patches = torch.zeros(b, seq_len, din, dtype=DTYPE)
    y = torch.zeros(b, seq_len, dtype=torch.long)
    x = torch.zeros(b, seq_len, dtype=torch.long)
    gh = torch.ones(b, seq_len, dtype=torch.long)
    gw = torch.ones(b, seq_len, dtype=torch.long)
    eid = torch.full((b, seq_len), PAD_ID, dtype=torch.long)
    for s, idxs in enumerate(assign):
        pos = 0
        for slot, i in enumerate(idxs):
            ex = examples[i]
            sl = slice(pos, pos + ex.n)
            patches[s, sl] = ex.patches
            y[s, sl], x[s, sl] = ex.y, ex.x
            gh[s, sl], gw[s, sl] = ex.gh, ex.gw
            eid[s, sl] = slot
            pos += ex.n
        assert pos <= seq_len
    return Packed(patches, y, x, gh, gw, eid, [len(a) for a in assign])


# ---------------------------------------------------------------------------
# 3. 토큰 버리기 (§2.2, 부록 A.4-A.5)
# ---------------------------------------------------------------------------

def kept_count(n: int, rate: float) -> int:
    """남기는 토큰 수. 반올림 규칙은 논문에 없어 내림, 최소 1로 정했다(우리 선택)."""
    return max(1, int(n * (1.0 - rate)))


def drop_tokens(ex: Example, rate: float, gen: Optional[torch.Generator] = None,
                keep_idx: Optional[torch.Tensor] = None) -> Example:
    """무작위로 토큰을 버린다. 좌표(y, x)와 원래 격자 크기(gh, gw)는 그대로 둔다."""
    n = ex.n
    if keep_idx is None:
        k = kept_count(n, rate)
        keep_idx = torch.randperm(n, generator=gen)[:k].sort().values
    return Example(ex.patches[keep_idx], ex.y[keep_idx], ex.x[keep_idx], ex.gh, ex.gw)


def beta_params(mean_rate: float, max_rate: float, var_scale: float = 0.3) -> Tuple[float, float]:
    """부록 A.4: d = u * d_max, u ~ Beta(a, b), E[u] = d_mu / d_max, Var[u] = 0.3 * u_mu (1 - u_mu).

    평균 m, 분산 v인 Beta의 모수는 a = m (m(1-m)/v - 1), b = (1-m)(m(1-m)/v - 1)이다.
    """
    m = mean_rate / max_rate
    v = var_scale * m * (1 - m)
    k = m * (1 - m) / v - 1.0
    return m * k, (1 - m) * k


def resolution_dependent_mean(s: float, s_min: float, s_max: float, d_min: float, d_max: float) -> float:
    """부록 A.4: 평균 drop rate는 시퀀스 길이 s에 선형(s_min에서 d_min, s_max에서 d_max)."""
    return d_min + (d_max - d_min) * (s - s_min) / (s_max - s_min)


def schedule_rate(n: float, r_min: float, r_max: float, mu: float, tau: float) -> float:
    """부록 A.5 식 (1): rho(n) = r_min + (r_max - r_min) * sigmoid((n - mu) / tau). tau > 0 증가, tau < 0 감소."""
    sig = 0.5 * (1.0 + math.tanh(0.5 * (n - mu) / tau))  # 수치적으로 안정한 sigmoid
    return r_min + (r_max - r_min) * sig


# ---------------------------------------------------------------------------
# 4. 연산량 산술 (§2.3, 그림 4)
# ---------------------------------------------------------------------------

def layer_flops(n: int, d: int, mlp_dim: Optional[int] = None) -> dict:
    """Transformer 층 하나(길이 n 시퀀스 하나)의 곱셈-덧셈 2회 FLOPs. 노름, softmax, 편향은 뺀다.

    선형: q,k,v,o 투영 4 n d^2 MAC + MLP 2 n d m MAC -> 2배. 어텐션: QK^T와 AV 각각 n^2 d MAC -> 4 n^2 d.
    """
    m = 4 * d if mlp_dim is None else mlp_dim
    lin = 2 * n * (4 * d * d + 2 * d * m)
    att = 4 * n * n * d
    return {"linear": lin, "attention": att, "total": lin + att}


def packing_attention_overhead(n1: int, k: int, d: int, mlp_dim: Optional[int] = None,
                               block_sparse: bool = False) -> float:
    """토큰 n1개짜리 이미지 k장을 한 시퀀스로 묶고 **밀집** 마스크 어텐션으로 돌릴 때,
    따로 돌릴 때 대비 늘어나는 층 FLOPs 비율. MLP 비율 4이면 n1 (k-1) / (6 d + n1).
    block_sparse=True(블록 안에서만 계산하는 varlen 커널)이면 0이다.
    """
    if block_sparse:
        return 0.0
    sep = k * layer_flops(n1, d, mlp_dim)["total"]
    packed = layer_flops(k * n1, d, mlp_dim)["total"]
    return packed / sep - 1.0


# ---------------------------------------------------------------------------
# 5. 위치 임베딩 (§2.1, 부록 B.1)
# ---------------------------------------------------------------------------

class PosEmb(nn.Module):
    """kind:
      "abs_fact"  : 절대 좌표 분해, phi_y[y] + phi_x[x] (표 크기 max_len)
      "frac_fact" : 분수 좌표 분해, r = 좌표 / (격자 크기 - 1) 또는 (좌표 + .5) / 격자 크기에서
                    knots개 매듭의 조각별 선형 함수 phi(r)을 평가해 phi_y(r_y) + phi_x(r_x)
      "learned2d" : Pix2Struct식, 표 [max_len, max_len, D]를 (y, x)로 색인
    분수 좌표 정의는 논문에 "r = p / side-length"뿐이다. 그림 16은 (0,0)과 (1,1)에 닿으므로
    기본값 "corner"(r = p / (n - 1))를 쓰고, "center"(r = (p + 0.5) / n)도 둔다.
    조각별 선형 함수라는 모양도 논문에 없다(부록 B.1은 "bilinear interpolation"을 언급하는 정도)(우리 선택).
    """

    def __init__(self, d: int, kind: str = "abs_fact", max_len: int = 16, knots: int = 8,
                 frac_mode: str = "corner"):
        super().__init__()
        self.kind, self.max_len, self.knots, self.frac_mode = kind, max_len, knots, frac_mode
        if kind == "abs_fact":
            self.phi_y = nn.Parameter(torch.randn(max_len, d, dtype=DTYPE))
            self.phi_x = nn.Parameter(torch.randn(max_len, d, dtype=DTYPE))
        elif kind == "frac_fact":
            self.phi_y = nn.Parameter(torch.randn(knots, d, dtype=DTYPE))
            self.phi_x = nn.Parameter(torch.randn(knots, d, dtype=DTYPE))
        elif kind == "learned2d":
            self.table = nn.Parameter(torch.randn(max_len, max_len, d, dtype=DTYPE))
        else:
            raise ValueError(kind)

    def frac(self, p: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        p, n = p.to(DTYPE), n.to(DTYPE)
        if self.frac_mode == "corner":
            return torch.where(n > 1, p / (n - 1).clamp(min=1), torch.zeros_like(p))
        return (p + 0.5) / n

    def curve(self, table: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """매듭 table(knots, D)을 [0, 1]에서 조각별 선형으로 잇고 r에서 평가."""
        t = r.clamp(0, 1) * (self.knots - 1)
        i0 = t.floor().long().clamp(max=self.knots - 2)
        w = (t - i0.to(DTYPE)).unsqueeze(-1)
        return table[i0] * (1 - w) + table[i0 + 1] * w

    def forward(self, y, x, gh, gw):
        if self.kind == "abs_fact":
            if int(max(y.max(), x.max())) >= self.max_len:
                raise IndexError("절대 좌표가 표 크기를 넘음(외삽 불가)")
            return self.phi_y[y] + self.phi_x[x]
        if self.kind == "frac_fact":
            return self.curve(self.phi_y, self.frac(y, gh)) + self.curve(self.phi_x, self.frac(x, gw))
        if int(max(y.max(), x.max())) >= self.max_len:
            raise IndexError("절대 좌표가 표 크기를 넘음(외삽 불가)")
        return self.table[y, x]

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# 6. 작은 ViT: 블록 대각 마스크 경로와 마스크 없는 기준 경로
# ---------------------------------------------------------------------------

def _rms(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """query-key normalization(논문 §3이 ViT-22B에서 가져왔다고 적음)로 평균을 빼지 않는 RMS 정규화."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gamma


class MHA(nn.Module):
    def __init__(self, d: int, heads: int, qk_norm: bool = True):
        super().__init__()
        self.h, self.dh, self.qk_norm = heads, d // heads, qk_norm
        self.q = nn.Linear(d, d, bias=False, dtype=DTYPE)
        self.k = nn.Linear(d, d, bias=False, dtype=DTYPE)
        self.v = nn.Linear(d, d, bias=False, dtype=DTYPE)
        self.o = nn.Linear(d, d, bias=False, dtype=DTYPE)
        self.gq = nn.Parameter(torch.ones(heads, 1, self.dh, dtype=DTYPE) + 0.1 * torch.randn(heads, 1, self.dh, dtype=DTYPE))
        self.gk = nn.Parameter(torch.ones(heads, 1, self.dh, dtype=DTYPE) + 0.1 * torch.randn(heads, 1, self.dh, dtype=DTYPE))

    def split(self, t):  # (B, T, D) -> (B, h, T, dh)
        b, n, _ = t.shape
        return t.view(b, n, self.h, self.dh).transpose(1, 2)

    def forward(self, xq, xkv, allowed: Optional[torch.Tensor] = None, return_probs: bool = False):
        """allowed: (B, Tq, Tk) bool 또는 None(전부 허용). 마스크된 자리는 -inf로 두고 softmax."""
        q, k, v = self.split(self.q(xq)), self.split(self.k(xkv)), self.split(self.v(xkv))
        if self.qk_norm:
            q, k = _rms(q, self.gq), _rms(k, self.gk)
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dh)
        if allowed is not None:
            logits = logits.masked_fill(~allowed.unsqueeze(1), float("-inf"))
        probs = logits.softmax(-1)
        out = torch.matmul(probs, v).transpose(1, 2).reshape(xq.shape[0], xq.shape[1], -1)
        out = self.o(out)
        return (out, probs) if return_probs else out


class Block(nn.Module):
    def __init__(self, d: int, heads: int, mlp: int, qk_norm: bool):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d, dtype=DTYPE), nn.LayerNorm(d, dtype=DTYPE)
        self.attn = MHA(d, heads, qk_norm)
        self.fc1, self.fc2 = nn.Linear(d, mlp, bias=False, dtype=DTYPE), nn.Linear(mlp, d, bias=False, dtype=DTYPE)

    def forward(self, x, allowed=None):
        h = self.ln1(x)
        x = x + self.attn(h, h, allowed)
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class TinyNaViT(nn.Module):
    """무작위 초기화한 작은 NaViT 몸통. 위치별 연산(LN, MLP, 잔차)은 패킹과 무관하고(그림 2 설명),
    어텐션과 풀링만 예제 경계를 알아야 한다.
    """

    def __init__(self, din: int, d: int = 32, heads: int = 4, depth: int = 2, mlp: int = 64,
                 pos: str = "abs_fact", pool: str = "map", qk_norm: bool = True,
                 max_len: int = 16, knots: int = 8, frac_mode: str = "corner"):
        super().__init__()
        self.embed = nn.Linear(din, d, bias=False, dtype=DTYPE)
        self.pos = PosEmb(d, pos, max_len, knots, frac_mode)
        self.blocks = nn.ModuleList([Block(d, heads, mlp, qk_norm) for _ in range(depth)])
        self.ln_f = nn.LayerNorm(d, dtype=DTYPE)
        self.pool_kind = pool
        self.probe = nn.Parameter(torch.randn(d, dtype=DTYPE))
        self.pool_attn = MHA(d, heads, qk_norm)

    # -- 토큰 표현 ----------------------------------------------------------
    def tokens(self, patches, y, x, gh, gw):
        return self.embed(patches) + self.pos(y, x, gh, gw)

    # -- 묶은 경로 ----------------------------------------------------------
    @staticmethod
    def block_diag_mask(example_id: torch.Tensor) -> torch.Tensor:
        """(B, L, L) bool. 같은 예제 번호(패딩끼리도 같은 번호 -1)일 때만 True.
        실제 토큰은 패딩을 보지 못하고, 패딩 행은 패딩끼리 보므로 softmax 행이 비지 않는다."""
        return example_id.unsqueeze(2) == example_id.unsqueeze(1)

    def forward_packed(self, pk: Packed, e_max: Optional[int] = None, use_mask: bool = True,
                       return_probs: bool = False):
        """returns pooled (B, E, D), valid (B, E) 그리고 return_probs면 풀링 attention 확률 (B, h, E, L)."""
        h = self.tokens(pk.patches, pk.y, pk.x, pk.gh, pk.gw)
        allowed = self.block_diag_mask(pk.example_id) if use_mask else None
        for blk in self.blocks:
            h = blk(h, allowed)
        h = self.ln_f(h)
        return self.pool_packed(h, pk.example_id, e_max or max(pk.num_examples), use_mask, return_probs)

    def pool_packed(self, h, example_id, e_max, use_mask=True, return_probs=False):
        b, l, d = h.shape
        slot = torch.arange(e_max).view(1, e_max, 1)
        m = example_id.unsqueeze(1) == slot  # (B, E, L)
        valid = m.any(-1)                    # (B, E) 비어 있는 슬롯(padding example)은 False
        if not use_mask:                     # 음성 대조: 풀링이 예제 경계를 모름
            m = (example_id != PAD_ID).unsqueeze(1).expand(b, e_max, l)
        m_eff = m | ~m.any(-1, keepdim=True)  # 빈 슬롯의 softmax가 NaN이 되지 않게 임시로 전부 허용
        if self.pool_kind == "mean":
            mf = m.to(DTYPE).unsqueeze(-1)
            pooled = (mf * h.unsqueeze(1)).sum(2) / mf.sum(2).clamp(min=1)
            probs = None
        else:
            q = self.probe.view(1, 1, d).expand(b, e_max, d)
            pooled, probs = self.pool_attn(q, h, m_eff, return_probs=True)
        pooled = torch.where(valid.unsqueeze(-1), pooled, torch.zeros_like(pooled))
        return (pooled, valid, probs) if return_probs else (pooled, valid)

    # -- 기준 경로: 마스크 코드 없이 이미지 하나를 통째로 ----------------------
    def forward_plain(self, ex: Example) -> torch.Tensor:
        """(D,) 이미지 한 장. 어텐션 마스크도 예제 번호도 쓰지 않는 평범한 ViT 경로."""
        h = self.tokens(ex.patches.unsqueeze(0), ex.y.unsqueeze(0), ex.x.unsqueeze(0),
                        torch.full((1, ex.n), ex.gh), torch.full((1, ex.n), ex.gw))
        for blk in self.blocks:
            h = blk(h, None)
        h = self.ln_f(h)
        if self.pool_kind == "mean":
            return h.mean(1)[0]
        q = self.probe.view(1, 1, -1)
        return self.pool_attn(q, h, None)[0, 0]


def vit_forward_plain(model: TinyNaViT, ex: Example) -> torch.Tensor:
    return model.forward_plain(ex)


def unpack_pooled(pooled: torch.Tensor, valid: torch.Tensor, assign: List[List[int]], n_examples: int) -> torch.Tensor:
    """(B, E, D) -> 예제 입력 순서대로 (n_examples, D). leftover 예제 자리는 NaN."""
    out = torch.full((n_examples, pooled.shape[-1]), float("nan"), dtype=DTYPE)
    for s, idxs in enumerate(assign):
        for slot, i in enumerate(idxs):
            assert valid[s, slot]
            out[i] = pooled[s, slot]
    return out


# ---------------------------------------------------------------------------
# 7. 패킹 효율 산술 (부록 A.1, A.3)
# ---------------------------------------------------------------------------

def mean_tokens_uniform_side(r_min: float, r_max: float, patch: int) -> float:
    """정사각 가정, 한 변 r ~ U(r_min, r_max)일 때 이미지당 평균 패치 수 E[(r/P)^2] (반올림 무시)."""
    return (r_max ** 3 - r_min ** 3) / (3.0 * (r_max - r_min)) / patch ** 2


def implied_keep_fraction(seq_len: int, images_per_seq: float, tokens_per_image: float) -> float:
    """표 2의 "Images per sequence"와 이미지당 패치 수에서 역산한 토큰 유지 비율(논문이 적지 않은 값)."""
    return seq_len / (images_per_seq * tokens_per_image)
