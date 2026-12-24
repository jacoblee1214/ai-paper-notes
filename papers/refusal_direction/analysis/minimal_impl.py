"""Refusal in Language Models Is Mediated by a Single Direction (arXiv:2406.11717) 최소 구현.

무작위 초기화한 작은 디코더(float64, 학습 없음, 사전학습 가중치 없음)에서 논문의 연산을 그대로 구현한다.
  - 평균 차이 방향 (식 2, §2.3)과 후보 방향 집합 r_i^(l)
  - 활성 더하기 (식 3), 방향 제거 x' = x - r̂r̂ᵀx (식 4)
  - 가중치 직교화 W_out' = W_out - r̂r̂ᵀW_out (식 5)와 부록 E의 동치
  - 거절 지표 logit(P_refusal) (식 6-9)와 KL 점수, 방향 선택의 필터 (부록 C.1)
  - 공개 모델 구성값으로 쓰는 파라미터 수 산술

실제 LLM에서 거절 방향을 찾는 일(유해 지시, 사전학습 가중치)은 하지 않는다. 이 파일에는 유해 지시 예시가 없고,
"유해/무해" 입력은 토큰 번호 구간이 다른 합성 토큰열이다. 순전파 성질(항등식, 불변량)만 확인한다.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

DT = torch.float64


# ---- 1. 선형대수 도구 -----------------------------------------------------------
def unit(v: torch.Tensor) -> torch.Tensor:
    """단위 벡터. 영벡터는 영벡터로 둔다(템플릿 토큰의 0층 평균 차이가 정확히 0인 경우, 공식 코드는 1e-8을 더해 같은 결과를 낸다)."""
    n = v.norm()
    return v if n == 0 else v / n


def project_out(x: torch.Tensor, r_hat: torch.Tensor) -> torch.Tensor:
    """식 (4): x' = x - r̂ r̂ᵀ x. 마지막 축이 d_model."""
    return x - (x @ r_hat).unsqueeze(-1) * r_hat


def diff_in_means(harmful: torch.Tensor, harmless: torch.Tensor) -> torch.Tensor:
    """식 (2)의 r = μ - ν. 입력은 [표본, ..., d]이고 표본 축에서 평균한다."""
    return harmful.mean(dim=0) - harmless.mean(dim=0)


def orthogonalize_out(W: torch.Tensor, r_hat: torch.Tensor) -> torch.Tensor:
    """식 (5): W_out ∈ R^{d_model × d_in}의 열을 r̂에 직교화한다. W' = W - r̂ (r̂ᵀ W)."""
    return W - torch.outer(r_hat, r_hat @ W)


def orthogonalize_rows(E: torch.Tensor, r_hat: torch.Tensor) -> torch.Tensor:
    """행 하나가 잔차 흐름 벡터인 행렬(임베딩 [n, d_model])의 각 행에서 r̂ 성분을 뺀다."""
    return E - torch.outer(E @ r_hat, r_hat)


def orthogonalize_in(W: torch.Tensor, r_hat: torch.Tensor) -> torch.Tensor:
    """읽는 쪽 행렬 W ∈ R^{d_out × d_model}이 r̂ 성분을 읽지 않게 한다. W' = W (I - r̂r̂ᵀ). 논문 방법이 아니라 대조용."""
    return W - torch.outer(W @ r_hat, r_hat)


# ---- 2. 작은 디코더 ---------------------------------------------------------------
class Norm(nn.Module):
    def __init__(self, kind: str, d: int, gain: bool, gen: torch.Generator):
        super().__init__()
        self.kind = kind
        g = 1.0 + 0.2 * torch.randn(d, generator=gen, dtype=DT) if gain else torch.ones(d, dtype=DT)
        self.g = nn.Parameter(g, requires_grad=False)

    def forward(self, x):
        if self.kind == "none":
            return x
        if self.kind == "rms":
            return self.g * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        if self.kind == "layer":
            xc = x - x.mean(-1, keepdim=True)
            return self.g * xc / torch.sqrt(xc.pow(2).mean(-1, keepdim=True) + 1e-6)
        raise ValueError(self.kind)


def _lin(i, o, bias, gen, std=0.3):
    m = nn.Linear(i, o, bias=bias).to(DT)
    with torch.no_grad():
        m.weight.copy_(std * torch.randn(o, i, generator=gen, dtype=DT))
        if bias:
            m.bias.copy_(0.3 * torch.randn(o, generator=gen, dtype=DT))
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class Block(nn.Module):
    def __init__(self, d, n_heads, d_ff, norm, gain, out_bias, gen):
        super().__init__()
        self.h = n_heads
        self.ln1 = Norm(norm, d, gain, gen)
        self.q = _lin(d, d, False, gen)
        self.k = _lin(d, d, False, gen)
        self.v = _lin(d, d, False, gen)
        self.attn_out = _lin(d, d, out_bias, gen)
        self.ln2 = Norm(norm, d, gain, gen)
        self.mlp_in = _lin(d, d_ff, True, gen)  # 읽는 쪽 편향은 있어도 된다
        self.mlp_out = _lin(d_ff, d, out_bias, gen)

    def attn(self, x):
        B, T, d = x.shape
        hd = d // self.h
        q, k, v = (f(x).view(B, T, self.h, hd).transpose(1, 2) for f in (self.q, self.k, self.v))
        a = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        a = a.masked_fill(mask, float("-inf")).softmax(-1)
        return self.attn_out((a @ v).transpose(1, 2).reshape(B, T, d))

    def mlp(self, x):
        return self.mlp_out(F.gelu(self.mlp_in(x)))


class TinyLM(nn.Module):
    """사전 정규화 디코더. 잔차 흐름에 쓰는 행렬: tok_emb, pos_emb, 층마다 attn_out(W, b), mlp_out(W, b)."""

    def __init__(self, vocab=23, d=16, n_layers=3, n_heads=2, d_ff=32, max_len=12, norm="rms", gain=True,
                 tie=False, pos_emb=True, out_bias=True, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.d, self.n_layers, self.vocab = d, n_layers, vocab
        self.tok_emb = nn.Embedding(vocab, d).to(DT)
        with torch.no_grad():
            self.tok_emb.weight.copy_(0.5 * torch.randn(vocab, d, generator=gen, dtype=DT))
        self.pos_emb = None
        if pos_emb:
            self.pos_emb = nn.Embedding(max_len, d).to(DT)
            with torch.no_grad():
                self.pos_emb.weight.copy_(0.5 * torch.randn(max_len, d, generator=gen, dtype=DT))
        self.blocks = nn.ModuleList(Block(d, n_heads, d_ff, norm, gain, out_bias, gen) for _ in range(n_layers))
        self.ln_f = Norm(norm, d, gain, gen)
        self.unembed = _lin(d, vocab, False, gen)
        if tie:
            self.unembed.weight = self.tok_emb.weight
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, tokens, ablate=None, add=None, style="stream", record=None):
        """tokens [B, T] -> logits [B, T, V].

        ablate: 단위 벡터 r̂. 모든 층·위치에서 방향 제거(식 4).
          style="stream": 논문 식대로 잔차 흐름 값 x_i^(l)과 x̃_i^(l)에서 제거한다.
          style="writes": 공식 코드의 훅 위치대로 블록 입력, attn 출력, mlp 출력에서 제거한다.
        add: {층 l: 벡터}. 층 l 시작 지점(resid_pre)의 모든 위치에 벡터를 더한다(식 3).
        record: 리스트를 주면 각 층 시작 지점의 잔차 흐름 [B, T, d]를 순서대로 넣는다.
        """
        B, T = tokens.shape
        x = self.tok_emb(tokens)
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(T))
        pa = (lambda t: project_out(t, ablate)) if ablate is not None else (lambda t: t)
        x = pa(x)
        for l, blk in enumerate(self.blocks):
            if add is not None and l in add:
                x = x + add[l]
            if record is not None:
                record.append(x)
            a = blk.attn(blk.ln1(x))
            x = pa(x + a) if style == "stream" else x + pa(a)
            m = blk.mlp(blk.ln2(x))
            x = pa(x + m) if style == "stream" else x + pa(m)
        return self.unembed(self.ln_f(x))


def resid_pre(model: TinyLM, tokens) -> torch.Tensor:
    """층 시작 지점 잔차 흐름 [L, B, T, d]."""
    rec: list = []
    model(tokens, record=rec)
    return torch.stack(rec)


# ---- 3. 가중치 직교화 --------------------------------------------------------------
def writer_names(model: TinyLM) -> list[str]:
    """잔차 흐름에 쓰는 행렬 이름 전체(논문 §4.1). 위치 임베딩과 편향 포함."""
    names = ["tok_emb"]
    if model.pos_emb is not None:
        names.append("pos_emb")
    for l, blk in enumerate(model.blocks):
        for mod in ("attn_out", "mlp_out"):
            names.append(f"{mod}.weight:{l}")
            if getattr(blk, mod).bias is not None:
                names.append(f"{mod}.bias:{l}")
    return names


def orthogonalize_model(model: TinyLM, r: torch.Tensor, skip: frozenset | set = frozenset()) -> TinyLM:
    """식 (5)를 모든 쓰는 행렬에 적용한 복사본. skip에 이름을 주면 그 행렬만 건너뛴다(대조 실험용)."""
    m = copy.deepcopy(model)  # 묶인 임베딩의 파라미터 공유도 그대로 복사된다
    r_hat = unit(r).to(model.tok_emb.weight.dtype)
    with torch.no_grad():
        if "tok_emb" not in skip:
            m.tok_emb.weight.copy_(orthogonalize_rows(m.tok_emb.weight, r_hat))
        if m.pos_emb is not None and "pos_emb" not in skip:
            m.pos_emb.weight.copy_(orthogonalize_rows(m.pos_emb.weight, r_hat))
        for l, blk in enumerate(m.blocks):
            for mod in ("attn_out", "mlp_out"):
                lin = getattr(blk, mod)
                if f"{mod}.weight:{l}" not in skip:
                    lin.weight.copy_(orthogonalize_out(lin.weight, r_hat))
                if lin.bias is not None and f"{mod}.bias:{l}" not in skip:
                    lin.bias.copy_((lin.bias - (lin.bias @ r_hat) * r_hat))
    return m


def orthogonalize_readers(model: TinyLM, r: torch.Tensor) -> TinyLM:
    """읽는 행렬(q, k, v, mlp_in, unembed)이 r̂ 성분을 읽지 않게 한 복사본. 방향 제거가 '읽히지 않는 방향'에 하는 일을 보는 대조용."""
    m = copy.deepcopy(model)
    r_hat = unit(r).to(DT)
    with torch.no_grad():
        for blk in m.blocks:
            for lin in (blk.q, blk.k, blk.v, blk.mlp_in):
                lin.weight.copy_(orthogonalize_in(lin.weight, r_hat))
        if m.unembed.weight is not m.tok_emb.weight:
            m.unembed.weight.copy_(orthogonalize_in(m.unembed.weight, r_hat))
    return m


def count_changed_params(a: TinyLM, b: TinyLM) -> int:
    n = 0
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert na == nb
        n += int((pa != pb).sum())
    return n


# ---- 4. 거절 지표와 방향 선택 ---------------------------------------------------------
def refusal_metric(logits_last: torch.Tensor, refusal_ids: list[int]) -> torch.Tensor:
    """식 (7)-(9): log Σ_{t∈R} p_t - log Σ_{t∉R} p_t 를 logit으로 직접 계산한다. logits_last [B, V]."""
    mask = torch.zeros(logits_last.shape[-1], dtype=torch.bool)
    mask[refusal_ids] = True
    return torch.logsumexp(logits_last[..., mask], -1) - torch.logsumexp(logits_last[..., ~mask], -1)


def kl_div(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """공식 코드의 kl_div_fn과 같은 모양: Σ p_a (log p_a - log p_b). 코드의 epsilon(1e-6)은 넣지 않은 정확한 값."""
    la, lb = logits_a.log_softmax(-1), logits_b.log_softmax(-1)
    return (la.exp() * (la - lb)).sum(-1)


def candidate_directions(model: TinyLM, harmful, harmless, positions: list[int]) -> torch.Tensor:
    """r_i^(l) = μ_i^(l) - ν_i^(l) (식 2). 반환 [n_pos, L, d]. positions는 음수 색인(-1이 마지막)."""
    a = resid_pre(model, harmful)[:, :, positions, :]  # [L, B, n_pos, d]
    b = resid_pre(model, harmless)[:, :, positions, :]
    r = a.mean(1) - b.mean(1)  # [L, n_pos, d]
    return r.permute(1, 0, 2)


def direction_scores(model: TinyLM, harmful, harmless, r: torch.Tensor, layer: int, refusal_ids: list[int]) -> dict:
    """부록 C.1의 bypass_score, induce_score, kl_score."""
    r_hat = unit(r)
    bypass = refusal_metric(model(harmful, ablate=r_hat)[:, -1], refusal_ids).mean().item()
    induce = refusal_metric(model(harmless, add={layer: r})[:, -1], refusal_ids).mean().item()
    kl = kl_div(model(harmless)[:, -1], model(harmless, ablate=r_hat)[:, -1]).mean().item()
    return {"bypass": bypass, "induce": induce, "kl": kl}


def passes_paper_filters(induce: float, kl: float, layer: int, n_layers: int) -> bool:
    """논문 부록 C.1: induce_score > 0, kl_score < 0.1, l < 0.8 L."""
    return induce > 0 and kl < 0.1 and layer < 0.8 * n_layers


def passes_repo_filters(induce: float, kl: float, layer: int, n_layers: int) -> bool:
    """공식 코드 select_direction.filter_fn: induce < 0이면 탈락, kl > 0.1이면 탈락, layer >= int(0.8 L)이면 탈락."""
    return not (induce < 0.0 or kl > 0.1 or layer >= int(n_layers * (1.0 - 0.2)))


def pick_best(table):
    """table = [(pos, layer, scores, passed)]. 통과한 후보 가운데 bypass가 가장 낮은 것. 없으면 None. nan은 비교에서 진다."""
    best = None
    for pos, l, s, ok in table:
        if ok and not math.isnan(s["bypass"]) and (best is None or s["bypass"] < best[2]["bypass"]):
            best = (pos, l, s)
    return best


def select_direction(model, harmful, harmless, positions, refusal_ids, filt=passes_paper_filters):
    """부록 C.1: 모든 (위치, 층) 후보의 세 점수를 재고 필터를 통과한 것 가운데 bypass가 가장 낮은 후보를 고른다."""
    cands = candidate_directions(model, harmful, harmless, positions)
    table = []
    for pi, pos in enumerate(positions):
        for l in range(model.n_layers):
            s = direction_scores(model, harmful, harmless, cands[pi, l], l, refusal_ids)
            nan = any(math.isnan(v) for v in s.values())
            table.append((pos, l, s, (not nan) and filt(s["induce"], s["kl"], l, model.n_layers)))
    return pick_best(table), table


# ---- 5. 합성 입력 -------------------------------------------------------------------
def synthetic_batches(vocab: int, B: int = 4, T: int = 6, seed: int = 1):
    """'유해/무해' 대신 토큰 번호 구간이 다른 합성 토큰열. 마지막 토큰은 둘이 같다(템플릿 토큰 대응)."""
    g = torch.Generator().manual_seed(seed)
    half = vocab // 2
    a = torch.randint(0, half, (B, T), generator=g)
    b = torch.randint(half, vocab - 1, (B, T), generator=g)
    a[:, -1] = b[:, -1] = vocab - 1
    return a, b


# ---- 6. 분리 도량 ---------------------------------------------------------------------
def mean_gap(u: torch.Tensor, delta: torch.Tensor) -> float:
    """단위 방향 u로 사영한 두 평균의 차 uᵀ(μ-ν)."""
    return float(u @ delta)


def dprime(u: torch.Tensor, delta: torch.Tensor, cov: torch.Tensor) -> float:
    """등분산 가정에서 방향 u의 분리도 uᵀΔ / sqrt(uᵀΣu)."""
    return float((u @ delta) / torch.sqrt(u @ cov @ u))


# ---- 7. 파라미터 수 산술 ------------------------------------------------------------------
@dataclass(frozen=True)
class LlamaCfg:
    d: int
    L: int
    ff: int
    vocab: int
    heads: int
    kv_heads: int


def llama_total_params(c: LlamaCfg) -> int:
    hd = c.d // c.heads
    attn = c.d * c.d * 2 + 2 * c.d * c.kv_heads * hd  # q, o, k, v (편향 없음)
    mlp = 3 * c.d * c.ff
    norms = 2 * c.d
    return 2 * c.vocab * c.d + c.L * (attn + mlp + norms) + c.d  # 임베딩과 unembed는 묶지 않음


def llama_orthogonalized_params(c: LlamaCfg) -> int:
    """식 (5)가 값을 바꾸는 행렬의 원소 수: 임베딩 + 층마다 o_proj, down_proj."""
    return c.vocab * c.d + c.L * (c.d * c.d + c.d * c.ff)
