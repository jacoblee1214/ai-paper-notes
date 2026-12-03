"""BERT (Devlin et al., NAACL 2019, arXiv:1810.04805)의 최소 구현. 학습하지 않는다.

무작위 초기화한 작은 BERT(임베딩 = 토큰 + 위치 + 세그먼트, Post-LN 인코더, [CLS] 풀러, MLM 헤드(임베딩 가중치 공유), NSP 헤드)와
MLM 마스킹 절차(15% 선택, 80/10/10 치환), 파라미터 수와 FLOPs 계산을 짠다. 순전파 성질과 닫힌 식만 확인하고
가중치 갱신, 데이터셋, 사전학습 가중치는 쓰지 않는다. 구조 세부(GELU 근사식, -10000 가산 마스크, 초기화 표준편차 0.02,
MLM 헤드의 변환층, tanh 풀러)는 논문에 적혀 있지 않아 공개 코드(google-research/bert, modeling.py,
run_pretraining.py, create_pretraining_data.py)를 정적으로 읽고 따랐다.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

LN_EPS = 1e-12   # 공개 config.json의 layer_norm_eps(논문에는 없음. 공개 TF 코드는 contrib 기본값을 써서 코드만으로는 확인하지 못함)
NEG = -10000.0   # 공개 코드: attention_mask를 (1 - mask) * -10000으로 더함


@dataclass(frozen=True)
class BertConfig:
    vocab: int
    hidden: int
    layers: int
    heads: int
    ffn: int
    max_pos: int = 512
    type_vocab: int = 2


# 논문 3절 + 각주 3(FFN = 4H), 공개 vocab 30522(논문 본문은 "30,000")
BASE = BertConfig(30522, 768, 12, 12, 3072)
LARGE = BertConfig(30522, 1024, 24, 16, 4096)


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """공개 코드의 GELU(근사식)."""
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


# ------------------------------------------------------------------ 모델

class Layer(nn.Module):
    """Post-LN 인코더 층: x = LN(x + Attn(x)); x = LN(x + FFN(x)). 드롭아웃은 두지 않는다."""

    def __init__(self, c: BertConfig):
        super().__init__()
        self.h, self.d = c.heads, c.hidden // c.heads
        self.q, self.k, self.v, self.o = (nn.Linear(c.hidden, c.hidden) for _ in range(4))
        self.ln1 = nn.LayerNorm(c.hidden, eps=LN_EPS)
        self.f1, self.f2 = nn.Linear(c.hidden, c.ffn), nn.Linear(c.ffn, c.hidden)
        self.ln2 = nn.LayerNorm(c.hidden, eps=LN_EPS)
        self.last_probs = None

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        B, S, H = x.shape
        sp = lambda t: t.view(B, S, self.h, self.d).transpose(1, 2)
        q, k, v = sp(self.q(x)), sp(self.k(x)), sp(self.v(x))
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.d) + bias       # (B, h, S, S)
        p = att.softmax(-1)
        self.last_probs = p.detach()
        a = (p @ v).transpose(1, 2).reshape(B, S, H)
        x = self.ln1(x + self.o(a))
        return self.ln2(x + self.f2(gelu_tanh(self.f1(x))))


def attention_bias(pad_mask: torch.Tensor, causal: bool = False) -> torch.Tensor:
    """pad_mask (B, S): 1 = 실제 토큰. 양방향: 패딩 키만 가린다. causal: 미래 키도 가린다(GPT식, 비교용)."""
    B, S = pad_mask.shape
    allow = pad_mask[:, None, None, :].bool().expand(B, 1, S, S)
    if causal:
        allow = allow & torch.tril(torch.ones(S, S, dtype=torch.bool))[None, None]
    return (~allow).float() * NEG


class BertForPreTraining(nn.Module):
    def __init__(self, c: BertConfig, seed: int = 0):
        super().__init__()
        self.c = c
        self.word = nn.Embedding(c.vocab, c.hidden)
        self.pos = nn.Embedding(c.max_pos, c.hidden)
        self.seg = nn.Embedding(c.type_vocab, c.hidden)
        self.emb_ln = nn.LayerNorm(c.hidden, eps=LN_EPS)
        self.encoder = nn.ModuleList(Layer(c) for _ in range(c.layers))
        self.pooler = nn.Linear(c.hidden, c.hidden)
        self.mlm_dense = nn.Linear(c.hidden, c.hidden)
        self.mlm_ln = nn.LayerNorm(c.hidden, eps=LN_EPS)
        self.mlm_bias = nn.Parameter(torch.zeros(c.vocab))     # 출력 전용 편향(가중치는 self.word 공유)
        self.nsp = nn.Linear(c.hidden, 2)
        g = torch.Generator().manual_seed(seed)
        for m in self.modules():                               # 공개 코드: 절단 정규 N(0, 0.02), 편향 0
            if isinstance(m, (nn.Linear, nn.Embedding)):
                with torch.no_grad():
                    m.weight.copy_(torch.randn(m.weight.shape, generator=g).clamp_(-2, 2) * 0.02)
                    if getattr(m, "bias", None) is not None:
                        m.bias.zero_()

    def embed(self, ids, seg):
        pos = torch.arange(ids.shape[1])[None]
        return self.word(ids) + self.pos(pos) + self.seg(seg)  # 논문 그림 2: 세 임베딩의 합

    def encode(self, ids, seg, pad_mask, causal=False):
        x = self.emb_ln(self.embed(ids, seg))
        bias = attention_bias(pad_mask, causal)
        for lay in self.encoder:
            x = lay(x, bias)
        return x

    def mlm_head(self, h):
        """변환(dense + GELU + LN) 뒤 입력 임베딩 전치와 곱하고 출력 편향을 더한다."""
        return self.mlm_ln(gelu_tanh(self.mlm_dense(h))) @ self.word.weight.T + self.mlm_bias

    def forward(self, ids, seg, pad_mask, mlm_labels=None, nsp_labels=None, causal=False, full_logits=False):
        h = self.encode(ids, seg, pad_mask, causal)
        pooled = torch.tanh(self.pooler(h[:, 0]))              # C = [CLS]의 최종 은닉 상태(풀러 거침)
        out = {"hidden": h, "pooled": pooled, "nsp_logits": self.nsp(pooled)}
        if mlm_labels is not None:
            sel = mlm_labels != -100
            out["mlm_logits_selected"] = self.mlm_head(h[sel])  # 선택된 위치만 헤드를 통과(공개 코드 gather_indexes)
            out["mlm_loss"] = F.cross_entropy(out["mlm_logits_selected"], mlm_labels[sel])
            if full_logits:
                out["mlm_logits_full"] = self.mlm_head(h)
        if nsp_labels is not None:
            out["nsp_loss"] = F.cross_entropy(out["nsp_logits"], nsp_labels)
        return out


# ------------------------------------------------------------------ 마스킹 절차 (3.1절, 부록 A.1)

def mask_tokens_bernoulli(ids, special, vocab, mask_id, gen, p=0.15):
    """토큰마다 독립으로 확률 p로 선택(HF DataCollatorForLanguageModeling 방식). 선택된 것 중 80% [MASK],
    10% 무작위 토큰(전체 어휘에서 균등, 원래 토큰이 다시 뽑힐 수 있음), 10% 그대로. labels는 선택 위치만 원래 id, 나머지 -100."""
    sel = (torch.rand(ids.shape, generator=gen) < p) & ~special
    u = torch.rand(ids.shape, generator=gen)
    to_mask = sel & (u < 0.8)
    to_rand = sel & (u >= 0.8) & (u < 0.9)
    rnd = torch.randint(0, vocab, ids.shape, generator=gen)
    inp = ids.clone()
    inp[to_mask] = mask_id
    inp[to_rand] = rnd[to_rand]
    labels = ids.clone()
    labels[~sel] = -100
    return inp, labels


def mask_tokens_official(tokens: list[int], special: set[int], vocab: int, mask_id: int, rng: random.Random,
                         p=0.15, max_pred=20):
    """공개 코드 create_masked_lm_predictions(whole word 없음): 후보를 섞고 정확히 min(max_pred, max(1, round(len*p)))개를
    선택한다(len은 [CLS], [SEP] 포함 길이, 파이썬 round는 짝수 반올림). 확률 p의 독립 선택이 아니다."""
    cand = [i for i, t in enumerate(tokens) if t not in special]
    rng.shuffle(cand)
    n = min(max_pred, max(1, int(round(len(tokens) * p))))
    out, labels = list(tokens), [-100] * len(tokens)
    for i in cand[:n]:
        if rng.random() < 0.8:
            out[i] = mask_id
        elif rng.random() < 0.5:
            pass
        else:
            out[i] = rng.randint(0, vocab - 1)
        labels[i] = tokens[i]
    return out, labels


def masking_closed_form(p=0.15, vocab=None):
    """닫힌 식. 반환: 위치 전체에서의 비율과, '입력이 [MASK]가 아닌 위치'에서의 조건부 비율."""
    f_mask, f_rand, f_keep = 0.8 * p, 0.1 * p, 0.1 * p
    visible = 1 - f_mask                                   # [MASK]가 아닌 입력
    return {
        "overall": {"MASK": f_mask, "random": f_rand, "keep": f_keep, "unselected": 1 - p},
        "P(selected | input != MASK)": (f_rand + f_keep) / visible,
        "P(corrupted by random | input != MASK)": f_rand / visible,
        "P(label == input | selected)": 0.1 + 0.1 / vocab if vocab else None,
    }


# ------------------------------------------------------------------ 파라미터 수와 FLOPs

def count_params(c: BertConfig, heads: bool = True, tie: bool = True) -> dict:
    """항목별 파라미터 수. heads=False면 BertModel(임베딩, 인코더, 풀러). tie=False면 MLM 디코더 가중치를 따로 센다."""
    H, F_, V = c.hidden, c.ffn, c.vocab
    emb = V * H + c.max_pos * H + c.type_vocab * H + 2 * H
    attn = 4 * (H * H + H)
    layer = attn + 2 * H + (H * F_ + F_) + (F_ * H + H) + 2 * H
    out = {"embeddings": emb, "encoder": c.layers * layer, "pooler": H * H + H}
    if heads:
        out["mlm_head"] = (H * H + H) + 2 * H + V + (0 if tie else V * H)
        out["nsp_head"] = 2 * H + 2
    out["total"] = sum(out.values())
    return out


def flops_forward_per_token(c: BertConfig, n: int) -> dict:
    """길이 n 시퀀스의 토큰당 순전파 FLOPs(곱셈-덧셈 = 2). 행렬곱만 센다(softmax, LN, GELU, 편향은 제외).
    인코더 층당: Q,K,V,O 사영 8H^2, FFN 4HF, attention QK^T와 AV 4nH(양방향이라 n 전체, 인과의 1/2 할인 없음)."""
    H, F_ = c.hidden, c.ffn
    proj = c.layers * (8 * H * H + 4 * H * F_)
    att = c.layers * 4 * n * H
    return {"proj_ffn": proj, "attention": att, "encoder": proj + att,
            "mlm_per_masked_token": 2 * H * H + 2 * H * c.vocab,   # 변환 + 어휘 크기 디코더
            "pooler_per_sequence": 2 * H * H}


def pretrain_tokens(batch=256, steps=1_000_000, short_frac=0.9, short_len=128, long_len=512):
    """부록 A.2: 단계의 90%는 길이 128, 나머지 10%는 512."""
    return batch * steps * (short_frac * short_len + (1 - short_frac) * long_len)
