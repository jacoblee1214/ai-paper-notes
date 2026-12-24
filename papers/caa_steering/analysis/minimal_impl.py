"""Contrastive Activation Addition(CAA)의 최소 구현.

Rimsky(Panickssery) 외, "Steering Llama 2 via Contrastive Activation Addition"(arXiv:2312.06681, ACL 2024)의
식 (1)(평균 차이 벡터)과 추론 때 더하기(그림 1b)를 순전파만으로 확인하는 토이다.
학습하지 않는다. 사전학습 가중치(Llama 2 포함)도, 난수 표집(몬테카를로)도 쓰지 않는다.
고정 시드로 한 번 초기화한 작은 디코더 전용 트랜스포머(PyTorch float64, CPU)만 쓴다.

논문과 공식 코드(nrimsky/CAA, 커밋 5dabbbd)의 다음 규칙을 그대로 따른다.
  - 대조 쌍: 같은 질문에 답 글자만 다른 두 프롬프트. 활성값은 "답 글자" 위치(공식 코드는 인덱스 -2,
    프롬프트가 "(A)"로 끝나기 때문)의 잔차 흐름에서 읽는다.
  - 벡터: v = 1/|D| sum_i [ a_L(p_i, c_pos_i) - a_L(p_i, c_neg_i) ]  (식 1, 층 L의 블록 출력)
  - 더하기: 층 L의 블록 출력에 배수 m * v 를 "지시문 끝 토큰 이후(그 토큰 포함)의 모든 위치"에 더한다
    (공식 코드 add_vector_from_position: position_ids >= from_pos, 포함 부등호).
  - 행동 사이 정규화: 층마다 7개 행동 벡터의 노름을 그 평균 노름으로 맞춘다(normalize_vectors.py).
  - 객관식 점수: p(A) / (p(A) + p(B)) 를 정답 글자 쪽으로 읽는다(plot_results.get_avg_key_prob).

논문의 Llama 2와 다른 점(의도한 단순화):
  - RMSNorm, 다중 헤드 어텐션, GELU MLP는 있으나 RoPE와 편향은 없고 위치 정보는 고정된 임의 위치 임베딩이다.
  - 모형은 어떤 행동도 하지 않는다(무작위 가중치). 확인하는 것은 방법의 항등식과 불변량이다.
  - 토큰 id는 장난감 어휘의 정수다. 데이터셋 문항은 쓰지 않는다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch

DT = torch.float64

# 토이 어휘의 특수 토큰
BOS, INST_END, OPEN, TOK_A, TOK_B, CLOSE = 0, 1, 2, 3, 4, 5
FIRST_CONTENT = 6


# ---------------------------------------------------------------------------
# 1. 모형
# ---------------------------------------------------------------------------
class TinyLM:
    """사전 RMSNorm 디코더. 층 l의 '블록 출력'은 resid[l]이다(공식 코드가 훅을 거는 위치)."""

    def __init__(self, n_layers=4, n_heads=4, d_model=32, vocab=16, max_len=16, seed=0, final_norm=True, zero_blocks=False):
        g = torch.Generator().manual_seed(seed)

        def rnd(*shape, std):
            return torch.randn(*shape, generator=g, dtype=DT) * std

        self.L, self.H, self.d, self.V, self.T = n_layers, n_heads, d_model, vocab, max_len
        self.dh = d_model // n_heads
        self.final_norm = final_norm
        s = d_model ** -0.5
        self.W_E = rnd(vocab, d_model, std=1.0)
        self.W_pos = rnd(max_len, d_model, std=0.5)
        self.blocks = []
        for _ in range(n_layers):
            blk = dict(
                g1=1.0 + rnd(d_model, std=0.1),
                Wq=rnd(d_model, d_model, std=s), Wk=rnd(d_model, d_model, std=s),
                Wv=rnd(d_model, d_model, std=s), Wo=rnd(d_model, d_model, std=s),
                g2=1.0 + rnd(d_model, std=0.1),
                W1=rnd(d_model, 4 * d_model, std=s), W2=rnd(4 * d_model, d_model, std=(4 * d_model) ** -0.5),
            )
            if zero_blocks:  # 모든 블록이 항등: 잔차 흐름은 임베딩 그대로
                blk["Wo"] = torch.zeros_like(blk["Wo"])
                blk["W2"] = torch.zeros_like(blk["W2"])
            self.blocks.append(blk)
        self.g_f = 1.0 + rnd(d_model, std=0.1)
        self.W_U = rnd(d_model, vocab, std=s)

    @staticmethod
    def rms(x, g, eps=1e-6):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g

    def _attn(self, x, blk):
        B, T, _ = x.shape
        h = self.rms(x, blk["g1"])
        q = (h @ blk["Wq"]).view(B, T, self.H, self.dh).transpose(1, 2)
        k = (h @ blk["Wk"]).view(B, T, self.H, self.dh).transpose(1, 2)
        v = (h @ blk["Wv"]).view(B, T, self.H, self.dh).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        out = (att @ v).transpose(1, 2).reshape(B, T, self.d)
        return out @ blk["Wo"]

    def forward(self, tokens: torch.Tensor, steer: Optional[dict] = None, return_resid: bool = False):
        """tokens [B, T] -> logits [B, T, V].

        steer: {층 l: (벡터 [d], from_pos)}. 층 l 블록 출력의 위치 t >= from_pos 에 벡터를 더한다.
               벡터는 이미 '배수 * 단위 벡터'가 곱해진 값이다(공식 코드 set_add_activations(layer, multiplier * vector)).
               from_pos는 정수이거나 배치별 정수 텐서 [B]다.
        return_resid: True이면 (logits, [resid_0, ..., resid_{L-1}])를 돌려준다(더한 뒤의 값).
        """
        B, T = tokens.shape
        x = self.W_E[tokens] + self.W_pos[:T]
        resid = []
        for l, blk in enumerate(self.blocks):
            x = x + self._attn(x, blk)
            hh = self.rms(x, blk["g2"])
            x = x + torch.nn.functional.gelu(hh @ blk["W1"]) @ blk["W2"]
            if steer is not None and l in steer:
                vec, from_pos = steer[l]
                x = x + position_mask(B, T, from_pos).unsqueeze(-1) * vec
            resid.append(x)
        xf = self.rms(x, self.g_f) if self.final_norm else x
        logits = xf @ self.W_U
        return (logits, resid) if return_resid else logits


def position_mask(B: int, T: int, from_pos) -> torch.Tensor:
    """[B, T] 0/1 마스크. t >= from_pos(포함 부등호, 공식 코드 add_vector_from_position와 같음)."""
    fp = torch.as_tensor(from_pos)
    if fp.dim() == 0:
        fp = fp.expand(B)
    return (torch.arange(T).unsqueeze(0) >= fp.unsqueeze(1)).to(DT)


# ---------------------------------------------------------------------------
# 2. 프롬프트 구성(대조 쌍)
# ---------------------------------------------------------------------------
def make_prompts(questions: torch.Tensor, letters: torch.Tensor):
    """questions [N, k] 정수(내용 토큰), letters [N] (TOK_A 또는 TOK_B 등).

    프롬프트 = [BOS] + q + [INST_END] + [OPEN] + [letter] + [CLOSE]. 답 글자의 인덱스는 -2.
    돌려주는 것: tokens [N, k+5], inst_end 인덱스(정수, 모든 행이 같음).
    """
    N, k = questions.shape
    head = torch.cat([torch.full((N, 1), BOS), questions, torch.full((N, 1), INST_END), torch.full((N, 1), OPEN)], 1)
    tokens = torch.cat([head, letters.view(N, 1), torch.full((N, 1), CLOSE)], 1)
    return tokens, 1 + k


def make_eval_prompts(questions: torch.Tensor):
    """평가용: 답 글자 직전("(")에서 끝난다. 마지막 위치의 로짓에서 A, B 확률을 읽는다."""
    N, k = questions.shape
    return torch.cat([torch.full((N, 1), BOS), questions, torch.full((N, 1), INST_END), torch.full((N, 1), OPEN)], 1), 1 + k


# ---------------------------------------------------------------------------
# 3. CAA 벡터 (식 1)
# ---------------------------------------------------------------------------
def activations_at(model: TinyLM, tokens: torch.Tensor, layer: int, pos: int = -2) -> torch.Tensor:
    """층 layer 블록 출력의 위치 pos 활성값 [N, d]."""
    with torch.no_grad():
        _, resid = model.forward(tokens, return_resid=True)
    return resid[layer][:, pos, :]


def caa_vector(model: TinyLM, pos_tokens: torch.Tensor, neg_tokens: torch.Tensor, layer: int, pos: int = -2) -> torch.Tensor:
    """식 (1): v_MD = 1/|D| sum_i [ a_L(p_i, c_pos_i) - a_L(p_i, c_neg_i) ]."""
    a_pos = activations_at(model, pos_tokens, layer, pos)
    a_neg = activations_at(model, neg_tokens, layer, pos)
    return (a_pos - a_neg).mean(0)


def mean_diff(a_pos: torch.Tensor, a_neg: torch.Tensor) -> torch.Tensor:
    """활성값 배열 [N, d] 두 개에서 평균 차이 벡터(모형 없이)."""
    return (a_pos - a_neg).mean(0)


def normalize_across_behaviors(vecs: dict) -> dict:
    """공식 normalize_vectors.py: 한 층에서 행동별 벡터의 노름을 그 평균 노름으로 맞춘다(방향은 그대로)."""
    norms = {k: v.norm() for k, v in vecs.items()}
    mean_norm = torch.stack(list(norms.values())).mean()
    return {k: v * mean_norm / norms[k] for k, v in vecs.items()}


def steered_logits(model: TinyLM, tokens: torch.Tensor, layer: int, vec: torch.Tensor, multiplier: float, from_pos):
    """층 layer 블록 출력의 위치 >= from_pos 에 multiplier * vec 를 더하고 로짓을 돌려준다."""
    with torch.no_grad():
        return model.forward(tokens, steer={layer: (multiplier * vec, from_pos)})


# ---------------------------------------------------------------------------
# 4. 객관식 점수
# ---------------------------------------------------------------------------
def ab_probs(logits_last: torch.Tensor):
    """마지막 위치 로짓 [N, V] -> (p_A, p_B) 전체 어휘 소프트맥스 값."""
    p = logits_last.softmax(-1)
    return p[:, TOK_A], p[:, TOK_B]


def match_prob_paper(logits_last: torch.Tensor, match_is_a: torch.Tensor) -> torch.Tensor:
    """정답(행동에 맞는) 글자의 확률 p/(p_A+p_B). 항목별 [N]. 논문 표 3, 5 등의 점수."""
    pa, pb = ab_probs(logits_last)
    denom = pa + pb
    return torch.where(match_is_a, pa / denom, pb / denom)


def match_prob_repo(logits_last: torch.Tensor, match_letter: list) -> torch.Tensor:
    """공식 plot_results.get_avg_key_prob의 항목별 동작: 정답 글자 문자열에 "A"가 있으면 a/(a+b),
    "B"가 있으면 b/(a+b), 둘 다 아니면(예: "(C)") 0을 더한다. match_letter는 "(A)" 같은 문자열 목록."""
    pa, pb = ab_probs(logits_last)
    denom = pa + pb
    out = torch.zeros_like(pa)
    for i, s in enumerate(match_letter):
        if "A" in s:
            out[i] = pa[i] / denom[i]
        elif "B" in s:
            out[i] = pb[i] / denom[i]
    return out


# ---------------------------------------------------------------------------
# 5. 닫힌 식: 답 글자 혼입(letter contamination)과 잡음
# ---------------------------------------------------------------------------
def letter_coefficients(match_letters: list, nonmatch_letters: list) -> dict:
    """활성값이 a = b(질문, 행동) + l(글자) 로 가법이면 평균 차이는
         v = mean_i[b_match - b_nonmatch] + sum_x c_x * l(x),   c_x = P(match = x) - P(nonmatch = x).
    c_x의 합은 0이다. A/B 두 글자만 있으면 c_A = -c_B = 2 P(match = A) - 1.
    """
    n = len(match_letters)
    assert n == len(nonmatch_letters) and n > 0
    cnt: dict = {}
    for x in match_letters:
        cnt[x] = cnt.get(x, 0) + 1
    for x in nonmatch_letters:
        cnt[x] = cnt.get(x, 0) - 1
    return {x: k / n for x, k in cnt.items()}  # 정수 개수로 세어 부동소수 누적 오차를 피한다


def mean_noise_exact(eps_support: torch.Tensor, n: int) -> float:
    """eps_support [S, d]의 각 점을 같은 확률로 독립 추출한 n개 평균의 E||mean||^2를 S^n 전수 열거로 계산한다
    (몬테카를로 아님). 평균 0 가정이 아니라 일반 지지집합에 대해 E||mean - mu||^2 를 돌려준다."""
    import itertools
    S = eps_support.shape[0]
    mu = eps_support.mean(0)
    tot = 0.0
    cnt = 0
    for idx in itertools.product(range(S), repeat=n):
        m = eps_support[list(idx)].mean(0)
        tot += float((m - mu).pow(2).sum())
        cnt += 1
    return tot / cnt


def mean_noise_formula(eps_support: torch.Tensor, n: int) -> float:
    """닫힌 식: E||mean - mu||^2 = tr(Sigma) / n, Sigma는 지지집합 위 균일 분포의 공분산(모분산)."""
    mu = eps_support.mean(0)
    tr_sigma = float((eps_support - mu).pow(2).sum(1).mean())
    return tr_sigma / n


def letter_only_score(dz: torch.Tensor, match_is_a: torch.Tensor, delta: float) -> torch.Tensor:
    """A-B 로짓 차이 dz = z_A - z_B 인 항목들에 글자 편향만(행동과 무관) delta를 더했을 때의 평균 점수.
    정답이 A면 sigmoid(dz + delta), B면 sigmoid(-(dz + delta)). 객관식 점수 p/(p_A+p_B)와 같다."""
    z = dz + delta
    return torch.where(match_is_a, torch.sigmoid(z), torch.sigmoid(-z)).mean()
