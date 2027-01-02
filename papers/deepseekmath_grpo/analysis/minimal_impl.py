"""DeepSeekMath의 GRPO(arXiv:2402.03300) 최소 구현: 학습 없이 식의 성질만 확인하는 토이.

다루는 식 (번호는 논문 v3)
  식 (3)   GRPO 목적(클립한 비율 x 이점 - beta KL, 토큰별 1/|o_i|, 그룹 평균)
  식 (4)   k3 KL 추정량 pi_ref/pi - log(pi_ref/pi) - 1
  4.1.2절  결과 감독 이점: (r_i - mean(r)) / std(r), 모든 토큰에 같은 값
  4.1.3절  과정 감독 이점: 정규화한 단계 보상의 (현재 토큰 이후 단계) 합
  식 (5)   통합 패러다임: grad J = E[ (1/|o|) sum_t GC(q, o, t) grad log pi(o_t) ]
  식 (6-21) SFT, RFT(10), Online RFT(11), DPO(12-14), PPO(15-18), GRPO(19-21)의 목적과 기울기 계수

정책은 `instructgpt/`, `dpo/`와 같은 표 형태입니다.
  (a) 길이 3, 어휘 3의 마르코프 표 theta[V+1, V]: 시퀀스 27개를 전수 열거해 기댓값과 기울기를 표본 없이 정확히 계산
  (b) 같은 표에 종료 토큰(0)을 두어 길이가 1-3으로 달라지는 잎 15개 (길이 정규화 편향 확인용)
  (c) 답 클래스 수준의 소프트맥스 표 (Maj@K와 Pass@K를 정확한 합으로 계산)
갱신은 한 스텝, 많아야 10스텝이고 분포 수렴을 보는 학습은 하지 않습니다.
"""
from __future__ import annotations

import math
from itertools import product

import numpy as np
import torch
from torch.nn import functional as F

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------------------
# 0. 정책 표와 잎 (길이가 달라질 수 있는 시퀀스)
# ---------------------------------------------------------------------------
def all_sequences(V: int = 3, T: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """길이가 모두 T인 V**T개 시퀀스와 길이 텐서."""
    seqs = torch.tensor(list(product(range(V), repeat=T)))
    return seqs, torch.full((seqs.shape[0],), T)


def eos_leaves(V: int = 3, T: int = 3, eos: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """종료 토큰 eos를 처음 내거나 길이 T에 닿으면 끝나는 잎 전체. 모자란 자리는 eos로 채움(마스크로 무시).

    V = 3, T = 3, eos = 0이면 잎이 15개: 길이 1이 1개, 길이 2가 2개, 길이 3이 12개.
    """
    leaves, lens = [], []

    def rec(prefix):
        if (prefix and prefix[-1] == eos) or len(prefix) == T:
            leaves.append(prefix + [eos] * (T - len(prefix)))
            lens.append(len(prefix))
            return
        for v in range(V):
            rec(prefix + [v])

    rec([])
    return torch.tensor(leaves), torch.tensor(lens)


def _mask(lengths: torch.Tensor, T: int) -> torch.Tensor:
    return (torch.arange(T)[None, :] < lengths[:, None]).to(torch.get_default_dtype())


def token_logprobs(theta: torch.Tensor, seqs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """theta: [V+1, V] (마지막 행이 시작 상태). 반환 [N, T] 토큰별 log pi(o_t | o_{t-1}), 길이 밖은 0."""
    V = theta.shape[1]
    logp = F.log_softmax(theta, dim=-1)
    prev = torch.cat([torch.full((seqs.shape[0], 1), V), seqs[:, :-1]], dim=1)
    return logp[prev, seqs] * _mask(lengths, seqs.shape[1])


def seq_logprobs(theta, seqs, lengths):
    return token_logprobs(theta, seqs, lengths).sum(-1)


def seq_jacobian(theta: torch.Tensor, seqs, lengths) -> torch.Tensor:
    """[N, P]: 시퀀스마다 grad_theta log pi(o). 표본 기울기의 재료(가중치 갱신 아님)."""
    th = theta.detach().clone().requires_grad_(True)
    lp = seq_logprobs(th, seqs, lengths)
    rows = [torch.autograd.grad(lp[i], th, retain_graph=True)[0].reshape(-1) for i in range(lp.shape[0])]
    return torch.stack(rows)


def token_jacobian(theta: torch.Tensor, seqs, lengths) -> torch.Tensor:
    """[N, T, P]: grad_theta log pi(o_t | o_<t)."""
    th = theta.detach().clone().requires_grad_(True)
    lp = token_logprobs(th, seqs, lengths)
    N, T = lp.shape
    out = torch.zeros(N, T, th.numel())
    for i in range(N):
        for t in range(int(lengths[i])):
            out[i, t] = torch.autograd.grad(lp[i, t], th, retain_graph=True)[0].reshape(-1)
    return out


def seq_probs(theta, seqs, lengths):
    return seq_logprobs(theta, seqs, lengths).exp()


# ---------------------------------------------------------------------------
# 1. 이점 (4.1.2절, 4.1.3절)
# ---------------------------------------------------------------------------
def group_advantage(r: torch.Tensor, ddof: int = 0, std: bool = True) -> torch.Tensor:
    """결과 감독 이점 (r_i - mean) / std. r: [..., G]. 표준편차가 0인 그룹(전부 같은 보상)은 이점 0.

    논문은 std의 자유도 보정을 적지 않는다. ddof = 0은 모집단, 1은 표본(torch 기본) 표준편차.
    std = False면 평균만 빼는 판(Dr. GRPO가 지적한 표준편차 나눔을 뺀 형태).
    """
    c = r - r.mean(-1, keepdim=True)
    if not std:
        return c
    s = r.std(-1, correction=ddof, keepdim=True)
    return torch.where(s > 0, c / s.clamp_min(1e-300), torch.zeros_like(c))


def binary_advantage_values(K: int, G: int, ddof: int = 0) -> tuple[float, float]:
    """이진 보상에서 K개가 맞은 그룹의 (정답 이점, 오답 이점) 닫힌 식. 0 < K < G."""
    f = math.sqrt((G - 1) / G) if ddof == 1 else 1.0
    return f * math.sqrt((G - K) / K), -f * math.sqrt(K / (G - K))


def binomial_pmf(G: int, p: torch.Tensor) -> torch.Tensor:
    """[..., G+1]: K ~ Bin(G, p)의 질량."""
    K = torch.arange(G + 1)
    logc = torch.lgamma(torch.tensor(G + 1.0)) - torch.lgamma(K + 1.0) - torch.lgamma(G - K + 1.0)
    p = p.unsqueeze(-1)
    return torch.exp(logc + K * torch.log(p) + (G - K) * torch.log1p(-p))


def grpo_scale_factor(p: torch.Tensor, G: int, ddof: int = 0, std: bool = True) -> torch.Tensor:
    """이진 보상에서 GRPO(길이 정규화 없음)의 기대 기울기 = c(p, G) * grad p 의 c.

    std = False(평균만 뺌): c = (G - 1) / G.
    std = True: c = f * E_K[sqrt(K (G - K))] / (G p (1 - p)), K ~ Bin(G, p), f = sqrt((G-1)/G) (ddof = 1) 또는 1.
    유도는 03 §2. 큰 G에서 c -> 1 / sqrt(p (1 - p)).
    """
    if not std:
        return torch.full_like(p, (G - 1) / G)
    K = torch.arange(G + 1, dtype=p.dtype)
    e = (binomial_pmf(G, p) * torch.sqrt(K * (G - K))).sum(-1)
    f = math.sqrt((G - 1) / G) if ddof == 1 else 1.0
    return f * e / (G * p * (1 - p))


def process_advantages(step_rewards, step_ends, lengths, T: int, ddof: int = 0) -> torch.Tensor:
    """4.1.3절: 그룹의 모든 단계 보상을 (평균, 표준편차)로 정규화하고, 토큰 t의 이점은 t 이후에 끝나는 단계의 정규화 보상 합.

    step_rewards[i][j], step_ends[i][j]: 출력 i의 j번째 단계 보상과 끝 토큰 위치(1부터). 반환 [G, T] (길이 밖은 0).
    """
    flat = torch.tensor([x for row in step_rewards for x in row])
    mean, std = flat.mean(), flat.std(correction=ddof)
    G = len(step_rewards)
    A = torch.zeros(G, T)
    for i in range(G):
        for t in range(1, int(lengths[i]) + 1):
            A[i, t - 1] = sum(((r - mean) / std) if std > 0 else 0.0 for r, e in zip(step_rewards[i], step_ends[i]) if e >= t)
    return A


# ---------------------------------------------------------------------------
# 2. KL 추정량 (식 4)
# ---------------------------------------------------------------------------
def k1(logp, logref):
    """log(pi / pi_ref): KL(pi||ref)의 불편 추정량이지만 음수가 나온다."""
    return logp - logref


def k2(logp, logref):
    return 0.5 * (logp - logref) ** 2


def k3(logp, logref):
    """식 (4): pi_ref/pi - log(pi_ref/pi) - 1 (항상 0 이상)."""
    d = logref - logp
    return torch.exp(d) - d - 1.0


def exact_seq_kl(theta, ref, seqs, lengths, reverse: bool = False):
    """시퀀스 수준 KL(pi||ref) (reverse면 KL(ref||pi)) 정확한 합."""
    lp, lr = seq_logprobs(theta, seqs, lengths), seq_logprobs(ref, seqs, lengths)
    return (lr.exp() * (lr - lp)).sum() if reverse else (lp.exp() * (lp - lr)).sum()


def expected_seq_estimator(theta, ref, seqs, lengths, est, length_norm: bool = False):
    """o ~ pi에 대해 sum_t est(token)의 정확한 기댓값(전수 합). theta의 기울기는 흐르지 않게 표본 분포는 detach."""
    tp = token_logprobs(theta, seqs, lengths)
    tr = token_logprobs(ref, seqs, lengths)
    m = _mask(lengths, seqs.shape[1])
    per = (est(tp, tr) * m).sum(-1)
    if length_norm:
        per = per / lengths
    w = seq_probs(theta.detach(), seqs, lengths)
    return (w * per).sum()


def estimator_variance(theta, ref, seqs, lengths, est):
    """o ~ pi에서 시퀀스 합 추정량의 정확한 분산."""
    tp, tr = token_logprobs(theta, seqs, lengths), token_logprobs(ref, seqs, lengths)
    per = (est(tp, tr) * _mask(lengths, seqs.shape[1])).sum(-1)
    w = seq_probs(theta, seqs, lengths)
    mu = (w * per).sum()
    return (w * (per - mu) ** 2).sum()


def prefix_fixed_token_kl(theta_old, theta, ref, seqs, lengths, forward: bool):
    """sum_o pi_old(o) sum_t KL(다음 토큰 분포): 접두사 분포는 theta_old로 고정하고 다음 토큰 분포만 theta로 바꾼 토큰별 KL.

    forward=False: KL(ref || pi_theta) (역방향), True: KL(pi_theta || ref). k3(표본은 pi_old)의 기대 기울기가 어느 쪽인지 가르는 데 쓴다.
    """
    V_ = theta.shape[1]
    lp, lr = torch.log_softmax(theta, -1), torch.log_softmax(ref, -1)
    prev = torch.cat([torch.full((seqs.shape[0], 1), V_), seqs[:, :-1]], 1)
    rows_p, rows_r = lp[prev], lr[prev]  # [N, T, V]
    kl = (rows_p.exp() * (rows_p - rows_r)).sum(-1) if forward else (rows_r.exp() * (rows_r - rows_p)).sum(-1)
    w = seq_probs(theta_old, seqs, lengths)
    return (w * (kl * _mask(lengths, seqs.shape[1])).sum(-1)).sum()


# ---------------------------------------------------------------------------
# 3. GRPO 목적 (식 3, 19)과 한 그룹의 기울기
# ---------------------------------------------------------------------------
def grpo_objective(theta, theta_old, ref, seqs, lengths, idx, A_tok, eps, beta, length_norm=True):
    """식 (3): 그룹 idx(길이 G)의 J. A_tok: [G, T] 토큰별 이점(상수 취급). min(비율 A, clip(비율) A) - beta k3."""
    s, ln = seqs[idx], lengths[idx]
    m = _mask(ln, seqs.shape[1])
    lp = token_logprobs(theta, s, ln)
    lo = token_logprobs(theta_old, s, ln).detach()
    lr = token_logprobs(ref, s, ln).detach()
    ratio = torch.exp(lp - lo)
    a = ratio * A_tok
    b = torch.clamp(ratio, 1 - eps, 1 + eps) * A_tok
    surr = torch.where(a <= b, a, b)
    per = ((surr - beta * k3(lp, lr)) * m).sum(-1)
    if length_norm:
        per = per / ln
    return per.mean()


def grpo_gc(theta, ref, seqs, lengths, idx, A_tok, beta):
    """식 (21): GC = A_hat + beta (pi_ref/pi - 1). [G, T] (길이 밖은 0)."""
    s, ln = seqs[idx], lengths[idx]
    lp, lr = token_logprobs(theta, s, ln), token_logprobs(ref, s, ln)
    return (A_tok + beta * (torch.exp(lr - lp) - 1.0)) * _mask(ln, seqs.shape[1])


def unified_group_grad(theta, seqs, lengths, idx, GC, Jtok, length_norm=True):
    """식 (5)/(20) 형태: (1/G) sum_i (1/|o_i|) sum_t GC[i,t] grad log pi(o_it). Jtok: token_jacobian 결과 [N,T,P]."""
    ln = lengths[idx].to(torch.get_default_dtype())
    scale = (1.0 / ln) if length_norm else torch.ones_like(ln)
    g = torch.einsum("it,itp->p", GC * scale[:, None], Jtok[idx])
    return g / idx.shape[0]


# ---------------------------------------------------------------------------
# 4. 표본 그룹 전수 열거: 기대 기울기와 정확한 분산
# ---------------------------------------------------------------------------
def enumerate_groups(N: int, G: int) -> torch.Tensor:
    """N개 잎에서 G개를 복원 추출하는 모든 순서 있는 그룹 [N**G, G]."""
    if G == 1:
        return torch.arange(N).unsqueeze(1)
    return torch.cartesian_prod(*[torch.arange(N)] * G)


def outcome_adv_tok(idx, reward, T, ddof=0, std=True):
    """idx [M, G]의 결과 감독 이점을 토큰에 복제한 [M, G, T]."""
    A = group_advantage(reward[idx], ddof=ddof, std=std)
    return A.unsqueeze(-1).expand(-1, -1, T)


def expected_group_gradient(theta, seqs, lengths, G, adv_tok_fn, length_norm=True, Jtok=None):
    """식 (20)의 E_{o_1..o_G ~ pi}[ (1/G) sum_i (1/|o_i|) sum_t A_it grad log pi(o_it) ]의 정확한 값 (KL 항 없음).

    adv_tok_fn(idx[M, G]) -> [M, G, T]. 반환 (기울기 [P], 계수 coef [N, T]).
    """
    N, T = seqs.shape
    if Jtok is None:
        Jtok = token_jacobian(theta, seqs, lengths)
    probs = seq_probs(theta, seqs, lengths)
    idx = enumerate_groups(N, G)
    pw = probs[idx].prod(-1)  # [M]
    A = adv_tok_fn(idx) * _mask(lengths, T)[idx]  # [M, G, T]
    ln = lengths[idx].to(torch.get_default_dtype())
    w = pw[:, None, None] * A / G
    if length_norm:
        w = w / ln[:, :, None]
    tok = torch.arange(T).expand(idx.shape[0], G, T)
    flat = (idx.unsqueeze(-1) * T + tok).reshape(-1)
    coef = torch.zeros(N * T).scatter_add_(0, flat, w.reshape(-1)).reshape(N, T)
    return torch.einsum("nt,ntp->p", coef, Jtok), coef


def group_gradient_moments(theta, seqs, lengths, G, adv_tok_fn, length_norm=True, Jtok=None):
    """표본 기울기 g(o_1..o_G)의 정확한 평균과 총분산(trace of covariance)."""
    N, T = seqs.shape
    if Jtok is None:
        Jtok = token_jacobian(theta, seqs, lengths)
    probs = seq_probs(theta, seqs, lengths)
    idx = enumerate_groups(N, G)
    pw = probs[idx].prod(-1)
    A = adv_tok_fn(idx) * _mask(lengths, T)[idx]
    ln = lengths[idx].to(torch.get_default_dtype())
    sc = A / G
    if length_norm:
        sc = sc / ln[:, :, None]
    g = torch.zeros(idx.shape[0], Jtok.shape[-1])
    for i in range(G):
        for t in range(T):
            g += sc[:, i, t][:, None] * Jtok[idx[:, i], t, :]
    mean = (pw[:, None] * g).sum(0)
    second = (pw * (g**2).sum(-1)).sum()
    return mean, second - (mean**2).sum()


def true_policy_gradient(theta, seqs, lengths, reward):
    """grad E_pi[r] = sum_o pi(o) r(o) grad log pi(o) (정확한 합, 길이 정규화 없음)."""
    th = theta.detach().clone().requires_grad_(True)
    p = seq_probs(th, seqs, lengths)
    (g,) = torch.autograd.grad((p * reward).sum(), th)
    return g.reshape(-1)


def cosine(a, b):
    return (a @ b / (a.norm() * b.norm())).item()


# ---------------------------------------------------------------------------
# 5. 통합 패러다임 (5.2.1절, 식 5-21): 방법별 목적과 기울기 계수
# ---------------------------------------------------------------------------
def objective_sft(theta, seqs, lengths, p_data):
    """식 (6): E_{o ~ P_sft}[ (1/|o|) sum_t log pi(o_t) ]. GC = 1."""
    return (p_data * token_logprobs(theta, seqs, lengths).sum(-1) / lengths).sum()


def objective_rft(theta, seqs, lengths, p_sample, correct):
    """식 (8): E_{o ~ pi_sft}[ I(o) (1/|o|) sum_t log pi(o_t) ]. GC = I(o) (식 10). Online RFT는 p_sample을 현재 정책으로 둔 같은 식(식 11)."""
    return (p_sample * correct * token_logprobs(theta, seqs, lengths).sum(-1) / lengths).sum()


def dpo_seq_score(theta, ref, seqs, lengths):
    """식 (12)의 안쪽 (1/|o|) sum_t log(pi/pi_ref)."""
    return (token_logprobs(theta, seqs, lengths) - token_logprobs(ref, seqs, lengths)).sum(-1) / lengths


def objective_dpo(theta, ref, seqs, lengths, pair_w, beta):
    """식 (12): pair_w[a, b] = 쌍 (o+ = a, o- = b)의 확률. sum w log sigma(beta (l_a - l_b)), l = 길이 정규화한 로그 비율."""
    l = dpo_seq_score(theta, ref, seqs, lengths)
    return (pair_w * F.logsigmoid(beta * (l.unsqueeze(1) - l.unsqueeze(0)))).sum()


def gc_dpo_sequence_level(theta, ref, seqs, lengths, beta):
    """[N, N]: 올바른 기울기 계수 sigma(beta l_b - beta l_a) (쌍 (a, b)). 길이 정규화한 시퀀스 수준 양이다."""
    l = dpo_seq_score(theta, ref, seqs, lengths)
    return torch.sigmoid(beta * (l.unsqueeze(0) - l.unsqueeze(1)))


def gc_dpo_tokenwise_as_printed(theta, ref, seqs, lengths, beta, t):
    """식 (14)를 글자 그대로 읽은 판: 위치 t의 토큰 하나의 로그 비율만 쓴다. [N, N] (쌍 (a, b), 길이가 모두 T일 때만 정의)."""
    d = token_logprobs(theta, seqs, lengths)[:, t] - token_logprobs(ref, seqs, lengths)[:, t]
    return torch.sigmoid(beta * (d.unsqueeze(0) - d.unsqueeze(1)))


def dpo_grad_unified(theta, ref, seqs, lengths, pair_w, GC, Jtok):
    """식 (13): sum_{a,b} w_ab GC_ab [ (1/|a|) sum_t grad log pi(a_t) - (1/|b|) sum_t grad log pi(b_t) ]. GC는 t에 무관한 [N, N]."""
    seqgrad = Jtok.sum(1) / lengths[:, None]  # [N, P]
    c = (pair_w * GC).sum(1) - (pair_w * GC).sum(0)  # a 쪽은 +, b 쪽은 -
    return c @ seqgrad


def objective_ppo(theta, theta_old, seqs, lengths, p_old, A_tok, eps=None):
    """식 (15)(eps 있음) 또는 식 (16)(eps 없음, 클립 제거): E_{o ~ pi_old}[(1/|o|) sum_t min(비율 A, clip(비율) A)]."""
    m = _mask(lengths, seqs.shape[1])
    ratio = torch.exp(token_logprobs(theta, seqs, lengths) - token_logprobs(theta_old, seqs, lengths).detach())
    if eps is None:
        surr = ratio * A_tok
    else:
        a = ratio * A_tok
        b = torch.clamp(ratio, 1 - eps, 1 + eps) * A_tok
        surr = torch.where(a <= b, a, b)
    return (p_old * (surr * m).sum(-1) / lengths).sum()


def unified_expected_grad(theta, seqs, lengths, weights, GC, Jtok):
    """식 (5): sum_o w(o) (1/|o|) sum_t GC[o, t] grad log pi(o_t). weights: 자료원 분포, GC: [N, T]."""
    return torch.einsum("nt,ntp->p", (weights / lengths)[:, None] * GC * _mask(lengths, seqs.shape[1]), Jtok)


def ascent_steps(theta0, grad_fn, lr, steps=1):
    """목적 J의 기울기 상승. grad_fn(theta) -> theta와 같은 모양의 기울기. steps <= 10."""
    assert steps <= 10
    th = theta0.detach().clone()
    for _ in range(steps):
        th = th + lr * grad_fn(th).reshape(th.shape)
    return th


# ---------------------------------------------------------------------------
# 6. 답 클래스 수준: Maj@K와 Pass@K의 정확한 값 (그림 7의 토이)
# ---------------------------------------------------------------------------
def pass_at_k(p, K):
    """1 - (1 - p)^K. p: 정답 클래스 확률."""
    return 1 - (1 - p) ** K


_COMP_CACHE: dict = {}


def _compositions(K: int, C: int) -> torch.Tensor:
    key = (K, C)
    if key not in _COMP_CACHE:
        if C == 2:
            rows = [(a, K - a) for a in range(K + 1)]
        elif C == 3:
            rows = [(a, b, K - a - b) for a in range(K + 1) for b in range(K + 1 - a)]
        elif C == 4:
            rows = [(a, b, c, K - a - b - c) for a in range(K + 1) for b in range(K + 1 - a) for c in range(K + 1 - a - b)]
        else:
            raise ValueError("C는 2, 3, 4만 지원")
        _COMP_CACHE[key] = torch.tensor(rows)
    return _COMP_CACHE[key]


def maj_at_k(probs: torch.Tensor, K: int, correct: int = 0) -> torch.Tensor:
    """답 클래스 분포 probs [..., C]에서 K개를 독립으로 뽑아 다수결이 correct일 확률. 최빈값 동률은 균등하게 나눔(정확한 다항 합)."""
    C = probs.shape[-1]
    n = _compositions(K, C).to(torch.get_default_dtype())  # [S, C]
    logc = torch.lgamma(torch.tensor(K + 1.0)) - torch.lgamma(n + 1).sum(-1)
    mx = n.max(-1, keepdim=True).values
    top = (n == mx).to(n.dtype)
    share = top[:, correct] / top.sum(-1)  # [S]
    logpmf = logc + torch.einsum("sc,...c->...s", n, torch.log(probs))
    return (torch.exp(logpmf) * share).sum(-1)


def class_grpo_step(z: torch.Tensor, G: int, lr: float, ddof: int = 0, std: bool = True) -> torch.Tensor:
    """답 클래스 소프트맥스 표 z[..., C] (클래스 0이 정답, 보상 = 정답 여부)에 GRPO 기대 기울기 한 스텝.

    기대 기울기는 c(p, G) grad_z p, grad_z p = p (e_0 - pi) (길이 정규화 없음, KL 없음)."""
    pi = F.softmax(z, -1)
    p = pi[..., 0]
    e0 = torch.zeros_like(pi)
    e0[..., 0] = 1.0
    c = grpo_scale_factor(p, G, ddof=ddof, std=std)
    return z + lr * (c * p).unsqueeze(-1) * (e0 - pi)


# ---------------------------------------------------------------------------
# 7. 평가 통계 보조 (닫힌 식만: Wilson 구간, 두 비율 z, 정확한 McNemar의 최악 범위)
# ---------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson 점수 구간."""
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def two_prop_z_p(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """두 독립 비율의 합동 z 검정. (z, 양측 p)."""
    p1, p2, pp = k1 / n1, k2 / n2, (k1 + k2) / (n1 + n2)
    se = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    z = (p2 - p1) / se
    return z, math.erfc(abs(z) / math.sqrt(2))


def exact_binom_two_sided(b: int, c: int) -> float:
    """정확한 McNemar(부호 검정): b + c 번 중 b가 나올 양측 p (p = 1/2)."""
    n = b + c
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_worst_case_p(x1: int, x2: int, n: int) -> tuple[float, int, int]:
    """두 모델의 정답 수 x1 < x2와 문항 수 n만 알 때, 문항 단위 짝 검정의 p가 가장 커지는(가장 불리한) 불일치 구성.

    둘 다 맞힌 문항 수를 가능한 최소 max(0, x1 + x2 - n)로 두면 불일치가 최대이고, (b, c)는 (x2 전용, x1 전용).
    반환 (p, b, c).
    """
    both = max(0, x1 + x2 - n)
    c = x1 - both
    b = x2 - both
    return exact_binom_two_sided(b, c), b, c
