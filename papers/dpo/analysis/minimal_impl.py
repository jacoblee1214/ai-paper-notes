"""DPO (arXiv:2305.18290) 최소 구현: 학습 없이 식의 성질만 확인하는 토이.

다루는 식 (번호는 논문 v3)
  식 (3)   KL 제약 보상 최대화 J(pi) = E_pi[r] - beta KL(pi || pi_ref)
  식 (4)   최적해 pi_r = pi_ref exp(r / beta) / Z(x)
  식 (5)   r = beta log(pi_r / pi_ref) + beta log Z(x)
  식 (6)   최적 정책 아래의 선호 확률 (분배 함수가 약분됨)
  식 (7)   DPO 손실
  식 (8,9) 투영 f(r) = r - beta log Z, 그리고 정리 1의 정규화 조건
  식 (10)  5.2절의 actor-critic 목적(정규화 항 포함)
  식 (20)  Plackett-Luce 판 DPO 손실

정책은 두 가지 표 형태로 둡니다. 어휘 V, 길이 T라서 시퀀스가 V**T개뿐이고 전수 열거하므로
기댓값과 기울기를 표본 추출 없이 정확히 계산합니다.
  (a) 시퀀스 수준 표: 시퀀스마다 로짓 z[y] (분포 전체를 표현, 정리 1의 "모든 분포" 가정에 해당)
  (b) 마르코프 표: theta[V+1, V] (InstructGPT 분석의 토이와 같음, 분포의 일부만 표현)
갱신은 한 스텝, 많아야 10스텝입니다.
"""
from __future__ import annotations

import math
from itertools import permutations, product

import torch
from torch.nn import functional as F

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------------------
# 0. 정책 표 (InstructGPT 분석의 minimal_impl과 같은 표기)
# ---------------------------------------------------------------------------
def all_sequences(V: int, T: int) -> torch.Tensor:
    return torch.tensor(list(product(range(V), repeat=T)))


def token_logprobs(theta: torch.Tensor, seqs: torch.Tensor) -> torch.Tensor:
    """(b) 마르코프 표. theta: [V+1, V] (마지막 행이 시작 상태). 반환 [N, T] 토큰별 log pi(y_t | y_{t-1})."""
    V = theta.shape[1]
    logp = F.log_softmax(theta, dim=-1)
    prev = torch.cat([torch.full((seqs.shape[0], 1), V), seqs[:, :-1]], dim=1)
    return logp[prev, seqs]


def seq_logprobs(theta: torch.Tensor, seqs: torch.Tensor) -> torch.Tensor:
    return token_logprobs(theta, seqs).sum(-1)


def kl(logp: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """KL(p || q) = sum p (log p - log q), 마지막 차원에 대해."""
    return (logp.exp() * (logp - logq)).sum(-1)


# ---------------------------------------------------------------------------
# 1. DPO 손실 (식 7, 부록 B의 코드)
# ---------------------------------------------------------------------------
def dpo_loss(pi_logps, ref_logps, yw_idxs, yl_idxs, beta):
    """논문 부록 B의 dpo_loss와 같은 계산. pi_logps, ref_logps: [B] 시퀀스 로그 확률. 반환 (손실 [T], 보상 [B])."""
    pi_logratios = pi_logps[yw_idxs] - pi_logps[yl_idxs]
    ref_logratios = ref_logps[yw_idxs] - ref_logps[yl_idxs]
    losses = -F.logsigmoid(beta * (pi_logratios - ref_logratios))
    rewards = beta * (pi_logps - ref_logps).detach()
    return losses, rewards


def dpo_margin(pi_w, pi_l, ref_w, ref_l, beta):
    """암묵 보상의 차이 r_hat(y_w) - r_hat(y_l) = beta[(log pi_w - log ref_w) - (log pi_l - log ref_l)]."""
    return beta * ((pi_w - ref_w) - (pi_l - ref_l))


def dpo_loss_label_smoothing(margin, eps):
    """저자 공개 코드의 label_smoothing(conservative DPO): -(1-eps) log s(m) - eps log s(-m)."""
    return -F.logsigmoid(margin) * (1 - eps) - F.logsigmoid(-margin) * eps


def ipo_loss(margin_over_beta, beta):
    """저자 공개 코드의 ipo 분기: (h - 1/(2 beta))^2, h = 로그 비율의 차 (beta를 곱하기 전)."""
    return (margin_over_beta - 1.0 / (2 * beta)) ** 2


def dpo_grad_closed_form(theta, ref_theta, seqs, w, l, beta):
    """4절과 부록 A.4의 기울기 식을 손으로 쓴 것(마르코프 표 theta에 대해, 쌍 하나).

    grad L = - beta * sigma(r_hat_l - r_hat_w) * (grad log pi(y_w) - grad log pi(y_l))
    grad log pi(y) 는 시퀀스마다 autograd 한 번으로 얻는다(가중치 갱신 아님).
    """
    th = theta.detach().clone().requires_grad_(True)
    lp = seq_logprobs(th, seqs)
    (gw,) = torch.autograd.grad(lp[w], th, retain_graph=True)
    (gl,) = torch.autograd.grad(lp[l], th)
    with torch.no_grad():
        ref = seq_logprobs(ref_theta, seqs)
        cur = seq_logprobs(theta, seqs)
        m = dpo_margin(cur[w], cur[l], ref[w], ref[l], beta)
        weight = torch.sigmoid(-m)  # = sigma(r_hat_l - r_hat_w)
    return -beta * weight * (gw - gl)


def dpo_grad_as_printed_in_appendix_a4(theta, ref_theta, seqs, w, l, beta):
    """v3 부록 A.4의 마지막 식을 글자 그대로 옮긴 것: -beta * sigma(r_hat_w - r_hat_l) * (grad log pi_w - grad log pi_l).

    4절 본문과 식 (7)의 올바른 기울기는 가중이 sigma(r_hat_l - r_hat_w)다(dpo_grad_closed_form). 마진이 0이면 둘이 같다.
    """
    th = theta.detach().clone().requires_grad_(True)
    lp = seq_logprobs(th, seqs)
    (gw,) = torch.autograd.grad(lp[w], th, retain_graph=True)
    (gl,) = torch.autograd.grad(lp[l], th)
    with torch.no_grad():
        ref = seq_logprobs(ref_theta, seqs)
        cur = seq_logprobs(theta, seqs)
        mg = dpo_margin(cur[w], cur[l], ref[w], ref[l], beta)
    return -beta * torch.sigmoid(mg) * (gw - gl)


def dpo_grad_logits_closed_form(z, ref_logp, w, l, beta):
    """(a) 시퀀스 수준 표에서 쌍 하나의 기울기: -beta sigma(-m) (e_w - e_l)."""
    logp = F.log_softmax(z, -1)
    m = dpo_margin(logp[w], logp[l], ref_logp[w], ref_logp[l], beta)
    g = torch.zeros_like(z)
    g[w] = -beta * torch.sigmoid(-m)
    g[l] = beta * torch.sigmoid(-m)
    return g


def gradient_steps(theta0, loss_fn, lr, steps=1):
    """loss_fn(theta) 최소화의 경사 하강. steps <= 10."""
    assert steps <= 10
    th = theta0.detach().clone()
    for _ in range(steps):
        th.requires_grad_(True)
        (g,) = torch.autograd.grad(loss_fn(th), th)
        th = (th - lr * g).detach()
    return th


# ---------------------------------------------------------------------------
# 2. 최적 정책과 재매개화 (식 4, 5, 6, 8, 9). 마지막 차원이 시퀀스, 앞 차원이 프롬프트.
# ---------------------------------------------------------------------------
def log_partition(ref_logp, r, beta):
    """log Z(x) = log sum_y pi_ref(y|x) exp(r(x,y)/beta). [..., N] -> [...]."""
    return torch.logsumexp(ref_logp + r / beta, dim=-1)


def optimal_logp(ref_logp, r, beta):
    """식 (4)의 로그: log pi_r = log pi_ref + r/beta - log Z."""
    return ref_logp + r / beta - log_partition(ref_logp, r, beta).unsqueeze(-1)


def implicit_reward(logp, ref_logp, beta):
    """식 (5)에서 분배 함수를 뗀 r_hat = beta log(pi/pi_ref)."""
    return beta * (logp - ref_logp)


def project_reward(r, ref_logp, beta):
    """식 (8): f(r) = r - beta log Z. 정리 1이 고르는 (식 9를 만족하는) 대표 보상."""
    return r - beta * log_partition(ref_logp, r, beta).unsqueeze(-1)


def bt_prob(r):
    """식 (1): r [..., N]에서 p*(y1 > y2) = sigma(r1 - r2), [..., N, N]."""
    return torch.sigmoid(r.unsqueeze(-1) - r.unsqueeze(-2))


def pref_prob_from_policy(logp, ref_logp, beta):
    """식 (6): 정책 logp만으로 쓴 선호 확률 1 / (1 + exp(beta log(pi2/ref2) - beta log(pi1/ref1)))."""
    rh = implicit_reward(logp, ref_logp, beta)
    return 1.0 / (1.0 + torch.exp(rh.unsqueeze(-2) - rh.unsqueeze(-1)))


def rlhf_objective(z, ref_logp, r, beta):
    """식 (3): J(pi) = E_pi[r] - beta KL(pi || pi_ref), 시퀀스 수준 표 z, 프롬프트마다 정확한 합."""
    logp = F.log_softmax(z, -1)
    return (logp.exp() * r).sum(-1) - beta * kl(logp, ref_logp)


def rlhf_grad_logits(z, ref_logp, r, beta):
    """J의 z에 대한 기울기(손으로 유도): pi_k (g_k - J), g_k = r_k - beta(log pi_k - log ref_k)."""
    logp = F.log_softmax(z, -1)
    g = r - beta * (logp - ref_logp)
    J = (logp.exp() * g).sum(-1, keepdim=True)
    return logp.exp() * (g - J)


def actor_critic_objective(z, ref_logp, r, beta):
    """식 (10): E_pi[ r - beta log Z - beta log(pi / pi_ref) ] = J - beta log Z = -beta KL(pi || pi*)."""
    logp = F.log_softmax(z, -1)
    return (logp.exp() * (r - beta * (logp - ref_logp))).sum(-1) - beta * log_partition(ref_logp, r, beta)


# ---------------------------------------------------------------------------
# 3. 모집단 DPO 손실: 쌍 분포 mu와 BT 라벨 확률 p*에 대한 기댓값 (표본 없음)
# ---------------------------------------------------------------------------
def pair_weights(probs, exclude_diag=True):
    """(y1, y2) 쌍 가중. probs [N]이면 y1, y2가 독립으로 probs를 따름(저자 절차: 두 응답을 pi_ref에서 뽑음)."""
    mu = probs.unsqueeze(-1) * probs.unsqueeze(-2)
    if exclude_diag:
        mu = mu * (1 - torch.eye(probs.shape[-1]))
    return mu / mu.sum()


def population_dpo_loss(z, ref_logp, r, beta, mu):
    """z, ref_logp, r: [P, N]. 반환 프롬프트 평균의 E_{(y1,y2)~mu} E_{label~BT(r)} [-log sigma(+-D)].

    D = r_hat(y1) - r_hat(y2). 라벨이 y1 > y2일 확률이 p*(y1 > y2)이므로 교차 엔트로피가 된다.
    """
    logp = F.log_softmax(z, -1)
    rh = implicit_reward(logp, ref_logp, beta)
    D = rh.unsqueeze(-1) - rh.unsqueeze(-2)
    p = bt_prob(r)
    ce = -(p * F.logsigmoid(D) + (1 - p) * F.logsigmoid(-D))
    return (mu * ce).sum((-1, -2)).mean()


def population_entropy_floor(r, mu):
    """population_dpo_loss의 하한 = E_mu[H(p*)] (D = r1 - r2일 때 도달)."""
    p = bt_prob(r)
    H = -(p * torch.log(p) + (1 - p) * torch.log(1 - p))
    return (mu * H).sum((-1, -2)).mean()


def population_dpo_grad_logits(z, ref_logp, r, beta, mu):
    """population_dpo_loss의 z에 대한 기울기(손으로 유도, 프롬프트 평균 포함): 2 beta sum_y' mu(y,y') (sigma(D) - p*) / P.

    mu가 대칭이라는 조건을 쓴다.
    """
    P = z.shape[0]
    logp = F.log_softmax(z, -1)
    rh = implicit_reward(logp, ref_logp, beta)
    D = rh.unsqueeze(-1) - rh.unsqueeze(-2)
    resid = torch.sigmoid(D) - bt_prob(r)
    return 2 * beta * (mu * resid).sum(-1) / P


# ---------------------------------------------------------------------------
# 4. Plackett-Luce 판 (식 18-20)
# ---------------------------------------------------------------------------
def pl_logprob(r_ordered):
    """식 (18)의 로그. r_ordered[k] = 순위 k번째 응답의 보상(1등이 앞). sum_k [r_k - logsumexp_{j>=k} r_j]."""
    K = r_ordered.shape[0]
    return sum(r_ordered[k] - torch.logsumexp(r_ordered[k:], 0) for k in range(K))


def dpo_pl_loss(logp, ref_logp, order, beta):
    """식 (20): 같은 프롬프트의 K개 응답 로그 확률과 순위(order[k] = k번째로 좋은 응답의 인덱스)."""
    r = implicit_reward(logp, ref_logp, beta)[list(order)]
    return -pl_logprob(r)


def pl_all_permutation_probs(r):
    return torch.stack([pl_logprob(r[list(p)]).exp() for p in permutations(range(r.shape[0]))])


# ---------------------------------------------------------------------------
# 5. REINFORCE 표본 기울기의 정확한 분산 (5.2절 "정규화 항이 분산을 줄인다" 주장의 검산)
# ---------------------------------------------------------------------------
def reinforce_moments(z, ref_logp, r, beta, c):
    """시퀀스 수준 표에서 표본 기울기 g(y) = (r_y - beta(log pi_y - log ref_y) - c)(e_y - pi)의 정확한 평균과 총분산.

    평균은 c와 무관하다(E[e_y - pi] = 0). c = beta log Z 가 5.2절의 정규화 항이다.
    """
    logp = F.log_softmax(z, -1)
    pi = logp.exp()
    w = r - beta * (logp - ref_logp) - c
    N = z.shape[-1]
    score = torch.eye(N) - pi.unsqueeze(0)  # 행 y = e_y - pi
    g = w.unsqueeze(-1) * score  # [N, N]
    mean = (pi.unsqueeze(-1) * g).sum(0)
    second = (pi * (g**2).sum(-1)).sum()
    return mean, second - (mean**2).sum()


# ---------------------------------------------------------------------------
# 6. 마르코프 표가 담지 못하는 것: I(y_1; y_3 | y_2)
# ---------------------------------------------------------------------------
def cond_mutual_info_13_given_2(logp_seq, V):
    """길이 3 시퀀스 분포(27개, 사전순)의 조건부 상호정보 I(y1; y3 | y2). 1차 마르코프 사슬이면 0."""
    p = logp_seq.exp().reshape(V, V, V)
    p2 = p.sum((0, 2))
    p12 = p.sum(2)
    p23 = p.sum(0)
    mi = 0.0
    for a in range(V):
        for b in range(V):
            for c in range(V):
                if p[a, b, c] > 0:
                    mi = mi + p[a, b, c] * torch.log(p[a, b, c] * p2[b] / (p12[a, b] * p23[b, c]))
    return mi


def first_order_logp_change(theta, seqs, w, l):
    """마르코프 표에서 DPO 한 스텝(작은 lr)이 log pi(y_w)를 바꾸는 방향의 부호를 정하는 양.

    delta log pi(y_w) = lr * beta * sigma(-m) * (|g_w|^2 - g_w . g_l) 이므로 (|g_w|^2 - g_w . g_l)를 돌려준다.
    """
    th = theta.detach().clone().requires_grad_(True)
    lp = seq_logprobs(th, seqs)
    (gw,) = torch.autograd.grad(lp[w], th, retain_graph=True)
    (gl,) = torch.autograd.grad(lp[l], th)
    return (gw * gw).sum() - (gw * gl).sum()


def logit(p):
    return math.log(p / (1 - p))
