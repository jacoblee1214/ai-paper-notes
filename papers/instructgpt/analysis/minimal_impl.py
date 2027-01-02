"""InstructGPT (arXiv:2203.02155) 최소 구현: 학습 없이 식의 성질만 확인하는 토이.

다루는 식
  식 (1)  보상 모델의 쌍 비교 손실 (프롬프트 하나의 K개 응답에서 C(K,2)쌍을 한 배치 원소로 묶음)
  3.5절   토큰별 KL 벌점(보상에 더함), 마지막 토큰에 RM 점수
  식 (2)  PPO-ptx 목적: E[r - beta log(pi/pi_sft)] + gamma E_pretrain[log pi]

정책은 작은 마르코프 표(어휘 V, 길이 T)라서 모든 시퀀스(V**T개)를 전수 열거할 수 있고,
기댓값과 기울기를 표본 추출 없이 정확히 계산합니다. 갱신은 한 스텝(많아야 10스텝)만 씁니다.
"""
from __future__ import annotations

import math
from itertools import combinations, product

import numpy as np
import torch
from torch.nn import functional as F

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------------------
# 1. 보상 모델: 쌍 비교 손실 (식 1)
# ---------------------------------------------------------------------------
def comparison_pairs(rank: list[int]) -> list[tuple[int, int]]:
    """rank[k]가 작을수록 선호. 동점 쌍은 버린다(부록 C.2: Ties were dropped). (승자, 패자) 목록."""
    pairs = []
    for i, j in combinations(range(len(rank)), 2):
        if rank[i] < rank[j]:
            pairs.append((i, j))
        elif rank[j] < rank[i]:
            pairs.append((j, i))
    return pairs


def rm_loss_one_prompt(r: torch.Tensor, rank: list[int]) -> torch.Tensor:
    """식 (1) 한 프롬프트분: -(1/C(K,2)) * sum_pairs log sigmoid(r_w - r_l).

    정규화 상수는 동점을 버린 뒤의 쌍 수가 아니라 C(K,2)로 두는 것이 식 (1)의 문자 그대로다.
    동점이 없으면 (동점 제외 쌍 수) = C(K,2)라 같고, 동점이 있으면 그 프롬프트의 가중이 작아진다.
    논문은 동점이 있을 때의 정규화를 적지 않았으므로 이 구현의 선택이다.
    """
    K = r.shape[0]
    pairs = comparison_pairs(rank)
    if not pairs:
        return r.sum() * 0.0
    w = torch.tensor([p[0] for p in pairs])
    l = torch.tensor([p[1] for p in pairs])
    return -F.logsigmoid(r[w] - r[l]).sum() / math.comb(K, 2)


def rm_loss_batch(rs: list[torch.Tensor], ranks: list[list[int]]) -> torch.Tensor:
    """프롬프트 하나가 배치 원소 하나(논문 3.5절). 배치 평균."""
    return torch.stack([rm_loss_one_prompt(r, k) for r, k in zip(rs, ranks)]).mean()


def rm_loss_flat_pairs(rs: list[torch.Tensor], ranks: list[list[int]]) -> torch.Tensor:
    """대조용: 모든 쌍을 섞어 쌍 하나를 배치 원소로 보는 방식(논문이 과적합한다고 한 방식)."""
    terms = []
    for r, k in zip(rs, ranks):
        for w, l in comparison_pairs(k):
            terms.append(-F.logsigmoid(r[w] - r[l]))
    return torch.stack(terms).mean()


def rm_grad_closed_form(r: torch.Tensor, rank: list[int]) -> torch.Tensor:
    """식 (1)의 r에 대한 기울기를 손으로 유도한 식.

    d/dr_w [-log s(r_w - r_l)] = -s(r_l - r_w),  d/dr_l = +s(r_l - r_w)
    """
    K = r.shape[0]
    g = torch.zeros_like(r)
    for w, l in comparison_pairs(rank):
        p_wrong = torch.sigmoid(r[l] - r[w])
        g[w] -= p_wrong
        g[l] += p_wrong
    return g / math.comb(K, 2)


def rm_forward_counts(K: int) -> dict[str, int]:
    """K개 응답을 채점하는 RM 순전파 횟수. 쌍마다 따로 보면 쌍당 2회, 묶으면 응답당 1회."""
    return {"pairs": math.comb(K, 2), "per_pair_forwards": 2 * math.comb(K, 2), "batched_forwards": K,
            "uses_per_completion": K - 1}


def normalize_bias(rm_scores_on_demos: torch.Tensor) -> torch.Tensor:
    """3.5절: RM 손실은 보상의 이동에 불변이므로, 시연의 평균 점수가 0이 되게 하는 편향 b를 돌려준다. r' = r + b."""
    return -rm_scores_on_demos.mean()


def bt_agreement_and_ceiling(s: float, n_nodes: int = 80) -> tuple[float, float]:
    """Bradley-Terry 가정 아래 두 평가자가 같은 쌍에서 서로 독립적으로 고를 때의 일치율과 천장 정확도.

    참 보상 차이 D ~ N(0, s^2), 선호 확률 p = sigmoid(D).
    일치율 a = E[p^2 + (1-p)^2].  D를 아는 예측자가 한 평가자의 선택을 맞히는 천장 = E[max(p, 1-p)].
    가우스-에르미트 구적이라 표본 추출이 없다.
    """
    x, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    w = w / w.sum()
    p = 1.0 / (1.0 + np.exp(-s * x))
    a = float(np.sum(w * (p**2 + (1 - p) ** 2)))
    ceil = float(np.sum(w * np.maximum(p, 1 - p)))
    return a, ceil


def solve_bt_scale(agreement: float) -> float:
    lo, hi = 0.0, 20.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if bt_agreement_and_ceiling(mid)[0] < agreement:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# 2. 정책: 작은 마르코프 표 (전수 열거)
# ---------------------------------------------------------------------------
def all_sequences(V: int, T: int) -> torch.Tensor:
    return torch.tensor(list(product(range(V), repeat=T)))


def token_logprobs(theta: torch.Tensor, seqs: torch.Tensor) -> torch.Tensor:
    """theta: [V+1, V] (마지막 행이 시작 상태). seqs: [N, T]. 반환 [N, T] 토큰별 log pi(y_t | y_{t-1})."""
    V = theta.shape[1]
    logp = F.log_softmax(theta, dim=-1)
    prev = torch.cat([torch.full((seqs.shape[0], 1), V), seqs[:, :-1]], dim=1)
    return logp[prev, seqs]


def seq_logprobs(theta: torch.Tensor, seqs: torch.Tensor) -> torch.Tensor:
    return token_logprobs(theta, seqs).sum(-1)


def seq_kl(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """KL(pi || ref) = sum_y pi(y) (log pi(y) - log ref(y)). 시퀀스 분포 전체에 대한 정확한 값."""
    return (logp.exp() * (logp - ref_logp)).sum()


# ---------------------------------------------------------------------------
# 3. 보상 형성: 토큰별 KL 벌점 (3.5절), 식 (2)
# ---------------------------------------------------------------------------
def token_rewards(rm_score: torch.Tensor, logp_tok: torch.Tensor, ref_logp_tok: torch.Tensor, beta: float) -> torch.Tensor:
    """토큰 t의 보상 = -beta (log pi - log ref)_t, 마지막 토큰에는 RM 점수를 더한다. [N, T]."""
    r = -beta * (logp_tok - ref_logp_tok)
    r = r.clone()
    r[:, -1] = r[:, -1] + rm_score
    return r


def reward_to_go(rewards: torch.Tensor) -> torch.Tensor:
    """할인 없음(부록 C.4: No discount). G_t = sum_{u >= t} r_u."""
    return torch.flip(torch.cumsum(torch.flip(rewards, dims=[1]), dim=1), dims=[1])


def exact_objective(theta, ref_theta, seqs, rm_score, beta) -> torch.Tensor:
    """식 (2)의 첫 항(ptx 제외)의 정확한 기댓값 E_pi[R - beta log(pi/ref)]."""
    logp = seq_logprobs(theta, seqs)
    ref = seq_logprobs(ref_theta, seqs)
    return (logp.exp() * (rm_score - beta * (logp - ref))).sum()


def pg_grad_reward_to_go(theta, ref_theta, seqs, rm_score, beta) -> torch.Tensor:
    """벌점을 보상으로 취급(중단 기울기)하고 보상-이후-합을 쓰는 정책 기울기의 정확한 기댓값.

    sum_y pi(y) sum_t G_t(y) grad log pi(y_t | .)  (G는 상수)
    """
    with torch.no_grad():
        lt = token_logprobs(theta, seqs)
        rt = token_rewards(rm_score, lt, token_logprobs(ref_theta, seqs), beta)
        G = reward_to_go(rt)
        w = lt.sum(-1).exp()
    th = theta.detach().clone().requires_grad_(True)
    surrogate = (w[:, None] * G * token_logprobs(th, seqs)).sum()
    (g,) = torch.autograd.grad(surrogate, th)
    return g


def pg_grad_full_return(theta, ref_theta, seqs, rm_score, beta) -> torch.Tensor:
    """대조용: 토큰마다 보상-이후-합 대신 시퀀스 전체 반환 G_0을 쓴 기울기(같은 기댓값)."""
    with torch.no_grad():
        lt = token_logprobs(theta, seqs)
        rt = token_rewards(rm_score, lt, token_logprobs(ref_theta, seqs), beta)
        G0 = rt.sum(-1)
        w = lt.sum(-1).exp()
    th = theta.detach().clone().requires_grad_(True)
    surrogate = (w * G0 * seq_logprobs(th, seqs)).sum()
    (g,) = torch.autograd.grad(surrogate, th)
    return g


def optimal_policy_logits(ref_logp_seq: torch.Tensor, rm_score: torch.Tensor, beta: float) -> torch.Tensor:
    """시퀀스 분포 전체를 자유롭게 고를 때 식 (2)(ptx 제외)의 최적해 pi* ∝ ref * exp(R / beta)의 로그 확률."""
    return F.log_softmax(ref_logp_seq + rm_score / beta, dim=0)


# ---------------------------------------------------------------------------
# 4. PPO-ptx (식 2, C.4)
# ---------------------------------------------------------------------------
def ppo_clip_term(logp_new_tok, logp_old_tok, adv, seq_weight, eps=0.2) -> torch.Tensor:
    """토큰별 클립 대리 목적의 (시퀀스 가중) 합. 최대화 대상."""
    ratio = (logp_new_tok - logp_old_tok).exp()
    surr = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - eps, 1 + eps) * adv)
    return (seq_weight[:, None] * surr).sum()


def ppo_ptx_objective(theta, theta_old, ref_theta, seqs, rm_score, beta, gamma, pt_seqs, pt_weights, eps=0.2):
    """PPO-ptx 목적(최대화): PPO 클립 항 + gamma * E_pretrain[log pi(x)].

    RL 항의 표본 가중은 theta_old 아래의 시퀀스 확률(전수 열거라 기댓값이 정확).
    이점은 보상-이후-합에서 토큰 위치별 정확한 가치(같은 접두를 공유하는 시퀀스의 기대 G)를 뺀 것.
    """
    with torch.no_grad():
        lt_old = token_logprobs(theta_old, seqs)
        rt = token_rewards(rm_score, lt_old, token_logprobs(ref_theta, seqs), beta)
        G = reward_to_go(rt)
        w = lt_old.sum(-1).exp()
        adv = G - prefix_value(G, w, seqs)
    rl = ppo_clip_term(token_logprobs(theta, seqs), lt_old, adv, w, eps)
    ptx = (pt_weights * seq_logprobs(theta, pt_seqs)).sum()
    return rl + gamma * ptx


def prefix_value(G: torch.Tensor, w: torch.Tensor, seqs: torch.Tensor) -> torch.Tensor:
    """V_t(prefix y_<t) = E[G_t | y_<t] 를 접두별 가중 평균으로 정확히 계산. [N, T]."""
    N, T = seqs.shape
    Vv = torch.zeros_like(G)
    for t in range(T):
        keys = [tuple(seqs[n, :t].tolist()) for n in range(N)]
        groups: dict[tuple, list[int]] = {}
        for n, k in enumerate(keys):
            groups.setdefault(k, []).append(n)
        for idx in groups.values():
            i = torch.tensor(idx)
            Vv[i, t] = (w[i] * G[i, t]).sum() / w[i].sum()
    return Vv


def gradient_steps(theta0: torch.Tensor, objective, lr: float, steps: int = 1) -> torch.Tensor:
    """objective(theta) 최대화의 경사 상승. steps <= 10."""
    assert steps <= 10
    th = theta0.detach().clone()
    for _ in range(steps):
        th.requires_grad_(True)
        (g,) = torch.autograd.grad(objective(th), th)
        th = (th + lr * g).detach()
    return th


# ---------------------------------------------------------------------------
# 5. 표와 산술
# ---------------------------------------------------------------------------
def pfs_days(flops: float) -> float:
    return flops / (1e15 * 86400)


def train_flops(params: float, tokens: float, mult: float = 6.0) -> float:
    return mult * params * tokens


def binom_halfwidth(p: float, n: float, z: float = 1.96) -> float:
    return z * math.sqrt(p * (1 - p) / n)


def implied_n(p: float, halfwidth: float, z: float = 1.96) -> float:
    return z * z * p * (1 - p) / halfwidth**2


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def bt_implied_winrate(w_a_vs_base: float, w_b_vs_base: float) -> float:
    """공통 기준선에 대한 승률 두 개에서 BT 모형이 주는 a 대 b 직접 승률."""
    return 1.0 / (1.0 + math.exp(-(logit(w_a_vs_base) - logit(w_b_vs_base))))
