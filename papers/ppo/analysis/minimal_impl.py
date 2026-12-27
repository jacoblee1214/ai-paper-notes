"""PPO (Schulman et al., arXiv:1707.06347)의 목적 함수를 PyTorch로 짠 최소 구현.

학습하지 않는다. 무작위 초기화한 작은 정책·가치 모듈과 고정 텐서로 목적 함수와 기울기의 성질만 확인하고,
갱신은 많아야 10스텝이다(`sgd_steps`, `adam_steps`). 환경, 롤아웃, 수렴 실험은 하지 않는다.

논문 식 번호
  (1) 정책 기울기 추정량   (2) L^PG   (6) L^CPI   (7) L^CLIP
  (8) L^KLPEN(+ 4절 적응 β)   (9) L^CLIP+VF+S   (10) n-step 이점   (11)(12) 절단 GAE
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# 1. 목적 함수 (식 6, 7, 8) : r = π_θ/π_old 와 이점 A 에 대한 원소별 함수
# ---------------------------------------------------------------------------


def ratio_from_logp(logp_new: torch.Tensor, logp_old: torch.Tensor) -> torch.Tensor:
    """r_t(θ) = exp(log π_θ − log π_old). 구현은 로그 확률의 차를 쓴다."""
    return torch.exp(logp_new - logp_old)


def l_cpi(r: torch.Tensor, adv: torch.Tensor) -> torch.Tensor:
    """식 (6): r·A (원소별)."""
    return r * adv


def l_clip(r: torch.Tensor, adv: torch.Tensor, eps: float = 0.2) -> torch.Tensor:
    """식 (7): min(r·A, clip(r, 1−ε, 1+ε)·A) (원소별)."""
    return torch.minimum(r * adv, torch.clamp(r, 1 - eps, 1 + eps) * adv)


def l_clip_second_term(r: torch.Tensor, adv: torch.Tensor, eps: float = 0.2) -> torch.Tensor:
    """식 (7)의 두 번째 항 clip(r)·A. 단독으로는 L^CPI의 하한이 아니다(그림 2의 초록 곡선)."""
    return torch.clamp(r, 1 - eps, 1 + eps) * adv


def dclip_dr(r: torch.Tensor, adv: torch.Tensor, eps: float = 0.2) -> torch.Tensor:
    """L^CLIP의 r에 대한 도함수의 닫힌 식 (경계점은 제외).

    A>0 이고 r>1+ε 이거나, A<0 이고 r<1−ε 일 때만 0, 그 밖에는 A.
    A>0 이고 r<1−ε 인 경우와 A<0 이고 r>1+ε 인 경우에도 기울기는 A (비관적 쪽이 살아 있다).
    """
    dead = ((adv > 0) & (r > 1 + eps)) | ((adv < 0) & (r < 1 - eps))
    return torch.where(dead, torch.zeros_like(adv), adv)


def kl_pen_loss(r, adv, kl, beta):
    """식 (8): r·A − β·KL[π_old, π_θ] (원소별 또는 평균 전의 항)."""
    return r * adv - beta * kl


def adapt_beta(beta: float, d: float, d_targ: float) -> float:
    """4절의 적응 규칙. d < d_targ/1.5 이면 β/2, d > 1.5·d_targ 이면 2β, 아니면 그대로."""
    if d < d_targ / 1.5:
        return beta / 2.0
    if d > d_targ * 1.5:
        return beta * 2.0
    return beta


# ---------------------------------------------------------------------------
# 2. 정책·가치 모듈 (6.1절: 은닉 64 두 층, tanh, 평균을 내는 가우시안 + 변수 표준편차)
# ---------------------------------------------------------------------------


class ActorCritic(nn.Module):
    """가우시안 정책(평균 MLP + 상태 비의존 log σ)과 가치 함수.

    shared=False: 6.1절 설정(정책과 가치가 파라미터를 공유하지 않음 → c1 무관).
    shared=True : 하나의 trunk를 공유(식 9가 필요한 경우).
    """

    def __init__(self, obs_dim=8, act_dim=3, hidden=64, shared=False):
        super().__init__()
        self.shared = shared
        mk = lambda i, o: nn.Linear(i, o)
        if shared:
            self.trunk = nn.Sequential(mk(obs_dim, hidden), nn.Tanh(), mk(hidden, hidden), nn.Tanh())
            self.mean_head = mk(hidden, act_dim)
            self.v_head = mk(hidden, 1)
        else:
            self.pi_net = nn.Sequential(mk(obs_dim, hidden), nn.Tanh(), mk(hidden, hidden), nn.Tanh(), mk(hidden, act_dim))
            self.v_net = nn.Sequential(mk(obs_dim, hidden), nn.Tanh(), mk(hidden, hidden), nn.Tanh(), mk(hidden, 1))
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def forward(self, obs):
        if self.shared:
            h = self.trunk(obs)
            return self.mean_head(h), self.v_head(h).squeeze(-1)
        return self.pi_net(obs), self.v_net(obs).squeeze(-1)

    def logp_entropy_value(self, obs, act):
        mean, v = self(obs)
        dist = torch.distributions.Normal(mean, self.log_std.exp())
        return dist.log_prob(act).sum(-1), dist.entropy().sum(-1), v

    def dist_params(self, obs):
        mean, _ = self(obs)
        return mean, self.log_std.exp().expand_as(mean)


def gaussian_kl_old_new(mean_o, std_o, mean_n, std_n):
    """KL[N(old) || N(new)] (대각 가우시안, 합은 행동 차원에 대해). 식 (8)의 방향."""
    var_o, var_n = std_o**2, std_n**2
    kl = torch.log(std_n / std_o) + (var_o + (mean_o - mean_n) ** 2) / (2 * var_n) - 0.5
    return kl.sum(-1)


# ---------------------------------------------------------------------------
# 3. 전체 손실 (식 9) 과 한 번의 배치 목적
# ---------------------------------------------------------------------------


@dataclass
class Batch:
    obs: torch.Tensor
    act: torch.Tensor
    adv: torch.Tensor
    v_targ: torch.Tensor
    logp_old: torch.Tensor
    mean_old: torch.Tensor
    std_old: torch.Tensor


def make_batch(model: ActorCritic, obs, act, adv, v_targ) -> Batch:
    """θ_old = 현재 θ 로 스냅샷(기울기 없이)."""
    with torch.no_grad():
        logp_old, _, _ = model.logp_entropy_value(obs, act)
        mean_old, std_old = model.dist_params(obs)
    return Batch(obs, act, adv, v_targ, logp_old, mean_old, std_old)


def ppo_loss(model: ActorCritic, b: Batch, eps=0.2, c1=0.5, c2=0.0, variant="clip", beta=1.0):
    """최소화할 손실 = −(식 9). variant: 'clip' | 'cpi'(비클립) | 'klpen'.

    반환: (loss, 구성요소 dict). 구성요소는 부호를 '최대화 쪽'으로 둔 평균값.
    """
    logp, ent, v = model.logp_entropy_value(b.obs, b.act)
    r = ratio_from_logp(logp, b.logp_old)
    if variant == "clip":
        l_pol = l_clip(r, b.adv, eps).mean()
    elif variant == "cpi":
        l_pol = l_cpi(r, b.adv).mean()
    elif variant == "klpen":
        mean_n, std_n = model.dist_params(b.obs)
        kl = gaussian_kl_old_new(b.mean_old, b.std_old, mean_n, std_n)
        l_pol = kl_pen_loss(r, b.adv, kl, beta).mean()
    else:
        raise ValueError(variant)
    l_vf = ((v - b.v_targ) ** 2).mean()
    s = ent.mean()
    total = l_pol - c1 * l_vf + c2 * s  # 식 (9)
    return -total, {"policy": l_pol, "vf": l_vf, "entropy": s, "ratio": r}


# ---------------------------------------------------------------------------
# 4. 이점 추정 (식 10–12)
# ---------------------------------------------------------------------------


def nstep_advantage(rewards, values, gamma):
    """식 (10) (지수를 패턴에 맞게 고침): Â_t = −V(s_t) + Σ_{l=0}^{T−t−1} γ^l r_{t+l} + γ^{T−t} V(s_T).

    rewards: 길이 T, values: 길이 T+1 (마지막은 V(s_T)). 반환 길이 T.
    논문 인쇄본은 마지막 보상 항의 지수를 γ^{T−t+1} 로 적었으나 항 패턴(r_t, γ r_{t+1}, ...)상 γ^{T−t−1} 이다.
    """
    T = len(rewards)
    out = torch.zeros(T, dtype=rewards.dtype)
    for t in range(T):
        ret = sum(gamma**l * rewards[t + l] for l in range(T - t)) + gamma ** (T - t) * values[T]
        out[t] = ret - values[t]
    return out


def td_residuals(rewards, values, gamma, ended=None):
    """식 (12): δ_t = r_t + γ V(s_{t+1}) − V(s_t).

    ended: 길이 T, ended[t]=1 이면 스텝 t 뒤에서 에피소드가 끝나 V(s_{t+1})을 0으로 둔다(done 처리).
    공식 계열 runner.py의 nextnonterminal = 1 − ended 와 같다(논문 식에는 없는 구현 세부, `04` D12).
    """
    nonterminal = 1.0 if ended is None else 1.0 - ended
    return rewards + gamma * values[1:] * nonterminal - values[:-1]


def truncated_gae(rewards, values, gamma, lam, ended=None):
    """식 (11): Â_t = Σ_{l=0}^{T−t−1} (γλ)^l δ_{t+l}. 역방향 재귀로 계산한다.

    ended가 있으면 runner.py처럼 δ_t의 부트스트랩과 재귀 항 모두에 nextnonterminal = 1 − ended[t]를 곱해
    에피소드 경계를 넘는 합을 끊는다.
    """
    delta = td_residuals(rewards, values, gamma, ended)
    nonterminal = torch.ones_like(delta) if ended is None else 1.0 - ended
    adv = torch.zeros_like(delta)
    run = torch.zeros((), dtype=delta.dtype)
    for t in reversed(range(len(delta))):
        run = delta[t] + gamma * lam * nonterminal[t] * run
        adv[t] = run
    return adv


# ---------------------------------------------------------------------------
# 5. 정확한 기댓값(범주형 정책) : 표본 추출 없이 모든 행동을 열거
# ---------------------------------------------------------------------------


def exact_objective(z_new, z_old, adv, eps=0.2, kind="clip"):
    """한 상태, 범주형 정책에서 E_{a~π_old}[L(r(a), A(a))] 를 모든 행동 합으로 계산."""
    p_old = torch.softmax(z_old, -1)
    r = torch.softmax(z_new, -1) / p_old
    if kind == "clip":
        l = l_clip(r, adv, eps)
    elif kind == "cpi":
        l = l_cpi(r, adv)
    else:
        raise ValueError(kind)
    return (p_old * l).sum()


def exact_kl_old_new(z_old, z_new):
    p, q = torch.softmax(z_old, -1), torch.softmax(z_new, -1)
    return (p * (torch.log(p) - torch.log(q))).sum(-1)


def sgd_steps(z0, adv, lr, steps, eps=0.2):
    """로짓 z 한 벡터에 정확한 기댓값 L^CLIP을 최대 10스텝 경사 상승. (r 경로와 r이 0인 항 수를 기록)"""
    assert steps <= 10
    z = z0.clone().requires_grad_(True)
    path = []
    for _ in range(steps + 1):
        r = (torch.softmax(z, -1) / torch.softmax(z0, -1)).detach()
        path.append(r.clone())
        if len(path) > steps:
            break
        loss = exact_objective(z, z0, adv, eps)
        (g,) = torch.autograd.grad(loss, z)
        with torch.no_grad():
            z += lr * g
    return torch.stack(path)


def adam_steps(model: ActorCritic, b: Batch, lr, steps, eps=0.2, c1=0.5, c2=0.0):
    """같은 배치로 Adam을 최대 10스텝(논문 Alg. 1의 K 에폭 × 미니배치를 한 배치로 줄인 토이).

    스텝마다 평균 비율, 클립 밖 표본의 비율(기울기가 0인 표본), 근사 KL, max|r−1| 을 기록한다.
    """
    assert steps <= 10
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    log = []
    for k in range(steps + 1):
        loss, parts = ppo_loss(model, b, eps=eps, c1=c1, c2=c2)
        r = parts["ratio"].detach()
        dead = (((b.adv > 0) & (r > 1 + eps)) | ((b.adv < 0) & (r < 1 - eps))).float().mean().item()
        outside = ((r - 1).abs() > eps).float().mean().item()
        with torch.no_grad():
            mean_n, std_n = model.dist_params(b.obs)
            kl = gaussian_kl_old_new(b.mean_old, b.std_old, mean_n, std_n).mean().item()
        log.append({"step": k, "mean_ratio": r.mean().item(), "max_abs_r_minus_1": (r - 1).abs().max().item(),
                    "frac_outside_clip": outside, "frac_zero_grad": dead, "kl_old_new": kl,
                    "l_clip": -loss.item()})
        if k == steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    return log


def adaptive_beta_cycle(rho0, steps=200):
    """d(β) ∝ β^−2 (한 스텝 TRPO식 2차 근사)인 모형에서 4절의 적응 규칙을 반복한다. 모델·손실 없는 순수 산술.

    rho0 = d/d_targ 의 초기값(β=1일 때). 반환: (최종 d/d_targ 의 마지막 8개, 밴드 안에 들어갔는지).
    """
    beta, hist = 1.0, []
    for _ in range(steps):
        d = rho0 / beta**2
        hist.append(d)
        nb = adapt_beta(beta, d, 1.0)
        if nb == beta:
            return hist[-8:], True
        beta = nb
    return hist[-8:], False
