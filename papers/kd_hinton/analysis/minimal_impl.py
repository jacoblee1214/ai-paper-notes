"""Hinton 외 (arXiv:1503.02531) 증류의 식을 PyTorch로 짠 최소 구현. 학습 없음.

교사·학생은 무작위 로짓 또는 무작위 초기화 작은 MLP(순전파만, 가중치 갱신 없음)입니다.
  - 식 (1): 온도 softmax
  - 식 (2)-(4): soft target 교차 엔트로피의 로짓 기울기와 높은 온도 근사
  - 2절: soft(T, T^2 배율) + hard(T=1) 가중 합 손실
  - 5절: 전문가(specialist) 모델의 dustbin 묶음 KL(식 5)과 사전 보정
"""
import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- 식 (1)
def softmax_T(z, T=1.0):
    """q_i = exp(z_i/T) / sum_j exp(z_j/T)  (식 1)"""
    return F.softmax(z / T, dim=-1)


def log_softmax_T(z, T=1.0):
    return F.log_softmax(z / T, dim=-1)


# ---------------------------------------------------------------- 손실
def soft_ce(zs, zt, T):
    """샘플별 soft target 교차 엔트로피 H(p_T(zt), q_T(zs)) = -sum_i p_i log q_i"""
    return -(softmax_T(zt, T) * log_softmax_T(zs, T)).sum(-1)


def hard_ce(zs, y):
    """온도 1에서의 정답 교차 엔트로피(샘플별)"""
    return F.cross_entropy(zs, y, reduction="none")


def kd_loss(zs, zt, y, T, hard_weight=0.5):
    """2절의 가중 합: T^2 * (soft 교차 엔트로피) + hard_weight * (hard 교차 엔트로피).
    논문은 hard에 '상당히 낮은 가중치'를 준다고만 쓰고 식은 주지 않는다. 음성 실험은 0.5(4.1절)."""
    return (T * T * soft_ce(zs, zt, T)).mean() + hard_weight * hard_ce(zs, y).mean()


def kd_loss_kl(zs, zt, y, T, hard_weight=0.5):
    """같은 손실을 PyTorch kl_div로. 입력은 log 확률, 타깃은 확률, reduction='batchmean'.
    교차 엔트로피와 teacher 엔트로피 상수항만큼 다르다."""
    kl = F.kl_div(log_softmax_T(zs, T), softmax_T(zt, T), reduction="batchmean")
    return T * T * kl + hard_weight * hard_ce(zs, y).mean()


def teacher_entropy(zt, T):
    p = softmax_T(zt, T)
    return -(p * torch.log(p)).sum(-1)


# ---------------------------------------------------------------- 식 (2)-(4)
def grad_eq2(zs, zt, T):
    """dC/dz_i = (q_i - p_i) / T  (식 2)"""
    return (softmax_T(zs, T) - softmax_T(zt, T)) / T


def grad_eq3(zs, zt, T):
    """exp(x) ~ 1 + x 로 근사한 식 (3): (1/T)[(1+z_i/T)/(N+sum z/T) - (1+v_i/T)/(N+sum v/T)]"""
    N = zs.shape[-1]
    a = (1 + zs / T) / (N + zs.sum(-1, keepdim=True) / T)
    b = (1 + zt / T) / (N + zt.sum(-1, keepdim=True) / T)
    return (a - b) / T


def grad_eq4(zs, zt, T):
    """로짓 평균이 0일 때의 식 (4): (z_i - v_i) / (N T^2)"""
    return (zs - zt) / (zs.shape[-1] * T * T)


def center(z):
    return z - z.mean(-1, keepdim=True)


def autograd_grad(zs, zt, T):
    """soft_ce의 학생 로짓에 대한 기울기를 autograd로(가중치 갱신 아님). 배치 합이라 샘플별 기울기가 그대로 나온다."""
    zs = zs.detach().clone().requires_grad_(True)
    soft_ce(zs, zt, T).sum().backward()
    return zs.grad


# ---------------------------------------------------------------- 작은 MLP (순전파만)
class TinyMLP(torch.nn.Module):
    def __init__(self, d_in, hidden, n_cls, seed, scale=1.0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w1 = torch.nn.Parameter(torch.randn(d_in, hidden, generator=g) / math.sqrt(d_in))
        self.w2 = torch.nn.Parameter(scale * torch.randn(hidden, n_cls, generator=g) / math.sqrt(hidden))

    def forward(self, x):
        return torch.relu(x @ self.w1) @ self.w2


# ---------------------------------------------------------------- 5절: 전문가와 앙상블
def arithmetic_mean(ps):
    return torch.stack(ps).mean(0)


def geometric_mean(ps):
    g = torch.exp(torch.stack([torch.log(p) for p in ps]).mean(0))
    return g / g.sum(-1, keepdim=True)


def merge_dustbin_logprob(logq, subset):
    """전체 클래스 log q에서 전문가가 보는 분포(special 클래스 + dustbin 하나)의 log 확률.
    dustbin = 나머지 클래스의 확률 합(논문 5.4절: 'sum all of the probabilities')."""
    mask = torch.zeros(logq.shape[-1], dtype=torch.bool)
    mask[subset] = True
    log_dust = torch.logsumexp(logq[..., ~mask], dim=-1, keepdim=True)
    return torch.cat([logq[..., subset], log_dust], dim=-1)


def specialist_kl(p_m, logq, subset):
    """KL(p_m, q~): p_m은 |S|+1 차원(마지막이 dustbin)."""
    lq = merge_dustbin_logprob(logq, subset)
    return (p_m * (torch.log(p_m) - lq)).sum(-1)


def ensemble_objective(p_g, specialists, logq):
    """식 (5): KL(p_g, q) + sum_{m in A_k} KL(p_m, q). specialists = [(p_m, subset), ...] (활성 집합만)."""
    obj = (p_g * (torch.log(p_g) - logq)).sum(-1)
    for p_m, subset in specialists:
        obj = obj + specialist_kl(p_m, logq, subset)
    return obj


def dustbin_correct(spec_logits, ratio):
    """5.2절: 특수 클래스가 ratio배 과표집됐을 때 dustbin 로짓(마지막 열)에 log(ratio)를 더한다."""
    out = spec_logits.clone()
    out[..., -1] = out[..., -1] + math.log(ratio)
    return out
