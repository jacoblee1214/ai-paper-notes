"""Decoupled Weight Decay Regularization (Loshchilov & Hutter, ICLR 2019, arXiv:1711.05101)의 최소 구현과 식 검산 도구.

학습하지 않는다. 논문의 알고리즘 1(SGD, SGDW), 알고리즘 2(Adam, AdamW)를 갱신 한 스텝 함수로 짜고,
무작위 텐서나 닫힌 식 기울기 수열에 적용해 명제 1-3, 정규화된 weight decay(부록 B.1),
warm restart 일정(식 14, 15)을 확인한다. 모델, 데이터셋, 손실 학습은 쓰지 않는다.

구성
  sgd_step              알고리즘 1 (decoupled=False이면 L2, True이면 SGDW)
  AdamState, adam_step  알고리즘 2 (decoupled=False이면 Adam+L2, True이면 AdamW). 감쇠 항은 eta_t * lam, alpha를 곱하지 않는다
  torch_wd_to_paper_lam, paper_lam_to_torch_wd
                        torch.optim.AdamW의 weight_decay와 논문 lambda의 변환 (lambda = alpha * weight_decay)
  l2_coefficient_for_sgd_wd   명제 1의 lambda' = lambda / alpha
  fixed_precond_step    명제 3의 고정 전처리 O (M = diag(s)^-1)
  best_l2_residual      명제 2: 주어진 M에서 L2 계수 lambda'가 있는지 최소제곱으로 찾는다
  normalized_wd, num_batch_passes   부록 B.1
  cosine_multiplier, warm_restart_state, warm_restart_multiplier   식 (14), (15), 부록 C
  sgd_step_buffer_style, adam_step_lua_eps
                        공식 코드(Lua optim)의 계산 순서: lr이 모멘텀 버퍼 전체에 곱해지는 SGD, sqrt(v)+eps 뒤에 sqrt(1-b2^t)/(1-b1^t)를 곱하는 Adam
  ema_form              weight decay가 있는 갱신을 "지난 갱신들의 지수이동평균"으로 푼 닫힌 식
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


# ---------------------------------------------------------------- 알고리즘 1: SGD, SGDW

def sgd_step(theta, grad, m, alpha, beta1, lam, eta=1.0, decoupled=False):
    """알고리즘 1의 6-9행. grad는 f_t의 기울기(정규화 항 제외).

    decoupled=False(L2): g = grad + lam*theta; m = beta1*m + eta*alpha*g; theta = theta - m
    decoupled=True(SGDW): g = grad; m = beta1*m + eta*alpha*g; theta = theta - m - eta*lam*theta
    """
    g = grad if decoupled else grad + lam * theta
    m = beta1 * m + eta * alpha * g
    theta = theta - m - (eta * lam * theta if decoupled else 0.0)
    return theta, m


# ---------------------------------------------------------------- 알고리즘 2: Adam, AdamW

@dataclass
class AdamState:
    m: torch.Tensor
    v: torch.Tensor
    t: int = 0

    @staticmethod
    def zeros_like(theta: torch.Tensor) -> "AdamState":
        return AdamState(torch.zeros_like(theta), torch.zeros_like(theta))


def adam_step(theta, grad, st: AdamState, alpha=1e-3, beta1=0.9, beta2=0.999, eps=1e-8,
              lam=0.0, eta=1.0, decoupled=False):
    """알고리즘 2의 6-12행.

    decoupled=False(Adam+L2): 6행 g = grad + lam*theta (12행에는 lam 항 없음)
    decoupled=True(AdamW): g = grad, 12행 theta = theta - eta*(alpha*m_hat/(sqrt(v_hat)+eps) + lam*theta)
    eps는 sqrt 바깥이다(논문 그대로). 감쇠 항은 eta*lam이고 alpha를 곱하지 않는다.
    """
    g = grad if decoupled else grad + lam * theta
    st.t += 1
    st.m = beta1 * st.m + (1 - beta1) * g
    st.v = beta2 * st.v + (1 - beta2) * g * g
    m_hat = st.m / (1 - beta1 ** st.t)
    v_hat = st.v / (1 - beta2 ** st.t)
    step = alpha * m_hat / (torch.sqrt(v_hat) + eps)
    if decoupled:
        return theta - eta * (step + lam * theta), st
    return theta - eta * step, st


def adam_update_only(theta, grad, st: AdamState, alpha=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, eta=1.0):
    """AdamW의 갱신 중 손실 기울기에서 오는 부분 eta*alpha*m_hat/(sqrt(v_hat)+eps)만 돌려준다(감쇠 제외)."""
    st.t += 1
    st.m = beta1 * st.m + (1 - beta1) * grad
    st.v = beta2 * st.v + (1 - beta2) * grad * grad
    m_hat = st.m / (1 - beta1 ** st.t)
    v_hat = st.v / (1 - beta2 ** st.t)
    return eta * alpha * m_hat / (torch.sqrt(v_hat) + eps)


def sgd_step_buffer_style(theta, grad, buf, lr_t, beta1, lam_l2=0.0, wd_cur=0.0):
    """공식 코드(UPDATETORCHFILES/sgd.lua, dampening=0)의 순서: buf = beta1*buf + (grad + lam_l2*theta);
    theta = theta - lr_t*buf; 분리 감쇠면 theta = theta - wd_cur*theta_old (wd_cur = eta_t*lam).
    lr_t = eta_t*alpha가 버퍼 전체에 곱해진다. 알고리즘 1의 8행(eta_t는 새 기울기에만)과는 eta가 변할 때 다르다."""
    buf = beta1 * buf + (grad + lam_l2 * theta)
    return theta - lr_t * buf - wd_cur * theta, buf


def adam_step_lua_eps(theta, grad, st: AdamState, lr_t, beta1=0.9, beta2=0.999, eps=1e-8, wd_cur=0.0):
    """공식 코드(UPDATETORCHFILES/adam.lua)의 순서: denom = sqrt(v) + eps (편향 보정 전의 v),
    stepSize = lr_t*sqrt(1-beta2^t)/(1-beta1^t), theta -= stepSize*m/denom, 이어서 theta -= wd_cur*theta_old.
    알고리즘 2의 12행 alpha*m_hat/(sqrt(v_hat)+eps)와 비교하면 eps가 eps/sqrt(1-beta2^t)로 바뀐 것과 같다."""
    st.t += 1
    st.m = beta1 * st.m + (1 - beta1) * grad
    st.v = beta2 * st.v + (1 - beta2) * grad * grad
    step_size = lr_t * math.sqrt(1 - beta2 ** st.t) / (1 - beta1 ** st.t)
    return theta - step_size * st.m / (torch.sqrt(st.v) + eps) - wd_cur * theta, st


# ---------------------------------------------------------------- 하이퍼파라미터 변환

def torch_wd_to_paper_lam(lr, weight_decay):
    """torch.optim.AdamW는 p *= 1 - lr*weight_decay를 한다. 논문 알고리즘 2의 eta_t*lam과 맞추려면 lam = alpha*weight_decay.

    lr 일정(스케줄)이 eta_t*alpha이면 두 감쇠 모두 eta_t에 비례해 같이 움직이므로 변환은 t와 무관하다.
    """
    return lr * weight_decay


def paper_lam_to_torch_wd(alpha, lam):
    """논문의 lam(스텝당 감쇠율, eta=1)을 torch weight_decay로 (lr = alpha)."""
    return lam / alpha


def l2_coefficient_for_sgd_wd(lam, alpha):
    """명제 1: SGD에서 weight decay lam과 같은 L2 계수 lambda' = lam / alpha (모멘텀 없음)."""
    return lam / alpha


# ---------------------------------------------------------------- 명제 2, 3

def fixed_precond_step(theta, grad, s, alpha, lam, mode):
    """고정 전처리 M = diag(s)^-1을 쓰는 O (명제 3). mode:
    'wd'      : theta - alpha*grad/s - lam*theta          (O를 f_t에 weight decay lam으로 돌림)
    'l2'      : theta - alpha*(grad + lam_p*theta)/s      (같은 O를 L2 계수 lam_p = lam/alpha로 돌림, 명제 2 쪽 계산)
    'sreg_eq2': 본문 식 (2)의 f_sreg = f + lam'/(2*alpha) * ||theta*sqrt(s)||^2 의 기울기를 O에 넣음 (lam' = lam/alpha)
    'sreg_proof': 부록 식 (9)의 f_sreg = f + lam'/2 * ||theta*sqrt(s)||^2 의 기울기를 O에 넣음 (lam' = lam/alpha)
    """
    lam_p = lam / alpha
    if mode == "wd":
        return theta - alpha * grad / s - lam * theta
    if mode == "l2":
        return theta - alpha * (grad + lam_p * theta) / s
    if mode == "sreg_eq2":
        return theta - alpha * (grad + (lam_p / alpha) * s * theta) / s
    if mode == "sreg_proof":
        return theta - alpha * (grad + lam_p * s * theta) / s
    raise ValueError(mode)


def best_l2_residual(m_diag, alpha, lam, thetas):
    """명제 2: 모든 theta에서 lam*theta = alpha*lam'*M*theta 인 lam'가 있는가.

    각 theta 벡터에 대해 lam*theta - alpha*lam'*(m_diag*theta)의 제곱합을 lam'에 대해 최소화하고
    (닫힌 식) 최소 잔차의 상대 크기 ||residual|| / ||lam*theta||를 돌려준다. M이 kI이면 0이다.
    thetas: (n, d)
    """
    a = alpha * m_diag * thetas                      # (n, d): 계수가 곱해질 항
    b = lam * thetas
    lam_p = (a * b).sum() / (a * a).sum()
    resid = b - lam_p * a
    return lam_p.item(), (resid.norm() / b.norm()).item()


# ---------------------------------------------------------------- 정규화된 weight decay (부록 B.1)

def normalized_wd(lam_norm, b, B, T):
    """lam = lam_norm * sqrt(b / (B*T)). b 배치 크기, B 학습 데이터 수, T 총 에폭(AdamWR이면 현재 restart의 에폭)."""
    return lam_norm * math.sqrt(b / (B * T))


def num_batch_passes(b, B, T):
    """총 배치 패스(갱신) 수 N = B*T/b. lam_norm = lam*sqrt(N), 곧 한 번의 패스만 허용될 때의 weight decay."""
    return B * T / b


# ---------------------------------------------------------------- 학습률 일정 (식 14, 15, 부록 C)

def cosine_multiplier(t_cur, T_i, eta_min=0.0, eta_max=1.0):
    """식 (14): eta = eta_min + 0.5*(eta_max - eta_min)*(1 + cos(pi*T_cur/T_i)). eta_max=1, eta_min=0이면 식 (15)."""
    return eta_min + 0.5 * (eta_max - eta_min) * (1 + math.cos(math.pi * t_cur / T_i))


def warm_restart_state(epoch, T0, Tmult):
    """누적 epoch에서 (restart 번호 i, 그 restart 안의 T_cur, 그 restart의 길이 T_i)를 돌려준다. T_cur == T_i가 되면 다음으로 넘어간다."""
    i, T_i, start = 0, T0, 0.0
    while epoch >= start + T_i:
        start += T_i
        T_i = T_i * Tmult
        i += 1
    return i, epoch - start, T_i


def warm_restart_multiplier(epoch, T0, Tmult, eta_min=0.0, eta_max=1.0):
    i, t_cur, T_i = warm_restart_state(epoch, T0, Tmult)
    return cosine_multiplier(t_cur, T_i, eta_min, eta_max)


# ---------------------------------------------------------------- EMA 해석

def ema_form(theta0, updates, d):
    """theta_t = (1-d)*theta_{t-1} - u_t (u_t는 손실 기울기에서 온 갱신, 가중치에 의존하지 않는 수열일 때)를 풀면
    theta_T = (1-d)^T theta0 - sum_t (1-d)^(T-t) u_t. 닫힌 식으로 계산한다. updates: (T, ...)
    곧 가중치는 최근 갱신들의 지수이동평균(시간 상수 1/d 스텝)에 -1을 곱한 꼴이다."""
    T = updates.shape[0]
    k = torch.arange(T - 1, -1, -1, dtype=updates.dtype).reshape(-1, *([1] * (updates.dim() - 1)))
    w = (1 - d) ** k
    return (1 - d) ** T * theta0 - (w * updates).sum(dim=0)
