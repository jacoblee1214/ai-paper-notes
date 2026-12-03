"""Adam(Kingma & Ba, ICLR 2015, arXiv:1412.6980)의 최소 구현과 식 검산 도구.

학습하지 않는다. 갱신 규칙(알고리즘 1, 알고리즘 2)을 무작위 텐서나 닫힌 식의 기울기 수열에 적용해
논문의 식과 성질(편향 보정, 스텝 크기 상한, 기울기 크기 불변성, AdaMax 극한)을 확인한다.
모델, 데이터셋, 손실 함수는 쓰지 않는다. 기울기 수열은 우리가 정한 숫자이거나 무작위 텐서이다.

구성
  AdamState, adam_step      알고리즘 1 (식 그대로)
  adam_step_efficient       2절 끝의 "조금 더 효율적인" 계산 순서 (alpha_t, epsilon-hat)
  adam_step_nobias          편향 보정 없는 판 (논문 5절의 RMSProp + momentum)
  amsgrad_step              Reddi 외(arXiv:1904.09237)의 AMSGrad (v의 단조 최댓값)
  adamax_step               알고리즘 2 (AdaMax, 7.1절)
  lp_norm_second_moment     식 (6)-(7), p 일반화
  one_spike_ratio, worst_case_ratio   2.1절 스텝 크기 상한의 닫힌 식
  reddi_run                 Reddi 외 3절의 1차원 반례를 순수 산술로 돌린다
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch


# ---------------------------------------------------------------- 알고리즘 1

@dataclass
class AdamState:
    m: torch.Tensor
    v: torch.Tensor
    t: int = 0
    vmax: torch.Tensor | None = None  # AMSGrad용

    @staticmethod
    def zeros_like(theta: torch.Tensor) -> "AdamState":
        return AdamState(torch.zeros_like(theta), torch.zeros_like(theta))


def adam_step(theta, g, st: AdamState, alpha=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    """알고리즘 1. theta - alpha * m_hat / (sqrt(v_hat) + eps). eps는 sqrt 바깥이다(논문 그대로)."""
    st.t += 1
    st.m = beta1 * st.m + (1 - beta1) * g
    st.v = beta2 * st.v + (1 - beta2) * g * g
    m_hat = st.m / (1 - beta1 ** st.t)
    v_hat = st.v / (1 - beta2 ** st.t)
    return theta - alpha * m_hat / (v_hat.sqrt() + eps)


def adam_step_efficient(theta, g, st: AdamState, alpha=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    """2절 끝의 순서: alpha_t = alpha*sqrt(1-b2^t)/(1-b1^t), theta -= alpha_t * m/(sqrt(v) + eps_hat).
    eps_hat = eps*sqrt(1-b2^t)이어야 알고리즘 1과 같다(논문은 eps_hat이라고만 쓴다)."""
    st.t += 1
    st.m = beta1 * st.m + (1 - beta1) * g
    st.v = beta2 * st.v + (1 - beta2) * g * g
    alpha_t = alpha * math.sqrt(1 - beta2 ** st.t) / (1 - beta1 ** st.t)
    eps_hat = eps * math.sqrt(1 - beta2 ** st.t)
    return theta - alpha_t * st.m / (st.v.sqrt() + eps_hat)


def adam_step_nobias(theta, g, st: AdamState, alpha=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    """편향 보정을 뺀 판(논문 5절: RMSProp with momentum)."""
    st.t += 1
    st.m = beta1 * st.m + (1 - beta1) * g
    st.v = beta2 * st.v + (1 - beta2) * g * g
    return theta - alpha * st.m / (st.v.sqrt() + eps)


def amsgrad_step(theta, g, st: AdamState, alpha=1e-3, beta1=0.9, beta2=0.999, eps=0.0):
    """Reddi 외 알고리즘 2. 편향 보정 없음, v_hat = max(v_hat_prev, v)."""
    st.t += 1
    st.m = beta1 * st.m + (1 - beta1) * g
    st.v = beta2 * st.v + (1 - beta2) * g * g
    st.vmax = st.v.clone() if st.vmax is None else torch.maximum(st.vmax, st.v)
    return theta - alpha * st.m / (st.vmax.sqrt() + eps)


# ---------------------------------------------------------------- 알고리즘 2 (AdaMax)

@dataclass
class AdaMaxState:
    m: torch.Tensor
    u: torch.Tensor
    t: int = 0

    @staticmethod
    def zeros_like(theta):
        return AdaMaxState(torch.zeros_like(theta), torch.zeros_like(theta))


def adamax_step(theta, g, st: AdaMaxState, alpha=2e-3, beta1=0.9, beta2=0.999):
    """알고리즘 2. u_t = max(beta2*u_{t-1}, |g_t|), theta -= alpha/(1-b1^t) * m/u. (u=0이면 0으로 둔다.)"""
    st.t += 1
    st.m = beta1 * st.m + (1 - beta1) * g
    st.u = torch.maximum(beta2 * st.u, g.abs())
    step = (alpha / (1 - beta1 ** st.t)) * st.m / st.u
    return theta - torch.nan_to_num(step, nan=0.0)


def lp_norm_second_moment(grads, beta2: float, p: float) -> float:
    """식 (6)-(7)의 v_t^{1/p}를 로그 합 지수로 계산한다(p가 커도 안정).
    v_t = (1-b2^p) * sum_i b2^{p(t-i)} |g_i|^p  (v_0 = 0). 반환값은 (v_t)^{1/p}."""
    t = len(grads)
    logs = [p * (t - i) * math.log(beta2) + p * math.log(abs(g)) for i, g in enumerate(grads, start=1) if g != 0]
    mx = max(logs)
    lse = mx + math.log(sum(math.exp(x - mx) for x in logs))
    return math.exp((math.log1p(-beta2 ** p) + lse) / p)


def inf_norm_explicit(grads, beta2: float) -> float:
    """식 (11): max(b2^{t-1}|g_1|, ..., b2|g_{t-1}|, |g_t|)."""
    t = len(grads)
    return max(beta2 ** (t - i) * abs(g) for i, g in enumerate(grads, start=1))


# ---------------------------------------------------------------- 2.1절: 스텝 크기 상한

def _ab(beta1, beta2, t):
    """시점 t에서 m_hat = sum a_i g_i, v_hat = sum b_i g_i^2 의 가중치 (i = 1..t)."""
    a = [(1 - beta1) * beta1 ** (t - i) / (1 - beta1 ** t) for i in range(1, t + 1)]
    b = [(1 - beta2) * beta2 ** (t - i) / (1 - beta2 ** t) for i in range(1, t + 1)]
    return a, b


def one_spike_ratio(beta1, beta2, t):
    """기울기가 시점 t 이전에 모두 0이고 t에서만 0이 아닐 때 |m_hat/sqrt(v_hat)| (eps=0)."""
    return (1 - beta1) / (1 - beta1 ** t) * math.sqrt((1 - beta2 ** t) / (1 - beta2))


def worst_case_ratio(beta1, beta2, t):
    """모든 기울기 수열(스칼라)에 대한 sup |m_hat/sqrt(v_hat)|의 닫힌 식과 그 수열.
    m_hat = a.g (선형), v_hat = sum b_i g_i^2 이므로 Cauchy-Schwarz로 sup = sqrt(sum a_i^2 / b_i),
    등호는 g_i proportional to a_i/b_i 일 때이다."""
    a, b = _ab(beta1, beta2, t)
    sup = math.sqrt(sum(ai * ai / bi for ai, bi in zip(a, b)))
    g = [ai / bi for ai, bi in zip(a, b)]
    return sup, g


def worst_case_limit(beta1, beta2):
    """t -> infinity에서 worst_case_ratio의 극한. beta1^2 < beta2이면 유한하다."""
    gamma2 = beta1 ** 2 / beta2
    if gamma2 >= 1:
        return math.inf
    return (1 - beta1) / math.sqrt(1 - beta2) / math.sqrt(1 - gamma2)


def adamax_worst_ratio(beta1, beta2, t):
    """AdaMax의 sup |m_hat / u_t| (m_hat = m/(1-b1^t)). |g_i| <= u_t / b2^{t-i}이므로
    sup = sum_i w_i / b2^{t-i}, w_i = (1-b1) b1^{t-i}/(1-b1^t); g_i = u_t b2^{-(t-i)}에서 달성된다."""
    return sum((1 - beta1) * beta1 ** (t - i) / (1 - beta1 ** t) / beta2 ** (t - i) for i in range(1, t + 1))


def run_scalar_adam(grads, alpha=1.0, beta1=0.9, beta2=0.999, eps=0.0):
    """스칼라 기울기 수열을 알고리즘 1에 넣고 시점별 갱신량 Delta_t를 돌려준다(순수 파이썬)."""
    m = v = 0.0
    out = []
    for t, g in enumerate(grads, start=1):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        denom = math.sqrt(v / (1 - beta2 ** t)) + eps
        out.append(alpha * (m / (1 - beta1 ** t)) / denom if denom > 0 else 0.0)  # g가 계속 0이면 갱신 0
    return out


# ---------------------------------------------------------------- Reddi 외 3절의 반례

def reddi_run(C=3.0, T=3000, alpha=0.9, beta1=0.0, beta2=None, method="adam", eps=0.0, x1=1.0):
    """f_t(x) = C x (t mod 3 = 1), -x (그 외), x in [-1, 1]. 최적은 x = -1 (3스텝 합 C-2 > 0이므로 -1이 최소).
    갱신: x_{t+1} = clip(x_t - alpha/sqrt(t) * m_t / (sqrt(v_t) + eps)). 편향 보정은 method에 따라.
      method: "adam"        Reddi의 Adam(편향 보정 없음)
              "adam_debias" 논문 알고리즘 1의 편향 보정을 넣은 판(스텝 크기 alpha_t = alpha/sqrt(t) 그대로)
              "amsgrad"     v_hat = max(v_hat, v)
    beta2 = None이면 Reddi의 선택 1/(1+C^2). 반환: (x 궤적, 누적 regret, 시점별 기울기)
    순수 파이썬 스칼라 연산이다(모델, 데이터 없음)."""
    if beta2 is None:
        beta2 = 1.0 / (1.0 + C * C)
    x, m, v, vmax = x1, 0.0, 0.0, 0.0
    xs, regret = [x], 0.0
    reg_list = []
    for t in range(1, T + 1):
        g = C if t % 3 == 1 else -1.0
        # regret: f_t(x_t) - f_t(-1)
        regret += g * x - g * (-1.0)
        reg_list.append(regret)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        if method == "adam":
            mh, vh = m, v
        elif method == "adam_debias":
            mh, vh = m / (1 - beta1 ** t), v / (1 - beta2 ** t)
        elif method == "amsgrad":
            vmax = max(vmax, v)
            mh, vh = m, vmax
        else:
            raise ValueError(method)
        x = x - alpha / math.sqrt(t) * mh / (math.sqrt(vh) + eps)
        x = max(-1.0, min(1.0, x))
        xs.append(x)
    return xs, reg_list
