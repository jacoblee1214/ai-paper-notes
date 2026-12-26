"""DMD(분포 일치 증류)의 최소 구현. 학습·가중치·데이터·표본 평균(몬테카를로) 없음. PyTorch float64, CPU.

실제 모델 없이 끝점이 가우스인 닫힌 식에서 논문의 식을 확인한다.
  - 진짜 분포 p_real = N(m_r, C_r), 생성기 G(z) = mu + L z (z ~ N(0, I)) 이므로 p_fake = N(mu, L L^T).
  - 확산된 분포 q_t: x_t = alpha x + sigma eps  ->  N(alpha m, alpha^2 C + sigma^2 I).
  - 기댓값은 닫힌 식(스타인 항등식)이나 결정적 가우스-에르미트 구적으로만 계산한다.
식 번호는 arXiv:2311.18828v4 기준.
"""
import math

import torch

DTYPE = torch.float64


def T(x):
    return torch.as_tensor(x, dtype=DTYPE)


# ---- 잡음 스케줄: alpha_t = cos(pi t / 2), sigma_t = sin(pi t / 2), t in (0, 1) -----------------
def alpha_sigma(t):
    t = T(t)
    return torch.cos(math.pi * t / 2), torch.sin(math.pi * t / 2)


# ---- 확산된 가우스의 점수와 평균 예측 (식 3, 4, 11) -------------------------------------------
def cov_t(C, a, s):
    """q_t 의 공분산 alpha^2 C + sigma^2 I."""
    return a * a * C + s * s * torch.eye(C.shape[0], dtype=DTYPE)


def score_t(xt, m, C, a, s):
    """가우스 N(m, C)를 확산한 분포의 점수 -(alpha^2 C + sigma^2 I)^-1 (x_t - alpha m). xt: (..., d)."""
    S = cov_t(C, a, s)
    return -torch.linalg.solve(S, (xt - a * m).T).T


def mu_pred(xt, m, C, a, s):
    """평균(데이터) 예측 E[x0 | x_t] = m + alpha C (alpha^2 C + sigma^2 I)^-1 (x_t - alpha m)."""
    S = cov_t(C, a, s)
    return m + a * torch.linalg.solve(S, (xt - a * m).T).T @ C.T


def score_from_mu(xt, mu, a, s):
    """식 (4)/(5): s = -(x_t - alpha mu(x_t)) / sigma^2."""
    return -(xt - a * mu) / (s * s)


def eps_from_mu(xt, mu, a, s):
    """식 (11): eps = (x_t - alpha mu) / sigma."""
    return (xt - a * mu) / s


def mu_from_eps(xt, eps, a, s):
    """식 (11): mu = (x_t - sigma eps) / alpha."""
    return (xt - s * eps) / a


# ---- 가우스 KL ---------------------------------------------------------------------------------
def kl_gauss(m1, C1, m0, C0):
    """KL(N(m1, C1) || N(m0, C0))."""
    d = m1.shape[0]
    iC0 = torch.linalg.inv(C0)
    dm = (m0 - m1)
    return 0.5 * (torch.trace(iC0 @ C1) + dm @ iC0 @ dm - d
                  + torch.logdet(C0) - torch.logdet(C1))


def diffused_kl(mu, L, m_r, C_r, a, s):
    """KL_t = KL(q_t^fake || q_t^real), p_fake = N(mu, L L^T)  (식 1 을 잡음 수준 t 에서)."""
    Cf = L @ L.T
    return kl_gauss(a * mu, cov_t(Cf, a, s), a * m_r, cov_t(C_r, a, s))


# ---- 분포 일치 기울기: 닫힌 식 (식 7 의 기댓값, w_t = 1) ----------------------------------------
def dm_grad_closed(mu, L, m_r, C_r, a, s):
    """E_{z,eps}[ alpha (s_fake - s_real)(x_t) dG/dtheta ] 의 닫힌 식.

    E[s_fake(x_t)] = 0 (log p 의 점수의 기댓값은 0)이고 E[s_real(x_t)] = -Sr^-1 alpha (mu - m_r),
    E[s(x_t) z^T] = -S^-1 alpha L (스타인 항등식, x_t 의 z 에 대한 계수가 alpha L).
      g_mu = alpha^2 Sr^-1 (mu - m_r)
      g_L  = alpha^2 (Sr^-1 - Sf^-1) L,    Sr = alpha^2 C_r + sigma^2 I,  Sf = alpha^2 L L^T + sigma^2 I
    """
    Sr = cov_t(C_r, a, s)
    Sf = cov_t(L @ L.T, a, s)
    g_mu = a * a * torch.linalg.solve(Sr, mu - m_r)
    g_L = a * a * (torch.linalg.inv(Sr) - torch.linalg.inv(Sf)) @ L
    return g_mu, g_L


def dm_grad_stale(mu, L, mu_old, L_old, m_r, C_r, a, s):
    """가짜 점수를 한 스텝 전(오래된) 생성기 N(mu_old, L_old L_old^T) 에서 가져왔을 때의 g_mu.

    E[s_fake_old(x_t)] = -Sf_old^-1 alpha (mu - mu_old) 가 0 이 아니라서 편향이 생긴다.
      g_mu = alpha^2 Sr^-1 (mu - m_r) - alpha^2 Sf_old^-1 (mu - mu_old)
    """
    Sr = cov_t(C_r, a, s)
    Sfo = cov_t(L_old @ L_old.T, a, s)
    return a * a * torch.linalg.solve(Sr, mu - m_r) - a * a * torch.linalg.solve(Sfo, mu - mu_old)


# ---- 식 (7)을 그대로 구현한 대리 손실 (결정적 가우스-에르미트 구적, d = 1) ---------------------
def gh_nodes(n):
    """표준 정규 N(0,1)에 대한 가우스-에르미트 구적 점과 가중치(확률 가중치, 합 1)."""
    import numpy as np
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return T(x), T(w) / math.sqrt(2 * math.pi)


def dm_surrogate_grad_1d(mu, L, m_r, C_r, a, s, n=60, mu_fake=None, L_fake=None, weight=None):
    """식 (7) 구현: loss = sum_k w_k * stopgrad[ w_t alpha (s_fake - s_real)(x_t) ] * G(z) 를 autograd 로 한 번 미분.

    mu, L: 생성기 파라미터(스칼라 텐서, d=1). mu_fake, L_fake: 가짜 점수의 분포(기본: 현재 생성기). weight: w_t.
    반환 (d loss / d mu, d loss / d L).
    """
    mu = T(mu).clone().requires_grad_(True)
    L = T(L).clone().requires_grad_(True)
    zs, wz = gh_nodes(n)
    es, we = gh_nodes(n)
    Z, E = torch.meshgrid(zs, es, indexing="ij")
    W = torch.outer(wz, we)
    G = mu + L * Z
    xt = a * G + s * E
    mf = mu.detach() if mu_fake is None else T(mu_fake)
    Lf = L.detach() if L_fake is None else T(L_fake)
    m_r, C_r = T(m_r).reshape(1), T(C_r).reshape(1, 1)
    sf = score_t(xt.detach().reshape(-1, 1), mf.reshape(1), (Lf * Lf).reshape(1, 1), a, s).reshape(xt.shape)
    sr = score_t(xt.detach().reshape(-1, 1), m_r, C_r, a, s).reshape(xt.shape)
    wt = 1.0 if weight is None else weight
    target = (wt * a * (sf - sr)).detach()
    loss = (W * target * G).sum()
    loss.backward()
    return mu.grad.detach(), L.grad.detach()


# ---- 가우스 혼합 진짜 분포의 점수와 구적 기울기 (d = 1) ---------------------------------------
def mixture_score_t(x, ws, ms, ss, a, s):
    """sum_k w_k N(m_k, s_k^2) 를 확산한 분포의 점수. x: (n,)."""
    ws, ms, ss = T(ws), T(ms), T(ss)
    v = a * a * ss * ss + s * s                       # (K,)
    d = x[:, None] - a * ms[None, :]                  # (n, K)
    logp = torch.log(ws)[None, :] - 0.5 * torch.log(2 * math.pi * v)[None, :] - 0.5 * d * d / v[None, :]
    r = torch.softmax(logp, dim=1)
    return (r * (-d / v[None, :])).sum(1)


def mixture_logp_t(x, ws, ms, ss, a, s):
    ws, ms, ss = T(ws), T(ms), T(ss)
    v = a * a * ss * ss + s * s
    d = x[:, None] - a * ms[None, :]
    logp = torch.log(ws)[None, :] - 0.5 * torch.log(2 * math.pi * v)[None, :] - 0.5 * d * d / v[None, :]
    return torch.logsumexp(logp, dim=1)


def mixture_grad_mu(mu, s_f, ws, ms, ss, a, s, n=100):
    """생성기 G = mu + s_f z (s_f 고정)의 분포 일치 기울기 g_mu = -alpha E[s_real(x_t)] (E[s_fake] = 0).
    x_t ~ N(alpha mu, alpha^2 s_f^2 + sigma^2)  (구적)."""
    xs, w = gh_nodes(n)
    sd = math.sqrt(float(a * a * s_f * s_f + s * s))
    x = a * T(mu) + sd * xs
    return -a * (w * mixture_score_t(x, ws, ms, ss, a, s)).sum()


def mixture_kl(mu, s_f, ws, ms, ss, a, s, n=100):
    """KL(N(mu, s_f^2) 의 확산 || 혼합의 확산) (구적)."""
    xs, w = gh_nodes(n)
    v = float(a * a * s_f * s_f + s * s)
    x = a * T(mu) + math.sqrt(v) * xs
    logq = -0.5 * (x - a * T(mu)) ** 2 / v - 0.5 * math.log(2 * math.pi * v)
    return (w * (logq - mixture_logp_t(x, ws, ms, ss, a, s))).sum()


def zeros_of(f, lo, hi, n=801):
    """f 의 부호 변화 구간을 이분법으로 풀어 영점을 반환."""
    xs = torch.linspace(lo, hi, n, dtype=DTYPE)
    ys = torch.stack([f(x) for x in xs])
    out = []
    for i in range(n - 1):
        if ys[i] == 0:
            out.append(float(xs[i]))
        elif ys[i] * ys[i + 1] < 0:
            l, h = float(xs[i]), float(xs[i + 1])
            fl = float(ys[i])
            for _ in range(60):
                mid = 0.5 * (l + h)
                fm = float(f(T(mid)))
                if fm * fl > 0:
                    l, fl = mid, fm
                else:
                    h = mid
            out.append(0.5 * (l + h))
    return out


# ---- 잡음 수준 가중 (식 8) ---------------------------------------------------------------------
def folded_normal_mean(mean, var):
    """E|N(mean, var)|."""
    sd = math.sqrt(var)
    return sd * math.sqrt(2 / math.pi) * math.exp(-mean * mean / (2 * var)) + mean * math.erf(mean / (sd * math.sqrt(2)))


def expected_norm_1d(mu, s_f, m_r, s_r, a, s):
    """식 (8)의 분모 mean|mu_real(x_t) - x| 의 기댓값(x = mu + s_f z, x_t = alpha x + sigma eps). 폐쇄형 접힌 정규."""
    a, s = float(a), float(s)
    k = a * s_r ** 2 / (a * a * s_r ** 2 + s * s)   # mu_real(x_t) = m_r + k (x_t - alpha m_r)
    mean = (1 - a * k) * (m_r - mu)
    var = (1 - a * k) ** 2 * s_f ** 2 + k * k * s * s
    return folded_normal_mean(mean, var)


def weights(kind, a, s, norm=None):
    """가중 w_t. 'dmd'(식 8, norm = mean|mu_real - x|), 'dreamfusion' (sigma/alpha), 'vsd' (sigma^3/alpha), 'none'."""
    a, s = float(a), float(s)
    if kind == "dmd":
        return s * s / a / norm
    if kind == "dreamfusion":
        return s / a
    if kind == "vsd":
        return s ** 3 / a
    return 1.0


# ---- 회귀 목표: 가우스의 확률 흐름 ODE 사상 (식 9 의 y) ----------------------------------------
def pf_ode_velocity(x, t, m, s_data):
    """x_t = alpha x0 + sigma eps, 데이터 N(m, s_data^2) 의 확률 흐름 ODE 속도 dx/dt = (alpha'/alpha) x - (1/2)(g^2) score.
    g^2 = d(sigma^2)/dt - 2 (alpha'/alpha) sigma^2 (VP/EDM 일반형)."""
    t = T(t).clone().requires_grad_(True)
    a, s = alpha_sigma(t)
    da = torch.autograd.grad(a, t, retain_graph=True)[0]
    ds2 = torch.autograd.grad(s * s, t)[0]
    f = da / a
    g2 = ds2 - 2 * f * s * s
    v = a * a * s_data ** 2 + s * s
    score = -(x - a * m) / v
    return (f * x - 0.5 * g2 * score).detach()


def pf_ode_map(z, m, s_data, steps=400):
    """t: 1 -> t_end 로 RK4 적분(결정적). 끝 사상 y(z). t_end = 1e-3 (alpha = 1 근처)."""
    t0, t1 = 1.0 - 1e-6, 1e-3
    x = z.clone()   # t=1 에서 x = sigma eps = z (alpha = 0)
    h = (t1 - t0) / steps
    t = t0
    for _ in range(steps):
        k1 = pf_ode_velocity(x, t, m, s_data)
        k2 = pf_ode_velocity(x + 0.5 * h * k1, t + 0.5 * h, m, s_data)
        k3 = pf_ode_velocity(x + 0.5 * h * k2, t + 0.5 * h, m, s_data)
        k4 = pf_ode_velocity(x + h * k3, t + h, m, s_data)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return x
