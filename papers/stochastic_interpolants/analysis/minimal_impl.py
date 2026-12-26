"""Stochastic interpolants (Albergo, Boffi, Vanden-Eijnden, arXiv:2303.08797v4) 최소 구현.

끝점 x0 ~ N(m0, C0), x1 ~ N(m1, C1)이고 보간이 공간 선형(식 4.1)이면 xt = a(t)x0 + b(t)x1 + g(t)z 는 가우스라서
밀도 ρ(t), 속도장 b, 점수 s, 잡음 예측기 η 가 모두 닫힌 식입니다(부록 A, 식 A.7-A.9). 그래서
  - 학습도, 신경망도, 표본 평균(몬테카를로)도 없습니다.
  - 확률 흐름 ODE와 SDE의 끝 분포는 평균·공분산 상미분방정식을 RK4로 풀어 확인합니다(결정적 적분기).
  - KL과 손실 L_b, L_s 는 가우스 기댓값의 닫힌 식과 시간 구적(Simpson)으로 계산합니다.
모두 float64, CPU, 차원 <= 3 입니다.

기호: 코드에서 논문의 α, β, γ 는 A, B, G 로 쓰지 않고 alpha, beta, gamma 로 씁니다. 논문의 확산 계수 ϵ 는 eps 입니다.
"""
import math

import torch

DTYPE = torch.float64


def _t(t):
    return torch.as_tensor(t, dtype=DTYPE)


# --------------------------------------------------------------------------- 보간 계수 α, β, γ
class Schedule:
    """alpha, beta, gamma2(=γ^2)를 t의 함수로 둔다. γ^2 를 기본으로 두는 이유는 공분산이 γ^2 만 쓰고,
    끝점에서 γ 의 미분이 발산해도(√ 꼴) γγ̇ = (γ^2)'/2 는 유한하기 때문이다."""

    def __init__(self, name, alpha, beta, gamma2, alpha2=None, beta2=None):
        self.name = name
        self.alpha, self.beta, self.gamma2 = alpha, beta, gamma2
        self.alpha2 = alpha2 or (lambda t: alpha(t) ** 2)
        self.beta2 = beta2 or (lambda t: beta(t) ** 2)

    @staticmethod
    def _d(f, t):
        t = _t(t)
        return torch.func.jvp(f, (t,), (torch.ones_like(t),))[1]

    def gamma(self, t):
        return self.gamma2(_t(t)).clamp_min(0).sqrt()

    def alpha_dot(self, t):
        return self._d(self.alpha, t)

    def beta_dot(self, t):
        return self._d(self.beta, t)

    def gamma2_dot(self, t):
        return self._d(self.gamma2, t)

    def gamma_dot(self, t):  # 0 < t < 1 에서만 의미가 있다
        return self.gamma2_dot(t) / (2 * self.gamma(t))

    def alpha2_dot(self, t):
        return self._d(self.alpha2, t)

    def beta2_dot(self, t):
        return self._d(self.beta2, t)


def linear(a=2.0):
    """식 (4.9)(오타를 고친 α=1-t, β=t): γ = sqrt(a t (1-t)). 논문 4.9 는 a=2."""
    return Schedule(f"linear(a={a})", lambda t: 1 - t, lambda t: t, lambda t: a * t * (1 - t))


def linear_no_latent():
    """γ=0: Albergo-Vanden-Eijnden 2023, rectified flow, flow matching 의 직선 경로."""
    return Schedule("linear(γ=0)", lambda t: 1 - t, lambda t: t, lambda t: 0 * t)


def trig(gamma2=lambda t: 2 * t * (1 - t)):
    """식 (4.10): α = sqrt(1-γ^2) cos(πt/2), β = sqrt(1-γ^2) sin(πt/2)."""
    h = math.pi / 2
    return Schedule("trig", lambda t: (1 - gamma2(t)).sqrt() * torch.cos(h * t),
                    lambda t: (1 - gamma2(t)).sqrt() * torch.sin(h * t), gamma2,
                    alpha2=lambda t: (1 - gamma2(t)) * torch.cos(h * t) ** 2,
                    beta2=lambda t: (1 - gamma2(t)) * torch.sin(h * t) ** 2)


def enc_dec():
    """식 (4.11): α = cos^2(πt) 1[t<1/2], β = cos^2(πt) 1[t>1/2], γ = sin^2(πt)."""
    pi = math.pi
    return Schedule("enc-dec", lambda t: torch.where(t < 0.5, torch.cos(pi * t) ** 2, torch.zeros_like(t)),
                    lambda t: torch.where(t > 0.5, torch.cos(pi * t) ** 2, torch.zeros_like(t)),
                    lambda t: torch.sin(pi * t) ** 4)


def one_sided_linear():
    """식 (4.15) 직선: α = 1-t, β = t, 잠재변수 없음. ρ0 = N(0, I) 이고 x0 = z."""
    return Schedule("one-sided linear", lambda t: 1 - t, lambda t: t, lambda t: 0 * t)


def one_sided_vp():
    """식 (5.5): α = sqrt(1-t^2), β = t (SBDM VP 를 t = e^{-τ} 로 바꾼 것)."""
    return Schedule("one-sided VP", lambda t: (1 - t ** 2).clamp_min(0).sqrt(), lambda t: t, lambda t: 0 * t,
                    alpha2=lambda t: 1 - t ** 2)


def mirror(a=2.0):
    """식 (3.24) K = x1: α = 0, β = 1, γ^2 = a t (1-t). ρ0 = ρ1."""
    return Schedule("mirror", lambda t: 0 * t, lambda t: 1 + 0 * t, lambda t: a * t * (1 - t))


# --------------------------------------------------------------------------- 가우스 끝점의 닫힌 식
class GaussianInterpolant:
    """x0 ~ N(m0, C0), x1 ~ N(m1, C1), z ~ N(0, I) 독립. C0 = 0 이면 x0 = m0 의 점질량(정리 31)."""

    def __init__(self, m0, C0, m1, C1, sched):
        self.m0, self.C0, self.m1, self.C1 = (_t(v) for v in (m0, C0, m1, C1))
        self.s = sched
        self.d = self.m0.shape[0]
        self.I = torch.eye(self.d, dtype=DTYPE)

    # 식 (A.9)
    def mean(self, t):
        t = _t(t)
        return self.s.alpha(t) * self.m0 + self.s.beta(t) * self.m1

    def mean_dot(self, t):
        t = _t(t)
        return self.s.alpha_dot(t) * self.m0 + self.s.beta_dot(t) * self.m1

    def cov(self, t):
        t = _t(t)
        return self.s.alpha2(t) * self.C0 + self.s.beta2(t) * self.C1 + self.s.gamma2(t) * self.I

    def cov_dot(self, t):
        t = _t(t)
        return self.s.alpha2_dot(t) * self.C0 + self.s.beta2_dot(t) * self.C1 + self.s.gamma2_dot(t) * self.I

    def _Cinv_dx(self, t, x):
        return torch.linalg.solve(self.cov(t), (_t(x) - self.mean(t)).unsqueeze(-1)).squeeze(-1)

    def log_rho(self, t, x):
        C = self.cov(t)
        r = _t(x) - self.mean(t)
        quad = (r * torch.linalg.solve(C, r.unsqueeze(-1)).squeeze(-1)).sum(-1)
        return -0.5 * (quad + torch.logdet(C) + self.d * math.log(2 * math.pi))

    # 식 (4.3): 조건부 기댓값 (가우스 회귀)
    def eta0(self, t, x):
        t = _t(t)
        return self.m0 + self.s.alpha(t) * (self.C0 @ self._Cinv_dx(t, x).unsqueeze(-1)).squeeze(-1)

    def eta1(self, t, x):
        t = _t(t)
        return self.m1 + self.s.beta(t) * (self.C1 @ self._Cinv_dx(t, x).unsqueeze(-1)).squeeze(-1)

    def etaz(self, t, x):
        t = _t(t)
        return self.s.gamma(t) * self._Cinv_dx(t, x)

    # 식 (A.7), (A.8)
    def b_matrix(self, t):
        return 0.5 * self.cov_dot(t) @ torch.linalg.inv(self.cov(t))

    def b(self, t, x):
        t = _t(t)
        return self.mean_dot(t) + (self.b_matrix(t) @ (_t(x) - self.mean(t)).unsqueeze(-1)).squeeze(-1)

    def score(self, t, x):
        return -self._Cinv_dx(t, x)

    def v(self, t, x):  # 식 (2.28): E[∂t I | x]
        t = _t(t)
        return self.s.alpha_dot(t) * self.eta0(t, x) + self.s.beta_dot(t) * self.eta1(t, x)

    def b_from_etas(self, t, x):  # 식 (4.4)
        t = _t(t)
        return self.v(t, x) + self.s.gamma_dot(t) * self.etaz(t, x)

    def bF(self, t, x, eps):
        return self.b(t, x) + eps * self.score(t, x)

    def bB(self, t, x, eps):
        return self.b(t, x) - eps * self.score(t, x)

    def u_diffusive(self, t, x, a):
        """식 (3.8): γ^2 = 2a t(1-t) 일 때 u = E[∂t I - sqrt(2 a t)/sqrt(1-t) z | x]."""
        t = _t(t)
        return self.v(t, x) - math.sqrt(2 * a) * t.sqrt() / (1 - t).sqrt() * self.etaz(t, x)


# --------------------------------------------------------------------------- 결정적 적분기(RK4)
def rk4(f, y, t0, t1, n):
    """y 는 텐서의 튜플. f(t, y) -> 같은 모양의 튜플. 격자 n 칸. 모든 노드의 y 를 돌려준다."""
    h = (t1 - t0) / n
    out = [y]
    for i in range(n):
        t = t0 + i * h
        k1 = f(t, y)
        k2 = f(t + h / 2, tuple(a + h / 2 * k for a, k in zip(y, k1)))
        k3 = f(t + h / 2, tuple(a + h / 2 * k for a, k in zip(y, k2)))
        k4 = f(t + h, tuple(a + h * k for a, k in zip(y, k3)))
        y = tuple(a + h / 6 * (p + 2 * q + 2 * r + s) for a, p, q, r, s in zip(y, k1, k2, k3, k4))
        out.append(y)
    return out


def affine_drift(gi, eps=0.0, kind="F"):
    """b + eps*s (kind F) 또는 b - eps*s (kind B)를 a(t) + A(t) x 로 쓴다."""
    sign = 1.0 if kind == "F" else -1.0

    def fn(t):
        t = _t(t)
        Ci = torch.linalg.inv(gi.cov(t))
        A = gi.b_matrix(t) - sign * eps * Ci
        a = gi.mean_dot(t) - A @ gi.mean(t)
        return a, A

    return fn


def moments(drift, eps, m, S, t0=0.0, t1=1.0, n=400):
    """dX = (a + A X) dt + sqrt(2 eps) dW 의 평균·공분산 ODE 를 RK4 로 푼다. 노드별 (m, S) 목록."""

    def f(t, y):
        mm, SS = y
        a, A = drift(t)
        return a + A @ mm, A @ SS + SS @ A.T + 2 * eps * torch.eye(SS.shape[0], dtype=DTYPE)

    return rk4(f, (_t(m), _t(S)), t0, t1, n)


def flow_map(drift, d, t0=0.0, t1=1.0, n=400):
    """ODE dX = (a + A X) dt 의 흐름 X_t1(x) = M x + c, 그리고 ∫ tr A dt 를 돌려준다."""

    def f(t, y):
        M, c, ld = y
        a, A = drift(t)
        return A @ M, A @ c + a, torch.trace(A)

    out = rk4(f, (torch.eye(d, dtype=DTYPE), torch.zeros(d, dtype=DTYPE), torch.zeros((), dtype=DTYPE)), t0, t1, n)
    return out[-1]


def kl_gauss(m1, S1, m2, S2):
    """KL( N(m1,S1) || N(m2,S2) )."""
    d = m1.shape[0]
    S2i = torch.linalg.inv(S2)
    r = m2 - m1
    return 0.5 * (torch.trace(S2i @ S1) + r @ S2i @ r - d + torch.logdet(S2) - torch.logdet(S1))


def simpson(vals, h):
    n = len(vals) - 1
    assert n % 2 == 0
    v = torch.stack(list(vals)) if not torch.is_tensor(vals) else vals
    return h / 3 * (v[0] + v[-1] + 4 * v[1:-1:2].sum(0) + 2 * v[2:-1:2].sum(0))


# --------------------------------------------------------------------------- 가우스 기댓값
def e_dot(P, q, D, c, m, C):
    """x ~ N(m, C) 에서 E[(P x + q)·(D x + c)]."""
    return (torch.trace(P.T @ D @ C) + m @ P.T @ D @ m + m @ P.T @ c + q @ D @ m + q @ c)


class AffinePerturbation:
    """δ(t, x) = c(t) + D(t) x. 결정적 매끄러운 섭동(시드 고정). kappa 가 크기."""

    def __init__(self, d, kappa, seed):
        g = torch.Generator().manual_seed(seed)
        self.w = torch.randn(d, generator=g, dtype=DTYPE)
        self.R = torch.randn(d, d, generator=g, dtype=DTYPE)
        self.phi = float(torch.rand(1, generator=g)) * 6.28
        self.kappa = kappa

    def c(self, t):
        return self.kappa * self.w * torch.sin(2 * math.pi * _t(t) + self.phi)

    def D(self, t):
        return self.kappa * self.R * (1 + _t(t)) / 2


def fp_kl_experiment(gi, eps, kb, ks, n=400, seed=0):
    """정리 23 설정. 모델 드리프트 b̂ = b + δ_b, 점수 ŝ = s + δ_s, b̂F = b̂ + eps ŝ.
    ρ̂ 는 가우스 모멘트 ODE 로, KL(ρ1 || ρ̂(1)) 은 닫힌 식, L_b, L_s 는 가우스 기댓값 + Simpson 으로 구한다.
    반환: KL, 식 (2.41) 우변, 식 (2.42) 우변, ΔL_b, ΔL_s, 식 (2.45) 인쇄본·유도본, ½∫E|δ|^2 와의 비교."""
    d = gi.d
    db, ds = AffinePerturbation(d, kb, seed + 1), AffinePerturbation(d, ks, seed + 2)
    base = affine_drift(gi, eps, "F")

    def model_drift(t):
        a, A = base(t)
        c = a + db.c(t) + eps * ds.c(t)
        D = A + db.D(t) + eps * ds.D(t)
        return c, D

    # b̂F - bF = δ_b + eps δ_s 가 맞게 구성되었는지는 테스트에서 확인한다.
    nodes = moments(model_drift, eps, gi.m0, gi.C0, 0.0, 1.0, n)
    mh1, Sh1 = nodes[-1]
    kl = float(kl_gauss(gi.m1, gi.C1, mh1, Sh1))
    h = 1.0 / n
    t_nodes = [i * h for i in range(n + 1)]
    f_cross, f_fisher, f_dbF, f_Lb, f_Ls, f_b2, f_s2, f_Lb0, f_Ls0 = ([] for _ in range(9))
    for t, (mh, Sh) in zip(t_nodes, nodes):
        m, C = gi.mean(t), gi.cov(t)
        Ci, Shi = torch.linalg.inv(C), torch.linalg.inv(Sh)
        P, q = Ci - Shi, Shi @ mh - Ci @ m          # ∇log ρ̂ - ∇log ρ = P x + q
        cF = db.c(t) + eps * ds.c(t)
        DF = db.D(t) + eps * ds.D(t)
        e_cross = e_dot(P, q, DF, cF, m, C)
        e_fish = e_dot(P, q, P, q, m, C)
        e_dbF = e_dot(DF, cF, DF, cF, m, C)
        f_cross.append(e_cross); f_fisher.append(e_fish); f_dbF.append(e_dbF)
        e_b2 = e_dot(db.D(t), db.c(t), db.D(t), db.c(t), m, C)
        e_s2 = e_dot(ds.D(t), ds.c(t), ds.D(t), ds.c(t), m, C)
        f_b2.append(e_b2); f_s2.append(e_s2)
        # 손실 (2.13): E[½|b̂|^2 - ẋ·b̂],  E[ẋ·(a+Ax)] = ṁ·(a+Am) + ½ tr(A Ċ)
        Ab = gi.b_matrix(t); ab = gi.mean_dot(t) - Ab @ m
        for (cc, DD, store) in ((db.c(t), db.D(t), f_Lb), (torch.zeros(d, dtype=DTYPE), torch.zeros(d, d, dtype=DTYPE), f_Lb0)):
            a_, A_ = ab + cc, Ab + DD
            store.append(0.5 * e_dot(A_, a_, A_, a_, m, C) - (gi.mean_dot(t) @ (a_ + A_ @ m) + 0.5 * torch.trace(A_ @ gi.cov_dot(t))))
        # 손실 (2.16): E[½|ŝ|^2 + γ^{-1} z·ŝ],  γ^{-1} E[z·(a+Ax)] = tr A
        As = -Ci; as_ = Ci @ m
        for (cc, DD, store) in ((ds.c(t), ds.D(t), f_Ls), (torch.zeros(d, dtype=DTYPE), torch.zeros(d, d, dtype=DTYPE), f_Ls0)):
            a_, A_ = as_ + cc, As + DD
            store.append(0.5 * e_dot(A_, a_, A_, a_, m, C) + torch.trace(A_))
    S = lambda v: float(simpson(torch.stack(v), h))
    rhs_241 = S(f_cross) - eps * S(f_fisher)
    bound_242 = S(f_dbF) / (4 * eps) if eps > 0 else float("nan")
    dLb = S(f_Lb) - S(f_Lb0)
    dLs = S(f_Ls) - S(f_Ls0)
    return {
        "eps": eps, "kappa_b": kb, "kappa_s": ks, "KL": kl,
        "lemma22_rhs_2.41": rhs_241, "bound_2.42": bound_242,
        "dLb": dLb, "dLs": dLs, "half_int_E_db2": 0.5 * S(f_b2), "half_int_E_ds2": 0.5 * S(f_s2),
        "bound_2.45_printed": (dLb + eps / 2 * dLs) / (2 * eps),
        "bound_2.45_derived": (dLb + eps ** 2 * dLs) / eps,
    }


def lemma21_experiment(gi, kb, n=400, seed=0):
    """보조정리 21: 같은 시작 밀도에서 ODE 드리프트만 b̂ = b + δ_b. KL(ρ1||ρ̂(1)) 대 식 (2.39)."""
    d = gi.d
    db = AffinePerturbation(d, kb, seed + 1)
    base = affine_drift(gi, 0.0, "F")

    def model_drift(t):
        a, A = base(t)
        return a + db.c(t), A + db.D(t)

    nodes = moments(model_drift, 0.0, gi.m0, gi.C0, 0.0, 1.0, n)
    kl = float(kl_gauss(gi.m1, gi.C1, *nodes[-1]))
    h = 1.0 / n
    vals = []
    for i, (mh, Sh) in enumerate(nodes):
        t = i * h
        m, C = gi.mean(t), gi.cov(t)
        P, q = torch.linalg.inv(C) - torch.linalg.inv(Sh), torch.linalg.inv(Sh) @ mh - torch.linalg.inv(C) @ m
        vals.append(e_dot(P, q, db.D(t), db.c(t), m, C))
    return {"KL": kl, "lemma21_rhs_2.39": float(simpson(torch.stack(vals), h))}


# --------------------------------------------------------------------------- 5절: DDIM형 갱신, 정류
def ddim_scheme_final(gi, N):
    """정리 45, 식 (5.14). 한쪽 보간(ρ0 = N(0,I), C0 = I)에서 정확한 η_z 로 N 칸. X_1 = z.
    갱신이 x 에 대한 아핀이므로 평균·공분산을 닫힌 식으로 전파한다(표본 없음). t=1 의 (평균, 공분산)을 돌려준다."""
    s = gi.s
    m, S = torch.zeros(gi.d, dtype=DTYPE), gi.I.clone()          # X_1 = z ~ N(0, I) at t_1 = 1/N
    for j in range(1, N):
        tj, tn = j / N, (j + 1) / N
        al, be, aln, ben = (_t(f(_t(v))) for f, v in ((s.alpha, tj), (s.beta, tj), (s.alpha, tn), (s.beta, tn)))
        Ci = torch.linalg.inv(gi.cov(tj))
        # η_z(t, x) = α C^{-1}(x - m(t))  (C0 = I, m0 = 0, γ = 0)
        Ez = al * Ci
        K = (ben / be) * gi.I + (aln - al * ben / be) * Ez
        c = -(aln - al * ben / be) * Ez @ gi.mean(tj)
        m, S = K @ m + c, K @ S @ K.T
    return m, S


def ddim_form_gap(gi, t, s_, x):
    """식 (5.14)의 갱신 = β(s) η1(t,x) + α(s) η_z(t,x) (DDIM 꼴)인지: 두 식의 차를 돌려준다."""
    sc = gi.s
    t, s_ = _t(t), _t(s_)
    lhs = (sc.beta(s_) / sc.beta(t)) * _t(x) + (sc.alpha(s_) - sc.alpha(t) * sc.beta(s_) / sc.beta(t)) * gi.etaz_os(t, x)
    rhs = sc.beta(s_) * gi.eta1(t, x) + sc.alpha(s_) * gi.etaz_os(t, x)
    return (lhs - rhs).abs().max()


def _etaz_os(self, t, x):
    """한쪽 보간에서 η_z^os = E[z | x] = α C^{-1}(x - m) (x0 = z, C0 = I, m0 = 0)."""
    return self.eta0(t, x)


GaussianInterpolant.etaz_os = _etaz_os


def rectified_check(gi, n=400):
    """정리 47. 완벽한 ODE 흐름 X_{t=1}(x) = M x + c 로 새 보간 x_rec = α x0 + β X1(x0)를 만들고,
    그 확률 흐름 속도(가우스 회귀로 구함)가 직선 α x + β X1(x) 를 따르는지, 끝 흐름이 같은지 본다.
    gi 의 γ 는 0 이 아니어도 된다(정류는 x0 만 쓴다). 반환: (끝 흐름 행렬 차, 끝점 공분산 차, 직선성 오차)."""
    d = gi.d
    M, c, _ = flow_map(affine_drift(gi, 0.0, "F"), d, n=n)
    s = gi.s
    C0, m0 = gi.C0, gi.m0

    def rec_drift(t):
        t = _t(t)
        al, be, ald, bed = s.alpha(t), s.beta(t), s.alpha_dot(t), s.beta_dot(t)
        # x_rec = (al I + be M) x0 + be c,  ẋ_rec = (ald I + bed M) x0 + bed c  (x0 ~ N(m0, C0))
        Lx = al * gi.I + be * M
        Lv = ald * gi.I + bed * M
        Cx = Lx @ C0 @ Lx.T
        A = Lv @ C0 @ Lx.T @ torch.linalg.inv(Cx)
        mx, mv = Lx @ m0 + be * c, Lv @ m0 + bed * c
        return mv - A @ mx, A

    M2, c2, _ = flow_map(rec_drift, d, n=n)
    # 직선성: X_t^rec(x) = α x + β X1(x) 가 모든 t 에서 성립하는지 (t = 0.3, 0.7)
    errs = []
    for t_chk in (0.3, 0.7):
        k = int(round(t_chk * n))
        Mt, ct, _ = flow_map(rec_drift, d, 0.0, k / n, n=k)
        errs.append(float((Mt - (s.alpha(_t(k / n)) * gi.I + s.beta(_t(k / n)) * M)).abs().max()
                          + (ct - s.beta(_t(k / n)) * c).abs().max()))
    return float((M2 - M).abs().max() + (c2 - c).abs().max()), max(errs)
