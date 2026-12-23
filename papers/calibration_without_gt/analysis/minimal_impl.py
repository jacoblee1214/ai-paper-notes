"""Calibration without Ground Truth (arXiv:2601.19862) 최소 구현.

이산 보고값과 고정된 결합 분포 D(Q0, Q1)에서 다음을 계산한다. 학습도 난수도 없다.
  - 기준 호환 집합 H_comp (식 2, 3): 선형 제약 z >= 0
  - 상호 보정 판정 세 가지 (정리 E.2): id in H_comp (관찰 3.2) / MinECE = 0 (식 43) / Arb = 0 (식 39)
  - Bregman 사영 h* (식 4)와 최악 이득 δ (식 5): 최악 이득은 z에 선형이라 LP로 따로 계산
  - 보고가 (답, 확신)인 경우의 사영 (식 23, D.5)
의존: numpy, scipy (linprog=HiGHS, minimize=SLSQP)

표기: z[y, i0, i1] = Pr(Y=y, Q0=Q0[i0], Q1=Q1[i1]) 이고, 평탄화 색인은 (y*n0 + i0)*n1 + i1.
"""
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog, minimize

TOL = 1e-9


# ---------------------------------------------------------------- 손실과 Bregman 발산
def loss_vec(name, q):
    """ℓ(q, y)를 모든 y에 대해 벡터로. brier는 클래스 합 ||q - e_y||^2 (식 6의 발산은 ||p-q||^2)."""
    q = np.asarray(q, float)
    if name == "brier":
        return (q ** 2).sum() - 2 * q + 1.0
    if name == "log":
        return -np.log(np.clip(q, 1e-300, None))
    raise ValueError(name)


def grad_G(name, q):
    """생성자 G(q) = -E_{Y~q} ℓ(q, Y)의 기울기. brier: 2q, log: log q + 1."""
    q = np.asarray(q, float)
    return 2 * q if name == "brier" else np.log(np.clip(q, 1e-12, None)) + 1.0


def bregman(name, p, q):
    """D_ℓ(p, q) = E_{Y~p}[ℓ(q, Y) - ℓ(p, Y)] (식 6의 정의 그대로)."""
    p = np.asarray(p, float)
    return float(p @ (loss_vec(name, q) - loss_vec(name, p)))


def conf_loss_vec(report, K):
    """신뢰 손실 ℓ((a,c), y) = c^2 - 2c·1[y=a] (식 1, D.5)."""
    a, c = report
    v = np.full(K, c * c)
    v[a] -= 2 * c
    return v


# ---------------------------------------------------------------- 문제 설정
class Setup:
    """Q0: (n0,K) 기준 보고 분포, Q1: (n1,K) 주 모델 보고 분포, P: (n0,n1) 결합 확률.
    prop=True이면 보고가 (답, 확신) 쌍이고 Q0, Q1은 길이 n의 [(a, c), ...] 목록, K는 답 개수."""

    def __init__(self, Q0, Q1, P, K=None, prop=False):
        self.prop = prop
        self.P = np.asarray(P, float)
        assert abs(self.P.sum() - 1) < 1e-12 and (self.P >= 0).all()
        self.p0, self.p1 = self.P.sum(1), self.P.sum(0)
        assert (self.p0 > 0).all() and (self.p1 > 0).all(), "보고 지지집합은 양의 확률이어야 함"
        if prop:
            self.R0, self.R1, self.K = list(Q0), list(Q1), K
        else:
            self.Q0, self.Q1 = np.asarray(Q0, float), np.asarray(Q1, float)
            self.K = self.Q0.shape[1]
        self.n0, self.n1 = self.P.shape
        self.nz = self.K * self.n0 * self.n1
        self._build()

    def ix(self, y, i0, i1):
        return (y * self.n0 + i0) * self.n1 + i1

    def _build(self):
        K, n0, n1, nz = self.K, self.n0, self.n1, self.nz
        Aj = np.zeros((n0 * n1, nz))          # 결합 주변 고정 (식 3 첫 줄)
        for i0 in range(n0):
            for i1 in range(n1):
                for y in range(K):
                    Aj[i0 * n1 + i1, self.ix(y, i0, i1)] = 1
        bj = self.P.ravel()
        self.H = np.zeros((n1 * K, nz))       # z -> h_z(q1)(y) = Σ_{q0} z / p1 (관찰 3.2 증명 식 7)
        for i1 in range(n1):
            for y in range(K):
                for i0 in range(n0):
                    self.H[i1 * K + y, self.ix(y, i0, i1)] = 1.0 / self.p1[i1]
        # 기준 보정 제약
        if not self.prop:
            Ar = np.zeros((K * n0, nz)); br = np.zeros(K * n0)
            for i0 in range(n0):
                for y in range(K):
                    for i1 in range(n1):
                        Ar[y * n0 + i0, self.ix(y, i0, i1)] = 1
                    br[y * n0 + i0] = self.p0[i0] * self.Q0[i0, y]
            self.A_eq, self.b_eq = np.vstack([Aj, Ar]), np.concatenate([bj, br])
            self.A_ub, self.b_ub = None, None
        else:  # 속성(최빈 답, 최대 확률) 보정: r in Γ(Pr(Y|R0=r)) = 답 a에 확률 c, 다른 답은 c 이하
            Ae = np.zeros((n0, nz)); be = np.zeros(n0)
            Au, bu = [], []
            for i0, (a, c) in enumerate(self.R0):
                for i1 in range(n1):
                    Ae[i0, self.ix(a, i0, i1)] = 1
                be[i0] = c * self.p0[i0]
                for y in range(K):
                    if y == a:
                        continue
                    row = np.zeros(nz)
                    for i1 in range(n1):
                        row[self.ix(y, i0, i1)] = 1
                    Au.append(row); bu.append(c * self.p0[i0])
            self.A_eq, self.b_eq = np.vstack([Aj, Ae]), np.concatenate([bj, be])
            self.A_ub = np.array(Au) if Au else None
            self.b_ub = np.array(bu) if bu else None

    def z0(self):
        """식 3을 만족하는 한 점: 기준 보고 q0 아래서 Y ~ q0 (관찰 3.2 증명의 z^0)."""
        z = np.zeros(self.nz)
        for i0 in range(self.n0):
            for i1 in range(self.n1):
                for y in range(self.K):
                    if self.prop:
                        raise NotImplementedError
                    z[self.ix(y, i0, i1)] = self.P[i0, i1] * self.Q0[i0, y]
        return z

    def h_of(self, z):
        return (self.H @ z).reshape(self.n1, self.K)

    def lp(self, c, extra_eq=None):
        A, b = self.A_eq, self.b_eq
        if extra_eq is not None:
            A, b = np.vstack([A, extra_eq[0]]), np.concatenate([b, extra_eq[1]])
        r = linprog(c, A_eq=A, b_eq=b, A_ub=self.A_ub, b_ub=self.b_ub, bounds=(0, None), method="highs")
        return r


# ---------------------------------------------------------------- 상호 보정 판정
def identity_in_Hcomp(S):
    """관찰 3.2: id in H_comp 인가 (H z = Q1 인 z in Z 가 있는가). LP 가능성 문제."""
    r = S.lp(np.zeros(S.nz), extra_eq=(S.H, S.Q1.ravel()))
    return r.status == 0


def min_ece(S):
    """식 43: MinECE = 1/2 min_K Σ_i E||Q_i - E[Y|Q_i]||_1. K는 결합 주변만 지키는 모든 커널(L1 LP)."""
    K, n0, n1, nz = S.K, S.n0, S.n1, S.nz
    n_s0, n_s1 = K * n0, K * n1
    nv = nz + n_s0 + n_s1
    c = np.concatenate([np.zeros(nz), 0.5 * np.ones(n_s0 + n_s1)])
    Aj = S.A_eq[: n0 * n1]
    A_eq = np.hstack([Aj, np.zeros((n0 * n1, n_s0 + n_s1))])
    b_eq = S.b_eq[: n0 * n1]
    rows, rhs = [], []
    for i0 in range(n0):
        for y in range(K):
            m = np.zeros(nz)
            for i1 in range(n1):
                m[S.ix(y, i0, i1)] = 1
            t = S.p0[i0] * S.Q0[i0, y]
            for sgn in (1, -1):
                row = np.zeros(nv); row[:nz] = sgn * m; row[nz + y * n0 + i0] = -1
                rows.append(row); rhs.append(sgn * t)
    for i1 in range(n1):
        for y in range(K):
            m = np.zeros(nz)
            for i0 in range(n0):
                m[S.ix(y, i0, i1)] = 1
            t = S.p1[i1] * S.Q1[i1, y]
            for sgn in (1, -1):
                row = np.zeros(nv); row[:nz] = sgn * m; row[nz + n_s0 + i1 * K + y] = -1
                rows.append(row); rhs.append(sgn * t)
    r = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), A_eq=A_eq, b_eq=b_eq,
                bounds=[(0, None)] * nv, method="highs")
    assert r.status == 0
    return float(r.fun)


def arbitrage_value(S, return_trades=False):
    """식 39: Arb = -min_{t0,t1} E_D max_y Σ_i t_i(Q_i, y), t_i는 기대값 0, |t|<=1 (식 38)."""
    K, n0, n1 = S.K, S.n0, S.n1
    n_t0, n_t1, n_w = n0 * K, n1 * K, n0 * n1
    nv = n_t0 + n_t1 + n_w
    c = np.concatenate([np.zeros(n_t0 + n_t1), S.P.ravel()])
    A_ub, b_ub = [], []
    for i0 in range(n0):
        for i1 in range(n1):
            for y in range(K):
                row = np.zeros(nv)
                row[i0 * K + y] = 1; row[n_t0 + i1 * K + y] = 1; row[n_t0 + n_t1 + i0 * n1 + i1] = -1
                A_ub.append(row); b_ub.append(0.0)
    A_eq, b_eq = [], []
    for i0 in range(n0):
        row = np.zeros(nv); row[i0 * K:(i0 + 1) * K] = S.Q0[i0]; A_eq.append(row); b_eq.append(0.0)
    for i1 in range(n1):
        row = np.zeros(nv); row[n_t0 + i1 * K:n_t0 + (i1 + 1) * K] = S.Q1[i1]; A_eq.append(row); b_eq.append(0.0)
    bounds = [(-1, 1)] * (n_t0 + n_t1) + [(None, None)] * n_w
    r = linprog(c, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=b_eq, bounds=bounds, method="highs")
    assert r.status == 0
    if return_trades:
        return -float(r.fun), r.x[:n_t0].reshape(n0, K), r.x[n_t0:n_t0 + n_t1].reshape(n1, K)
    return -float(r.fun)


def phi_dual(q, p):
    """보조정리 E.4: Φ(q,p) = max <v,p> s.t. ||v||_inf<=1, <v,q>=0. 1/2||p-q||_1 <= Φ <= ||p-q||_1."""
    r = linprog(-np.asarray(p, float), A_eq=[np.asarray(q, float)], b_eq=[0.0],
                bounds=[(-1, 1)] * len(q), method="highs")
    return -float(r.fun)


def mutual_calibration(S):
    """세 판정(관찰 3.2, MinECE=0, Arb=0)과 값을 함께 낸다."""
    return {"id_in_Hcomp": identity_in_Hcomp(S), "min_ece": min_ece(S), "arb": arbitrage_value(S)}


# ---------------------------------------------------------------- Bregman 사영 (전체 분포 보고)
def _objective(S, name):
    def f(z):
        h = S.h_of(z)
        return float(sum(S.p1[i] * bregman(name, np.clip(h[i], 1e-12, None) if name == "log" else h[i], S.Q1[i])
                         for i in range(S.n1)))

    def g(z):
        h = S.h_of(z)
        gh = np.array([S.p1[i] * (grad_G(name, h[i]) - grad_G(name, S.Q1[i])) for i in range(S.n1)])
        return S.H.T @ gh.ravel()
    return f, g


def _reduced(S, extra=0):
    """등식 제약에 겹치는 행이 있어 SLSQP가 실패하므로 z = z0 + N w 로 영공간 변수를 쓴다.
    z >= 0 (그리고 속성 보정의 A_ub z <= b_ub)은 w에 대한 부등식 제약이 된다."""
    z0 = S.lp(np.zeros(S.nz)).x
    N = null_space(S.A_eq)
    cons = [{"type": "ineq", "fun": lambda w: z0 + N @ w, "jac": lambda w: N}]
    if S.A_ub is not None:
        cons.append({"type": "ineq", "fun": lambda w: S.b_ub - S.A_ub @ (z0 + N @ w), "jac": lambda w: -S.A_ub @ N})
    return z0, N, cons


def project(S, name="brier"):
    """식 4: h* = argmin_{h in H_comp} E_{Q1}[D_ℓ(h(Q1), Q1)]. SLSQP로 풀고 Frank-Wolfe 간극으로 최적을 인증.
    반환: h*, δ(식 5의 최소값), z*, fw_gap (f(z)-f* <= gap, 볼록이므로)."""
    f, g = _objective(S, name)
    z0, N, cons = _reduced(S)
    if name == "log":                      # 로그 손실은 내부점이 필요: 균등한 확장과 섞어 시작
        z0 = 0.98 * z0 + 0.02 * S.z0()
        cons[0] = {"type": "ineq", "fun": lambda w: z0 + N @ w - 1e-12, "jac": lambda w: N}
    res = minimize(lambda w: f(z0 + N @ w), np.zeros(N.shape[1]), jac=lambda w: N.T @ g(z0 + N @ w),
                   constraints=cons, method="SLSQP", options={"ftol": 1e-16, "maxiter": 2000})
    z = np.clip(z0 + N @ res.x, 0, None)
    lin = S.lp(g(z))
    gap = float(g(z) @ z - lin.fun)
    return {"h": S.h_of(z), "delta": f(z), "z": z, "fw_gap": gap, "success": bool(res.success)}


def gain_coeffs(S, name, h):
    """z에 선형인 이득의 계수: E_z[ℓ(Q1,Y) - ℓ(h(Q1),Y)] = Σ c[y,i0,i1] z[y,i0,i1]."""
    c = np.zeros(S.nz)
    for i1 in range(S.n1):
        d = loss_vec(name, S.Q1[i1]) - loss_vec(name, h[i1])
        for i0 in range(S.n0):
            for y in range(S.K):
                c[S.ix(y, i0, i1)] = d[y]
    return c


def worst_case_gain(S, name, h):
    """모든 기준 보정 확장 z in Z 위에서 변환 h의 이득의 최솟값(LP). 정리 3.3의 δ와 같아야 한다."""
    r = S.lp(gain_coeffs(S, name, h))
    return float(r.fun), r.x


def gain_under(S, name, h, z):
    return float(gain_coeffs(S, name, h) @ z)


# ---------------------------------------------------------------- (답, 확신) 보고의 사영
def project_conf(S):
    """식 23: Φ(h) = Σ μ_r [c^2 - 2c h(a) + max_y h(y)^2]를 H_comp(속성 보정)에서 최소화.
    상계 변수 t[r] >= h(r)(y)^2 로 매끈하게 만든다. 반환: h*, δΓ, 출력 보고 [(a*, c*)]."""
    K, n1, nz = S.K, S.n1, S.nz
    cr = np.array([c for (_, c) in S.R1]); ar = [a for (a, _) in S.R1]
    z0, N, cons = _reduced(S)
    d = N.shape[1]

    def hz(x):
        return S.h_of(z0 + N @ x[:d])

    def f(x):
        h = hz(x)
        return float(sum(S.p1[i] * (cr[i] ** 2 - 2 * cr[i] * h[i, ar[i]] + x[d + i]) for i in range(n1)))

    def g(x):
        w = np.zeros(n1 * K); gr = np.zeros(d + n1)
        for i in range(n1):
            w[i * K + ar[i]] = -2 * cr[i] * S.p1[i]; gr[d + i] = S.p1[i]
        gr[:d] = N.T @ (S.H.T @ w)
        return gr

    cons = [{"type": c["type"], "fun": (lambda x, c=c: c["fun"](x[:d])),
             "jac": (lambda x, c=c: np.hstack([c["jac"](x[:d]), np.zeros((c["jac"](x[:d]).shape[0], n1))]))} for c in cons]

    def sq(x):
        h = hz(x)
        return np.array([x[d + i] - h[i, y] ** 2 for i in range(n1) for y in range(K)])

    def sq_jac(x):
        h = hz(x); J = np.zeros((n1 * K, d + n1))
        for i in range(n1):
            for y in range(K):
                J[i * K + y, :d] = -2 * h[i, y] * (S.H[i * K + y] @ N)
                J[i * K + y, d + i] = 1
        return J
    cons.append({"type": "ineq", "fun": sq, "jac": sq_jac})
    x0 = np.concatenate([np.zeros(d), (S.h_of(z0) ** 2).max(1)])
    res = minimize(f, x0, jac=g, constraints=cons, method="SLSQP", options={"ftol": 1e-16, "maxiter": 2000})
    z = np.clip(z0 + N @ res.x[:d], 0, None)
    h = S.h_of(z)
    delta = float(sum(S.p1[i] * (cr[i] ** 2 - 2 * cr[i] * h[i, ar[i]] + h[i].max() ** 2) for i in range(n1)))
    reports = [(int(np.argmax(h[i])), float(h[i].max())) for i in range(n1)]
    return {"h": h, "delta": delta, "reports": reports, "z": z, "success": bool(res.success)}


def conf_gain_coeffs(S, reports):
    c = np.zeros(S.nz)
    for i1 in range(S.n1):
        d = conf_loss_vec(S.R1[i1], S.K) - conf_loss_vec(reports[i1], S.K)
        for i0 in range(S.n0):
            for y in range(S.K):
                c[S.ix(y, i0, i1)] = d[y]
    return c


def conf_worst_case_gain(S, reports):
    r = S.lp(conf_gain_coeffs(S, reports))
    return float(r.fun), r.x


def conf_mutually_calibrated(S):
    """두 보고가 모두 속성 보정되는 확장이 있는가 (정의 D.1). 주 모델 쪽 제약을 더해 LP 가능성."""
    K, n1, nz = S.K, S.n1, S.nz
    Ae = np.zeros((n1, nz)); be = np.zeros(n1)
    Au, bu = [], []
    for i1, (a, c) in enumerate(S.R1):
        for i0 in range(S.n0):
            Ae[i1, S.ix(a, i0, i1)] = 1
        be[i1] = c * S.p1[i1]
        for y in range(K):
            if y != a:
                row = np.zeros(nz)
                for i0 in range(S.n0):
                    row[S.ix(y, i0, i1)] = 1
                Au.append(row); bu.append(c * S.p1[i1])
    A_ub = np.vstack([S.A_ub, np.array(Au)]) if S.A_ub is not None and Au else (S.A_ub if S.A_ub is not None else (np.array(Au) if Au else None))
    b_ub = np.concatenate([S.b_ub, bu]) if S.b_ub is not None and Au else (S.b_ub if S.b_ub is not None else (np.array(bu) if Au else None))
    r = linprog(np.zeros(nz), A_eq=np.vstack([S.A_eq, Ae]), b_eq=np.concatenate([S.b_eq, be]),
                A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
    return r.status == 0


# ---------------------------------------------------------------- 논문 예제 1.1
def example_1_1():
    """주 모델: 절반은 0.1, 절반은 0.7. 기준: 항상 0.5(보정됨). 결과 Y=1이 '두 배'. 그림 1은 (0.1, 0.7) -> (0.2, 0.8)."""
    Q0 = [[0.5, 0.5]]                      # 열 0 = 'Y=0', 열 1 = 'Y=1'(투자가 두 배가 됨)
    Q1 = [[0.9, 0.1], [0.3, 0.7]]
    P = [[0.5, 0.5]]
    return Setup(Q0, Q1, P)


def example_1_1_trades(eps):
    """예제 1.1의 계약. 반환: 집단 A, B의 결과별 차익자 수익. t_i는 차익자가 예측자에게 주는 돈."""
    t0 = {1: 0.5 + eps, 0: -0.5}
    t1 = {0.7: {1: -0.3, 0: 0.7 + eps}, 0.1: {1: -0.9, 0: 0.1 + eps}}
    pay = {g: {y: -(t0[y] + t1[g][y]) for y in (0, 1)} for g in (0.1, 0.7)}
    return t0, t1, pay


def common_prior_setup(prior, lik0, lik1):
    """공통 사전분포에서 만든 두 예측자. 신호 s0, s1은 Y가 주어지면 독립이고, 보고는 각자의 베이즈 사후분포.
    따라서 구성상 상호 보정된다. 반환: Setup과 이 세계의 실제 확장 z (평탄화)."""
    prior, lik0, lik1 = np.asarray(prior, float), np.asarray(lik0, float), np.asarray(lik1, float)
    K, n0, n1 = len(prior), lik0.shape[1], lik1.shape[1]
    joint = prior[:, None, None] * lik0[:, :, None] * lik1[:, None, :]     # Pr(y, s0, s1)
    P = joint.sum(0)
    Q0 = (joint.sum(2) / joint.sum((0, 2))).T                              # Pr(y | s0)
    Q1 = (joint.sum(1) / joint.sum((0, 1))).T                              # Pr(y | s1)
    S = Setup(Q0, Q1, P)
    z = np.zeros(S.nz)
    for y in range(K):
        for i0 in range(n0):
            for i1 in range(n1):
                z[S.ix(y, i0, i1)] = joint[y, i0, i1]
    return S, z


if __name__ == "__main__":
    S = example_1_1()
    print("상호 보정 판정:", mutual_calibration(S))
    pr = project(S, "brier")
    print("Brier 사영 h*:", pr["h"][:, 1], "δ =", pr["delta"], "FW 간극", pr["fw_gap"])
    print("최악 이득 LP:", worst_case_gain(S, "brier", pr["h"])[0])
