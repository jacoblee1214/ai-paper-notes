"""Defining and Characterizing Reward Hacking (arXiv:2209.13085) 최소 구현.

작은 유한 MDP\\R에서 정책의 할인 상태-행동 점유 측도 F(pi)를 닫힌 식으로 계산하고(정의: 4.1절),
J_i(pi) = <R_i, F(pi)>로 두 보상의 해킹 가능성(정의 1)과 단순화(정의 2)를 유한 정책 집합에서 판정한다.
학습도 난수도 없다. 정책 집합은 전수 열거하거나 고정 배열로 준다.

  - 점유 측도: F(pi)[s,a] = w_pi(s) pi(a|s), w_pi = (I - gamma P_pi^T)^-1 I      (부록 B, 명제 1의 증명)
  - 해킹 판정: J1(pi) < J1(pi') 이고 J2(pi) > J2(pi') 인 쌍이 있으면 해킹 가능           (정의 1)
  - 단순화 판정: 정의 2 그대로
  - 표현 가능한 약순서 열거: 순서마다 선형계획(여유 1)의 가능성 판정 (보상 크기는 자유라 여유 1이 일반성을 잃지 않음)
  - 정리 3의 차원 조건: 논문 문장 그대로(선형 차원)와 아핀 차원 판독, 보상 공간까지 센 정확한 차원 조건
  - 정리 2의 경로 구성: R(theta) = cos R1 + sin Rperp, theta in (0, pi) 에서 처음 생기는 등호

의존: numpy, scipy (linprog=HiGHS)
"""
import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

TOL = 1e-9


# ---------------------------------------------------------------- MDP\R와 점유 측도
@dataclass
class MDPNoReward:
    """T[s, a, s'] 전이 확률, I[s] 초기 분포, gamma 할인율 (유한 MDP\\R, 4.1절)."""
    T: np.ndarray
    I: np.ndarray
    gamma: float

    def __post_init__(self):
        self.T = np.asarray(self.T, float)
        self.I = np.asarray(self.I, float)
        assert np.allclose(self.T.sum(-1), 1) and abs(self.I.sum() - 1) < 1e-12 and 0 <= self.gamma < 1

    @property
    def S(self):
        return self.T.shape[0]

    @property
    def A(self):
        return self.T.shape[1]


def occupancy(mdp, pi):
    """F(pi)[s, a] = sum_t gamma^t P(S_t = s, A_t = a), 닫힌 식. pi[s, a]는 정상(stationary) 정책."""
    pi = np.asarray(pi, float)
    P = np.einsum("sa,sat->st", pi, mdp.T)
    w = np.linalg.solve(np.eye(mdp.S) - mdp.gamma * P.T, mdp.I)
    return w[:, None] * pi


def occupancy_series(mdp, pi, horizon):
    """같은 양을 horizon 항까지 직접 더한 값 (닫힌 식 검산용)."""
    pi = np.asarray(pi, float)
    P = np.einsum("sa,sat->st", pi, mdp.T)
    d, F = mdp.I.copy(), np.zeros((mdp.S, mdp.A))
    for t in range(horizon):
        F += mdp.gamma ** t * d[:, None] * pi
        d = d @ P
    return F


def deterministic_pi(choice, A):
    """choice[s] = 상태 s에서 고르는 행동 -> pi[s, a] 원-핫."""
    pi = np.zeros((len(choice), A))
    for s, a in enumerate(choice):
        pi[s, a] = 1.0
    return pi


def deterministic_choices(mdp):
    return list(itertools.product(range(mdp.A), repeat=mdp.S))


def feature_matrix(mdp, pis):
    """행 i = F(pi_i)를 평탄화한 벡터. J = F @ R.ravel()."""
    return np.array([occupancy(mdp, p).ravel() for p in pis])


def two_state_mdp():
    """논문 5.2절 / 부록 D.1: S = A = {0, 1}, T(s, a) = a, I = (0.5, 0.5), gamma = 0.5."""
    T = np.zeros((2, 2, 2))
    for s in range(2):
        for a in range(2):
            T[s, a, a] = 1.0
    return MDPNoReward(T, np.array([0.5, 0.5]), 0.5)


def three_state_mdp():
    """손으로 고정한 확률적 전이의 3상태 2행동 MDP\\R (논문에는 없음, 일반 성질 확인용)."""
    T = np.array([[[0.7, 0.3, 0.0], [0.0, 0.5, 0.5]],
                  [[0.2, 0.0, 0.8], [0.6, 0.4, 0.0]],
                  [[0.0, 1.0, 0.0], [0.5, 0.25, 0.25]]])
    return MDPNoReward(T, np.array([0.5, 0.25, 0.25]), 0.9)


def cleaning_robot_features():
    """논문 2절: 방 3개를 치우는 8개 결정적 정책 pi in {0,1}^3, J(pi) = pi . r. F = pi 자체(특성 벡터)."""
    pis = np.array(list(itertools.product([0, 1], repeat=3)), float)
    return pis


# ---------------------------------------------------------------- 해킹 가능성, 단순화 (정의 1, 2)
def hack_witness(J1, J2, tol=TOL):
    """정의 1: J1[i] < J1[j] 이고 J2[i] > J2[j] 인 (i, j)를 돌려준다. 없으면 None(해킹 불가능)."""
    J1, J2 = np.asarray(J1, float), np.asarray(J2, float)
    n = len(J1)
    for i in range(n):
        for j in range(n):
            if J1[i] < J1[j] - tol and J2[i] > J2[j] + tol:
                return i, j
    return None


def is_unhackable(J1, J2, tol=TOL):
    return hack_witness(J1, J2, tol) is None


def is_trivial(J, tol=TOL):
    J = np.asarray(J, float)
    return bool(J.max() - J.min() <= tol)


def is_equivalent(J1, J2, tol=TOL):
    """같은 순서(동점 포함)를 만든다."""
    return weak_order(J1, tol) == weak_order(J2, tol)


def is_simplification(J1, J2, tol=TOL, nontrivial=True):
    """정의 2: J2가 J1의 단순화인가. nontrivial=True면 J2가 자명하지 않아야 한다."""
    J1, J2 = np.asarray(J1, float), np.asarray(J2, float)
    n = len(J1)
    has_new_tie = False
    for i in range(n):
        for j in range(n):
            d1, d2 = J1[i] - J1[j], J2[i] - J2[j]
            if d1 < -tol and d2 > tol:
                return False
            if abs(d1) <= tol and abs(d2) > tol:
                return False
            if abs(d2) <= tol and abs(d1) > tol:
                has_new_tie = True
    if not has_new_tie:
        return False
    return not (nontrivial and is_trivial(J2, tol))


def weak_order(J, tol=TOL):
    """값의 약순서를 조밀 순위 튜플로 (작은 값이 0). 동점은 같은 순위."""
    J = np.asarray(J, float)
    order = np.argsort(J, kind="stable")
    rank, r = [0] * len(J), 0
    for k, idx in enumerate(order):
        if k > 0 and J[idx] - J[order[k - 1]] > tol:
            r += 1
        rank[idx] = r
    return tuple(rank)


# ---------------------------------------------------------------- 표현 가능한 순서 열거
def all_weak_orders(n):
    """n개 원소의 약순서(순서 있는 집합 분할)를 조밀 순위 튜플로 전수 열거. n=4면 75개."""
    out = []
    for r in itertools.product(range(n), repeat=n):
        if sorted(set(r)) == list(range(max(r) + 1)):
            out.append(r)
    return out


def reward_for_order(F, rank, nonneg=False):
    """F @ R이 주어진 약순서를 만드는 R(여유 1)을 선형계획으로 찾는다. 없으면 None."""
    n, d = F.shape
    A_ub, b_ub, A_eq = [], [], []
    for i in range(n):
        for j in range(n):
            if rank[i] < rank[j]:
                A_ub.append(F[i] - F[j])
                b_ub.append(-1.0)
            elif i < j and rank[i] == rank[j]:
                A_eq.append(F[i] - F[j])
    bounds = [(0, None) if nonneg else (None, None)] * d
    res = linprog(np.zeros(d), A_ub=np.array(A_ub) if A_ub else None, b_ub=b_ub or None,
                  A_eq=np.array(A_eq) if A_eq else None, b_eq=[0.0] * len(A_eq) or None,
                  bounds=bounds, method="highs")
    return res.x if res.status == 0 else None


def representable_orders(F, nonneg=False):
    """어떤 보상 R이 F @ R로 만들 수 있는 약순서 전체 (자명한 전부 동점 포함)."""
    return [r for r in all_weak_orders(F.shape[0]) if reward_for_order(F, r, nonneg) is not None]


# ---------------------------------------------------------------- 정리 3: 단순화의 존재 조건
def tie_classes(J, tol=TOL):
    rank = weak_order(J, tol)
    return [[i for i, r in enumerate(rank) if r == c] for c in sorted(set(rank))]


def _rank(M):
    M = np.atleast_2d(M)
    return 0 if M.size == 0 else int(np.linalg.matrix_rank(M, tol=1e-9))


def tie_difference_vectors(F, J, tol=TOL):
    """정리 3의 Z_1 ∪ ... ∪ Z_m: 같은 동점 집합 안에서 대표를 뺀 F 차이 벡터."""
    Z = [F[i] - F[cls[0]] for cls in tie_classes(J, tol) for i in cls[1:]]
    return np.array(Z) if Z else np.zeros((0, F.shape[1]))


def simplification_exists_literal(F, J1, tol=TOL):
    """정리 3 문장 그대로: dim(Z) <= dim(F(Pi)) - 2, dim = '일차독립 벡터 수'(선형 차원)."""
    return _rank(tie_difference_vectors(F, J1, tol)) <= _rank(F) - 2


def affine_dim(F):
    """F(Pi)의 아핀 포 차원."""
    return _rank(F[1:] - F[0]) if len(F) > 1 else 0


def simplification_exists_affine(F, J1, tol=TOL):
    """정리 3을 dim = 아핀 차원으로 읽은 판본."""
    return _rank(tie_difference_vectors(F, J1, tol)) <= affine_dim(F) - 2


def simplification_exists_by_dimension(F, J1, tol=TOL):
    """증명 구조에서 직접 센 조건. J = F R 의 상 공간 W = col(F) 안에서
    E = {u in W: u가 J1의 동점 집합마다 상수} (차원 rank F - rank Z),
    Tr = W ∩ span(1) (상수 보상이 만드는 자명한 J, 차원 0 또는 1).
    R1에서 -R1로 자명하지 않은 경로가 E 안에 있으려면 dim E - dim Tr >= 2."""
    ones = np.ones(F.shape[0])
    coef, *_ = np.linalg.lstsq(F.T @ F, F.T @ ones, rcond=None)
    ones_in_col = bool(np.allclose(F @ coef, ones, atol=1e-8))
    dim_e = _rank(F) - _rank(tie_difference_vectors(F, J1, tol))
    return dim_e - (1 if ones_in_col else 0) >= 2


def simplification_exists_bruteforce(F, J1, orders, tol=TOL):
    """표현 가능한 약순서 목록에서 J1의 자명하지 않은 단순화가 있는지 전수 확인."""
    return any(is_simplification(J1, np.array(o, float), tol) for o in orders)


# ---------------------------------------------------------------- 정리 2: 경로 구성
def theorem2_pair(F, R1, tol=TOL):
    """R1에서 -R1로 가는 경로 R(t) = cos t R1 + sin t Rperp (0<t<pi)에서 처음 부등식이 등호가 되는 R2.
    Rperp는 표준 기저 벡터를 R1에 직교화한 것을 차례로 시도해 R2가 자명하지 않은 첫 경우를 쓴다.
    조건에 맞는 Rperp가 없으면 None. 반환: (R2, t, Rperp)."""
    R1 = np.asarray(R1, float).ravel()
    J1 = F @ R1
    pairs = [(i, j) for i in range(len(F)) for j in range(i) if abs(J1[i] - J1[j]) > tol]
    if not pairs:
        return None
    for k in range(len(R1)):
        e = np.zeros(len(R1))
        e[k] = 1.0
        Rp = e - (e @ R1) / (R1 @ R1) * R1
        if np.linalg.norm(Rp) < 1e-9:
            continue
        best = None
        for i, j in pairs:
            d1, dp = (F[i] - F[j]) @ R1, (F[i] - F[j]) @ Rp
            t = np.arctan2(d1, -dp)
            t = t + np.pi if t < 0 else t
            if 1e-12 < t < np.pi - 1e-12 and (best is None or t < best):
                best = t
        if best is None:
            continue
        R2 = np.cos(best) * R1 + np.sin(best) * Rp
        J2 = F @ R2
        if not is_trivial(J2, 1e-7):
            return R2, best, Rp
    return None


# ---------------------------------------------------------------- 정책 집합을 넓히기: 5.1절의 직관
def stochastic_grid_pis(k):
    """두 상태 MDP에서 P(a=1|s) in {0, 1/k, ..., 1}^2 인 정상 정책 (k+1)^2개. 결정적 정책 4개를 포함."""
    vals = [i / k for i in range(k + 1)]
    return [np.array([[1 - p, p], [1 - q, q]]) for p in vals for q in vals]


def simplex_grid(m, n=3):
    """n-팔 밴딧의 확률 정책 중 격자 간격 1/m인 것을 정수 벡터(합 m)로. 점유 측도 = 정책 자체."""
    return np.array([v for v in itertools.product(range(m + 1), repeat=n) if sum(v) == m])


def bandit_grid_hackable(r1, r2, m):
    """정수 보상 r1, r2와 간격 1/m 격자 정책 집합에서 해킹 가능한가(정수 산술, 오차 없음)."""
    P = simplex_grid(m, len(r1))
    return hack_witness(P @ np.asarray(r1), P @ np.asarray(r2), tol=0) is not None


if __name__ == "__main__":
    m = two_state_mdp()
    chs = deterministic_choices(m)
    F = feature_matrix(m, [deterministic_pi(c, m.A) for c in chs])
    print("두 상태 MDP, 결정적 정책 pi_ij (i=상태0 행동, j=상태1 행동), F(pi) = [(0,0), (0,1), (1,0), (1,1)] 점유:")
    for c, f in zip(chs, F):
        print("  pi%d%d" % c, np.round(f, 3))
    orders = representable_orders(F)
    print("표현 가능한 약순서 %d개 / 75 (강순서 %d개 / 24)" % (len(orders), sum(len(set(o)) == 4 for o in orders)))
    J = F @ np.array([[0, 3], [2, 1]], float).ravel()
    print("R=[[0,3],[2,1]] 의 J =", J, "순위", weak_order(J))
