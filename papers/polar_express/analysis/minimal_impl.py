"""Polar Express (arXiv:2505.16932) 최소 구현: 최적 다항식 반복과 기준선의 순전파 성질 검산.

학습은 하지 않는다. 모든 계산은 작은 고정 행렬(차원 256 이하)에 대한 결정적 수치해석이다.

구성
  - 기준 다항식: Newton-Schulz(3차·5차), Jordan(Muon 계수), You(6단계) -- 계수는 공식 저장소 노트북에서 옮김
  - optimal_cubic / optimal_quintic: 식 (17)의 닫힌 식과 Algorithm 2(단순화한 Remez)를 float64로 다시 구현
  - minimax_lp: 격자 위의 선형계획으로 같은 최소최대 문제를 따로 푸는 독립 검산
  - optimal_composition: Algorithm 1의 오프라인 단계(안전 계수 1.01, 쿠션)
  - polar_iterate: 온라인 단계(X <- aX + bAX + cA²X), matmul 횟수와 FLOPs 계수기 포함
  - scalar_map / scalar_error: 특이값에 대한 스칼라 합성(행렬 반복과 같은 값을 내야 함)
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import torch

F64 = torch.float64
Coef = tuple  # (a, b, c) 또는 (a, b)

# ---------------------------------------------------------------- 기준 다항식
NS3 = [(1.5, -0.5)]
NS5 = [(15 / 8, -10 / 8, 3 / 8)]
# Jordan 등 2024b (Muon 블로그). 논문 1.2절.
JORDAN = [(3.4445, -4.7750, 2.0315)]
# You(Jiacheng) 6단계. 공식 저장소 plotsforpolar.ipynb의 _JIACHENG_LIST(MIT)에서 옮김. 논문 본문에는 계수가 없다.
YOU = [
    (3955 / 1024, -8306 / 1024, 5008 / 1024),
    (3735 / 1024, -6681 / 1024, 3463 / 1024),
    (3799 / 1024, -6499 / 1024, 3211 / 1024),
    (4019 / 1024, -6385 / 1024, 2906 / 1024),
    (2677 / 1024, -3029 / 1024, 1162 / 1024),
    (2172 / 1024, -1833 / 1024, 682 / 1024),
]
# 논문 부록 A Implementation 1의 coeffs_list (안전 계수 적용 전)
PAPER_RAW = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
]


def apply_safety(raw: Sequence[Coef], factor: float = 1.01) -> list:
    """Implementation 1: 마지막을 뺀 모든 다항식에 p(x/1.01)을 적용한다."""
    out = [(a / factor, b / factor**3, c / factor**5) for (a, b, c) in raw[:-1]]
    return out + [tuple(raw[-1])]


PAPER = apply_safety(PAPER_RAW)


def coeff_at(coeffs: Sequence[Coef], t: int) -> Coef:
    """t번째(0부터) 계수. 목록이 짧으면 마지막을 반복한다(Implementation 1의 repeat)."""
    return coeffs[t] if t < len(coeffs) else coeffs[-1]


# ---------------------------------------------------------------- 스칼라 다항식
def poly(coef: Coef, x):
    """p(x) = a x + b x^3 (+ c x^5). x는 float 또는 텐서."""
    out = 0 * x
    for k, c in enumerate(coef):
        out = out + c * x ** (2 * k + 1)
    return out


def scalar_map(coeffs: Sequence[Coef], x: torch.Tensor, steps: int) -> torch.Tensor:
    """x에 steps개 다항식을 차례로 적용한다(행렬 반복의 특이값 위 작용)."""
    for t in range(steps):
        x = poly(coeff_at(coeffs, t), x)
    return x


def scalar_error(coeffs: Sequence[Coef], lo: float, hi: float, steps: int, n: int = 20001) -> float:
    """[lo, hi]에서 max |1 - p_T∘...∘p_1(x)|. 격자는 선형 + 로그 혼합."""
    xs = torch.cat([torch.linspace(lo, hi, n, dtype=F64),
                    torch.logspace(math.log10(lo), math.log10(hi), n, dtype=F64)])
    return float((1 - scalar_map(coeffs, xs, steps)).abs().max())


# ---------------------------------------------------------------- 최적 다항식 (식 17, Algorithm 2)
def optimal_cubic(l: float, u: float) -> tuple:
    """식 (17): p(x) = beta * p_NS(alpha x). 반환 (a, b), 오차 E = beta - 1."""
    alpha = math.sqrt(3 / (u**2 + l * u + l**2))
    beta = 4 / (2 + l * u * (l + u) * alpha**3)
    return 1.5 * alpha * beta, -0.5 * alpha**3 * beta


def optimal_quintic(l: float, u: float, return_E: bool = False):
    """Algorithm 2: 등진동 4점 {l, x1, x2, u}에서 p = a x + b x^3 + c x^5의 오차를 맞추는 단순화한 Remez.

    p(l) = 1 - E, p(x1) = 1 + E, p(x2) = 1 - E, p(u) = 1 + E.
    l/u가 1 - eps^(1/3) 이상이면 (15, -10, 3)/8 스케일 다항식(Padé)을 돌려준다.
    """
    assert 0 < l <= u
    if l / u >= 1 - 1.11e-16 ** (1 / 3):
        a, b, c = (15 / 8) / u, (-10 / 8) / u**3, (3 / 8) / u**5
        return ((a, b, c), 0.0) if return_E else (a, b, c)
    x1, x2 = (3 * l + u) / 4, (l + 3 * u) / 4
    E, old = math.inf, None
    for _ in range(100):
        old = E
        pts = [l, x1, x2, u]
        signs = [1.0, -1.0, 1.0, -1.0]
        A = torch.tensor([[p, p**3, p**5, s] for p, s in zip(pts, signs)], dtype=F64)
        a, b, c, E = (float(v) for v in torch.linalg.solve(A, torch.ones(4, dtype=F64)))
        d2 = 9 * b * b - 20 * a * c
        if d2 < 0:  # l/u가 1에 아주 가까워 4x4 계가 반올림에 묻힌 경우: Padé 다항식과 같다
            a, b, c = (15 / 8) / u, (-10 / 8) / u**3, (3 / 8) / u**5
            return ((a, b, c), 0.0) if return_E else (a, b, c)
        disc = math.sqrt(d2)
        x1, x2 = math.sqrt((-3 * b - disc) / (10 * c)), math.sqrt((-3 * b + disc) / (10 * c))
        if abs(old - E) <= 1e-15:
            break
    return ((a, b, c), abs(E)) if return_E else (a, b, c)


def optimal_composition(l: float, num_iters: int, degree: int = 5, safety_eps: float = 0.0,
                        cushion: float = 0.0) -> list:
    """Algorithm 1의 오프라인 단계. u1 = 1, l_{t+1} = p_t(l_t), u_{t+1} = 2 - l_{t+1}.

    cushion > 0이면 l_t < cushion * u_t일 때 l_t = cushion * u_t로 놓고 풀어 3.4절의 비단조성을 줄이고,
    p(l), p(u)가 1을 가운데로 오도록 상수를 곱해 다시 맞춘다(공식 저장소와 같은 방식).
    safety_eps > 0이면 마지막을 뺀 다항식에 p(x/(1+eps))를 적용한다.
    """
    solver = {3: optimal_cubic, 5: optimal_quintic}[degree]
    u = 1.0
    out = []
    for it in range(num_iters):
        coef = list(solver(max(l, cushion * u), u))
        if cushion * u > l:
            s = 2 / (poly(coef, l) + poly(coef, u))
            coef = [c * s for c in coef]
        if it < num_iters - 1 and safety_eps > 0:
            f = 1 + safety_eps
            coef = [c / f ** (2 * k + 1) for k, c in enumerate(coef)]
        out.append(tuple(float(c) for c in coef))
        l = float(poly(out[-1], l))
        u = 2 - l
    return out


def lower_bounds(coeffs: Sequence[Coef], l: float, steps: int) -> list:
    """l_1, ..., l_{steps+1}. 식 (10): l_{t+1} = p_t(l_t)."""
    ls = [l]
    for t in range(steps):
        ls.append(float(poly(coeff_at(coeffs, t), ls[-1])))
    return ls


# ---------------------------------------------------------------- 독립 검산: 선형계획 minimax
def minimax_lp(l: float, u: float, degree: int = 5, n_grid: int = 6000) -> tuple:
    """min_p max_{x in grid} |1 - p(x)|, p 홀수 다항식. 격자 위 선형계획(scipy HiGHS).

    Remez와 코드가 겹치지 않는 독립 풀이다. 격자가 유한해서 E는 참값보다 아주 조금 작다.
    반환 (계수 튜플, E).
    """
    import numpy as np
    from scipy.optimize import linprog

    k = (degree + 1) // 2
    xs = np.unique(np.concatenate([np.linspace(l, u, n_grid), np.geomspace(l, u, n_grid)]))
    V = np.stack([xs ** (2 * j + 1) for j in range(k)], axis=1)
    # 변수 (coef..., E). 1 - V c <= E, V c - 1 <= E
    A = np.block([[-V, -np.ones((len(xs), 1))], [V, -np.ones((len(xs), 1))]])
    b = np.concatenate([-np.ones(len(xs)), np.ones(len(xs))])
    cost = np.zeros(k + 1)
    cost[-1] = 1
    res = linprog(cost, A_ub=A, b_ub=b, bounds=[(None, None)] * k + [(0, None)], method="highs")
    assert res.success
    return tuple(float(v) for v in res.x[:k]), float(res.x[-1])


# ---------------------------------------------------------------- 행렬 반복
class MatmulCounter:
    """torch.matmul 호출마다 2*m*k*n FLOPs를 센다."""

    def __init__(self):
        self.calls = 0
        self.flops = 0

    def __call__(self, A, B):
        self.calls += 1
        self.flops += 2 * A.shape[-2] * A.shape[-1] * B.shape[-1]
        return A @ B


def polar_iterate(M: torch.Tensor, coeffs: Sequence[Coef], steps: int, normalize: str = "fro",
                  scale_eps: float = 0.0, mm: Callable | None = None, record: bool = False):
    """X <- a X + b (XXᵀ) X + c (XXᵀ)² X 를 steps번. Implementation 1과 같은 구조.

    normalize="fro": X0 = M / (||M||_F * (1 + scale_eps) + 1e-7) -- Implementation 1은 scale_eps = 0.01.
    normalize="none": 입력을 그대로 쓴다(스칼라 성질·고정점 검산용).
    m > n이면 전치해서 m <= n으로 만들고(FLOPs 감소) 끝에 되돌린다.
    2항 다항식(3차)은 c = 0으로 취급한다.
    record=True면 반복마다의 X(원래 방향)를 모은 목록을 돌려준다.
    """
    mm = mm or (lambda A, B: A @ B)
    X = M
    tr = X.shape[-2] > X.shape[-1]
    if tr:
        X = X.mT
    if normalize == "fro":
        X = X / (X.norm(dim=(-2, -1), keepdim=True) * (1 + scale_eps) + 1e-7)
    hist = []
    for t in range(steps):
        coef = coeff_at(coeffs, t)
        a, b = coef[0], coef[1]
        c = coef[2] if len(coef) > 2 else 0.0
        A = mm(X, X.mT)
        if c != 0.0:
            B = b * A + c * mm(A, A)
        else:
            B = b * A
        X = a * X + mm(B, X)
        if record:
            hist.append(X.mT if tr else X)
    out = X.mT if tr else X
    return hist if record else out


def fast_rect_iterate(M: torch.Tensor, coeffs: Sequence[Coef], steps: int, normalize: str = "fro",
                      scale_eps: float = 0.0, mm: Callable | None = None) -> torch.Tensor:
    """부록 J Algorithm 3: 세로로 긴 X(m > n)의 T단계를 n x n 곱만으로 돈다.

    Y = XᵀX, Q0 = I, R_t = Q_{t-1}ᵀ Y Q_{t-1}, Q_t = Q_{t-1} h_t(R_t) (p_t(x) = x h_t(x²)), 결과 X Q_T.
    m < n이면 전치해서 m > n으로 만든 뒤 되돌린다.
    """
    mm = mm or (lambda A, B: A @ B)
    X = M
    tr = X.shape[-2] < X.shape[-1]
    if tr:
        X = X.mT
    if normalize == "fro":
        X = X / (X.norm(dim=(-2, -1), keepdim=True) * (1 + scale_eps) + 1e-7)
    n = X.shape[-1]
    I = torch.eye(n, dtype=X.dtype)
    Y = mm(X.mT, X)
    Q = I
    for t in range(steps):
        coef = coeff_at(coeffs, t)
        a, b = coef[0], coef[1]
        c = coef[2] if len(coef) > 2 else 0.0
        R = mm(mm(Q.mT, Y), Q)
        h = a * I + mm(R, b * I + c * R) if c != 0.0 else a * I + b * R
        Q = mm(Q, h)
    out = mm(X, Q)
    return out.mT if tr else out


def exact_polar(M: torch.Tensor) -> torch.Tensor:
    """U Vᵀ (reduced SVD, float64)."""
    U, S, Vh = torch.linalg.svd(M.to(F64), full_matrices=False)
    return U @ Vh


def spectral_error(X: torch.Tensor, P: torch.Tensor) -> float:
    return float(torch.linalg.matrix_norm(X.to(F64) - P.to(F64), ord=2))


def flops_per_iter(m: int, n: int, transpose_trick: bool = True) -> int:
    """5차 반복 한 번의 matmul FLOPs. A = XXᵀ, A@A, B@X 세 번.

    m <= n이면 4 m² n + 2 m³. m > n이고 전치하지 않으면 m, n을 바꾼 값이 아니라 A가 m x m이 된다.
    """
    if transpose_trick and m > n:
        m, n = n, m
    return 2 * m * m * n + 2 * m * m * m + 2 * m * m * n


def flops_fast_rect(m: int, n: int, steps: int) -> int:
    """Algorithm 3의 GEMM FLOPs: Y와 XQ에 각 2 m n², 단계마다 n x n 곱 4번(= 8 n³). 5차 다항식 기준."""
    if m < n:
        m, n = n, m
    return 4 * m * n * n + 8 * steps * n**3


# ---------------------------------------------------------------- 고정 시드 시험 행렬
def synthetic_matrix(n: int = 256, smin: float = 1e-6, smax: float = 1.0, seed: int = 0) -> torch.Tensor:
    """특이값을 로그 등간격으로 [smin, smax]에 놓고 특이벡터는 무작위 직교(논문 4.1절 합성 행렬)."""
    g = torch.Generator().manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=F64))
    V, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=F64))
    s = torch.logspace(math.log10(smax), math.log10(smin), n, dtype=F64)
    return U @ torch.diag(s) @ V.mT


def gaussian_matrix(m: int, n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(m, n, generator=g, dtype=F64)
