"""활성 패칭의 추정 대상(NIE, PIE, INT)과 다중 성분 분해(Theorem 4.1)의 최소 구현.

Vaidyanathan 외, "The Curse of Multiple Mediators" (arXiv:2606.27510)의 식을 정확 산술로 확인하는 토이다.
학습하지 않는다. 사전학습 가중치도, 난수 표집(몬테카를로)도 쓰지 않는다. 고정 시드로 한 번 초기화한
작은 잔차 신경망(PyTorch, float64, CPU)과 손으로 쓴 결정적 구조 인과 모형(게이트)만 쓴다.

구성
  1. four_way          네 번의 순전파 Y(a), Y(a',M(a)), Y(a,M(a')), Y(a')에서 NIE, PIE, PDE, INT, TE (명제 3.1)
  2. 집합 함수 도구     xINT(T) (뫼비우스 반전), 정리 4.1의 식 (2), (3) (임의의 집합 함수 Y(S)에 대해 성립)
  3. Clamped          성분 출력을 clean 또는 corrupt 값으로 고정한 모형 (논문 증명의 Phi(r, h)와 같은 틀)
  4. ResidualNet      성분 = 임베딩 + 층별 어텐션 헤드 모사 (tanh MLP). 한 성분만 덮어쓰고 나머지는 다시 계산
  5. 명제 3.2          INT = dM^T Hbar dB (가우스–르장드르 구적), 상한, 영이 되는 조건
  6. 게이트            AND, OR, 3중 AND, 지식 노크아웃 반례 (논문이 말한 두 가지 실패 양상)

기호: y11 = Y(a) (매개 clean, 우회 clean), y10 = Y(a', M(a)) (매개 clean, 우회 corrupt),
      y01 = Y(a, M(a')) (매개 corrupt, 우회 clean), y00 = Y(a').
NIE는 noising(clean 입력에 corrupt 값 패치), PIE는 denoising(corrupt 입력에 clean 값 패치)이다.
집합 함수 Y(S)는 "clean 실행에서 S의 성분을 corrupt 값으로 바꾼 출력"이다.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
import torch

DT = torch.float64


# ---------------------------------------------------------------------------
# 1. 명제 3.1: 네 번의 순전파
# ---------------------------------------------------------------------------
def four_way(y11, y10, y01, y00):
    """식 (1)과 명제 3.1. 숫자 형식(float, Fraction, 텐서 원소)에 상관없이 같은 산술."""
    return {
        "te": y11 - y00,
        "nie": y11 - y01,  # noising: Y(a) - Y(a, M(a'))
        "pie": y10 - y00,  # denoising: Y(a', M(a)) - Y(a')
        "pde": y01 - y00,  # Y(a, M(a')) - Y(a')
        "int": y11 - y10 - y01 + y00,  # 식 (1)
    }


def swapped_direction(y11, y10, y01, y00):
    """clean과 corrupt의 역할을 바꾸면 y10과 y01의 자리가 바뀐다. INT는 불변이고 noising NIE는 -PIE가 된다."""
    return four_way(y00, y01, y10, y11)


# ---------------------------------------------------------------------------
# 2. 집합 함수 도구 (정리 4.1은 임의의 집합 함수에 대한 뫼비우스 항등식)
# ---------------------------------------------------------------------------
def subsets(items):
    items = tuple(items)
    return [frozenset(c) for r in range(len(items) + 1) for c in itertools.combinations(items, r)]


def xint(Y, T):
    """xINT(T) = - sum_{R subset T} (-1)^{|T|-|R|} Y(R)  (정리 4.1)."""
    T = frozenset(T)
    return -sum((-1) ** (len(T) - len(R)) * Y[R] for R in subsets(T))


def dividends(Y, comps):
    """d(T) = sum_{R subset T} (-1)^{|T|-|R|} Y(R). |T| >= 2이면 xINT(T) = -d(T), d({i}) = Y(i) - Y(empty)."""
    return {T: -xint(Y, T) for T in subsets(comps)}


def noising_effect(Y, C):
    return Y[frozenset()] - Y[frozenset(C)]


def theorem41_residual(Y, C):
    """식 (2)의 좌변 - 우변. 정확 산술이면 0."""
    C = frozenset(C)
    nie_sum = sum(Y[frozenset()] - Y[frozenset([m])] for m in C)
    cross = sum(xint(Y, T) for T in subsets(C) if len(T) >= 2)
    return noising_effect(Y, C) - nie_sum - cross


def n_xint_terms(k):
    """|C| = k일 때 xINT의 항 수 2^k - k - 1 (정수 정확값)."""
    return 2**k - k - 1


# ---------------------------------------------------------------------------
# 3. Clamped 모형: 성분 출력을 clean 또는 corrupt 값으로 고정
# ---------------------------------------------------------------------------
def _vadd(a, b):
    return tuple(x + y for x, y in zip(a, b))


class Clamped:
    """z = sum_i (corrupt_i if i in S else clean_i), Y(S) = psi(z).

    논문 증명의 Phi(r, h), Ψ(r + h)와 같은 틀이다. 모든 성분의 출력이 두 값 중 하나로 고정되므로
    noising 집합 함수 Y(S)와 denoising Y_den(S) = Y(전체 \\ S)가 한 표에서 나온다.
    """

    def __init__(self, psi, clean, corrupt, add=_vadd):
        self.psi, self.clean, self.corrupt, self.add = psi, dict(clean), dict(corrupt), add
        self.comps = tuple(sorted(self.clean))

    def Y(self, S):
        S = frozenset(S)
        z = None
        for i in self.comps:
            v = self.corrupt[i] if i in S else self.clean[i]
            z = v if z is None else self.add(z, v)
        return self.psi(z)

    def table(self):
        return {S: self.Y(S) for S in subsets(self.comps)}

    def single(self, i):
        """(y11, y10, y01, y00): i만 clean인 corrupt 실행 = denoising, i만 corrupt인 clean 실행 = noising."""
        allc = frozenset(self.comps)
        return self.Y(frozenset()), self.Y(allc - {i}), self.Y({i}), self.Y(allc)


def int_from_cross(Y, comps, i):
    """clamped 모형에서만 성립하는 관계: INT_i = - sum_{T contains i, |T|>=2} xINT(T)."""
    return -sum(xint(Y, T) for T in subsets(comps) if i in T and len(T) >= 2)


# ---------------------------------------------------------------------------
# 4. 작은 잔차 신경망 (고정 시드, 학습 없음)
# ---------------------------------------------------------------------------
class ResidualNet:
    """성분 0 = 임베딩(입력 x를 잔차 흐름 x_0으로), 성분 1.. = 층마다 n_heads개의 "헤드".

    헤드 하나는 h = W2 tanh(W1 x_{l-1} + b) 이고 x_l = x_{l-1} + sum_i h_i 이다(어텐션 헤드의 덧셈 구조).
    출력 지표 Y = v . tanh(R x_L). gain을 줄이면 전체가 아핀에 가까워진다(명제 3.2의 조건 (ii) 쪽).
    `linear=True`이면 tanh를 항등으로 바꾼 완전 아핀 모형이다.
    """

    def __init__(self, n_layers=2, n_heads=3, d=6, hidden=6, gain=1.0, seed=0, linear=False):
        g = torch.Generator().manual_seed(seed)

        def rn(*shape, scale=1.0):
            return (torch.randn(*shape, generator=g, dtype=DT) * scale)

        self.L, self.H, self.d, self.linear = n_layers, n_heads, d, linear
        n_heads_total = n_layers * n_heads
        self.W1 = [rn(hidden, d, scale=gain / math.sqrt(d)) for _ in range(n_heads_total)]
        self.b1 = [rn(hidden, scale=0.3 * gain) for _ in range(n_heads_total)]
        self.W2 = [rn(d, hidden, scale=1 / math.sqrt(hidden)) for _ in range(n_heads_total)]
        self.R = rn(hidden, d, scale=gain / math.sqrt(d))
        self.v = rn(hidden)
        self.k = 1 + n_heads_total
        self.comps = tuple(range(self.k))
        self.layer_of = {0: 0}
        for c in range(1, self.k):
            self.layer_of[c] = (c - 1) // n_heads + 1

    def _act(self, u):
        return u if self.linear else torch.tanh(u)

    def head(self, c, x):
        return self.W2[c - 1] @ self._act(self.W1[c - 1] @ x + self.b1[c - 1])

    def readout(self, z):
        return self.v @ self._act(self.R @ z)

    def run(self, x, overrides=None):
        """overrides: {성분: 출력 벡터}. 덮어쓴 성분만 고정하고 나머지는 자기 입력으로 다시 계산한다(활성 패칭).
        반환: (Y, outs, streams) — outs[c] = 성분 c의 출력, streams[l] = 층 l 직후 잔차 흐름 x_l."""
        overrides = overrides or {}
        outs = {0: overrides.get(0, x)}
        streams = [outs[0]]
        c = 1
        for _ in range(self.L):
            tot = streams[-1]
            for _ in range(self.H):
                o = overrides.get(c, None)
                outs[c] = self.head(c, streams[-1]) if o is None else o
                tot = tot + outs[c]
                c += 1
            streams.append(tot)
        return self.readout(streams[-1]), outs, streams

    def downstream(self, layer, z):
        """층 `layer`까지 끝난 잔차 흐름 z에서 출력까지 가는 함수 Ψ."""
        c = 1 + layer * self.H
        for _ in range(layer, self.L):
            tot = z
            for _ in range(self.H):
                tot = tot + self.head(c, z)
                c += 1
            z = tot
        return self.readout(z)


class PatchPair:
    """한 쌍(clean 입력 xa, corrupt 입력 xap)에 대한 활성 패칭."""

    def __init__(self, net, xa, xap):
        self.net, self.xa, self.xap = net, xa, xap
        self.ya, self.outs_a, self.streams_a = net.run(xa)
        self.yap, self.outs_ap, self.streams_ap = net.run(xap)

    def noise(self, S):
        """clean 실행에서 S의 출력을 corrupt 값으로 덮어쓴다: Y(S). 나머지는 다시 계산."""
        y, _, _ = self.net.run(self.xa, {i: self.outs_ap[i] for i in S})
        return y

    def denoise(self, S):
        y, _, _ = self.net.run(self.xap, {i: self.outs_a[i] for i in S})
        return y

    def single(self, i):
        return self.ya, self.denoise({i}), self.noise({i}), self.yap

    def heads(self):
        """패칭 대상 성분(헤드). 임베딩(성분 0)은 입력 자체라 패치하면 corrupt 실행이 되므로 제외한다."""
        return self.net.comps[1:]

    def noising_table(self, comps=None):
        """모든 부분집합 S에 대한 Y(S) (재계산 방식). 기본은 헤드만."""
        comps = self.heads() if comps is None else comps
        return {S: self.noise(S) for S in subsets(comps)}

    def clamped(self):
        """모든 성분을 clean/corrupt 값으로 고정한 모형. 흐름 합 z = sum 출력, Y = readout(z)."""
        add = lambda a, b: a + b  # noqa: E731
        return Clamped(self.net.readout, self.outs_a, self.outs_ap, add=add)

    def mediator_bypass(self, i):
        """명제 3.2의 (z', dM, dB, Ψ). 성분 i가 쓰는 흐름 z = x_layer, 우회 r = z - h."""
        layer = self.net.layer_of[i]
        h, hp = self.outs_a[i], self.outs_ap[i]
        r = self.streams_a[layer] - h
        rp = self.streams_ap[layer] - hp
        psi = lambda z: self.net.downstream(layer, z)  # noqa: E731
        return rp + hp, h - hp, r - rp, psi


# ---------------------------------------------------------------------------
# 5. 명제 3.2: INT는 평균 헤시안으로 쓰이고 곡률이 상한이다
# ---------------------------------------------------------------------------
def int_by_corners(psi, zp, dM, dB):
    """식 (4): 평행사변형 P의 네 꼭짓점."""
    return psi(zp + dM + dB) - psi(zp + dM) - psi(zp + dB) + psi(zp)


def int_by_hessian(psi, zp, dM, dB, n=12):
    """INT = dM^T Hbar dB, Hbar = P 위 헤시안의 평균. [0,1]^2를 n x n 가우스–르장드르 구적으로 적분한다.
    반환: (INT, max over nodes of ||Hessian||_2). 노드 가중 평균이므로 |INT| <= ||dM|| ||dB|| * (이 최댓값)."""
    xs, ws = np.polynomial.legendre.leggauss(n)
    xs, ws = (xs + 1) / 2, ws / 2
    total, hmax = torch.zeros((), dtype=DT), 0.0
    for s, ws_ in zip(xs, ws):
        for t, wt in zip(xs, ws):
            z = (zp + float(s) * dM + float(t) * dB).detach()
            H = torch.autograd.functional.hessian(psi, z)
            total = total + float(ws_ * wt) * (dM @ H @ dB)
            hmax = max(hmax, float(torch.linalg.matrix_norm(H, 2)))
    return total, hmax


def int_interpolated(psi, zp, dM, dB, s):
    """그림 2: 매개 활성을 corrupt 쪽(s=0)에서 clean 쪽(s=1)으로 보간. 우회는 고정."""
    return int_by_corners(psi, zp, s * dM, dB)


# ---------------------------------------------------------------------------
# 6. 게이트: 논문이 든 두 가지 실패 양상의 정확 재현
# ---------------------------------------------------------------------------
def _gate(psi, k, as_fraction=True):
    one, zero = (Fraction(1), Fraction(0)) if as_fraction else (1.0, 0.0)
    clean, corrupt = {}, {}
    for i in range(k):
        e = tuple(one if j == i else zero for j in range(k))  # 성분 i는 좌표 i만 쓴다(직교 부분공간)
        clean[i], corrupt[i] = e, tuple(zero for _ in range(k))
    return Clamped(psi, clean, corrupt)


def and_gate():
    """Y = z0 z1. 두 성분이 함께 있어야 한다(Duplicate/Previous Token과 S-Inhibition 같은 직렬 의존)."""
    return _gate(lambda z: z[0] * z[1], 2)


def or_gate():
    """Y = z0 + z1 - z0 z1 (= max). 하나만 있어도 된다(Name Mover와 Backup Name Mover)."""
    return _gate(lambda z: z[0] + z[1] - z[0] * z[1], 2)


def and3_gate():
    return _gate(lambda z: z[0] * z[1] * z[2], 3)


def knockout_gate():
    """Y = 3 z0 - z1 + 2 z0 z1. 성분 B(z1)는 A가 있을 때 돕고(+1) 없을 때 방해한다(-1).
    전부 지운 효과(4)가 A만 지운 효과(5)보다 작다 — 논문 §4의 '모두 지우면 덜 떨어진다'."""
    return _gate(lambda z: 3 * z[0] - z[1] + 2 * z[0] * z[1], 2)


def effects_table(model):
    """성분별 (NIE, PIE, INT, PDE)와 집합 함수에서 읽은 NIE 합, xINT."""
    Y = model.table()
    comps = model.comps
    per = {i: four_way(*model.single(i)) for i in comps}
    return Y, per


def rank_desc(values):
    """값이 큰 순서로 1위. 동률은 먼저 나온 쪽이 앞(안정 정렬)."""
    order = sorted(values, key=lambda k: -values[k])
    return {k: r + 1 for r, k in enumerate(order)}
