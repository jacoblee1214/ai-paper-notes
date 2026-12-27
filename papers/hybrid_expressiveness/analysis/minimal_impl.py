"""A Provable Expressiveness Hierarchy in Hybrid Linear-Full Attention (arXiv:2602.01763) 최소 구현.

학습하지 않는다. 가중치는 손으로 정하고, 작은 크기에서는 입력을 전부 열거해 확인한다.
논문의 하한(정리 1.1)은 모든 프로토콜에 대한 주장이라 이 코드로 증명하거나 반증하지 않는다.
여기서 하는 일은 다섯 가지다.

  1. L-순차 함수 합성 과제(정의 2.5)의 기준 구현과 입력 열거.
  2. (L+1)층 full attention을 손으로 짠 구성(softmax 가중치, 큰 역온도). 모든 입력에서 정답인지 확인.
  3. 선형 attention = 순환 신경망(보조정리 2.2)과 상태 크기, 상태가 작을 때 충돌하는 반례 증명서.
  4. 정보량 산술(정리 A.3, 1.2): 상태 비트 수, 개수 세기 하한, 손익분기 길이.
  5. 정리 1.1 증명의 상수 산술(부록 B.1, B.3)을 정확한 정수로 다시 계산.

색인은 0부터 센다(논문은 1부터). [N_l] 위의 색인은 (w_l, i_l)를 i = w_l * N_{l-1} + i_l로 묶는다.
논문은 이 묶음 방식을 정하지 않으므로 우리가 고른 한 가지이고, 과제의 난이도는 묶음 방식에 의존하지 않는다.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
import torch

DT = torch.float64


# --------------------------------------------------------------------------------------
# 1. 과제 (정의 2.5)
# --------------------------------------------------------------------------------------
class FuncCompTask:
    """L-FuncComp(w, z0, z1, ..., zL). ns = [n_1, ..., n_{L-1}], m = |z0의 값 범위|.

    N_0 = m, N_l = N_{l-1} * n_l. z_l (l = 1..L)은 [N_{l-1}] -> [N_{l-1}] 함수 표(N_{l-1}개 토큰).
    i_0 = z_0, i_1 = z_1(i_0), i_{l+1} = z_{l+1}(w_l, i_l). 출력 i_L.
    프롬프트: z_L, ..., z_1, z_0, w 순서(w는 토큰 하나). 길이 n = 2 + N_0 + ... + N_{L-1}.
    """

    def __init__(self, m: int, ns):
        self.m = m
        self.ns = list(ns)
        self.L = len(self.ns) + 1
        self.N = [m]
        for n in self.ns:
            self.N.append(self.N[-1] * n)  # N[0..L-1]
        self.nw = int(np.prod(self.ns)) if self.ns else 1

    @property
    def table_sizes(self):
        """z_1..z_L의 토큰 수 = [N_0, ..., N_{L-1}]."""
        return list(self.N)

    @property
    def n_tokens(self) -> int:
        return 2 + sum(self.N)

    @property
    def n_inputs(self) -> int:
        total = self.m * self.nw
        for s in self.N:
            total *= s ** s
        return total

    def w_code(self, w) -> int:
        code, mul = 0, 1
        for wl, nl in zip(w, self.ns):
            code += wl * mul
            mul *= nl
        return code

    def w_digits(self, code: int):
        out = []
        for nl in self.ns:
            out.append(code % nl)
            code //= nl
        return out

    def solve(self, w, z0, zs) -> int:
        """zs[l-1] = z_l (길이 N_{l-1}의 튜플). 정의 2.5를 그대로 계산한다."""
        i = z0
        i = zs[0][i]
        for l in range(1, self.L):
            i = zs[l][w[l - 1] * self.N[l - 1] + i]
        return i

    def solve_batch(self, w, z0, zs):
        """w: (B, L-1) 정수 배열, z0: (B,), zs[l-1]: (B, N_{l-1}). numpy."""
        b = np.arange(z0.shape[0])
        i = zs[0][b, z0]
        for l in range(1, self.L):
            i = zs[l][b, w[:, l - 1] * self.N[l - 1] + i]
        return i

    def partials_batch(self, w, z0, zs):
        """부분 합성 [i_0, i_1, ..., i_L] (B, L+1). 층별 조회 결과와 맞춰 본다."""
        b = np.arange(z0.shape[0])
        out = [z0]
        i = zs[0][b, z0]
        out.append(i)
        for l in range(1, self.L):
            i = zs[l][b, w[:, l - 1] * self.N[l - 1] + i]
            out.append(i)
        return np.stack(out, axis=1)

    def decode_inputs(self, idx: np.ndarray):
        """전역 번호 idx (B,) -> (w 숫자, z0, 표 목록). 혼합 기수 분해라 모든 입력이 정확히 한 번 나온다."""
        idx = idx.astype(np.int64).copy()
        z0 = idx % self.m
        idx //= self.m
        w = np.zeros((idx.shape[0], max(self.L - 1, 0)), dtype=np.int64)
        for l, nl in enumerate(self.ns):
            w[:, l] = idx % nl
            idx //= nl
        zs = []
        for l in range(1, self.L + 1):
            size = self.N[l - 1]
            tab = np.zeros((idx.shape[0], size), dtype=np.int64)
            for j in range(size):
                tab[:, j] = idx % size
                idx //= size
            zs.append(tab)
        return w, z0, zs


# --------------------------------------------------------------------------------------
# 2. (L+1)층 full attention, 손으로 정한 가중치
# --------------------------------------------------------------------------------------
class HandWeightedTransformer:
    """softmax attention 층 (L+1)개. 층마다 head 하나.

    잔차 흐름의 칸: [역할 R | 위치 P | 값 V | 질의 역할 R | 질의 위치 P | 읽은 값 V].
    역할은 표 z_1..z_L, z_0, w의 R = L + 2개 원-핫, 위치는 표 안의 색인 원-핫, 값은 토큰이 담은 값 원-핫.
    attention 층(층마다): Q = beta * [질의 역할, 질의 위치], K = [역할, 위치], V = 값 칸. 가중치는 0/1 선택 행렬이다.
      점수 = beta * (역할 일치 + 위치 일치). 정확히 하나의 키가 2점, 나머지는 최대 1점이라
      softmax 질량이 일치한 키에 1 - (T-1) e^{-beta} 이상 모인다.
    MLP 층: 논문은 임의의 위치별 함수 g를 허용한다(2.1절). 여기서는 읽은 값을 argmax로 복호해 다음 질의를 계산하는
      조회표로 짠다. 역할이 w인 위치(마지막 위치)에서만 작동하고 나머지 위치는 질의가 0이다.
    층 1: z_0 토큰을 읽어 w 위치로 가져온다(i_0). 층 2..L+1: 표 z_1..z_L을 차례로 한 번씩 조회한다(i_1..i_L).
    ablate_copy=True이면 층 1을 건너뛰고 i_0 = 0이라고 추측한다(통제 실험: 층 수가 L이면 실패해야 한다).
    """

    def __init__(self, task: FuncCompTask, beta: float = 40.0, ablate_copy: bool = False):
        self.t = task
        self.beta = beta
        self.ablate_copy = ablate_copy
        L = task.L
        self.R = L + 2
        self.P = max(task.N)
        self.V = max(max(task.N), task.m, task.nw)
        R, P, V = self.R, self.P, self.V
        self.o_role, self.o_idx, self.o_val = 0, R, R + P
        self.o_qrole, self.o_qidx, self.o_ret = R + P + V, 2 * R + P + V, 2 * R + 2 * P + V
        self.D = 2 * R + 2 * P + 2 * V
        self.dk = R + P
        # 손으로 정한 가중치 행렬
        self.WQ = torch.zeros(self.D, self.dk, dtype=DT)
        self.WK = torch.zeros(self.D, self.dk, dtype=DT)
        for a in range(R):
            self.WQ[self.o_qrole + a, a] = beta
            self.WK[self.o_role + a, a] = 1.0
        for a in range(P):
            self.WQ[self.o_qidx + a, R + a] = beta
            self.WK[self.o_idx + a, R + a] = 1.0
        self.WV = torch.zeros(self.D, V, dtype=DT)
        self.WO = torch.zeros(V, self.D, dtype=DT)
        for a in range(V):
            self.WV[self.o_val + a, a] = 1.0
            self.WO[a, self.o_ret + a] = 1.0
        self.n_layers = L + 1 - (1 if ablate_copy else 0)

    # 입력 임베딩 --------------------------------------------------------------------
    def embed(self, w, z0, zs):
        t, R, P, V = self.t, self.R, self.P, self.V
        B = z0.shape[0]
        T = t.n_tokens
        roles, poss, vals = [], [], []
        for l in range(t.L, 0, -1):  # z_L ... z_1
            for j in range(t.N[l - 1]):
                roles.append(l - 1)
                poss.append(j)
            vals.append(zs[l - 1])
        roles += [t.L, t.L + 1]
        poss += [0, 0]
        wcode = np.zeros(B, dtype=np.int64)
        mul = 1
        for l, nl in enumerate(t.ns):
            wcode += w[:, l] * mul
            mul *= nl
        vals += [z0[:, None], wcode[:, None]]
        val = torch.from_numpy(np.concatenate(vals, axis=1))  # (B, T)
        x = torch.zeros(B, T, self.D, dtype=DT)
        r = torch.tensor(roles)
        p = torch.tensor(poss)
        x[:, torch.arange(T), self.o_role + r] = 1.0
        x[:, torch.arange(T), self.o_idx + p] = 1.0
        x.scatter_(2, (self.o_val + val)[:, :, None], 1.0)
        # 마지막 위치(w)의 첫 질의: 표 z_0의 위치 0 (ablate_copy이면 표 z_1의 위치 0)
        first_role = 0 if self.ablate_copy else t.L
        x[:, -1, self.o_qrole + first_role] = 1.0
        x[:, -1, self.o_qidx + 0] = 1.0
        return x

    # 한 층 -------------------------------------------------------------------------
    def attention(self, x):
        T = x.shape[1]
        Q, K, Vv = x @ self.WQ, x @ self.WK, x @ self.WV
        scores = torch.einsum("btk,bsk->bts", Q, K)
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
        scores = scores.masked_fill(~causal, float("-inf"))
        a = torch.softmax(scores, dim=-1)
        return x + (a @ Vv) @ self.WO, a

    def mlp(self, x, hop_done: int):
        """읽은 값으로 다음 질의를 만들고 읽은 값 칸을 비운다. hop_done = 방금 끝낸 조회 번호(0은 z_0 복사)."""
        t = self.t
        last = x[:, -1]
        ret = last[:, self.o_ret : self.o_ret + self.V]
        i = ret.argmax(dim=1)
        wcode = last[:, self.o_val : self.o_val + self.V].argmax(dim=1)
        nxt = hop_done + 1  # 다음에 조회할 표 번호
        if hop_done == 0:
            idx = i  # i_0 -> z_1의 위치
        else:
            h = hop_done
            digit = wcode.clone()
            for l in range(1, h):
                digit = digit // t.ns[l - 1]
            digit = digit % t.ns[h - 1]
            idx = digit * t.N[h - 1] + i
        x = x.clone()
        x[:, -1, self.o_ret : self.o_ret + self.V] = 0.0
        x[:, -1, self.o_qrole : self.o_qrole + self.R] = 0.0
        x[:, -1, self.o_qidx : self.o_qidx + self.P] = 0.0
        b = torch.arange(x.shape[0])
        x[b, -1, self.o_qrole + (nxt - 1)] = 1.0
        x[b, -1, self.o_qidx + idx] = 1.0
        return x

    def forward(self, w, z0, zs, trace: bool = False):
        """(예측, 읽은 값 칸이 원-핫에서 벗어난 최대 크기). trace이면 층별 읽은 값 (B, 층 수)도 돌려준다."""
        x = self.embed(w, z0, zs)
        first_hop = 1 if self.ablate_copy else 0
        worst = 0.0
        reads = []
        for layer in range(self.n_layers):
            hop = first_hop + layer  # 0: z_0 복사, 1..L: z_hop 조회
            x, a = self.attention(x)
            ret = x[:, -1, self.o_ret : self.o_ret + self.V]
            dev = (ret - torch.nn.functional.one_hot(ret.argmax(1), self.V).to(DT)).abs().max().item()
            worst = max(worst, dev)
            reads.append(ret.argmax(1))
            if hop < self.t.L:
                x = self.mlp(x, hop)
        pred = x[:, -1, self.o_ret : self.o_ret + self.V].argmax(dim=1)
        if trace:
            return pred.numpy(), worst, torch.stack(reads, 1).numpy()
        return pred.numpy(), worst


def evaluate_exhaustive(task: FuncCompTask, model: HandWeightedTransformer, chunk: int = 16384):
    """모든 입력을 열거해 (입력 수, 정답 수, 읽기 오차 최댓값)을 돌려준다."""
    total = task.n_inputs
    correct, worst = 0, 0.0
    for start in range(0, total, chunk):
        idx = np.arange(start, min(start + chunk, total), dtype=np.int64)
        w, z0, zs = task.decode_inputs(idx)
        gold = task.solve_batch(w, z0, zs)
        pred, dev = model.forward(w, z0, zs)
        correct += int((pred == gold).sum())
        worst = max(worst, dev)
    return total, correct, worst


# --------------------------------------------------------------------------------------
# 3. 선형 attention = 순환 신경망 (보조정리 2.2)
# --------------------------------------------------------------------------------------
def linear_attention_parallel(q, k, v, phi=lambda u: torch.nn.functional.elu(u) + 1.0):
    """y_i = sum_{j<=i} (phi(q_i).phi(k_j)) v_j / sum_{j<=i} phi(q_i).phi(k_j).  q,k: (T,dk) v: (T,dv)."""
    fq, fk = phi(q), phi(k)
    A = (fq @ fk.T).tril()
    return (A @ v) / A.sum(1, keepdim=True)


def linear_attention_recurrent(q, k, v, phi=lambda u: torch.nn.functional.elu(u) + 1.0):
    """같은 계산을 상태 (S, Z)로 한다. S_i = S_{i-1} + v_i phi(k_i)^T, Z_i = Z_{i-1} + phi(k_i)."""
    T, dk = q.shape
    dv = v.shape[1]
    S = torch.zeros(dv, dk, dtype=q.dtype)
    Z = torch.zeros(dk, dtype=q.dtype)
    ys = []
    for i in range(T):
        fk, fq = phi(k[i]), phi(q[i])
        S = S + torch.outer(v[i], fk)
        Z = Z + fk
        ys.append((S @ fq) / (Z @ fq))
    return torch.stack(ys), S.numel() + Z.numel()


def eva_tables(n: int):
    """함수 평가 과제(정의 A.1)의 모든 함수 표 f: [n] -> [n] (n^n개)."""
    return list(itertools.product(range(n), repeat=n))


def eva_linear_state(table, phi_codes: np.ndarray, n: int) -> tuple:
    """정수 선형 attention 상태 S = sum_i onehot(f(i)) phi(i)^T (n x dk). 튜플로 돌려준다(해시용)."""
    S = np.zeros((n, phi_codes.shape[1]), dtype=np.int64)
    for i, fi in enumerate(table):
        S[fi] += phi_codes[i]
    return tuple(S.flatten())


def phi_onehot(n: int) -> np.ndarray:
    return np.eye(n, dtype=np.int64)


def phi_binary(n: int) -> np.ndarray:
    """위치 i를 ceil(log2 n)비트 이진 부호로. 상태가 작은 선형 attention의 예."""
    bits = max(1, math.ceil(math.log2(n)))
    return np.array([[(i >> b) & 1 for b in range(bits)] for i in range(n)], dtype=np.int64)


def eva_state_report(n: int, phi_codes: np.ndarray):
    """모든 표의 상태를 모아 서로 다른 상태 수와, 같은 상태인데 답이 다른 반례 증명서를 낸다."""
    tabs = eva_tables(n)
    seen = {}
    cert = None
    for f in tabs:
        s = eva_linear_state(f, phi_codes, n)
        if s in seen and cert is None:
            g = seen[s]
            x = next(x for x in range(n) if f[x] != g[x])
            cert = (g, f, x)  # 같은 상태, f(x) != g(x)
        seen.setdefault(s, f)
    return {"n": n, "dk": int(phi_codes.shape[1]), "tables": len(tabs), "distinct_states": len(seen), "certificate": cert}


def eva_readout_exact(n: int, phi_codes: np.ndarray) -> bool:
    """일 대 일 읽기: S phi(x) 의 argmax가 f(x)인지 모든 (표, 질의)에서 확인(원-핫 부호일 때 성립)."""
    for f in eva_tables(n):
        S = np.zeros((n, phi_codes.shape[1]), dtype=np.int64)
        for i, fi in enumerate(f):
            S[fi] += phi_codes[i]
        for x in range(n):
            y = S @ phi_codes[x]
            if int(y.argmax()) != f[x] or (y == y.max()).sum() != 1:
                return False
    return True


# --------------------------------------------------------------------------------------
# 4. 정보량 산술 (정리 A.3, 1.2)
# --------------------------------------------------------------------------------------
def linear_state_bits(H: int, d: int, p: int) -> int:
    """선형 attention 한 층이 위치 사이로 나르는 비트 수 H * d * (d + 1) * p (보조정리 2.2, 정리 A.3의 좌변)."""
    return H * d * (d + 1) * p


def eva_min_bits(n: int) -> float:
    """함수 평가에 필요한 상태 비트 수의 하한 log2(n^n) = n log2 n."""
    return n * math.log2(n)


def eva_min_states(n: int) -> int:
    """마이힐-네로드 동치류 수. 서로 다른 두 함수는 어떤 x에서 값이 달라 모두 구별되어야 하므로 n^n이다."""
    answers = {tuple(f) for f in itertools.product(range(n), repeat=n)}  # 질의별 정답 벡터 = f 자체
    return len(answers)


def counting_threshold_n(bits: float) -> int:
    """n log2 n > bits가 되는 가장 작은 n (그보다 작은 n에서는 개수 세기 하한이 이 상태로 못 막음)."""
    lo, hi = 2, 2
    while hi * math.log2(hi) <= bits:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if mid * math.log2(mid) > bits:
            hi = mid
        else:
            lo = mid + 1
    return lo


def twosum_prefix_classes(M: int, B: int) -> int:
    """2-Sum(정의 2.6)에서 길이 B 접두부 (x_1..x_B) in [M]^B 가 마지막 질의에 대해 구별되어야 하는 동치류 수.
    마지막 질의 x에 대한 답은 '-x mod M 이 접두부에 있는가'이므로 접두부 = 값의 집합으로 결정된다."""
    classes = {frozenset(pre) for pre in itertools.product(range(M), repeat=B)}
    return len(classes)


def twosum_linear_bits(M: int, n: int) -> float:
    """정리 A.9(선형 attention, 2-Sum)의 개수 세기: 앞 n-1개 토큰이 정하는 값 집합의 수 log2 sum_{j<=n-1} C(M, j).
    증명은 M = n^2으로 잡아 n log n 비트를 얻는다. 정의 2.6의 M = O(n)이면 Theta(n)비트뿐이다."""
    return math.log2(sum(math.comb(M, j) for j in range(n)))


def sparse_bits_lower_bound(n: int, B: int) -> float:
    """정리 1.2 증명(A.6): log2 sum_{j<=B} C(n, j) 비트가 필요하고, 이는 B log2(n/B) 이상이다."""
    return math.log2(sum(math.comb(n, j) for j in range(B + 1)))


# --------------------------------------------------------------------------------------
# 5. 정리 1.1 증명의 상수 (부록 B.1, B.3)
# --------------------------------------------------------------------------------------
class Thm11Constants:
    """q = Hdp, 층 수 L. 식 (5)–(11)의 매개변수. K의 거듭제곱 지수를 정수로 들고 있다가 필요할 때 큰 정수로 푼다."""

    def __init__(self, L: int, q: int, H: int = 1, d: int = 1, p: int | None = None):
        assert L >= 2 and q >= 2
        self.L, self.q = L, q
        self.K = (q * L) ** 8 * 8 ** (2 * L * L)
        self.sqrtK = (q * L) ** 4 * 8 ** (L * L)
        assert self.sqrtK ** 2 == self.K
        # 지수(K에 대한)
        self.e_m = sum(8 ** l for l in range(0, L)) + 1
        self.e_n = {l: 4 * 8 ** (L - l - 1) for l in range(1, L)}
        self.e_x = {l: 8 ** (L - l - 1) for l in range(0, L)}

    def m(self) -> int:
        return self.K ** self.e_m

    def n_l(self, l: int) -> int:
        return self.K ** self.e_n[l]

    def x_l(self, l: int) -> int:
        return self.K ** self.e_x[l]

    def N(self, l: int) -> int:
        """N_l = m * n_1 ... n_l."""
        return self.K ** (self.e_m + sum(self.e_n[j] for j in range(1, l + 1)))

    def input_length(self) -> int:
        return 2 + sum(self.N(l) for l in range(self.L))

    def length_bound(self) -> int:
        """보조정리 B.1의 상한 q^(4 * 16^L)."""
        return self.q ** (4 * 16 ** self.L)

    def log2_length(self) -> float:
        e = self.e_m + sum(self.e_n.values())  # N_{L-1} = K^e. n <= 2 N_{L-1}
        return 1 + e * math.log2(self.K)

    def prod_x(self, upto: int) -> int:
        """x_0 ... x_{upto} (upto = -1이면 1)."""
        r = 1
        for l in range(0, upto + 1):
            r *= self.x_l(l)
        return r

    def prod_n(self, upto: int | None = None) -> int:
        """n_1 ... n_{upto} (기본: n_1 ... n_{L-1})."""
        upto = self.L - 1 if upto is None else upto
        r = 1
        for l in range(1, upto + 1):
            r *= self.n_l(l)
        return r

    def log2_Delta(self, l: int, coeff: int = 4) -> int:
        """식 (10): Delta_l = 2^{coeff sqrtK (x_0...x_{l-2}) (n_1...n_{L-1})}. 지수만 돌려준다(log2)."""
        return coeff * self.sqrtK * self.prod_x(l - 2) * self.prod_n()

    def Theta(self, l: int) -> Fraction:
        """식 (11): Theta_l = 8^{-L l} (x_0 ... x_l)(n_1 ... n_{l-1})."""
        return Fraction(self.prod_x(l) * self.prod_n(l - 1), 8 ** (self.L * l))


def condition_12_lhs(H: int, d: int, p: int, L: int, upto: int) -> int:
    """식 (12)의 좌변 H d (d+1) p (a_1 + ... + a_{upto+1}), a_1 = 1, a_j = 2^{3 L^2}."""
    return H * d * (d + 1) * p * (1 + upto * 2 ** (3 * L * L))


def paper_intermediate_bound(H: int, d: int, p: int, L: int) -> int:
    """보조정리 B.3 증명이 쓴 중간 식 2 H d p L 2^{3 L^2}. d(d+1)이 2d로 줄어 있어 d >= 2에서 좌변보다 작을 수 있다."""
    return 2 * H * d * p * L * 2 ** (3 * L * L)


def final_margin_closed(c: Thm11Constants) -> Fraction:
    """위 비의 닫힌 꼴 8^L (qL)^4 floor(log2 N_{L-1}) / 4 (Theta, Delta, n_{L-1}를 약분한 것)."""
    return Fraction(8 ** c.L * (c.q * c.L) ** 4 * (c.N(c.L - 1).bit_length() - 1), 4)


def induction_excess(c: Thm11Constants, l: int):
    """계수 4에서 (필요 - 허용) = 8 sqrtK x_l P_{l-1} 이 양수임을 정수로 확인하고, 허용 대비 상대 초과분의 log2를 돌려준다."""
    req, allowed = induction_gap(c, l, 4)
    diff = req - allowed
    P_prev = c.prod_x(l - 2) * c.prod_n()
    assert diff == 8 * c.sqrtK * c.x_l(l) * P_prev
    return diff, diff.bit_length() - allowed.bit_length()


def final_margin(c: Thm11Constants) -> Fraction:
    """보조정리 B.5의 마지막 개수 세기(우리가 복원): 도달하는 항목 수 n_{L-1} Theta_{L-1}가 구속하는 비트
    n_{L-1} Theta_{L-1} log2 N_{L-1} 이 log2 Delta_L 보다 커야 한다. 이 비의 값을 돌려준다(1보다 커야 모순)."""
    L = c.L
    lhs = c.n_l(L - 1) * c.Theta(L - 1) * (c.N(L - 1).bit_length() - 1)  # floor(log2 N) <= log2 N 이라 보수적
    return lhs / c.log2_Delta(L)


def induction_gap(c: Thm11Constants, l: int, coeff: int = 4):
    """귀납 단계 l -> l+1에서 필요한 로그 손실 대 Delta_{l+1}의 허용치.
    필요: 2 x_l * log2 Delta_l (보조정리 B.9) + 3 sqrtK P_l (보조정리 B.13) + sqrtK P_l (식 12).
    허용: log2 Delta_{l+1} = coeff sqrtK P_l, 단 P_l = (x_0...x_{l-1})(n_1...n_{L-1}).
    (required, allowed) 정수쌍."""
    P_l = c.prod_x(l - 1) * c.prod_n()
    required = 2 * c.x_l(l) * c.log2_Delta(l, coeff) + 4 * c.sqrtK * P_l
    allowed = coeff * c.sqrtK * P_l
    return required, allowed


# 하이브리드 구성 점검 ------------------------------------------------------------------
def parse_hybrid(pattern: str):
    """'F'(full) 'L'(선형)으로 쓴 층 순서를 (full 층 수 R, [a_1..a_R], 앞쪽 선형 층 수)로 바꾼다.
    정의 2.3은 full 층마다 뒤에 a_i개의 선형 층이 오는 꼴이라 첫 full 층 앞의 선형 층은 정의에 없다."""
    lead = len(pattern) - len(pattern.lstrip("L"))
    rest = pattern[lead:]
    a, cur = [], None
    for ch in rest:
        if ch == "F":
            if cur is not None:
                a.append(cur)
            cur = 0
        else:
            cur += 1
    if cur is not None:
        a.append(cur)
    return len(a), a, lead


def covered_by_theorem_1_1(pattern: str, L: int) -> dict:
    """패턴이 정리 1.1 / 정리 B.2의 꼴인지(우리 읽기). L은 합성 과제의 단계 수."""
    nfull, a, lead = parse_hybrid(pattern)
    return {
        "full_layers": nfull,
        "a": a,
        "leading_linear": lead,
        "literal_def_2_3": lead == 0,
        "full_layers_le_L_minus_1": nfull <= L - 1,
        "each_a_le_2^(3L^2)": all(x <= 2 ** (3 * L * L) for x in a),
    }


def depth_needed_by_construction(L: int) -> int:
    """우리 구성이 L-FuncComp에 쓰는 full attention 층 수: z_0 복사 1층 + 조회 L층."""
    return L + 1
