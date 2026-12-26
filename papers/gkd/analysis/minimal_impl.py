"""GKD(Generalized Knowledge Distillation, arXiv:2306.13649)의 최소 구현: 전부 열거로 정확히 계산한다.

학습하지 않는다. 데이터셋, 사전학습 가중치, 표본 평균(몬테카를로)이 없다.
어휘 V와 길이 L이 작아서(V=3, L<=3 이면 시퀀스가 27개 이하) 모든 시퀀스를 열거하고, 교사와 학생을 "표 형태" 자기회귀 모델
(접두사마다 로짓 한 줄)로 둔다. 그러면 다음이 모두 정확한 합으로 계산된다.

  - 시퀀스 수준 발산  D(pT || pS)  = sum_y pT(y) log(pT(y)/pS(y))
  - 논문 식 (2)의 토큰 단위 합      (1/L_y) sum_n D(pT(.|y_<n) || pS(.|y_<n))
  - GKD 손실 L_GKD = (1-lam) E_{y~data} D(y) + lam E_{y~pS (기울기 차단)} D(y)
  - 위 손실의 기울기(autograd 한 번, 가중치 갱신 없음)

논문 식 번호: 식 (1) 일반화 JSD(beta), 식 (2) 토큰 단위 평균 발산, 식 (3) 지도 KD, 식 (4) 온정책 KD, 식 (L_GKD) 혼합.
모든 텐서는 float64, CPU. 실행: pytest analysis/test_minimal_impl.py -q
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import torch

torch.set_default_dtype(torch.float64)
NEG = -1.0e9  # 허용되지 않은 토큰의 로짓(exp = 0.0 이 정확히 된다)


# ---------------------------------------------------------------------------
# 표 형태 자기회귀 모델과 열거
# ---------------------------------------------------------------------------
@dataclass
class Space:
    """어휘 V, 길이 L. eos=True 이면 토큰 V-1 이 EOS이고, EOS 뒤는 EOS로 고정(흡수)된다."""

    V: int
    L: int
    eos: bool = False

    def __post_init__(self):
        self.seqs = torch.tensor(list(itertools.product(range(self.V), repeat=self.L)), dtype=torch.long)  # (S, L)
        self.S = self.seqs.shape[0]
        # n번째 위치의 접두사 번호: y_<n 을 V진수로 읽은 값 (0..V**n-1)
        self.prefix_idx = []
        for n in range(self.L):
            idx = torch.zeros(self.S, dtype=torch.long)
            for k in range(n):
                idx = idx * self.V + self.seqs[:, k]
            self.prefix_idx.append(idx)
        if self.eos:
            e = self.V - 1
            is_eos = self.seqs == e
            first = torch.where(is_eos.any(1), is_eos.float().argmax(1) + 1, torch.full((self.S,), self.L))
            self.length = first  # EOS 포함 길이 L_y
            self.valid = torch.arange(self.L)[None, :] < self.length[:, None]  # (S, L) 문장 안의 위치
            # 접두사 안에 EOS가 이미 있는지 (그러면 그 접두사의 분포는 EOS로 고정)
            self.row_done = []
            for n in range(self.L):
                done = torch.zeros(self.V**n, dtype=torch.bool)
                for p in range(self.V**n):
                    toks = []
                    q = p
                    for _ in range(n):
                        toks.append(q % self.V)
                        q //= self.V
                    done[p] = any(t == e for t in toks)
                self.row_done.append(done)
        else:
            self.length = torch.full((self.S,), self.L)
            self.valid = torch.ones(self.S, self.L, dtype=torch.bool)
            self.row_done = [torch.zeros(self.V**n, dtype=torch.bool) for n in range(self.L)]

    def random_theta(self, gen: torch.Generator, scale: float = 1.0):
        return [scale * torch.randn(self.V**n, self.V, generator=gen) for n in range(self.L)]

    def logp_rows(self, theta):
        """theta[n]: (V**n, V) 로짓 -> 접두사별 로그 확률 (EOS 뒤는 EOS 고정)."""
        out = []
        for n in range(self.L):
            z = theta[n]
            if self.eos:
                forced = torch.full((self.V,), NEG)
                forced[self.V - 1] = 0.0
                z = torch.where(self.row_done[n][:, None], forced[None, :], z)
            out.append(torch.log_softmax(z, dim=-1))
        return out

    def seq_logp(self, rows):
        tot = torch.zeros(self.S)
        for n in range(self.L):
            tot = tot + rows[n][self.prefix_idx[n], self.seqs[:, n]]
        return tot


def blind_theta(free, V: int, L: int):
    """접두사를 보지 못하는(문맥 무시) 학생: 위치마다 로짓 한 줄을 모든 접두사가 공유한다.
    free: (L, V-1) 자유 로짓(마지막 토큰의 로짓은 0으로 고정, 소프트맥스 평행 이동 자유도 제거)."""
    z = torch.cat([free, torch.zeros(L, 1)], dim=1)
    return [z[n][None, :].expand(V**n, V) for n in range(L)]


# ---------------------------------------------------------------------------
# 분포 사이의 발산 (마지막 축이 토큰)
# ---------------------------------------------------------------------------
def _xlogy_ratio(p, logp, logq):
    """sum_i p_i (log p_i - log q_i), p_i = 0 이면 항은 0."""
    return torch.where(p > 0, p * (logp - logq), torch.zeros_like(p)).sum(-1)


def kl_rows(logp, logq):
    """D_KL(P || Q), 인자는 로그 확률."""
    return _xlogy_ratio(logp.exp(), logp, logq)


def jsd_rows(logp, logq, beta: float):
    """논문 식 (1): beta KL(P||M) + (1-beta) KL(Q||M),  M = beta P + (1-beta) Q."""
    logm = torch.logsumexp(torch.stack([logp + math.log(beta), logq + math.log1p(-beta)]), dim=0)
    return beta * kl_rows(logp, logm) + (1 - beta) * kl_rows(logq, logm)


def divergence_rows(kind: str, logpT, logpS, beta: float = 0.5):
    """교사 T, 학생 S. fkl = KL(T||S), rkl = KL(S||T), jsd = 식 (1) (P=T, Q=S)."""
    if kind == "fkl":
        return kl_rows(logpT, logpS)
    if kind == "rkl":
        return kl_rows(logpS, logpT)
    if kind == "jsd":
        return jsd_rows(logpT, logpS, beta)
    raise ValueError(kind)


def binary_entropy(beta: float) -> float:
    return -(beta * math.log(beta) + (1 - beta) * math.log1p(-beta))


def temper_logits(z, T: float):
    """교사 온도 T (논문 부록 A.3, A.4: 0.1을 쓴 실험이 있다). softmax(z/T)."""
    return z / T


# ---------------------------------------------------------------------------
# 시퀀스 수준 발산과 토큰 단위 합 (식 (2))
# ---------------------------------------------------------------------------
def seq_kl(logpa, logpb):
    """시퀀스 분포 사이의 KL(a||b), 열거."""
    return _xlogy_ratio(logpa.exp(), logpa, logpb)


def seq_jsd(logp, logq, beta: float):
    return jsd_rows(logp, logq, beta)


def token_div_per_seq(space: Space, rowsT, rowsS, kind: str, beta: float = 0.5, normalize: str = "none"):
    """식 (2): 시퀀스 y마다 sum_n D(pT(.|y_<n) || pS(.|y_<n)) (문장 안의 위치만).
    normalize='len' 이면 논문 식 (2)의 1/L_y, 'none' 이면 합."""
    tot = torch.zeros(space.S)
    for n in range(space.L):
        d = divergence_rows(kind, rowsT[n], rowsS[n], beta)  # (V**n,)
        tot = tot + torch.where(space.valid[:, n], d[space.prefix_idx[n]], torch.zeros(space.S))
    if normalize == "len":
        tot = tot / space.length.to(tot.dtype)
    return tot


def gkd_loss(space: Space, rowsT, rowsS, kind: str, lam: float, beta: float = 0.5,
             data_logp=None, normalize: str = "none", backprop_sampling: bool = False):
    """L_GKD = (1-lam) E_{y~data}[D(y)] + lam E_{y~pS}[D(y)].

    기본은 논문처럼 학생의 표본 추출 분포로 기울기를 흘리지 않는다(가중치 pS(y)를 detach).
    backprop_sampling=True 는 그 항까지 미분한 참 목적 sum_y pS(y; theta) D(y; theta)이다(논문이 버리는 항을 보려는 용도).
    data_logp: 고정 데이터(지도) 쪽 시퀀스 로그 분포. lam<1 일 때 필요.
    """
    g = token_div_per_seq(space, rowsT, rowsS, kind, beta, normalize)
    w_stu = space.seq_logp(rowsS).exp()
    if not backprop_sampling:
        w_stu = w_stu.detach()
    loss = lam * (w_stu * g).sum()
    if lam < 1.0:
        assert data_logp is not None
        loss = loss + (1 - lam) * (data_logp.exp() * g).sum()
    return loss


def grad_of(loss, theta):
    return torch.autograd.grad(loss, theta, allow_unused=True, retain_graph=True)


def flat_grad(grads):
    return torch.cat([g.reshape(-1) for g in grads if g is not None])


# ---------------------------------------------------------------------------
# 로짓에 대한 닫힌 식 기울기 (한 분포, 소프트맥스 매개변수화)
# ---------------------------------------------------------------------------
def closed_grad_logits(kind: str, P, Q, beta: float = 0.5):
    """student Q = softmax(z). P는 교사. 반환: d D / d z."""
    if kind == "fkl":  # KL(P||Q)
        return Q - P
    if kind == "rkl":  # KL(Q||P)
        g = torch.log(Q / P)
        return Q * (g - (Q * g).sum(-1, keepdim=True))
    if kind == "jsd":  # d JSD / dQ_i = (1-beta) log(Q_i/M_i)
        M = beta * P + (1 - beta) * Q
        g = (1 - beta) * torch.log(Q / M)
        return Q * (g - (Q * g).sum(-1, keepdim=True))
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# 역 KL: 시퀀스 수준 기울기 = GKD(온정책, 역 KL) 기울기 + 미래 항
# ---------------------------------------------------------------------------
def future_term_loss(space: Space, rowsT, rowsS):
    """sum_y pS(y) sum_n log pS(y_n|y_<n) * sum_{m>n} r_m(y).detach(),  r_m = log pS - log pT (토큰 m).
    이 손실의 기울기가 '시퀀스 수준 역 KL 기울기 - GKD(lam=1, 역 KL, 합) 기울기' 와 같다(03 §2.3)."""
    r = torch.zeros(space.S, space.L)
    lp = torch.zeros(space.S, space.L)
    for n in range(space.L):
        lps = rowsS[n][space.prefix_idx[n], space.seqs[:, n]]
        lpt = rowsT[n][space.prefix_idx[n], space.seqs[:, n]]
        r[:, n] = torch.where(space.valid[:, n], (lps - lpt).detach(), torch.zeros(space.S))
        lp[:, n] = torch.where(space.valid[:, n], lps, torch.zeros(space.S))
    future = torch.flip(torch.cumsum(torch.flip(r, [1]), 1), [1]) - r  # sum_{m>n} r_m
    w = space.seq_logp(rowsS).exp().detach()
    return (w * (lp * future).sum(1)).sum()


# ---------------------------------------------------------------------------
# 문맥을 보지 못하는 학생의 정지점 (L=2): 평균장 고정점과 GKD 역 KL 고정점
# ---------------------------------------------------------------------------
def meanfield_fixed_point(joint_logp, q1_init, q2_init, iters: int = 2000):
    """곱 분포 q1(a) q2(b) 가 KL(q || p) 를 줄이는 정지점은 평균장 갱신의 고정점이다:
    q1(a) ∝ exp(sum_b q2(b) log p(a,b)),  q2(b) ∝ exp(sum_a q1(a) log p(a,b)).
    닫힌 식 사상의 반복이고 학습이 아니다(3x3 표, 결정적)."""
    q1, q2 = q1_init.clone(), q2_init.clone()
    for _ in range(iters):
        q1 = torch.softmax((joint_logp * q2[None, :]).sum(1), dim=0)
        q2 = torch.softmax((joint_logp * q1[:, None]).sum(0), dim=0)
    return q1, q2


def gkd_reverse_blind_fixed_point(space: Space, rowsT):
    """L=2, 문맥 무시 학생에서 GKD(lam=1, 역 KL, 합) 기울기장의 영점.
    위치 0 성분은 KL(q1 || pT1) 만 보므로 q1 = pT(.|빈 접두사).
    위치 1 성분은 sum_a q1(a) KL(q2 || pT(.|a)) 의 기울기이므로 q2 ∝ exp(sum_a q1(a) log pT(.|a)) (기하 평균)."""
    assert space.L == 2 and not space.eos
    q1 = rowsT[0][0].exp()
    log_cond = rowsT[1]  # (V, V): 접두사 a 의 조건부 로그 확률
    q2 = torch.softmax((q1[:, None] * log_cond).sum(0), dim=0)
    return q1, q2


def free_logits_from_probs(q):
    """확률 (L, V) -> 자유 로짓 (L, V-1) (마지막 로짓 0 기준)."""
    lq = torch.log(q)
    return (lq - lq[:, -1:])[:, :-1]


def seq_logp_of_blind(space: Space, free):
    return space.seq_logp(space.logp_rows(blind_theta(free, space.V, space.L)))


# ---------------------------------------------------------------------------
# 계산 비용 산술 (부록 A.2의 표본 추출 오버헤드 1.8x, 2x, 2.2x 점검용 단순 모형)
# ---------------------------------------------------------------------------
def implied_decode_penalty(ratio: float, overhead: float) -> float:
    """고정 데이터 한 스텝 = 교사 순전파 2 N_T + 학생 순전파·역전파 6 N_S (토큰당 FLOPs).
    온정책은 학생 생성 2 kappa N_S 를 더한다(kappa=1 은 순전파와 같은 FLOPs, kappa>1 은 디코딩의 비효율).
    overhead = 1 + 2 kappa N_S / (2 N_T + 6 N_S)  =>  kappa = (overhead-1)(2 r + 6)/2,  r = N_T/N_S."""
    return (overhead - 1.0) * (2.0 * ratio + 6.0) / 2.0
