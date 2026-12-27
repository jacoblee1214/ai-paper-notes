"""CPC / InfoNCE (van den Oord et al., arXiv:1807.03748) 최소 구현. 학습 없음, float64, CPU.

두 부분이다.

(A) 정확한 기댓값 (표본 추출 없음). 작은 이산 결합분포 P[c, x]에서 InfoNCE 손실 식 (4)의 기댓값을
    "양성 한 개 + 음성 N-1개(제안분포 p(x)에서)"의 모든 경우를 열거해 정확히 계산한다.
    - exact_infonce_loss      : 모든 음성 튜플 |X|^(N-1)개를 열거
    - exact_infonce_loss_types: 같은 값을 음성의 종류별 개수(다항 계수)로 묶어 N이 큰 경우까지 계산
    - 상호정보 I, 최적 비판자 f* = p(x|c)/p(x), 식 (5)의 사후확률, 부록 식 (6)–(11)·(12)–(15) 검산
(B) 식 (3)의 log-bilinear 예측 f_k = exp(z_{t+k}^T W_k c_t)를 쓰는 작은 CPC 모듈(무작위 초기화, 학습 없음).

참고 구현 없음: 논문은 공식 코드를 공개하지 않았다. 논문 식 번호는 v2 기준.
"""
import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DT = torch.float64


# =============================================================================
# (A) 이산 결합분포에서 정확한 InfoNCE
# =============================================================================


def make_joint(table):
    """양수 표를 결합분포 P[c, x]로 정규화한다(행 c, 열 x)."""
    P = torch.as_tensor(table, dtype=DT)
    return P / P.sum()


def marginals(P):
    return P.sum(1), P.sum(0)  # p(c), p(x)


def mutual_information(P):
    """I(x; c) = sum p(x,c) log p(x,c)/(p(x)p(c)) (식 1). 단위 nat."""
    pc, px = marginals(P)
    m = P > 0
    r = P / (pc[:, None] * px[None, :])
    return (P[m] * torch.log(r[m])).sum().item()


def optimal_critic(P):
    """log f*(x,c) = log p(x|c)/p(x) = pmi (식 2, 5). p=0인 칸은 -inf."""
    pc, px = marginals(P)
    with torch.no_grad():
        return torch.log(P / (pc[:, None] * px[None, :]))


def exact_infonce_loss(P, Fc, N):
    """L_N = -E log f(x+,c) / sum_{j in X} f(x_j,c) (식 4)를 정확히 계산한다.

    (c, x+) ~ P, 음성 N-1개 ~ p(x) 독립. 음성 튜플 |X|^(N-1)개를 모두 열거한다.
    Fc[c, x] = log f(x, c). N >= 1.
    """
    nC, nX = P.shape
    pc, px = marginals(P)
    if N == 1:
        return torch.zeros((), dtype=DT)
    idx = torch.tensor(list(itertools.product(range(nX), repeat=N - 1)), dtype=torch.long)  # (M, N-1)
    w = px[idx].prod(1)  # (M,)
    Fneg = Fc[:, idx]  # (nC, M, N-1)
    total = torch.zeros((), dtype=DT)
    for xp in range(nX):
        fpos = Fc[:, xp][:, None]  # (nC, 1)
        cat = torch.cat([fpos[:, :, None].expand(-1, idx.shape[0], 1), Fneg], dim=2)  # (nC, M, N)
        logp = fpos - torch.logsumexp(cat, dim=2)  # (nC, M)
        total = total - (P[:, xp][:, None] * w[None, :] * logp).nan_to_num(0.0).sum()
    return total


def _compositions(total, parts):
    """합이 total인 길이 parts의 음이 아닌 정수 튜플 전부."""
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in _compositions(total - first, parts - 1):
            yield (first,) + rest


def exact_infonce_loss_types(P, Fc, N):
    """exact_infonce_loss와 같은 값. 음성 N-1개를 순서 없이 "각 x가 몇 번 나왔나"(종류)로 묶어
    다항 확률로 가중한다. 모든 종류를 열거하므로 여전히 정확하다(표본 추출 없음)."""
    nC, nX = P.shape
    pc, px = marginals(P)
    if N == 1:
        return torch.zeros((), dtype=DT)
    comps = torch.tensor(list(_compositions(N - 1, nX)), dtype=DT)  # (T, nX)
    lg = torch.lgamma
    logw = lg(torch.tensor(float(N), dtype=DT)) - lg(comps + 1).sum(1) + (comps * torch.log(px)[None, :]).sum(1)
    w = torch.exp(logw)  # (T,)
    total = torch.zeros((), dtype=DT)
    for xp in range(nX):
        # log(e^{F[c,x+]} + sum_x n_x e^{F[c,x]})
        lse_neg = torch.logsumexp(
            torch.log(comps)[None, :, :] + Fc[:, None, :], dim=2
        )  # (nC, T); log 0 = -inf 처리됨
        lse = torch.logaddexp(Fc[:, xp][:, None].expand(-1, comps.shape[0]), lse_neg)
        logp = Fc[:, xp][:, None] - lse
        total = total - (P[:, xp][:, None] * w[None, :] * logp).nan_to_num(0.0).sum()
    return total


def infonce_bound(P, Fc, N, exact=exact_infonce_loss):
    """I_NCE = log N - L_N (식 2.3 끝의 하한)."""
    return math.log(N) - exact(P, Fc, N).item()


def posterior_positive_exact(P, N):
    """식 (5) 검산. 사전 d ~ Uniform{1..N}, X = (x_1..x_N)에서 x_d ~ p(.|c), 나머지 ~ p(.).
    모든 (c, X, d)에 대해 p(d=i | X, c)를 베이즈 규칙으로 열거해 계산하고
    ratio-softmax(p(x_i|c)/p(x_i) 정규화)와의 최대 절대차를 돌려준다."""
    nC, nX = P.shape
    pc, px = marginals(P)
    pxc = P / pc[:, None]  # p(x|c)
    ratio = pxc / px[None, :]
    worst = 0.0
    for c in range(nC):
        for X in itertools.product(range(nX), repeat=N):
            joint = torch.zeros(N, dtype=DT)  # p(d=i, X | c)
            for i in range(N):
                pr = pxc[c, X[i]]
                for l in range(N):
                    if l != i:
                        pr = pr * px[X[l]]
                joint[i] = pr / N
            post = joint / joint.sum()
            r = torch.tensor([ratio[c, x] for x in X], dtype=DT)
            worst = max(worst, (post - r / r.sum()).abs().max().item())
    return worst


def appendix_chain(P, N):
    """부록 식 (6)–(11)의 각 단계 값을 정확히 계산한다(최적 비판자).

    L_opt  : 식 (6)과 같은 값 = exact_infonce_loss(P, f*)
    eq7    : E log(1 + p(x+)/p(x+|c) * sum_{neg} p(x_j|c)/p(x_j)) (음성 열거)
    eq9    : E log(1 + (N-1) p(x+)/p(x+|c))      ← 식 (8)의 "≈"로 음성 합을 그 기댓값 N-1로 바꾼 값
    eq10   : E log(N p(x+)/p(x+|c)) = log N - I
    식 (8)에서 (9)로 가는 근사는 오차가 있고, (10)이 (9)보다 작다는 부등식은 점별로는 성립하지 않는다.
    """
    nC, nX = P.shape
    pc, px = marginals(P)
    pxc = P / pc[:, None]
    ratio = pxc / px[None, :]  # r(c,x) = p(x|c)/p(x)
    Fopt = torch.log(ratio)
    L_opt = exact_infonce_loss(P, Fopt, N).item()

    idx = torch.tensor(list(itertools.product(range(nX), repeat=N - 1)), dtype=torch.long)
    w = px[idx].prod(1)
    eq7 = 0.0
    for xp in range(nX):
        S = ratio[:, idx].sum(2)  # (nC, M) sum_neg r
        val = torch.log1p(S / ratio[:, xp][:, None])
        eq7 += (P[:, xp][:, None] * w[None, :] * val).nan_to_num(0.0).sum().item()
    eq9 = 0.0
    for xp in range(nX):
        val = torch.log1p((N - 1) / ratio[:, xp])
        eq9 += (P[:, xp] * val).nan_to_num(0.0).sum().item()
    I = mutual_information(P)
    eq10 = math.log(N) - I
    # 점별 부등식 (10): log(1 + (N-1)/r) >= log(N/r) 는 r >= 1일 때만 성립(1 + (N-1)a >= N a  <=>  a <= 1, a = 1/r)
    pointwise_violation_mass = 0.0  # P 질량 중 log(1+(N-1)/r) < log(N/r)인 칸의 비율
    for xp in range(nX):
        r = ratio[:, xp]
        bad = (torch.log1p((N - 1) / r) < torch.log(N / r) - 1e-15) & (P[:, xp] > 0)
        pointwise_violation_mass += P[:, xp][bad].sum().item()
    return {
        "N": N, "I": I, "L_opt": L_opt, "eq7": eq7, "eq9": eq9, "eq10_log_N_minus_I": eq10,
        "bound_log_N_minus_L": math.log(N) - L_opt,
        "pointwise_violation_mass": pointwise_violation_mass,
    }


def deterministic_channel_loss(K, N):
    """x = c (K개 기호, 균등)에서 최적 비판자의 정확한 손실: L = E log(1 + m), m ~ Binomial(N-1, 1/K).
    I = log K. 닫힌 식이라 K가 아주 커도 계산된다."""
    n = N - 1
    ks = torch.arange(0, n + 1, dtype=DT)
    logpmf = (
        torch.lgamma(torch.tensor(n + 1.0, dtype=DT)) - torch.lgamma(ks + 1) - torch.lgamma(n - ks + 1)
        + ks * math.log(1.0 / K) + (n - ks) * math.log1p(-1.0 / K)
    )
    return (torch.exp(logpmf) * torch.log1p(ks)).sum().item()


def noisy_channel_joint(K, eps):
    """c는 균등, x = c 확률 1-eps, 아니면 다른 K-1개 기호 중 균등. I = log K + (1-eps) log(1-eps) + eps log(eps/(K-1))."""
    P = torch.full((K, K), eps / (K - 1) / K, dtype=DT)
    P[torch.arange(K), torch.arange(K)] = (1.0 - eps) / K
    return P


def coarsen(P, mapping, n_out):
    """x를 결정적 함수 g(x)로 합친다(데이터 처리 부등식 시험용). mapping[x] -> 0..n_out-1."""
    Q = torch.zeros(P.shape[0], n_out, dtype=DT)
    for x, y in enumerate(mapping):
        Q[:, y] += P[:, x]
    return Q


def mine_pieces(P, Fc, N):
    """부록 식 (12)–(15) 검산용. 정확한 기댓값 세 개를 돌려준다.
    A     = E_{(x,c)~P} F(x,c)
    lse_N = E_c E_{neg~p(x)^(N-1)} log sum_{neg} e^F          (식 (14)의 둘째 항)
    lse_m = E_c E_neg log( (1/(N-1)) sum_{neg} e^F )          (식 (15)의 둘째 항)
    식 (14) = A - lse_N,  올바른 식 (15) = A - lse_m - log(N-1).  논문 인쇄본은 '+ log(N-1)'."""
    nC, nX = P.shape
    pc, px = marginals(P)
    idx = torch.tensor(list(itertools.product(range(nX), repeat=N - 1)), dtype=torch.long)
    w = px[idx].prod(1)
    A = (P * Fc).nan_to_num(0.0).sum().item()
    lse = torch.logsumexp(Fc[:, idx], dim=2)  # (nC, M)
    lse_N = (pc[:, None] * w[None, :] * lse).sum().item()
    lse_m = lse_N - math.log(N - 1)
    return {"A": A, "lse_N": lse_N, "lse_m": lse_m,
            "eq14": A - lse_N,
            "eq15_as_printed": A - lse_m + math.log(N - 1),
            "eq15_corrected": A - lse_m - math.log(N - 1)}


# =============================================================================
# (B) log-bilinear CPC 모듈 (식 3)과 InfoNCE 계산
# =============================================================================


def infonce_from_scores(scores, pos):
    """scores: (..., N) = log f(x_j, c), pos: (...,) 양성의 위치. L_N의 평균(식 4)."""
    return F.cross_entropy(scores.reshape(-1, scores.shape[-1]), pos.reshape(-1))


class LogBilinearCPC(nn.Module):
    """f_k(x_{t+k}, c_t) = exp(z_{t+k}^T W_k c_t) (식 3). W_k: (dz, dc), 단계마다 다름. 학습하지 않는다.

    forward(z, c, negatives)
      z: (B, T, dz) 인코더 출력 z_t,  c: (B, T, dc) 문맥 c_t
      negatives = "batch": 문맥 (b,t)의 후보는 같은 시각 t+k의 다른 배치 항목 z_{b',t+k}(b'=b가 양성), N = B
                  "all"  : 미니배치 안의 모든 (b', t')의 z_{b',t'} 중 단계 k 목표가 될 수 있는 것(t' >= k),
                           양성은 (b, t+k)
    반환: 단계 k별 손실 dict, 평균 손실, 양성 정확도(그림 3의 지표: 양성 로짓이 모든 음성보다 큼).
    """

    def __init__(self, dz, dc, steps, init_scale=0.02, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W = nn.Parameter(init_scale * torch.randn(steps, dz, dc, generator=g, dtype=DT))
        self.steps = steps

    def scores(self, z, c, k, negatives="batch"):
        """단계 k(1부터)의 (문맥 위치, 후보) 점수와 양성 위치."""
        B, T, _ = z.shape
        Wk = self.W[k - 1]  # (dz, dc)
        pred = c[:, : T - k] @ Wk.T  # (B, T-k, dz): W_k c_t
        if negatives == "batch":
            tgt = z[:, k:]  # (B, T-k, dz): 후보 z_{b', t+k}
            s = torch.einsum("btd,ctd->btc", pred, tgt)  # (B, T-k, B): 후보 b'
            pos = torch.arange(B).view(B, 1).expand(B, T - k)
            return s, pos
        if negatives == "all":
            cand = z[:, k:].reshape(-1, z.shape[-1])  # ((B*(T-k)), dz)
            s = torch.einsum("btd,nd->btn", pred, cand)
            pos = (torch.arange(B).view(B, 1) * (T - k) + torch.arange(T - k).view(1, T - k))
            return s, pos
        raise ValueError(negatives)

    def forward(self, z, c, negatives="batch"):
        losses, accs = {}, {}
        for k in range(1, self.steps + 1):
            s, pos = self.scores(z, c, k, negatives)
            losses[k] = infonce_from_scores(s, pos)
            accs[k] = (s.argmax(-1) == pos).to(DT).mean()
        mean = torch.stack(list(losses.values())).mean()
        return mean, losses, accs


def naive_infonce_step(z, c, W, k, negatives="batch"):
    """LogBilinearCPC.scores와 같은 값을 파이썬 반복문으로 계산하는 기준 구현(식 (3)·(4) 글자 그대로)."""
    B, T, _ = z.shape
    tot, n = 0.0, 0
    for b in range(B):
        for t in range(T - k):
            if negatives == "batch":
                cands = [(b2, t + k) for b2 in range(B)]
            else:
                cands = [(b2, t2) for b2 in range(B) for t2 in range(k, T)]
            logf = torch.stack([z[b2, t2] @ W @ c[b, t] for (b2, t2) in cands])
            pos = cands.index((b, t + k))
            tot = tot - (logf[pos] - torch.logsumexp(logf, 0))
            n += 1
    return tot / n


def infonce_from_embeddings(a, b, tau):
    """SimCLR·CLIP 식 한 방향: a_i와 b_j의 코사인/τ를 점수로 한 InfoNCE(양성 = 대각). 식 (3)에서 W = I/τ, 입력 정규화."""
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    s = a @ b.T / tau
    return F.cross_entropy(s, torch.arange(a.shape[0]))
