"""GAE(gamma, lambda) 최소 구현과 확인용 장난감 (Schulman et al., arXiv:1506.02438, ICLR 2016).

학습하지 않는다. 고정된 보상·가치 수열과, 모든 경우를 열거하는 작은 이진 트리 MDP(정확한 기댓값)만 쓴다.
표본 추출, 환경 시뮬레이션, 옵티마이저는 없다. 전부 float64 CPU.

구성
  gae(...)              역방향 재귀 (A_t = delta_t + gamma*lambda*(1-ended_t)*A_{t+1}), (T, N) 배치
  gae_explicit_sum(...) 식 (16)의 할인된 TD 잔차 합을 그대로 더한 독립 구현 (단일 환경)
  gae_kstep_mixture(...) 식 (11)-(16)의 정의: k단계 추정량의 (1-lambda)lambda^(k-1) 가중 평균
  lambda_return(...)    TD(lambda) 반환 G^lambda. GAE = G^lambda - V 관계 확인용
  discounted_return(...) 몬테카를로(부트스트랩 포함) 할인 반환. lambda=1 극단 확인용
  TreeMDP               깊이 D 이진 트리. 정책 기울기의 정확한 기댓값·분산을 열거로 계산

종료 처리 규칙 (논문은 흡수 상태까지만 다루고 시간 제한은 다루지 않는다)
  terminated[t]=1 : 스텝 t 뒤가 진짜 종단 상태 -> V(s_{t+1}) := 0
  truncated[t]=1  : 스텝 t에서 시간 제한 등으로 잘렸지만 종단은 아님 -> 재귀는 끊고 final_values[t]=V(s_{t+1})로 부트스트랩
  둘 다 없으면 롤아웃 끝(t=T-1)에서 last_value=V(s_T)로 부트스트랩
"""
from __future__ import annotations

import torch

DT = torch.float64


def _as(x):
    return torch.as_tensor(x, dtype=DT)


def _next_values(values, last_value, terminated, truncated, final_values):
    """nv[t] = V(s_{t+1}) 로 쓸 값. 종단이면 0, 잘림이면 final_values[t], 아니면 다음 스텝 가치(마지막은 last_value)."""
    values = _as(values)
    T = values.shape[0]
    nv = torch.cat([values[1:], _as(last_value).unsqueeze(0).expand_as(values[:1])], dim=0)
    term = _as(terminated)
    if truncated is not None:
        trunc = _as(truncated)
        if final_values is None:
            raise ValueError("truncated를 주면 final_values도 줘야 한다")
        nv = torch.where((trunc > 0) & (term == 0), _as(final_values), nv)
        ended = ((term + trunc) > 0).to(DT)
    else:
        ended = (term > 0).to(DT)
    nv = nv * (1.0 - term)
    return nv, ended


def td_residuals(rewards, values, last_value, terminated, gamma, truncated=None, final_values=None):
    """delta_t = r_t + gamma*V(s_{t+1}) - V(s_t)  (식 10 위의 정의)"""
    nv, _ = _next_values(values, last_value, terminated, truncated, final_values)
    return _as(rewards) + gamma * nv - _as(values)


def gae(rewards, values, last_value, terminated, gamma, lam, truncated=None, final_values=None):
    """역방향 재귀 GAE. 입력 모양 (T,) 또는 (T, N). 반환 모양은 rewards와 같다."""
    nv, ended = _next_values(values, last_value, terminated, truncated, final_values)
    delta = _as(rewards) + gamma * nv - _as(values)
    adv = torch.zeros_like(delta)
    running = torch.zeros_like(delta[0])
    for t in reversed(range(delta.shape[0])):
        running = delta[t] + gamma * lam * (1.0 - ended[t]) * running
        adv[t] = running
    return adv


def gae_explicit_sum(rewards, values, last_value, terminated, gamma, lam, truncated=None, final_values=None):
    """식 (16) 그대로: A_t = sum_l (gamma*lambda)^l delta_{t+l}, 에피소드 끝(포함)에서 멈춘다. 단일 환경 (T,)."""
    delta = td_residuals(rewards, values, last_value, terminated, gamma, truncated, final_values)
    _, ended = _next_values(values, last_value, terminated, truncated, final_values)
    T = delta.shape[0]
    out = torch.zeros_like(delta)
    for t in range(T):
        total, w = 0.0, 1.0
        for l in range(t, T):
            total = total + w * delta[l]
            if ended[l] > 0:
                break
            w *= gamma * lam
        out[t] = total
    return out


def gae_kstep_mixture(rewards, values, last_value, terminated, gamma, lam, truncated=None, final_values=None):
    """식 (11)-(16)의 정의대로: k단계 추정량 A^(k)_t = sum_{l<k} gamma^l delta_{t+l} 의 지수 가중 평균.

    n_t = 에피소드(또는 롤아웃) 끝까지 남은 스텝 수. k > n_t 인 항은 존재하지 않으므로
    유한 구간에서는 A^(k) = A^(n_t) (k >= n_t) 로 두고, 가중치 합이 1이 되게 꼬리 가중 lambda^(n_t - 1)을 마지막 항에 준다.
    (무한 지평선이면 이 꼬리는 사라져 논문의 (1-lambda) sum lambda^(k-1) A^(k) 와 같다.) 단일 환경 (T,).
    """
    delta = td_residuals(rewards, values, last_value, terminated, gamma, truncated, final_values)
    _, ended = _next_values(values, last_value, terminated, truncated, final_values)
    T = delta.shape[0]
    out = torch.zeros_like(delta)
    for t in range(T):
        n = 1
        while t + n - 1 < T - 1 and ended[t + n - 1] == 0:
            n += 1
        # A^(k), k = 1..n
        ak = [sum(gamma ** l * delta[t + l] for l in range(k)) for k in range(1, n + 1)]
        total = sum((1 - lam) * lam ** (k - 1) * ak[k - 1] for k in range(1, n)) + lam ** (n - 1) * ak[n - 1]
        out[t] = total
    return out


def lambda_return(rewards, values, last_value, terminated, gamma, lam, truncated=None, final_values=None):
    """TD(lambda) 반환 (Sutton & Barto): G_t = r_t + gamma[(1-lambda) V(s_{t+1}) + lambda G_{t+1}], 끝에서는 부트스트랩만."""
    nv, ended = _next_values(values, last_value, terminated, truncated, final_values)
    r = _as(rewards)
    G = torch.zeros_like(r)
    nxt = _as(last_value).expand_as(r[0]).clone()
    for t in reversed(range(r.shape[0])):
        cont = (1.0 - ended[t]) * ((1 - lam) * nv[t] + lam * nxt) + ended[t] * nv[t]
        G[t] = r[t] + gamma * cont
        nxt = G[t]
    return G


def discounted_return(rewards, last_value, terminated, gamma, truncated=None, final_values=None):
    """부트스트랩이 들어간 할인 반환 sum_l gamma^l r_{t+l} (+ gamma^n V_end). 가치 수열 자체는 쓰지 않는다."""
    r = _as(rewards)
    term = _as(terminated)
    trunc = _as(truncated) if truncated is not None else torch.zeros_like(term)
    fv = _as(final_values) if final_values is not None else torch.zeros_like(r)
    G = torch.zeros_like(r)
    nxt = _as(last_value).expand_as(r[0]).clone()
    for t in reversed(range(r.shape[0])):
        boot = torch.where(term[t] > 0, torch.zeros_like(nxt), torch.where(trunc[t] > 0, fv[t], nxt))
        G[t] = r[t] + gamma * boot
        nxt = G[t]
    return G


def shaped_rewards(rewards, values, last_value, terminated, gamma, truncated=None, final_values=None):
    """식 (20)에서 Phi = V: r~_t = r_t + gamma*Phi(s_{t+1}) - Phi(s_t). 이것이 곧 delta_t다."""
    return td_residuals(rewards, values, last_value, terminated, gamma, truncated, final_values)


# --------------------------------------------------------------------------------------
# 정확한 열거 장난감: 깊이 D 이진 트리, 상태 전이는 결정적, 행동 선택만 확률적, 종단 가치 0.
# 노드 번호는 힙 순서: 자식 = 2i+1+a, 내부 노드 0..2^D-2, 잎 = 종단.
# --------------------------------------------------------------------------------------
class TreeMDP:
    def __init__(self, depth=3, seed=0, reward_scale=1.0, logit_scale=0.7):
        g = torch.Generator().manual_seed(seed)
        self.D = depth
        self.n_int = 2 ** depth - 1
        self.R = (torch.randn(self.n_int, 2, generator=g, dtype=DT) * reward_scale)
        self.theta = torch.randn(self.n_int, 2, generator=g, dtype=DT) * logit_scale
        self.pi = torch.softmax(self.theta, dim=-1)

    @staticmethod
    def child(i, a):
        return 2 * i + 1 + a

    def level(self, i):
        return (i + 1).bit_length() - 1

    def is_leaf(self, i):
        return i >= self.n_int

    def exact_values(self, gamma, R=None, pi=None):
        """V^{pi,gamma}(s), Q^{pi,gamma}(s,a)를 뒤에서 앞으로 DP로 계산."""
        R = self.R if R is None else R
        pi = self.pi if pi is None else pi
        V = torch.zeros(2 ** (self.D + 1) - 1, dtype=DT)
        Q = torch.zeros(self.n_int, 2, dtype=DT)
        for i in reversed(range(self.n_int)):
            for a in range(2):
                Q[i, a] = R[i, a] + gamma * V[self.child(i, a)]
            V[i] = (pi[i] * Q[i]).sum()
        return V, Q

    def trajectories(self):
        """모든 행동열 -> (확률, 노드열 s_0..s_D, 행동열, 보상열)."""
        out = []
        for code in range(2 ** self.D):
            acts = [(code >> (self.D - 1 - k)) & 1 for k in range(self.D)]
            s, p, nodes, rs = 0, 1.0, [0], []
            for a in acts:
                p = p * float(self.pi[s, a])
                rs.append(float(self.R[s, a]))
                s = self.child(s, a)
                nodes.append(s)
            out.append((p, nodes, acts, rs))
        return out

    def grad_logpi(self, node, a):
        """tabular softmax 정책의 d log pi(a|node) / d theta (모양 n_int x 2)를 평평하게."""
        g = torch.zeros(self.n_int, 2, dtype=DT)
        g[node] = -self.pi[node]
        g[node, a] += 1.0
        return g.reshape(-1)

    def estimator_moments(self, adv_fn):
        """adv_fn(nodes, acts, rs) -> (D,) 이점 추정. 반환: 기대 기울기 E[g_hat], 총분산 tr Cov[g_hat], 모든 궤적의 g_hat."""
        gs, ps = [], []
        for p, nodes, acts, rs in self.trajectories():
            A = adv_fn(nodes, acts, rs)
            g = sum(A[t] * self.grad_logpi(nodes[t], acts[t]) for t in range(self.D))
            gs.append(g)
            ps.append(p)
        G = torch.stack(gs)
        P = _as(ps)
        mean = (P[:, None] * G).sum(0)
        var = (P * ((G - mean) ** 2).sum(1)).sum()
        return mean, var, G

    def gae_adv_fn(self, V, gamma, lam, rewards=None):
        """트리 궤적에 gae()를 적용하는 함수. 마지막 스텝은 종단, 가치는 V[노드]."""
        def fn(nodes, acts, rs):
            r = _as(rs if rewards is None else rewards(nodes, acts, rs))
            vals = _as([float(V[n]) for n in nodes[:-1]])
            term = torch.zeros(self.D, dtype=DT)
            term[-1] = 1.0
            return gae(r, vals, 0.0, term, gamma, lam)
        return fn

    def true_discounted_gradient(self, gamma):
        """식 (6): E[sum_t A^{pi,gamma}(s_t,a_t) grad log pi]. A는 DP로 정확히 구한 값."""
        V, Q = self.exact_values(gamma)
        def fn(nodes, acts, rs):
            return [float(Q[nodes[t], acts[t]] - V[nodes[t]]) for t in range(self.D)]
        mean, _, _ = self.estimator_moments(fn)
        return mean

    def autograd_gradient(self, gamma=1.0):
        """기대 (할인) 총보상의 theta 기울기를 autograd로 한 번 계산 (가중치 갱신 없음). gamma=1이면 식 (1)의 참값."""
        theta = self.theta.clone().requires_grad_(True)
        pi = torch.softmax(theta, dim=-1)
        total = torch.zeros((), dtype=DT)
        for p0, nodes, acts, rs in self.trajectories():
            lp = sum(torch.log(pi[nodes[t], acts[t]]) for t in range(self.D))
            ret = sum(gamma ** t * rs[t] for t in range(self.D))
            total = total + torch.exp(lp) * ret
        total.backward()
        return theta.grad.reshape(-1).detach()


def mean_kl_gaussian(delta_v, sigma2):
    """식 (29): 평균이 V, 분산이 sigma^2인 가우시안 둘의 평균 KL = mean (V_new-V_old)^2 / (2 sigma^2)."""
    return (_as(delta_v) ** 2 / (2.0 * sigma2)).mean()
