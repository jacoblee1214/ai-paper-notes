"""BYOL (Grill et al., arXiv:2006.07733)의 손실, stop-gradient, EMA 타깃 갱신을 PyTorch로 짠 최소 구현.

학습하지 않는다. 무작위 초기화한 작은 온라인·타깃 네트워크와 고정 텐서로 식과 기울기 구조만 확인한다.
가중치 갱신은 많아야 10스텝(`sgd_steps`)이고, 이미지 데이터, 증강, ImageNet 학습은 하지 않는다.

논문 식 번호
  (1) 타깃 EMA ξ ← τξ + (1−τ)θ        (2) L = ||q̄ − z̄'||² = 2 − 2cos     (3) 대칭화 L + L~
  (4) 최적 예측기 q* = E[z'|z_θ]       (5) ∇θ E||q*(z_θ) − z'||² = ∇θ E[Σ Var(z'_i | z_θ)]
  (6)–(8) InfoNCE^{α,β}                 (3.3절) τ 코사인 일정           부록 I.2 최적 선형 예측기
"""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn as nn

DT = torch.float64

# ---------------------------------------------------------------------------
# 1. 손실 (식 2, 3)
# ---------------------------------------------------------------------------


def l2_normalize(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True)


def regression_loss(p: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
    """식 (2): ||p/||p|| − z'/||z'||||² (표본별). 2 − 2cos 와 같다."""
    return (l2_normalize(p) - l2_normalize(z_t)).pow(2).sum(-1)


def regression_loss_cos(p: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
    """식 (2)의 오른쪽 변: 2 − 2⟨p, z'⟩/(||p||·||z'||)."""
    return 2 - 2 * (p * z_t).sum(-1) / (p.norm(dim=-1) * z_t.norm(dim=-1))


def regression_loss_pseudocode(p: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
    """부록 J.3의 의사코드: −2·cos (상수 2가 빠짐). 기울기는 식 (2)와 같다."""
    return -2 * (p * z_t).sum(-1) / (p.norm(dim=-1) * z_t.norm(dim=-1))


# ---------------------------------------------------------------------------
# 2. 작은 온라인·타깃 네트워크 (3.1절: f_θ 인코더, g_θ 사영기, q_θ 예측기)
# ---------------------------------------------------------------------------


class MLP(nn.Module):
    """부록 J.2: Linear – BatchNorm – ReLU – Linear. 공식 코드는 마지막 Linear에 bias가 없다(04 D3)."""

    def __init__(self, d_in: int, d_hid: int, d_out: int, bias_last: bool = True):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid), nn.BatchNorm1d(d_hid), nn.ReLU(), nn.Linear(d_hid, d_out, bias=bias_last)
        )

    def forward(self, x):
        return self.net(x)


class BYOLNet(nn.Module):
    """x → y=f(x) → z=g(y) → p=q(z). use_predictor=False면 p = z (예측기 없음)."""

    def __init__(self, d_in=16, d_enc=32, d_hid=64, d_proj=8, use_predictor=True, bias_last=True):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(d_in, d_enc), nn.ReLU())
        self.projector = MLP(d_enc, d_hid, d_proj, bias_last)
        self.predictor = MLP(d_proj, d_hid, d_proj, bias_last) if use_predictor else nn.Identity()
        self.to(DT)

    def forward(self, x):
        y = self.encoder(x)
        z = self.projector(y)
        return {"y": y, "z": z, "p": self.predictor(z)}


def make_net(seed: int, **kw) -> BYOLNet:
    torch.manual_seed(seed)
    return BYOLNet(**kw)


def make_target(online: BYOLNet, same_init: bool = True, seed: int = 999) -> BYOLNet:
    """타깃 네트워크. same_init=True면 온라인의 복사(부록 J.5 의사코드의 같은 rng 초기화와 같다).
    False면 다른 시드로 초기화한다(공식 코드, 04 D1)."""
    if same_init:
        t = BYOLNet(**_cfg(online))
        t.load_state_dict(online.state_dict())
        return t
    torch.manual_seed(seed)
    return BYOLNet(**_cfg(online))


def _cfg(net: BYOLNet) -> dict:
    d_in = net.encoder[0].in_features
    d_enc = net.encoder[0].out_features
    d_hid = net.projector.net[0].out_features
    d_proj = net.projector.net[3].out_features
    return dict(
        d_in=d_in, d_enc=d_enc, d_hid=d_hid, d_proj=d_proj,
        use_predictor=not isinstance(net.predictor, nn.Identity),
        bias_last=net.projector.net[3].bias is not None,
    )


def byol_loss(online: nn.Module, target: nn.Module, v1, v2, target_mode: str = "no_grad", symmetric: bool = True):
    """식 (3): L = L(v→online, v'→target) + L~ (두 뷰를 맞바꿈), 배치 평균.

    target_mode: "no_grad" (타깃 순전파를 그래프 밖에서), "detach" (순전파 뒤 detach), "none" (stop-gradient 없음).
    두 뷰는 각각 따로 네트워크에 넣는다(부록 J.3: BN 통계가 뷰별로 계산됨)."""
    o1, o2 = online(v1), online(v2)
    ctx = torch.no_grad() if target_mode == "no_grad" else contextlib.nullcontext()
    with ctx:
        t1, t2 = target(v1), target(v2)
    if target_mode == "detach":
        t1, t2 = {k: v.detach() for k, v in t1.items()}, {k: v.detach() for k, v in t2.items()}
    loss = regression_loss(o1["p"], t2["z"])
    if symmetric:
        loss = loss + regression_loss(o2["p"], t1["z"])
    return loss.mean()


def flat_grad(module: nn.Module) -> torch.Tensor:
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in module.parameters()])


def grad_of(loss_fn, module: nn.Module) -> torch.Tensor:
    module.zero_grad(set_to_none=True)
    loss_fn().backward()
    return flat_grad(module).clone()


# ---------------------------------------------------------------------------
# 3. EMA 타깃 갱신 (식 1)와 τ 일정 (3.3절)
# ---------------------------------------------------------------------------


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    """식 (1): ξ ← τξ + (1−τ)θ. 매개변수만 갱신한다(BN 버퍼는 건드리지 않음)."""
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.mul_(tau).add_(po, alpha=1 - tau)


@torch.no_grad()
def ema_update_pseudocode(target: nn.Module, online: nn.Module, tau: float) -> None:
    """부록 J.5 / 공식 코드의 꼴: x + (1−τ)(y−x)."""
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.add_((1 - tau) * (po - pt))


def tau_schedule(k: int, K: int, tau_base: float) -> float:
    """3.3절: τ = 1 − (1−τ_base)·(cos(πk/K)+1)/2."""
    return 1 - (1 - tau_base) * (math.cos(math.pi * k / K) + 1) / 2


def ema_closed_form(xi0, thetas, tau):
    """ξ_n = τ^n ξ_0 + (1−τ) Σ_{k<n} τ^{n−1−k} θ_k (θ_k는 k번째 EMA 시점의 온라인 값)."""
    n = len(thetas)
    out = tau**n * xi0
    for k, th in enumerate(thetas):
        out = out + (1 - tau) * tau ** (n - 1 - k) * th
    return out


def sgd_steps(online: BYOLNet, target: BYOLNet, v1, v2, lr: float, tau: float, steps: int, target_mode="no_grad"):
    """많아야 10스텝의 평범한 SGD + EMA. 식 (3)의 순서: 온라인 갱신 뒤, 갱신된 θ로 타깃 갱신.
    반환: 스텝별 손실, 갱신 뒤 θ 기록, 타깃 기록."""
    assert steps <= 10
    losses, thetas, xis = [], [], []
    for _ in range(steps):
        online.zero_grad(set_to_none=True)
        loss = byol_loss(online, target, v1, v2, target_mode)
        loss.backward()
        with torch.no_grad():
            for p in online.parameters():
                p.sub_(lr * p.grad)
        ema_update(target, online, tau)
        losses.append(loss.item())
        thetas.append([p.detach().clone() for p in online.parameters()])
        xis.append([p.detach().clone() for p in target.parameters()])
    return losses, thetas, xis


# ---------------------------------------------------------------------------
# 4. 최적 예측기 (식 4, 5, 부록 H, I.2)
# ---------------------------------------------------------------------------


def optimal_linear_predictor(Z: torch.Tensor, Zt: torch.Tensor, detach: bool) -> torch.Tensor:
    """부록 I.2: Q* = (ZᵀZ)⁻¹ ZᵀZ'. detach=True면 Q*를 상수로 둔다(BYOL의 기울기 방향)."""
    Q = torch.linalg.solve(Z.T @ Z, Z.T @ Zt)
    return Q.detach() if detach else Q


def linear_predictor_loss(Z, Zt, Q):
    return (Z @ Q - Zt).pow(2).sum()


def set_partitions(items):
    """집합 분할을 모두 열거한다(작은 n에서 Bell 수)."""
    items = list(items)
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in set_partitions(rest):
        yield [[first]] + part
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]


def cell_stats(w: torch.Tensor, zt: torch.Tensor, cell):
    """셀(온라인 투영 값이 같은 x들의 집합) 안의 확률질량, 조건부 평균, 조건부 분산 합."""
    idx = [(x, a) for x in cell for a in range(w.shape[1])]
    ws = torch.stack([w[x, a] for x, a in idx])
    zs = torch.stack([zt[x, a] for x, a in idx])
    m = ws.sum()
    mean = (ws[:, None] * zs).sum(0) / m
    var = (ws * (zs - mean).pow(2).sum(-1)).sum() / m  # Σ_i Var(z'_i | cell)
    return m, mean, var


def expected_cond_var(w, zt, partition) -> torch.Tensor:
    """E[Σ_i Var(z'_i | cell)] = Σ_cell P(cell)·(셀 안 분산 합). 식 (5)의 우변 값."""
    return sum(cell_stats(w, zt, c)[0] * cell_stats(w, zt, c)[2] for c in partition)


def mse_of_predictor(w, zt, partition, q_cells) -> torch.Tensor:
    """E||q(z_θ) − z'||², q는 셀마다 상수 q_cells[c]. 정확한 기댓값(표본 추출 없음)."""
    total = torch.zeros((), dtype=w.dtype)
    for c, q in zip(partition, q_cells):
        for x in c:
            for a in range(w.shape[1]):
                total = total + w[x, a] * (q - zt[x, a]).pow(2).sum()
    return total


def refines(a, b) -> bool:
    """분할 a가 b의 세분인지(a의 모든 셀이 b의 한 셀 안에 들어감)."""
    return all(any(set(c) <= set(d) for d in b) for c in a)


# ---------------------------------------------------------------------------
# 5. InfoNCE^{α,β} (식 6–8, 부록 F.4)
# ---------------------------------------------------------------------------


def cosine_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return l2_normalize(a) @ l2_normalize(b).T


def infonce_alpha_beta(S_vv, S_vvp, alpha: float, beta: float) -> torch.Tensor:
    """식 (8)/(6): (2/B)Σ S(v_i,v_i') − β(2α/B)Σ ln(Σ_{j≠i} e^{S(v_i,v_j)/α} + Σ_j e^{S(v_i,v_j')/α}).
    최대화하는 목적이다. BYOL 손실(최소화)과 부호가 반대라는 점에 주의한다."""
    B = S_vv.shape[0]
    pos = 2 / B * S_vvp.diagonal().sum()
    neg_same = (torch.exp(S_vv / alpha) * (1 - torch.eye(B, dtype=S_vv.dtype))).sum(1)
    neg_cross = torch.exp(S_vvp / alpha).sum(1)
    return pos - beta * 2 * alpha / B * torch.log(neg_same + neg_cross).sum()


def infonce_eq11(S_vv, S_vvp, alpha: float) -> torch.Tensor:
    """식 (11): (1/B) Σ ln[ e^{f_ii'} / ((1/B)(Σ_{j≠i} e^{f_ij} + Σ_j e^{f_ij'})) ], f = S/α."""
    B = S_vv.shape[0]
    f, fp = S_vv / alpha, S_vvp / alpha
    den = ((torch.exp(f) * (1 - torch.eye(B, dtype=f.dtype))).sum(1) + torch.exp(fp).sum(1)) / B
    return (fp.diagonal() - torch.log(den)).mean()


def infonce_eq13(S_vv, S_vvp, alpha: float) -> torch.Tensor:
    """식 (13)(부록 F.5의 원래 SimCLR 꼴): (1/B)ΣS_ii'/α − (1/B)Σ ln(Σ_{j≠i} e^{S_ij/α} + Σ_j e^{S_ij'/α})."""
    B = S_vv.shape[0]
    neg = (torch.exp(S_vv / alpha) * (1 - torch.eye(B, dtype=S_vv.dtype))).sum(1) + torch.exp(S_vvp / alpha).sum(1)
    return (S_vvp.diagonal() / alpha).mean() - torch.log(neg).mean()


# ---------------------------------------------------------------------------
# 6. 동역학이 보존장인지 (3.2절 "어떤 손실의 경사 하강도 아닐 것")
# ---------------------------------------------------------------------------


def tiny_unpack(u: torch.Tensor, d_in: int, d_enc: int, d_proj: int):
    """BN 없는 아주 작은 BYOL의 매개변수 벡터를 (W1, W2, W3)로 푼다. 인코더 tanh, 사영기 선형, 예측기 선형."""
    n1, n2 = d_in * d_enc, d_enc * d_proj
    return u[:n1].view(d_in, d_enc), u[n1:n1 + n2].view(d_enc, d_proj), u[n1 + n2:].view(d_proj, d_proj)


def tiny_n_params(d_in, d_enc, d_proj) -> int:
    return d_in * d_enc + d_enc * d_proj + d_proj * d_proj


def tiny_loss(theta, xi, v1, v2, dims, use_predictor=True):
    """theta: 온라인 (W1,W2,W3) 벡터, xi: 타깃 벡터. 기울기는 θ에 대해서만 취한다(stop-gradient)."""
    W1, W2, W3 = tiny_unpack(theta, *dims)
    X1, X2, X3 = tiny_unpack(xi, *dims)

    def on(v):
        z = torch.tanh(v @ W1) @ W2
        return z @ W3 if use_predictor else z

    def tg(v):
        return torch.tanh(v @ X1) @ X2

    return (regression_loss(on(v1), tg(v2)) + regression_loss(on(v2), tg(v1))).mean()


def tiny_field(u, v1, v2, dims, tau, use_predictor=True):
    """BYOL 동역학의 연속 시간 벡터장 F(θ,ξ) = (−∇θ L, −(1−τ)(ξ−θ))."""
    P = u.numel() // 2
    theta = u[:P]
    xi = u[P:]
    th = theta if theta.requires_grad else theta.clone().requires_grad_(True)
    g = torch.autograd.grad(tiny_loss(th, xi, v1, v2, dims, use_predictor), th, create_graph=True)[0]
    return torch.cat([-g, -(1 - tau) * (xi - theta)])


# ---------------------------------------------------------------------------
# 7. 매개변수 산술
# ---------------------------------------------------------------------------


def mlp_params(d_in: int, d_hid: int, d_out: int, bias_last: bool) -> int:
    """Linear(d_in,d_hid) + BN(γ,β) + Linear(d_hid,d_out)."""
    return d_in * d_hid + d_hid + 2 * d_hid + d_hid * d_out + (d_out if bias_last else 0)


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())

