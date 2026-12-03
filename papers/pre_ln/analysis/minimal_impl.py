"""On Layer Normalization in the Transformer Architecture (Xiong et al., ICML 2020, arXiv:2002.04745)의 최소 구현.

학습하지 않는다. 무작위 초기화한 Post-LN / Pre-LN Transformer 층 쌓기(표 1)를 짜고,
초기화 시점에 순전파 한 번과 역전파 한 번(autograd.grad, 가중치 갱신 없음)으로
  - 층 입력의 노름(보조정리 2),
  - 마지막 FFN 가중치와 층별 가중치의 기울기 노름(정리 1, 그림 3),
  - 층 정규화의 야코비안 노름(보조정리 3),
  - ReLU 가우시안 노름(보조정리 1)
을 잰다. 데이터셋은 없다(입력은 N(0, 1) 벡터, 목표는 무작위 토큰).

초기화는 원문 3.3절과 같다: 행렬은 Xavier 정규 N(0, 2/(n_in+n_out)), 편향은 0(편향 파라미터는 아예 두지 않는다),
층 정규화의 감마는 1, 베타는 0(아핀 파라미터를 두지 않는다). 입력과 출력 임베딩 W_emb는 N(0, 1/d)로 둔다
(원문이 입력 분포만 "같은 가우시안"이라 적고 W_emb의 분산은 적지 않아서 우리가 정한 값이다).

두 설정:
  paper 설정  (원문 3.3절): 단일 헤드, 모든 행렬 d x d, W^Q = W^K = 0(균등 attention), 출력 사영 W^O 없음, 모든 행렬 d x d
  realistic   : 다중 헤드, W^Q, W^K, W^V, W^O Xavier, d_ff = 4d
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

LN_EPS = 1e-5


def layer_norm(x: torch.Tensor) -> torch.Tensor:
    """gamma = 1, beta = 0인 층 정규화(마지막 차원)."""
    return F.layer_norm(x, (x.shape[-1],), eps=LN_EPS)


def xavier(n_in: int, n_out: int, gen: torch.Generator, dtype=torch.float32) -> torch.Tensor:
    """원문 3.3절: N(0, 2/(n_in+n_out))."""
    std = math.sqrt(2.0 / (n_in + n_out))
    return (torch.randn(n_in, n_out, generator=gen, dtype=dtype) * std).requires_grad_(True)


@dataclass
class Layer:
    wq: torch.Tensor
    wk: torch.Tensor
    wv: torch.Tensor
    wo: torch.Tensor | None
    w1: torch.Tensor
    w2: torch.Tensor


@dataclass
class Model:
    d: int
    heads: int
    layers: list[Layer]
    w_emb: torch.Tensor  # (V, d), 고정(기울기를 재지 않는다)
    final_ln: bool = True
    cfg: dict = field(default_factory=dict)


def init_model(d: int, L: int, *, vocab: int = 512, seed: int = 0, paper: bool = True,
               heads: int = 4, d_ff: int | None = None, final_ln: bool = True,
               dtype=torch.float32) -> Model:
    """paper=True이면 원문 3.3절의 단순화(단일 헤드, d x d, W^Q = W^K = 0, W^O 없음).
    paper=False이면 다중 헤드, W^Q, W^K Xavier, W^O 있음, d_ff 기본 4d."""
    gen = torch.Generator().manual_seed(seed)
    if paper:
        h, dff = 1, d
    else:
        h, dff = heads, (4 * d if d_ff is None else d_ff)
    assert d % h == 0
    layers = []
    for _ in range(L):
        if paper:
            wq = torch.zeros(d, d, dtype=dtype, requires_grad=True)
            wk = torch.zeros(d, d, dtype=dtype, requires_grad=True)
        else:
            wq, wk = xavier(d, d, gen, dtype), xavier(d, d, gen, dtype)
        wv = xavier(d, d, gen, dtype)
        wo = None if paper else xavier(d, d, gen, dtype)
        w1, w2 = xavier(d, dff, gen, dtype), xavier(dff, d, gen, dtype)
        layers.append(Layer(wq, wk, wv, wo, w1, w2))
    w_emb = torch.randn(vocab, d, generator=gen, dtype=dtype) / math.sqrt(d)
    return Model(d, h, layers, w_emb, final_ln, dict(paper=paper, L=L, d=d, dff=dff, vocab=vocab, seed=seed))


def attention(x: torch.Tensor, lay: Layer, heads: int) -> torch.Tensor:
    """x: (B, n, d). 다중 헤드 scaled dot-product attention. 마스크 없음(원문 설정은 양방향 인코더)."""
    B, n, d = x.shape
    dk = d // heads
    q = (x @ lay.wq).view(B, n, heads, dk).transpose(1, 2)
    k = (x @ lay.wk).view(B, n, heads, dk).transpose(1, 2)
    v = (x @ lay.wv).view(B, n, heads, dk).transpose(1, 2)
    p = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(dk), dim=-1)
    o = (p @ v).transpose(1, 2).reshape(B, n, d)
    return o @ lay.wo if lay.wo is not None else o


def post_ln_layer(x: torch.Tensor, lay: Layer, heads: int):
    """표 1 왼쪽. 반환: (다음 층 입력 x_{l+1}, LN에 들어가기 직전 x^{post,5})."""
    x2 = x + attention(x, lay, heads)          # x^{post,2}
    x3 = layer_norm(x2)                          # x^{post,3}
    x4 = torch.relu(x3 @ lay.w1) @ lay.w2        # x^{post,4}
    x5 = x3 + x4                                 # x^{post,5}
    return layer_norm(x5), x5


def pre_ln_layer(x: torch.Tensor, lay: Layer, heads: int):
    """표 1 오른쪽. 반환: (다음 층 입력 x_{l+1}, 사용하지 않음)."""
    x1 = layer_norm(x)                           # x^{pre,1}
    x3 = x + attention(x1, lay, heads)           # x^{pre,3} = x + x^{pre,2}
    x4 = layer_norm(x3)                          # x^{pre,4}
    x5 = torch.relu(x4 @ lay.w1) @ lay.w2        # x^{pre,5}
    return x3 + x5, None


def forward(model: Model, x0: torch.Tensor, arch: str):
    """arch in {'post', 'pre'}. 반환 (최종 은닉 상태, 층 입력 목록 [x_0..x_L], post의 x^{post,5} 목록).
    pre이고 model.final_ln이면 마지막에 LN을 한 번 더 한다(표 1, Final LayerNorm). x_L은 L번째 층의 출력(원문 x_{L+1})이다."""
    layer_fn = {"post": post_ln_layer, "pre": pre_ln_layer}[arch]
    xs, x5s = [x0], []
    x = x0
    for lay in model.layers:
        x, x5 = layer_fn(x, lay, model.heads)
        xs.append(x)
        if x5 is not None:
            x5s.append(x5)
    h = layer_norm(x) if (arch == "pre" and model.final_ln) else x
    return h, xs, x5s


def make_batch(model: Model, *, batch: int = 4, n: int = 32, seed: int = 0, dtype=torch.float32):
    gen = torch.Generator().manual_seed(10_000 + seed)
    x0 = torch.randn(batch, n, model.d, generator=gen, dtype=dtype)  # 원문 3.3절: 입력도 같은 가우시안
    y = torch.randint(0, model.w_emb.shape[0], (batch, n), generator=gen)
    return x0, y


def loss_fn(model: Model, h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """위치별 -log softmax_y(W_emb h)의 평균(원문 3.3절)."""
    logits = h @ model.w_emb.T
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


def measure(model: Model, arch: str, *, batch: int = 4, n: int = 32, seed: int = 0,
            params=("w1", "w2")) -> dict:
    """한 번의 순전파와 역전파(autograd.grad, 갱신 없음).
    반환:
      grad[name]  : 층별 프로베니우스 노름 (L,)    name in params
      sq_in       : ||x_l||^2 / d의 평균, l = 0..L (L+1,)  (post는 LN 출력이라 1)
      sq_x5       : post의 ||x^{post,5}||^2 / d, 층별 (L,) (pre는 비어 있음)
      sq_final    : 마지막 LN 직전 상태의 ||.||^2 / d
    """
    x0, y = make_batch(model, batch=batch, n=n, seed=seed, dtype=model.w_emb.dtype)
    h, xs, x5s = forward(model, x0, arch)
    loss = loss_fn(model, h, y)
    tensors = [getattr(lay, p) for p in params for lay in model.layers]
    grads = torch.autograd.grad(loss, tensors)
    L = len(model.layers)
    out = {"loss": float(loss.detach()), "grad": {}}
    for i, p in enumerate(params):
        out["grad"][p] = torch.stack([g.norm() for g in grads[i * L:(i + 1) * L]]).numpy()
    d = model.d
    out["sq_in"] = torch.stack([(x.detach() ** 2).sum(-1).mean() / d for x in xs]).numpy()
    out["sq_x5"] = torch.stack([(x.detach() ** 2).sum(-1).mean() / d for x in x5s]).numpy() if x5s else None
    out["sq_final"] = float((xs[-1].detach() ** 2).sum(-1).mean() / d)
    return out


def expected_grad_profile(model: Model, arch: str, *, K: int = 16, batch: int = 4, n: int = 32, seed: int = 0,
                          params=("w1", "w2")) -> dict:
    """그림 3(a,b)의 "expected gradient"에 해당하는 양: 같은 모델에서 서로 다른 K개 미니배치의 기울기를 평균한 뒤 층별 프로베니우스 노름.
    (원문 3.4절: 미니배치마다 기울기를 기록해 원소별 기대값을 구하고 그 프로베니우스 노름을 쓴다.) 우리 데이터는 무작위라 평균은 대부분 잡음의 평균이다."""
    L = len(model.layers)
    acc = None
    for k in range(K):
        x0, y = make_batch(model, batch=batch, n=n, seed=1000 * (seed + 1) + k, dtype=model.w_emb.dtype)
        h, _, _ = forward(model, x0, arch)
        loss = loss_fn(model, h, y)
        g = torch.autograd.grad(loss, [getattr(lay, p) for p in params for lay in model.layers])
        acc = list(g) if acc is None else [a + b for a, b in zip(acc, g)]
    return {p: torch.stack([(a / K).norm() for a in acc[i * L:(i + 1) * L]]).numpy() for i, p in enumerate(params)}


# ---------------------------------------------------------------- 보조정리

def relu_gaussian_sq_norm(sigma: float, d: int, trials: int, seed: int = 0) -> float:
    """보조정리 1: X ~ N(0, sigma^2 I_d)이면 E||ReLU(X)||^2 = sigma^2 d / 2 의 몬테카를로 추정."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(trials, d, generator=gen, dtype=torch.float64) * sigma
    return float((torch.relu(x) ** 2).sum(-1).mean())


def ln_jacobian_spectral_norm(x: torch.Tensor, eps: float = 0.0):
    """보조정리 3: 층 정규화(gamma=1, beta=0)의 야코비안 J의 스펙트럼 노름과 닫힌 식 sqrt(d)/||x - mean||.
    정확한 식: J = (sqrt(d)/||y||) (I - y y^T/||y||^2)(I - 11^T/d), y = x - mean. 고윳값이 0 또는 1이라 노름이 sqrt(d)/||y||이다."""
    d = x.numel()
    xx = x.detach().to(torch.float64)
    J = torch.autograd.functional.jacobian(
        lambda v: F.layer_norm(v, (d,), eps=eps), xx)
    spec = float(torch.linalg.matrix_norm(J, ord=2))
    y = xx - xx.mean()
    closed = math.sqrt(d) / float(y.norm())
    return spec, closed, float(xx.norm())


def loglog_slope(xs, ys) -> tuple[float, float]:
    """log y = a + s log x 의 최소제곱 기울기 s와 그 표준오차."""
    import numpy as np
    lx, ly = np.log(np.asarray(xs, dtype=float)), np.log(np.asarray(ys, dtype=float))
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, res, *_ = np.linalg.lstsq(A, ly, rcond=None)
    n = len(lx)
    if n > 2:
        resid = ly - A @ coef
        s2 = float(resid @ resid) / (n - 2)
        se = math.sqrt(s2 / float(((lx - lx.mean()) ** 2).sum()))
    else:
        se = float("nan")
    return float(coef[0]), se
