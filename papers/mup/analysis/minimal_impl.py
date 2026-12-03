"""Tensor Programs V (muP, arXiv:2203.03466) 최소 구현. 학습은 하지 않는다.

abc 매개변수화로 SP(표준)와 muP를 한 틀에 담는다. 매개변수 텐서 하나는
    유효 가중치 W = A * w,  w 초기화 ~ N(0, B2),  학습률 = eta * C
세 수 (A, B2, C)로 정해지고, 어떤 표를 쓰느냐에 따라 폭 n에 대한 값이 달라진다.

    "SP"  : A=1, B2=1/fan_in, C=1                                (표 3의 회색 글씨)
    "T3"  : 논문 표 3 (기본 muP). 식 (4)처럼 기준 폭 n0에서 SP와 같아지게 폭 비율 ñ = n/n0를 쓴다
    "T8"  : 표 8 (구현하기 쉬운 형태, 곱셈 계수 사용)
    "T9"  : 표 9 ([57]의 원형. 곱셈 계수 sqrt(fan_out), 1/sqrt(fan_in))

표 8과 표 9는 표 3에서 보조정리 J.1 (A<-A*t, B<-B/t, SGD면 C<-C/t^2, Adam이면 C<-C/t)로 얻는다.

여기 있는 것
  - 규칙 함수(rule, lemma_j1)와 MLP, 작은 pre-LN Transformer 블록의 순전파
  - 갱신 한 스텝(많아야 몇 스텝)을 직접 짠 SGD와 Adam으로 적용하는 coord check
  - 지수 대수(sympy)로 계산한 예측(predict_exponents)

가중치 갱신은 coord check용 몇 스텝뿐이고, 데이터셋 학습과 학습률 전이 실험은 하지 않는다.
"""
import math
from dataclasses import dataclass

import numpy as np
import sympy as sp
import torch

torch.set_num_threads(1)

KINDS = ("input", "hidden", "output")
TABLES = ("SP", "T3", "T8", "T9")
OPTS = ("sgd", "adam")


# ----------------------------------------------------------------------------
# 1. 규칙 (A, B2, C)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    A: object   # 곱셈 계수
    B2: object  # w 초기화 분산
    C: object   # 학습률 배율 (마스터 학습률 eta에 곱함)


def _sqrt(x):
    return x ** sp.Rational(1, 2) if isinstance(x, sp.Basic) else math.sqrt(x)


def rule(table, kind, opt, fi, fo, bi=None, bo=None):
    """표 하나의 한 열. fi, fo는 fan_in, fan_out이고 bi, bo는 기준 폭(유한 차원이면 fi, fo와 같다).

    input  : 입력 가중치와 모든 편향 (fan_in이 유한, 편향은 fan_in = 1)
    hidden : 은닉 가중치 (둘 다 폭에 비례)
    output : 출력 가중치 (fan_out이 유한)
    bi, bo를 생략하면 1로 두므로 표 문자 그대로(n0 = 1, "순수 muP")가 된다.
    """
    assert kind in KINDS and opt in OPTS and table in TABLES
    bi = 1 if bi is None else bi
    bo = 1 if bo is None else bo
    mi, mo = fi / bi, fo / bo  # 폭 비율 ñ
    if table == "SP":
        return Rule(1, 1 / fi, 1)
    if table == "T3":
        if kind == "input":
            return Rule(1, 1 / fi, mo if opt == "sgd" else 1)
        if kind == "hidden":
            return Rule(1, 1 / fi, 1 if opt == "sgd" else 1 / mi)
        return Rule(1, 1 / (fi * mi), 1 / mi)
    if table == "T8":
        if kind == "input":
            return Rule(1, 1 / fi, mo if opt == "sgd" else 1)
        if kind == "hidden":
            return Rule(1, 1 / fi, 1 if opt == "sgd" else 1 / mi)
        return Rule(1 / mi, 1 / bi, mi if opt == "sgd" else 1)
    # T9: 기준 폭 없이(n0 = 1) 표 그대로
    if kind == "input":
        return Rule(_sqrt(fo), 1 / fo, 1 if opt == "sgd" else 1 / _sqrt(fo))
    if kind == "hidden":
        return Rule(1, 1 / fi, 1 if opt == "sgd" else 1 / fi)
    return Rule(1 / _sqrt(fi), 1 / fi, 1 if opt == "sgd" else 1 / _sqrt(fi))


def lemma_j1(r, theta, opt):
    """보조정리 J.1: 함수 f_t를 바꾸지 않는 재매개변수화."""
    return Rule(r.A * theta, r.B2 / theta ** 2, r.C / (theta ** 2 if opt == "sgd" else theta))


# ----------------------------------------------------------------------------
# 2. 매개변수 모음과 직접 짠 옵티마이저
# ----------------------------------------------------------------------------
@dataclass
class Spec:
    name: str
    kind: str
    fi: int
    fo: int
    bi: int
    bo: int
    init: str = "normal"  # normal | zeros | ones(유효값 1)


def make_params(specs, table, opt, dtype=torch.float64, seed=0):
    """같은 시드면 표에 상관없이 같은 표준정규 z를 뽑고 w = sqrt(B2) z로 만든다(표끼리 함수 비교용)."""
    P, R = {}, {}
    for i, s in enumerate(specs):
        r = rule(table, s.kind, opt, s.fi, s.fo, s.bi, s.bo)
        g = torch.Generator().manual_seed(seed * 1000 + i)
        shape = (s.fo, s.fi) if s.name[0] == "W" or s.name == "emb" else (s.fo,)
        if s.init == "normal":
            w = math.sqrt(float(r.B2)) * torch.randn(shape, generator=g, dtype=dtype)
        elif s.init == "zeros":
            w = torch.zeros(shape, dtype=dtype)
        else:
            w = torch.full(shape, 1.0 / float(r.A), dtype=dtype)
        P[s.name] = w.requires_grad_(True)
        R[s.name] = r
    return P, R


def eff(P, R, name):
    return float(R[name].A) * P[name]


def update(P, R, grads, opt, eta, state, eps=1e-30, betas=(0.9, 0.999)):
    """SGD 또는 Adam(편향 보정, 알고리즘 1) 한 스텝. 학습률은 eta * C."""
    state["t"] = state.get("t", 0) + 1
    t = state["t"]
    with torch.no_grad():
        for (name, w), g in zip(P.items(), grads):
            lr = eta * float(R[name].C)
            if opt == "sgd":
                w -= lr * g
            else:
                m = state.setdefault("m", {}).setdefault(name, torch.zeros_like(w))
                v = state.setdefault("v", {}).setdefault(name, torch.zeros_like(w))
                m.mul_(betas[0]).add_(g, alpha=1 - betas[0])
                v.mul_(betas[1]).addcmul_(g, g, value=1 - betas[1])
                mhat = m / (1 - betas[0] ** t)
                vhat = v / (1 - betas[1] ** t)
                w -= lr * mhat / (vhat.sqrt() + eps)


# ----------------------------------------------------------------------------
# 3. 모델: MLP (식 2, 3, 4)와 pre-LN Transformer 블록 하나
# ----------------------------------------------------------------------------
def mlp_specs(n, n0, d_in=32, d_out=16):
    return [
        Spec("W1", "input", d_in, n, d_in, n0),
        Spec("b1", "input", 1, n, 1, n0, "zeros"),
        Spec("W2", "hidden", n, n, n0, n0),
        Spec("b2", "input", 1, n, 1, n0, "zeros"),
        Spec("W3", "output", n, d_out, n0, d_out),
    ]


def mlp_forward(P, R, x):
    h1 = x @ eff(P, R, "W1").T + eff(P, R, "b1")
    h2 = torch.relu(h1) @ eff(P, R, "W2").T + eff(P, R, "b2")
    f = torch.relu(h2) @ eff(P, R, "W3").T
    return {"h1": h1, "h2": h2, "f": f}


def tf_specs(n, n0, nh=4, V=64):
    s = [Spec("emb", "input", V, n, V, n0)]
    for ln in ("ln1", "ln2", "lnf"):
        s += [Spec(ln + "g", "input", 1, n, 1, n0, "ones"), Spec(ln + "b", "input", 1, n, 1, n0, "zeros")]
    s += [Spec("Wq", "hidden", n, n, n0, n0), Spec("Wk", "hidden", n, n, n0, n0),
          Spec("Wv", "hidden", n, n, n0, n0), Spec("Wo", "hidden", n, n, n0, n0),
          Spec("Wm1", "hidden", n, 4 * n, n0, 4 * n0), Spec("Wm2", "hidden", 4 * n, n, 4 * n0, n0),
          Spec("Wout", "output", n, V, n0, V)]
    return s


def _ln(x, g, b):
    return torch.nn.functional.layer_norm(x, x.shape[-1:]) * g + b


def tf_forward(P, R, tok, n, n0, nh=4, mup_attn=True):
    """pre-LN 블록 하나. 어텐션 로짓은 SP면 q.k/sqrt(d), muP면 q.k * sqrt(d0)/d (정의 4.1, 부록 B.1)."""
    B, T = tok.shape
    dk, dk0 = n // nh, n0 // nh
    scale = math.sqrt(dk0) / dk if mup_attn else 1 / math.sqrt(dk)
    e = eff(P, R, "emb").T[tok]
    x = _ln(e, eff(P, R, "ln1g"), eff(P, R, "ln1b"))
    q = (x @ eff(P, R, "Wq").T).view(B, T, nh, dk).transpose(1, 2)
    k = (x @ eff(P, R, "Wk").T).view(B, T, nh, dk).transpose(1, 2)
    v = (x @ eff(P, R, "Wv").T).view(B, T, nh, dk).transpose(1, 2)
    att = (q @ k.transpose(-1, -2)) * scale
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    p = torch.softmax(att.masked_fill(mask, float("-inf")), -1)
    h = e + ((p @ v).transpose(1, 2).reshape(B, T, n)) @ eff(P, R, "Wo").T
    m = _ln(h, eff(P, R, "ln2g"), eff(P, R, "ln2b"))
    h = h + torch.relu(m @ eff(P, R, "Wm1").T) @ eff(P, R, "Wm2").T
    logits = _ln(h, eff(P, R, "lnfg"), eff(P, R, "lnfb")) @ eff(P, R, "Wout").T
    return {"emb": e, "att": att, "logits": logits}


# ----------------------------------------------------------------------------
# 4. coord check: 초기화 시점 크기, 역전파 크기, 갱신 후 변화량
# ----------------------------------------------------------------------------
def rms(x):
    return float(x.pow(2).mean().sqrt())


def slope(ns, ys):
    """log2-log2 기울기 (폭 지수)."""
    return float(np.polyfit(np.log2(ns), np.log2(ys), 1)[0])


def _mlp_setup(n, n0, table, opt, seed, B=16, dtype=torch.float64):
    P, R = make_params(mlp_specs(n, n0), table, opt, dtype, seed)
    g = torch.Generator().manual_seed(12345 + seed)
    x = torch.randn(B, 32, generator=g, dtype=dtype)
    y = torch.randn(B, 16, generator=g, dtype=dtype)
    fwd = lambda: mlp_forward(P, R, x)
    loss = lambda out: 0.5 * ((out["f"] - y) ** 2).sum(-1).mean()
    return P, R, fwd, loss


def _tf_setup(n, n0, table, opt, seed, dtype=torch.float64, nh=4, V=64, B=4, T=16):
    P, R = make_params(tf_specs(n, n0, nh, V), table, opt, dtype, seed)
    g = torch.Generator().manual_seed(777 + seed)
    tok = torch.randint(0, V, (B, T), generator=g)
    tgt = torch.randint(0, V, (B, T), generator=g)
    fwd = lambda: tf_forward(P, R, tok, n, n0, nh, mup_attn=(table != "SP"))
    loss = lambda out: torch.nn.functional.cross_entropy(out["logits"].reshape(-1, V), tgt.reshape(-1))
    return P, R, fwd, loss


def coord_trace(setup, n, n0, table, opt, eta, steps=4, seed=0, eps=1e-30, **kw):
    """t = 0..steps에서 같은 입력의 활성 x_t를 기록한다.
    반환: init_rms[이름], delta_rms[이름][t-1] = RMS(x_t - x_0)."""
    P, R, fwd, loss = setup(n, n0, table, opt, seed, **kw)
    with torch.no_grad():
        base = {k: v.detach().clone() for k, v in fwd().items()}
    init = {k: rms(v) for k, v in base.items()}
    delta = {k: [] for k in base}
    st = {}
    for _ in range(steps):
        out = fwd()
        grads = torch.autograd.grad(loss(out), list(P.values()))
        update(P, R, grads, opt, eta, st, eps)
        with torch.no_grad():
            cur = fwd()
        for k in base:
            delta[k].append(rms(cur[k] - base[k]))
    return init, delta


def init_grad_rms(n, n0, table, opt="adam", seed=0):
    """MLP 초기화 시점의 유효 가중치 기울기 RMS (갱신 없음)."""
    P, R, fwd, loss = _mlp_setup(n, n0, table, opt, seed)
    grads = torch.autograd.grad(loss(fwd()), list(P.values()))
    return {k: rms(g) / float(R[k].A) for k, g in zip(P, grads) if k.startswith("W")}


# ----------------------------------------------------------------------------
# 5. 지수 대수 (sympy): 규칙의 n 지수와 첫 스텝 예측
# ----------------------------------------------------------------------------
_n = sp.Symbol("n", positive=True)
_DIMS = {"input": (1, _n), "hidden": (_n, _n), "output": (_n, 1)}


def exp_of(expr):
    """n**r 꼴 식의 지수 r."""
    return sp.nsimplify(sp.simplify(sp.log(sp.sympify(expr)) / sp.log(_n)))


def abc_exponents(table, kind, opt):
    """A = n^-a, B = n^-b (표준편차), C = n^-c 인 (a, b, c). 순수 muP(n0 = 1)와 유한 차원 1로 읽는다."""
    fi, fo = _DIMS[kind]
    r = rule(table, kind, opt, fi, fo, 1, 1)
    return -exp_of(r.A), -exp_of(r.B2) / 2, -exp_of(r.C)


def predict_exponents(table, opt):
    """MLP 한 스텝 뒤 폭 지수의 1차 예측(각 층이 자기 갱신으로 만드는 변화만 센 값).

    규칙: 가우시안 행렬과 상관 없는 벡터의 곱은 n^(1/2) 배(CLT), 텐서곱 갱신과 상관 있는 곱은 n^1 배(LLN).
    e0 = 유효 가중치 초기 좌표 지수 = -(a+b),  u = 한 스텝 갱신 좌표 지수
      SGD : u = -(2a+c) + g (g = 유효 가중치 기울기 좌표 지수),  Adam : u = -(a+c)
    """
    abc = {k: abc_exponents(table, k, opt) for k in KINDS}
    e0 = {k: -(a + b) for k, (a, b, c) in abc.items()}
    half = sp.Rational(1, 2)
    p1 = e0["input"]
    p2 = half + e0["hidden"] + p1
    f0 = half + e0["output"] + p2
    d2 = e0["output"]
    d1 = half + e0["hidden"] + d2
    g = {"input": d1, "hidden": d2 + p1, "output": p2}
    if opt == "sgd":
        u = {k: -(2 * abc[k][0] + abc[k][2]) + g[k] for k in KINDS}
    else:
        u = {k: -(abc[k][0] + abc[k][2]) for k in KINDS}
    return {
        "abc": abc, "e0": e0, "init_h1": p1, "init_h2": p2, "init_f": f0,
        "grad": g, "update": u,
        "d_h1": u["input"], "d_h2": 1 + u["hidden"] + p1, "d_f": 1 + u["output"] + p2,
    }


def mup_invariants():
    """층 종류별 muP 조건에서 나오는 불변량. a+b = -e0, SGD는 2a+c = -u + g, Adam은 a+c = -u 이다
    (보조정리 J.1이 보존하는 양). 기울기 지수 g는 muP 값(input -1, hidden -1, output 0)을 쓴다.
    조건: input e0 = 0, u = 0 / hidden e0 = -1/2, u = -1 / output e0 = -1, u = -1."""
    want_e0 = {"input": 0, "hidden": -sp.Rational(1, 2), "output": -1}
    want_u = {"input": 0, "hidden": -1, "output": -1}
    g_mup = {"input": -1, "hidden": -1, "output": 0}
    return {k: {"a+b": -want_e0[k], "2a+c (SGD)": -want_u[k] + g_mup[k], "a+c (Adam)": -want_u[k]} for k in KINDS}


# ----------------------------------------------------------------------------
# 6. 어텐션 배율 확인용: q.k의 폭 의존
# ----------------------------------------------------------------------------
def qk_scale_stats(d, correlated, n_samples=2000, seed=0):
    """q.k 의 표준편차. correlated면 k = q + 작은 잡음(학습 뒤 q, k가 상관된 상황)."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n_samples, d, generator=g, dtype=torch.float64)
    k = q + 0.3 * torch.randn(n_samples, d, generator=g, dtype=torch.float64) if correlated \
        else torch.randn(n_samples, d, generator=g, dtype=torch.float64)
    dot = (q * k).sum(-1)
    return {"inv_sqrt_d": rms(dot / math.sqrt(d)), "inv_d": rms(dot / d)}


# ----------------------------------------------------------------------------
# 7. 2절 primer: F_n(c) = E f(c (x_1 + ... + x_n)), c = alpha / sqrt(n) 이면 최적 alpha가 n에 안정
# ----------------------------------------------------------------------------
def clt_primer(n, center=2.0, grid=4000, amax=6.0):
    """f(x) = exp(-(x - center)^2 / 2)를 최대화(부호만 반대인 최소화와 같음)하는 최적 alpha_n.
    x_i는 라데마허 +-1, 합 S = 2k - n의 정확한 이항 분포를 쓴다. 가우시안 극한에서는 alpha* = sqrt(center^2 - 1)."""
    k = np.arange(n + 1)
    logp = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in k]) - n * math.log(2)
    s = (2 * k - n) / math.sqrt(n)  # S / sqrt(n)
    p = np.exp(logp)
    alphas = np.linspace(1e-3, amax, grid)
    vals = np.array([(p * np.exp(-0.5 * (a * s - center) ** 2)).sum() for a in alphas])
    return float(alphas[vals.argmax()])


# ----------------------------------------------------------------------------
# 8. 튜닝 비용 산술 (부록 F.3, F.4): FLOPs ~ 파라미터 수 x 토큰 수
# ----------------------------------------------------------------------------
def tuning_cost_ratio(proxy_params, target_params, searches, target_tokens):
    """searches = [(토큰 수, 시도 수), ...]. 반환: 튜닝 FLOPs / 대상 모델 사전학습 FLOPs."""
    return proxy_params * sum(t * n for t, n in searches) / (target_params * target_tokens)
