"""RMSNorm(arXiv:1910.07467) 최소 구현. 학습하지 않는다(가중치 갱신 없음). float64, CPU.

논문 식 번호:
  (2)-(3) LayerNorm,  (4) RMSNorm,  (5) 일반형 y = f(Wx / RMS(a) * g + b),
  (6) RMS(alpha x) = alpha RMS(x),  (8) dL/dg, dL/db,  (9)-(10) dL/dW,  5절 pRMSNorm.

이 파일의 정규화 함수는 마지막 차원에 대해 정규화한다. eps 기본값은 0(논문 식에는 eps가 없다).
공식 코드의 세 구현(Theano, TensorFlow, PyTorch)은 eps 위치와 부분 크기 k의 올림·내림이 서로 다르다
(`rms_norm_official_torch` 참고). 공식 코드는 실행하지 않았고 읽고 같은 식을 다시 짰다.
"""
import math

import torch

DT = torch.float64


# ---------------------------------------------------------------- 정규화 함수
def layer_norm(a, g=None, b=None, eps=0.0):
    """식 (2)-(3): (a - mu) / sqrt(sigma^2 + eps) * g + b. sigma^2는 1/n(편향) 분산."""
    mu = a.mean(-1, keepdim=True)
    var = ((a - mu) ** 2).mean(-1, keepdim=True)
    out = (a - mu) / torch.sqrt(var + eps)
    if g is not None:
        out = out * g
    if b is not None:
        out = out + b
    return out


def rms(a, eps=0.0):
    return torch.sqrt((a * a).mean(-1, keepdim=True) + eps)


def rms_norm(a, g=None, b=None, eps=0.0):
    """식 (4): a / RMS(a) * g (+ b). 논문 본문은 b를 일반형 (5)에만 둔다."""
    out = a / rms(a, eps)
    if g is not None:
        out = out * g
    if b is not None:
        out = out + b
    return out


def partial_k(n, p):
    """5절: k = ceil(n * p)."""
    return math.ceil(n * p - 1e-12)


def prms(a, p, eps=0.0):
    """5절 pRMSNorm의 통계: 앞 k = ceil(n p)개 원소만으로 sqrt(1/k sum a_i^2)."""
    k = partial_k(a.shape[-1], p)
    return torch.sqrt((a[..., :k] ** 2).mean(-1, keepdim=True) + eps)


def prms_norm(a, p, g=None, b=None, eps=0.0):
    out = a / prms(a, p, eps)
    if g is not None:
        out = out * g
    if b is not None:
        out = out + b
    return out


def rms_norm_official_torch(x, scale, p=-1.0, eps=1e-8):
    """공식 `rmsnorm_torch.py`(HEAD 2e726f1)의 forward를 읽고 다시 짠 것.
    eps를 RMS **밖**에 더하고(x / (rms + eps)), 부분 크기는 int(d * p)(내림)이다."""
    d = x.shape[-1]
    if p < 0.0 or p > 1.0:
        norm_x = x.norm(2, dim=-1, keepdim=True)
        d_x = d
    else:
        partial_size = int(d * p)
        norm_x = x[..., :partial_size].norm(2, dim=-1, keepdim=True)
        d_x = partial_size
    rms_x = norm_x * d_x ** (-1.0 / 2)
    return scale * (x / (rms_x + eps))


def rms_norm_llama_style(x, weight, eps=1e-6):
    """HF transformers 5.24.1 `LlamaRMSNorm.forward`(정적으로 읽고 다시 짠 것): float32로 올려 통계를 내고
    eps를 제곱평균 안(rsqrt(var + eps))에 더하며, 입력 dtype으로 되돌린 뒤 gain을 곱한다. T5LayerNorm과 같은 식."""
    in_dtype = x.dtype
    h = x.to(torch.float32)
    var = h.pow(2).mean(-1, keepdim=True)
    h = h * torch.rsqrt(var + eps)
    return weight * h.to(in_dtype)


# ---------------------------------------------------------------- 기울기 식
def rms_jacobian(a, g=None):
    """d abar / d a (한 벡터). 식 (9)의 R = (1/RMS)(I - a a^T / (n RMS^2))에 diag(g)를 곱한 것."""
    n = a.shape[-1]
    r = rms(a).squeeze(-1)
    R = (torch.eye(n, dtype=a.dtype) - torch.outer(a, a) / (n * r ** 2)) / r
    return R if g is None else g[:, None] * R


def grad_W_eq9(W, x, g, dLdv):
    """식 (9)를 한 표본에 대해 푼 것: dL/dW = (R^T (g * dL/dv)) x^T. a = W x, 출력은 (n, m)."""
    a = W @ x
    R = rms_jacobian(a)  # 대칭
    dLda = R.T @ (g * dLdv)
    return torch.outer(dLda, x)


# ---------------------------------------------------------------- 닫힌 식(부분 RMS의 통계)
def expected_prms_gauss(k):
    """a_i ~ N(0,1) iid일 때 E[sqrt(chi2_k / k)] = sqrt(2/k) Gamma((k+1)/2) / Gamma(k/2)."""
    return math.exp(0.5 * math.log(2.0 / k) + math.lgamma((k + 1) / 2) - math.lgamma(k / 2))


def expected_inv_prms_gauss(k):
    """E[1/RMS_k] = sqrt(k/2) Gamma((k-1)/2) / Gamma(k/2). k = 1이면 발산(inf)."""
    if k <= 1:
        return math.inf
    return math.exp(0.5 * math.log(k / 2.0) + math.lgamma((k - 1) / 2) - math.lgamma(k / 2))


def prob_prms_below(k, t):
    """P(RMS_k < t) = P(chi2_k < k t^2) = gammainc(k/2, k t^2 / 2)."""
    return float(torch.special.gammainc(torch.tensor(k / 2.0, dtype=DT), torch.tensor(k * t * t / 2.0, dtype=DT)))


# ---------------------------------------------------------------- 연산 수 산술(시간 아님)
def ops_layer_norm(n, bias=True):
    """벡터 하나, 덧셈·곱셈·나눗셈·sqrt 각 1회로 센 연산 수.
    평균 n(덧셈 n-1 + 나눗셈 1), 중심화 n, 제곱 n, 분산 합 n(덧셈 n-1 + 나눗셈 1), +eps 1, sqrt 1,
    나눗셈 n, gain n, (bias n)."""
    return n + n + n + n + 1 + 1 + n + n + (n if bias else 0)


def ops_rms_norm(n, bias=False):
    """제곱 n, 합 n(덧셈 n-1 + 나눗셈 1), +eps 1, sqrt 1, 나눗셈 n, gain n, (bias n)."""
    return n + n + 1 + 1 + n + n + (n if bias else 0)


def ops_prms_norm(n, p, bias=False):
    k = partial_k(n, p)
    return k + k + 1 + 1 + n + n + (n if bias else 0)


def time_reduction(t_ref, t_new):
    """논문 표의 괄호 값: (T_LN - T_new) / T_LN."""
    return (t_ref - t_new) / t_ref


def overhead_removed(t_base, t_ln, t_new):
    """LayerNorm이 더한 시간(t_ln - t_base) 가운데 t_new가 없앤 비율."""
    return (t_ln - t_new) / (t_ln - t_base)


# ---------------------------------------------------------------- 논문 표의 시간 값(옮겨 적음)
# (표, 모델) -> {방법: (평균 시간, 표준편차(3회 실행), 괄호 속 속도 향상(%))}, "baseline"은 정규화 없는 모델.
# 시간 단위는 표마다 다르다(표 2-4: 1k 스텝 초, 표 6: 0.1k 스텝 초, 표 8: 0.1k 스텝 초, 표 10: 에폭 초).
PAPER_TIMES = {
    "표 2 RNNSearch TF": {"baseline": (399, 3.40, None), "LN": (665, 32.5, None), "L2": (482, 19.7, None),
                          "RMS": (501, 11.8, 24.7), "pRMS": (493, 10.7, 25.9)},
    "표 3 RNNSearch Theano": {"baseline": (596, 20.8, None), "LN": (988, 1.10, None),
                              "RMS": (652, 24.1, 34.0), "pRMS": (658, 17.9, 33.4)},
    "표 3 RNNSearch PyTorch": {"baseline": (427, 6.50, None), "LN": (857, 17.2, None),
                               "RMS": (763, 16.2, 11.0), "pRMS": (754, 36.1, 12.0)},
    "표 4 Transformer": {"LN": (248, 1.31, None), "RMS": (231, 0.04, 6.9), "pRMS": (225, 1.63, 9.3)},
    "표 6 attentive reader": {"baseline": (315, 6.30, None), "LN": (392, 5.70, None),
                              "RMS": (333, 5.20, 15.1), "pRMS": (330, 5.50, 15.8)},
    "표 8 order-embedding": {"baseline": (2.11, 0.047, None), "LN": (12.02, 0.191, None),
                             "RMS": (7.12, 0.207, 40.8), "pRMS": (4.34, 0.168, 63.9)},
    "표 10 CIFAR-10": {"baseline": (21, 0.0, None), "LN": (39, 0.4, None),
                       "RMS": (31, 0.5, 20.5), "pRMS": (30, 0.4, 23.1)},
}
