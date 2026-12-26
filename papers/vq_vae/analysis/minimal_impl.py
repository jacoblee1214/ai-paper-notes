"""VQ-VAE(van den Oord 외, arXiv:1711.00937)의 최소 구현. 학습하지 않는 순전파 성질 확인판.

논문 식 (1)-(3), 부록 A.1의 식 (4)-(8)을 PyTorch(float64, CPU)로 옮긴다. 가중치 갱신, 데이터셋, 표본 평균은 없다.
확인하는 것은 결정적 성질(최근접 코드, straight-through 기울기, 항별 기울기 경로, 비트율 산술, EMA 닫힌 식)이다.

구성
  nearest_code, quantize_ste          식 (1), (2)와 straight-through (3.2절)
  VectorQuantizer                     식 (3)의 세 항을 분리해 돌려주는 양자화 층 (손실 정규화: 논문 합 / 공식 코드 평균)
  TinyVQVAE                           4.1절의 CIFAR 구조를 줄인 인코더-양자화-디코더
  ema_update_paper, ema_update_sonnet 부록 A.1 식 (6)-(8)과 공식 구현(Sonnet)의 Laplace 평활 판
  rate_bits, compression_ratio ...    비트율 산술
  elbo_kl_deterministic               결정적 사후 + 균일 사전의 KL = log K
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

DTYPE = torch.float64


# ---------------------------------------------------------------------------
# 식 (1), (2): 최근접 코드
# ---------------------------------------------------------------------------
def pairwise_sqdist(z: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """||z_i - e_j||^2 를 ||z||^2 - 2 z.e + ||e||^2 로 계산한다 (공식 구현의 식). z: (N, D), e: (K, D)."""
    return (z ** 2).sum(1, keepdim=True) - 2.0 * z @ e.t() + (e ** 2).sum(1)[None, :]


def nearest_code(z: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """식 (1): k = argmin_j ||z_e - e_j||. 동률이면 가장 작은 색인(torch.argmin의 규칙)."""
    return torch.argmin(pairwise_sqdist(z, e), dim=1)


def quantize_ste(z: torch.Tensor, e: torch.Tensor):
    """식 (2) + 3.2절: 순전파는 e_k, 역전파는 기울기를 z로 그대로 복사.
    z_q = z + sg(e_k - z). 반환: (z_q_st, k, e_k)."""
    k = nearest_code(z.detach(), e.detach())
    e_k = e[k]
    z_q_st = z + (e_k - z).detach()
    return z_q_st, k, e_k


# ---------------------------------------------------------------------------
# 식 (3): 세 항
# ---------------------------------------------------------------------------
class VectorQuantizer(nn.Module):
    """양자화 층. 식 (3)의 둘째·셋째 항을 따로 돌려준다.

    reduction="paper": 항마다 ||.||^2 를 차원 D에 대해 합하고 N개 잠재에 대해 평균 (3.2절의 "average over N terms").
    reduction="mean" : 공식 구현(Sonnet)처럼 N*D 원소 전체의 평균. paper 값의 1/D배.
    swap_beta=True   : 코드북 항에 beta, commitment 항에 1을 곱한다(taming-transformers의 알려진 뒤바뀜을 재현하는 용도).
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, beta: float = 0.25,
                 reduction: str = "paper", swap_beta: bool = False, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.embedding = nn.Parameter(torch.randn(num_embeddings, embedding_dim, generator=g, dtype=DTYPE))
        self.K, self.D, self.beta = num_embeddings, embedding_dim, beta
        assert reduction in ("paper", "mean")
        self.reduction, self.swap_beta = reduction, swap_beta

    def _red(self, sq: torch.Tensor) -> torch.Tensor:
        # sq: (N, D) 원소별 제곱 오차
        return sq.sum(1).mean() if self.reduction == "paper" else sq.mean()

    def forward(self, z_e: torch.Tensor):
        """z_e: (..., D). 마지막 차원이 D이고 나머지는 모두 N개의 독립 잠재로 본다."""
        shape = z_e.shape
        z = z_e.reshape(-1, self.D)
        z_q_st, k, e_k = quantize_ste(z, self.embedding)
        codebook_loss = self._red((z.detach() - e_k) ** 2)      # ||sg[z_e] - e||^2 : e 만 움직임
        commit_loss = self._red((z - e_k.detach()) ** 2)         # ||z_e - sg[e]||^2 : 인코더만 움직임
        if self.swap_beta:
            vq_loss = self.beta * codebook_loss + commit_loss
        else:
            vq_loss = codebook_loss + self.beta * commit_loss
        counts = torch.bincount(k, minlength=self.K).to(DTYPE)
        return {
            "z_q": z_q_st.reshape(shape),
            "indices": k.reshape(shape[:-1]),
            "codebook_loss": codebook_loss,
            "commit_loss": commit_loss,
            "vq_loss": vq_loss,
            "perplexity": perplexity(counts),
        }


def perplexity(counts: torch.Tensor) -> torch.Tensor:
    """exp(H(평균 사용 확률)). 모든 코드를 고르게 쓰면 K, 하나만 쓰면 1."""
    p = counts / counts.sum()
    return torch.exp(-(p * torch.log(p + 1e-10)).sum())


# ---------------------------------------------------------------------------
# 4.1절 구조를 줄인 모델
# ---------------------------------------------------------------------------
class TinyVQVAE(nn.Module):
    """3x16x16 입력 -> 4x4 격자의 D차원 잠재 -> 코드북 K개 -> 디코더. 4.1절의 CIFAR 구조(strided conv 두 개)를 줄였다.
    인코더: Conv(4x4, s2) x2 + 1x1. 디코더: ConvT(4x4, s2) x2. 재구성 손실은 고정 분산 가우스(MSE)."""

    def __init__(self, hidden: int = 16, D: int = 8, K: int = 16, beta: float = 0.25, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.enc = nn.Sequential(
            nn.Conv2d(3, hidden, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(hidden, D, 1))
        self.vq = VectorQuantizer(K, D, beta, seed=seed + 1)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(D, hidden, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(hidden, 3, 4, 2, 1))
        self.to(DTYPE)

    def forward(self, x: torch.Tensor):
        z_e = self.enc(x)                                   # (B, D, h, w)
        out = self.vq(z_e.permute(0, 2, 3, 1))              # 마지막 차원을 D로
        z_q = out["z_q"].permute(0, 3, 1, 2)
        x_hat = self.dec(z_q)
        recon = F.mse_loss(x_hat, x, reduction="mean")
        return {"x_hat": x_hat, "z_e": z_e, "recon": recon,
                "loss": recon + out["vq_loss"], **{k: v for k, v in out.items() if k != "z_q"}, "z_q": z_q}


# ---------------------------------------------------------------------------
# 부록 A.1: EMA 코드북 갱신
# ---------------------------------------------------------------------------
@dataclass
class EMAState:
    N: torch.Tensor   # (K,)   식 (6)의 N_i
    m: torch.Tensor   # (K, D) 식 (7)의 m_i
    e: torch.Tensor   # (K, D) 식 (8)의 e_i


def ema_init_paper(K: int, D: int, e0: torch.Tensor | None = None) -> EMAState:
    """식 (6)-(8)에는 초기값이 적혀 있지 않다. 여기서는 N=0, m=0 (편향 없는 선택)으로 둔다."""
    e = torch.zeros(K, D, dtype=DTYPE) if e0 is None else e0.clone()
    return EMAState(torch.zeros(K, dtype=DTYPE), torch.zeros(K, D, dtype=DTYPE), e)


def ema_init_sonnet(e0: torch.Tensor) -> EMAState:
    """공식 구현 v1 브랜치(VectorQuantizerEMA): ema_cluster_size = 0, ema_w = 초기 임베딩."""
    return EMAState(torch.zeros(e0.shape[0], dtype=DTYPE), e0.clone(), e0.clone())


def _assign(z: torch.Tensor, e: torch.Tensor):
    k = nearest_code(z, e)
    onehot = F.one_hot(k, e.shape[0]).to(DTYPE)             # (N, K)
    return k, onehot.sum(0), onehot.t() @ z                 # n_i, sum_j z_ij


def ema_update_paper(s: EMAState, z: torch.Tensor, gamma: float) -> EMAState:
    """식 (6)-(8) 그대로. 한 번도 배정되지 않은 코드는 N, m이 같은 비율로 줄어 e = m/N 이 변하지 않는다(N>0일 때)."""
    _, n, dsum = _assign(z, s.e)
    N = s.N * gamma + n * (1 - gamma)
    m = s.m * gamma + dsum * (1 - gamma)
    e = torch.where(N[:, None] > 0, m / N.clamp_min(1e-300)[:, None], s.e)   # N=0이면 정의되지 않으므로 이전 값 유지
    return EMAState(N, m, e)


def ema_update_sonnet(s: EMAState, z: torch.Tensor, gamma: float, eps: float = 1e-5) -> EMAState:
    """공식 구현 v1 브랜치(Sonnet VectorQuantizerEMA)의 갱신 순서: 이동 평균 갱신 -> Laplace 평활 -> e = ema_w / 평활된 N."""
    _, n, dsum = _assign(z, s.e)
    N = s.N * gamma + n * (1 - gamma)
    m = s.m * gamma + dsum * (1 - gamma)
    tot = N.sum()
    N_s = (N + eps) / (tot + s.N.shape[0] * eps) * tot
    return EMAState(N, m, m / N_s[:, None])


@dataclass
class EMAStateV2:
    hN: torch.Tensor   # (K,)   N의 숨은 이동 평균 (0에서 시작)
    hm: torch.Tensor   # (K, D) m의 숨은 이동 평균 (0에서 시작)
    t: int
    e: torch.Tensor    # (K, D)


def ema_init_sonnet_v2(e0: torch.Tensor) -> EMAStateV2:
    """공식 구현 v2 브랜치: snt.ExponentialMovingAverage는 숨은 값을 0으로 시작하고 1-g^t로 나눠 편향을 없앤다.
    초기 임베딩은 EMA에 들어가지 않고 e0는 처음 배정에만 쓰인다."""
    return EMAStateV2(torch.zeros(e0.shape[0], dtype=DTYPE), torch.zeros_like(e0), 0, e0.clone())


def ema_update_sonnet_v2(s: EMAStateV2, z: torch.Tensor, gamma: float, eps: float = 1e-5) -> EMAStateV2:
    _, n, dsum = _assign(z, s.e)
    hN = gamma * s.hN + (1 - gamma) * n
    hm = gamma * s.hm + (1 - gamma) * dsum
    t = s.t + 1
    N, m = hN / (1 - gamma ** t), hm / (1 - gamma ** t)                 # 편향 제거
    tot = N.sum()
    N_s = (N + eps) / (tot + s.hN.shape[0] * eps) * tot
    return EMAStateV2(hN, hm, t, m / N_s[:, None])


# ---------------------------------------------------------------------------
# 확률 모형 쪽 산술
# ---------------------------------------------------------------------------
def elbo_kl_deterministic(K: int, n_latents: int = 1) -> float:
    """결정적(one-hot) 사후 q와 균일 사전 p의 KL을 정의대로 합해서 구한다. 잠재 하나당 log K, N개면 N log K (nat)."""
    q = torch.zeros(K, dtype=DTYPE)
    q[0] = 1.0
    p = torch.full((K,), 1.0 / K, dtype=DTYPE)
    mask = q > 0
    kl_one = float((q[mask] * torch.log(q[mask] / p[mask])).sum())
    return n_latents * kl_one


def rate_bits(K: int, n_latents: int) -> float:
    """균일 사전 아래 잠재 격자의 비트 수 = N log2 K."""
    return n_latents * math.log2(K)


def compression_ratio(h: int, w: int, c: int, bits_per_value: int, lat_h: int, lat_w: int, lat_c: int, K: int) -> float:
    """원본 비트 수 / 잠재 비트 수 (4.2절의 128*128*3*8 / (32*32*9) 꼴)."""
    return h * w * c * bits_per_value / rate_bits(K, lat_h * lat_w * lat_c)


def conv_out_len(n: int, k: int, s: int, p: int) -> int:
    return (n + 2 * p - k) // s + 1
