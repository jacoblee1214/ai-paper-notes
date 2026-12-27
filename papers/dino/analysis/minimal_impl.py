"""DINO(arXiv:2104.14294)의 목적 함수 구성 요소를 PyTorch로 짠 최소 구현. 학습하지 않는다.

여기 있는 것은 논문 식과 Algorithm 1을 한 스텝 산술로 확인하기 위한 토이다.
  - 학생·교사 소프트맥스(식 1), 센터링과 샤프닝(식 4, 교사 온도), 교차 엔트로피 분해(식 5)
  - 멀티 크롭 손실(식 3)의 반복문 구현과, 공식 코드와 같은 의미의 청크 구현
  - 센터 EMA(식 4), 교사 EMA와 코사인 모멘텀 스케줄
  - 작은 투영 머리(MLP + L2 정규화 + 가중치 정규화 마지막 층)와 멀티 크롭 래퍼
옵티마이저, 가중치 갱신, 데이터셋, 사전학습 가중치는 쓰지 않는다. float64, CPU.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DTYPE = torch.float64


# ---------------------------------------------------------------- 분포와 엔트로피
def entropy(p, dim=-1):
    """h(p) = -sum p log p (0 log 0 = 0)."""
    return -(torch.where(p > 0, p * torch.log(p.clamp_min(1e-300)), torch.zeros_like(p))).sum(dim)


def kl(p, q, dim=-1):
    """D_KL(p || q)."""
    return (torch.where(p > 0, p * (torch.log(p.clamp_min(1e-300)) - torch.log(q.clamp_min(1e-300))),
                        torch.zeros_like(p))).sum(dim)


def student_probs(s_logits, tau_s):
    """식 (1): P_s = softmax(g / tau_s)."""
    return F.softmax(s_logits / tau_s, dim=-1)


def teacher_probs(t_logits, center, tau_t):
    """센터링 + 샤프닝: softmax((g - c) / tau_t). 논문 Algorithm 1의 `softmax((t - C) / tpt)`."""
    return F.softmax((t_logits - center) / tau_t, dim=-1)


def cross_entropy(p_t, log_p_s):
    """H(P_t, P_s) = - sum P_t log P_s (식 2의 H(a, b) = -a log b)."""
    return -(p_t * log_p_s).sum(-1)


# ---------------------------------------------------------------- 센터와 교사 EMA
def update_center(center, teacher_logits, m):
    """식 (4): c <- m c + (1 - m) mean_i g_t(x_i). teacher_logits은 (전역 크롭 수 * B, K)."""
    return m * center + (1 - m) * teacher_logits.mean(dim=0, keepdim=True)


def ema_update(teacher_params, student_params, lam):
    """theta_t <- lam theta_t + (1 - lam) theta_s (제자리 갱신, 기울기 없음)."""
    with torch.no_grad():
        for pt, ps in zip(teacher_params, student_params):
            pt.mul_(lam).add_((1 - lam) * ps.detach())


def cosine_schedule(base, final, total_iters, warmup_iters=0, start_warmup=0.0):
    """공식 코드 utils.cosine_scheduler와 같은 모양(반복 단위)."""
    warm = torch.linspace(start_warmup, base, warmup_iters, dtype=DTYPE) if warmup_iters > 0 else torch.empty(0, dtype=DTYPE)
    n = total_iters - warmup_iters
    it = torch.arange(n, dtype=DTYPE)
    sched = final + 0.5 * (base - final) * (1 + torch.cos(math.pi * it / n))
    out = torch.cat([warm, sched])
    assert len(out) == total_iters
    return out


def ema_weights(lams):
    """EMA를 T번 한 뒤 교사 = w0 * theta_0 + sum_i w_i theta_i (theta_i는 i번째 갱신 시점의 학생).

    lams[i]는 i번째 갱신의 모멘텀 (i = 0..T-1). 갱신 i는 theta_t <- lams[i] theta_t + (1-lams[i]) theta_s_i.
    반환: (w0, w) with w0 = prod lams, w_i = (1 - lams[i]) * prod_{j>i} lams[j]. 합은 1.
    """
    lams = torch.as_tensor(lams, dtype=DTYPE)
    # 접미 곱: suffix[i] = prod_{j>i} lams[j]
    rev_cum = torch.flip(torch.cumprod(torch.flip(lams, [0]), 0), [0])  # prod_{j>=i}
    suffix = torch.cat([rev_cum[1:], torch.ones(1, dtype=DTYPE)])
    w = (1 - lams) * suffix
    w0 = rev_cum[0]
    return w0, w


# ---------------------------------------------------------------- 멀티 크롭 손실
def dino_loss_literal(t_probs_global, s_log_probs_all):
    """식 (3)을 그대로: sum_{x in {g1,g2}} sum_{x' in V, x' != x} H(P_t(x), P_s(x')).

    t_probs_global: 길이 2 리스트, 각 (B, K). s_log_probs_all: 길이 2+V 리스트, 각 (B, K)이고
    앞 두 개가 전역 크롭. 반환: (합, 항 수). 샘플 평균(배치 평균)은 각 항 안에서 한다.
    """
    total = 0.0
    n = 0
    for iq, q in enumerate(t_probs_global):
        for v, ls in enumerate(s_log_probs_all):
            if v == iq:
                continue
            total = total + cross_entropy(q, ls).mean()
            n += 1
    return total, n


def dino_loss(student_out, teacher_out, center, tau_s, tau_t, ncrops):
    """공식 코드 DINOLoss.forward와 같은 의미. 항 수로 나눈 평균을 돌려준다.

    student_out: (ncrops * B, K), 크롭 순서대로 쌓음(앞 2개가 전역). teacher_out: (2 * B, K).
    """
    s = (student_out / tau_s).chunk(ncrops)
    t = F.softmax((teacher_out - center) / tau_t, dim=-1).detach().chunk(2)
    total, n = 0.0, 0
    for iq, q in enumerate(t):
        for v in range(len(s)):
            if v == iq:
                continue
            total = total + torch.sum(-q * F.log_softmax(s[v], dim=-1), dim=-1).mean()
            n += 1
    return total / n


def n_loss_terms(n_local):
    """전역 2 + 지역 V개: 교사 2개 x 학생 (2+V)개에서 같은 뷰 2쌍을 뺀 2V + 2."""
    return 2 * (2 + n_local) - 2


# ---------------------------------------------------------------- 투영 머리와 멀티 크롭 래퍼
class TinyDINOHead(nn.Module):
    """DINOHead의 축소판: MLP(nlayers) -> L2 정규화 -> 가중치 정규화 선형(g = 1 고정, 편향 없음).

    가중치 정규화 선형의 출력은 w_k / ||w_k|| 와 입력(단위벡터)의 내적이므로 [-1, 1] 안의 코사인이다.
    """

    def __init__(self, in_dim, out_dim, nlayers=3, hidden_dim=32, bottleneck_dim=8, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        layers, d = [], in_dim
        for _ in range(nlayers - 1):
            layers += [nn.Linear(d, hidden_dim), nn.GELU()]
            d = hidden_dim
        layers.append(nn.Linear(d, bottleneck_dim))
        self.mlp = nn.Sequential(*layers)
        self.v = nn.Parameter(torch.randn(out_dim, bottleneck_dim, generator=gen, dtype=DTYPE))
        self.double()
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                with torch.no_grad():
                    m.weight.copy_(torch.randn(m.weight.shape, generator=gen, dtype=DTYPE) * 0.5)
                    m.bias.zero_()

    def forward(self, x):
        z = F.normalize(self.mlp(x), dim=-1, p=2)
        w = F.normalize(self.v, dim=-1, p=2)  # 가중치 정규화, g = 1
        return z @ w.t()


def head_param_count(in_dim, out_dim, nlayers=3, hidden_dim=2048, bottleneck_dim=256, weight_g=False):
    """투영 머리의 학습 가능 매개변수 수(편향 포함, BN 없음). weight_g면 K개의 g를 더한다."""
    n, d = 0, in_dim
    for _ in range(nlayers - 1):
        n += d * hidden_dim + hidden_dim
        d = hidden_dim
    n += d * bottleneck_dim + bottleneck_dim
    n += bottleneck_dim * out_dim
    if weight_g:
        n += out_dim
    return n


class TinyBackbone(nn.Module):
    """패치 임베딩 + 평균 풀링. 입력 (B, n_tokens, patch_dim) -> (B, dim). 크롭마다 토큰 수가 다르다."""

    def __init__(self, patch_dim=6, dim=16, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed + 100)
        self.proj = nn.Linear(patch_dim, dim)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn(self.proj.weight.shape, generator=gen, dtype=DTYPE))
            self.proj.bias.zero_()
        self.double()

    def forward(self, x):
        return self.proj(x).mean(dim=1)


class TinyMultiCropWrapper(nn.Module):
    """공식 MultiCropWrapper와 같은 의미: 같은 해상도(토큰 수)의 연속한 크롭을 묶어 한 번에 통과시키고 합친다."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head
        self.forward_calls = 0

    def forward(self, crops):
        if not isinstance(crops, list):
            crops = [crops]
        sizes = torch.tensor([c.shape[1] for c in crops])
        counts = torch.unique_consecutive(sizes, return_counts=True)[1]
        idx = torch.cumsum(counts, 0)
        start, outs = 0, []
        for end in idx.tolist():
            outs.append(self.backbone(torch.cat(crops[start:end])))
            self.forward_calls += 1
            start = end
        return self.head(torch.cat(outs))


# ---------------------------------------------------------------- 계산량 산술
def vit_macs(n_tokens, dim=384, depth=12):
    """ViT 블록의 곱셈-덧셈 수: 블록당 12 N d^2 (qkv 3, 사영 1, MLP 8) + 2 N^2 d (어텐션)."""
    return depth * (12 * n_tokens * dim ** 2 + 2 * n_tokens ** 2 * dim)


def crop_tokens(res, patch=16):
    return (res // patch) ** 2 + 1


def multicrop_cost(n_local, local_res=96, global_res=224, patch=16, dim=384, depth=12):
    """한 이미지당 (학생 앞먹임 MACs, 교사 앞먹임 MACs, 총 학습 비용 3*학생 + 교사).

    학생은 역전파까지 해서 앞먹임의 약 3배, 교사는 앞먹임 1배라는 어림이다.
    """
    g = vit_macs(crop_tokens(global_res, patch), dim, depth)
    l = vit_macs(crop_tokens(local_res, patch), dim, depth)
    student = 2 * g + n_local * l
    teacher = 2 * g
    return student, teacher, 3 * student + teacher
