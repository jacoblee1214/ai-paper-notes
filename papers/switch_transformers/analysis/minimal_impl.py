"""Switch Transformers (Fedus, Zoph, Shazeer; arXiv:2101.03961) 최소 구현. 학습은 하지 않는다.

들어 있는 것
  - 라우터: 로짓 -> softmax(float32) -> top-1 (식 1, 2), 선택적 정밀도 세 가지 방식(mode), 입력 jitter
  - 용량: expert_capacity (식 3), 토큰 우선순위(도착 순서 cumsum)와 버림(overflow)
  - 보조 부하 균형 손실 load_balance_loss (식 4-6)와 로짓 기울기의 닫힌 식
  - SwitchFFN: 라우터 + N개 전문가(ReLU FFN). 버려진 토큰은 층 출력 0 (잔차로 그대로 통과)
  - dispatch/combine 텐서 표현(그림 15의 방식)과 토큰별 반복문 표현이 같은 값을 내는지 확인하는 용도
  - 닫힌 식 산술: 파라미터 수, 순전파 FLOPs, 용량 계수에 따른 기대 버림 비율(정확한 이항 합)

모든 라우팅 함수는 [G, T, N] 모양(G: 라우팅 그룹 수, T: 그룹당 토큰 수, N: 전문가 수)을 받는다.
용량과 손실은 그룹 안에서 계산한다(공식 구현과 같음). 다른 MoE 변형(top-k, 공유 전문가)이 재사용하기 쉽게
load_balance_loss와 route_top1은 모양만 맞으면 라우터 종류와 무관하게 동작한다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------
# 1. 용량
# --------------------------------------------------------------------------------------


def expert_capacity(tokens_per_group: int, n_experts: int, capacity_factor: float, rounding: str = "round",
                    min_capacity: int = 0) -> int:
    """식 (3): (그룹당 토큰 수 / 전문가 수) x 용량 계수. 식은 정수화 방식을 적지 않는다.
    Mesh TensorFlow 구현(논문이 쓴 코드)은 int()로 내림(floor)하고 최소 용량 4를 두며,
    이후 flaxformer 구현은 Python round(가장 가까운 정수, 0.5는 짝수쪽)를 쓴다."""
    x = capacity_factor * tokens_per_group / n_experts
    if rounding == "round":
        return max(int(round(x)), min_capacity)
    if rounding == "ceil":
        return max(int(math.ceil(x)), min_capacity)
    if rounding == "floor":
        return max(int(math.floor(x)), min_capacity)
    raise ValueError(rounding)


# --------------------------------------------------------------------------------------
# 2. 라우터 (선택적 정밀도)
# --------------------------------------------------------------------------------------

PRECISION_MODES = ("fp32", "bf16_matmul_fp32_softmax", "bf16_all")


def router_logits_probs(x: torch.Tensor, w: torch.Tensor, mode: str = "fp32", jitter_eps: float = 0.0,
                        generator: torch.Generator | None = None):
    """x: [G, T, d] (층의 입력 정밀도, 보통 bf16), w: [d, N].

    mode
      fp32                      본문 2.4절과 공식 flaxformer: 라우터 입력을 float32로 올린 뒤 행렬곱과 softmax 모두 float32.
      bf16_matmul_fp32_softmax  부록 F 그림 15 의사코드: 행렬곱은 bf16, 로짓만 float32로 올려 softmax.
      bf16_all                  선택적 정밀도를 쓰지 않음: 행렬곱과 softmax 모두 bf16.
    jitter_eps > 0 이면 공식 구현처럼 입력에 U(1-eps, 1+eps)를 곱한다(본문 부록 C의 곱셈 jitter).
    """
    if mode not in PRECISION_MODES:
        raise ValueError(mode)
    if mode == "fp32":
        xin, win = x.float(), w.float()
    else:
        xin, win = x.bfloat16(), w.bfloat16()
    if jitter_eps > 0:
        u = torch.rand(xin.shape, generator=generator, dtype=torch.float32) * (2 * jitter_eps) + (1 - jitter_eps)
        xin = xin * u.to(xin.dtype)
    logits = xin @ win
    if mode == "bf16_all":
        probs = torch.softmax(logits, dim=-1)  # bf16 softmax
    else:
        logits = logits.float()
        probs = torch.softmax(logits, dim=-1)
    return logits, probs


# --------------------------------------------------------------------------------------
# 3. top-1 라우팅과 용량 버림
# --------------------------------------------------------------------------------------


def route_top1(probs: torch.Tensor, capacity: int, one_based_bug: bool = False):
    """probs: [G, T, N]. 각 그룹에서 토큰을 도착(인덱스) 순서대로 자기 전문가에 채운다.

    반환 dict
      index [G,T]     argmax 전문가 (동률이면 낮은 인덱스: torch.argmax의 규칙)
      gate [G,T]      argmax 확률 p_i(x) (버려진 토큰은 0)
      position [G,T]  전문가 안의 0 기반 순번
      keep [G,T]      position < capacity
      mask [G,T,N]    버림 전 one-hot (손실의 f에 쓰임)
    one_based_bug=True 는 부록 F 그림 15 의사코드를 글자 그대로 옮긴 판이다: 순번이 1 기반(cumsum 그대로)이고
    less(position, capacity)라서 전문가마다 capacity-1개만 남긴다.
    """
    G, T, N = probs.shape
    index = probs.argmax(dim=-1)
    mask = F.one_hot(index, N).to(probs.dtype)
    cum = torch.cumsum(mask, dim=1)
    pos_1 = (cum * mask).sum(-1)  # 1 기반
    if one_based_bug:
        position = pos_1
        keep = position < capacity
    else:
        position = pos_1 - 1
        keep = position < capacity
    gate = probs.gather(-1, index.unsqueeze(-1)).squeeze(-1) * keep.to(probs.dtype)
    return {"index": index, "gate": gate, "position": position.long(), "keep": keep, "mask": mask}


def dispatch_combine_tensors(r: dict, n_experts: int, capacity: int):
    """그림 15의 dispatch(bool), combine(float) 텐서. 모양 [G, T, N, C]."""
    G, T = r["index"].shape
    dispatch = torch.zeros(G, T, n_experts, capacity, dtype=torch.bool)
    combine = torch.zeros(G, T, n_experts, capacity, dtype=r["gate"].dtype)
    g_idx, t_idx = torch.nonzero(r["keep"], as_tuple=True)
    e = r["index"][g_idx, t_idx]
    c = r["position"][g_idx, t_idx]
    dispatch[g_idx, t_idx, e, c] = True
    combine[g_idx, t_idx, e, c] = r["gate"][g_idx, t_idx]
    return dispatch, combine


# --------------------------------------------------------------------------------------
# 4. 보조 부하 균형 손실 (식 4-6)
# --------------------------------------------------------------------------------------


def load_balance_loss(probs: torch.Tensor, expert_mask: torch.Tensor, alpha: float = 1.0):
    """alpha * N * sum_i f_i P_i. probs, expert_mask: [G, T, N]. 그룹마다 계산해 평균(공식 구현과 같음).
    f_i = mask 평균(미분 안 됨), P_i = probs 평균. mask가 top-k이면 f의 합이 k가 되어 균등 최솟값이 k다
    (top-k 변형에서 재사용할 때 정규화를 따로 정해야 한다)."""
    N = probs.shape[-1]
    f = expert_mask.to(probs.dtype).mean(dim=1)
    P = probs.mean(dim=1)
    return alpha * N * (f * P).sum(-1).mean()


def load_balance_grad_logits(probs: torch.Tensor, expert_mask: torch.Tensor, alpha: float = 1.0):
    """손실의 로짓 기울기 닫힌 식 (G=1 기준을 그룹 평균으로 확장):
    dL/dz[t,k] = (alpha N / (T G)) p[t,k] (f_k - sum_i f_i p[t,i]).
    f_k가 토큰 가중 평균 sum_i f_i p_ti 보다 크면(과부하 전문가) 그 전문가의 로짓을 낮춘다."""
    G, T, N = probs.shape
    f = expert_mask.to(probs.dtype).mean(dim=1)  # [G, N]
    bar = (f.unsqueeze(1) * probs).sum(-1, keepdim=True)  # [G, T, 1]
    return alpha * N / (T * G) * probs * (f.unsqueeze(1) - bar)


# --------------------------------------------------------------------------------------
# 5. Switch FFN 층
# --------------------------------------------------------------------------------------


class SwitchFFN(torch.nn.Module):
    """라우터 + N개 전문가(ReLU FFN). 층 출력 y = gate * E_i(x) (버려진 토큰은 0). 잔차는 밖에서 x + y."""

    def __init__(self, d_model: int, d_ff: int, n_experts: int, capacity_factor: float = 1.25, alpha: float = 0.01,
                 router_mode: str = "fp32", jitter_eps: float = 0.0, init_scale: float = 1.0, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)

        def tn(shape, fan_in):  # 본문 2.4절: 절단 정규 분포(2 sigma에서 자름), sigma = sqrt(s / fan_in)
            sigma = math.sqrt(init_scale / fan_in)
            t = torch.empty(shape)
            torch.nn.init.trunc_normal_(t, mean=0.0, std=sigma, a=-2 * sigma, b=2 * sigma, generator=g)
            return torch.nn.Parameter(t)

        self.router_w = tn((d_model, n_experts), d_model)
        self.w_in = tn((n_experts, d_model, d_ff), d_model)
        self.w_out = tn((n_experts, d_ff, d_model), d_ff)
        self.n_experts, self.capacity_factor, self.alpha = n_experts, capacity_factor, alpha
        self.router_mode, self.jitter_eps = router_mode, jitter_eps

    def expert(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x @ self.w_in[i]) @ self.w_out[i]

    def route(self, x: torch.Tensor, generator=None, one_based_bug: bool = False):
        G, T, _ = x.shape
        C = expert_capacity(T, self.n_experts, self.capacity_factor)
        logits, probs = router_logits_probs(x, self.router_w, self.router_mode, self.jitter_eps, generator)
        r = route_top1(probs, C, one_based_bug)
        r.update(logits=logits, probs=probs, capacity=C)
        return r

    def forward(self, x: torch.Tensor, generator=None, one_based_bug: bool = False):
        x = x.float()
        r = self.route(x, generator, one_based_bug)
        y = torch.zeros_like(x)
        for i in range(self.n_experts):
            sel = (r["index"] == i) & r["keep"]
            if sel.any():
                y[sel] = r["gate"][sel].unsqueeze(-1) * self.expert(i, x[sel])
        aux = load_balance_loss(r["probs"], r["mask"], self.alpha)
        info = {"aux_loss": aux, "dropped_frac": 1.0 - r["keep"].float().mean().item(), **r}
        return y, info

    def forward_einsum(self, x: torch.Tensor, generator=None):
        """dispatch/combine 텐서 표현(그림 15-16 방식). forward와 같은 값을 내야 한다."""
        x = x.float()
        r = self.route(x, generator)
        dispatch, combine = dispatch_combine_tensors(r, self.n_experts, r["capacity"])
        expert_in = torch.einsum("gtec,gtd->gecd", dispatch.to(x.dtype), x)  # [G, N, C, d]
        h = torch.relu(torch.einsum("gecd,edf->gecf", expert_in, self.w_in))
        expert_out = torch.einsum("gecf,efd->gecd", h, self.w_out)
        return torch.einsum("gtec,gecd->gtd", combine.to(x.dtype), expert_out), r


# --------------------------------------------------------------------------------------
# 6. 닫힌 식: 기대 버림 비율
# --------------------------------------------------------------------------------------


def expected_drop_fraction(T: int, q, capacity: int) -> float:
    """토큰 T개가 서로 독립으로 확률 q_i의 전문가에 배정될 때 버려지는 토큰 비율의 기댓값(정확한 이항 합).
    전문가 i의 도착 수 n_i ~ Binomial(T, q_i)이고 버림은 max(0, n_i - C)이므로 선형성으로
    E[dropped]/T = sum_i E[(n_i - C)+] / T. 표본 추출 없음."""
    from scipy.stats import binom

    total = 0.0
    ks = range(capacity + 1, T + 1)
    for qi in q:
        pmf = binom.pmf(list(ks), T, qi)
        total += float(sum((k - capacity) * p for k, p in zip(ks, pmf)))
    return total / T


def min_balance_loss_two_level(N: int):
    """라우팅이 argmax와 모순되지 않는 모든 (f, P) 중 N sum f P의 하한(두 수준 f 가족에서 격자 탐색).
    토큰이 전문가 j로 갈 때 p_j가 최댓값이어야 한다는 제약만 지키면서 sum_i f_i p_i를 가장 작게 만드는 p를 쓴다.
    반환: (최소 손실, 무거운 전문가 수 k, 무거운 전문가의 f)."""
    best = (float("inf"), None, None)
    for k in range(1, N):
        for h in [x / 2000 for x in range(1, 2000)]:
            if k * h >= 1:
                break
            l = (1 - k * h) / (N - k)
            if l > h:
                continue
            c_heavy = (h + (N - k) * l) / (N - k + 1)  # p를 무거운 j 자신과 가벼운 전문가들에 균등하게 나눔
            loss = N * (k * h * c_heavy + (N - k) * l * l)
            if loss < best[0]:
                best = (loss, k, h)
    return best


# --------------------------------------------------------------------------------------
# 7. 닫힌 식: 파라미터 수와 FLOPs
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Spec:
    d_model: int
    d_ff: int
    n_heads: int
    d_kv: int
    layers: int  # 인코더와 디코더 각각의 층 수
    glu: bool = True  # FFN_GEGLU (FFN 행렬 3개). False면 2개
    vocab: int = 32128
    experts: int = 1
    freq: float = 0.0  # 전문가 층이 되는 FFN의 비율. 1/2이면 한 층 걸러
    untied_emb: bool = False

    @property
    def d_attn(self) -> int:
        return self.n_heads * self.d_kv

    @property
    def ffn(self) -> int:
        return (3 if self.glu else 2) * self.d_model * self.d_ff


def n_switch_layers(s: Spec) -> int:
    return round(s.freq * 2 * s.layers) if s.experts > 1 else 0


def total_params(s: Spec) -> int:
    """층 정규화, 상대 위치 편향(학습 파라미터의 0.1% 미만)은 세지 않는다."""
    attn = s.layers * 4 * s.d_model * s.d_attn + s.layers * 8 * s.d_model * s.d_attn  # 인코더 자기 + 디코더 자기·교차
    nsw = n_switch_layers(s)
    ffn = 2 * s.layers * s.ffn + nsw * (s.experts - 1) * s.ffn + nsw * s.d_model * s.experts  # 마지막 항: 라우터
    emb = s.vocab * s.d_model * (2 if s.untied_emb else 1)
    return attn + ffn + emb


def forward_flops_per_seq(s: Spec, n_enc: int = 512, n_dec: int = 114, include_logits: bool = True,
                          include_router: bool = True) -> float:
    """곱셈-덧셈 1회 = 2 FLOPs. 토큰당 활성 FFN은 전문가 1개. n_enc, n_dec는 T5 사전학습의 입력·목표 길이.
    attention 점수(QK, AV)는 4 n_q n_k d_attn 으로 세고 디코더의 인과 마스크 절반 감소는 반영하지 않는다."""
    da, d = s.d_attn, s.d_model
    enc = n_enc * s.layers * (2 * 4 * d * da + 2 * s.ffn) + s.layers * n_enc * n_enc * 4 * da
    dec = n_dec * s.layers * (2 * 8 * d * da + 2 * s.ffn) + s.layers * (n_dec * n_dec + n_dec * n_enc) * 4 * da
    if include_logits:
        dec += n_dec * 2 * s.vocab * d
    if include_router and s.experts > 1:
        nsw_enc = round(s.freq * s.layers)
        enc += n_enc * nsw_enc * 2 * d * s.experts
        dec += n_dec * nsw_enc * 2 * d * s.experts
    return enc + dec


T5_BASE = Spec(768, 2048, 12, 64, 12)
T5_LARGE = Spec(1024, 2816, 16, 64, 24)
T5_XXL = Spec(4096, 10240, 64, 64, 24)
SWITCH_BASE = Spec(768, 2048, 12, 64, 12, experts=128, freq=0.5)
SWITCH_LARGE = Spec(1024, 2816, 16, 64, 24, experts=128, freq=0.5)
SWITCH_XXL_64E = Spec(4096, 10240, 64, 64, 24, experts=64, freq=0.5)  # 표 9에 적힌 전문가 수
SWITCH_XXL_128E = Spec(4096, 10240, 64, 64, 24, experts=128, freq=0.5)  # 395B가 나오는 전문가 수
SWITCH_C = Spec(2080, 6144, 32, 64, 15, glu=False, experts=2048, freq=1.0)
