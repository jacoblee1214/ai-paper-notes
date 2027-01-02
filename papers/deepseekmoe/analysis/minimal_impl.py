"""DeepSeekMoE (Dai et al.; arXiv:2401.06066, ACL 2024) 최소 구현. 학습은 하지 않는다.

들어 있는 것
  - 조합 수 산술: C(N, K)와 세분화 C(mN, mK), 공유 전문가를 떼고 남는 C(mN - Ks, mK - Ks) (3.1절, 3.2절)
  - 라우터: 라우팅 전문가에 대한 softmax -> top-K'. K'개 게이트는 다시 정규화하지 않는다(식 7, 10, 공개 HF 코드의 norm_topk_prob=False)
  - 균형 손실: 전문가 단위 식 (12)-(14)(f를 N'/(K'T)로 정규화, 균등에서 1)와 장치 단위 식 (15)-(17), 로짓 기울기의 닫힌 식
  - DeepSeekMoELayer: K_s개 공유 전문가(항상 켜짐, 게이트 1) + N'개 라우팅 전문가(게이트 s_i) (식 9). 공유 전문가를
    하나의 넓은 MLP로 합쳐 계산하는 공개 HF 코드의 방식도 같이 넣었다. m = 1이고 K_s = 0이면 표준 top-K MoE다.
  - 세분화 도구: 표준 FFN의 중간 차원을 m조각으로 나누는 split_ffn (조각의 합 = 원래 FFN)
  - 표준 top-1 참조: Switch 분석(Switch Transformers) minimal_impl의 route_top1과 load_balance_loss를 그대로 옮긴 사본
  - 닫힌 식 산술: 총·활성 파라미터 수, 학습 FLOPs(DeepSeek LLM 식), 토큰이 닿는 장치 수의 기댓값, 기대 버림 비율

모든 라우팅 함수는 [G, T, N'] 모양(G: 그룹·시퀀스 수, T: 그룹당 토큰 수, N': 라우팅 전문가 수)을 받는다.
표기: N' = mN - Ks(라우팅 전문가 수), K' = mK - Ks(토큰당 활성 라우팅 전문가 수). 논문 3.3절과 같다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------
# 1. 조합 수 (3.1절, 3.2절)
# --------------------------------------------------------------------------------------


def n_combinations(n_experts: int, k_active: int) -> int:
    """토큰 하나가 고를 수 있는 활성 전문가 조합의 수 C(n, k)."""
    return math.comb(n_experts, k_active)


def n_combinations_fine(N: int, K: int, m: int, Ks: int = 0) -> int:
    """세분화 m배와 공유 전문가 Ks개 아래에서 라우팅이 만들 수 있는 조합 수 C(mN - Ks, mK - Ks).
    Ks = 0이면 논문의 C(mN, mK)다. 공유 전문가를 떼면 조합 수가 mK/(mN)배로 준다(Ks = 1일 때)."""
    return math.comb(m * N - Ks, m * K - Ks)


# --------------------------------------------------------------------------------------
# 2. 라우터
# --------------------------------------------------------------------------------------


def router_scores(x: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    """식 (5), (8), (11): s_{i,t} = softmax_i(u_t^T e_i). x: [G, T, d], centroids: [N', d].
    softmax는 라우팅 전문가 N'개에 대해서만 한다(공개 HF 코드 MoEGate: softmax 축이 n_routed_experts). float32로 계산한다."""
    return torch.softmax(x.float() @ centroids.float().T, dim=-1)


def topk_route(scores: torch.Tensor, k: int, norm_topk: bool = False):
    """scores: [G, T, N']. 토큰마다 점수가 가장 큰 k개 전문가를 고른다. 동률이면 낮은 인덱스(안정 정렬).

    반환 dict
      index [G,T,k]   고른 전문가 (점수 내림차순)
      gate [G,T,k]    게이트 값 s_{i,t}. norm_topk=False(논문 식 7, 10과 HF 16B 설정)이면 다시 정규화하지 않아 합이 1보다 작다
      mask [G,T,N']   k-hot (균형 손실의 f에 쓰임)
    """
    order = torch.sort(scores, dim=-1, descending=True, stable=True).indices
    index = order[..., :k]
    gate = scores.gather(-1, index)
    if norm_topk and k > 1:
        gate = gate / (gate.sum(-1, keepdim=True) + 1e-20)
    mask = torch.zeros_like(scores).scatter_(-1, index, 1.0)
    return {"index": index, "gate": gate, "mask": mask}


# --- Switch 분석(Switch Transformers) minimal_impl의 표준 top-1 참조 사본 (m = 1, K_s = 0, K = 1의 기준) -----------


def switch_route_top1(probs: torch.Tensor, capacity: int):
    """Switch 분석 route_top1의 사본(0 기반 순번 판). probs: [G, T, N]. 용량을 넘는 토큰은 버린다."""
    G, T, N = probs.shape
    index = probs.argmax(dim=-1)
    mask = F.one_hot(index, N).to(probs.dtype)
    cum = torch.cumsum(mask, dim=1)
    position = (cum * mask).sum(-1) - 1
    keep = position < capacity
    gate = probs.gather(-1, index.unsqueeze(-1)).squeeze(-1) * keep.to(probs.dtype)
    return {"index": index, "gate": gate, "position": position.long(), "keep": keep, "mask": mask}


def switch_load_balance_loss(probs: torch.Tensor, expert_mask: torch.Tensor, alpha: float = 1.0):
    """Switch 분석 load_balance_loss의 사본: alpha * N * sum_i f_i P_i, f는 mask 평균. 그룹마다 계산해 평균."""
    N = probs.shape[-1]
    f = expert_mask.to(probs.dtype).mean(dim=1)
    P = probs.mean(dim=1)
    return alpha * N * (f * P).sum(-1).mean()


# --------------------------------------------------------------------------------------
# 3. 균형 손실 (3.3절)
# --------------------------------------------------------------------------------------


def expert_load(mask: torch.Tensor, k_active: int) -> torch.Tensor:
    """식 (13): f_i = N'/(K'T) * (전문가 i를 고른 토큰 수). mask: [G, T, N'] -> [G, N']. 합은 N', 균등이면 모두 1."""
    G, T, N = mask.shape
    return N / (k_active * T) * mask.sum(dim=1)


def expert_balance_loss(scores: torch.Tensor, mask: torch.Tensor, k_active: int, alpha: float = 1.0) -> torch.Tensor:
    """식 (12)-(14): alpha * sum_i f_i P_i. 그룹(시퀀스)마다 계산해 평균한다(공개 HF 코드의 seq_aux = True와 같은 정의).
    균등 배정(f = 1, P = 1/N')에서 정확히 alpha다. Switch 분석의 alpha * N * sum f P와 달리 k-hot이어도 정규화가 K'를 흡수한다."""
    f = expert_load(mask, k_active)
    P = scores.mean(dim=1)
    return alpha * (f * P).sum(-1).mean()


def expert_balance_grad_logits(scores: torch.Tensor, mask: torch.Tensor, k_active: int, alpha: float = 1.0):
    """expert_balance_loss의 로짓 기울기 닫힌 식 (f는 상수): dL/dz[g,t,k] = alpha/(T G) p[t,k] (f_k - sum_i f_i p[t,i]).
    softmax가 라우팅 전문가 N'개 위에서 정의된다는 가정. 과부하 전문가(f_k가 토큰의 확률 가중 평균 부하보다 큼)의 로짓을 낮춘다."""
    G, T, N = scores.shape
    f = expert_load(mask, k_active)
    bar = (f.unsqueeze(1) * scores).sum(-1, keepdim=True)
    return alpha / (T * G) * scores * (f.unsqueeze(1) - bar)


def device_balance_loss(scores: torch.Tensor, mask: torch.Tensor, k_active: int, n_devices: int, alpha: float = 1.0):
    """식 (15)-(17): 라우팅 전문가를 D개 그룹(연속한 인덱스)으로 나눠 장치 하나에 한 그룹씩 둘 때,
    f'_i = 그룹 안 f_j의 평균, P'_i = 그룹 안 P_j의 합, L = alpha * sum_i f'_i P'_i. 균등에서 정확히 alpha.
    D = N'이면 전문가 단위 손실과 같고, D = 1이면 f' = 1, P' = 1이라 상수 alpha다."""
    G, T, N = scores.shape
    if N % n_devices:
        raise ValueError("N' must be divisible by D")
    f = expert_load(mask, k_active)
    P = scores.mean(dim=1)
    fg = f.view(G, n_devices, N // n_devices).mean(-1)
    Pg = P.view(G, n_devices, N // n_devices).sum(-1)
    return alpha * (fg * Pg).sum(-1).mean()


def device_tokens(mask: torch.Tensor, n_devices: int) -> torch.Tensor:
    """장치마다 받는 (토큰, 전문가) 배정 수 [G, D]. 장치 단위 부하(계산량)의 실제 값."""
    G, T, N = mask.shape
    return mask.sum(dim=1).view(G, n_devices, N // n_devices).sum(-1)


# --------------------------------------------------------------------------------------
# 4. 전문가와 DeepSeekMoE 층
# --------------------------------------------------------------------------------------


def gated_ffn(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    """공개 HF 코드의 DeepseekMLP: down(silu(gate(x)) * up(x)). x: [..., d], w_gate, w_up: [d, e], w_down: [e, d]."""
    return (F.silu(x @ w_gate) * (x @ w_up)) @ w_down


def split_ffn(w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor, m: int):
    """3.1절의 세분화: 중간 차원 e를 m조각으로 나눈다. 게이트 FFN은 은닉 유닛마다 분리되므로
    sum_j gated_ffn(x, 조각 j) = gated_ffn(x, 원래)가 정확히 성립한다. 반환: 길이 m 리스트 (w_gate_j, w_up_j, w_down_j)."""
    e = w_gate.shape[1]
    if e % m:
        raise ValueError("intermediate size must be divisible by m")
    s = e // m
    return [(w_gate[:, j * s:(j + 1) * s], w_up[:, j * s:(j + 1) * s], w_down[j * s:(j + 1) * s]) for j in range(m)]


class DeepSeekMoELayer(torch.nn.Module):
    """식 (9)-(11): y = sum_{i<=Ks} FFN_i(u) + sum_{routed} g_i FFN_i(u). 잔차(+ u)는 밖에서 더한다.

    n_shared = 0이면 식 (6)-(8)(세분화만), n_shared = 0이고 세분화도 없으면(n_routed = N, top_k = K) 표준 MoE(식 3-5)다.
    버림(용량)은 없다. 논문도 토큰을 버리지 않고 학습했다(4.1.3절, 5.1.2절)."""

    def __init__(self, d_model: int, d_expert: int, n_routed: int, n_shared: int, top_k: int, norm_topk: bool = False,
                 seed: int = 0, init_std: float | None = None):
        super().__init__()
        g = torch.Generator().manual_seed(seed)

        def w(shape, fan_in):
            std = init_std if init_std is not None else 1.0 / math.sqrt(fan_in)
            return torch.nn.Parameter(torch.randn(shape, generator=g) * std)

        self.centroids = w((n_routed, d_model), d_model)
        self.r_gate, self.r_up = w((n_routed, d_model, d_expert), d_model), w((n_routed, d_model, d_expert), d_model)
        self.r_down = w((n_routed, d_expert, d_model), d_expert)
        self.s_gate, self.s_up = w((n_shared, d_model, d_expert), d_model), w((n_shared, d_model, d_expert), d_model)
        self.s_down = w((n_shared, d_expert, d_model), d_expert)
        self.n_routed, self.n_shared, self.top_k, self.norm_topk = n_routed, n_shared, top_k, norm_topk

    def routed_expert(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return gated_ffn(x, self.r_gate[i], self.r_up[i], self.r_down[i])

    def shared_expert(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return gated_ffn(x, self.s_gate[i], self.s_up[i], self.s_down[i])

    def route(self, x: torch.Tensor):
        s = router_scores(x, self.centroids)
        r = topk_route(s, self.top_k, self.norm_topk)
        r["scores"] = s
        return r

    def shared_out(self, x: torch.Tensor) -> torch.Tensor:
        """공유 전문가 출력의 합(게이트 없음). 라우터와 무관하다."""
        y = torch.zeros_like(x, dtype=torch.float32)
        for i in range(self.n_shared):
            y = y + self.shared_expert(i, x.float())
        return y

    def shared_out_fused(self, x: torch.Tensor) -> torch.Tensor:
        """공개 HF 코드의 방식: 공유 전문가 Ks개를 중간 차원 Ks*e인 MLP 하나로 합쳐 계산한다. shared_out과 같은 값이어야 한다."""
        Ks = self.n_shared
        wg = torch.cat([self.s_gate[i] for i in range(Ks)], dim=1)
        wu = torch.cat([self.s_up[i] for i in range(Ks)], dim=1)
        wd = torch.cat([self.s_down[i] for i in range(Ks)], dim=0)
        return gated_ffn(x.float(), wg, wu, wd)

    def routed_out(self, x: torch.Tensor, r: dict | None = None) -> torch.Tensor:
        """라우팅 전문가 출력의 게이트 가중합. 전문가 루프(HF 학습 경로와 같은 구조)."""
        x = x.float()
        r = r if r is not None else self.route(x)
        G, T, d = x.shape
        y = torch.zeros_like(x)
        for j in range(self.top_k):
            idx, gate = r["index"][..., j], r["gate"][..., j]
            for i in range(self.n_routed):
                sel = idx == i
                if sel.any():
                    y[sel] = y[sel] + gate[sel].unsqueeze(-1) * self.routed_expert(i, x[sel])
        return y

    def routed_out_reference(self, x: torch.Tensor, r: dict | None = None) -> torch.Tensor:
        """토큰마다 반복하는 독립 참조 구현(느림, 시험용)."""
        x = x.float()
        r = r if r is not None else self.route(x)
        G, T, d = x.shape
        y = torch.zeros_like(x)
        for g in range(G):
            for t in range(T):
                for j in range(self.top_k):
                    i = int(r["index"][g, t, j])
                    y[g, t] = y[g, t] + r["gate"][g, t, j] * self.routed_expert(i, x[g, t])
        return y

    def forward(self, x: torch.Tensor, alpha: float = 0.0, n_devices: int = 0, alpha_dev: float = 0.0):
        x = x.float()
        r = self.route(x)
        y = self.routed_out(x, r)
        if self.n_shared:
            y = y + self.shared_out(x)
        info = dict(r)
        info["aux_expert"] = expert_balance_loss(r["scores"], r["mask"], self.top_k, alpha)
        if n_devices:
            info["aux_device"] = device_balance_loss(r["scores"], r["mask"], self.top_k, n_devices, alpha_dev)
        return y, info


# --------------------------------------------------------------------------------------
# 5. 닫힌 식: 파라미터 수와 FLOPs
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Spec:
    """디코더 전용 Transformer 한 벌. FFN 행렬 수(mats)는 게이트 FFN이면 3, 일반 FFN이면 2.
    MoE 층: 공유 전문가 n_shared개 + 라우팅 전문가 n_routed개(토큰당 top_k개), 전문가 중간 차원 expert_inter.
    맨 앞 dense_first개 층은 중간 차원 dense_inter인 일반 FFN. 층 정규화는 세지 않는다. 임베딩과 출력 행렬은 공유하지 않는다."""
    layers: int
    d: int
    vocab: int
    d_attn: int
    mats: int = 3
    dense_inter: int = 0
    dense_first: int = 0
    n_shared: int = 0
    n_routed: int = 0
    top_k: int = 0
    expert_inter: float = 0.0
    dense_all: bool = False  # True면 MoE 없이 모든 층이 dense_inter
    d_kv: int = 0  # 키·값 투영의 출력 차원(GQA면 kv 헤드 수 x 헤드 차원). 0이면 d_attn(MHA)

    @property
    def moe_layers(self) -> int:
        return 0 if self.dense_all else self.layers - self.dense_first


def _expert_params(s: Spec) -> float:
    return s.mats * s.d * s.expert_inter


def _attn_params(s: Spec) -> float:
    """층마다 W_Q, W_O는 d x d_attn, W_K, W_V는 d x d_kv."""
    kv = s.d_kv or s.d_attn
    return s.layers * (2 * s.d * s.d_attn + 2 * s.d * kv)


def total_params(s: Spec) -> float:
    attn = _attn_params(s)
    emb = 2 * s.vocab * s.d
    if s.dense_all:
        return attn + emb + s.layers * s.mats * s.d * s.dense_inter
    dense = s.dense_first * s.mats * s.d * s.dense_inter
    moe = s.moe_layers * ((s.n_shared + s.n_routed) * _expert_params(s) + s.n_routed * s.d)  # 마지막 항: 게이트 행렬
    return attn + emb + dense + moe


def active_params(s: Spec, count_embedding: bool = True) -> float:
    """토큰 하나가 쓰는 파라미터(입력 임베딩은 조회지만 논문 관례대로 기본은 포함)."""
    attn = _attn_params(s)
    emb = 2 * s.vocab * s.d if count_embedding else 0
    if s.dense_all:
        return attn + emb + s.layers * s.mats * s.d * s.dense_inter
    dense = s.dense_first * s.mats * s.d * s.dense_inter
    moe = s.moe_layers * ((s.n_shared + s.top_k) * _expert_params(s) + s.n_routed * s.d)
    return attn + emb + dense + moe


def train_flops_per_token(s: Spec, seq_len: int, include_gate: bool = True) -> float:
    """DeepSeek LLM(arXiv:2401.02954)의 FLOPs/토큰 관례: 6 x (행렬곱 파라미터) + 12 L d_attn l + 6 V d.
    7B 밀집 모델에서는 72 L d^2 + 12 L d l + 6 V d와 같다. 활성 전문가 파라미터만 센다(순전파 + 역전파 = 6 x)."""
    attn = _attn_params(s)
    if s.dense_all:
        body = attn + s.layers * s.mats * s.d * s.dense_inter
    else:
        dense = s.dense_first * s.mats * s.d * s.dense_inter
        moe = s.moe_layers * (s.n_shared + s.top_k) * _expert_params(s)
        gate = s.moe_layers * s.n_routed * s.d if include_gate else 0
        body = attn + dense + moe + gate
    return 6 * body + 12 * s.layers * s.d_attn * seq_len + 6 * s.vocab * s.d


def paper_flops_per_token(layers: int, d: int, vocab: int, seq_len: int, ffn_active_std: float, align: float = 1.0) -> float:
    """논문 표의 'FLOPs per K tokens' 열을 재현하는 이상화 식(DeepSeek LLM식): 6 L (4 d^2 + a x 8 d^2 x align) + 12 L d l + 6 V d.
    a = 토큰이 쓰는 FFN 파라미터를 표준 FFN(8 d^2)의 몇 배로 셌는가(활성 전문가 파라미터가 표준 FFN의 2배면 2),
    align = 전문가 중간 차원을 64의 배수로 올림한 비(16B는 1로 쓴 값이 표와 맞고, 145B와 142B는 1408/1365.33 = 1.03125가 맞는다).
    첫 층의 밀집 FFN과 게이트 행렬은 세지 않는다. 실제 설정을 센 값은 train_flops_per_token."""
    return 6 * layers * (4 * d * d + ffn_active_std * 8 * d * d * align) + 12 * layers * d * seq_len + 6 * vocab * d


def train_flops(s: Spec, seq_len: int, n_tokens: int | None = None, **kw) -> float:
    return train_flops_per_token(s, seq_len, **kw) * (seq_len if n_tokens is None else n_tokens)


# --------------------------------------------------------------------------------------
# 6. 닫힌 식: 토큰이 닿는 장치 수, 기대 버림
# --------------------------------------------------------------------------------------


def expected_devices_touched(n_routed: int, k_active: int, n_devices: int) -> float:
    """라우팅 전문가를 D개 장치에 똑같이 나눠 두고 토큰이 균등 무작위 K'-부분집합을 고를 때, 토큰이 보내지는 서로 다른 장치 수의 기댓값
    D (1 - C(N' - N'/D, K') / C(N', K')). 세분화로 K'가 커지면 장치 간 통신 대상이 늘어난다(논문 '한계와 향후 연구')."""
    per = n_routed // n_devices
    none = math.comb(n_routed - per, k_active) / math.comb(n_routed, k_active)
    return n_devices * (1.0 - none)


def expected_drop_fraction_topk(T: int, n_routed: int, k_active: int, capacity: int) -> float:
    """용량 C를 두면(논문은 쓰지 않음) 균형이 완벽한 무작위 배정에서 버려지는 (토큰, 전문가) 배정 비율의 기댓값.
    토큰마다 서로 다른 K'개를 균등 무작위로 고르면 전문가 i의 도착 수는 Binomial(T, K'/N')이고, 버림은 max(0, n - C).
    정확한 이항 합이며 표본 추출은 없다. Switch 분석 expected_drop_fraction은 K' = 1일 때의 특수한 경우다."""
    from scipy.stats import binom

    q = k_active / n_routed
    ks = range(capacity + 1, T + 1)
    pmf = binom.pmf(list(ks), T, q)
    per_expert = float(sum((k - capacity) * p for k, p in zip(ks, pmf)))
    return n_routed * per_expert / (T * k_active)


# --------------------------------------------------------------------------------------
# 8. 장치 통신 모형 확장 (비균등 배정, 장치 제한 라우팅)과 허브 구성의 손실 곡면 (닫힌 식, 학습 없음)
# --------------------------------------------------------------------------------------


def elementary_symmetric(w: list[float], k_max: int) -> list[float]:
    """e_0..e_kmax of w (동적 계획, 음수 항 없음). e_k(w) = sum over k-subsets of the product of weights."""
    e = [1.0] + [0.0] * k_max
    for x in w:
        for j in range(k_max, 0, -1):
            e[j] += x * e[j - 1]
    return e


def conditional_poisson_inclusion(w: list[float], k: int) -> list[float]:
    """토큰이 K'-부분집합 S를 고를 확률이 prod_{i in S} w_i에 비례한다고 모형화할 때(조건부 푸아송 표집) 전문가 i가 뽑힐 확률.
    pi_i = w_i e_{k-1}(w without i) / e_k(w). 합은 K'. 가중치가 모두 같으면 균등 무작위 부분집합(pi = K'/N')이다."""
    ek = elementary_symmetric(w, k)[k]
    out = []
    for i, wi in enumerate(w):
        rest = w[:i] + w[i + 1 :]
        out.append(wi * elementary_symmetric(rest, k - 1)[k - 1] / ek)
    return out


def expected_devices_touched_weighted(w: list[float], k: int, device_of: list[int]) -> float:
    """같은 모형(부분집합 확률 prop. prod w_i)에서 토큰이 닿는 서로 다른 장치 수의 기댓값.
    장치 d가 안 닿을 확률 = e_k(장치 d 밖의 w) / e_k(w). 가중치가 같고 장치마다 전문가 수가 같으면 expected_devices_touched와 같다."""
    ek = elementary_symmetric(w, k)[k]
    total = 0.0
    for d in sorted(set(device_of)):
        outside = [x for x, dv in zip(w, device_of) if dv != d]
        total += 1.0 - elementary_symmetric(outside, k)[k] / ek
    return total


def device_limited_touched(n_routed: int, k_active: int, n_devices: int, m_limit: int) -> dict:
    """장치 제한 라우팅(DeepSeek-V2): 장치별 최고 점수가 높은 M개 장치를 고른 뒤 그 장치들의 전문가 중 상위 K'개를 고른다.
    모든 전문가 점수가 서로 독립이고 같은 분포(교환 가능)라는 가정 아래 정확한 기댓값을 점수 순위 위의 동적 계획으로 구한다(표본 추출 없음).
    반환: touched(닿는 장치 수 기댓값), retained(제한 없는 상위 K' 중 선택된 장치 안에 있는 비율의 기댓값), p_all_retained(제한이 선택을 바꾸지 않을 확률).
    점수 내림차순으로 전문가를 한 개씩 펼치면 다음 전문가가 어느 장치인지는 남은 개수에 비례한다."""
    per = n_routed // n_devices
    M = min(m_limit, n_devices)
    # (1) 닿는 장치 수: 상태 (s = 지금까지 본 장치 수, p = 뽑은 수). s < M인 동안 본 항목은 모두 뽑힌다.
    dist = {(0, 0): 1.0}
    touched = 0.0
    frontier = dist
    for p in range(k_active):
        nxt: dict[tuple[int, int], float] = {}
        for (s, pp), pr in frontier.items():
            if s >= M:
                nxt[(s, pp + 1)] = nxt.get((s, pp + 1), 0.0) + pr
                continue
            rem = n_routed - pp
            seen = (s * per - pp) / rem
            nxt[(s, pp + 1)] = nxt.get((s, pp + 1), 0.0) + pr * seen
            nxt[(s + 1, pp + 1)] = nxt.get((s + 1, pp + 1), 0.0) + pr * (1.0 - seen)
        frontier = nxt
    for (s, _), pr in frontier.items():
        touched += pr * s
    # (2) 제한이 없었을 때의 상위 K' 중 선택된 장치 안에 있는 개수: 상태 (s, r = 유지된 수), 펼친 수 t
    states = {(0, 0): 1.0}
    for t in range(k_active):
        nxt = {}
        rem = n_routed - t
        for (s, r), pr in states.items():
            seen = (s * per - r) / rem
            unseen = ((n_devices - s) * per - (t - r)) / rem
            if seen > 0:
                nxt[(s, r + 1)] = nxt.get((s, r + 1), 0.0) + pr * seen
            if unseen > 0:
                if s < M:
                    nxt[(s + 1, r + 1)] = nxt.get((s + 1, r + 1), 0.0) + pr * unseen
                else:
                    nxt[(s, r)] = nxt.get((s, r), 0.0) + pr * unseen
        states = nxt
    e_r = sum(pr * r for (s, r), pr in states.items())
    p_all = sum(pr for (s, r), pr in states.items() if r == k_active)
    return {"touched": touched, "retained": e_r / k_active, "p_all_retained": p_all}


def hub_config_loss(n_routed: int, k_active: int, h: int, eps: float, alpha: float = 1.0) -> float:
    """허브 구성의 손실 닫힌 식. 모든 토큰이 같은 h개 허브를 고르고(평균 게이트 확률 eps), 나머지 K' - h 자리는 남은 N' - h개 전문가에
    대칭으로 퍼진다(각 전문가의 평균 확률 (1 - h eps)/(N' - h)). f_hub = N'/K', f_non = N'(K' - h)/(K'(N' - h)).
    L = alpha (h f_hub eps + (N' - h) f_non (1 - h eps)/(N' - h)). eps -> 0이면 alpha N'(K' - h)/(K'(N' - h))이고 h = K' - 1이면
    03 §2.2의 N'/(K'(N' - K' + 1))이다."""
    M = n_routed - h
    f_hub = n_routed / k_active
    f_non = n_routed * (k_active - h) / (k_active * M)
    return alpha * (h * f_hub * eps + f_non * (1.0 - h * eps))


def hub_bias_grads(n_routed: int, k_active: int, h: int, eps: float, alpha: float = 1.0) -> dict:
    """허브 구성에서 전문가별 로짓 편향(모든 토큰에 같이 더해지는 스칼라)의 기울기 닫힌 식 (f 상수).
    허브 하나: dL/db_hub = alpha eps (1 - h eps)(f_hub - f_non) > 0 (경사 하강이 허브 편향을 내림).
    비허브 하나: dL/db_j = -alpha h eps (1 - h eps)(f_hub - f_non)/(N' - h) < 0 (편향이 오름).
    정확한 식이고 고른 전문가의 확률이 1에 가깝다는 근사는 쓰지 않는다."""
    M = n_routed - h
    f_hub = n_routed / k_active
    f_non = n_routed * (k_active - h) / (k_active * M)
    core = alpha * eps * (1.0 - h * eps) * (f_hub - f_non)
    return {"hub": core, "non_hub": -h * core / M, "f_hub": f_hub, "f_non": f_non}


def hub_escape_steps(n_routed: int, k_active: int, h: int, g0: float, gap_total: float) -> float:
    """보조 손실만의 경사 흐름(학습률 eta, 단위 eta*alpha = 1)에서 허브가 고른 전문가보다 g0 낮은 상태로 시작해, 고르지 않은 전문가
    아래로 떨어질 때까지 걸리는 시간. gap_total = (고른 전문가 로짓) - (고르지 않은 전문가 로짓), 허브는 그 사이에 있다.
    eps ~ exp(-g)이면 d exp(g)/dt = (N'/(N' - h))(f_hub - f_non)이라 t* = (exp(gap_total) - exp(g0)) / ((N'/(N' - h))(f_hub - f_non)).
    허브 평균 확률 eps << 1과 모든 토큰이 같은 로짓 간격을 가진다는 가정. LM 손실의 기울기는 들어 있지 않다."""
    M = n_routed - h
    f_hub = n_routed / k_active
    f_non = n_routed * (k_active - h) / (k_active * M)
    rate = (n_routed / M) * (f_hub - f_non)
    return (math.exp(gap_total) - math.exp(g0)) / rate
