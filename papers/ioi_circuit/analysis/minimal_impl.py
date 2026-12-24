"""경로 패칭과 회로 평가 기준(충실도, 완전성, 최소성)의 최소 구현.

Wang 외, "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small"
(arXiv:2211.00593)의 부록 B 알고리즘 1(경로 패칭)과 4절의 세 기준을 순전파만으로 확인하는 토이다.
학습하지 않는다. 사전학습 가중치(GPT-2 포함)도, 난수 표집(몬테카를로)도 쓰지 않는다.
고정 시드로 한 번 초기화한 작은 attention-only 트랜스포머(PyTorch float64, CPU)만 쓴다.

논문의 GPT-2 small과 다른 점(의도한 단순화):
  - LayerNorm, MLP, 편향이 없다. 그래서 헤드 출력이 잔차 흐름에 순수하게 더해지고, 로짓은 잔차 합의 선형 함수다.
    (논문 알고리즘 1의 "MLP와 layer norm은 다시 계산한다" 줄은 이 토이에서는 비어 있다.)
  - 노드는 (헤드) 단위이고 (헤드, 토큰 위치) 쌍이 아니다. 패칭 위치는 `positions`로 줄일 수 있다.
  - 모형은 IOI를 풀지 않는다(무작위 가중치). 확인하는 것은 방법의 항등식과 불변량이다.

구성
  1. AttnOnly.forward    헤드 출력, 주의 패턴, q/k/v 입력, 최종 잔차를 덮어쓸 수 있는 순전파
  2. activation_patch    한 헤드의 출력을 x_new의 값으로 바꿈(하류는 다시 계산)
  3. path_patch_edges    보낸 쪽 h에서 받는 쪽 집합 R로 가는 간선에만 새 값을 흘림(하류는 다시 계산)
  4. path_patch_alg1     부록 B 알고리즘 1을 줄 그대로 옮긴 판(순전파 A–D, 받는 쪽을 저장값으로 덮어씀)
  5. 닫힌 식             직접 효과 = delta W_U, 주의 패턴 고정 시 v 간선 효과 = A delta W_V W_O W_U
  6. 지식 노크아웃과 세 기준  F(S), 충실도 틈, 불완전성 점수, 최소성 점수 (임의의 집합 함수 F에 대해)

기호: 헤드 출력 z[(l,h)]는 W_O를 거친 뒤의 잔차 공간 값(형상 [B, N, d]). delta = z_new - z_orig (보낸 쪽).
받는 쪽 R의 원소는 "final"(최종 잔차 = 로짓으로 가는 길) 또는 (kind, l, h)(kind는 "q", "k", "v")다.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import torch

DT = torch.float64
Head = tuple  # (layer, head)
Receiver = object  # "final" 또는 (kind, layer, head)


# ---------------------------------------------------------------------------
# 1. 모형과 순전파
# ---------------------------------------------------------------------------
@dataclass
class Cache:
    resid_pre: list  # 층 l 입력 잔차 [B, N, d]
    z: dict  # (l, h) -> 헤드 출력 [B, N, d]
    pattern: dict  # (l, h) -> 주의 패턴 [B, N, N]
    final: torch.Tensor  # 최종 잔차(로짓 직전)


class AttnOnly:
    """LayerNorm, MLP, 편향이 없는 attention-only 트랜스포머. 가중치는 고정 시드로 한 번 뽑는다."""

    def __init__(self, n_layers=2, n_heads=3, d_model=32, d_head=8, vocab=8, max_len=8, seed=0):
        g = torch.Generator().manual_seed(seed)

        def rnd(*shape, std):
            return torch.randn(*shape, generator=g, dtype=DT) * std

        self.L, self.H, self.d, self.dh, self.V = n_layers, n_heads, d_model, d_head, vocab
        s = d_model ** -0.5
        self.W_E = rnd(vocab, d_model, std=1.0)
        self.W_pos = rnd(max_len, d_model, std=1.0)
        self.W_Q = rnd(n_layers, n_heads, d_model, d_head, std=s)
        self.W_K = rnd(n_layers, n_heads, d_model, d_head, std=s)
        self.W_V = rnd(n_layers, n_heads, d_model, d_head, std=s)
        self.W_O = rnd(n_layers, n_heads, d_head, d_model, std=d_head ** -0.5)
        self.W_U = rnd(d_model, vocab, std=s)

    @property
    def heads(self):
        return [(l, h) for l in range(self.L) for h in range(self.H)]

    def forward(self, x, *, z_override=None, pattern_override=None, in_override=None,
                final_override=None, final_add=None):
        """x: [B, N] 정수 토큰. 모든 덮어쓰기는 선택 사항이고 없으면 보통 순전파다.

        z_override[(l,h)]      헤드 출력을 이 값으로 바꾼다.
        pattern_override[(l,h)] 주의 패턴을 이 값으로 고정한다(softmax 건너뜀).
        in_override[(kind,l,h)] 그 헤드의 q, k, 또는 v 투영이 읽는 잔차 입력을 이 값으로 바꾼다.
        final_override         최종 잔차를 이 값으로 바꾼다.
        final_add              최종 잔차에 이 값을 더한다.
        """
        z_override = z_override or {}
        pattern_override = pattern_override or {}
        in_override = in_override or {}
        B, N = x.shape
        resid = self.W_E[x] + self.W_pos[:N]
        mask = torch.tril(torch.ones(N, N, dtype=torch.bool))
        resid_pre, zs, pats = [], {}, {}
        for l in range(self.L):
            resid_pre.append(resid)
            layer_sum = torch.zeros_like(resid)
            for h in range(self.H):
                qi = in_override.get(("q", l, h), resid)
                ki = in_override.get(("k", l, h), resid)
                vi = in_override.get(("v", l, h), resid)
                q, k, v = qi @ self.W_Q[l, h], ki @ self.W_K[l, h], vi @ self.W_V[l, h]
                if (l, h) in pattern_override:
                    A = pattern_override[(l, h)]
                else:
                    s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
                    A = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)
                z = (A @ v) @ self.W_O[l, h]
                z = z_override.get((l, h), z)
                zs[(l, h)], pats[(l, h)] = z, A
                layer_sum = layer_sum + z
            resid = resid + layer_sum
        final = resid if final_override is None else final_override
        if final_add is not None:
            final = final + final_add
        return final @ self.W_U, Cache(resid_pre, zs, pats, final)


def logit_diff(logits, io, s):
    """마지막 위치에서 logit[IO] - logit[S]. io, s는 [B] 정수 텐서. 반환은 [B]."""
    last = logits[:, -1, :]
    b = torch.arange(last.shape[0])
    return last[b, io] - last[b, s]


# ---------------------------------------------------------------------------
# 2. 활성 패칭
# ---------------------------------------------------------------------------
def _mix(z_orig, z_new, positions):
    """positions(없으면 전체)에서만 z_new를 쓰고 나머지는 z_orig."""
    if positions is None:
        return z_new
    m = torch.zeros(z_orig.shape[1], dtype=torch.bool)
    m[list(positions)] = True
    return torch.where(m[None, :, None], z_new, z_orig)


def activation_patch(model, x_orig, x_new, sender, positions=None, freeze_patterns=False):
    """sender 헤드의 출력을 x_new의 값으로 바꾸고 하류는 다시 계산한다. x_orig 위에서 로짓을 낸다."""
    _, co = model.forward(x_orig)
    _, cn = model.forward(x_new)
    z = _mix(co.z[sender], cn.z[sender], positions)
    pat = co.pattern if freeze_patterns else None
    logits, _ = model.forward(x_orig, z_override={sender: z}, pattern_override=pat)
    return logits


# ---------------------------------------------------------------------------
# 3. 경로 패칭 (간선 판)
# ---------------------------------------------------------------------------
def all_receivers(model, sender):
    """sender 뒤 층의 모든 q, k, v 입력과 최종 잔차. 이 전부가 sender의 모든 직접 간선이다."""
    out = ["final"]
    for l in range(sender[0] + 1, model.L):
        for h in range(model.H):
            out += [("q", l, h), ("k", l, h), ("v", l, h)]
    return out


def path_patch_edges(model, x_orig, x_new, sender, receivers, positions=None, freeze_patterns=False):
    """sender에서 receivers로 가는 간선에만 새 값을 흘린다. 하류(받는 쪽 뒤)는 다시 계산한다.

    구현: delta = z_new[sender] - z_orig[sender]. x_orig에서 순전파하되 receivers의 읽기 입력에
    delta를 더한다(q/k/v는 resid_pre + delta, final은 최종 잔차 + delta). sender 자신의 출력은
    x_orig 값 그대로이므로 받는 쪽으로 가지 않는 길에는 새 값이 흐르지 않는다.
    """
    _, co = model.forward(x_orig)
    _, cn = model.forward(x_new)
    delta = _mix(co.z[sender], cn.z[sender], positions) - co.z[sender]
    in_ov, final_add = {}, None
    for r in receivers:
        if r == "final":
            final_add = delta
        else:
            _, l, _ = r
            assert l > sender[0], "받는 쪽은 보낸 쪽보다 뒤 층이어야 한다"
            in_ov[r] = co.resid_pre[l] + delta
    pat = co.pattern if freeze_patterns else None
    logits, _ = model.forward(x_orig, in_override=in_ov, final_add=final_add, pattern_override=pat)
    return logits


def path_patch_alg1(model, x_orig, x_new, sender, receivers, positions=None):
    """부록 B 알고리즘 1을 줄 그대로 옮긴 판.

    순전파 A, B: x_new, x_orig의 활성을 모은다.
    순전파 C: sender 외 모든 헤드 출력을 x_orig 값으로 얼리고 sender만 x_new 값으로 바꿔 x_orig를 돌리고,
              받는 쪽 r의 값을 저장한다.
    순전파 D: x_orig를 다시 돌리되 받는 쪽 r을 저장값으로 **덮어쓴다**(나머지는 다시 계산).
    받는 쪽이 한 종류(final만, 또는 서로 하류가 아닌 q/k/v)일 때 간선 판과 같고, final과 q/k/v를
    섞으면 final을 덮어쓰기 때문에 q/k/v 쪽 헤드의 출력이 final에 닿지 못한다(논문은 섞지 않음).
    """
    _, co = model.forward(x_orig)
    _, cn = model.forward(x_new)
    frozen = dict(co.z)
    frozen[sender] = _mix(co.z[sender], cn.z[sender], positions)
    _, cC = model.forward(x_orig, z_override=frozen)  # 순전파 C
    in_ov = {r: cC.resid_pre[r[1]] for r in receivers if r != "final"}
    for r in in_ov:
        assert r[1] > sender[0]
    fo = cC.final if "final" in receivers else None
    logits, _ = model.forward(x_orig, in_override=in_ov, final_override=fo)  # 순전파 D
    return logits


# ---------------------------------------------------------------------------
# 4. 닫힌 식
# ---------------------------------------------------------------------------
def direct_effect_closed_form(model, x_orig, x_new, sender, positions=None):
    """final 간선 하나의 효과: 로짓 변화 = delta W_U (모든 위치에서, LayerNorm이 없을 때)."""
    _, co = model.forward(x_orig)
    _, cn = model.forward(x_new)
    delta = _mix(co.z[sender], cn.z[sender], positions) - co.z[sender]
    return delta @ model.W_U


def v_edge_closed_form(model, x_orig, x_new, sender, recv_head, positions=None):
    """주의 패턴을 고정했을 때 마지막 층 헤드의 v 간선 효과: 로짓 변화 = A (delta W_V) W_O W_U.

    recv_head = (l, h)는 마지막 층(l = L-1)이어야 한다(그 뒤에 다른 층이 없어서 닫힌 식이 한 줄이다).
    """
    l, h = recv_head
    assert l == model.L - 1 and l > sender[0]
    _, co = model.forward(x_orig)
    _, cn = model.forward(x_new)
    delta = _mix(co.z[sender], cn.z[sender], positions) - co.z[sender]
    A = co.pattern[(l, h)]
    return ((A @ (delta @ model.W_V[l, h])) @ model.W_O[l, h]) @ model.W_U


# ---------------------------------------------------------------------------
# 5. 노크아웃과 세 기준
# ---------------------------------------------------------------------------
def make_F(model, x, io, s, ref_x=None, mode="mean"):
    """집합 함수 F(keep) = 헤드 집합 keep만 남기고 나머지를 노크아웃했을 때의 평균 logit 차이.

    mode="mean": 노크아웃한 헤드의 출력을 참조 입력 ref_x에서의 위치별 평균(배치 평균)으로 바꾼다
                 (논문 2.1절 평균 ablation의 단순판. 논문은 pABC 분포에서 평균을 낸다).
    mode="zero": 출력을 0으로 바꾼다.
    keep은 헤드 튜플의 집합(frozenset). M = 모든 헤드이면 F(M)은 노크아웃 없는 모형의 값이다.
    """
    _, cr = model.forward(ref_x if ref_x is not None else x)
    if mode == "mean":
        repl = {hd: cr.z[hd].mean(dim=0, keepdim=True).expand(x.shape[0], -1, -1) for hd in model.heads}
    else:
        B, N = x.shape
        repl = {hd: torch.zeros(B, N, model.d, dtype=DT) for hd in model.heads}
    cache = {}

    def F(keep):
        keep = frozenset(keep)
        if keep not in cache:
            ov = {hd: repl[hd] for hd in model.heads if hd not in keep}
            logits, _ = model.forward(x, z_override=ov)
            cache[keep] = float(logit_diff(logits, io, s).mean())
        return cache[keep]

    return F


def faithfulness_gap(F, M, C):
    """|F(M) - F(C)|. 4절 충실도."""
    return abs(F(M) - F(C))


def incompleteness(F, M, C, K):
    """|F(C \\ K) - F(M \\ K)|. 4.1절 불완전성 점수 (K는 C의 부분집합)."""
    M, C, K = frozenset(M), frozenset(C), frozenset(K)
    return abs(F(C - K) - F(M - K))


def minimality_score(F, C, v, K):
    """|F(C \\ (K u {v})) - F(C \\ K)|. 4.2절 최소성 점수 (K는 C \\ {v}의 부분집합)."""
    C, K = frozenset(C), frozenset(K)
    return abs(F(C - (K | {v})) - F(C - K))


def subsets(items):
    items = list(items)
    for r in range(len(items) + 1):
        for comb in itertools.combinations(items, r):
            yield frozenset(comb)


def max_incompleteness(F, M, C):
    """C의 모든 부분집합 K를 전수 검사한 불완전성 점수의 최댓값과 그 K. (논문은 2^|C|가 커서 표집한다.)"""
    best, argk = -1.0, None
    for K in subsets(C):
        sc = incompleteness(F, M, C, K)
        if sc > best:
            best, argk = sc, K
    return best, argk


def best_minimality(F, C, v):
    """v에 대해 모든 K ⊆ C \\ {v}를 전수 검사한 최소성 점수의 최댓값."""
    return max(minimality_score(F, C, v, K) for K in subsets(set(C) - {v}))


def or_of_serial_circuits():
    """4.1절 예: 같은 두 직렬 회로 C1, C2를 OR로 합친 모형. F(S) = 1 if C1 ⊆ S or C2 ⊆ S else 0."""
    c1, c2 = frozenset({"a1", "a2"}), frozenset({"b1", "b2"})

    def F(S):
        S = frozenset(S)
        return 1.0 if (c1 <= S or c2 <= S) else 0.0

    return F, c1 | c2, c1, c2
