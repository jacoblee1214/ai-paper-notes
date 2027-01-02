"""LoRA (arXiv:2106.09685) 최소 구현과 닫힌 식 산술. 학습 없음, CPU, float64.

- LoRALinear: h = W0 x + (alpha/r) B A x. B = 0 초기화, 병합/해제, 배율 선택(alpha/r, alpha/sqrt(r), alpha).
- MiniAttention: 다중 헤드 어텐션에서 Wq, Wv에만 LoRA(논문 4.2절).
- 부분공간 유사도 phi(식 4), 사영 노름(표 7), 기울기·한 스텝 갱신(갱신은 많아야 1스텝).
- 파라미터 수·메모리·처리량 산술(식 없이 정수 계산).
"""
from __future__ import annotations

import itertools
import math

import torch

DT = torch.float64


# ----------------------------------------------------------------------------
# 1. LoRA 선형층
# ----------------------------------------------------------------------------
def lora_scale(alpha: float, r: int, mode: str = "alpha_over_r") -> float:
    """배율 s. 논문은 alpha/r(4.1절). rsLoRA(2312.03732)는 alpha/sqrt(r), 'const'는 alpha."""
    if mode == "alpha_over_r":
        return alpha / r
    if mode == "alpha_over_sqrt_r":
        return alpha / math.sqrt(r)
    if mode == "const":
        return float(alpha)
    raise ValueError(mode)


class LoRALinear:
    """h = W0 x + b + s * B (A x). W0는 (d_out, d_in). 파라미터는 일반 텐서로 들고 있다."""

    def __init__(self, W0, bias=None, r=4, alpha=4.0, mode="alpha_over_r",
                 init="gaussian", sigma=None, generator=None):
        self.W0 = W0.to(DT)
        self.bias = None if bias is None else bias.to(DT)
        d_out, d_in = self.W0.shape
        self.r, self.alpha, self.mode = r, alpha, mode
        self.s = lora_scale(alpha, r, mode)
        if init == "gaussian":  # 논문 그림 1: A ~ N(0, sigma^2)
            sigma = 1.0 / math.sqrt(d_in) if sigma is None else sigma
            A = torch.randn(r, d_in, generator=generator, dtype=DT) * sigma
        elif init == "kaiming_uniform":  # 공식 loralib Linear: kaiming_uniform_(a=sqrt(5)) -> U(-1/sqrt(d_in), 1/sqrt(d_in))
            bound = 1.0 / math.sqrt(d_in)
            A = (torch.rand(r, d_in, generator=generator, dtype=DT) * 2 - 1) * bound
        else:
            raise ValueError(init)
        self.A = A.clone().requires_grad_(True)
        self.B = torch.zeros(d_out, r, dtype=DT).requires_grad_(True)
        self.merged = False

    def delta_w(self):
        return self.s * (self.B @ self.A)

    def forward(self, x):
        if self.merged:
            y = x @ self.W0.T
        else:
            y = x @ self.W0.T + self.s * ((x @ self.A.T) @ self.B.T)
        return y if self.bias is None else y + self.bias

    def merge(self):
        assert not self.merged
        with torch.no_grad():
            self.W0 = self.W0 + self.delta_w()
        self.merged = True

    def unmerge(self):
        assert self.merged
        with torch.no_grad():
            self.W0 = self.W0 - self.delta_w()
        self.merged = False

    def n_trainable(self):
        return self.A.numel() + self.B.numel()


# ----------------------------------------------------------------------------
# 2. Wq, Wv에만 LoRA를 붙인 작은 다중 헤드 어텐션 (논문 4.2절)
# ----------------------------------------------------------------------------
class MiniAttention:
    def __init__(self, d_model=32, n_heads=4, r=2, alpha=2.0, seed=0, mode="alpha_over_r"):
        g = torch.Generator().manual_seed(seed)
        self.h, self.d = n_heads, d_model
        mk = lambda: torch.randn(d_model, d_model, generator=g, dtype=DT) / math.sqrt(d_model)
        self.q = LoRALinear(mk(), r=r, alpha=alpha, mode=mode, generator=g)
        self.k_W = mk()  # 얼린 Wk
        self.v = LoRALinear(mk(), r=r, alpha=alpha, mode=mode, generator=g)
        self.o_W = mk()  # 얼린 Wo

    def forward(self, x):  # x: (b, n, d), 인과 마스크
        b, n, d = x.shape
        hd = d // self.h
        sp = lambda t: t.view(b, n, self.h, hd).transpose(1, 2)
        q, k, v = sp(self.q.forward(x)), sp(x @ self.k_W.T), sp(self.v.forward(x))
        att = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(b, n, d)
        return y @ self.o_W.T

    def n_trainable(self):
        return self.q.n_trainable() + self.v.n_trainable()


# ----------------------------------------------------------------------------
# 3. 여러 어댑터를 한 배치에서 병합 없이 쓰기 (4.2절 한계의 해결책)
# ----------------------------------------------------------------------------
def batched_multi_adapter(x, W0, As, Bs, task_ids, s):
    """x: (n, d_in), As: (T, r, d_in), Bs: (T, d_out, r), task_ids: (n,). 표본마다 다른 어댑터."""
    base = x @ W0.T
    a = torch.einsum("nd,nrd->nr", x, As[task_ids])
    return base + s * torch.einsum("nr,nor->no", a, Bs[task_ids])


# ----------------------------------------------------------------------------
# 4. 부분공간 유사도 (7.2절 식 4, 부록 G)와 사영 노름 (7.3절 표 7)
# ----------------------------------------------------------------------------
def right_singular(M):
    """(r, k) 행렬의 오른쪽 특이벡터 (k, min(r,k)), 특이값 내림차순."""
    _, _, Vh = torch.linalg.svd(M, full_matrices=False)
    return Vh.T


def phi(UA, UB, i, j):
    """식 (4): ||UA[:, :i]^T UB[:, :j]||_F^2 / min(i, j)."""
    return (UA[:, :i].T @ UB[:, :j]).pow(2).sum() / min(i, j)


def phi_matrix(UA, UB):
    ni, nj = UA.shape[1], UB.shape[1]
    return torch.stack([torch.stack([phi(UA, UB, i, j) for j in range(1, nj + 1)]) for i in range(1, ni + 1)])


def phi_random_baseline(i, j, d):
    """직교군 평균(하르 측도)에서 E phi = max(i, j)/d. 증명: E||Ui^T Q Uj||_F^2 = i j / d."""
    return max(i, j) / d


def signed_permutations(d):
    """hyperoctahedral 군의 모든 원소(d! * 2^d개). 2차 모멘트가 하르 측도와 같아 E[Q_ab Q_cd] = delta_ac delta_bd / d."""
    for perm in itertools.permutations(range(d)):
        for signs in itertools.product((1.0, -1.0), repeat=d):
            Q = torch.zeros(d, d, dtype=DT)
            for col, (row, sg) in enumerate(zip(perm, signs)):
                Q[row, col] = sg
            yield Q


def exact_mean_phi_over_group(i, j, d):
    """고정한 두 직교 기저 Ui, Uj(표준 기저의 앞 i, j열이 아닌 임의 부분공간)에 군 원소를 곱해 평균. 표본 추출이 아니라 전수."""
    g = torch.Generator().manual_seed(123)
    U, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=DT))
    V, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=DT))
    Ui, Vj = U[:, :i], V[:, :j]
    tot, n = 0.0, 0
    for Q in signed_permutations(d):
        tot += (Ui.T @ (Q @ Vj)).pow(2).sum().item() / min(i, j)
        n += 1
    return tot / n


def projection_norm(W, U, V):
    """||U^T W V||_F. 표 7의 ||U^T W V^T||_F (U: d x r, V: k x r)."""
    return (U.T @ W @ V).norm()


def top_r_singular(M, r):
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    return U[:, :r], S[:r], Vh[:r].T


def amplification(W, dW, r):
    """7.3절: ||dW||_F / ||U^T W V||_F, U, V는 dW의 상위 r 특이벡터 (부록 H.4)."""
    U, _, V = top_r_singular(dW, r)
    return (dW.norm() / projection_norm(W, U, V)).item()


def random_projection_norm_expect(W, r):
    """독립 하르 부분공간 U (d x r), V (k x r)에 대해 sqrt(E||U^T W V||_F^2) = r ||W||_F / sqrt(d k)."""
    d, k = W.shape
    return r * W.norm().item() / math.sqrt(d * k)


# ----------------------------------------------------------------------------
# 5. 첫 기울기와 한 스텝 갱신 (갱신은 1스텝, 반복 학습 없음)
# ----------------------------------------------------------------------------
def first_grads(layer: LoRALinear, x, target):
    """L = 0.5 ||h - target||^2 의 lora_A, lora_B 기울기와 dL/dh."""
    layer.A.grad = None
    layer.B.grad = None
    h = layer.forward(x)
    loss = 0.5 * (h - target).pow(2).sum()
    loss.backward()
    delta = (h - target).detach()
    return layer.A.grad.clone(), layer.B.grad.clone(), delta


def grad_B_formula(layer, x, delta):
    """B = 0에서 dL/dB = s * sum_n delta_n (A x_n)^T."""
    return layer.s * delta.T @ (x @ layer.A.detach().T)


def one_step_output_change_sgd(layer, x, delta, eta, x_eval):
    """B만 SGD 한 스텝: B1 = -eta g_B. 정확한 출력 변화 s B1 A x_eval (B0 = 0이라 정확)."""
    gB = grad_B_formula(layer, x, delta)
    B1 = -eta * gB
    return layer.s * (x_eval @ layer.A.detach().T) @ B1.T


def one_step_output_change_adam(layer, x, delta, eta, x_eval):
    """Adam 첫 스텝(eps -> 0, 편향 보정 후)은 -eta * sign(g). B만 갱신."""
    gB = grad_B_formula(layer, x, delta)
    B1 = -eta * torch.sign(gB)
    return layer.s * (x_eval @ layer.A.detach().T) @ B1.T


# ----------------------------------------------------------------------------
# 6. 파라미터 수, 메모리, 처리량 산술
# ----------------------------------------------------------------------------
def lora_params_matrix(d_in, d_out, r):
    """한 행렬의 LoRA 파라미터: r (d_in + d_out). 정방이면 2 d r."""
    return r * (d_in + d_out)


def lora_params_gpt3(rank_per_type: dict, n_layers=96, d=12288):
    """rank_per_type 예: {'q': 1, 'v': 1}. 논문 |Theta| = 2 * L_hat * d * r 의 일반형."""
    return sum(2 * d * r * n_layers for r in rank_per_type.values())


def adapter_h_params(d, r, n_adapters):
    """5.1절: L_adpt (2 d r + r + d) (LayerNorm 학습 없음 AdapterH)."""
    return n_adapters * (2 * d * r + r + d)


def gpt3_param_count(n_layers=96, d=12288, vocab=50257, n_ctx=2048):
    """GPT-3 175B의 파라미터 수를 표준 구성(편향, LayerNorm, 어휘·위치 임베딩, 출력 임베딩 공유)으로 센다."""
    attn = 3 * d * d + 3 * d + d * d + d
    mlp = d * 4 * d + 4 * d + 4 * d * d + d
    ln = 2 * 2 * d
    per = attn + mlp + ln
    return n_layers * per + vocab * d + n_ctx * d + 2 * d


def llama7b_lora_params(r, modules="all"):
    """QLoRA 분석(03 3절)과 같은 계산: LLaMA-7B (d=4096, ffn=11008, 32층)."""
    d, f, L = 4096, 11008, 32
    attn_all = 4 * lora_params_matrix(d, d, r)
    attn_qv = 2 * lora_params_matrix(d, d, r)
    mlp = 3 * lora_params_matrix(d, f, r)
    per = attn_all + mlp if modules == "all" else attn_qv
    return L * per


def full_ft_bytes_per_param(weight=2, grad=2, opt=8):
    return weight + grad + opt


def throughput_speedup(base_tps, new_tps):
    """각주 5: 토큰/초 32.5 -> 43.1. 처리량 증가율과 토큰당 시간 감소율이 다르다."""
    return {"throughput_gain": new_tps / base_tps - 1.0, "time_reduction": 1.0 - base_tps / new_tps}


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# ----------------------------------------------------------------------------
# 7. 저정밀 병합 오차 (병합은 정확한 식이지만 반올림은 정확하지 않다)
# ----------------------------------------------------------------------------
def merge_roundtrip_error(W0, dW, dtype):
    """W0를 dtype으로 저장하고 W = W0 + dW를 dtype으로 반올림한 뒤 dW를 빼서 W0를 복원했을 때의 상대 오차."""
    W0q = W0.to(dtype)
    merged = (W0q.to(DT) + dW).to(dtype)
    back = (merged.to(DT) - dW).to(dtype)
    return ((back.to(DT) - W0q.to(DT)).norm() / W0q.to(DT).norm()).item()
