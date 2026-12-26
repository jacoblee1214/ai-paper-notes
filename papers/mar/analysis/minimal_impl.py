"""MAR + Diffusion Loss(arXiv:2406.11838)의 최소 구현. 학습 없음, 무작위 초기화한 작은 모듈의 순전파(float64, CPU)만 쓴다.

구성
  - TinyMAR: 공식 코드(LTH14/mar, c6d53f7)의 models/mar.py와 같은 구조. 알려진 토큰만 인코더에 넣고(마스크된 토큰은 버림),
    디코더에서 mask token을 채워 양방향 attention으로 조건 벡터 z를 낸다. 64개 [cls] 버퍼 대신 작은 버퍼.
  - TinyCausalAR: 논문 그림 2(a)의 인과 attention 자기회귀(입력을 [cls] 하나만큼 민다).
  - SimpleMLPAdaLN: 공식 diffloss.py의 잡음 예측 MLP(AdaLN 잔차 블록). 공식 초기화는 마지막 층을 0으로 둔다(zero_init=True).
  - 확산 쪽: 코사인 잡음 일정, 재간격(공식 space_timesteps), q_sample, ε 예측 손실(식 1), 조상 표집 한 스텝, 온도 τ(잡음에 곱함).
  - 닫힌 식: 가우스 토큰에서의 최적 ε 예측기 ε*, 최소 손실, 평균 오차의 초과 손실, 조상 표집 체인의 분산 사상.
  - 생성 순서 스케줄(공식 sample_tokens의 mask_len 규칙), 파라미터·FLOPs 산술.

학습하지 않는다: optimizer 없음, 데이터셋 없음, 사전학습 가중치 없음. vlb 항(공식 기본값은 포함)과 학습된 분산은 구현하지 않았다.
실행: pytest mar/analysis -q  (수 초, 메모리 200 MB 미만)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

DTYPE = torch.float64


# ===================================================================== 확산 일정 (공식 gaussian_diffusion.py, respace.py)
def cosine_betas(T: int = 1000, max_beta: float = 0.999) -> np.ndarray:
    """공식 get_named_beta_schedule("cosine"): alpha_bar(t) = cos^2((t+0.008)/1.008 * pi/2)."""
    f = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    return np.array([min(1 - f((i + 1) / T) / f(i / T), max_beta) for i in range(T)], dtype=np.float64)


def alphas_cumprod(betas: np.ndarray) -> np.ndarray:
    return np.cumprod(1.0 - betas)


def space_timesteps(num_timesteps: int, count: int) -> list[int]:
    """공식 space_timesteps(1000, "100")와 같은 규칙(구간 하나, 간격 (size-1)/(count-1)를 누적해 반올림)."""
    frac = 1 if count <= 1 else (num_timesteps - 1) / (count - 1)
    cur, steps = 0.0, []
    for _ in range(count):
        steps.append(round(cur))
        cur += frac
    return sorted(set(steps))


def respaced_betas(abar_full: np.ndarray, steps: list[int]) -> np.ndarray:
    """SpacedDiffusion: 남긴 시점의 alpha_bar에서 beta를 다시 만든다. 새 alpha_bar는 원래 값과 같다."""
    last, out = 1.0, []
    for t in steps:
        out.append(1 - abar_full[t] / last)
        last = abar_full[t]
    return np.array(out)


def q_sample(x0, abar_t, noise):
    """x_t = sqrt(abar) x0 + sqrt(1 - abar) eps."""
    return math.sqrt(abar_t) * x0 + math.sqrt(1 - abar_t) * noise


def posterior_coefs(betas: np.ndarray):
    """q(x_{t-1}|x_t,x_0)의 계수: mean = c1 x0 + c2 x_t, 분산 = beta_tilde (공식 q_posterior_mean_variance)."""
    abar = alphas_cumprod(betas)
    abar_prev = np.append(1.0, abar[:-1])
    alphas = 1.0 - betas
    c1 = betas * np.sqrt(abar_prev) / (1.0 - abar)
    c2 = (1.0 - abar_prev) * np.sqrt(alphas) / (1.0 - abar)
    var = betas * (1.0 - abar_prev) / (1.0 - abar)
    return c1, c2, var, abar, abar_prev


def ancestral_mean(x_t, eps, t: int, betas: np.ndarray):
    """공식식: x0 = (x_t - sqrt(1-abar) eps)/sqrt(abar), mean = c1 x0 + c2 x_t."""
    c1, c2, _, abar, _ = posterior_coefs(betas)
    x0 = (x_t - math.sqrt(1 - abar[t]) * eps) / math.sqrt(abar[t])
    return c1[t] * x0 + c2[t] * x_t


def paper_step_mean(x_t, eps, t: int, betas: np.ndarray):
    """논문 3.2절의 표집식 평균: (x_t - (1-alpha_t)/sqrt(1-abar_t) eps) / sqrt(alpha_t)."""
    abar = alphas_cumprod(betas)
    a = 1.0 - betas[t]
    return (x_t - (1 - a) / math.sqrt(1 - abar[t]) * eps) / math.sqrt(a)


# ===================================================================== 가우스 토큰의 닫힌 식 (차원별, x ~ N(mu, var))
def eps_star(xt, abar, mu, var):
    """최적 ε 예측기 E[eps | x_t] = sqrt(1-abar)(x_t - sqrt(abar) mu)/(abar var + 1 - abar)."""
    return math.sqrt(1 - abar) * (xt - math.sqrt(abar) * mu) / (abar * var + 1 - abar)


def min_eps_loss(abar, var):
    """식 (1)의 시점별 최소값(차원당) = abar var/(abar var + 1 - abar)."""
    return abar * var / (abar * var + 1 - abar)


def excess_loss_mean_error(abar, var, dmu):
    """평균을 dmu만큼 틀린 ε*를 쓸 때 늘어나는 차원당 손실 = (1-abar) abar dmu^2/(abar var + 1 - abar)^2."""
    return (1 - abar) * abar * dmu**2 / (abar * var + 1 - abar) ** 2


def quad_loss(eps_fn, abar, mu, var, n=16):
    """E_{x~N(mu,var), eps~N(0,1)} (eps - eps_fn(x_t))^2 를 2차원 Gauss-Hermite 구적으로 계산(표본 평균 아님)."""
    nodes, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    X, E = np.meshgrid(nodes, nodes, indexing="ij")
    x = mu + math.sqrt(var) * X
    xt = math.sqrt(abar) * x + math.sqrt(1 - abar) * E
    return float(np.sum(np.outer(w, w) * (E - eps_fn(xt)) ** 2))


def chain_variance(var0, betas, tau=1.0, mu=0.0, var_mode="beta_tilde"):
    """정확한 ε*로 조상 표집을 하는 체인의 주변 평균·분산(스칼라 사상). 시작 x_T ~ N(0,1), 잡음에 τ를 곱한다.
    마지막 스텝(t=0)은 beta_tilde_0 = 0이라 잡음이 없다(공식 코드의 nonzero_mask와 같은 결과).
    var_mode="beta_tilde": 논문 3.2절의 고정 분산(사후 분산). "optimal": 가우스 자료의 정확한 역방향 조건 분산
    beta_tilde + c1^2 Var(x0|x_t)(Analytic-DPM의 최적 분산). 공식 코드는 이 둘 사이를 학습한다(LEARNED_RANGE)."""
    c1, c2, pvar, abar, _ = posterior_coefs(betas)
    m, v = 0.0, 1.0
    for t in range(len(betas) - 1, -1, -1):
        s = math.sqrt(1 - abar[t])
        vt = abar[t] * var0 + 1 - abar[t]
        k = s / vt                                       # eps* = k (x_t - m_t), m_t = sqrt(abar_t) mu
        mt = math.sqrt(abar[t]) * mu
        a = c1[t] * (1 - s * k) / math.sqrt(abar[t]) + c2[t]
        m = c1[t] * (m - s * k * (m - mt)) / math.sqrt(abar[t]) + c2[t] * m
        pv = pvar[t]
        if var_mode == "optimal" and t > 0:
            pv = pv + c1[t] ** 2 * var0 * (1 - abar[t]) / vt
        v = a * a * v + tau**2 * pv
    return m, v


# ===================================================================== 마스크, 순서, 생성 스케줄
def sample_orders(bsz: int, seq_len: int, gen: torch.Generator) -> torch.Tensor:
    return torch.stack([torch.randperm(seq_len, generator=gen) for _ in range(bsz)])


def mask_from_order(order: torch.Tensor, n_masked: int, seq_len: int) -> torch.Tensor:
    """공식 random_masking / mask_by_order: 순서의 앞 n_masked개 위치가 마스크(1)."""
    mask = torch.zeros(order.shape[0], seq_len, dtype=DTYPE)
    return mask.scatter(1, order[:, :n_masked], 1.0)


def train_mask_ratio_mean(ratio_min: float = 0.7) -> float:
    """공식 mask_ratio_generator = truncnorm((min-1)/0.25, 0, loc=1, scale=0.25)의 평균(닫힌 식)."""
    return float(stats.truncnorm((ratio_min - 1.0) / 0.25, 0, loc=1.0, scale=0.25).mean())


def mask_schedule(seq_len: int, num_iter: int) -> list[tuple[int, int, int]]:
    """공식 sample_tokens의 규칙을 정수로 재현. 스텝마다 (스텝 시작 때 마스크 수, 다음 마스크 수, 이번 스텝 예측 수).
    mask_len = max(1, min(마스크 수 - 1, floor(L cos(pi/2 (s+1)/T)))), 마지막 스텝은 남은 전부를 예측한다."""
    masked, out = seq_len, []
    for step in range(num_iter):
        mask_len = math.floor(seq_len * math.cos(math.pi / 2.0 * (step + 1) / num_iter))
        mask_len = max(1, min(masked - 1, mask_len))
        n_pred = masked if step >= num_iter - 1 else masked - mask_len
        out.append((masked, mask_len, n_pred))
        masked = mask_len
    return out


def cfg_linear(cfg: float, seq_len: int, mask_len: int) -> float:
    """공식 cfg_schedule="linear": 1 + (cfg-1)(L - mask_len)/L."""
    return 1 + (cfg - 1) * (seq_len - mask_len) / seq_len


# ===================================================================== 신경망 (공식 구조)
class Block(nn.Module):
    """timm ViT Block(사전 정규화, qkv bias, mlp_ratio 4, GELU)과 같은 파라미터 구조."""

    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.norm1 = nn.LayerNorm(d, eps=1e-6)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d, eps=1e-6)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)

    def forward(self, x, causal=False):
        B, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(B, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        x = x + self.proj(a.transpose(1, 2).reshape(B, n, d))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class SimpleMLPAdaLN(nn.Module):
    """공식 diffloss.SimpleMLPAdaLN. 출력 채널은 2C(ε와 분산 값). zero_init=True가 공식 초기화."""

    def __init__(self, in_ch, width, z_ch, depth, zero_init=True, seed=0):
        super().__init__()
        self.C = in_ch
        self.t_mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))
        self.cond = nn.Linear(z_ch, width)
        self.inp = nn.Linear(in_ch, width)
        self.blocks = nn.ModuleList([_ResBlock(width) for _ in range(depth)])
        self.fin_mod = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.fin_norm = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.fin_lin = nn.Linear(width, 2 * in_ch)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
            nn.init.normal_(self.t_mlp[0].weight, std=0.02)
            nn.init.normal_(self.t_mlp[2].weight, std=0.02)
            if zero_init:
                for b in self.blocks:
                    nn.init.zeros_(b.mod[-1].weight); nn.init.zeros_(b.mod[-1].bias)
                for lin in (self.fin_mod[-1], self.fin_lin):
                    nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
        self.to(DTYPE)

    @staticmethod
    def t_embed(t, dim=256, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=DTYPE) / half)
        a = t[:, None].to(DTYPE) * freqs[None]
        return torch.cat([torch.cos(a), torch.sin(a)], -1)

    def forward(self, x, t, z):
        y = self.t_mlp(self.t_embed(t)) + self.cond(z)
        h = self.inp(x)
        for b in self.blocks:
            h = b(h, y)
        shift, scale = self.fin_mod(y).chunk(2, -1)
        return self.fin_lin(self.fin_norm(h) * (1 + scale) + shift)


class _ResBlock(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.ln = nn.LayerNorm(w, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(w, 3 * w))

    def forward(self, x, y):
        shift, scale, gate = self.mod(y).chunk(3, -1)
        return x + gate * self.mlp(self.ln(x) * (1 + scale) + shift)


def randomize_zero_layers(head: SimpleMLPAdaLN, seed=1, std=0.2):
    """공식 영 초기화 층을 무작위로 바꾼다(zero-init에서는 z로 가는 기울기가 0이라 영향 확인이 안 되기 때문)."""
    g = torch.Generator().manual_seed(seed)
    for lin in [b.mod[-1] for b in head.blocks] + [head.fin_mod[-1], head.fin_lin]:
        lin.weight.data = torch.randn(lin.weight.shape, generator=g, dtype=DTYPE) * std
        lin.bias.data = torch.randn(lin.bias.shape, generator=g, dtype=DTYPE) * std


class TinyMAR(nn.Module):
    """공식 MAR의 z를 내는 부분(forward_mae_encoder, forward_mae_decoder)만. mask: 1 = 모르는 토큰."""

    def __init__(self, seq_len=16, token_dim=8, d=32, heads=4, enc_depth=2, dec_depth=2, buffer=4, class_num=10, seed=0):
        super().__init__()
        self.L, self.C, self.d, self.buf = seq_len, token_dim, d, buffer
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.class_emb = nn.Embedding(class_num, d)
            self.fake_latent = nn.Parameter(torch.randn(1, d) * 0.02)
            self.z_proj = nn.Linear(token_dim, d)
            self.z_proj_ln = nn.LayerNorm(d, eps=1e-6)
            self.enc_pos = nn.Parameter(torch.randn(1, seq_len + buffer, d) * 0.02)
            self.enc_blocks = nn.ModuleList([Block(d, heads) for _ in range(enc_depth)])
            self.enc_norm = nn.LayerNorm(d, eps=1e-6)
            self.dec_embed = nn.Linear(d, d)
            self.mask_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.dec_pos = nn.Parameter(torch.randn(1, seq_len + buffer, d) * 0.02)
            self.dec_blocks = nn.ModuleList([Block(d, heads) for _ in range(dec_depth)])
            self.dec_norm = nn.LayerNorm(d, eps=1e-6)
            self.diff_pos = nn.Parameter(torch.randn(1, seq_len, d) * 0.02)
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        self.to(DTYPE)

    def _known(self, mask):
        idx = [(mask[b] == 0).nonzero().squeeze(-1) for b in range(mask.shape[0])]
        assert len({len(i) for i in idx}) == 1, "행마다 알려진 토큰 수가 같아야 한다(공식 코드도 같은 가정)"
        return torch.stack(idx)

    def encode(self, x, mask, cls_emb):
        """마스크된 위치의 값은 어디에도 들어가지 않는다: 버퍼 + 알려진 토큰만 인코더로 간다."""
        B = x.shape[0]
        h = torch.cat([torch.zeros(B, self.buf, self.d, dtype=DTYPE), self.z_proj(x)], 1)
        h = torch.cat([cls_emb[:, None].expand(B, self.buf, self.d), h[:, self.buf:]], 1)
        h = self.z_proj_ln(h + self.enc_pos)
        keep = torch.cat([torch.arange(self.buf).expand(B, -1), self.buf + self._known(mask)], 1)
        h = torch.gather(h, 1, keep[..., None].expand(-1, -1, self.d))
        for blk in self.enc_blocks:
            h = blk(h)
        return self.enc_norm(h), keep

    def decode(self, h, keep):
        B = h.shape[0]
        full = self.mask_token.expand(B, self.buf + self.L, self.d).clone()
        full = full.scatter(1, keep[..., None].expand(-1, -1, self.d), self.dec_embed(h))
        full = full + self.dec_pos
        for blk in self.dec_blocks:
            full = blk(full)
        return self.dec_norm(full)[:, self.buf:] + self.diff_pos

    def forward(self, x, mask, cls_emb):
        h, keep = self.encode(x, mask, cls_emb)
        return self.decode(h, keep)


class TinyCausalAR(nn.Module):
    """인과 attention 자기회귀(그림 2(a)): 입력은 [cls] 다음에 x_0..x_{L-2}, 출력 z_i는 x_i의 조건."""

    def __init__(self, seq_len=16, token_dim=8, d=32, heads=4, depth=2, seed=0):
        super().__init__()
        self.L = seq_len
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.z_proj = nn.Linear(token_dim, d)
            self.pos = nn.Parameter(torch.randn(1, seq_len, d) * 0.02)
            self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
            self.norm = nn.LayerNorm(d, eps=1e-6)
        self.to(DTYPE)

    def states(self, x, cls_emb):
        h = torch.cat([cls_emb[:, None], self.z_proj(x[:, :-1])], 1) + self.pos
        for blk in self.blocks:
            h = blk(h, causal=True)
        return self.norm(h)


# ===================================================================== 확산 손실 (식 1, 알고리즘 1)
def per_token_loss(head, z, x, t, noise, abar_full):
    """토큰마다 ε 예측 MSE(차원 평균). z:(B,L,D) x:(B,L,C) t:(B,L) 정수 noise:(B,L,C)."""
    B, L, C = x.shape
    ab = torch.as_tensor(abar_full, dtype=DTYPE)[t][..., None]
    xt = ab.sqrt() * x + (1 - ab).sqrt() * noise
    out = head(xt.reshape(B * L, C), t.reshape(-1), z.reshape(B * L, -1)).reshape(B, L, -1)
    return ((out[..., :C] - noise) ** 2).mean(-1)


def diffusion_loss(per_tok, mask):
    """공식 DiffLoss.forward: (loss * mask).sum() / mask.sum(). 마스크된 토큰만 센다."""
    return (per_tok * mask).sum() / mask.sum()


def eps_with_cfg(head, xt, t, z_cond, z_uncond, w):
    """공식 forward_with_cfg: eps = eps_u + w (eps_c - eps_u). 앞 C 채널만."""
    C = xt.shape[-1]
    ec = head(xt, t, z_cond)[..., :C]
    eu = head(xt, t, z_uncond)[..., :C]
    return eu + w * (ec - eu)


# ===================================================================== 산술: 파라미터, FLOPs
def block_params(d):
    """timm Block: qkv 3d^2+3d, proj d^2+d, norm 2*2d, fc1 4d^2+4d, fc2 4d^2+d = 12 d^2 + 13 d."""
    return 12 * d * d + 13 * d


def head_params(C, width, z_ch, depth):
    t = 256 * width + width + width * width + width
    cond = z_ch * width + width
    inp = C * width + width
    blk = 2 * width + 2 * (width * width + width) + (width * 3 * width + 3 * width)
    fin = (width * 2 * width + 2 * width) + (width * 2 * C + 2 * C)
    return t + cond + inp + depth * blk + fin


def mar_params(d, enc_depth, dec_depth, seq_len=256, buf=64, C=16, class_num=1000, mlp_depth=3, mlp_width=1024):
    """MAR 전체(공식 models/mar.py 구조) 파라미터 수와 구성 요소별 값."""
    parts = {
        "class_emb": class_num * d, "fake_latent": d, "z_proj": C * d + d, "z_proj_ln": 2 * d,
        "enc_pos": (seq_len + buf) * d, "enc_blocks": enc_depth * block_params(d), "enc_norm": 2 * d,
        "dec_embed": d * d + d, "mask_token": d, "dec_pos": (seq_len + buf) * d,
        "dec_blocks": dec_depth * block_params(d), "dec_norm": 2 * d, "diff_pos": seq_len * d,
    }
    transformer = sum(parts.values())
    head = head_params(C, mlp_width, d, mlp_depth)
    return {"transformer": transformer, "head": head, "total": transformer + head, **parts}


def block_flops(n, d):
    """FLOPs = 2 x MACs: 선형 24 n d^2 + 어텐션 4 n^2 d."""
    return 24 * n * d * d + 4 * n * n * d


def sampling_flops(d, enc_depth, dec_depth, mlp_width, mlp_depth, seq_len=256, num_iter=64, buf=64, C=16,
                   diff_steps=100, cfg=True):
    """MAR 표집 한 장의 FLOPs 근사(선형 층 + 어텐션 행렬 곱만). 스텝마다 인코더는 버퍼 + 알려진 토큰, 디코더는 전체.
    확산 헤드는 예측하는 토큰마다 diff_steps번. cfg면 배치가 2배."""
    f = 2 if cfg else 1
    tr = 0
    for masked, _, n_pred in mask_schedule(seq_len, num_iter):
        n_enc = buf + (seq_len - masked)
        tr += enc_depth * block_flops(n_enc, d) + dec_depth * block_flops(buf + seq_len, d) + 2 * n_enc * d * d
    n_tok = sum(n for _, _, n in mask_schedule(seq_len, num_iter))
    mlp = n_tok * diff_steps * 2 * head_params(C, mlp_width, d, mlp_depth)
    return {"transformer": f * tr, "head": f * mlp, "tokens": n_tok}


def ar_kv_flops(d, depth, seq_len=256):
    """KV 캐시가 있는 인과 AR의 트랜스포머 FLOPs(토큰 i를 처리할 때 키 i개): 선형 24 d^2 + 어텐션 4 i d, 층 depth개."""
    return depth * sum(24 * d * d + 4 * (i + 1) * d for i in range(seq_len))
