"""Mamba (arXiv:2312.00752)의 선택적 SSM(S6)과 Mamba 블록의 최소 순전파 구현. 학습은 하지 않는다.

텐서 모양은 u:(B, L, D) 채널 D, 상태 크기 N, 이산 매개변수 a, bu:(B, L, D, N)으로 통일한다.
(원문 식 번호) ZOH 이산화 식 (4), S4 재귀 (2)·합성곱 (3), Algorithm 1·2, Theorem 1 식 (5).

구성
- discretize           : ZOH (식 4) 또는 Euler B 근사(공식 코드 참조 구현이 쓰는 형태)
- scan_sequential      : (a) 순차 재귀. 시점마다 이산화해 O(BDN) 메모리만 쓴다(융합 커널의 흉내).
- scan_associative     : (b) 결합 스캔(Hillis-Steele 배가). (a_t, b_t) 연산자의 결합법칙을 쓴다.
- scan_chunked         : (b') 청크 방식. 청크 안은 결합 스캔, 청크 사이는 순차로 상태를 넘긴다.
- lti_kernel, causal_conv_*: (c) LTI(S4)의 합성곱 모드 식 (3).
- selective_matrix     : 선택적일 때 시점마다 달라지는 커널을 L×L 행렬로 펼친 형태(반분리 행렬).
- MambaBlock, MambaLM  : 입력 투영, 짧은 인과 conv, SiLU, S6, 게이트, 출력 투영. 순차 step도 있다.
- 산술: block_params, lm_params, block_flops_per_token, ssm_state_elems, kv_cache_elems, scan_hbm_elems
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------------
# 이산화
# ----------------------------------------------------------------------------------------------


def _bc(M):
    """B 또는 C를 (B, L, 1, N) 또는 (1, 1, D, N)으로 편다. 선택적이면 (B, L, N), LTI면 (D, N)."""
    return M[:, :, None, :] if M.dim() == 3 else M[None, None]


def discretize(delta, A, Bm, mode="zoh"):
    """식 (4). delta:(B,L,D), A:(D,N) 대각, Bm:(B,L,N) 또는 (D,N). 반환 a, b: (B,L,D,N).

    zoh  : a = exp(ΔA), b = (ΔA)^-1 (exp(ΔA) - I) · ΔB = (exp(ΔA) - 1)/A · B  (대각이라 원소별. expm1로 안정화)
    euler: a = exp(ΔA), b = Δ·B  (공식 코드 selective_scan_ref가 쓰는 B 이산화. 정적 대조 D1)
    """
    dA = delta[..., None] * A  # (B, L, D, N)
    a = torch.exp(dA)
    if mode == "zoh":
        b = torch.expm1(dA) / A * _bc(Bm)
    elif mode == "euler":
        b = delta[..., None] * _bc(Bm)
    else:
        raise ValueError(mode)
    return a, b


# ----------------------------------------------------------------------------------------------
# 스캔 세 가지: h_t = a_t * h_{t-1} + b_t * u_t,  y_t = C_t · h_t
# ----------------------------------------------------------------------------------------------


def _readout(h, Cm):
    """h:(B,L,D,N) -> y:(B,L,D)."""
    return torch.einsum("bldn,bln->bld", h, Cm) if Cm.dim() == 3 else torch.einsum("bldn,dn->bld", h, Cm)


def scan_sequential(u, delta, A, Bm, Cm, mode="zoh", h0=None):
    """(a) 순차 재귀. 시점마다 (B,1,D,N)만 만들고 전체 (B,L,D,N)은 만들지 않는다. 반환 y:(B,L,D), h_last:(B,D,N)."""
    Bsz, L, D = u.shape
    h = torch.zeros(Bsz, D, A.shape[1], dtype=u.dtype) if h0 is None else h0
    ys = []
    for t in range(L):
        sl = slice(t, t + 1)
        a, b = discretize(delta[:, sl], A, Bm[:, sl] if Bm.dim() == 3 else Bm, mode)
        h = a[:, 0] * h + b[:, 0] * u[:, t, :, None]
        ys.append(torch.einsum("bdn,bn->bd", h, Cm[:, t]) if Cm.dim() == 3 else torch.einsum("bdn,dn->bd", h, Cm))
    return torch.stack(ys, 1), h


def _doubling(a, bu):
    """Hillis-Steele 배가: (A_t, B_t)를 길이 k 앞 구간과 결합하며 k = 1, 2, 4, ...
    결합 연산자 (a1, b1) ∘ (a2, b2) = (a1 a2, a2 b1 + b2) (구간 1이 앞, 구간 2가 뒤). 반환 (누적 곱, 영 초기 상태의 h)."""
    A, H = a, bu
    L = a.shape[1]
    k = 1
    while k < L:
        H = torch.cat([H[:, :k], H[:, k:] + A[:, k:] * H[:, :-k]], 1)
        A = torch.cat([A[:, :k], A[:, k:] * A[:, :-k]], 1)
        k *= 2
    return A, H


def scan_associative(u, delta, A, Bm, Cm, mode="zoh"):
    """(b) 결합 스캔. 모든 시점의 a, b를 한꺼번에 만든 뒤 log2 L 단계로 푼다. 반환 y, h_last."""
    a, b = discretize(delta, A, Bm, mode)
    _, H = _doubling(a, b * u[..., None])
    return _readout(H, Cm), H[:, -1]


def scan_chunked(u, delta, A, Bm, Cm, mode="zoh", chunk=16):
    """(b') 청크 스캔. 청크마다 영 초기 상태로 결합 스캔을 하고, 청크 끝 상태를 다음 청크에 h = H_local + Acum · h_prev로 보정한다."""
    a, b = discretize(delta, A, Bm, mode)
    bu = b * u[..., None]
    L = u.shape[1]
    outs, carry = [], None
    for s in range(0, L, chunk):
        Acum, H = _doubling(a[:, s : s + chunk], bu[:, s : s + chunk])
        if carry is not None:
            H = H + Acum * carry[:, None]
        carry = H[:, -1]
        outs.append(H)
    H = torch.cat(outs, 1)
    return _readout(H, Cm), H[:, -1]


def selective_scan(u, delta, A, Bm, Cm, D=None, z=None, scan="sequential", mode="zoh", **kw):
    """Algorithm 2의 전체: 이산화 -> 스캔 -> 건너뜀 D·u -> 게이트 silu(z). 공식 코드의 selective_scan_ref와 같은 후처리."""
    fn = {"sequential": scan_sequential, "associative": scan_associative, "chunked": scan_chunked}[scan]
    y, h = fn(u, delta, A, Bm, Cm, mode=mode, **kw)
    if D is not None:
        y = y + u * D
    if z is not None:
        y = y * F.silu(z)
    return y, h


# ----------------------------------------------------------------------------------------------
# (c) LTI 합성곱 모드와 선택적일 때의 시점별 커널
# ----------------------------------------------------------------------------------------------


def lti_kernel(a, b, Cm, L):
    """식 (3a): K_k = C A^k B (대각이라 원소별). a, b, Cm:(D,N) -> K:(D,L)."""
    pw = a[..., None] ** torch.arange(L, dtype=a.dtype)  # (D, N, L)
    return torch.einsum("dn,dnl,dn->dl", Cm, pw, b)


def causal_conv_direct(u, K):
    """y_t = sum_{k<=t} K_k u_{t-k}. u:(B,L,D), K:(D,L)."""
    L = u.shape[1]
    return torch.stack([sum(K[:, k] * u[:, t - k] for k in range(t + 1)) for t in range(L)], 1)


def causal_conv_fft(u, K):
    """식 (3b)를 FFT로: O(L log L). u:(B,L,D), K:(D,L)."""
    L = u.shape[1]
    n = 2 * L
    Uf = torch.fft.rfft(u.transpose(1, 2), n=n)
    Kf = torch.fft.rfft(K, n=n)
    return torch.fft.irfft(Uf * Kf, n=n)[..., :L].transpose(1, 2)


def lti_ssm(u, delta, A, Bm, Cm, mode="zoh", via="recurrence"):
    """S4(Algorithm 1). delta:(D,), A, Bm, Cm:(D,N). via = recurrence | conv_direct | conv_fft."""
    Bsz, L, D = u.shape
    if via == "recurrence":
        d = delta[None, None].expand(Bsz, L, D)
        return scan_sequential(u, d, A, Bm, Cm, mode)[0]
    a, b = discretize(delta[None, None], A, Bm, mode)
    K = lti_kernel(a[0, 0], b[0, 0], Cm, L)
    return causal_conv_direct(u, K) if via == "conv_direct" else causal_conv_fft(u, K)


def selective_matrix(delta, A, Bm, Cm, mode="zoh"):
    """선택적 SSM을 y = M u로 쓴 행렬. M[b,d,t,s] = sum_n C_t[n] (prod_{r=s+1..t} a_r[d,n]) b_s[d,n] (s <= t).
    시점 t마다 커널이 달라 합성곱(M이 t-s만의 함수)이 아니다. 누적 로그로 곱을 만들어 안정하다(ΔA <= 0)."""
    a, b = discretize(delta, A, Bm, mode)
    S = torch.cumsum(delta[..., None] * A, 1)  # (B, L, D, N), log of prod a_{1..t}
    dec = torch.exp(S[:, :, None] - S[:, None, :])  # (B, t, s, D, N) = prod_{r=s+1..t} a_r
    if Cm.dim() == 3:
        M = torch.einsum("btn,btsdn,bsdn->bdts", Cm, dec, b)
    else:
        M = torch.einsum("dn,btsdn,bsdn->bdts", Cm, dec, b)
    return M.tril()


# ----------------------------------------------------------------------------------------------
# Mamba 블록 (Fig. 3, §3.4). 공식 코드의 Mamba 모듈과 같은 구성: in_proj(2ED), 깊이별 conv(K=4), x_proj, dt_proj, A_log, D, out_proj
# ----------------------------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank="auto", dt_min=1e-3, dt_max=0.1, dt_init_floor=1e-4,
                 scan="sequential", disc="zoh"):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.scan, self.disc = scan, disc
        E = self.d_inner
        self.in_proj = nn.Linear(d_model, 2 * E, bias=False)
        self.conv1d = nn.Conv1d(E, E, d_conv, groups=E, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(E, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, E, bias=True)
        bound = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -bound, bound)
        dt = torch.exp(torch.rand(E) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # softplus의 역함수: softplus(bias) = dt in [dt_min, dt_max]
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(E, 1))  # S4D-Real: A = -(n+1)
        self.D = nn.Parameter(torch.ones(E))
        self.out_proj = nn.Linear(E, d_model, bias=False)

    def forward(self, h):
        """h:(B,L,D) -> (B,L,D). 전체 시퀀스를 한 번에."""
        L = h.shape[1]
        x, z = self.in_proj(h).chunk(2, -1)  # (B, L, E) 둘
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :L].transpose(1, 2))
        dt, Bm, Cm = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], -1)
        delta = F.softplus(self.dt_proj(dt))  # bias 포함: Δ = softplus(Parameter + s_Δ(x)) (Algorithm 2 줄 4)
        A = -torch.exp(self.A_log)
        y, _ = selective_scan(x, delta, A, Bm, Cm, D=self.D, z=z, scan=self.scan, mode=self.disc)
        return self.out_proj(y)

    def init_cache(self, batch):
        """추론 상태. 길이와 무관: conv 상태 (B, E, K) + SSM 상태 (B, E, N)."""
        E = self.d_inner
        return torch.zeros(batch, E, self.d_conv), torch.zeros(batch, E, self.d_state)

    def step(self, h, cache):
        """토큰 하나. h:(B,D) -> (B,D). 캐시를 제자리 갱신한다. forward와 같은 값을 내야 한다."""
        conv_state, ssm_state = cache
        x, z = self.in_proj(h).chunk(2, -1)
        conv_state.copy_(torch.roll(conv_state, -1, -1))
        conv_state[:, :, -1] = x
        x = F.silu((conv_state * self.conv1d.weight[:, 0]).sum(-1) + self.conv1d.bias)
        dt, Bm, Cm = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], -1)
        delta = F.softplus(self.dt_proj(dt))  # (B, E)
        A = -torch.exp(self.A_log)
        a, b = discretize(delta[:, None], A, Bm[:, None], self.disc)
        ssm_state.copy_(a[:, 0] * ssm_state + b[:, 0] * x[..., None])
        y = torch.einsum("bdn,bn->bd", ssm_state, Cm) + self.D * x
        return self.out_proj(y * F.silu(z))


class MambaLM(nn.Module):
    """사전 정규화 + 잔차로 블록을 쌓고 입력·출력 임베딩을 묶은 작은 LM. 공식 모델의 구성(RMSNorm, tied embedding)을 따른다."""

    def __init__(self, vocab, d_model, n_layer, **blk):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.norms = nn.ModuleList(RMSNorm(d_model) for _ in range(n_layer))
        self.blocks = nn.ModuleList(MambaBlock(d_model, **blk) for _ in range(n_layer))
        self.norm_f = RMSNorm(d_model)

    def forward(self, ids):
        h = self.emb(ids)
        for n, blk in zip(self.norms, self.blocks):
            h = h + blk(n(h))
        return self.norm_f(h) @ self.emb.weight.T

    def step(self, ids, caches):
        h = self.emb(ids)
        for n, blk, c in zip(self.norms, self.blocks, caches):
            h = h + blk.step(n(h), c)
        return self.norm_f(h) @ self.emb.weight.T


# ----------------------------------------------------------------------------------------------
# 산술: 파라미터 수, FLOPs, 추론 상태 메모리, HBM 원소 이동
# ----------------------------------------------------------------------------------------------


def block_params(d, E=2, N=16, K=4, R=None):
    """Mamba 블록 하나. 반환 dict. 원문 §3.4의 '3ED²'는 'linear'의 지배항 in_proj 2ED² + out_proj ED²."""
    R = math.ceil(d / 16) if R is None else R
    ED = E * d
    p = {
        "in_proj": 2 * ED * d,
        "out_proj": ED * d,
        "conv": ED * K + ED,
        "x_proj": ED * (R + 2 * N),
        "dt_proj": R * ED + ED,
        "A_log": ED * N,
        "D": ED,
    }
    p["total"] = sum(p.values())
    return p


def lm_params(vocab, d, n_layer, **kw):
    """블록 n_layer개 + 층마다 RMSNorm d + 최종 norm d + 묶은 임베딩 vocab·d."""
    return vocab * d + n_layer * (block_params(d, **kw)["total"] + d) + d


def block_flops_per_token(d, E=2, N=16, K=4, R=None):
    """토큰 하나, 블록 하나의 순전파 FLOPs(곱셈-덧셈 = 2). 행렬곱 + conv + 스캔. SiLU, softplus, norm 같은 원소별 비선형은 제외.
    스캔은 (d, n) 쌍마다: ΔA 1, exp 1, Δ·B·u 2, 재귀 2(a·h, +b), C·h 2 = 8 (exp를 1로 센다)."""
    R = math.ceil(d / 16) if R is None else R
    ED = E * d
    matmul = 2 * (2 * ED * d + ED * (R + 2 * N) + R * ED + ED * d)
    return {"matmul": matmul, "conv": 2 * ED * K, "scan": 8 * ED * N, "total": matmul + 2 * ED * K + 8 * ED * N}


def ssm_state_elems(d, n_layer, E=2, N=16, K=4):
    """추론 상태 원소 수(길이와 무관). 층마다 SSM 상태 E·d·N + conv 상태 E·d·K."""
    return n_layer * E * d * (N + K)


def kv_cache_elems(d, n_layer, L):
    """표준 Transformer(MHA)의 KV 캐시 원소 수: 층마다 K, V 각 L·d."""
    return 2 * n_layer * L * d


def scan_hbm_elems(Bsz, L, D, N, fused):
    """선택적 스캔 한 층의 HBM 원소 이동(읽기+쓰기) 모형. §3.3.2의 서술을 세는 모형이지 커널 측정이 아니다.
    fused: 입력 u, Δ, B, C(그리고 A)를 읽고 y만 쓴다.
    unfused: a, b·u를 (B,L,D,N)으로 만들어 쓰고(2), 스캔이 읽고(2) h를 쓰고(1), 출력 단계가 h를 읽는다(1) + 입출력."""
    io = 2 * Bsz * L * D + 2 * Bsz * L * N + D * N + Bsz * L * D
    return io if fused else io + 6 * Bsz * L * D * N
