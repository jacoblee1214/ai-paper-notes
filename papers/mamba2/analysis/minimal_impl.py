"""Mamba-2 / SSD (arXiv:2405.21060)의 최소 순전파 구현. 학습은 하지 않는다.

텐서 모양: X:(b, T, Hx, P) 입력(값), loga:(b, T, H) 시점별 스칼라 감쇠 a_t의 로그(a_t = exp(loga) in (0, 1]),
B:(b, T, Hb, N), C:(b, T, Hc, N). Hx, Hb, Hc는 H의 약수(1, 그룹 수, H)이며 H개 머리로 반복해 쓴다(원문 §7.2 머리 패턴).
상태 h:(b, H, P, N). 원문 식 (2) h_t = a_t h_{t-1} + B_t x_t, y_t = C_t^T h_t, 식 (3) M_ji = C_j^T a_{j:i} B_i,
식 (16) M = L ∘ (C B^T), L = 1SS(a).

SSD를 세 방식으로 계산한다.
- ssd_linear     : (a) 선형 재귀 (식 2, 8)
- ssd_quadratic  : (b) 2차 형태. 1-반분리 마스크 L과 C·B^T의 곱을 만들어 X에 곱함 (식 16, 어텐션 꼴)
- ssd_chunked    : (c) 청크 분해(원문 §6, Listing 1). 대각 블록은 2차, 비대각 블록은 상태로 전달하는 저랭크
그 위에 Mamba-2 블록(병렬 투영, conv, 추가 정규화)과 작은 LM의 순전파, 파라미터·FLOPs·상태 메모리 산술을 둔다.

아래 "Mamba-1" 절의 함수(_bc, discretize, scan_sequential, selective_matrix, mamba1_block_params)는
mamba/analysis/minimal_impl.py에서 복사했다(77번 구현과 값이 같은지 시험하려는 것이고, 이 폴더가 혼자 돌게 하려고 복사함).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------------------------
# Mamba-1 (mamba/analysis/minimal_impl.py에서 복사. 대각 A의 선택적 SSM)
# ----------------------------------------------------------------------------------------------


def _bc(M):
    """B 또는 C를 (B, L, 1, N) 또는 (1, 1, D, N)으로 편다. 선택적이면 (B, L, N), LTI면 (D, N)."""
    return M[:, :, None, :] if M.dim() == 3 else M[None, None]


def discretize(delta, A, Bm, mode="zoh"):
    """(mamba에서 복사) delta:(B,L,D), A:(D,N) 대각, Bm:(B,L,N). 반환 a, b: (B,L,D,N).
    zoh  : a = exp(ΔA), b = (exp(ΔA) - 1)/A · B.   euler: a = exp(ΔA), b = Δ·B (공식 코드가 쓰는 B 이산화)"""
    dA = delta[..., None] * A
    a = torch.exp(dA)
    if mode == "zoh":
        b = torch.expm1(dA) / A * _bc(Bm)
    elif mode == "euler":
        b = delta[..., None] * _bc(Bm)
    else:
        raise ValueError(mode)
    return a, b


def scan_sequential(u, delta, A, Bm, Cm, mode="zoh", h0=None):
    """(mamba에서 복사) 순차 재귀. 반환 y:(B,L,D), h_last:(B,D,N)."""
    Bsz, L, D = u.shape
    h = torch.zeros(Bsz, D, A.shape[1], dtype=u.dtype) if h0 is None else h0
    ys = []
    for t in range(L):
        sl = slice(t, t + 1)
        a, b = discretize(delta[:, sl], A, Bm[:, sl] if Bm.dim() == 3 else Bm, mode)
        h = a[:, 0] * h + b[:, 0] * u[:, t, :, None]
        ys.append(torch.einsum("bdn,bn->bd", h, Cm[:, t]) if Cm.dim() == 3 else torch.einsum("bdn,dn->bd", h, Cm))
    return torch.stack(ys, 1), h


def selective_matrix(delta, A, Bm, Cm, mode="zoh"):
    """(mamba에서 복사) 선택적 SSM을 y = M u로 쓴 행렬. M[b,d,t,s] = sum_n C_t[n] (prod_{r=s+1..t} a_r[d,n]) b_s[d,n]."""
    a, b = discretize(delta, A, Bm, mode)
    S = torch.cumsum(delta[..., None] * A, 1)
    dec = torch.exp(S[:, :, None] - S[:, None, :])
    if Cm.dim() == 3:
        M = torch.einsum("btn,btsdn,bsdn->bdts", Cm, dec, b)
    else:
        M = torch.einsum("dn,btsdn,bsdn->bdts", Cm, dec, b)
    return M.tril()


def mamba1_block_params(d, E=2, N=16, K=4, R=None):
    """(mamba에서 복사) Mamba-1 블록 하나의 파라미터."""
    R = math.ceil(d / 16) if R is None else R
    ED = E * d
    p = {"in_proj": 2 * ED * d, "out_proj": ED * d, "conv": ED * K + ED, "x_proj": ED * (R + 2 * N),
         "dt_proj": R * ED + ED, "A_log": ED * N, "D": ED}
    p["total"] = sum(p.values())
    return p


# ----------------------------------------------------------------------------------------------
# SSD 핵심: 선형, 2차, 청크
# ----------------------------------------------------------------------------------------------


def expand_heads(t, H):
    """(b, T, G, ...) -> (b, T, H, ...). G | H, 머리 h는 그룹 h // (H/G)를 쓴다(그룹 값 머리 GVA, G = 1이면 MVA의 B·C 공유)."""
    G = t.shape[2]
    assert H % G == 0, (G, H)
    return t if G == H else t.repeat_interleave(H // G, dim=2)


def _prep(X, loga, B, C):
    H = loga.shape[2]
    return expand_heads(X, H), expand_heads(B, H), expand_heads(C, H), H


def ssd_linear(X, loga, B, C, h0=None):
    """(a) 선형 재귀. h_t = a_t h_{t-1} + x_t ⊗ B_t, y_t = h_t · C_t. 반환 y:(b,T,H,P), h_T:(b,H,P,N). loga = -inf(a = 0) 가능."""
    X, B, C, H = _prep(X, loga, B, C)
    b, T, _, P = X.shape
    N = B.shape[-1]
    h = X.new_zeros(b, H, P, N) if h0 is None else h0
    a = torch.exp(loga)
    ys = []
    for t in range(T):
        h = a[:, t, :, None, None] * h + X[:, t, :, :, None] * B[:, t, :, None, :]
        ys.append(torch.einsum("bhpn,bhn->bhp", h, C[:, t]))
    return torch.stack(ys, 1), h


def segsum(x):
    """안정한 구간합. x:(..., T) -> out[..., j, i] = sum_{k=i+1..j} x_k (j >= i), 그 밖은 -inf. exp(segsum(log a))는 1-반분리 행렬 L.
    더하기만 쓰므로 x에 -inf(a = 0)가 있어도 NaN이 없다(공식 ssd_minimal.py의 segsum과 같은 방식)."""
    T = x.size(-1)
    xe = x.unsqueeze(-1).expand(*x.shape, T)  # [..., k, i] = x_k
    xe = xe.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool), diagonal=-1), 0)
    cs = torch.cumsum(xe, dim=-2)
    return cs.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool), diagonal=0), -torch.inf)


def segsum_naive(x):
    """원문 Listing 1의 구간합: 누적합의 차 cs_j - cs_i. 수식은 같지만 누적합이 크면 float32에서 상쇄 오차가 생기고 a = 0이면 NaN."""
    T = x.size(-1)
    cs = torch.cumsum(x, dim=-1)
    out = cs[..., :, None] - cs[..., None, :]
    return out.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool), diagonal=0), -torch.inf)


def semiseparable_mask(loga):
    """L = 1SS(a): L[b,h,j,i] = a_{j:i} = prod_{k=i+1..j} a_k (j >= i), 대각 1. loga:(b,T,H) -> (b,H,T,T)."""
    return torch.exp(segsum(loga.transpose(1, 2)))


def ssd_matrix(loga, B, C):
    """원문 식 (16): M = L ∘ (C B^T). 반환 (b, H, T, T)."""
    H = loga.shape[2]
    B, C = expand_heads(B, H), expand_heads(C, H)
    G = torch.einsum("bjhn,bihn->bhji", C, B)
    return semiseparable_mask(loga) * G


def ssd_quadratic(X, loga, B, C, h0=None):
    """(b) 2차 형태. y = M X, M = L ∘ (C B^T). 최종 상태도 같이 돌려준다(h_T = sum_i a_{T-1:i} x_i ⊗ B_i). h0가 있으면 초기 상태의 기여를 더한다."""
    X, B, C, H = _prep(X, loga, B, C)
    M = ssd_matrix(loga, B, C)
    y = torch.einsum("bhji,bihp->bjhp", M, X)
    L_last = semiseparable_mask(loga)[:, :, -1, :]  # (b, H, T)
    hT = torch.einsum("bhi,bihp,bihn->bhpn", L_last, X, B)
    if h0 is not None:
        d = torch.exp(torch.cumsum(loga, 1))  # (b, T, H): a_{t:-1}
        y = y + torch.einsum("bth,bhpn,bthn->bthp", d, h0, C)
        hT = hT + d[:, -1, :, None, None] * h0
    return y, hT


def ssd_chunked(X, loga, B, C, chunk=8, h0=None, naive_segsum=False, return_parts=False):
    """(c) 청크 분해(원문 Listing 1). 대각 블록은 2차 형태, 비대각 블록은 (오른쪽 B 인자, 가운데 A 인자, 왼쪽 C 인자)로 상태를 거쳐 계산.
    T가 chunk의 배수가 아니면 끝에 (x = 0, B = 0, C = 0, a = 1)을 붙여 계산하고 자른다(최종 상태는 그대로)."""
    X, B, C, H = _prep(X, loga, B, C)
    b, T0, _, P = X.shape
    N = B.shape[-1]
    pad = (-T0) % chunk
    if pad:
        X, B, C = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (X, B, C))
        loga = F.pad(loga, (0, 0, 0, pad))
    T = T0 + pad
    c = T // chunk
    seg = segsum_naive if naive_segsum else segsum
    rs = lambda t: t.reshape(b, c, chunk, *t.shape[2:])
    Xc, Bc, Cc = rs(X), rs(B), rs(C)
    A = rs(loga).permute(0, 3, 1, 2)  # (b, H, c, l)
    A_cs = torch.cumsum(A, dim=-1)
    # 1. 대각 블록: 청크 안 입력 -> 청크 안 출력 (초기 상태 0)
    L = torch.exp(seg(A))
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", Cc, Bc, L, Xc)
    # 2. 청크 끝 상태(초기 상태 0 가정). 오른쪽 B 인자
    decay_states = torch.exp(A_cs[..., -1:] - A_cs)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", Bc, decay_states, Xc)
    # 3. 청크 사이 재귀(가운데 A 인자). 청크 경계의 실제 상태
    init = torch.zeros_like(states[:, :1]) if h0 is None else h0[:, None]
    states = torch.cat([init, states], dim=1)
    decay_chunk = torch.exp(seg(F.pad(A_cs[..., -1], (1, 0))))
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states, final = new_states[:, :-1], new_states[:, -1]
    # 4. 상태 -> 출력(왼쪽 C 인자)
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", Cc, states, torch.exp(A_cs))
    y = (Y_diag + Y_off).reshape(b, T, H, P)[:, :T0]
    if return_parts:
        return y, final, Y_diag.reshape(b, T, H, P)[:, :T0], Y_off.reshape(b, T, H, P)[:, :T0]
    return y, final


def causal_linear_attention(Q, K, V):
    """a_t = 1일 때의 SSD = 인과 선형 어텐션(Katharopoulos): y_t = Q_t · cumsum(K^T V)_t. Q,K:(b,T,H,N), V:(b,T,H,P) -> (b,T,H,P)."""
    S = torch.cumsum(torch.einsum("bthn,bthp->bthpn", K, V), dim=1)
    return torch.einsum("bthpn,bthn->bthp", S, Q)


def semiseparable_order(M, tol=1e-9):
    """정의 3.1의 순서 N: 대각 포함 아래삼각 안의 모든 부분행렬의 랭크 최댓값. 극대 부분행렬 M[j:, :j+1]만 보면 충분하다. M:(T,T) float64."""
    T = M.shape[0]
    r = 0
    for j in range(T):
        blk = M[j:, : j + 1]
        r = max(r, int(torch.linalg.matrix_rank(blk, rtol=tol)))
    return r


def sss_matrix(A, B, C):
    """일반(비스칼라) SSS 표현 M_ji = C_j^T A_j ... A_{i+1} B_i (식 4). A:(T,N,N), B:(T,N), C:(T,N). 정의 3.2의 N-SSS."""
    T = B.shape[0]
    M = torch.zeros(T, T, dtype=B.dtype)
    for i in range(T):
        v = B[i]
        M[i, i] = C[i] @ v
        for j in range(i + 1, T):
            v = A[j] @ v
            M[j, i] = C[j] @ v
    return M


# ----------------------------------------------------------------------------------------------
# 머리 패턴 (원문 §7.2, 식 17-20)
# ----------------------------------------------------------------------------------------------


def head_pattern(name, H, G=1):
    """(X 머리 수, B 머리 수, C 머리 수). MIS(= MVA, Mamba-1·2의 기본), MCS(= MQA), MES(= MKA), MHS(= MHA), MSS(Table 5의 A만 머리), GIS(그룹 G)."""
    return {"MIS": (H, 1, 1), "MCS": (1, 1, H), "MES": (1, H, 1), "MHS": (H, H, H), "MSS": (1, 1, 1), "GIS": (H, G, G)}[name]


# ----------------------------------------------------------------------------------------------
# Mamba-2 블록 (그림 6, §7.1). 공식 코드 modules/mamba2.py의 구성: in_proj -> [z, x, B, C, dt], conv(x, B, C) + SiLU,
# dt = softplus(dt + bias), A = -exp(A_log)(머리당 스칼라), SSD, D·x, 게이트 후 RMSNorm, out_proj
# ----------------------------------------------------------------------------------------------


class GatedRMSNorm(nn.Module):
    """norm(y · silu(z)). 공식 코드 RMSNormGated(norm_before_gate = False)와 같은 순서: 게이트를 먼저 곱한 뒤 정규화. group_size 단위로 정규화."""

    def __init__(self, d, groups=1, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.groups, self.eps = groups, eps

    def forward(self, y, z):
        y = y * F.silu(z)
        shp = y.shape
        yg = y.reshape(*shp[:-1], self.groups, shp[-1] // self.groups)
        yg = yg * torch.rsqrt(yg.pow(2).mean(-1, keepdim=True) + self.eps)
        return yg.reshape(shp) * self.weight


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Mamba2Block(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, headdim=16, ngroups=1, chunk=8, hx=None, hb=None, hc=None,
                 dt_min=1e-3, dt_max=0.1, dt_init_floor=1e-4, A_init_range=(1, 16), algo="chunked", disc="euler", extra_norm=True):
        super().__init__()
        self.d_model, self.N, self.K, self.P = d_model, d_state, d_conv, headdim
        self.d_inner = expand * d_model
        assert self.d_inner % headdim == 0
        self.H = self.d_inner // headdim
        self.hx = self.H if hx is None else hx
        self.hb = ngroups if hb is None else hb
        self.hc = ngroups if hc is None else hc
        self.ngroups, self.chunk, self.algo, self.disc, self.extra_norm = ngroups, chunk, algo, disc, extra_norm
        H, P, N = self.H, headdim, d_state
        self.sizes = [self.d_inner, self.hx * P, self.hb * N, self.hc * N, H]  # [z, x, B, C, dt]
        self.in_proj = nn.Linear(d_model, sum(self.sizes), bias=False)
        self.conv_dim = self.hx * P + (self.hb + self.hc) * N
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, d_conv, groups=self.conv_dim, padding=d_conv - 1, bias=True)
        dt = torch.exp(torch.rand(H) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=dt_init_floor)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.empty(H).uniform_(*A_init_range)))
        self.D = nn.Parameter(torch.ones(H))
        if extra_norm:
            self.norm = GatedRMSNorm(self.d_inner, groups=ngroups)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def _ssm(self, x, B, C, dt_raw, h0=None):
        """x:(b,T,hx*P), B:(b,T,hb*N), C:(b,T,hc*N), dt_raw:(b,T,H) -> y:(b,T,H*P), 최종 상태."""
        b, T, _ = x.shape
        H, P, N = self.H, self.P, self.N
        x = x.reshape(b, T, self.hx, P)
        B, C = B.reshape(b, T, self.hb, N), C.reshape(b, T, self.hc, N)
        dt = F.softplus(dt_raw + self.dt_bias)
        A = -torch.exp(self.A_log)
        loga = dt * A  # log a_t = Δ_t A (ZOH의 Ā와 같음)
        # B̄: 'euler'는 Δ·B(공식 코드), 'zoh'는 (exp(ΔA) - 1)/A · B. 둘 다 머리별 스칼라라서 x에 곱해 SSD에 넣는다.
        scale = dt if self.disc == "euler" else torch.expm1(loga) / A
        xh = expand_heads(x, H)
        fn = {"linear": lambda *a: ssd_linear(*a, h0=h0), "quadratic": lambda *a: ssd_quadratic(*a, h0=h0),
              "chunked": lambda *a: ssd_chunked(*a, chunk=self.chunk, h0=h0)}[self.algo]
        y, hT = fn(xh * scale[..., None], loga, B, C)
        y = y + self.D[None, None, :, None] * xh
        return y.reshape(b, T, H * P), hT

    def forward(self, u):
        b, T, _ = u.shape
        z, x, B, C, dt = torch.split(self.in_proj(u), self.sizes, dim=-1)
        xBC = torch.cat([x, B, C], -1)
        xBC = F.silu(self.conv1d(xBC.transpose(1, 2))[..., :T].transpose(1, 2))
        x, B, C = torch.split(xBC, [self.hx * self.P, self.hb * self.N, self.hc * self.N], dim=-1)
        y, _ = self._ssm(x, B, C, dt)
        y = self.norm(y, z) if self.extra_norm else y * F.silu(z)
        return self.out_proj(y)

    def init_cache(self, batch):
        return {"conv": torch.zeros(batch, self.conv_dim, self.K), "ssm": torch.zeros(batch, self.H, self.P, self.N)}

    def step(self, u, cache):
        """토큰 하나. u:(b, d_model). 순환 갱신(공식 코드 step과 같은 순서). 반환 (out:(b,d), cache)."""
        z, x, B, C, dt = torch.split(self.in_proj(u), self.sizes, dim=-1)
        xBC = torch.cat([x, B, C], -1)
        cs = torch.cat([cache["conv"][:, :, 1:], xBC[:, :, None]], -1)
        xBC = F.silu((cs * self.conv1d.weight[:, 0]).sum(-1) + self.conv1d.bias)
        x, B, C = torch.split(xBC, [self.hx * self.P, self.hb * self.N, self.hc * self.N], dim=-1)
        y, hT = self._ssm(x[:, None], B[:, None], C[:, None], dt[:, None], h0=cache["ssm"])
        y = y[:, 0]
        y = self.norm(y, z) if self.extra_norm else y * F.silu(z)
        return self.out_proj(y), {"conv": cs, "ssm": hT}


class Mamba2LM(nn.Module):
    """RMSNorm 사전 정규화 + 잔차, 묶은 임베딩. d_model은 작게(<= 256)."""

    def __init__(self, vocab, d_model, n_layer, **blk):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([Mamba2Block(d_model, **blk) for _ in range(n_layer)])
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layer)])
        self.norm_f = RMSNorm(d_model)

    def forward(self, ids):
        h = self.emb(ids)
        for n, l in zip(self.norms, self.layers):
            h = h + l(n(h))
        return self.norm_f(h) @ self.emb.weight.T

    def step(self, ids, caches):
        h = self.emb(ids)
        new = []
        for n, l, c in zip(self.norms, self.layers, caches):
            o, c = l.step(n(h), c)
            h = h + o
            new.append(c)
        return self.norm_f(h) @ self.emb.weight.T, new


# ----------------------------------------------------------------------------------------------
# 산술: 파라미터, FLOPs, 상태 메모리
# ----------------------------------------------------------------------------------------------


def mamba2_block_params(d, E=2, N=128, P=64, K=4, G=1, hx=None, hb=None, hc=None, extra_norm=True):
    """Mamba-2 블록 하나. in_proj d·(d_inner + hx·P + hb·N + hc·N + H) (z, x, B, C, dt), conv(x, B, C) 깊이별, dt_bias·A_log·D 각 H, 게이트 후 norm d_inner, out_proj."""
    di = E * d
    H = di // P
    hx = H if hx is None else hx
    hb = G if hb is None else hb
    hc = G if hc is None else hc
    cd = hx * P + (hb + hc) * N
    p = {"in_proj": d * (di + hx * P + (hb + hc) * N + H), "conv": cd * K + cd, "dt_bias": H, "A_log": H, "D": H,
         "norm": di if extra_norm else 0, "out_proj": di * d}
    p["total"] = sum(p.values())
    return p


def mamba2_lm_params(vocab, d, n_layer, **kw):
    """블록 n_layer개 + 층마다 RMSNorm d + 최종 norm d + 묶은 임베딩 vocab·d."""
    return vocab * d + n_layer * (mamba2_block_params(d, **kw)["total"] + d) + d


def mamba2_state_elems(d, n_layer, E=2, N=128, K=4, G=1, P=64):
    """추론 상태 원소 수(길이와 무관). 층마다 SSM 상태 d_inner·N(= H·P·N) + conv 상태 conv_dim·K."""
    di = E * d
    return n_layer * (di * N + (di + 2 * G * N) * K)


def mamba1_state_elems(d, n_layer, E=2, N=16, K=4):
    return n_layer * E * d * (N + K)


def kv_cache_elems(d, n_layer, L):
    """표준 Transformer(MHA)의 KV 캐시 원소 수."""
    return 2 * n_layer * L * d


def ssd_flops(T, Q, N, P):
    """머리 하나, 길이 T의 SSD 청크 알고리즘 FLOPs(곱셈-덧셈 = 2). 항: 대각 블록 (C B^T) 2Q²N + 마스크 Q² + (M X) 2Q²P, 청크 상태 2NQP,
    청크 사이 상태 재귀 2NP, 왼쪽 인자 2QNP를 청크 T/Q개 합한 것. 감쇠 스칼라 곱 같은 원소별 항은 뺐다."""
    c = T / Q
    parts = {"diag": c * (2 * Q * Q * N + Q * Q + 2 * Q * Q * P), "states": c * 2 * N * Q * P, "center": c * 2 * N * P,
             "left": c * 2 * Q * N * P}
    parts["total"] = sum(parts.values())
    return parts


def recurrence_flops(T, N, P):
    """순차 재귀 한 머리: h = a h + x ⊗ B (곱 2, 합 1 = 3NP) + y = C·h (2NP) = 5NP를 토큰마다."""
    return 5 * N * P * T


def quadratic_flops(T, N, P):
    """2차 형태 한 머리(전체 T×T를 만들 때): C B^T 2T²N + 마스크 T² + M X 2T²P."""
    return 2 * T * T * N + T * T + 2 * T * T * P
