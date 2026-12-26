"""Video Diffusion Models(Ho 외 2022)의 최소 구현. 학습·가중치·영상 데이터·표본 평균(몬테카를로) 없음. PyTorch float64, CPU.

두 부분을 확인한다. 식 번호는 arXiv:2204.03458v2 기준.
  1. 공간–시간 분해 블록 (3절, 그림 1): 1x3x3 합성곱, 공간 attention(프레임이 배치 축), 시간 attention(공간 위치가 배치 축),
     시간 attention을 끄는 모드(주의 행렬 = 단위행렬, 4.3.1의 영상·이미지 공동 학습), 상대 위치 임베딩(Shaw 외 방식의 키 항),
     영상 프레임 뒤에 독립 이미지 프레임을 붙이는 블록 대각 마스크, 계산량(점수 행렬 항목 수) 산술.
  2. 재구성 유도(reconstruction guidance, 3.1절 식 7, 8): 데이터가 가우스 N(0, C)이면 E[x|z], x̂a(z), 사후 공분산,
     정확한 조건부 평균 E[xb|z, xa]가 모두 닫힌 식이라 식 7이 어떤 근사인지 닫힌 식으로 비교한다.
무작위 초기화는 시드 고정, 모듈 크기는 차원 <= 16, 길이 <= 16이다.
"""
import math

import torch
import torch.nn.functional as Fn

DTYPE = torch.float64


def T(x):
    return torch.as_tensor(x, dtype=DTYPE)


# ======================================================================================
# 1. 공간–시간 분해 블록
# ======================================================================================
class Attn(torch.nn.Module):
    """다중 헤드 self-attention. x: (N, L, C).

    identity=True 이면 주의 행렬을 단위행렬로 고정한다(각 query가 같은 위치의 key에만 맞음).
    이때 출력은 out(v(x))이고 점수 행렬을 계산하지 않는다.
    max_rel 이 있으면 점수에 q_i . a_{clip(j-i)} 항(상대 위치 임베딩의 키 항)을 더한다.
    """

    def __init__(self, dim, heads, seed, max_rel=None, rel_scale=1.0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.h, self.dh, self.max_rel = heads, dim // heads, max_rel
        s = dim ** -0.5
        for n in ("wq", "wk", "wv", "wo"):
            setattr(self, n, torch.nn.Parameter(torch.randn(dim, dim, generator=g, dtype=DTYPE) * s, requires_grad=False))
        if max_rel is not None:
            self.rel = torch.nn.Parameter(
                torch.randn(2 * max_rel + 1, self.dh, generator=g, dtype=DTYPE) * rel_scale, requires_grad=False)
        self.last_score_entries = 0

    def forward(self, x, bias=None, identity=False):
        N, L, C = x.shape
        v = (x @ self.wv).view(N, L, self.h, self.dh).transpose(1, 2)
        if identity:
            self.last_score_entries = 0
            w = torch.eye(L, dtype=DTYPE).expand(N, self.h, L, L)
        else:
            q = (x @ self.wq).view(N, L, self.h, self.dh).transpose(1, 2)
            k = (x @ self.wk).view(N, L, self.h, self.dh).transpose(1, 2)
            s = q @ k.transpose(-1, -2)
            if self.max_rel is not None:
                i = torch.arange(L)
                idx = (i[None, :] - i[:, None]).clamp(-self.max_rel, self.max_rel) + self.max_rel  # (i, j) -> j - i
                s = s + torch.einsum("nhid,ijd->nhij", q, self.rel[idx])
            s = s / math.sqrt(self.dh)
            if bias is not None:
                s = s + bias
            self.last_score_entries = s.numel()
            w = torch.softmax(s, dim=-1)
        return (w @ v).transpose(1, 2).reshape(N, L, C) @ self.wo


class STBlock(torch.nn.Module):
    """x: (B, F, H, W, C) -> 같은 모양. 합성곱 -> 공간 attention -> 시간 attention (각각 잔차).

    합성곱은 프레임마다 3x3 (= 1x3x3 3D 합성곱). 공간 attention의 배치 축은 B*F, 시간 attention의 배치 축은 B*H*W.
    temporal: 'full'(프레임 전체), 'off'(주의 행렬 = 단위행렬, 이미지 모드), 또는 (F, F) 덧셈 마스크.
    """

    def __init__(self, dim=16, heads=2, seed=0, max_rel=None):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.dim = dim
        self.conv_w = torch.nn.Parameter(torch.randn(dim, dim, 3, 3, generator=g, dtype=DTYPE) * (9 * dim) ** -0.5,
                                         requires_grad=False)
        self.conv_b = torch.nn.Parameter(torch.randn(dim, generator=g, dtype=DTYPE) * 0.1, requires_grad=False)
        self.ln1 = torch.nn.LayerNorm(dim, dtype=DTYPE)
        self.ln2 = torch.nn.LayerNorm(dim, dtype=DTYPE)
        self.attn_s = Attn(dim, heads, seed + 1)
        self.attn_t = Attn(dim, heads, seed + 2, max_rel=max_rel)

    def conv(self, x):
        B, F, H, W, C = x.shape
        y = x.reshape(B * F, H, W, C).permute(0, 3, 1, 2)
        y = Fn.conv2d(y, self.conv_w, self.conv_b, padding=1)
        return y.permute(0, 2, 3, 1).reshape(B, F, H, W, C)

    def spatial(self, x):
        B, F, H, W, C = x.shape
        t = self.ln1(x).reshape(B * F, H * W, C)
        return self.attn_s(t).reshape(B, F, H, W, C)

    def temporal(self, x, mode="full"):
        B, F, H, W, C = x.shape
        t = self.ln2(x).permute(0, 2, 3, 1, 4).reshape(B * H * W, F, C)
        if mode == "off":
            o = self.attn_t(t, identity=True)
        elif mode == "full":
            o = self.attn_t(t)
        else:
            o = self.attn_t(t, bias=mode)
        return o.reshape(B, H, W, F, C).permute(0, 3, 1, 2, 4)

    def forward(self, x, temporal="full"):
        x = x + self.conv(x)
        x = x + self.spatial(x)
        return x + self.temporal(x, temporal)


def full3d_attention(attn, x):
    """분해하지 않은 전체 3D attention (비교용). x: (B, F, H, W, C), 토큰 F*H*W개."""
    B, F, H, W, C = x.shape
    return attn(x.reshape(B, F * H * W, C)).reshape(B, F, H, W, C)


def joint_mask(n_video, n_image):
    """영상 n_video 프레임 뒤에 독립 이미지 n_image 장을 붙일 때의 시간 attention 덧셈 마스크 (4.3.1).

    영상 프레임끼리는 서로 보고, 이미지는 자기 자신만 본다. 영상은 이미지를 보지 않는다. 막는 곳은 -inf.
    """
    n = n_video + n_image
    m = torch.full((n, n), float("-inf"), dtype=DTYPE)
    m[:n_video, :n_video] = 0.0
    for i in range(n_video, n):
        m[i, i] = 0.0
    return m


# ---- 계산량 산술 (점수 행렬 항목 수, 한 헤드 기준) ---------------------------------------
def pairs_full(F, HW):
    """전체 3D attention의 (query, key) 쌍 수."""
    return (F * HW) ** 2


def pairs_spatial(F, HW):
    return F * HW ** 2


def pairs_temporal(F, HW):
    return HW * F ** 2


def pairs_factorized(F, HW):
    return pairs_spatial(F, HW) + pairs_temporal(F, HW)


def attn_flops(pairs, C):
    """점수 QK^T와 가중합 AV의 FLOPs (곱셈-덧셈 = 2 FLOPs): 4 * pairs * C. 투영(8 N C^2)은 같으므로 제외."""
    return 4 * pairs * C


# ======================================================================================
# 2. 가우스 데이터에서의 재구성 유도 (식 7, 8)
# ======================================================================================
def alpha_sigma(t):
    t = T(t)
    return torch.cos(math.pi * t / 2), torch.sin(math.pi * t / 2)


def random_spd(d, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(d, d, generator=g, dtype=DTYPE)
    return scale * (A @ A.T / d + 0.3 * torch.eye(d, dtype=DTYPE))


class GaussianVideo:
    """x ~ N(0, C), x = [xa; xb] (a: 조건 부분 da개, b: 생성 부분 db개), z = alpha x + sigma eps.

    닫힌 식: q(z) = N(0, S), S = a^2 C + s^2 I, x̂(z) = a C S^-1 z, 사후 공분산 P = C - a^2 C S^-1 C.
    """

    def __init__(self, da=2, db=3, seed=0, scale=1.0):
        self.da, self.db = da, db
        self.d = da + db
        self.C = random_spd(self.d, seed, scale)

    def parts(self, t):
        a, s = alpha_sigma(t)
        C, d, I = self.C, self.d, torch.eye(self.d, dtype=DTYPE)
        S = a * a * C + s * s * I
        A = a * C @ torch.linalg.inv(S)              # x̂(z) = A z
        P = C - a * a * C @ torch.linalg.inv(S) @ C  # Cov(x | z)
        return a, s, S, A, P

    def xhat(self, z, t):
        _, _, _, A, _ = self.parts(t)
        return A @ z

    def exact_conditional_mean_b(self, z, xa, t):
        """E[xb | z, xa]: (xb, z, xa)의 결합 가우스에서 직접 조건화."""
        a, s, S, _, _ = self.parts(t)
        da, C = self.da, self.C
        Caa = C[:da, :da]
        Cxo = torch.cat([a * C[da:, :], C[da:, :da]], dim=1)                   # Cov(xb, [z; xa])
        Coo = torch.cat([torch.cat([S, a * C[:, :da]], dim=1),
                         torch.cat([a * C[:da, :], Caa], dim=1)], dim=0)       # Cov([z; xa])
        o = torch.cat([z, xa])
        return Cxo @ torch.linalg.solve(Coo, o)

    def log_q_xa_given_z(self, z, xa, t):
        """log q(xa | z) = log N(xa; x̂a(z), P_aa) (상수 제외하지 않음)."""
        _, _, _, A, P = self.parts(t)
        da = self.da
        r = xa - (A @ z)[:da]
        Paa = P[:da, :da]
        return -0.5 * r @ torch.linalg.solve(Paa, r) - 0.5 * torch.logdet(Paa) - 0.5 * da * math.log(2 * math.pi)

    def grad_log_q_xa_zb(self, z, xa, t):
        """∇_{zb} log q(xa | z) 닫힌 식: (∂x̂a/∂zb)^T P_aa^-1 (xa - x̂a)."""
        _, _, _, A, P = self.parts(t)
        da = self.da
        r = xa - (A @ z)[:da]
        return A[:da, da:].T @ torch.linalg.solve(P[:da, :da], r)

    def eq7_correction(self, z, xa, t, wr=1.0):
        """식 7의 보정 항 -(wr a / 2) ∇_{zb} ||xa - x̂a(z)||^2 의 닫힌 식: wr a (∂x̂a/∂zb)^T (xa - x̂a)."""
        a, _, _, A, _ = self.parts(t)
        da = self.da
        r = xa - (A @ z)[:da]
        return wr * a * A[:da, da:].T @ r

    def exact_correction(self, z, xa, t):
        """정확한 보정 항 E[xb|z, xa] - E[xb|z] = (s^2 / a) ∇_{zb} log q(xa | z)."""
        a, s, _, _, _ = self.parts(t)
        return (s * s / a) * self.grad_log_q_xa_zb(z, xa, t)


def eq7_gradient_autograd(model, z, xa, t, wr=1.0):
    """식 7의 기울기 항을 autograd로 한 번 계산한다 (가중치 갱신 없음)."""
    a, _, _, _, _ = model.parts(t)
    zz = z.clone().requires_grad_(True)
    xa_hat = model.xhat(zz, t)[: model.da]
    loss = ((xa - xa_hat) ** 2).sum()
    (g,) = torch.autograd.grad(loss, zz)
    return -(wr * a / 2) * g[model.da:]


# ---- 식 8: 낮은 해상도 조건 xa = D x (미분 가능한 다운샘플) -------------------------------
def avg_pool_matrix(n_out, k):
    """1차원 k배 평균 풀링 행렬 D (n_out x n_out*k). D D^T = (1/k) I."""
    D = torch.zeros(n_out, n_out * k, dtype=DTYPE)
    for i in range(n_out):
        D[i, i * k:(i + 1) * k] = 1.0 / k
    return D


def selection_matrix(idx, n):
    D = torch.zeros(len(idx), n, dtype=DTYPE)
    for r, j in enumerate(idx):
        D[r, j] = 1.0
    return D


def eq8_ratio_flat_prior(D, t, seed=0):
    """사전분포가 평평한 극한(x̂ = z/a, 사후 공분산 s^2/a^2 I)에서
    정확한 보정 (s^2/a) ∇_z log N(xa; D z/a, (s^2/a^2) D D^T) 와 식 8(wr=1) 보정 -(a/2)∇||xa - D z/a||^2 의 비.
    D^T (D D^T)^-1 r  대  D^T r 이므로 r 방향 성분의 비가 (D D^T)^-1 이다. 두 보정 벡터와 r을 돌려준다.
    """
    a, s = alpha_sigma(t)
    n_hi = D.shape[1]
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n_hi, generator=g, dtype=DTYPE)
    xa = torch.randn(D.shape[0], generator=g, dtype=DTYPE)
    zz = z.clone().requires_grad_(True)
    cov = (s * s / (a * a)) * (D @ D.T)
    r = xa - D @ zz / a
    logq = -0.5 * r @ torch.linalg.solve(cov, r)
    (g_exact,) = torch.autograd.grad(logq, zz)
    exact = (s * s / a) * g_exact
    zz2 = z.clone().requires_grad_(True)
    loss = ((xa - D @ zz2 / a) ** 2).sum()
    (g8,) = torch.autograd.grad(loss, zz2)
    eq8 = -(a / 2) * g8
    return exact, eq8, (xa - D @ z / a)


# ---- 식 (1)–(6)의 스칼라 점검용 ---------------------------------------------------------
def posterior_params_eq3(a_s, s_s, a_t, s_t):
    """식 (3): q(zs | zt, x)의 평균 계수와 분산. mu = c_z * zt + c_x * x, var."""
    e = (a_t ** 2 / s_t ** 2) / (a_s ** 2 / s_s ** 2)          # e^{lambda_t - lambda_s}
    return e * a_s / a_t, (1 - e) * a_s, (1 - e) * s_s ** 2


def posterior_params_product(a_s, s_s, a_t, s_t):
    """q(zt|zs) q(zs|x) 의 가우스 곱으로 직접 구한 같은 양."""
    s2_ts = s_t ** 2 - (a_t / a_s) ** 2 * s_s ** 2             # sigma^2_{t|s} (식 1)
    # zs ~ N(a_s x, s_s^2), zt | zs ~ N((a_t/a_s) zs, s2_ts)
    prec = 1 / s_s ** 2 + (a_t / a_s) ** 2 / s2_ts
    var = 1 / prec
    c_z = var * (a_t / a_s) / s2_ts
    c_x = var * a_s / s_s ** 2
    return c_z, c_x, var


def eps_from_xhat_correct(z, xhat, a, s):
    """x̂ = (z - s eps)/a 에서 eps = (z - a x̂)/s."""
    return (z - a * xhat) / s


def eps_from_xhat_as_printed(z, xhat, a, s):
    """식 6 아래 문장이 인쇄한 eps = (z - x̂)/s (a가 빠짐)."""
    return (z - xhat) / s
