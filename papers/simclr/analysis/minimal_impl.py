"""SimCLR (Chen 외, arXiv:2002.05709) 최소 구현. 학습하지 않고 순전파·손실·기울기 값 한 번만 쓴다.

구성 (논문 위치):
  - NT-Xent 손실: 식 (1), 알고리즘 1. 2N개 뷰가 (2k, 2k+1) 쌍으로 섞인 배치(0부터 세는 인덱스).
  - 투영 헤드 g(h) = W2 relu(W1 h): 2.1절, 그림 8의 비선형/선형/없음.
  - 작은 무작위 CNN 인코더 f: 논문은 ResNet-50. 여기서는 성질 확인용 장난감.
  - 증강: 부록 A. 무작위 자르기(+뒤집기), 색 왜곡(밝기·대비·채도·색조, 회색), 가우시안 블러.
  - 표 2의 NT-Xent 기울기, 표 5의 정규화·온도, 정렬·균일성(Wang & Isola 2020)과의 대응.
  - ResNet-50(폭 1x, 2x, 4x) 파라미터·MACs 산술(표 6의 Param), 학습 비용 산술(2.2절, 각주 2).

학습 없음: optimizer, 가중치 갱신, 데이터셋, 사전학습 가중치를 쓰지 않는다.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ 손실 (식 1, 알고리즘 1)
def positive_index(n2: int) -> torch.Tensor:
    """뷰 i의 양성 짝. 배치는 (2k, 2k+1)이 같은 이미지의 두 뷰라서 i XOR 1이다."""
    return torch.arange(n2) ^ 1


def sim_matrix(z: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """s_ij = z_i^T z_j / (|z_i||z_j|) (normalize=True) 또는 내적(normalize=False)."""
    if normalize:
        z = F.normalize(z, dim=1)
    return z @ z.T


def nt_xent_per_anchor(z: torch.Tensor, tau: float, normalize: bool = True) -> torch.Tensor:
    """식 (1)의 l_{i,j}를 모든 i에 대해 (j = i의 양성). 길이 2N 벡터.

    l_{i,j} = -log( exp(s_ij/tau) / sum_{k != i} exp(s_ik/tau) ).
    """
    n2 = z.shape[0]
    s = sim_matrix(z, normalize) / tau
    s = s.masked_fill(torch.eye(n2, dtype=torch.bool), float("-inf"))  # 지시함수 1[k != i]
    pos = s[torch.arange(n2), positive_index(n2)]
    return -pos + torch.logsumexp(s, dim=1)


def nt_xent_loss(z: torch.Tensor, tau: float, normalize: bool = True) -> torch.Tensor:
    """알고리즘 1의 L = 1/(2N) sum_k [l(2k-1,2k) + l(2k,2k-1)] = 모든 2N 앵커의 평균."""
    return nt_xent_per_anchor(z, tau, normalize).mean()


def nt_xent_as_cross_entropy(z: torch.Tensor, tau: float, normalize: bool = True) -> torch.Tensor:
    """같은 손실을 (2N-1)-클래스 분류 교차 엔트로피로 쓴 것. 대각을 빼고 양성 위치를 레이블로 준다."""
    n2 = z.shape[0]
    s = sim_matrix(z, normalize) / tau
    off = ~torch.eye(n2, dtype=torch.bool)
    logits = s[off].view(n2, n2 - 1)
    pos = positive_index(n2)
    target = torch.where(pos > torch.arange(n2), pos - 1, pos)  # 대각을 지운 뒤의 열 번호
    return F.cross_entropy(logits, target)


def nt_xent_two_view_form(z1: torch.Tensor, z2: torch.Tensor, tau: float) -> torch.Tensor:
    """공식 코드(objective.py)의 형태: logits [ab, aa]와 [ba, bb]에 각각 교차 엔트로피를 쓰고 더한다.

    각 교차 엔트로피는 N개 앵커의 평균이므로 두 항의 합은 논문의 L(2N개 평균)의 2배다.
    """
    n = z1.shape[0]
    z1, z2 = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    mask = torch.eye(n) * 1e9  # LARGE_NUM
    aa = z1 @ z1.T / tau - mask
    bb = z2 @ z2.T / tau - mask
    ab = z1 @ z2.T / tau
    ba = z2 @ z1.T / tau
    labels = torch.arange(n)
    loss_a = F.cross_entropy(torch.cat([ab, aa], 1), labels)
    loss_b = F.cross_entropy(torch.cat([ba, bb], 1), labels)
    return loss_a + loss_b


def interleave(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """(N, d) 두 뷰를 (2N, d)로 섞는다: 행 2k = 뷰1의 k, 행 2k+1 = 뷰2의 k."""
    return torch.stack([z1, z2], dim=1).reshape(-1, z1.shape[1])


# ------------------------------------------------------------------ 표 2: 기울기와 음성 가중치
def pos_neg_weights(u, v_pos, v_negs, tau):
    """softmax(u^T v / tau) over [v+, v-_1..v-_m]. 첫 원소가 양성, 나머지가 음성의 p_k = exp(s_k/tau)/Z(u)."""
    cand = torch.cat([v_pos[None], v_negs], 0)
    return torch.softmax(cand @ u / tau, dim=0)


def table2_grad(u, v_pos, v_negs, tau):
    """표 2 NT-Xent 행. 손실의 음수(-l)에 대한 u의 기울기, u와 v는 이미 단위 벡터인 입력으로 본다.

    (1 - exp(u^T v+/tau)/Z)/tau * v+  -  sum_k exp(u^T v-_k/tau)/Z / tau * v-_k.
    """
    p = pos_neg_weights(u, v_pos, v_negs, tau)
    return (1 - p[0]) / tau * v_pos - (p[1:, None] * v_negs).sum(0) / tau


def effective_count(w: torch.Tensor) -> torch.Tensor:
    """가중치 w(합이 1이 되게 정규화)의 유효 개수 1/sum(q^2). 균등이면 m, 한 곳에 몰리면 1."""
    q = w / w.sum()
    return 1.0 / (q ** 2).sum()


# ------------------------------------------------------------------ 정렬·균일성 (Wang & Isola 2020)
def alignment(x: torch.Tensor, y: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    """E ||x - y||^alpha over 양성 쌍."""
    return (x - y).norm(dim=1).pow(alpha).mean()


def uniformity(x: torch.Tensor, t: float = 2.0) -> torch.Tensor:
    """log E_{i<j} exp(-t ||x_i - x_j||^2). x는 단위 벡터."""
    d2 = torch.pdist(x, p=2).pow(2)
    return torch.log(torch.exp(-t * d2).mean())


def nt_xent_alignment_uniformity_form(z: torch.Tensor, tau: float) -> torch.Tensor:
    """단위 벡터에서 s_ij = 1 - |z_i - z_j|^2 / 2 이므로 식 (1)의 앵커별 손실은 정확히
    |z_i - z_j|^2/(2 tau) + log sum_{k != i} exp(-|z_i - z_k|^2 / (2 tau)).
    첫 항은 정렬(alpha = 2), 둘째 항은 t = 1/(2 tau)인 균일성 꼴(양성 j도 합에 들어감)이다.
    """
    z = F.normalize(z, dim=1)
    n2 = z.shape[0]
    d2 = torch.cdist(z, z).pow(2)
    pos = positive_index(n2)
    a = d2[torch.arange(n2), pos] / (2 * tau)
    neg = (-d2 / (2 * tau)).masked_fill(torch.eye(n2, dtype=torch.bool), float("-inf"))
    return (a + torch.logsumexp(neg, dim=1)).mean()


# ------------------------------------------------------------------ 모델: 인코더 f, 투영 헤드 g
class TinyEncoder(nn.Module):
    """ResNet-50 대신 쓰는 무작위 CNN. 평균 풀링 뒤 h in R^d. BN 없음(학습하지 않음)."""

    def __init__(self, d: int = 64):
        super().__init__()
        self.c1 = nn.Conv2d(3, 16, 3, stride=2, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.c3 = nn.Conv2d(32, d, 3, stride=1, padding=1)

    def forward(self, x):
        x = F.relu(self.c1(x))
        x = F.relu(self.c2(x))
        x = F.relu(self.c3(x))
        return x.mean(dim=(2, 3))


class ProjectionHead(nn.Module):
    """g(h) = W2 relu(W1 h) (2.1절). mode: 'nonlinear' | 'linear' | 'none' (그림 8)."""

    def __init__(self, d_in: int, d_out: int = 128, mode: str = "nonlinear"):
        super().__init__()
        self.mode = mode
        if mode == "nonlinear":
            self.l1 = nn.Linear(d_in, d_in, bias=False)
            self.l2 = nn.Linear(d_in, d_out, bias=False)
        elif mode == "linear":
            self.l1 = nn.Linear(d_in, d_out, bias=False)
        elif mode != "none":
            raise ValueError(mode)

    def forward(self, h):
        if self.mode == "none":
            return h
        if self.mode == "linear":
            return self.l1(h)
        return self.l2(F.relu(self.l1(h)))


class SimCLR(nn.Module):
    def __init__(self, d_h: int = 64, d_z: int = 32, head: str = "nonlinear"):
        super().__init__()
        self.f = TinyEncoder(d_h)
        self.g = ProjectionHead(d_h, d_z, head)

    def forward(self, x):
        """x: 섞인 (2N, 3, H, W) 배치. h(표현, 다운스트림에서 쓰는 쪽)와 z(손실에 쓰는 쪽)를 돌려준다."""
        h = self.f(x)
        return h, self.g(h)


def two_view_batch(x: torch.Tensor, gen: torch.Generator, **aug_kw) -> torch.Tensor:
    """N개 이미지 -> 증강 두 번(t, t') -> (2N, ...) 섞인 배치. 알고리즘 1의 첫 반복문."""
    v1 = simclr_augment(x, gen, **aug_kw)
    v2 = simclr_augment(x, gen, **aug_kw)
    return torch.stack([v1, v2], dim=1).reshape(-1, *x.shape[1:])


# ------------------------------------------------------------------ 증강 (부록 A), 텐서 연산
def sample_crop_params(b, gen, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3)):
    """정사각형 이미지 가정. 넓이 비율 a ~ U(scale), 종횡비 r는 로그 균등. 한 변 비율 w=sqrt(a r), h=sqrt(a/r)를
    1로 자른다(torchvision은 재시도하지만 여기서는 자름). 위치는 균등. 뒤집기 확률 0.5."""
    a = torch.empty(b).uniform_(*scale, generator=gen)
    logr = torch.empty(b).uniform_(math.log(ratio[0]), math.log(ratio[1]), generator=gen)
    r = torch.exp(logr)
    w = torch.sqrt(a * r).clamp(max=1.0)
    h = torch.sqrt(a / r).clamp(max=1.0)
    cx = (torch.rand(b, generator=gen) * 2 - 1) * (1 - w)  # 정규화 좌표 [-1,1]에서 중심
    cy = (torch.rand(b, generator=gen) * 2 - 1) * (1 - h)
    flip = torch.rand(b, generator=gen) < 0.5
    return {"w": w, "h": h, "cx": cx, "cy": cy, "flip": flip}


def apply_crop(x, p, out_size=None):
    """잘라서 원래 크기(또는 out_size)로 되돌린다(쌍선형)."""
    b, _, H, W = x.shape
    out = out_size or (H, W)
    sx = torch.where(p["flip"], -p["w"], p["w"])
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0] = sx
    theta[:, 0, 2] = p["cx"]
    theta[:, 1, 1] = p["h"]
    theta[:, 1, 2] = p["cy"]
    grid = F.affine_grid(theta, (b, 3, *out), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


def _gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def _hue_rotate(x, delta):
    """YIQ 공간에서 I-Q 평면을 2*pi*delta만큼 돌린다(색조 이동의 근사)."""
    t = 2 * math.pi * delta
    c, s = torch.cos(t), torch.sin(t)
    to_yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
    to_rgb = torch.linalg.inv(to_yiq)
    yiq = torch.einsum("ij,bjhw->bihw", to_yiq, x)
    i = c[:, None, None] * yiq[:, 1] - s[:, None, None] * yiq[:, 2]
    q = s[:, None, None] * yiq[:, 1] + c[:, None, None] * yiq[:, 2]
    yiq = torch.stack([yiq[:, 0], i, q], dim=1)
    return torch.einsum("ij,bjhw->bihw", to_rgb, yiq)


def color_jitter(x, gen, strength=1.0):
    """부록 A의 ColorJitter(0.8s, 0.8s, 0.8s, 0.2s). 순서는 고정(밝기, 대비, 채도, 색조)."""
    b = x.shape[0]
    u = lambda lo, hi: torch.empty(b).uniform_(lo, hi, generator=gen)[:, None, None, None]
    s = strength
    x = x * u(max(1 - 0.8 * s, 0), 1 + 0.8 * s)
    x = x.clamp(0, 1)
    m = _gray(x).mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - m) * u(max(1 - 0.8 * s, 0), 1 + 0.8 * s) + m).clamp(0, 1)
    g = _gray(x)
    x = ((x - g) * u(max(1 - 0.8 * s, 0), 1 + 0.8 * s) + g).clamp(0, 1)
    dh = torch.empty(b).uniform_(-0.2 * s, 0.2 * s, generator=gen)
    return _hue_rotate(x, dh).clamp(0, 1)


def color_distortion(x, gen, strength=1.0):
    """색 왜곡: 확률 0.8로 jitter, 이어서 확률 0.2로 회색조(부록 A)."""
    b = x.shape[0]
    do_j = (torch.rand(b, generator=gen) < 0.8)[:, None, None, None]
    x = torch.where(do_j, color_jitter(x, gen, strength), x)
    do_g = (torch.rand(b, generator=gen) < 0.2)[:, None, None, None]
    return torch.where(do_g, _gray(x).expand(-1, 3, -1, -1), x)


def gaussian_kernel(sigma: torch.Tensor, size: int) -> torch.Tensor:
    """(B, size) 합 1인 1차원 가우시안."""
    ax = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    k = torch.exp(-ax[None] ** 2 / (2 * sigma[:, None] ** 2))
    return k / k.sum(1, keepdim=True)


def random_blur(x, gen, p=0.5):
    """확률 0.5로 sigma ~ U(0.1, 2.0), 커널 크기는 높이의 10%(홀수로 올림)(부록 A)."""
    b, c, H, W = x.shape
    size = max(H // 10, 1)
    size += (size % 2 == 0)
    sigma = torch.empty(b).uniform_(0.1, 2.0, generator=gen)
    k = gaussian_kernel(sigma, size)  # (B, size)
    kh = k.repeat_interleave(c, 0).view(b * c, 1, 1, size)
    kv = k.repeat_interleave(c, 0).view(b * c, 1, size, 1)
    y = x.reshape(1, b * c, H, W)
    y = F.conv2d(y, kh, padding=(0, size // 2), groups=b * c)
    y = F.conv2d(y, kv, padding=(size // 2, 0), groups=b * c)
    y = y.view(b, c, H, W)
    do = (torch.rand(b, generator=gen) < p)[:, None, None, None]
    return torch.where(do, y, x)


def simclr_augment(x, gen, strength=1.0, blur=True):
    """자르기(+뒤집기) -> 색 왜곡 -> 블러. 한 번 부를 때마다 이미지마다 다른 t ~ T를 뽑는다."""
    x = apply_crop(x, sample_crop_params(x.shape[0], gen))
    x = color_distortion(x, gen, strength)
    if blur:
        x = random_blur(x, gen)
    return x


# ------------------------------------------------------------------ 산술: 배치, 메모리, 학습률
def negatives_per_positive(n: int) -> int:
    """배치 N이면 양성 하나당 음성 2(N-1)개(2.1절). N=8192이면 16382(2.2절)."""
    return 2 * (n - 1)


def sim_matrix_bytes(n: int, bytes_per=4) -> int:
    """(2N x 2N) 유사도 행렬 하나."""
    return (2 * n) ** 2 * bytes_per


def scaled_lr(batch: int, base: float = 0.3) -> float:
    """2.3절: lr = 0.3 x BatchSize/256 (4096이면 4.8)."""
    return base * batch / 256


# ------------------------------------------------------------------ ResNet-50 파라미터·MACs 산술 (torch 모듈 없이)
def _conv(cin, cout, k, hw_out):
    return cin * cout * k * k, cin * cout * k * k * hw_out * hw_out  # (파라미터, MACs)


def resnet50_stats(width_mult: int = 1, image: int = 224, with_fc: bool = False, stride_on_3x3: bool = True):
    """병목 블록 [3,4,6,3], 폭 곱 width_mult(스템 포함 모든 폭에 곱함). 합성곱 가중치 + BN(gamma, beta)만 센다.

    반환: (파라미터 수, 합성곱 MACs). stride_on_3x3=True는 torchvision 1.5판(3x3에 stride), False는 He 외 원판(첫 1x1).
    """
    w = width_mult
    params = macs = 0

    def add(cin, cout, k, hw):
        nonlocal params, macs
        p, m = _conv(cin, cout, k, hw)
        params += p + 2 * cout  # BN
        macs += m

    hw = image // 2
    stem = 64 * w
    add(3, stem, 7, hw)
    hw //= 2  # 최대 풀링
    cin = stem
    for stage, (planes, blocks) in enumerate(zip([64, 128, 256, 512], [3, 4, 6, 3])):
        planes *= w
        cout = planes * 4
        for b in range(blocks):
            stride = 2 if (b == 0 and stage > 0) else 1
            hw_in = hw
            hw_out = hw // stride
            if stride_on_3x3:
                add(cin, planes, 1, hw_in)
                add(planes, planes, 3, hw_out)
            else:
                add(cin, planes, 1, hw_out)
                add(planes, planes, 3, hw_out)
            add(planes, cout, 1, hw_out)
            if b == 0:
                add(cin, cout, 1, hw_out)  # 다운샘플 지름길
            cin = cout
            hw = hw_out
    if with_fc:
        params += cin * 1000 + 1000
        macs += cin * 1000
    return params, macs


def training_cost(epochs=100, n_images=1_281_167, views=2, macs_per_image=4.1e9, bwd_factor=2.0):
    """총 FLOPs. 한 번 순전파 = 2 x MACs, 역전파는 순전파의 bwd_factor배. 이미지당 views번 통과."""
    fwd = 2 * macs_per_image
    return epochs * n_images * views * fwd * (1 + bwd_factor)
