"""RAFT(arXiv:2003.12039)의 핵심 연산을 작게 구현한 토이. 학습하지 않는다(순전파 성질과 산술만).

구성
  - 상관: all_pairs_corr(식 1), corr_pyramid(4단 풀링), lookup(반지름 r 색인, 공식 코드의 창 규칙),
          lookup_on_the_fly(§3.2의 O(NM) 등가 구현)
  - 갱신: ConvGRU(식 3-6), SepConvGRU, MotionEncoder, FlowHead, UpdateBlock, convex_upsample
  - 인코더: BasicEncoder(공식 코드의 폭 64/96/128), 파라미터 수 세기
  - 반복: raft_iterations(식 f_{k+1} = f_k + Δf, 반복마다 coords.detach())
  - 손실: sequence_loss_paper(식 7), sequence_loss_code(공식 코드의 정규화)
  - 산술: 볼륨 크기, 상관 연산량, 색인 도달 거리, 창 크기
  - 토이: 매끈한 무작위 특징의 이동 쌍으로 레벨별 argmax 읽기

좌표 규칙: 좌표는 화소 단위의 (x, y) 순서이고 coords[b, 0]이 x, coords[b, 1]이 y이다.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- 좌표와 쌍선형 샘플링

def coords_grid(batch, h, w):
    """(B, 2, h, w), 채널 0이 x, 1이 y."""
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    return torch.stack([xs, ys], dim=0).float()[None].repeat(batch, 1, 1, 1)


def bilinear_sample(img, coords):
    """img (N, C, H, W)를 coords (N, Ho, Wo, 2)(화소 단위 x, y)에서 쌍선형 보간. 밖은 0(zeros 패딩).

    grid_sample을 쓰지 않고 네 모서리를 직접 모은다(공식 코드의 bilinear_sampler와 대조하려고)."""
    n, c, h, w = img.shape
    x, y = coords[..., 0], coords[..., 1]
    x0, y0 = torch.floor(x), torch.floor(y)
    out = 0.0
    for dy in (0, 1):
        for dx in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            wgt = (1 - (x - xi).abs()) * (1 - (y - yi).abs())
            ok = (xi >= 0) & (xi <= w - 1) & (yi >= 0) & (yi <= h - 1)
            xi_c = xi.clamp(0, w - 1).long()
            yi_c = yi.clamp(0, h - 1).long()
            flat = img.reshape(n, c, h * w)
            idx = (yi_c * w + xi_c).reshape(n, 1, -1).expand(n, c, -1)
            val = torch.gather(flat, 2, idx).reshape(n, c, *x.shape[1:])
            out = out + val * (wgt * ok.float())[:, None]
    return out


def bilinear_sampler_reference(img, coords):
    """공식 코드 utils.bilinear_sampler와 같은 식: grid_sample(align_corners=True), zeros 패딩."""
    h, w = img.shape[-2:]
    xg = 2 * coords[..., 0:1] / (w - 1) - 1
    yg = 2 * coords[..., 1:2] / (h - 1) - 1
    return F.grid_sample(img, torch.cat([xg, yg], dim=-1), align_corners=True)


# ---------------------------------------------------------------- 상관 볼륨, 피라미드, 색인

def all_pairs_corr(f1, f2, normalize=True):
    """식 1: C[b,i,j,k,l] = <f1[b,:,i,j], f2[b,:,k,l]> (공식 코드는 1/sqrt(D)로 나눔). 모양 (B, H, W, H2, W2)."""
    b, d, h, w = f1.shape
    h2, w2 = f2.shape[-2:]
    c = torch.einsum("bdij,bdkl->bijkl", f1, f2)
    return c / math.sqrt(d) if normalize else c


def corr_pyramid(corr, levels=4):
    """C^k: 마지막 두 차원(I2)만 2x2 평균 풀링을 반복해 H x W x H/2^k x W/2^k를 만든다(공식 코드 방식)."""
    b, h, w, h2, w2 = corr.shape
    cur = corr.reshape(b * h * w, 1, h2, w2)
    pyr = [cur]
    for _ in range(levels - 1):
        cur = F.avg_pool2d(cur, 2, stride=2)
        pyr.append(cur)
    return pyr  # 각 항목 (B*H*W, 1, h_k, w_k)


def pool_direct(corr, k):
    """한 번에 커널·보폭 2^k로 푸는 논문 서술(§3.2, 커널 1, 2, 4, 8)."""
    b, h, w, h2, w2 = corr.shape
    s = 2 ** k
    return F.avg_pool2d(corr.reshape(b * h * w, 1, h2, w2), s, stride=s)


def window_delta(r):
    """공식 코드의 창 오프셋. delta[i, j] = (dy_i, dx_j)를 (x, y)로 읽으므로
    채널 c = i*(2r+1) + j는 x 오프셋 = c // (2r+1) - r, y 오프셋 = c % (2r+1) - r 이다(x가 느리게 변함)."""
    d = torch.linspace(-r, r, 2 * r + 1)
    dy, dx = torch.meshgrid(d, d, indexing="ij")
    return torch.stack([dy, dx], dim=-1)  # (2r+1, 2r+1, 2)


def lookup(pyramid, coords, r):
    """색인 L_C: 레벨 k는 coords/2^k 둘레 (2r+1)x(2r+1) 격자를 쌍선형 샘플링해 이어 붙인다.
    coords (B, 2, H, W). 반환 (B, levels*(2r+1)^2, H, W)."""
    cc = coords.permute(0, 2, 3, 1)
    b, h, w, _ = cc.shape
    delta = window_delta(r).view(1, 2 * r + 1, 2 * r + 1, 2)
    outs = []
    for k, vol in enumerate(pyramid):
        centroid = cc.reshape(b * h * w, 1, 1, 2) / 2 ** k
        sampled = bilinear_sample(vol, centroid + delta)  # (B*H*W, 1, 2r+1, 2r+1)
        outs.append(sampled.reshape(b, h, w, -1))
    return torch.cat(outs, dim=-1).permute(0, 3, 1, 2).contiguous()


def lookup_on_the_fly(f1, f2, coords, r, levels=4):
    """§3.2의 O(NM) 구현: 볼륨을 만들지 않고 풀링한 f2를 색인 위치에서 보간해 f1과 내적한다.
    내적과 평균 풀링, 쌍선형 보간이 모두 선형이라 lookup(corr_pyramid(...))과 같은 값이다."""
    b, d, h, w = f1.shape
    cc = coords.permute(0, 2, 3, 1)
    delta = window_delta(r)
    pooled = [f2]
    for _ in range(levels - 1):
        pooled.append(F.avg_pool2d(pooled[-1], 2, stride=2))
    outs = []
    for k, f2k in enumerate(pooled):
        chans = []
        for i in range(2 * r + 1):
            for j in range(2 * r + 1):
                pos = cc / 2 ** k + delta[i, j]
                g = bilinear_sample(f2k, pos)  # (B, D, H, W)
                chans.append((f1 * g).sum(1) / math.sqrt(d))
        outs.append(torch.stack(chans, dim=1))
    return torch.cat(outs, dim=1)


def window_channels(levels, r):
    return levels * (2 * r + 1) ** 2


def l1_ball_size(r):
    """논문 식 2의 L1 반지름 r 이웃의 정수 격자 점 수(2r^2 + 2r + 1)."""
    return 2 * r * r + 2 * r + 1


def lookup_reach_px(level, r, stride=8):
    """레벨 level의 한 칸은 원해상도로 stride * 2^level 화소이고, 창은 ±r칸이다."""
    return r * stride * 2 ** level


# ---------------------------------------------------------------- 갱신 모듈

class FlowHead(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=256):
        super().__init__()
        self.conv1 = nn.Conv2d(input_dim, hidden_dim, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_dim, 2, 3, padding=1)

    def forward(self, x):
        return self.conv2(F.relu(self.conv1(x)))


class ConvGRU(nn.Module):
    """식 3-6, 3x3 합성곱."""

    def __init__(self, hidden_dim=128, input_dim=256):
        super().__init__()
        self.convz = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)
        self.convr = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)
        self.convq = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)

    def forward(self, h, x):
        hx = torch.cat([h, x], dim=1)
        z = torch.sigmoid(self.convz(hx))
        r = torch.sigmoid(self.convr(hx))
        q = torch.tanh(self.convq(torch.cat([r * h, x], dim=1)))
        return (1 - z) * h + z * q


class SepConvGRU(nn.Module):
    """1x5 GRU 다음 5x1 GRU(공식 코드의 기본 모델)."""

    def __init__(self, hidden_dim=128, input_dim=256):
        super().__init__()
        c = hidden_dim + input_dim
        self.convz1, self.convr1, self.convq1 = (nn.Conv2d(c, hidden_dim, (1, 5), padding=(0, 2)) for _ in range(3))
        self.convz2, self.convr2, self.convq2 = (nn.Conv2d(c, hidden_dim, (5, 1), padding=(2, 0)) for _ in range(3))

    def forward(self, h, x):
        for cz, cr, cq in ((self.convz1, self.convr1, self.convq1), (self.convz2, self.convr2, self.convq2)):
            hx = torch.cat([h, x], dim=1)
            z = torch.sigmoid(cz(hx))
            r = torch.sigmoid(cr(hx))
            q = torch.tanh(cq(torch.cat([r * h, x], dim=1)))
            h = (1 - z) * h + z * q
        return h


class MotionEncoder(nn.Module):
    """상관 특징과 흐름 특징을 합쳐 126채널 + 흐름 2채널을 만든다(§3.3 Inputs)."""

    def __init__(self, cor_planes):
        super().__init__()
        self.convc1 = nn.Conv2d(cor_planes, 256, 1)
        self.convc2 = nn.Conv2d(256, 192, 3, padding=1)
        self.convf1 = nn.Conv2d(2, 128, 7, padding=3)
        self.convf2 = nn.Conv2d(128, 64, 3, padding=1)
        self.conv = nn.Conv2d(64 + 192, 128 - 2, 3, padding=1)

    def forward(self, flow, corr):
        cor = F.relu(self.convc2(F.relu(self.convc1(corr))))
        flo = F.relu(self.convf2(F.relu(self.convf1(flow))))
        out = F.relu(self.conv(torch.cat([cor, flo], dim=1)))
        return torch.cat([out, flow], dim=1)


class UpdateBlock(nn.Module):
    """공식 BasicUpdateBlock. gru='sep'이 공개 모델, 'conv'는 논문 식 3-6의 3x3 변형."""

    def __init__(self, corr_levels=4, corr_radius=4, hidden_dim=128, gru="sep", with_mask=True):
        super().__init__()
        self.encoder = MotionEncoder(window_channels(corr_levels, corr_radius))
        cls = SepConvGRU if gru == "sep" else ConvGRU
        self.gru = cls(hidden_dim=hidden_dim, input_dim=128 + hidden_dim)
        self.flow_head = FlowHead(hidden_dim, 256)
        self.mask = (
            nn.Sequential(nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.Conv2d(256, 64 * 9, 1)) if with_mask else None
        )

    def forward(self, net, inp, corr, flow):
        motion = self.encoder(flow, corr)
        net = self.gru(net, torch.cat([inp, motion], dim=1))
        mask = 0.25 * self.mask(net) if self.mask is not None else None
        return net, mask, self.flow_head(net)


def convex_upsample(flow, mask):
    """H/8 x W/8 흐름을 3x3 이웃의 볼록 결합으로 8배 올린다(§3.3). 값도 8배로 키운다."""
    n, _, h, w = flow.shape
    mask = torch.softmax(mask.view(n, 1, 9, 8, 8, h, w), dim=2)
    up = F.unfold(8 * flow, [3, 3], padding=1).view(n, 2, 9, 1, 1, h, w)
    up = torch.sum(mask * up, dim=2).permute(0, 1, 4, 2, 5, 3)
    return up.reshape(n, 2, 8 * h, 8 * w)


# ---------------------------------------------------------------- 인코더(파라미터 수 확인용)

class ResidualBlock(nn.Module):
    def __init__(self, cin, c, norm, stride=1):
        super().__init__()
        mk = {"instance": lambda ch: nn.InstanceNorm2d(ch), "batch": lambda ch: nn.BatchNorm2d(ch)}[norm]
        self.conv1 = nn.Conv2d(cin, c, 3, padding=1, stride=stride)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.n1, self.n2 = mk(c), mk(c)
        self.down = nn.Sequential(nn.Conv2d(cin, c, 1, stride=stride), mk(c)) if stride != 1 else None

    def forward(self, x):
        y = F.relu(self.n1(self.conv1(x)))
        y = F.relu(self.n2(self.conv2(y)))
        return F.relu((self.down(x) if self.down is not None else x) + y)


class BasicEncoder(nn.Module):
    """1/8 해상도 특징. 폭은 공식 코드의 64/96/128(논문 그림 7은 64/128/192로 적혀 있음)."""

    def __init__(self, out_dim=256, norm="instance", widths=(64, 96, 128)):
        super().__init__()
        mk = {"instance": nn.InstanceNorm2d, "batch": nn.BatchNorm2d}[norm]
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3)
        self.norm1 = mk(64)
        layers, cin = [], 64
        for wd, s in zip(widths, (1, 2, 2)):
            layers += [ResidualBlock(cin, wd, norm, s), ResidualBlock(wd, wd, norm, 1)]
            cin = wd
        self.layers = nn.Sequential(*layers)
        self.conv2 = nn.Conv2d(widths[-1], out_dim, 1)

    def forward(self, x):
        return self.conv2(self.layers(F.relu(self.norm1(self.conv1(x)))))


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def raft_param_count(widths=(64, 96, 128), gru="sep", with_mask=True, radius=4, levels=4, copies=1):
    """feature(instance) + context(batch) 인코더 + 갱신 블록 copies개의 파라미터 수."""
    enc = count_params(BasicEncoder(256, "instance", widths)) + count_params(BasicEncoder(256, "batch", widths))
    upd = count_params(UpdateBlock(levels, radius, 128, gru, with_mask))
    return enc + copies * upd, enc, upd


# ---------------------------------------------------------------- 반복

def raft_iterations(fmap1, fmap2, net, inp, update_block, iters=4, radius=4, levels=4, flow_init=None, detach=True):
    """공식 RAFT.forward의 반복부. 반환: (저해상도 흐름 목록, 볼록 업샘플한 흐름 목록, 각 반복의 색인 출력)."""
    b, _, h, w = fmap1.shape
    pyr = corr_pyramid(all_pairs_corr(fmap1, fmap2), levels)
    coords0 = coords_grid(b, h, w)
    coords1 = coords0.clone()
    if flow_init is not None:
        coords1 = coords1 + flow_init
    lows, ups, corrs = [], [], []
    for _ in range(iters):
        if detach:
            coords1 = coords1.detach()
        corr = lookup(pyr, coords1, radius)
        net, mask, delta = update_block(net, inp, corr, coords1 - coords0)
        coords1 = coords1 + delta
        lows.append(coords1 - coords0)
        ups.append(convex_upsample(coords1 - coords0, mask) if mask is not None else None)
        corrs.append(corr)
    return lows, ups, corrs


# ---------------------------------------------------------------- 손실(식 7)

def gamma_weights(n, gamma=0.8):
    """식 7의 가중치 gamma^(N-i), i = 1..N."""
    return [gamma ** (n - i) for i in range(1, n + 1)]


def sequence_loss_paper(preds, gt, gamma=0.8):
    """식 7 그대로: sum_i gamma^(N-i) ||gt - f_i||_1 (합)."""
    w = gamma_weights(len(preds), gamma)
    return sum(wi * (gt - p).abs().sum() for wi, p in zip(w, preds))


def sequence_loss_code(preds, gt, valid, gamma=0.8, max_flow=400.0):
    """공식 train.py: 유효 화소와 |gt| < 400만 쓰고, 평균은 유효 화소 수가 아니라 전체 원소 수로 나눈다."""
    mag = torch.sum(gt ** 2, dim=1).sqrt()
    ok = (valid >= 0.5) & (mag < max_flow)
    w = gamma_weights(len(preds), gamma)
    return sum(wi * (ok[:, None] * (p - gt).abs()).mean() for wi, p in zip(w, preds))


# ---------------------------------------------------------------- 산술

def level_sizes(h, w, levels=4):
    """레벨별 (h_k, w_k). 풀링은 내림이라 가장자리가 잘린다."""
    return [(h // 2 ** k, w // 2 ** k) for k in range(levels)]


def volume_elems(h, w, levels=4):
    """h x w 특징 격자의 전 화소 쌍 볼륨(+피라미드)의 원소 수. (레벨 0, 전체)."""
    sizes = level_sizes(h, w, levels)
    base = h * w * sizes[0][0] * sizes[0][1]
    total = sum(h * w * a * b for a, b in sizes)
    return base, total


def feature_grid(img_h, img_w, stride=8, multiple=8):
    """입력을 stride의 배수로 채운 뒤의 특징 격자(InputPadder와 같은 규칙)."""
    ph = (img_h + multiple - 1) // multiple * multiple
    pw = (img_w + multiple - 1) // multiple * multiple
    return ph // stride, pw // stride


def corr_macs(h, w, d):
    """전 화소 쌍 내적의 곱셈-덧셈 수 (HW)^2 * D."""
    return (h * w) ** 2 * d


def on_the_fly_macs(h, w, d, iters, levels=4, r=4, interp_factor=1):
    """O(NM): 반복마다 화소 x 레벨 x 창 칸 x D의 내적(보간 비용은 interp_factor로 곱함)."""
    return iters * h * w * levels * (2 * r + 1) ** 2 * d * interp_factor


# ---------------------------------------------------------------- 토이: 레벨별 argmax 읽기

def smooth_noise(seed, channels, size, sigma):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, channels, size + 8 * int(sigma + 1), size + 8 * int(sigma + 1), generator=g)
    rad = int(3 * sigma) + 1
    t = torch.arange(-rad, rad + 1).float()
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(channels, 1, 1, 1), groups=channels, padding=(0, rad))
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(channels, 1, 1, 1), groups=channels, padding=(rad, 0))
    off = (x.shape[-1] - size) // 2
    x = x[..., off:off + size, off:off + size]
    x = x / x.std()
    return x / x.norm(dim=1, keepdim=True)  # 화소마다 단위 노름(코사인 유사도)


def shifted_pair(seed, channels, size, sigma, dx):
    """f2(p) = f1(p - (dx, 0)): 정수 dx만큼 오른쪽으로 민 특징 쌍(안쪽만 의미 있음)."""
    f1 = smooth_noise(seed, channels, size, sigma)
    f2 = torch.zeros_like(f1)
    if dx >= 0:
        f2[..., dx:] = f1[..., : size - dx]
    else:
        f2[..., : size + dx] = f1[..., -dx:]
    return f1, f2


def level_argmax_dx(f1, f2, r=4, levels=4):
    """흐름 0에서 레벨마다 색인 창의 argmax를 읽어 x 변위(원해상도 화소 아닌 특징 격자 단위)를 돌려준다.
    반환 (levels, H, W): 레벨 k의 argmax 오프셋 * 2^k."""
    b, _, h, w = f1.shape
    pyr = corr_pyramid(all_pairs_corr(f1, f2), levels)
    out = lookup(pyr, coords_grid(b, h, w), r)
    n = (2 * r + 1) ** 2
    res = []
    for k in range(levels):
        c = out[:, k * n:(k + 1) * n].argmax(dim=1)[0]
        res.append((c // (2 * r + 1) - r) * 2 ** k)  # 채널의 x 오프셋 규칙
    return torch.stack(res)
