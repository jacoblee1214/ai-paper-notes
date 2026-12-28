"""WAFT(arXiv:2506.21526) 최소 구현: 워핑 연산, RAFT식 상관 볼륨, 메모리·계산 산술, 포착 범위 토이.

학습은 하지 않는다. 무작위(고정 시드) 특징과 닫힌 식만 쓴다. 논문 식 대응:
  - 상관 볼륨   V[p, p'] = F(I1)_p . F(I2)_p'                  (3.1절)
  - 부분 상관    p' 가 p + f_cur(p) 의 L-infinity 반지름 r 안      (3.1절)
  - 워핑        Warp(f)_p = F(I2)_{p + f_p}                     (3.3절 식)
공식 코드(`utils/utils.py`의 bilinear_sampler)와 같게 align_corners=True, 경계 밖은 0(padding zeros)으로 둔다.
"""
import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- 워핑
def coords_grid(h, w, dtype=torch.float32):
    """(2, H, W). 채널 0이 x(열), 채널 1이 y(행)."""
    ys, xs = torch.meshgrid(torch.arange(h, dtype=dtype), torch.arange(w, dtype=dtype), indexing="ij")
    return torch.stack([xs, ys], 0)


def warp_grid_sample(feat, flow, padding_mode="zeros"):
    """공식 코드와 같은 방식: grid_sample(align_corners=True). feat (B,C,H,W), flow (B,2,H,W)."""
    _, _, h, w = feat.shape
    c = coords_grid(h, w, feat.dtype)[None] + flow
    grid = torch.stack([2 * c[:, 0] / (w - 1) - 1, 2 * c[:, 1] / (h - 1) - 1], -1)
    return F.grid_sample(feat, grid, mode="bilinear", padding_mode=padding_mode, align_corners=True)


def warp_gather(feat, flow, padding="zeros"):
    """grid_sample 없이 네 모서리를 직접 모아 선형 보간한다(독립 구현). padding: 'zeros' | 'border'."""
    b, ch, h, w = feat.shape
    c = coords_grid(h, w, feat.dtype)[None] + flow
    x, y = c[:, 0], c[:, 1]
    x0, y0 = torch.floor(x), torch.floor(y)
    fx, fy = x - x0, y - y0
    flat = feat.reshape(b, ch, h * w)
    out = torch.zeros_like(feat)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            xi, yi = x0 + dx, y0 + dy
            inside = ((xi >= 0) & (xi <= w - 1) & (yi >= 0) & (yi <= h - 1)).to(feat.dtype)
            xc, yc = xi.clamp(0, w - 1).long(), yi.clamp(0, h - 1).long()
            idx = (yc * w + xc).reshape(b, 1, h * w).expand(b, ch, h * w)
            val = torch.gather(flat, 2, idx).reshape(b, ch, h, w)
            weight = wx * wy
            if padding == "zeros":
                weight = weight * inside
            elif padding != "border":
                raise ValueError(padding)
            out = out + val * weight[:, None]
    return out


def inside_fraction(flow):
    """각 화소의 대응점 p+f 가 [0,W-1]x[0,H-1] 안에 있는지(1.0/0.0). (B,H,W)"""
    _, _, h, w = flow.shape
    c = coords_grid(h, w, flow.dtype)[None] + flow
    return ((c[:, 0] >= 0) & (c[:, 0] <= w - 1) & (c[:, 1] >= 0) & (c[:, 1] <= h - 1)).to(flow.dtype)


# ---------------------------------------------------------------- 상관 볼륨
def full_cost_volume(f1, f2, normalize=False):
    """V[b, y, x, y', x'] = F1[y,x] . F2[y',x']. 논문 3.1절의 V (h x w x h x w). normalize면 RAFT처럼 1/sqrt(d)."""
    v = torch.einsum("bcyx,bcij->byxij", f1, f2)
    return v / math.sqrt(f1.shape[1]) if normalize else v


def offsets(r):
    """L-infinity 반지름 r 안의 정수 오프셋 (dx, dy) 목록. 길이 (2r+1)^2, dy가 느리게 변한다."""
    return [(dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]


def partial_lookup_on_the_fly(f1, f2, flow, r):
    """부분 상관 볼륨을 볼륨 없이 계산: V_par[k] = F1_p . Warp(f + delta_k)_p. 출력 (B,(2r+1)^2,H,W)."""
    outs = []
    for dx, dy in offsets(r):
        shift = torch.tensor([dx, dy], dtype=flow.dtype).view(1, 2, 1, 1)
        outs.append((f1 * warp_grid_sample(f2, flow + shift)).sum(1))
    return torch.stack(outs, 1)


def partial_lookup_from_volume(volume, flow, r):
    """RAFT식: 전체 볼륨 V[b,y,x,:, :] 를 화소마다 2D 영상으로 보고 p+f+delta 에서 선형 보간한다."""
    b, h, w, h2, w2 = volume.shape
    img = volume.reshape(b * h * w, 1, h2, w2)
    outs = []
    base = coords_grid(h, w, volume.dtype)[None] + flow
    for dx, dy in offsets(r):
        cx = (base[:, 0] + dx).reshape(b * h * w)
        cy = (base[:, 1] + dy).reshape(b * h * w)
        grid = torch.stack([2 * cx / (w2 - 1) - 1, 2 * cy / (h2 - 1) - 1], -1).view(b * h * w, 1, 1, 2)
        s = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        outs.append(s.reshape(b, h, w))
    return torch.stack(outs, 1)


# ---------------------------------------------------------------- 메모리·계산 산술
def partial_channels(r):
    """L-infinity 반지름 r 안의 이웃 수 = (2r+1)^2. 논문 3.1절은 R^{h x w x (r^2)} 라고 쓴다(불일치)."""
    return (2 * r + 1) ** 2


def pyramid_factor(levels):
    """RAFT식 상관 피라미드(목표 쪽 두 축을 레벨마다 절반)의 저장량 배수 = sum 4^-l."""
    return sum(4.0 ** (-l) for l in range(levels))


def resolution_stats(height, width, stride, d, levels=4, r=4, bytes_per=4):
    """입력 height x width 에서 특징이 1/stride 해상도일 때 상관 볼륨과 워핑의 산술.

    full_*     : 전체(all-pairs) 볼륨 n x n 의 원소·바이트·MAC(한 번 만듦)
    unfold_*   : 부분 룩업을 "프레임 2 특징의 (2r+1)^2 창을 펼쳐서" 구현할 때 한 레벨·한 반복의 저장량 n (2r+1)^2 d
    lookup_*   : 반복 한 번의 부분 룩업. 채널 L(2r+1)^2, 볼륨 없이 계산할 때의 MAC (n L (2r+1)^2 d)
    warp_*     : 반복 한 번의 워핑. 채널 d, MAC은 네 모서리 가중합 4 n d
    """
    h, w = height // stride, width // stride
    n = h * w
    full_elems = n * n
    ch_lookup = levels * partial_channels(r)
    return {
        "stride": stride, "h": h, "w": w, "n_pixels": n,
        "full_elems": full_elems,
        "full_bytes": full_elems * bytes_per,
        "full_pyramid_bytes": int(full_elems * bytes_per * pyramid_factor(levels)),
        "full_macs": full_elems * d,
        "unfold_bytes": n * partial_channels(r) * d * bytes_per,
        "lookup_channels": ch_lookup,
        "lookup_out_bytes": n * ch_lookup * bytes_per,
        "lookup_macs": n * ch_lookup * d,
        "warp_channels": d,
        "warp_out_bytes": n * d * bytes_per,
        "warp_macs": 4 * n * d,
    }


def vit_tokens(height, width, feature_stride, patch):
    """특징 해상도 1/feature_stride 위에 patch x patch 패치를 쓸 때 토큰 수와 토큰의 입력 화소 간격."""
    stride = feature_stride * patch
    return (height // stride) * (width // stride), stride


# ---------------------------------------------------------------- 포착 범위 토이(학습 없음)
def _gauss_kernel(sigma):
    k = int(math.ceil(3 * sigma)) * 2 + 1
    x = torch.arange(k, dtype=torch.float64) - k // 2
    g = torch.exp(-0.5 * (x / sigma) ** 2)
    return (g / g.sum()).float()


def smooth_field(seed, channels, size, sigma):
    """고정 시드 가우스 잡음을 sigma로 흐리고 채널마다 단위 분산으로 맞춘 (C, size, size)."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(1, channels, size, size, generator=gen)
    if sigma > 0:
        k = _gauss_kernel(sigma)
        pad = len(k) // 2
        kx = k.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
        ky = k.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
        x = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), kx, groups=channels)
        x = F.conv2d(F.pad(x, (0, 0, pad, pad), mode="reflect"), ky, groups=channels)
    x = x[0]
    return (x - x.mean((1, 2), keepdim=True)) / x.std((1, 2), keepdim=True)


def shifted_pair(seed, channels, size, sigma, dx, dy, margin=16):
    """F2(q) = F1(q - D): 프레임 1의 점 p 는 프레임 2의 p + D 로 간다(참 흐름 = D, 상수). 순환 없이 큰 장에서 잘라 만든다."""
    big = smooth_field(seed, channels, size + 2 * margin, sigma)
    f1 = big[:, margin:margin + size, margin:margin + size]
    f2 = big[:, margin - dy:margin - dy + size, margin - dx:margin - dx + size]
    return f1[None].contiguous(), f2[None].contiguous()


def _box_mean(x, k):
    return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)


def gauss_newton_warp_step(f1, f2, flow, window=9):
    """워핑 한 번의 선형 읽기: e = F1 - Warp(f), J = 워프된 F2의 공간 기울기 -> 창 안 최소제곱으로 흐름 갱신.

    WAFT는 이 읽기를 학습된 ViT 갱신 모듈이 대신한다. 여기서는 고전적 반복 워핑(Brox 등)의 형태만 보인다.
    """
    e = f1 - warp_grid_sample(f2, flow)
    ex = torch.tensor([1.0, 0.0]).view(1, 2, 1, 1)
    ey = torch.tensor([0.0, 1.0]).view(1, 2, 1, 1)
    gx = (warp_grid_sample(f2, flow + ex) - warp_grid_sample(f2, flow - ex)) / 2
    gy = (warp_grid_sample(f2, flow + ey) - warp_grid_sample(f2, flow - ey)) / 2
    a11 = _box_mean((gx * gx).sum(1, keepdim=True), window)
    a12 = _box_mean((gx * gy).sum(1, keepdim=True), window)
    a22 = _box_mean((gy * gy).sum(1, keepdim=True), window)
    b1 = _box_mean((gx * e).sum(1, keepdim=True), window)
    b2 = _box_mean((gy * e).sum(1, keepdim=True), window)
    det = a11 * a22 - a12 * a12 + 1e-6
    ux = (a22 * b1 - a12 * b2) / det
    uy = (-a12 * b1 + a11 * b2) / det
    return flow + torch.cat([ux, uy], 1)


def iterate_warp_flow(f1, f2, iters=5, window=9):
    flow = torch.zeros(1, 2, *f1.shape[-2:])
    for _ in range(iters):
        flow = gauss_newton_warp_step(f1, f2, flow, window)
    return flow


def cost_volume_argmax_flow(f1, f2, r):
    """흐름 0에서 시작한 부분 상관 볼륨의 argmax 오프셋(정수). 참 흐름이 반지름 r 밖이면 표현할 수 없다.

    화소별 특징 노름 차이가 argmax를 흔들지 않게 채널 방향으로 L2 정규화(코사인)한 뒤 내적한다.
    """
    zero = torch.zeros(1, 2, *f1.shape[-2:])
    v = partial_lookup_on_the_fly(F.normalize(f1, dim=1), F.normalize(f2, dim=1), zero, r)
    k = v.argmax(1)[0]
    offs = torch.tensor(offsets(r), dtype=torch.float32)
    return offs[k].permute(2, 0, 1)[None]  # (1,2,H,W)


def interior_mask(size, dx, dy, margin):
    """p 와 p+D 가 모두 가장자리에서 margin 이상 떨어진 화소."""
    ys, xs = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    ok = (xs >= margin) & (xs < size - margin) & (ys >= margin) & (ys < size - margin)
    ok &= (xs + dx >= margin) & (xs + dx < size - margin) & (ys + dy >= margin) & (ys + dy < size - margin)
    return ok
