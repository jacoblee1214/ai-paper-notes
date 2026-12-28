"""3D Gaussian Splatting (Kerbl et al., 2023)의 순전파를 작게 구현한 토이.

학습하지 않는다. 논문의 식 4-6(공분산 분해, 투영), 식 2-3과 5절의 앞에서 뒤로 알파 합성,
6절의 타일 단위 정렬, 부록 C의 수치 안정 규칙, 부록 A의 미분 식을 PyTorch로 옮겼다.
CPU, float64 기본. 공식 CUDA 코드는 정적으로 읽고 같은 규칙을 `code_rules=True`로 옮겼다.

카메라 규약: 카메라 좌표는 x 오른쪽, y 아래, z 앞(3DGS 코드와 같다).
화소 (i, j)의 중심은 정수 좌표 (i, j)에 둔다(코드의 ndc2Pix 규약).
쿼터니언 순서는 (r, x, y, z)이다.
"""
import math

import torch

# ---------------------------------------------------------------- 공분산 (식 6)


def quat_to_rotmat(q, normalize=True):
    """쿼터니언 (r, x, y, z) -> 회전행렬 (식 10, 부록 A). normalize=False는 CUDA computeCov3D처럼
    들어온 q를 그대로 쓴다(공식 코드는 파이썬 쪽에서 미리 정규화한다)."""
    if normalize:
        q = q / q.norm(dim=-1, keepdim=True)
    r, x, y, z = q.unbind(-1)
    R = torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
            2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
            2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    )
    return R.reshape(q.shape[:-1] + (3, 3))


def scaled_rotation(scale, quat, normalize=True):
    """M = R S (S = diag(scale)). 열 k에 s_k를 곱한 것과 같다."""
    return quat_to_rotmat(quat, normalize) * scale[..., None, :]


def covariance_3d(scale, quat, normalize=True):
    """식 6: Sigma = R S S^T R^T = M M^T."""
    M = scaled_rotation(scale, quat, normalize)
    return M @ M.transpose(-1, -2)


# ---------------------------------------------------------------- 투영 (식 5)


def to_camera(mean, Wrot, tcam):
    """세계 좌표 -> 카메라 좌표. x_cam = W x + t."""
    return mean @ Wrot.transpose(-1, -2) + tcam


def jacobian_perspective(t, fx, fy):
    """투영 u = (fx x/z, fy y/z)의 t에서의 야코비안 J (2x3)."""
    x, y, z = t.unbind(-1)
    zero = torch.zeros_like(x)
    row0 = torch.stack([fx / z, zero, -fx * x / (z * z)], dim=-1)
    row1 = torch.stack([zero, fy / z, -fy * y / (z * z)], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def project_covariance(cov3d, mean, Wrot, tcam, fx, fy, lowpass=0.0, fov_clamp=None):
    """식 5: Sigma' = J W Sigma W^T J^T (2x2). 점의 카메라 좌표 t도 돌려준다.

    lowpass: 공식 코드가 2x2 대각에 더하는 상수(코드는 0.3, 논문 식 5에는 없다).
    fov_clamp: (tan_fovx, tan_fovy)를 주면 코드처럼 t.x/t.z를 +-1.3 tan으로 잘라 J에만 쓴다."""
    t = to_camera(mean, Wrot, tcam)
    tj = t
    if fov_clamp is not None:
        limx, limy = 1.3 * fov_clamp[0], 1.3 * fov_clamp[1]
        z = t[..., 2]
        tj = torch.stack(
            [torch.clamp(t[..., 0] / z, -limx, limx) * z, torch.clamp(t[..., 1] / z, -limy, limy) * z, z],
            dim=-1,
        )
    J = jacobian_perspective(tj, fx, fy)
    U = J @ Wrot
    cov2 = U @ cov3d @ U.transpose(-1, -2)
    if lowpass:
        cov2 = cov2 + lowpass * torch.eye(2, dtype=cov2.dtype)
    return cov2, t


def project_mean(t, fx, fy, cx, cy):
    return torch.stack([fx * t[..., 0] / t[..., 2] + cx, fy * t[..., 1] / t[..., 2] + cy], dim=-1)


# ---------------------------------------------------------------- 알파와 합성 (식 2-3)


def gaussian_alpha(pix, mean2d, cov2d, opacity):
    """화소 (P,2), 평균 (N,2), 공분산 (N,2,2), 불투명도 (N,) -> alpha (P,N).
    alpha = o exp(-1/2 d^T Sigma'^-1 d)  (식 3 아래 설명, 코드의 conic 계산)."""
    d = pix[:, None, :] - mean2d[None]
    inv = torch.linalg.inv(cov2d)
    power = -0.5 * torch.einsum("pni,nij,pnj->pn", d, inv, d)
    return opacity[None] * torch.exp(power)


def composite(alpha, color, bg=None, code_rules=False):
    """앞에서 뒤로 알파 합성. alpha (P,N)은 이미 깊이 오름차순이다. color는 (N,3) 또는 (P,N,3).
    C = sum_i T_i alpha_i c_i,  T_i = prod_{j<i} (1 - alpha_j)  (식 2).
    code_rules=True이면 CUDA renderCUDA의 규칙을 따른다: alpha를 0.99로 자르고, alpha < 1/255는 건너뛰고,
    T가 1e-4 아래로 내려가게 하는 Gaussian에서 그 화소를 끝낸다(부록 C의 0.9999)."""
    P, N = alpha.shape
    if color.dim() == 2:
        color = color[None].expand(P, N, color.shape[-1])
    if not code_rules:
        one_minus = 1 - alpha
        T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), one_minus[:, :-1]], dim=1), dim=1)
        C = (T[..., None] * alpha[..., None] * color).sum(dim=1)
        T_final = T[:, -1] * one_minus[:, -1]
    else:
        T = torch.ones(P, dtype=alpha.dtype)
        C = torch.zeros(P, color.shape[-1], dtype=alpha.dtype)
        done = torch.zeros(P, dtype=torch.bool)
        for j in range(N):
            a = torch.clamp(alpha[:, j], max=0.99)
            skip = (a < 1.0 / 255.0) | done
            test_T = T * (1 - a)
            stop = (~skip) & (test_T < 1e-4)
            done = done | stop
            use = (~skip) & (~stop)
            C = C + torch.where(use, a * T, torch.zeros_like(T))[:, None] * color[:, j]
            T = torch.where(use, test_T, T)
        T_final = T
    if bg is not None:
        C = C + T_final[:, None] * bg
    return C, T_final


def composite_back_to_front(alpha, color, bg=None):
    """뒤에서 앞으로 over 연산: C_i = alpha_i c_i + (1 - alpha_i) C_{i+1}. 앞에서 뒤로와 같은 값이다."""
    P, N = alpha.shape
    if color.dim() == 2:
        color = color[None].expand(P, N, color.shape[-1])
    C = torch.zeros(P, color.shape[-1], dtype=alpha.dtype) if bg is None else bg.expand(P, -1).clone()
    for j in range(N - 1, -1, -1):
        C = alpha[:, j : j + 1] * color[:, j] + (1 - alpha[:, j : j + 1]) * C
    return C


def nerf_quadrature(sigma, delta, color, bg=None):
    """NeRF의 구간 상수 구적 (식 1): C = sum_i T_i (1 - exp(-sigma_i delta_i)) c_i,
    T_i = exp(-sum_{j<i} sigma_j delta_j). sigma, delta: (P,N), color (P,N,3)."""
    tau = sigma * delta
    T = torch.exp(-(torch.cumsum(tau, dim=1) - tau))
    C = (T[..., None] * (1 - torch.exp(-tau))[..., None] * color).sum(dim=1)
    if bg is not None:
        C = C + torch.exp(-tau.sum(dim=1))[:, None] * bg
    return C


# ---------------------------------------------------------------- 장면 렌더링


def make_pixels(H, W):
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
    return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)


def prepare_splats(means, scales, quats, opacity, cam, lowpass=0.3, fov_clamp=None, near=0.2):
    """각 Gaussian을 화면으로 투영한다. cam = dict(Wrot, tcam, fx, fy, cx, cy).
    z <= near는 버린다(코드의 in_frustum). 깊이는 평균의 카메라 z이다(깊이 키)."""
    cov3d = covariance_3d(scales, quats)
    cov2d, t = project_covariance(cov3d, means, cam["Wrot"], cam["tcam"], cam["fx"], cam["fy"], lowpass, fov_clamp)
    keep = t[..., 2] > near
    mean2d = project_mean(t, cam["fx"], cam["fy"], cam["cx"], cam["cy"])
    return dict(cov3d=cov3d, cov2d=cov2d, mean2d=mean2d, depth=t[..., 2], keep=keep, opacity=opacity)


def render(means, scales, quats, opacity, colors, cam, H, W, bg=None, lowpass=0.3, fov_clamp=None,
           code_rules=False, order=None):
    """깊이(평균의 카메라 z) 오름차순으로 정렬해 모든 화소에 모든 Gaussian을 합성하는 조밀 렌더러.
    order를 주면 정렬 대신 그 순서를 쓴다(깊이 정렬 순서 실험용)."""
    sp = prepare_splats(means, scales, quats, opacity, cam, lowpass, fov_clamp)
    idx = torch.nonzero(sp["keep"]).squeeze(-1)
    if order is None:
        idx = idx[torch.argsort(sp["depth"][idx], stable=True)]
    else:
        idx = order
    pix = make_pixels(H, W)
    alpha = gaussian_alpha(pix, sp["mean2d"][idx], sp["cov2d"][idx], opacity[idx])
    C, T = composite(alpha, colors[idx], bg, code_rules)
    return C.reshape(H, W, -1), T.reshape(H, W), idx


# ---------------------------------------------------------------- 타일 래스터화 (6절, 부록 C)

TILE = 16


def screen_radius(cov2d):
    """코드의 반지름: lambda_max = mid + sqrt(max(0.1, mid^2 - det)), radius = ceil(3 sqrt(lambda_max)).
    max(0.1, .)는 수치 안정용이라 둥근 작은 Gaussian의 반지름을 키운다."""
    a, b, c = cov2d[..., 0, 0], cov2d[..., 0, 1], cov2d[..., 1, 1]
    det = a * c - b * b
    mid = 0.5 * (a + c)
    lam1 = mid + torch.sqrt(torch.clamp(mid * mid - det, min=0.1))
    lam2 = mid - torch.sqrt(torch.clamp(mid * mid - det, min=0.1))
    return torch.ceil(3.0 * torch.sqrt(torch.maximum(lam1, lam2))).to(torch.int64)


def tile_rect(mean2d, radius, grid_x, grid_y):
    """코드의 getRect: [rect_min, rect_max) 타일 범위."""
    px, py = mean2d[..., 0], mean2d[..., 1]
    r = radius.to(mean2d.dtype)

    def f(v, hi):  # CUDA의 (int) 캐스트는 0 쪽으로 자른다
        return torch.clamp(torch.trunc(v / TILE).to(torch.int64), 0, hi)

    rect_min = torch.stack([f(px - r, grid_x), f(py - r, grid_y)], dim=-1)
    rect_max = torch.stack([f(px + r + TILE - 1, grid_x), f(py + r + TILE - 1, grid_y)], dim=-1)
    return rect_min, rect_max


def depth_bits(depth):
    """float32 깊이의 비트 패턴(양수에서는 부동소수 순서와 정수 순서가 같다)."""
    return depth.to(torch.float32).view(torch.int32).to(torch.int64)


def bin_gaussians(mean2d, cov2d, depth, keep, H, W, radius=None):
    """각 Gaussian을 겹치는 타일마다 한 번씩 복제하고 키 = (타일 ID << 32) | 깊이 비트로 한 번에 정렬한다.
    돌려주는 것: 정렬된 Gaussian 색인 point_list, 타일별 [start, end) ranges, 복제 수 num_rendered."""
    grid_x, grid_y = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
    if radius is None:
        radius = screen_radius(cov2d)
    rmin, rmax = tile_rect(mean2d, radius, grid_x, grid_y)
    keys, vals = [], []
    db = depth_bits(depth)
    for i in torch.nonzero(keep).squeeze(-1).tolist():
        for ty in range(int(rmin[i, 1]), int(rmax[i, 1])):
            for tx in range(int(rmin[i, 0]), int(rmax[i, 0])):
                keys.append(((ty * grid_x + tx) << 32) | int(db[i]))
                vals.append(i)
    if not keys:
        return dict(point_list=torch.zeros(0, dtype=torch.int64), keys=torch.zeros(0, dtype=torch.int64),
                    ranges=torch.zeros(grid_x * grid_y, 2, dtype=torch.int64), num_rendered=0,
                    grid=(grid_x, grid_y), tiles_touched=torch.zeros_like(radius))
    keys = torch.tensor(keys, dtype=torch.int64)
    vals = torch.tensor(vals, dtype=torch.int64)
    order = torch.argsort(keys, stable=True)
    keys, vals = keys[order], vals[order]
    tile_of = keys >> 32
    ranges = torch.zeros(grid_x * grid_y, 2, dtype=torch.int64)
    for k in range(len(keys)):  # identifyTileRanges
        t = int(tile_of[k])
        if k == 0 or tile_of[k - 1] != tile_of[k]:
            ranges[t, 0] = k
        if k == len(keys) - 1 or tile_of[k + 1] != tile_of[k]:
            ranges[t, 1] = k + 1
    touched = ((rmax - rmin).prod(dim=-1)) * keep.to(torch.int64)
    return dict(point_list=vals, keys=keys, ranges=ranges, num_rendered=len(keys), grid=(grid_x, grid_y),
                tiles_touched=touched)


def render_tiled(means, scales, quats, opacity, colors, cam, H, W, bg=None, lowpass=0.3, fov_clamp=None,
                 code_rules=True, radius_override=None):
    """타일마다 자기 목록의 Gaussian만 앞에서 뒤로 합성한다. 조밀 렌더러와 다른 점은
    (1) 3 sigma 반지름 밖의 화소-Gaussian 쌍을 빼는 것, (2) 정렬을 타일 안에서 Gaussian 평균 깊이로 하는 것뿐이다."""
    sp = prepare_splats(means, scales, quats, opacity, cam, lowpass, fov_clamp)
    binning = bin_gaussians(sp["mean2d"], sp["cov2d"], sp["depth"], sp["keep"], H, W, radius_override)
    grid_x, grid_y = binning["grid"]
    out = torch.zeros(H, W, colors.shape[-1], dtype=torch.float64)
    Tfin = torch.ones(H, W, dtype=torch.float64)
    for ty in range(grid_y):
        for tx in range(grid_x):
            s, e = binning["ranges"][ty * grid_x + tx].tolist()
            ys = torch.arange(ty * TILE, min((ty + 1) * TILE, H), dtype=torch.float64)
            xs = torch.arange(tx * TILE, min((tx + 1) * TILE, W), dtype=torch.float64)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            pix = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
            ids = binning["point_list"][s:e]
            if len(ids) == 0:
                C = torch.zeros(len(pix), colors.shape[-1], dtype=torch.float64)
                T = torch.ones(len(pix), dtype=torch.float64)
                if bg is not None:
                    C = C + bg
            else:
                a = gaussian_alpha(pix, sp["mean2d"][ids], sp["cov2d"][ids], opacity[ids])
                C, T = composite(a, colors[ids], bg, code_rules)
            out[ys.long()[:, None], xs.long()[None, :]] = C.reshape(len(ys), len(xs), -1)
            Tfin[ys.long()[:, None], xs.long()[None, :]] = T.reshape(len(ys), len(xs))
    return out, Tfin, binning


def tiles_touched_expected(radius_px):
    """위치가 무작위일 때 코드의 getRect가 한 축에서 복제하는 타일 수의 기댓값: (2r + 15)/16.
    E[floor(u + c) - floor(u)] = c 이므로 한 축 기댓값은 (2r + TILE - 1)/TILE이다. 화면 가장자리 잘림은 무시한다."""
    return ((2.0 * radius_px + TILE - 1) / TILE) ** 2


# ---------------------------------------------------------------- 메모리 산술 (rasterizer_impl.h/.cu)

# GeometryState::fromChunk가 Gaussian 하나에 잡는 바이트 (공식 CUDA 코드)
GEOMETRY_FIELDS = dict(depths=4, clamped=3, internal_radii=4, means2D=8, cov3D=24, conic_opacity=16, rgb=12,
                       tiles_touched=4, point_offsets=4)
# BinningState: 복제 하나(타일-Gaussian 쌍)당 키 2벌(uint64), 값 2벌(uint32)
BINNING_FIELDS = dict(keys_unsorted=8, keys=8, values_unsorted=4, values=4)
# ImageState: 화소당 accum_alpha, n_contrib. ranges(uint2)는 코드가 width*height개를 잡는다(타일 수로 충분한데도)
IMAGE_FIELDS_PER_PIXEL = dict(accum_alpha=4, n_contrib=4, ranges=8)
# 학습되는 매개변수: 위치 3 + SH 3x16 + 불투명도 1 + 스케일 3 + 회전 4 = 59 float32
PARAMS_PER_GAUSSIAN = 3 + 48 + 1 + 3 + 4


def rasterizer_bytes(P, num_rendered, H, W, sort_temp_per_instance=12):
    """순전파 한 번이 잡는 래스터라이저 버퍼 바이트. sort_temp_per_instance는 CUB 기수 정렬이
    (분리된 입출력 배열을 받을 때) 내부에 두는 보조 키·값 배열 추정치(키 8 + 값 4)이다. 실측 아님."""
    geom = P * sum(GEOMETRY_FIELDS.values())
    binning = num_rendered * (sum(BINNING_FIELDS.values()) + sort_temp_per_instance)
    image = H * W * sum(IMAGE_FIELDS_PER_PIXEL.values())
    return dict(geometry=geom, binning=binning, image=image, total=geom + binning + image)


def training_state_bytes(P):
    """매개변수 + 기울기 + Adam 두 모멘트 + 밀도화 통계(xyz_gradient_accum, denom, max_radii2D)."""
    return P * (4 * PARAMS_PER_GAUSSIAN * 4 + 12)


def recover_transmittance(final_T, alpha_back_to_front):
    """부록 C의 역전파 요령: 순전파가 저장한 최종 T를 뒤에서부터 (1 - alpha)로 나누어 각 단계의 T를 복원한다.
    (논문 본문은 'alpha로 나눈다'고 쓰지만 공식 backward.cu는 T = T / (1 - alpha)이다.)"""
    T = final_T
    out = []
    for a in alpha_back_to_front:
        T = T / (1 - a)
        out.append(T)
    return out
