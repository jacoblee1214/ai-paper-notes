"""pi3 (arXiv:2507.13347) 순열 등변 구조의 작은 torch 토이 검산. 무작위 가중치, CPU, 사전학습 가중치 없음.

구조는 공식 코드(pi3/models/pi3.py)의 골격만 줄인 것이다: 뷰별 패치 임베딩 -> 프레임 어텐션과 전역 어텐션을 번갈아 쌓음
(뷰 순서에 의존하는 항 없음) -> 뷰별 디코더 -> 국소 점 지도(xy*z, z)와 카메라 자세(9D -> SVD 직교화, 평행이동 3).
비교용 변형 'ref'는 VGGT처럼 첫 뷰에만 기준 토큰과 기준 임베딩을 더한다(기준 시점 방식).

  E1  식 2: 모든 순열(N=4, 24개)에서 phi(P x) = P phi(x) 오차. float64 / float32 / bfloat16
  E2  표 6 방식: N개 뷰를 번갈아 첫 뷰로 두고 지표의 표준편차 (등변 구조와 기준 방식 비교)
  E3  같은 영상 두 장이면 출력이 같아야 한다(대칭성의 직접 결과)
  E4  식 7~10: 상대 자세 손실이 세계 좌표계 강체 변환 G와 전체 스케일 s에 불변인지 (공식 CameraLoss 식 그대로)
  E6  그림 4의 회전 고유값 분석이 전역 회전 게이지에 의존하는지 (요 궤도, 격자 위 G, 표본 추출 없음)
  E5  학습 코드의 GT 정규화(첫 프레임 좌표계의 평균 점 거리)가 기준 프레임 선택에 따라 얼마나 변하는지 (합성 장면)

실행: OMP_NUM_THREADS=1 python3 analysis/equivariance_toy.py   (torch, numpy, CPU, 수 초, 메모리 약 0.2 GB)
결과: analysis/equivariance_toy_results.json
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)
OUT = {}
HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------ 토이 모델
class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.qkv, self.proj = h, nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):  # x: (B, T, d)
        B, T, d = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-2, -1) / math.sqrt(d // self.h)).softmax(-1)
        return self.proj((a @ v).transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attn(d, h)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


def svd_orth(m):  # 공식 CameraHead.svd_orthogonalize와 같은 아이디어 (float32 이상에서)
    m = m.reshape(-1, 3, 3).double()  # SVD는 항상 float64로 (공식 코드는 float32)
    m = torch.nn.functional.normalize(m, p=2, dim=-1).transpose(-1, -2)
    u, _, v = torch.svd(m)
    det = torch.det(v @ u.transpose(-2, -1))
    v = torch.cat([v[:, :, :-1], v[:, :, -1:] * det.view(-1, 1, 1)], dim=2)
    return v @ u.transpose(-2, -1)


class Toy(nn.Module):
    def __init__(self, ref=False, d=32, h=4, depth=4, grid=4, patch=4):
        super().__init__()
        self.ref, self.grid, self.patch, self.d = ref, grid, patch, d
        self.embed = nn.Linear(patch * patch * 3, d)
        self.pos = nn.Parameter(torch.randn(1, grid * grid, d) * 0.1)  # 공간 위치만, 프레임 번호 없음
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(depth)])
        self.dec = Block(d, h)
        self.pt = nn.Linear(d, patch * patch * 3)
        self.cam = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 12))
        if ref:  # 기준 시점 표시: 첫 뷰의 모든 토큰에 더하는 임베딩 + 첫 뷰의 카메라 토큰
            self.ref_emb = nn.Parameter(torch.randn(1, 1, d))
            self.cam_tok = nn.Parameter(torch.randn(1, 1, d))

    def forward(self, imgs):  # imgs: (N, 3, H, W) 한 장면
        N = imgs.shape[0]
        p, g = self.patch, self.grid
        x = imgs.reshape(N, 3, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(N, g * g, 3 * p * p)
        x = self.embed(x) + self.pos
        if self.ref:
            x = torch.cat([x[:1] + self.ref_emb, x[1:]], 0)
            tok = torch.cat([self.cam_tok.expand(1, 1, -1), torch.zeros(N - 1, 1, self.d, dtype=x.dtype)], 0)
            x = torch.cat([tok, x], 1)  # (N, 1+g*g, d)
        T = x.shape[1]
        for i, blk in enumerate(self.blocks):
            if i % 2 == 0:
                x = blk(x)  # 프레임 어텐션: 뷰마다 따로
            else:
                x = blk(x.reshape(1, N * T, -1)).reshape(N, T, -1)  # 전역 어텐션
        x = self.dec(x)  # 뷰별 디코더 (뷰 안에서만 어텐션)
        if self.ref:
            x = x[:, 1:]
        pts = self.pt(x)  # 뷰, 패치, p*p*3 (모델 dtype 그대로: 반올림으로 차이가 가려지지 않게 한다)
        xy, z = pts.reshape(N, g * g, p * p, 3)[..., :2], torch.exp(pts.reshape(N, g * g, p * p, 3)[..., 2:])
        local = torch.cat([xy * z, z], -1)
        c = self.cam(x.mean(1))
        R = svd_orth(c[:, :9])
        t = c[:, 9:12].double()
        T4 = torch.zeros(N, 4, 4, dtype=torch.float64)
        T4[:, :3, :3], T4[:, :3, 3], T4[:, 3, 3] = R, t, 1.0
        return T4, local


def run(model, imgs, dtype):
    m = model.to(dtype)
    with torch.no_grad():
        T, X = m(imgs.to(dtype))
    return T.double(), X.double()


def rel_err(a, b):
    return float((a - b).abs().max() / (b.abs().max() + 1e-30))


# ------------------------------------------------------------------ E1, E2, E3
def e1_e2_e3():
    torch.manual_seed(0)
    N = 4
    imgs = torch.rand(N, 3, 16, 16, dtype=torch.float64)
    res = {}
    for name, ref in (("pi3_equivariant", False), ("ref_based", True)):
        torch.manual_seed(1)
        base = Toy(ref=ref).double()
        sd = {k: v.clone() for k, v in base.state_dict().items()}
        for dt_name, dt in (("float64", torch.float64), ("float32", torch.float32), ("bfloat16", torch.bfloat16)):
            m = Toy(ref=ref)
            m.load_state_dict(sd)
            T0, X0 = run(m, imgs, dt)
            worst_T = worst_X = 0.0
            for perm in itertools.permutations(range(N)):
                perm = list(perm)
                T1, X1 = run(m, imgs[perm], dt)
                worst_T = max(worst_T, rel_err(T1, T0[perm]))
                worst_X = max(worst_X, rel_err(X1, X0[perm]))
            res.setdefault(name, {})[dt_name] = {"max_rel_err_pose": worst_T, "max_rel_err_points": worst_X}
    OUT["E1_equivariance_error_all_24_perms"] = res

    # E2: 표 6 방식. 각 뷰를 첫 뷰로 두고(나머지는 원래 순서), 두 지표의 표준편차.
    #   지표 a: 뷰 0과 뷰 1 사이 상대 회전 각도(도), 지표 b: 모든 뷰의 국소 깊이 z 평균
    e2 = {}
    for name, ref in (("pi3_equivariant", False), ("ref_based", True)):
        torch.manual_seed(1)
        sd = Toy(ref=ref).double().state_dict()
        sd = {k: v.clone() for k, v in sd.items()}
        for dt_name, dt in (("float64", torch.float64), ("float32", torch.float32), ("bfloat16", torch.bfloat16)):
            m = Toy(ref=ref)
            m.load_state_dict(sd)
            ang, zbar, tnorm = [], [], []
            for first in range(N):
                order = [first] + [i for i in range(N) if i != first]
                T, X = run(m, imgs[order], dt)
                inv = [order.index(i) for i in range(N)]  # 원래 뷰 번호로 되돌림
                T, X = T[inv], X[inv]
                Rr = T[0, :3, :3].T @ T[1, :3, :3]
                ang.append(math.degrees(math.acos(max(-1, min(1, (float(torch.trace(Rr)) - 1) / 2)))))
                zbar.append(float(X[..., 2].mean()))
                rel = torch.linalg.inv(T[0]) @ T[1]
                tnorm.append(float(rel[:3, 3].norm()))
            e2.setdefault(name, {})[dt_name] = {
                "std_rel_rot_deg_view0_view1": float(np.std(ang, ddof=0)),
                "std_mean_local_depth": float(np.std(zbar, ddof=0)),
                "std_rel_trans_norm_view0_view1": float(np.std(tnorm, ddof=0)),
                "mean_rel_rot_deg": float(np.mean(ang)),
                "mean_local_depth": float(np.mean(zbar)),
            }
    OUT["E2_std_over_which_view_is_first"] = e2

    # E3: 같은 영상 두 장
    torch.manual_seed(1)
    m = Toy(ref=False).double()
    im = imgs.clone()
    im[1] = im[0]
    T, X = run(m, im, torch.float64)
    torch.manual_seed(1)
    mr = Toy(ref=True).double()
    Tr, Xr = run(mr, im, torch.float64)
    OUT["E3_duplicate_images"] = {
        "pi3_equivariant_max_abs_diff_pose": float((T[0] - T[1]).abs().max()),
        "pi3_equivariant_max_abs_diff_points": float((X[0] - X[1]).abs().max()),
        "ref_based_max_abs_diff_pose": float((Tr[0] - Tr[1]).abs().max()),
    }


# ------------------------------------------------------------------ E4: 상대 자세 손실의 게이지 불변성
def rand_rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def se3(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def se3_inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return se3(R.T, -R.T @ t)


def camera_loss(pred, gt, scale, alpha=100.0, delta=0.1):
    """공식 CameraLoss.forward(training 브랜치 pi3/models/loss.py)와 같은 계산: 예측 평행이동에 scale, 모든 순서쌍의
    상대 자세 w2c_i * c2w_j 를 비교. rot: 평균 acos, trans: Huber(delta)."""
    N = len(pred)
    P = pred.copy()
    P[:, :3, 3] *= scale
    rots, trs = [], []
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            rp, rg = se3_inv(P[i]) @ P[j], se3_inv(gt[i]) @ gt[j]
            c = (np.trace(rp[:3, :3].T @ rg[:3, :3]) - 1) / 2
            rots.append(math.acos(min(1 - 1e-6, max(-1 + 1e-6, c))))
            d = np.abs(rp[:3, 3] - rg[:3, 3])
            trs.append(np.where(d < delta, 0.5 * d * d / delta, d - 0.5 * delta).mean())
    return alpha * float(np.mean(trs)) + float(np.mean(rots))


def e4():
    rng = np.random.default_rng(0)
    N = 6
    gt = np.stack([se3(rand_rot(rng), rng.normal(size=3)) for _ in range(N)])
    G = se3(rand_rot(rng), rng.normal(size=3) * 5)  # 세계 좌표계 강체 변환
    s = 3.7  # 전체 스케일 (예측은 1/s 단위)
    pred_exact = gt.copy()
    pred_gauge = np.stack([G @ T for T in gt])  # 예측이 세계 좌표계 G만큼 다름
    pred_gauge_scaled = pred_gauge.copy()
    pred_gauge_scaled[:, :3, 3] /= s  # 거기에 스케일까지 다름 (예측 단위가 1/s)
    # 예측이 SE(3) 안에 있어야 하므로 스케일은 평행이동에만 반영 (공식 출력도 그렇다)
    noisy = gt.copy()
    noisy[:, :3, 3] += rng.normal(size=(N, 3)) * 0.05
    res = {
        "loss_exact": camera_loss(pred_exact, gt, 1.0),
        "loss_rigid_gauge_G": camera_loss(pred_gauge, gt, 1.0),
        "loss_rigid_gauge_and_scale_with_s_star": camera_loss(pred_gauge_scaled, gt, s),
        "loss_rigid_gauge_and_scale_with_s_star_wrong": camera_loss(pred_gauge_scaled, gt, 1.0),
        "loss_noisy_reference": camera_loss(noisy, gt, 1.0),
        "loss_noisy_after_G": camera_loss(np.stack([G @ T for T in noisy]), gt, 1.0),
    }
    # 일반 가역 행렬(아핀) A를 왼쪽에 곱해도 상대 자세 식 (A T_i)^-1 (A T_j) = T_i^-1 T_j 는 같다 (식 자체의 성질).
    A = np.eye(4)
    A[:3, :3] = rng.normal(size=(3, 3)) + 3 * np.eye(3)
    A[:3, 3] = rng.normal(size=3)
    lhs = np.linalg.inv(A @ gt[0]) @ (A @ gt[1])
    rhs = np.linalg.inv(gt[0]) @ gt[1]
    res["generic_affine_left_factor_cancels_max_abs"] = float(np.abs(lhs - rhs).max())
    # 그러나 네트워크 출력은 SVD로 직교화한 SE(3)이므로 실제 자유도는 Sim(3)=SE(3)와 전체 스케일이다.
    res["note"] = "식 7은 임의의 가역 왼쪽 인수에 불변이지만, 출력 공간이 SE(3)이라 실질 자유도는 강체 변환 6개와 스케일 1개(Sim(3), 7개)다."
    OUT["E4_relative_pose_loss_gauge_invariance"] = res


# ------------------------------------------------------------------ E5: 학습 코드 GT 정규화의 기준 프레임 의존성
def e5():
    rng = np.random.default_rng(3)
    out = {}
    for name, (n_cam, radius, depth_lo, depth_hi) in {
        "arc_baseline_small(r=0.5,depth 2-6)": (8, 0.5, 2.0, 6.0),
        "arc_baseline_large(r=3,depth 2-6)": (8, 3.0, 2.0, 6.0),
        "arc_baseline_xlarge(r=10,depth 2-6)": (8, 10.0, 2.0, 6.0),
    }.items():
        # 카메라: 반지름 radius 의 호 위, 장면 중심(0,0,5)을 바라봄(회전은 생략, 평행이동만 중요). 점: 각 카메라 시야 안.
        ang = np.linspace(-0.6, 0.6, n_cam)
        centers = np.stack([radius * np.sin(ang), np.zeros(n_cam), radius * (1 - np.cos(ang))], 1)
        Rs = []
        for a in ang:  # y축 회전으로 중심을 향함
            Rs.append(np.array([[np.cos(-a), 0, np.sin(-a)], [0, 1, 0], [-np.sin(-a), 0, np.cos(-a)]]))
        pts_world = []
        for i in range(n_cam):
            d = rng.uniform(depth_lo, depth_hi, size=400)
            xy = rng.uniform(-0.4, 0.4, size=(400, 2)) * d[:, None]
            loc = np.concatenate([xy, d[:, None]], 1)
            pts_world.append(loc @ Rs[i].T + centers[i])
        nf = []
        for ref in range(n_cam):  # ref 카메라 좌표계(첫 프레임)로 옮긴 점들의 평균 거리 = 학습 코드의 norm_factor
            allp = np.concatenate(pts_world, 0)
            p_ref = (allp - centers[ref]) @ Rs[ref]
            nf.append(float(np.linalg.norm(p_ref, axis=1).mean()))
        nf = np.array(nf)
        out[name] = {"norm_factor_min": float(nf.min()), "norm_factor_max": float(nf.max()),
                     "max_over_min": float(nf.max() / nf.min()), "cv": float(nf.std() / nf.mean())}
    out["note"] = ("합성 장면의 예시일 뿐 실제 데이터의 분포가 아니다. 예측은 자기 국소 점 평균 거리로 정규화(기준 무관)하고 "
                   "GT는 첫 프레임 좌표계 평균 거리로 정규화한다. 점 손실은 s*로 스케일을 맞추므로 영향이 없지만 "
                   "Huber(delta=0.1) 평행이동 손실의 단위가 첫 프레임 선택에 따라 달라진다.")
    OUT["E5_gt_normalization_depends_on_first_frame"] = out


# ------------------------------------------------------------------ E6: 회전 축-각 벡터 PCA의 게이지 의존성
def axis_angle(R):
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if ang < 1e-12:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(ang))
    return ang * w


def rz(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])


def rx(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s_], [0, s_, c]])


def ry(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, 0, s_], [0, 1.0, 0], [-s_, 0, c]])


def e6():
    """그림 4/부록 A.3은 절대 회전을 축-각 벡터로 바꿔 PCA한다. 절대 회전은 세계 좌표계 G에 따라 R_i -> R_G R_i 로 바뀐다
    (식 7의 상대 자세는 불변). 같은 궤도(요 -60도..60도, 25프레임)를 G만 바꿔 PCA 스펙트럼이 얼마나 변하는지 센다."""
    thetas = np.deg2rad(np.linspace(-60, 60, 25))
    shares, rows = [], []
    for az in range(0, 181, 30):
        for el in (0, 30, 60, 90):
            G = rz(math.radians(az)) @ rx(math.radians(el))
            V = np.stack([axis_angle(G @ ry(t)) for t in thetas])
            Vc = V - V.mean(0)
            ev = np.sort(np.linalg.eigvalsh(Vc.T @ Vc / len(V)))[::-1]
            sh = ev / ev.sum()
            shares.append(float(sh[0]))
            rows.append({"G_rz_deg": az, "G_rx_deg": el, "eigs": [round(float(x), 5) for x in ev], "pc1_share": round(float(sh[0]), 4)})
    OUT["E6_axis_angle_pca_depends_on_gauge"] = {
        "orbit": "카메라 25개, 요 각 -60..60도 (G=I이면 축-각 벡터는 한 직선 위)",
        "pc1_share_min": min(shares), "pc1_share_max": max(shares), "n_gauges": len(shares),
        "rows_first_8": rows[:8],
        "note": "절대 회전의 축-각 PCA 고유값은 게이지(세계 좌표 회전)에 따라 달라진다. 그림 4가 VGGT(첫 카메라 기준)와 pi3(네트워크가 정한 게이지)를 같은 PCA로 비교한 것이 게이지에 불변인 척도가 아니다."}


if __name__ == "__main__":
    e1_e2_e3()
    e4()
    e5()
    e6()
    (HERE / "equivariance_toy_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False))
    print(json.dumps(OUT, indent=1, ensure_ascii=False))
