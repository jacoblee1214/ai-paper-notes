"""광선 지도에서 카메라 파라미터를 복원하는 식 검산 (numpy만).

논문 §3.1 식 (1)(2)와 공식 코드의 복원(utils/ray_utils.py)을 같은 합성 광선 지도에 적용해 정확 복원이 되는지 본다.
실행: python3 -I analysis/ray_recovery.py -> analysis/ray_recovery_results.json
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("ray_recovery_results.json")
rng = np.random.default_rng(0)


def rot(axis_angle):
    th = np.linalg.norm(axis_angle)
    if th < 1e-12:
        return np.eye(3)
    k = axis_angle / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def make_camera(W=64, H=48, fx=70.0, fy=66.0, cx=30.0, cy=26.0, aa=(0.4, -0.7, 0.2), t=(0.3, -0.2, 1.1)):
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    R = rot(np.array(aa))  # 카메라 -> 세계 회전 (논문 d = R K^-1 p 의 R)
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    p = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)  # (N,3)
    return K, R, np.array(t), p, W, H


def ray_map(K, R, t, p):
    """논문 §3.1: 방향 d = R K^-1 p (정규화하지 않음), 원점 = 카메라 중심 t."""
    d = (R @ np.linalg.inv(K) @ p.T).T
    o = np.tile(t, (len(p), 1))
    return o, d


def dlt_cross(src, dst):
    """식 (2): min ||H p x d||, ||H||=1 의 선형 해 (DLT, 외적 형태)."""
    rows = []
    for (x, y, z), (a, b, c) in zip(src, dst):
        # [d]_x H p = 0
        P = np.array([x, y, z])
        S = np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])
        rows.append(np.kron(S, P[None, :]))  # (3,9) rows for h flattened row-major
    A = np.concatenate(rows, 0)
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    H = Vt[-1].reshape(3, 3)
    H = H * np.sign(np.linalg.det(H))  # H 의 부호는 임의이므로 det>0 으로 고정
    return H / np.linalg.norm(H)


def rq(M):
    """M = R_upper @ Q (Q 직교). numpy QR만 사용."""
    P = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0.0]])
    Qt, Rt = np.linalg.qr((P @ M).T)
    Ru = P @ Rt.T @ P
    Q = P @ Qt.T
    # 대각 양수 정규화
    s = np.sign(np.diag(Ru))
    s[s == 0] = 1
    Ru = Ru * s[None, :]
    Q = Q * s[:, None]
    return Ru, Q


def qr_pos(M):
    Q, Rr = np.linalg.qr(M)
    s = np.sign(np.diag(Rr))
    return Q * s[None, :], Rr * s[:, None]


def err(A, B):
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


R_out = {}
K, R, t, p, W, H = make_camera()
o, d = ray_map(K, R, t, p)

# 식 (1): 원점 평균
R_out["eq1_center_error"] = float(np.linalg.norm(o.mean(0) - t))

# 식 (2): DLT 해
Hs = dlt_cross(p, d)
C = R @ np.linalg.inv(K)
R_out["eq2_dlt_proportional_to_R_Kinv"] = err(Hs / Hs[2, 2] * C[2, 2], C)  # 스케일 맞춘 비교

# (a) 논문 문장 그대로: H = K R 로 보고 RQ 분해 -> K, R
Ku, Rq = rq(Hs)
Ka = Ku / Ku[2, 2]
R_out["paper_literal_RQ(H*)"] = {"K_rel_err": err(Ka, K), "R_rel_err": err(Rq, R), "K_est": Ka.round(3).tolist()}

# (b) 같은 d = R K^-1 p 정의에서 H* = R K^-1 이므로 QR(H*) = (R, K^-1) 로 분해
Qh, Uh = qr_pos(Hs)
Kb = np.linalg.inv(Uh)
Kb = Kb / Kb[2, 2]
R_out["corrected_QR(H*)"] = {"K_rel_err": err(Kb, K), "R_rel_err": err(Qh, R)}

# (c) 같은 결과: H*^-1 = K R^T 를 RQ 분해
Kc, Qc = rq(np.linalg.inv(Hs))
Kc = Kc / Kc[2, 2]
R_out["corrected_RQ(inv H*)"] = {"K_rel_err": err(Kc, K), "R_rel_err": err(Qc.T, R)}

# 공식 코드 방식: 정규화 격자 [-1,1], 방향 = 앞 3채널, QL 분해, f = 1/L00, pp = L20 (+1)
def ql(A):
    P = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0.0]])
    Qt, Rt = np.linalg.qr(A @ P)
    Q = Qt @ P
    L = P @ Rt @ P
    s = np.sign(np.diag(L))
    return Q * s[None, :], L * s[:, None]


def code_style(Kmat, Rmat, W, H, cx_off):
    """코드의 get 격자: x,y in [-1+dx, 1-dx], 방향 = R K_n^-1 p_n (K_n 은 폭 2로 정규화한 내부 파라미터)."""
    nx, ny = W, H
    dx, dy = 1 / nx, 1 / ny
    xs = np.linspace(-1 + dx, 1 - dx, nx)
    ys = np.linspace(-1 + dy, 1 - dy, ny)
    X, Y = np.meshgrid(xs, ys)
    pn = np.stack([X, Y, np.ones_like(X)], -1).reshape(-1, 3)
    # 픽셀 K 를 정규화 좌표(폭 W -> 2, 높이 H -> 2)로 옮긴 K_n
    S = np.array([[2 / W, 0, -1], [0, 2 / H, -1], [0, 0, 1.0]])
    Kn = S @ Kmat @ np.linalg.inv(np.diag([1.0, 1.0, 1.0]))
    # 픽셀 -> 정규화 변환: p_n = S p  => K_n = S K S_inv_pixel? 직접: d = R K^-1 p = R K^-1 S^-1 p_n
    Hn = Rmat @ np.linalg.inv(Kmat) @ np.linalg.inv(S)  # p_n -> d
    d = (Hn @ pn.T).T
    Hest = dlt_cross(pn, d)
    Hest = Hest * np.sign(np.linalg.det(Hest))
    Qh, Lh = ql(Hest)
    Lh = Lh / Lh[2, 2]
    f = np.array([Lh[0, 0], Lh[1, 1]])
    pp = np.array([Lh[2, 0], Lh[2, 1]])
    fx_pix = (1 / f[0]) / 2 * W
    fy_pix = (1 / f[1]) / 2 * H
    cx_pix = (pp[0] + 1.0) * W * 0.5
    cy_pix = (pp[1] + 1.0) * H * 0.5
    return Qh, (fx_pix, fy_pix, cx_pix, cy_pix), Hest, Hn


Qc_, est, Hest, Hn = code_style(K, R, W, H, 0)
R_out["code_style_QL"] = {
    "true_fx_fy_cx_cy": [70.0, 66.0, 30.0, 26.0],
    "est_fx_fy_cx_cy": [round(float(x), 4) for x in est],
    "R_rel_err_vs_true": err(Qc_, R),
    "R_rel_err_vs_transpose": err(Qc_, R.T),
}

# 주점이 정확히 중앙이면 L20, L21 이 0 이고 소거되므로 구별이 안 되는지 확인
Kc2, Rc2, tc2, pc2, W2, H2 = make_camera(cx=32.0, cy=24.0)
Qd, est2, _, _ = code_style(Kc2, Rc2, W2, H2, 0)
R_out["code_style_QL_center_pp"] = {
    "true_fx_fy_cx_cy": [70.0, 66.0, 32.0, 24.0],
    "est_fx_fy_cx_cy": [round(float(x), 4) for x in est2],
    "R_rel_err_vs_true": err(Qd, Rc2),
}

# 잡음 민감도 (논문식 보정판 QR(H*)): 방향에 상대 잡음 s 를 더한 뒤 K, R 오차
sens = {}
for s in (0.0, 1e-4, 1e-3, 1e-2, 3e-2):
    ek, er = [], []
    for _ in range(20):
        dn = d + s * np.linalg.norm(d, axis=1, keepdims=True) * rng.standard_normal(d.shape)
        Hh = dlt_cross(p, dn)
        Qh_, Uh_ = qr_pos(Hh)
        Kh = np.linalg.inv(Uh_)
        Kh = Kh / Kh[2, 2]
        ek.append(err(Kh, K))
        er.append(float(np.degrees(np.arccos(np.clip((np.trace(Qh_.T @ R) - 1) / 2, -1, 1)))))
    sens[str(s)] = {"K_rel_err_mean": float(np.mean(ek)), "R_angle_deg_mean": float(np.mean(er))}
R_out["noise_sensitivity_corrected_QR"] = sens

# 깊이+광선 -> 점: P = t + D d  가 핀홀 투영식 P = R (D K^-1 p) + t 와 같다
D = rng.uniform(0.5, 3.0, len(p))
P1 = o + D[:, None] * d
P2 = (R @ (D[:, None] * (np.linalg.inv(K) @ p.T).T).T).T + t
R_out["depth_ray_unprojection_max_abs_diff"] = float(np.abs(P1 - P2).max())

# 방향을 정규화하지 않는 이유: |d| = |K^-1 p| 가 투영 척도를 담는다. 정규화하면 D 가 광선 길이가 되어 점은 같지만 "깊이"의 의미가 z 에서 거리로 바뀐다.
Dz = P2[:, :] - t
R_out["z_depth_vs_ray_length_ratio_range"] = [float((np.linalg.norm(d, axis=1)).min()), float(np.linalg.norm(d, axis=1).max())]
OUT.write_text(json.dumps(R_out, indent=1, ensure_ascii=False))
print(json.dumps(R_out, indent=1, ensure_ascii=False))
