"""R6: 부록 A 식 (8)-(11)로 손으로 쓴 기울기 사슬을 autograd의 전체 렌더 기울기와 비교한다(학습 없음, float64, CPU).

사슬: 렌더 손실 L -> (autograd로 얻은) dL/dΣ' (2x2)와 dL/d평균2D -> 손 기울기
  dL/dΣ = Uᵀ G U            (U = J W, G = dL/dΣ'를 대칭화; 부록 A의 dΣ'/dΣ_ij = U_{·i} U_{·j})
  dL/dM = 2 (dL/dΣ) M        (Σ = M Mᵀ, dΣ/dM = 2Mᵀ)
  dL/ds_k = Σ_i R_ik dL/dM_ik, dL/dR_ik = dL/dM_ik s_k   (M = R S)
  dL/dq = Σ dL/dR_ij ∂R_ij/∂q  (식 10을 q = (r, x, y, z)로 미분, 식 11)  + 정규화 q/|q|의 접선 사영
투영 J의 기울기(부록 A에 없음, 이 폴더의 확장):
  dL/dJ = 2 G J A (A = W Σ Wᵀ),  J = [[fx/z, 0, -fx x/z²], [0, fy/z, -fy y/z²]]를 t = (x, y, z)로 미분해 dL/dt에 더하고,
  평균 2D 경로(dL/dμ' 에 투영 야코비안 Jpᵀ)를 더한 뒤 세계 좌표로 W를 곱한다.
비교 대상은 minimal_impl.render와 같은 연산을 한 번 정한 깊이 순서로 쓴 렌더 손실의 autograd 기울기다.
실행: python r6_hand_gradient.py -> r6_hand_gradient_results.json
"""
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import minimal_impl as m  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
OUT = Path(__file__).with_name("r6_hand_gradient_results.json")


def rotation_partials(q):
    """식 10의 R(q)를 r, x, y, z로 미분한 네 행렬 (식 11). q는 (4,) = (r, x, y, z). 단위 조건 없이 다항식 그대로."""
    r, x, y, z = q.unbind()
    dr = 2 * torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    dx = 2 * torch.tensor([[0, y, z], [y, -2 * x, -r], [z, r, -2 * x]])
    dy = 2 * torch.tensor([[-2 * y, x, r], [x, 0, z], [-r, z, -2 * y]])
    dz = 2 * torch.tensor([[-2 * z, -r, x], [r, -2 * z, y], [x, y, 0]])
    return torch.stack([dr, dx, dy, dz])


def hand_chain(means, scales, quats, cam, G2, g_mean2d, include_J_path=True):
    """Gaussian마다 손 기울기. G2: (N,2,2) = dL/dΣ' (대칭화 전), g_mean2d: (N,2). 반환 dL/dscales, dL/dquats(원 q), dL/dmeans."""
    N = means.shape[0]
    Wr, fx, fy = cam["Wrot"], cam["fx"], cam["fy"]
    gs, gq, gm = torch.zeros(N, 3), torch.zeros(N, 4), torch.zeros(N, 3)
    for n in range(N):
        t = means[n] @ Wr.T + cam["tcam"]
        x, y, z = t.tolist()
        J = m.jacobian_perspective(t, fx, fy)
        U = J @ Wr
        G = 0.5 * (G2[n] + G2[n].T)
        qh = quats[n] / quats[n].norm()
        R = m.quat_to_rotmat(qh, normalize=False)
        M = R * scales[n][None, :]
        Sig = M @ M.T
        dSig = U.T @ G @ U                    # dL/dΣ
        dM = 2 * dSig @ M                     # dL/dM
        gs[n] = (R * dM).sum(0)               # dL/ds_k = Σ_i R_ik dM_ik
        dR = dM * scales[n][None, :]
        gq_unit = torch.stack([(dR * P).sum() for P in rotation_partials(qh)])
        gq[n] = (gq_unit - (gq_unit @ qh) * qh) / quats[n].norm()   # 정규화의 접선 사영
        # 평균: 평균 2D 경로
        Jp = torch.tensor([[fx / z, 0.0, -fx * x / z**2], [0.0, fy / z, -fy * y / z**2]])
        gt = Jp.T @ g_mean2d[n]
        if include_J_path:
            A = Wr @ Sig @ Wr.T
            dJ = 2 * G @ J @ A                # dL/dJ (2x3)
            gt = gt + torch.stack([
                dJ[0, 2] * (-fx / z**2),
                dJ[1, 2] * (-fy / z**2),
                dJ[0, 0] * (-fx / z**2) + dJ[1, 1] * (-fy / z**2) + dJ[0, 2] * (2 * fx * x / z**3) + dJ[1, 2] * (2 * fy * y / z**3),
            ])
        gm[n] = Wr.T @ gt
    return gs, gq, gm


def run(seed, H=12, W=12, n=5, fx=40.0, q_scale=1.3):
    g = torch.Generator().manual_seed(seed)
    means = torch.stack([(torch.rand(n, generator=g) - 0.5) * 0.8, (torch.rand(n, generator=g) - 0.5) * 0.8, 3.0 + 3.0 * torch.rand(n, generator=g)], -1)
    scales = 0.1 + 0.15 * torch.rand(n, 3, generator=g)
    quats = torch.randn(n, 4, generator=g) * q_scale          # 일부러 단위가 아닌 크기
    op = 0.3 + 0.6 * torch.rand(n, generator=g)
    col = torch.rand(n, 3, generator=g)
    wts = torch.randn(H, W, 3, generator=g)
    c, s = math.cos(0.15), math.sin(0.15)
    cam = dict(Wrot=torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]), tcam=torch.tensor([0.1, -0.05, 0.0]), fx=fx, fy=fx, cx=W / 2, cy=H / 2)
    order = torch.argsort(m.prepare_splats(means, scales, quats, op, cam)["depth"])
    leaves = dict(means=means.clone().requires_grad_(True), scales=scales.clone().requires_grad_(True), quats=quats.clone().requires_grad_(True))
    sp = m.prepare_splats(leaves["means"], leaves["scales"], leaves["quats"], op, cam)
    sp["cov2d"].retain_grad()
    sp["mean2d"].retain_grad()
    pix = m.make_pixels(H, W)
    alpha = m.gaussian_alpha(pix, sp["mean2d"][order], sp["cov2d"][order], op[order])
    C, _ = m.composite(alpha, col[order], torch.zeros(3), False)
    loss = (C.reshape(H, W, -1) * wts).sum()
    loss.backward()
    G2, gmu = sp["cov2d"].grad, sp["mean2d"].grad
    out = {}
    for tag, inc in (("with_J_path", True), ("without_J_path", False)):
        hs, hq, hm = hand_chain(means, scales, quats, cam, G2, gmu, inc)
        rel = lambda a, b: float((a - b).abs().max() / b.abs().max().clamp(min=1e-12))
        out[tag] = dict(scale_rel_err=rel(hs, leaves["scales"].grad), quat_rel_err=rel(hq, leaves["quats"].grad), mean_rel_err=rel(hm, leaves["means"].grad))
    # J 경로가 평균 기울기에서 차지하는 크기
    _, _, hm_no = hand_chain(means, scales, quats, cam, G2, gmu, False)
    out["J_path_share_of_mean_grad_norm"] = float((leaves["means"].grad - hm_no).norm() / leaves["means"].grad.norm())
    out["asymmetric_G2_max"] = float((G2 - G2.transpose(-1, -2)).abs().max())
    return out


res = {f"seed_{s}": run(s) for s in (1, 2, 3, 4, 5)}
res["max_rel_err_with_J_path"] = max(max(r["with_J_path"].values()) for r in res.values())
res["max_rel_err_scale_quat_without_J_path"] = max(max(r["without_J_path"]["scale_rel_err"], r["without_J_path"]["quat_rel_err"]) for r in
                                                  [v for k, v in res.items() if k.startswith("seed_")])
res["min_mean_rel_err_without_J_path"] = min(r["without_J_path"]["mean_rel_err"] for r in [v for k, v in res.items() if k.startswith("seed_")])
OUT.write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, v if not isinstance(v, dict) else json.dumps(v))
