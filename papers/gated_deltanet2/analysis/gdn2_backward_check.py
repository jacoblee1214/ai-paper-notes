"""부록 B 식 (54)-(83)의 손으로 유도한 역전파를 torch CPU float64 autograd와 대조한다 (한 청크).
가중치 갱신 없음. 작은 고정 시드 텐서만 쓴다. 실행: python analysis/gdn2_backward_check.py"""
import json
import sys
from pathlib import Path

import torch

torch.set_default_dtype(torch.float64)


def make(seed, C, dk, dv, g_scale=1.0):
    gen = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=gen)
    q = r(C, dk); q = q / q.norm(dim=1, keepdim=True)
    k = r(C, dk); k = k / k.norm(dim=1, keepdim=True)
    v = r(C, dv)
    g = -g_scale * 0.05 * torch.rand(C, dk, generator=gen) * 4  # 로그 감쇠 (< 0)
    b = torch.sigmoid(r(C, dk))
    w = torch.sigmoid(r(C, dv))
    S0 = 0.1 * r(dk, dv)
    dO = r(C, dv)
    dSC = r(dk, dv)
    return q, k, v, g, b, w, S0, dO, dSC


def forward(q, k, v, g, b, w, S0):
    """식 (34), (35), (50)-(53), (78). 중간 텐서를 반환."""
    C = q.shape[0]
    G = torch.cumsum(g, 0)
    gam = torch.exp(G)
    Kbar = k / gam
    Ebar = gam * (b * k)
    Z = w * v
    T = torch.tril(Ebar @ Kbar.T, -1)
    A = torch.linalg.inv(torch.eye(C) + T)
    Y, U = A @ Ebar, A @ Z
    Qg = gam * q
    Aqk = torch.tril(Qg @ Kbar.T)
    gC = gam[-1]
    Ktail = gC * Kbar            # 식 (72)의 정의: (Ktail)_r = gamma_C * kbar_r
    R = U - Y @ S0
    O = Qg @ S0 + Aqk @ R
    SC = gC[:, None] * S0 + Ktail.T @ R
    return dict(G=G, gam=gam, Kbar=Kbar, Ebar=Ebar, Z=Z, T=T, A=A, Y=Y, U=U, Qg=Qg, Aqk=Aqk,
                gC=gC, Ktail=Ktail, R=R, O=O, SC=SC)


def manual_backward(q, k, v, g, b, w, S0, dO, dSC, f):
    A, Y, U, R, Z = f["A"], f["Y"], f["U"], f["R"], f["Z"]
    Kbar, Ebar, Qg, Aqk, gam, gC, Ktail = f["Kbar"], f["Ebar"], f["Qg"], f["Aqk"], f["gam"], f["gC"], f["Ktail"]
    C = q.shape[0]
    # B.1  (54)-(57), (58)-(61), (62)-(64)
    dAqk = torch.tril(dO @ R.T)                    # (54) + 인과 마스크
    dR = Aqk.T @ dO                                # (55)
    dQg = dO @ S0.T                                # (56)
    dS0 = Qg.T @ dO                                # (57)
    dR = dR + Ktail @ dSC                          # (58)
    dKtail = R @ dSC.T                             # (59)
    dS0 = dS0 + gC[:, None] * dSC                  # (60)
    dgC = (dSC * S0).sum(1)                        # (61)
    dU = dR.clone()                                # (62)
    dY = -dR @ S0.T                                # (63)
    dS0 = dS0 - Y.T @ dR                           # (64)
    # B.2  (65)-(69)
    dA = dU @ Z.T                                  # (65)
    dZ = A.T @ dU
    dA = dA + dY @ Ebar.T                          # (66)
    dEbar = A.T @ dY
    dT = -torch.tril(A.T @ dA @ A.T, -1)           # (67)
    dEbar = dEbar + dT @ Kbar                      # (68)
    dKbar = dT.T @ Ebar                            # (69)
    # B.3  (70)-(73)
    dQg = dQg + dAqk @ Kbar                        # (70)
    dKbar = dKbar + dAqk.T @ Qg                    # (71)
    dKbar = dKbar + dKtail * gC                    # (72)
    dgC = dgC + (dKtail * Kbar).sum(0)             # (73)
    # B.4  (74)-(83)
    dW = dZ * v                                    # (74)
    dV = dZ * w
    dB = dEbar * gam * k                           # (75)
    dK = dEbar * gam * b                           # (76)
    dgam = dEbar * b * k                           # (77)
    dK = dK + dKbar / gam                          # (79)
    dgam = dgam - dKbar * k * gam ** -2            # (80)
    dQ = dQg * gam                                 # (81)
    dgam = dgam + dQg * q                          # (82)
    dgam[-1] = dgam[-1] + dgC                      # gamma_C는 gamma의 마지막 행
    dG = dgam * gam                                # (83) 앞
    dg = torch.flip(torch.cumsum(torch.flip(dG, [0]), 0), [0])  # (83) 뒤: 역방향 누적합
    return dict(q=dQ, k=dK, v=dV, g=dg, b=dB, w=dW, S0=dS0, dAqk=dAqk, dA=dA, dT=dT, dgam=dgam)


def run(seed, C, dk, dv, g_scale=1.0):
    q, k, v, g, b, w, S0, dO, dSC = make(seed, C, dk, dv, g_scale)
    leaves = {n: t.clone().requires_grad_(True) for n, t in dict(q=q, k=k, v=v, g=g, b=b, w=w, S0=S0).items()}
    f = forward(**leaves)
    f["gam"].retain_grad(); f["A"].retain_grad(); f["T"].retain_grad(); f["Aqk"].retain_grad()
    loss = (f["O"] * dO).sum() + (f["SC"] * dSC).sum()
    loss.backward()
    with torch.no_grad():
        man = manual_backward(q, k, v, g, b, w, S0, dO, dSC, forward(q, k, v, g, b, w, S0))
    err = {}
    for n in ["q", "k", "v", "g", "b", "w", "S0"]:
        ref = leaves[n].grad
        err[n] = float((man[n] - ref).abs().max() / ref.abs().max().clamp_min(1e-300))
    # 중간 변수 (autograd의 retain_grad)
    err["gamma"] = float((man["dgam"] - f["gam"].grad).abs().max() / f["gam"].grad.abs().max())
    err["Aqk"] = float((man["dAqk"] - torch.tril(f["Aqk"].grad)).abs().max() / f["Aqk"].grad.abs().max())
    err["T(strict lower)"] = float((man["dT"] - torch.tril(f["T"].grad, -1)).abs().max() / f["T"].grad.abs().max())
    scale = {n: float(leaves[n].grad.abs().max()) for n in ["q", "k", "v", "g", "b", "w", "S0"]}
    return err, scale


def main():
    cases = [(0, 16, 8, 8, 1.0), (1, 32, 16, 24, 1.0), (2, 64, 32, 32, 1.0), (3, 16, 8, 8, 4.0),
             (4, 8, 4, 4, 0.2), (5, 64, 64, 64, 1.0)]
    out = []
    worst = 0.0
    for seed, C, dk, dv, gs in cases:
        err, scale = run(seed, C, dk, dv, gs)
        m = max(err.values())
        worst = max(worst, m)
        out.append(dict(seed=seed, C=C, dk=dk, dv=dv, g_scale=gs, max_rel_err=m, rel_err=err))
        print(f"seed={seed} C={C} dk={dk} dv={dv} g_scale={gs}: max rel err = {m:.2e}  "
              + " ".join(f"{n}={e:.1e}" for n, e in err.items()))
    # B.5: 게이트를 곱 안에 넣지 않고 사후 스칼라로 대신하면 틀린다는 반례 (식 (84)-(85)).
    q, k, v, g, b, w, S0, dO, dSC = make(7, 16, 8, 8)
    f = forward(q, k, v, g, b, w, S0)
    dR = f["Aqk"].T @ dO + f["Ktail"] @ dSC
    dA_true = dR @ (w * v).T                        # 식 (65)의 올바른 항: dU Z^T
    wbar = w.mean(1, keepdim=True)                  # "행 스칼라" 사후 근사 하나
    dA_scalar = (dR @ v.T) * wbar
    rel = float((dA_true - dA_scalar).abs().max() / dA_true.abs().max())
    print(f"B.5 scalar post-scale (w 행 평균) 상대 오차 = {rel:.2e} (0이 아니어야 함)")
    res = dict(cases=out, worst_rel_err=worst, scalar_postscale_rel_err=rel, tol=1e-12)
    Path(__file__).with_name("gdn2_backward_check_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("worst", worst)
    sys.exit(0 if worst < 1e-12 and rel > 1e-3 else 1)


if __name__ == "__main__":
    main()
