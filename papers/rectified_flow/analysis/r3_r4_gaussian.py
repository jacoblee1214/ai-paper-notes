"""R3, R4: 다차원 가우시안 결합의 닫힌 식 검산.

R3. Liu(arXiv:2209.14577)의 c-rectified flow(c = |x|^2/2)는 속도를 기울기장 v_t = grad f_t로 제한한 정류다. 가우시안 결합에서는
f_t가 이차식이라 v_t(x) = (m1 - m0) + S_t (x - m_t), S_t는 대칭 행렬이고 최소제곱 해는 실베스터 방정식
S_t Sigma_t + Sigma_t S_t = C_t + C_t^T 의 해다(C_t = Cov(X1 - X0, X_t)). 식 (28): l*(Z^k) + S_c(Z^{k+1}) = cost_k - cost_{k+1},
cost = E|X1 - X0|^2 / 2. 반복하면 고정점이 W2-최적(Brenier 사상)이고 주변분포가 모든 t에서 보존되는지 확인한다.
R4. 식 (20)의 가중 손실 E|W (X1 - X0 - v(X_t, t))|^2에서 W = grad h는 d_h x d 행렬이다. W^T W가 가역(전열 계수)이면 최소점이 v^X로 같고,
그렇지 않으면 W의 영공간 성분이 정해지지 않는다. 최소 노름 해 v = P v^X (P = W^+ W)가 주변분포를 보존하는지 평균·공분산 ODE로 잰다.
"""
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from minimal_impl import DT, GaussCoupling, T, bures_w2sq, simpson_weights, sqrtm_psd  # noqa: E402

N_T = 200


def rot(th):
    return T([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])


def rot3(a, b):
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    Rz = T([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    Rx = T([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])
    return Rz @ Rx


CASES = {
    "2D_noncommuting": (T([0.0, 0.0]), T([1.0, 0.5]), T([[1.0, 0.0], [0.0, 0.05]]), rot(0.9) @ T([[1.0, 0.0], [0.0, 0.05]]) @ rot(0.9).T),
    "2D_commuting": (T([0.0, 0.0]), T([1.0, 0.5]), T([[1.0, 0.0], [0.0, 0.05]]), T([[0.2, 0.0], [0.0, 1.5]])),
    "3D_noncommuting": (T([0.0, 0.0, 0.0]), T([1.0, -0.5, 0.3]), torch.diag(T([1.0, 0.3, 0.05])),
                        (lambda R: R @ torch.diag(T([1.2, 0.05, 0.4])) @ R.T)(rot3(0.7, 0.5))),
}


def sym_sylvester(Sigma, M):
    """S Sigma + Sigma S = M (M 대칭)의 대칭 해."""
    w, U = torch.linalg.eigh((Sigma + Sigma.T) / 2)
    Mt = U.T @ M @ U
    return U @ (Mt / (w[:, None] + w[None, :])) @ U.T


def S_t(gc, t):
    C = gc.C_t(t)
    return sym_sylvester(gc.Sigma_t(t), C + C.T)


def flow_sym(gc, n=N_T):
    """dPhi/dt = S_t Phi (기울기장 제한), RK4. 경로 (n + 1, d, d)."""
    d = gc.m0.numel()
    Phi = torch.eye(d, dtype=DT)
    out = [Phi]
    h = 1.0 / n
    for i in range(n):
        t = i * h
        k1 = S_t(gc, t) @ Phi
        k2 = S_t(gc, t + h / 2) @ (Phi + h / 2 * k1)
        k3 = S_t(gc, t + h / 2) @ (Phi + h / 2 * k2)
        k4 = S_t(gc, t + h) @ (Phi + h * k3)
        Phi = Phi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(Phi)
    return torch.stack(out)


def c_rectify(gc, n=N_T):
    Phis = flow_sym(gc, n)
    Tm = Phis[-1]
    I = torch.eye(Tm.shape[0], dtype=DT)
    sw = simpson_weights(n)
    ell, sc, marg = [], [], 0.0
    trD = torch.trace(gc.cov_D())
    for i in range(n + 1):
        t = i / n
        Sg, C, St = gc.Sigma_t(t), gc.C_t(t), S_t(gc, t)
        ell.append(0.5 * (trD - 2 * torch.trace(St @ C.T) + torch.trace(St @ Sg @ St)))
        M = (Tm - I) - St @ Phis[i]
        sc.append(0.5 * torch.trace(M @ gc.S0 @ M.T))
        marg = max(marg, float((Phis[i] @ gc.S0 @ Phis[i].T - Sg).abs().max()))
    new = GaussCoupling(gc.m0, gc.m1, gc.S0, Tm @ gc.S0 @ Tm.T, gc.S0 @ Tm.T)
    return {"coupling": new, "T": Tm, "ell": float((sw * torch.stack(ell)).sum()), "S_c": float((sw * torch.stack(sc)).sum()),
            "marginal_cov_err": marg}


def plain_rectify(gc, n=N_T):
    from minimal_impl import rectify_gaussian
    r = rectify_gaussian(gc, n)
    return r["coupling"], r["T"]


def brenier(S0, S1):
    r = sqrtm_psd(S0)
    ri = torch.linalg.inv(r)
    return ri @ sqrtm_psd(r @ S1 @ r) @ ri


def r3(K=60):
    out = {}
    for name, (m0, m1, S0, S1) in CASES.items():
        gc0 = GaussCoupling.independent(m0, m1, S0, S1)
        w2 = bures_w2sq(m0, m1, S0, S1)
        Tstar = brenier(S0, S1)
        cur, rows = gc0, []
        plain = gc0
        for k in range(K):
            r = c_rectify(cur)
            cost_k, cost_n = 0.5 * cur.mean_cost2(), 0.5 * r["coupling"].mean_cost2()
            plain, Tp = plain_rectify(plain)
            rows.append({
                "k": k, "cost_k": cost_k, "cost_next": cost_n, "ell_star": r["ell"], "S_c_next": r["S_c"],
                "eq28_residual": (cost_k - cost_n) - (r["ell"] + r["S_c"]),
                "gap_over_W2sq_half": cost_n / (0.5 * w2) - 1, "T_asym": float((r["T"] - r["T"].T).norm()),
                "T_minus_Brenier": float((r["T"] - Tstar).norm()), "marginal_cov_err": r["marginal_cov_err"],
                "S1_err": float((r["coupling"].S1 - S1).abs().max()),
                "plain_gap_over_W2sq": 0.5 * plain.mean_cost2() / (0.5 * w2) - 1, "plain_T_asym": float((Tp - Tp.T).norm()),
            })
            cur = r["coupling"]
        sum_ell_S = sum(r["ell_star"] + r["S_c_next"] for r in rows)
        out[name] = {"W2sq": w2, "cost0_half": 0.5 * gc0.mean_cost2(), "rows": rows,
                     "sum_ell_plus_S": sum_ell_S, "bound_cost0_half": 0.5 * gc0.mean_cost2(), "min_ell_times_K": min(r["ell_star"] for r in rows) * K}
    return out


def project_flow_errors(gc, P, n=N_T):
    """v(x, t) = P (dm + A_t (x - m_t)) 흐름의 평균 z, 공분산 Sz를 RK4로 적분해 Law(X_t) = (m_t, Sigma_t)와의 W2^2 오차를 t별로 잰다."""
    d = gc.m0.numel()
    dm = gc.m1 - gc.m0
    z, Sz = gc.m0.clone(), gc.S0.clone()
    h = 1.0 / n

    def f(z, Sz, t):
        A = gc.A_t(t)
        B = P @ A
        return P @ (dm + A @ (z - gc.mt(t))), B @ Sz + Sz @ B.T

    worst, errs = 0.0, []
    for i in range(n):
        t = i * h
        a1, b1 = f(z, Sz, t)
        a2, b2 = f(z + h / 2 * a1, Sz + h / 2 * b1, t + h / 2)
        a3, b3 = f(z + h / 2 * a2, Sz + h / 2 * b2, t + h / 2)
        a4, b4 = f(z + h * a3, Sz + h * b3, t + h)
        z = z + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        Sz = Sz + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        Sz = (Sz + Sz.T) / 2
        if (i + 1) % (n // 10) == 0:
            tt = (i + 1) * h
            errs.append((tt, bures_w2sq(z, gc.mt(tt), Sz, gc.Sigma_t(tt))))
    return z, Sz, errs


def r4():
    m0, m1, S0, S1 = CASES["2D_noncommuting"]
    gc = GaussCoupling.independent(m0, m1, S0, S1)
    out = {}
    specs = {"W=I (full rank)": torch.eye(2, dtype=DT), "W=[[1,0.3],[0.2,1]] (full rank)": T([[1.0, 0.3], [0.2, 1.0]])}
    for th in (0.0, 0.4, 0.8, 1.2, math.pi / 2):
        specs[f"W=[cos,sin] theta={th:.2f} (rank 1)"] = T([[math.cos(th), math.sin(th)]])
    for name, W in specs.items():
        P = torch.linalg.pinv(W) @ W
        z, Sz, errs = project_flow_errors(gc, P)
        out[name] = {"rank": int(torch.linalg.matrix_rank(W)), "mean_err_t1": float((z - m1).norm()), "cov_err_fro_t1": float((Sz - S1).norm()),
                     "W2sq_t1": errs[-1][1], "W2sq_max_over_t": max(e for _, e in errs), "W2sq_by_t": errs}
    return out


if __name__ == "__main__":
    res = {"R3": r3(), "R4": r4()}
    (HERE / "r3_r4_gaussian_results.json").write_text(json.dumps(res, indent=1))
    for name, v in res["R3"].items():
        print("R3", name, "W2sq", round(v["W2sq"], 4), "cost0/2", round(v["cost0_half"], 4), "sum(l+S)", round(v["sum_ell_plus_S"], 4))
        for r in v["rows"]:
            if r["k"] in (0, 1, 2, 4, 9, 19, 39, 59):
                print("   k", r["k"], "gap", f"{r['gap_over_W2sq_half']:.3e}", "plain_gap", f"{r['plain_gap_over_W2sq']:.3e}", "ell", f"{r['ell_star']:.3e}",
                      "res28", f"{r['eq28_residual']:.1e}", "Tasym", f"{r['T_asym']:.2e}", "T-Bren", f"{r['T_minus_Brenier']:.2e}", "marg", f"{r['marginal_cov_err']:.1e}")
    for name, v in res["R4"].items():
        print("R4", name, v["rank"], "mean_err", f"{v['mean_err_t1']:.3e}", "cov_err", f"{v['cov_err_fro_t1']:.3e}", "W2sq_t1", f"{v['W2sq_t1']:.3e}", "max_t", f"{v['W2sq_max_over_t']:.3e}")
