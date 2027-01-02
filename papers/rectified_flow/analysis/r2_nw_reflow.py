"""R2: 2차원 비가우시안 혼합에서 비모수(Nadaraya-Watson) 속도장으로 다회 reflow.

학습도 몬테카를로도 없다. 초기 결합은 5차원 Halton 점열(결정적, 밑 2·3·5·7·11) n개 점으로 만든
독립 결합의 근사이고(X0 ~ N(0, I2), X1 ~ 세 봉우리 혼합), 속도장은 쌍 경로 위의 가우시안 커널 평균(식 5)이다.
k번째 결합 (Z0, Z1^k)에서 v̂^k를 만들어 Z0에서 헌 M스텝으로 흘려 Z1^{k+1}을 얻는다.
S(Z^{k+1}) = int E|Z1 - Z0 - v̂(Z_t, t)|^2 dt (흐름 위에서), V(Z^k) = int E|X1 - X0 - v̂(X_t, t)|^2 dt (쌍 경로 위에서, 자기 자신을 포함한
추정과 자기 자신을 뺀 추정 두 가지)를 사다리꼴로 적분한다. 식 (13): cost(Z^k) - cost(Z^{k+1}) = S(Z^{k+1}) + V(Z^k)의 잔차가 추정 오차다.
사용: python r2_nw_reflow.py --h 0.2 --n 2048 --K 6 --M 16
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

DT = torch.float64
HERE = Path(__file__).parent
CENTERS = torch.tensor([[-2.0, -1.0], [2.0, -1.0], [0.0, 2.2]], dtype=DT)
SD1 = 0.3


def halton(n, base):
    out = torch.zeros(n, dtype=DT)
    for i in range(n):
        f, r, k = 1.0, 0.0, i + 1
        while k > 0:
            f /= base
            r += f * (k % base)
            k //= base
        out[i] = r
    return out


def initial_pairs(n):
    u = [halton(n, b) for b in (2, 3, 5, 7, 11)]
    nd = torch.distributions.Normal(torch.zeros((), dtype=DT), torch.ones((), dtype=DT))
    x0 = torch.stack([nd.icdf(u[0]), nd.icdf(u[1])], 1)
    comp = torch.clamp((u[2] * 3).long(), max=2)
    x1 = CENTERS[comp] + SD1 * torch.stack([nd.icdf(u[3]), nd.icdf(u[4])], 1)
    return x0, x1


def kernel_weights(Q, P, h, mask_diag=False):
    """행 정규화 전의 exp(-|q - p|^2 / 2h^2)를 행 최댓값으로 맞춘 (n_q, n_p) 행렬(제자리 연산으로 메모리 절약).
    mask_diag이면 대각(자기 자신)을 뺀 커널이다(행 최댓값도 대각을 뺀 뒤에 잡아 상쇄 오차를 피한다)."""
    G = Q @ P.T
    G.mul_(2.0)
    G.sub_((P * P).sum(1)[None, :])
    G.sub_((Q * Q).sum(1)[:, None])  # = -(|q-p|^2)
    G.div_(2 * h * h)
    if mask_diag:
        G.fill_diagonal_(-float("inf"))
    G.sub_(G.max(1, keepdim=True).values)
    G.exp_()
    return G


def vhat(Q, t, P0, P1, h):
    P = t * P1 + (1 - t) * P0
    E = kernel_weights(Q, P, h)
    s = E.sum(1, keepdim=True)
    return (E @ (P1 - P0)) / s


def v_pair_paths(t, P0, P1, h):
    """쌍 경로 위의 점 P_t에서 추정한 속도: 자기 자신 포함, 자기 자신 제외."""
    P = t * P1 + (1 - t) * P0
    D = P1 - P0
    E = kernel_weights(P, P, h)
    a = (E @ D) / E.sum(1, keepdim=True)
    del E
    E = kernel_weights(P, P, h, mask_diag=True)
    return a, (E @ D) / E.sum(1, keepdim=True)


def reflow_step(P0, P1, h, M):
    n = P0.shape[0]
    D = P1 - P0
    # 1) 흐름: Z0 = P0에서 헌 M스텝
    z = P0.clone()
    dt = 1.0 / M
    vs, zs = [], []
    for j in range(M):
        t = j * dt
        k1 = vhat(z, t, P0, P1, h)
        zn = z + dt * k1
        k2 = vhat(zn, t + dt, P0, P1, h)
        vs.append(k1)
        zs.append(z)
        z = z + 0.5 * dt * (k1 + k2)
    vs.append(vhat(z, 1.0, P0, P1, h))
    zs.append(z)
    Z1 = z
    dZ = Z1 - P0
    s_vals = torch.stack([((dZ - vs[j]) ** 2).sum(1).mean() for j in range(M + 1)])
    S = float((s_vals[:-1] + s_vals[1:]).sum() * dt / 2)
    # 2) 입력 결합의 V
    v_self, v_loo = [], []
    for j in range(M + 1):
        a, b = v_pair_paths(j * dt, P0, P1, h)
        v_self.append(((D - a) ** 2).sum(1).mean())
        v_loo.append(((D - b) ** 2).sum(1).mean())
    v_self, v_loo = torch.stack(v_self), torch.stack(v_loo)
    Vs = float((v_self[:-1] + v_self[1:]).sum() * dt / 2)
    Vl = float((v_loo[:-1] + v_loo[1:]).sum() * dt / 2)
    return Z1, S, Vs, Vl


def mode_fractions(x1):
    d = ((x1[:, None, :] - CENTERS[None]) ** 2).sum(-1)
    idx = d.argmin(1)
    return [float((idx == k).double().mean()) for k in range(3)]


def stats(x1, ref):
    return {
        "mean_err": float((x1.mean(0) - ref.mean(0)).norm()),
        "cov_err_fro": float((torch.cov(x1.T) - torch.cov(ref.T)).norm()),
        "mode_fractions": mode_fractions(x1),
    }


def discrete_ot_cost(P0, P1):
    """같은 두 점집합 사이의 최적 배정 비용(균등 무게의 이산 OT, 헝가리안). 참조값."""
    from scipy.optimize import linear_sum_assignment
    C = torch.cdist(P0, P1) ** 2
    r, c = linear_sum_assignment(C.numpy())
    return float(C[r, c].mean()), P1[torch.as_tensor(c)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=float, default=0.2)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--ot_ref", action="store_true", help="이산 최적 배정 비용을 참조값으로 계산(scipy 필요, n = 4096에서 수십 초)")
    a = ap.parse_args()
    t0 = time.time()
    P0, P1 = initial_pairs(a.n)
    ref = P1.clone()
    cost0 = float(((P1 - P0) ** 2).sum(1).mean())
    out = {"h": a.h, "n": a.n, "M": a.M, "cost_indep": cost0, "init_stats": stats(P1, ref),
           "init_cross_cov_norm": float(torch.cov(torch.cat([P0, P1], 1).T)[:2, 2:].norm()), "rows": []}
    if a.ot_ref:
        ot_cost, P1_ot = discrete_ot_cost(P0, P1)
        out["discrete_ot_cost"] = ot_cost
        # 이산 최적 배정 결합(경로가 서로 만나지 않는 결합)에 같은 추정기를 적용한 잡음 바닥: 이 결합의 V, S가 0에 가깝지 않으면 그 양은 추정 오차다
        _, Sb, Vsb, Vlb = reflow_step(P0, P1_ot, a.h, a.M)
        out["ot_coupling_baseline"] = {"cost": float(((P1_ot - P0) ** 2).sum(1).mean()), "S_next": Sb, "V_self": Vsb, "V_loo": Vlb}
        print("discrete OT cost", ot_cost, "baseline on OT coupling:", out["ot_coupling_baseline"], "t=%.1fs" % (time.time() - t0))
    cost_prev, cum = cost0, 0.0
    for k in range(a.K):
        Z1, S, Vs, Vl = reflow_step(P0, P1, a.h, a.M)
        cost_new = float(((Z1 - P0) ** 2).sum(1).mean())
        cum += S + Vs
        out["rows"].append({
            "k_from": k, "cost_in": cost_prev, "cost_out": cost_new, "rel_cost_out": cost_new / cost0,
            "S_next": S, "V_self": Vs, "V_loo": Vl, "S_over_cost_out": S / cost_new,
            "eq13_residual_self": (cost_prev - cost_new) - (S + Vs), "eq13_residual_loo": (cost_prev - cost_new) - (S + Vl),
            "cum_S_plus_V_self": cum, "stats_Z1": stats(Z1, ref), "elapsed_s": time.time() - t0,
        })
        P1, cost_prev = Z1, cost_new
    (HERE / f"r2_nw_reflow_h{a.h}_n{a.n}{a.tag}_results.json").write_text(json.dumps(out, indent=1))
    for r in out["rows"]:
        print(f"k{r['k_from']}->{r['k_from']+1} cost {r['cost_in']:.3f}->{r['cost_out']:.3f} S {r['S_next']:.4f} Vself {r['V_self']:.4f} Vloo {r['V_loo']:.4f} "
              f"res_self {r['eq13_residual_self']:.3f} res_loo {r['eq13_residual_loo']:.3f} mean_err {r['stats_Z1']['mean_err']:.3f} "
              f"cov_err {r['stats_Z1']['cov_err_fro']:.3f} modes {[round(x,3) for x in r['stats_Z1']['mode_fractions']]} t={r['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
