"""논문 정리 23(우도 제어)과 4절 계수 식을 가우스 닫힌 식으로 다시 검산한다. 표본 평균 없음, 학습 없음.
실행: python theory_check.py   ->  theory_results.json  (CPU, 약 1분, 메모리 수십 MB)"""
import json
import math
import time

import torch

import minimal_impl as M

torch.set_num_threads(1)
DT = M.DTYPE
D = 3
g = torch.Generator().manual_seed(3)
A0, A1 = (torch.randn(D, D, generator=g, dtype=DT) for _ in range(2))
C0 = 0.5 * A0 @ A0.T + 0.5 * torch.eye(D, dtype=DT)
C1 = 0.3 * A1 @ A1.T + 0.3 * torch.eye(D, dtype=DT)
m0 = torch.tensor([0.5, -1.0, 0.3], dtype=DT)
m1 = torch.tensor([-0.4, 0.8, 1.5], dtype=DT)
gi = M.GaussianInterpolant(m0, C0, m1, C1, M.linear(2.0))

out = {"setup": {"d": D, "schedule": "linear, γ=sqrt(2t(1-t))", "m0": m0.tolist(), "m1": m1.tolist(),
                 "eigs_C0": torch.linalg.eigvalsh(C0).tolist(), "eigs_C1": torch.linalg.eigvalsh(C1).tolist(),
                 "commutator_norm_C0C1": float((C0 @ C1 - C1 @ C0).norm()), "rk4_steps": 400}}

# ---- 1. 정리 23: 인쇄된 식 (2.45) 대 (B.44)에서 나오는 식
eps_grid = [0.05, 0.1, 0.3, 1.0, 3.0, 10.0]
cases = {"b만 틀림": (1.0, 0.0), "s만 틀림": (0.0, 1.0), "둘 다 틀림": (1.0, 1.0)}
kappas = [0.02, 0.1, 0.3]
rows, viol, worst_printed, worst_derived = [], 0, 0.0, 0.0
for cname, (cb, cs) in cases.items():
    for kap in kappas:
        for e in eps_grid:
            r = M.fp_kl_experiment(gi, e, kap * cb, kap * cs)
            pr, de = r["KL"] / r["bound_2.45_printed"], r["KL"] / r["bound_2.45_derived"]
            viol += pr > 1
            worst_printed, worst_derived = max(worst_printed, pr), max(worst_derived, de)
            rows.append({"case": cname, "kappa": kap, "eps": e, "KL": r["KL"], "dLb": r["dLb"], "dLs": r["dLs"],
                         "printed_2.45": r["bound_2.45_printed"], "derived": r["bound_2.45_derived"],
                         "bound_2.42": r["bound_2.42"], "KL/printed": pr, "KL/derived": de,
                         "lemma22_identity_rel_err": abs(r["KL"] - r["lemma22_rhs_2.41"]) / r["KL"],
                         "dLb_vs_half_int_rel_err": abs(r["dLb"] - r["half_int_E_db2"]) / max(r["half_int_E_db2"], 1e-300),
                         "dLs_vs_half_int_rel_err": abs(r["dLs"] - r["half_int_E_ds2"]) / max(r["half_int_E_ds2"], 1e-300)})
out["theorem23"] = {"n_runs": len(rows), "printed_violations": int(viol), "max_KL_over_printed": worst_printed,
                    "max_KL_over_derived": worst_derived, "rows": rows}
out["lemma21"] = M.lemma21_experiment(gi, 0.1)

# ---- 2. 식 (2.49) 의 eps*: 유도된 상계의 최소점. 실제 KL 의 최소점과 비교
kap = 0.1
r0 = M.fp_kl_experiment(gi, 1.0, kap, kap)
eps_star = math.sqrt(r0["dLb"] / r0["dLs"])
fine = [0.1 * 1.12 ** k for k in range(0, 42)]
curve = [(e, M.fp_kl_experiment(gi, e, kap, kap)) for e in fine]
kl_min_eps = min(curve, key=lambda p: p[1]["KL"])[0]
out["eps_star"] = {"dLb": r0["dLb"], "dLs": r0["dLs"], "eps_star_2.49": eps_star, "argmin_KL_on_grid": kl_min_eps,
                   "argmin_derived_on_grid": min(curve, key=lambda p: p[1]["bound_2.45_derived"])[0],
                   "grid": [e for e, _ in curve], "KL": [c["KL"] for _, c in curve],
                   "printed": [c["bound_2.45_printed"] for _, c in curve], "derived": [c["bound_2.45_derived"] for _, c in curve]}

# ---- 3. 식 (4.8) 분산 보존 점검과 enc-dec
z = torch.zeros(D, dtype=DT)
I = torch.eye(D, dtype=DT)
vp = {}
for name, s in (("linear a=2 (4.9 고침)", M.linear(2.0)), ("trig γ²=2t(1-t) (4.10)", M.trig()), ("enc-dec (4.11)", M.enc_dec())):
    gg = M.GaussianInterpolant(z, I, z, I, s)
    ts = [k / 400 for k in range(1, 400)]
    dev = [abs(float(gg.cov(t)[0, 0]) - 1) for t in ts]
    vp[name] = {"max_dev_from_1": max(dev), "argmax_t": ts[dev.index(max(dev))]}
out["eq_4_8"] = vp

# ---- 4. 정리 45 DDIM 형 갱신의 수렴 차수(한쪽 보간, 정확한 η_z)
os_res = {}
for name, s in (("one-sided linear", M.one_sided_linear()), ("one-sided VP", M.one_sided_vp())):
    gg = M.GaussianInterpolant(z, I, m1, C1, s)
    errs = {}
    for N in (20, 40, 80, 160, 320, 640):
        m, S = M.ddim_scheme_final(gg, N)
        errs[N] = float((m - m1).abs().max() + (S - C1).abs().max())
    Ns = sorted(errs)
    order = [math.log2(errs[a] / errs[b]) for a, b in zip(Ns, Ns[1:])]
    os_res[name] = {"err": errs, "local_order": order}
out["theorem45_scheme"] = os_res

# ---- 5. ODE/SDE 의 같은 주변분포, 다른 경로: 조건부 끝점 공분산의 trace
sp = {}
for e in (0.0, 0.25, 1.0, 4.0):
    nodes = M.moments(M.affine_drift(gi, e, "F"), e, m0, torch.zeros(D, D, dtype=DT), 0.0, 1.0, 400)
    full = M.moments(M.affine_drift(gi, e, "F"), e, m0, C0, 0.0, 1.0, 400)
    sp[str(e)] = {"cond_cov_trace_at_1": float(torch.trace(nodes[-1][1])),
                  "marginal_cov_err_at_1": float((full[-1][1] - C1).abs().max()),
                  "marginal_mean_err_at_1": float((full[-1][0] - m1).abs().max())}
out["ode_vs_sde"] = sp

# ---- 6. 정류(정리 47)
out["rectification"] = {name: dict(zip(("map_diff", "straightness_err"), M.rectified_check(
    M.GaussianInterpolant(m0, C0, m1, C1, s)))) for name, s in (("linear a=2", M.linear(2.0)), ("trig", M.trig()))}

# ---- 7. 5.1절: SBDM 을 [0,T] 로 자르면 사전분포 N(0,I) 와 실제 p_T 의 KL 이 남는다(닫힌 식). 한쪽 보간은 t0 = e^{-T} 에서 같은 편향을 갖는다
tr = {}
for T in (0.5, 1.0, 2.0, 3.0, 5.0, 7.0):
    e2 = math.exp(-2 * T)
    mT, ST = math.exp(-T) * m1, e2 * C1 + (1 - e2) * I
    tr[str(T)] = float(M.kl_gauss(mT, ST, z, I))
out["sbdm_truncation_kl"] = tr

json.dump(out, open("theory_results.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: out[k] for k in ("lemma21", "eq_4_8", "sbdm_truncation_kl", "rectification")} | {
    "theorem23": {k: v for k, v in out["theorem23"].items() if k != "rows"}}, indent=1, ensure_ascii=False)[:3500])
