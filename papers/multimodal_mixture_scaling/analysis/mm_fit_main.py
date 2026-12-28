"""식 10 재적합(저자 공개 손실 243런): 적합, 식별성, 다중 최적해, 구성요소 제거. 결과: mm_fit_main_results.json"""
import sys, json, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, mm_law as L

df = L.load()
fitdf = df[df.split == "fit"]
rows = L.points(fitdf); P = L.pack(rows)
n = len(rows)
out = {"n_points": n, "n_runs": int(len(fitdf))}
u = L.uni_init(rows)


def multi(drop=(), n_start=30, seed=3, fixed=None, th0=u):
    th, cost, allr = L.fit(P, drop=drop, n_start=n_start, seed=seed, th0=th0, fixed=fixed)
    return th, cost, allr


# 1) 전체 식 10
th, cost, allr = multi()
met = L.metrics(th, P)
out["full"] = {"theta": dict(zip(L.NAMES, th.tolist())), "huber_cost": cost, **met, "k": 26}
costs = sorted(c for c, _ in allr)
out["full"]["start_costs_sorted"] = [round(c, 6) for c in costs]

# 2) 비슷한 최적해(비용이 최저의 1.5배 이내) 모으기: 계수 범위
near = [(c, t) for c, t in allr if c <= 1.5 * costs[0]]
uniq = []
for c, t in sorted(near, key=lambda z: z[0]):
    if all(np.max(np.abs(t - t2)) > 1e-3 for _, t2 in uniq):
        uniq.append((c, t))
out["near_optima"] = [{"cost": c, "rmse_log": L.metrics(t, P)["rmse_log"], "max_rel": L.metrics(t, P)["max_rel"],
                       "theta": dict(zip(L.NAMES, t.tolist()))} for c, t in uniq]

# 3) 논문 Table 4 joint-fit의 E, alpha, beta, v, R, c를 시작점으로 A, B만 새로 맞춘 해와, E를 논문 값에 고정한 해
paper = {"E_text": 1.910, "E_vision": 5.670, "E_audio": 4.365, "alpha_text": 0.337, "alpha_vision": 0.568, "alpha_audio": 0.324,
         "beta_text": 0.337, "beta_vision": 0.508, "beta_audio": 0.519, "v_V->T": -0.558, "v_T->V": -0.583, "v_A->T": 0.146,
         "v_T->A": -0.102, "v_A->V": 0.130, "v_V->A": -0.795, "R_V": 0.998, "R_A": 1.758,
         "c_text": -0.457, "c_vision": -0.846, "c_audio": -1.873}
th_p = u.copy()
for k, v in paper.items():
    th_p[L.IDX[k]] = v
# lnA, lnB: 논문 Table 4 값에서 단일 모달리티 점에 맞춰 폐쇄형 선형 최소제곱으로 구함
for m in range(3):
    sel = [x for x in rows if x["m"] == m and abs(x["h"] - 1) < 1e-9]
    N = np.array([x["N"] for x in sel]); D = np.array([x["Dunq"] for x in sel]); y = np.array([x["loss"] for x in sel])
    E, a, b = th_p[m], th_p[9 + m], th_p[12 + m]
    X = np.c_[N ** -a, D ** -b]
    coef, *_ = np.linalg.lstsq(X, y - E, rcond=None)
    th_p[3 + m] = np.log(max(coef[0], 1e-12)); th_p[6 + m] = np.log(max(coef[1], 1e-12))
out["paper_coeffs_start"] = {"theta": dict(zip(L.NAMES, th_p.tolist())), **L.metrics(th_p, P)}
# 논문 값에서 시작해 전부 풀어 맞춤
thp2, cp2, _ = L.fit(P, n_start=0, th0=th_p)
out["from_paper_start_full_refit"] = {"cost": cp2, **L.metrics(thp2, P), "theta": dict(zip(L.NAMES, thp2.tolist()))}
# E를 논문 값에 고정하고 나머지만 맞춤
fx = {"E_text": 1.910, "E_vision": 5.670, "E_audio": 4.365}
thf, cf, allf = L.fit(P, n_start=15, seed=5, th0=u, fixed=fx)
out["E_fixed_paper"] = {"cost": cf, **L.metrics(thf, P), "theta": dict(zip(L.NAMES, thf.tolist()))}

# 4) 구성요소 제거 (표 7)
abl = {}
for name, drop in [("no_repetition", ("repetition",)), ("no_transfer", ("transfer",)), ("no_capacity", ("capacity",)),
                   ("no_transfer_no_capacity_no_rep", ("transfer", "capacity", "repetition")),
                   ("no_transfer_no_capacity", ("transfer", "capacity"))]:
    t, c, al = multi(drop=drop, n_start=20, seed=7)
    k = int(L.free_mask(drop).sum())
    m_ = L.metrics(t, P, drop=drop)
    rss = m_["rmse_log"] ** 2 * n
    abl[name] = {"k": k, "huber_cost": c, **m_, "AIC": n * np.log(rss / n) + 2 * k, "BIC": n * np.log(rss / n) + k * np.log(n),
                 "theta": dict(zip(L.NAMES, t.tolist()))}
rss_full = met["rmse_log"] ** 2 * n
abl["full"] = {"k": 26, **met, "AIC": n * np.log(rss_full / n) + 52, "BIC": n * np.log(rss_full / n) + 26 * np.log(n)}
out["ablations"] = abl

# 5) 최적해에서 야코비안: 닫힌 식 근사 표준오차와 특이값
free = L.free_mask(())
def resid(x):
    t = th.copy(); t[free] = x
    return L.predict_log(t, P) - P["y"]
x0 = th[free]
J = np.zeros((n, len(x0)))
for j in range(len(x0)):
    h = 1e-6 * max(1.0, abs(x0[j]))
    xp = x0.copy(); xp[j] += h; xm = x0.copy(); xm[j] -= h
    J[:, j] = (resid(xp) - resid(xm)) / (2 * h)
sv = np.linalg.svd(J / np.linalg.norm(J, axis=0), compute_uv=False)
out["jacobian"] = {"singular_values_colnorm": sv.tolist(), "cond": float(sv[0] / sv[-1]), "rank_gt_1e-3": int((sv > 1e-3 * sv[0]).sum()),
                   "rank_gt_1e-2": int((sv > 1e-2 * sv[0]).sum())}
s2 = float(np.sum(resid(x0) ** 2) / (n - len(x0)))
cov = s2 * np.linalg.pinv(J.T @ J, rcond=1e-12)
se = np.sqrt(np.diag(cov))
out["se_gauss_newton"] = {nm: {"est": float(th[L.IDX[nm]]), "se": float(se[i]), "z": float(th[L.IDX[nm]] / se[i])} for i, nm in enumerate(L.NAMES)}
# 경계에 붙은 계수
lo, hi = L.bounds()
out["at_bound"] = [nm for nm in L.NAMES if abs(th[L.IDX[nm]] - lo[L.IDX[nm]]) < 1e-4 or abs(th[L.IDX[nm]] - hi[L.IDX[nm]]) < 1e-4]
json.dump(out, open(os.path.join(os.path.dirname(__file__), "mm_fit_main_results.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ["n_points", "n_runs"]}))
print("full", {k: out["full"][k] for k in ["rmse_log", "max_rel", "huber_cost"]}, out["full"]["start_costs_sorted"][:8])
for k, v in out["full"]["theta"].items(): print(f"  {k:10s} {v:9.4f}  se {out['se_gauss_newton'][k]['se']:.3f}")
print("near optima", [(round(o["rmse_log"], 5), round(o["max_rel"], 4)) for o in out["near_optima"]])
print("from paper start", out["from_paper_start_full_refit"]["rmse_log"], out["from_paper_start_full_refit"]["max_rel"], "paper-coeff start metrics", out["paper_coeffs_start"]["rmse_log"], out["paper_coeffs_start"]["max_rel"])
print("E fixed", out["E_fixed_paper"]["rmse_log"], out["E_fixed_paper"]["max_rel"])
for k, v in abl.items(): print(k, v["k"], round(v["rmse_log"], 5), round(v["max_rel"], 4), round(v["AIC"], 1), round(v["BIC"], 1))
print("jac", out["jacobian"]["cond"], out["jacobian"]["rank_gt_1e-3"], out["jacobian"]["rank_gt_1e-2"], "bound", out["at_bound"])
