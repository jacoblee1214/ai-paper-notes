"""고정 시험: 논문 계수를 고정하거나 한 계수를 격자로 훑으며 나머지를 다시 맞춥니다. 결과: mm_fit_profile_results.json"""
import sys, json, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, mm_law as L
df = L.load(); rows = L.points(df[df.split == "fit"]); P = L.pack(rows); n = len(rows)
res = json.load(open(os.path.join(os.path.dirname(__file__), "mm_fit_main_results.json")))
th_full = np.array([res["full"]["theta"][k] for k in L.NAMES])
rss_full = res["full"]["rmse_log"] ** 2 * n
u = L.uni_init(rows)
out = {"rss_full": rss_full, "n": n}

def run(fixed, n_start=10, seed=11, th0=None):
    t, c, _ = L.fit(P, n_start=n_start, seed=seed, th0=th_full if th0 is None else th0, fixed=fixed)
    m = L.metrics(t, P)
    return {"rmse_log": m["rmse_log"], "max_rel": m["max_rel"], "rss": m["rmse_log"] ** 2 * n, "theta": dict(zip(L.NAMES, t.tolist()))}

paperE = {"E_text": 1.910, "E_vision": 5.670, "E_audio": 4.365}
paper_ab = {"alpha_text": 0.337, "beta_text": 0.337, "alpha_vision": 0.568, "beta_vision": 0.508, "alpha_audio": 0.324, "beta_audio": 0.519}
paper_v = {"v_V->T": -0.558, "v_T->V": -0.583, "v_A->T": 0.146, "v_T->A": -0.102, "v_A->V": 0.130, "v_V->A": -0.795}
paper_c = {"c_text": -0.457, "c_vision": -0.846, "c_audio": -1.873}
paper_R = {"R_V": 0.998, "R_A": 1.758}
tests = {"E_paper": paperE, "alpha_beta_paper": paper_ab, "v_paper": paper_v, "c_paper": paper_c, "R_paper": paper_R,
         "audio_inert(v_A->T=v_A->V=0)": {"v_A->T": 0.0, "v_A->V": 0.0},
         "all_v_zero": {k: 0.0 for k in paper_v},
         "v_V->A=-0.795": {"v_V->A": -0.795}, "v_V->A=0": {"v_V->A": 0.0},
         "v_T->V=-0.583": {"v_T->V": -0.583}, "v_V->T=-0.558": {"v_V->T": -0.558},
         "E_alpha_beta_paper": {**paperE, **paper_ab}}
out["constrained"] = {}
for name, fx in tests.items():
    r = run(fx)
    k_free = 26 - len(fx)
    nfix = len(fx)
    F = ((r["rss"] - rss_full) / nfix) / (rss_full / (n - 26))
    r["delta_rss_pct"] = 100 * (r["rss"] / rss_full - 1)
    r["F"] = F; r["n_fixed"] = nfix
    out["constrained"][name] = r
    print(f"{name:32s} rmse {r['rmse_log']:.5f} max {r['max_rel']:.4f} dRSS {r['delta_rss_pct']:7.1f}%  F({nfix},{n-26})={F:.2f}", flush=True)
# v_V->A 프로파일
prof = {}
for g in [-1.4, -1.0, -0.795, -0.4, 0.0, 0.4, 0.8]:
    r = run({"v_V->A": g}, n_start=6)
    prof[str(g)] = {"rmse_log": r["rmse_log"], "max_rel": r["max_rel"], "rss": r["rss"]}
    print("profile v_V->A", g, round(r["rmse_log"], 5), round(r["max_rel"], 4), flush=True)
out["profile_v_V->A"] = prof
json.dump(out, open(os.path.join(os.path.dirname(__file__), "mm_fit_profile_results.json"), "w"), indent=1)
