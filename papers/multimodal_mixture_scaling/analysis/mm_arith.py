"""논문 본문 산술 검산(식 2·4·6·7·8, 표 1, 그림 3, 본문 수치)과 6절 예시(120B-A29B, 15T 토큰)의 민감도. 결과: mm_arith_results.json"""
import sys, json, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, mm_law as L
out = {}
# 1) 본문 산술
out["cancel_50.72B"] = -0.558 * (1e12 / (1e12 + 1e11)) * 100  # B 토큰
out["capacity_factor_exp(c*0.9)"] = {m: float(np.exp(c * 0.9)) for m, c in [("text", -0.46), ("vision", -0.85), ("audio", -1.87)]}
out["c_ratio_audio_over_text"] = 1.87 / 0.46; out["c_ratio_audio_over_vision"] = 1.87 / 0.85
def marg(R, r):
    phi = lambda x: 1 + R * (1 - np.exp(-(x - 1) / R))
    return phi(r) - phi(r - 1)
out["marginal_worth_pct"] = {"vision_R=1.00": [round(100 * marg(0.998, r), 2) for r in (2, 3, 4, 5)],
                             "audio_R=1.76": [round(100 * marg(1.758, r), 2) for r in (2, 3, 4, 5)],
                             "paper_fig3_vision": [63.2, 23.2, 8.51, 3.13], "paper_fig3_audio": [76.3, 43.2, 24.4, 13.8]}
out["phi_cap_1+R"] = {"vision": 1.998, "audio": 2.758}
# 2) 계산 최적 지수 a=beta/(alpha+beta)
tab1 = {"text": (0.34, 0.34, 0.50), "vision": (0.50, 0.51, 0.50), "audio": (0.32, 0.52, 0.62)}
t4 = {"text": (0.337, 0.337), "vision": (0.568, 0.508), "audio": (0.324, 0.519)}
out["a_from_table1_ab"] = {m: round(b / (a + b), 3) for m, (a, b, _) in tab1.items()}
out["a_from_table4_ab"] = {m: round(b / (a + b), 3) for m, (a, b) in t4.items()}
out["a_reported"] = {m: v[2] for m, v in tab1.items()}
out["chinchilla_row"] = {"a_from_ab": round(0.28 / (0.34 + 0.28), 3), "reported": 0.46}
out["nmm_row"] = {"a_from_ab": round(0.34 / (0.30 + 0.34), 3), "reported": 0.53}
# 3) 테일러 근사(식 3, 8) 오차: 논문 계수, 비타겟 질량 0.9
rows = []
for m, al, c in [("text", 0.337, -0.457), ("vision", 0.568, -0.846), ("audio", 0.324, -1.873)]:
    x = al * c * 0.9
    rows.append({"mod": m, "exp(-alpha c (1-h))": float(np.exp(-x)), "first_order 1-alpha c(1-h)": float(1 - x),
                 "rel_gap_pct": float(100 * (1 - x - np.exp(-x)) / np.exp(-x))})
out["taylor_eq3_at_1-h=0.9"] = rows
rows = []
for t, be, vs in [("text<-vision (h_v=0.5)", 0.337, [(-0.558, 0.5)]), ("audio<-vision (h_v=0.9)", 0.519, [(-0.795, 0.9)]),
                  ("vision<-text (h_t=0.95)", 0.508, [(-0.583, 0.95)])]:
    g = sum(v * h for v, h in vs)
    rows.append({"case": t, "exp(-beta g)": float(np.exp(-be * g)), "first_order": float(1 - be * g),
                 "rel_gap_pct": float(100 * (1 - be * g - np.exp(-be * g)) / np.exp(-be * g))})
out["taylor_eq8"] = rows
# 4) 식 7: 국소 가산 계수 tau = v h_m (비반복, 총 토큰 고정)
out["tau_local_example"] = {"v=-0.795, h_audio=0.05": -0.795 * 0.05, "v=-0.558, h_text=0.5": -0.558 * 0.5}
# 5) 6절 예시 민감도: 120B 총 모수, 총 15T 토큰 = 텍스트 + r_v*1T + r_a*0.5T, 목적 sum(L_m - E_m)
res = json.load(open(os.path.join(os.path.dirname(__file__), "mm_fit_main_results.json")))
def theta(d): return np.array([d[k] for k in L.NAMES])
fits = {"full(우리 적합)": (theta(res["full"]["theta"]), ()), "no_transfer": (theta(res["ablations"]["no_transfer"]["theta"]), ("transfer",)),
        "no_capacity": (theta(res["ablations"]["no_capacity"]["theta"]), ("capacity",)),
        "near_optimum_4": (theta(res["near_optima"][-1]["theta"]), ()),
        "논문 계수+단일모달 A,B": (theta(res["paper_coeffs_start"]["theta"]), ())}
N = 120e9; TOT = 15e12; Uv, Ua = 1e12, 0.5e12
rv = np.linspace(1, 8, 281); ra = np.linspace(1, 14, 521)
RV, RA = np.meshgrid(rv, ra, indexing="ij")
Dt = TOT - RV * Uv - RA * Ua
ok = (Dt > 0.05 * TOT) & (Dt <= TOT)
def sumres(th, drop):
    tot = np.zeros_like(RV)
    for m, (Dm, Du, r) in enumerate([(Dt, Dt, np.ones_like(Dt)), (RV * Uv, Uv * np.ones_like(RV), RV), (RA * Ua, Ua * np.ones_like(RA), RA)]):
        D3 = [Dt, RV * Uv, RA * Ua]; h = [x / (D3[0] + D3[1] + D3[2]) for x in D3]
        hv = np.stack([x.ravel() for x in h], 1)
        P = {"N": np.full(Dm.size, N), "m": np.full(Dm.size, m), "hv": hv, "Dunq": Du.ravel(), "rr": r.ravel(), "y": np.zeros(Dm.size)}
        pr = L.predict(th, P, drop).reshape(RV.shape) - th[m]
        tot += pr
    return tot
sens = {}
for nm, (th, drop) in fits.items():
    s = sumres(th, drop); s = np.where(ok, s, np.inf)
    i = np.unravel_index(np.argmin(s), s.shape)
    sens[nm] = {"r_vision": float(RV[i]), "r_audio": float(RA[i]), "D_text_T": float(Dt[i] / 1e12), "sum_resid": float(s[i]),
                "at_grid_edge": bool(i[0] in (0, s.shape[0] - 1) or i[1] in (0, s.shape[1] - 1))}
    print(nm, sens[nm])
out["example_120B_15T_sensitivity"] = sens
out["example_paper"] = {"D_text_T": 9.7, "r_vision": 2.6, "r_audio": 5.3, "N_ratio_vs_max_fit": 120e9 / 8.27e9, "token_ratio_vs_150B": 15e12 / 150e9}
json.dump(out, open(os.path.join(os.path.dirname(__file__), "mm_arith_results.json"), "w"), indent=1)
for k, v in out.items():
    if k != "example_120B_15T_sensitivity": print(k, v)
