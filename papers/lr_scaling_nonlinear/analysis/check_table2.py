"""표 2(707M, D_test=100B) 재현: 로그 학습률 예측 오차, 손실 차, ECR (원시 학습률 행만).
결과: check_table2_results.json. 유효 학습률(eta_eff) 행은 WS 궤적(파일당 55 MB)이 필요해 하지 않는다."""
import json, os, sys, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_data import grid, PARAMS
from lrfit import cubic_min

HERE = os.path.dirname(os.path.abspath(__file__))
g = grid()
TOK = 5e5
DT = 1e11
NT = 707e6


def curve(dim, step):
    steps, ks, V = g[dim]
    i = int(np.where(steps == step)[0][0])
    m = np.isfinite(V[i])
    x = -ks[m].astype(float); y = V[i][m]
    c = np.polyfit(x, y, 3)
    b, se, st = cubic_min(x, y)
    return x, y, c, b


def opt_series(dim):
    steps, ks, V = g[dim]
    D, b = [], []
    for i, s in enumerate(steps):
        m = np.isfinite(V[i])
        if m.sum() < 5: continue
        bb, se, st = cubic_min(-ks[m].astype(float), V[i][m])
        if np.isfinite(bb): D.append(s * TOK); b.append(bb)
    return np.array(D), np.array(b)

D7, b7 = opt_series(2048)
x200, y200, c200, btrue = curve(2048, 200000)
Ltrue = np.polyval(c200, btrue)
res = {"true_log2eta_707M_100B": btrue, "L_at_true_cubic": Ltrue, "grid_pts_707M_100B": dict(zip(x200.tolist(), y200.tolist()))}

# D축: 5B와 alpha2*100B 두 점을 지나는 직선 (log2 D 에 대해 선형 보간한 최적점 사용)
def b_at(D):
    return float(np.interp(np.log2(D), np.log2(D7), b7))

def d_axis(beta):
    D2 = (beta - 0.05) * DT
    b1, b2 = b_at(5e9), b_at(D2)
    slope = (b2 - b1) / (np.log2(D2) - np.log2(5e9))
    return b1 + slope * (np.log2(DT) - np.log2(5e9))

# N축: 100B에서 작은 모델들. 예산 = sum(N_i/707M). 조합을 찾는다.
dims = [256, 512, 768, 1024, 1536]
Ns = {d: PARAMS[d] for d in dims}
def n_axis_combo(combo):
    xs = np.log2([Ns[d] for d in combo]); ys = []
    for d in combo:
        steps, ks, V = g[d]
        i = int(np.where(steps == 200000)[0][0]); m = np.isfinite(V[i])
        ys.append(cubic_min(-ks[m].astype(float), V[i][m])[0])
    c = np.polyfit(xs, ys, 1)
    return float(np.polyval(c, np.log2(NT))), ys

paper = {13.00: {"D_eta": -0.7579, "gap": 57.25, "ecr": 14.70},
         17.00: {"D_eta": -0.6359, "gap": 40.28, "ecr": 10.25},
         20.64: {"D_eta": -0.5189, "N_eta": -0.5644, "gap": 26.48, "gapN": 30.07, "ecr": 6.91, "ecrN": 7.61},
         37.63: {"D_eta": -0.2363, "N_eta": -0.2685, "gap": 5.65, "gapN": 11.41, "ecr": 1.55, "ecrN": 3.23},
         55.10: {"D_eta": -0.1310, "N_eta": -0.2640, "gap": 1.76, "gapN": 11.10, "ecr": 0.50, "ecrN": 2.95}}

def gap_of(bhat):
    return float((np.polyval(c200, bhat) - np.polyval(c200, btrue)))

def ecr_of(bhat, lo_step):
    # eta_hat에서의 궤적 L(D) (각 D에서 3차 보간) -> L0 + A D^-gamma 적합 -> L*까지 필요한 추가 D
    steps, ks, V = g[2048]
    Ds, Ls = [], []
    for i, s in enumerate(steps):
        m = np.isfinite(V[i])
        if m.sum() < 5 or s < lo_step: continue
        c = np.polyfit(-ks[m].astype(float), V[i][m], 3)
        Ds.append(s * TOK); Ls.append(np.polyval(c, bhat))
    Ds = np.array(Ds); Ls = np.array(Ls)
    from scipy.optimize import least_squares
    LT = Ls[-1]
    def f(p):  # 마지막 점에 고정(anchor): L0 = LT - A DT^-gamma
        A, gam = p
        L0 = LT - A * DT ** (-gam)
        return (L0 + A * Ds ** (-gam)) - Ls
    best = None
    for g0 in (0.2, 0.5, 1.0):
        r = least_squares(f, [ (Ls[0]-LT) / (Ds[0] ** -g0 - DT ** -g0), g0], bounds=([0, 0.01], [1e30, 5]))
        if best is None or r.cost < best.cost: best = r
    A, gam = best.x
    L0 = LT - A * DT ** (-gam)
    Lstar = Ltrue
    if Lstar <= L0: return float("nan"), gam
    Dtot = ((Lstar - L0) / A) ** (-1 / gam)
    return float((Dtot - DT) / DT * 100), float(gam)

rows = []
for beta_pct, p in paper.items():
    beta = beta_pct / 100
    bd = d_axis(beta)
    r = {"beta": beta_pct, "paper": p, "D_eta_err_log2": bd - btrue, "D_gap_1e4": gap_of(bd) * 1e4}
    for lo in (50000, 100000):
        e, gam = ecr_of(bd, lo)
        r[f"D_ecr_pct_from{lo//1000}k"] = e; r[f"gamma_from{lo//1000}k"] = gam
    if "N_eta" in p:
        best = None
        for n in (2, 3, 4, 5):
            for combo in itertools.combinations(dims, n):
                bud = sum(Ns[d] for d in combo) / NT
                if abs(bud * 100 - beta_pct) < 1.5:
                    bn, ys = n_axis_combo(combo)
                    cand = {"combo": [PARAMS[d] / 1e6 for d in combo], "budget_pct": bud * 100, "err": bn - btrue, "gap": gap_of(bn) * 1e4}
                    r.setdefault("N_candidates", []).append(cand)
    rows.append(r)
res["rows"] = rows
json.dump(res, open(os.path.join(HERE, "check_table2_results.json"), "w"), indent=1, default=float)
for r in rows:
    print(r["beta"], "D err %.4f (paper %.4f) gap %.2f (%.2f) ecr50k %.2f ecr100k %.2f (paper %.2f)" % (r["D_eta_err_log2"], r["paper"]["D_eta"], r["D_gap_1e4"], r["paper"]["gap"], r["D_ecr_pct_from50k"], r["D_ecr_pct_from100k"], r["paper"]["ecr"]))
    for c in r.get("N_candidates", []):
        print("    N", c, "paper", r["paper"].get("N_eta"), r["paper"].get("gapN"))
