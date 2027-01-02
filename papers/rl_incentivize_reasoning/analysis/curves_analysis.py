"""PDF에서 읽은 pass@k 곡선(digitize_*.json)으로 교차 k, 문항 수 단위의 격차, 쌍 비교 정확 검정의 범위, 선명화 모형의 예측을 계산한다.
난수 없음, 모델 추론 없음.

  C1  패널마다: k=1 값, 교차 k(기반이 처음 RL과 같거나 높아지는 k, 로그 보간), 지속 교차 k(그 뒤로 계속 기반 >= RL), 마지막 k의 격차와 문항 수 환산,
      쌍 비교 정확 검정 p의 최선(c=0)·중간(c=N의 1%)·최악 범위, 두 모델 모두 천장(>=0.99)인지
  C2  문항 수 N 확인: 곡선 끝값 x N 이 정수에 얼마나 가까운가(축 보정과 N의 검증)
  C3  토이 모형: 문항별 성공 확률 p ~ Beta(a, b)를 기반 곡선에 적합하고, RL = 로그 오즈 변환 p' = sigmoid(g * logit(p) + d).
      (i) g=1(모든 문항에 같은 양 d를 더함)을 RL의 pass@1 에 맞추면 RL 곡선이 기반 위에 머물고 교차가 나오지 않는다(p' >= p 이면 모든 k에서 pass@k 가 커지므로 당연한 결과).
      (ii) (g, d)를 RL 곡선 전체에 맞추면 어느 정도로 재현되는지와 g > 1(어려운 문항은 더 어려워짐)이 필요한지를 본다.

문항 수 N: AIME24 30, AMC23 40, MATH500 500, Minerva 272, OlympiadBench 675, GSM8K 1319 (저자 저장소 math/examples/math_eval/data/*/test.jsonl 의 줄 수).
논문 본문은 N을 적지 않았고, 곡선 끝값이 1/N 의 정수배로 복원되는지(C2)로 AIME24·AMC23·MATH500·Minerva 의 N을 확인했다.

결과는 curves_analysis_results.json. 실행: python -I analysis/curves_analysis.py   (numpy, scipy)
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, expit
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest

HERE = Path(__file__).parent
F2 = json.load(open(HERE / "digitize_fig2_results.json"))
EX = json.load(open(HERE / "digitize_extra_results.json"))
N_OF = {"AIME24": 30, "AMC23": 40, "MATH500": 500, "Minerva": 272, "Olympiad": 675, "GSM8K": 1319}


def sign_p(b, c):
    n = b + c
    return 1.0 if n == 0 else float(binomtest(min(b, c), n, 0.5).pvalue)


def crossing(k, base, rl):
    """기반이 처음 RL 이상이 되는 k(로그 보간)와, 그 뒤로 끝까지 기반 >= RL 인 가장 작은 k."""
    k = np.asarray(k, float)
    d = np.asarray(base) - np.asarray(rl)
    lk = np.log2(k)
    first = None
    for i in range(len(d)):
        if d[i] >= 0:
            if i == 0:
                first = float(k[0])
            else:
                t = -d[i - 1] / (d[i] - d[i - 1])
                first = float(2 ** (lk[i - 1] + t * (lk[i] - lk[i - 1])))
            break
    neg = np.where(d < 0)[0]
    if len(neg) == 0:
        persist = float(k[0])
    elif neg[-1] == len(d) - 1:
        persist = None
    else:
        i = neg[-1]
        t = -d[i] / (d[i + 1] - d[i])
        persist = float(2 ** (lk[i] + t * (lk[i + 1] - lk[i])))
    return first, persist


def panel_stats(name, k, base, rl, N):
    k = np.asarray(k, float)
    base = np.asarray(base, float)
    rl = np.asarray(rl, float)
    first, persist = crossing(k, base, rl)
    out = {
        "name": name, "N": N, "k_max": float(k[-1]), "k1_base": float(base[0]), "k1_rl": float(rl[0]),
        "rl_gain_k1_points": round((rl[0] - base[0]) * 100, 2),
        "last_base": float(base[-1]), "last_rl": float(rl[-1]),
        "last_gap_points": round((base[-1] - rl[-1]) * 100, 2),
        "max_rl_advantage_points": round(float(np.max(rl - base)) * 100, 2),
        "k_at_max_rl_advantage": float(k[int(np.argmax(rl - base))]),
        "first_cross_k": None if first is None else round(first, 1),
        "persistent_cross_k": None if persist is None else round(persist, 1),
        "both_saturated_ge_0.99": bool(base[-1] >= 0.99 and rl[-1] >= 0.99),
    }
    if N:
        B = round(base[-1] * N)
        R = round(rl[-1] * N)
        out["problems_base"], out["problems_rl"] = B, R
        d = B - R
        out["gap_problems"] = d
        if d != 0:
            hi, lo = (B, R) if d > 0 else (R, B)
            dd = abs(d)
            cmax = min(lo, N - hi)
            cmid = min(cmax, round(0.01 * N))
            out["sign_p_best"] = float(f"{sign_p(dd, 0):.3g}")
            out["sign_p_mid"] = float(f"{sign_p(cmid + dd, cmid):.3g}")
            out["sign_p_worst"] = float(f"{sign_p(cmax + dd, cmax):.3g}")
        else:
            out["sign_p_best"] = out["sign_p_mid"] = out["sign_p_worst"] = 1.0
        out["snap_residual_last_base"] = round(abs(base[-1] * N - round(base[-1] * N)), 3)
        out["snap_residual_last_rl"] = round(abs(rl[-1] * N - round(rl[-1] * N)), 3)
    return out


panels = []
for key, v in F2.items():
    panels.append(("fig2", panel_stats(f"그림 2 {v['bench']} {v['model']}", v["k"], v["base"], v["rl"], N_OF[v["bench"]])))
for key, v in EX.items():
    if "base" not in v or "rl" not in v:
        continue
    N = None
    if "AMC23" in key:
        N = N_OF["AMC23"]
    elif "GSM8K" in key:
        N = N_OF["GSM8K"]
    elif "AIME24" in key:
        N = 30
    elif "AIME25" in key:
        N = 30
    elif "Minerva" in key:
        N = N_OF["Minerva"]
    fig = key.split()[0].lower()
    panels.append((fig, panel_stats(key, v["base"]["k"], v["base"]["v"], v["rl"]["v"], N)))

res = {"panels": [p for _, p in panels]}

# ---- C2 끝값 복원 잔차
snap = {}
for bench, N in N_OF.items():
    r = []
    for _, p in panels:
        if p["N"] == N and "snap_residual_last_base" in p:
            r += [p["snap_residual_last_base"], p["snap_residual_last_rl"]]
    if r:
        snap[bench] = {"N": N, "n_values": len(r), "median_residual_in_problems": round(float(np.median(r)), 3), "max_residual_in_problems": round(float(np.max(r)), 3), "random_expectation": 0.25}
res["C2_snap"] = snap

# ---- 요약: 그림 2의 16패널
f2 = [p for f, p in panels if f == "fig2"]
res["fig2_summary"] = {
    "n_panels": len(f2),
    "n_first_cross": sum(1 for p in f2 if p["first_cross_k"] is not None),
    "n_persistent_cross_by_kmax": sum(1 for p in f2 if p["persistent_cross_k"] is not None),
    "last_gap_points_min_max": [min(p["last_gap_points"] for p in f2), max(p["last_gap_points"] for p in f2)],
    "n_last_gap_positive": sum(1 for p in f2 if p["last_gap_points"] > 0),
    "n_gap_ge_1_problem": sum(1 for p in f2 if p.get("gap_problems", 0) >= 1),
    "n_sign_p_best_lt_0.05": sum(1 for p in f2 if p.get("sign_p_best", 1) < 0.05),
    "n_sign_p_mid_lt_0.05": sum(1 for p in f2 if p.get("sign_p_mid", 1) < 0.05),
    "n_sign_p_worst_lt_0.05": sum(1 for p in f2 if p.get("sign_p_worst", 1) < 0.05),
    "aime_panels_problem_gaps": {p["name"]: [p["gap_problems"], p["sign_p_best"]] for p in f2 if "AIME" in p["name"]},
}

# ---- C3 선명화 모형
M = 4000
U = (np.arange(M) + 0.5) / M


def passk_beta(a, b, k):
    k = np.asarray(k, float)
    return 1.0 - np.exp(betaln(a, b + k) - betaln(a, b))


def fit_beta(k, base):
    k = np.asarray(k, float)
    y = np.asarray(base, float)

    def loss(z):
        a, b = np.exp(z)
        return float(np.mean((passk_beta(a, b, k) - y) ** 2))

    best = None
    for z0 in ([-1.0, 0.0], [-0.3, 0.5], [-2.0, -1.0], [0.0, 1.0], [-1.5, 1.5]):
        r = minimize(loss, z0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-12, "maxiter": 2000})
        if best is None or r.fun < best.fun:
            best = r
    a, b = np.exp(best.x)
    return float(a), float(b), float(np.sqrt(best.fun))


def tilted(a, b, g, d, k):
    """문항별 성공 확률 p ~ Beta(a, b) 를 로그 오즈 변환 p' = sigmoid(g * logit(p) + d) 로 옮긴 정책의 pass@k 와 pass@1(구적: 분위수 격자 M점)."""
    p = beta_dist.ppf(U, a, b)
    p = np.clip(p, 1e-300, 1 - 1e-16)
    lg = np.log(p) - np.log1p(-p)
    q2 = expit(-(g * lg + d))  # 1 - p'
    k = np.asarray(k, float)
    return 1.0 - np.mean(np.exp(np.outer(k, np.log(np.clip(q2, 1e-300, 1)))), axis=1), float(1.0 - q2.mean())


def fit_shift(a, b, target_p1):
    """g=1(모든 문항의 로그 오즈에 같은 양을 더함)일 때 RL 의 pass@1 에 맞는 d."""
    lo, hi = -6.0, 12.0
    f_lo = tilted(a, b, 1.0, lo, [1])[1] - target_p1
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f = tilted(a, b, 1.0, mid, [1])[1] - target_p1
        if f_lo * f <= 0:
            hi = mid
        else:
            lo, f_lo = mid, f
    return 0.5 * (lo + hi)


def fit_tilt(a, b, k, rl):
    k = np.asarray(k, float)
    y = np.asarray(rl, float)

    def loss(z):
        g, d = z
        if g <= 0.05:
            return 1e3
        return float(np.mean((tilted(a, b, g, d, k)[0] - y) ** 2))

    best = None
    for z0 in ([1.0, 0.5], [2.0, 1.0], [1.5, 0.0], [0.7, 1.0]):
        r = minimize(loss, z0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-11, "maxiter": 400})
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x[0]), float(best.x[1]), float(np.sqrt(best.fun))


# 구적 검증: g=1, d=0 이면 닫힌 식과 같아야 한다
a0, b0 = 0.4, 0.9
ks = np.array([1, 2, 8, 32, 128, 1024])
chk = np.max(np.abs(tilted(a0, b0, 1.0, 0.0, ks)[0] - passk_beta(a0, b0, ks)))
res["C3_quadrature_check_max_abs_err_identity"] = float(chk)

shp = []
for key, v in F2.items():
    k = np.array(v["k"])
    base = np.array(v["base"])
    rl = np.array(v["rl"])
    a, b, rmse = fit_beta(k, base)
    d1 = fit_shift(a, b, rl[0])
    pred_shift, p1s = tilted(a, b, 1.0, d1, k)
    g2, d2, rmse2 = fit_tilt(a, b, k, rl)
    pred2, _ = tilted(a, b, g2, d2, k)
    shp.append({
        "name": f"{v['bench']} {v['model']}", "bench": v["bench"], "model": v["model"], "a": round(a, 4), "b": round(b, 4), "fit_rmse_points_base": round(rmse * 100, 2),
        "shift_only": {"d": round(d1, 3), "pred_last_rl": round(float(pred_shift[-1]), 4), "pred_gap_points": round(float(base[-1] - pred_shift[-1]) * 100, 2)},
        "tilt2": {"gamma": round(g2, 3), "delta": round(d2, 3), "rmse_rl_curve_points": round(rmse2 * 100, 2), "pred_last_rl": round(float(pred2[-1]), 4), "pred_gap_points": round(float(base[-1] - pred2[-1]) * 100, 2)},
        "obs_gap_points": round(float(base[-1] - rl[-1]) * 100, 2), "obs_rl_last": float(rl[-1]),
        "k": [float(x) for x in k], "base": [float(x) for x in base], "rl": [float(x) for x in rl],
        "pred_base_beta": [round(float(x), 4) for x in passk_beta(a, b, k)],
        "pred_shift": [round(float(x), 4) for x in pred_shift], "pred_tilt2": [round(float(x), 4) for x in pred2],
    })
res["C3_tilt"] = shp
res["C3_summary"] = {
    "n_panels": len(shp),
    "shift_only_pred_gap_points_min_max": [min(s["shift_only"]["pred_gap_points"] for s in shp), max(s["shift_only"]["pred_gap_points"] for s in shp)],
    "shift_only_n_pred_gap_positive": sum(1 for s in shp if s["shift_only"]["pred_gap_points"] > 0),
    "tilt2_median_rmse_points": round(float(np.median([s["tilt2"]["rmse_rl_curve_points"] for s in shp])), 2),
    "tilt2_max_rmse_points": round(float(np.max([s["tilt2"]["rmse_rl_curve_points"] for s in shp])), 2),
    "tilt2_gamma_range": [round(min(s["tilt2"]["gamma"] for s in shp), 2), round(max(s["tilt2"]["gamma"] for s in shp), 2)],
    "tilt2_n_gamma_gt_1": sum(1 for s in shp if s["tilt2"]["gamma"] > 1),
    "beta_fit_rmse_median_points": round(float(np.median([s["fit_rmse_points_base"] for s in shp])), 2),
}
json.dump(res, open(HERE / "curves_analysis_results.json", "w"), ensure_ascii=False, indent=1)

print("== 패널 요약 (fig, name, k1 base/rl, 교차k, 지속교차k, 끝격차(점), 문항, p_best/mid/worst)")
for f, p in panels:
    print(f, p["name"], "k1", round(p["k1_base"], 3), round(p["k1_rl"], 3), "cross", p["first_cross_k"], p["persistent_cross_k"], "gap", p["last_gap_points"], p.get("gap_problems"), p.get("sign_p_best"), p.get("sign_p_mid"), p.get("sign_p_worst"), "sat" if p["both_saturated_ge_0.99"] else "")
print(json.dumps(res["C2_snap"], ensure_ascii=False))
print(json.dumps(res["fig2_summary"], ensure_ascii=False))
print(res["C3_quadrature_check_max_abs_err_identity"])
for s_ in shp:
    print(s_["name"], "beta", s_["a"], s_["b"], "fitrmse", s_["fit_rmse_points_base"], "shift pred gap", s_["shift_only"]["pred_gap_points"], "tilt g,d", s_["tilt2"]["gamma"], s_["tilt2"]["delta"], "rmse", s_["tilt2"]["rmse_rl_curve_points"], "pred/obs gap", s_["tilt2"]["pred_gap_points"], s_["obs_gap_points"])
print(json.dumps(res["C3_summary"], ensure_ascii=False))
