"""그림 14·5의 정확도 히스토그램(digitize_hist_results.json)과 pass@k 곡선(digitize_fig2/extra)을 맞대어 본다. 난수 없음, 모델 추론 없음.

  H1  항등식 점검: n개 표본의 불편 pass@k 추정량은 k = n 에서 지시 함수이므로 곡선 끝값 = 1 - (0.0 구간 문항 수)/N 이어야 한다.
      히스토그램(막대)과 곡선(선)은 다른 그림 요소라서, 이 일치는 두 읽기 모두의 독립 검증이고 n 도 확인해 준다.
  H2  pass@1 범위: 구간 경계로 평균 정확도의 하한·상한(하한 = sum 문항 수 x 구간 아래 끝, 상한 = 위 끝)을 만들고 곡선의 k=1 값이 그 안에 드는지 본다.
  H3  03 §7의 토이가 히스토그램을 예측하는가. 문항별 성공 확률 p ~ Beta(a, b)를 **기반 곡선만으로** 맞추고(히스토그램은 쓰지 않음),
      RL = p' = sigmoid(g * logit p + d)의 (g, d)를 **RL 곡선만으로** 맞춘다. 그 두 분포에서 n개 표본의 정확도 c/n 를 12개 구간에 넣어
      기대 문항 수를 만들고 관측 히스토그램과 비교한다(총변동 거리 TV = sum|예측 - 관측| / (2N), 0이면 일치).
      기준선: (i) RL 히스토그램 = 기반 히스토그램(변화 없음), (ii) g=1 이동 토이(RL pass@1 에 d를 맞춤).
  H4  (g, d)를 히스토그램에도 맞추는 상한 실험은 하지 않는다(과적합이 되어 검증이 아님).

문항 수 N: AIME24 30, AMC23 40, MATH500 500, Minerva 272, Olympiad 675, GSM8K 1319(표본 수 n 은 곡선의 마지막 k).
결과는 hist_analysis_results.json. 실행: python -I analysis/hist_analysis.py (numpy, scipy)
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, expit
from scipy.stats import beta as beta_dist
from scipy.stats import binom

HERE = Path(__file__).parent
H = json.load(open(HERE / "digitize_hist_results.json"))
F2 = json.load(open(HERE / "digitize_fig2_results.json"))
EX = json.load(open(HERE / "digitize_extra_results.json"))
N_OF = {"AIME24": 30, "AMC23": 40, "MATH500": 500, "Minerva": 272, "Olympiad": 675, "GSM8K": 1319}
M = 4000
U = (np.arange(M) + 0.5) / M
EDGES = [i / 10 for i in range(0, 10)]  # 구간: {0} | (0,.1] ... (.8,.9] | (.9,1) | {1}


# ---- curves_analysis.py 와 같은 토이(식은 같고, 이 스크립트에서 다시 정의한다)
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


def tilted_p(a, b, g, d):
    p = np.clip(beta_dist.ppf(U, a, b), 1e-300, 1 - 1e-16)
    lg = np.log(p) - np.log1p(-p)
    return expit(g * lg + d)


def passk_from_p(pp, k):
    q = np.clip(1.0 - pp, 1e-300, 1)
    return 1.0 - np.mean(np.exp(np.outer(np.asarray(k, float), np.log(q))), axis=1)


def fit_tilt(a, b, k, rl):
    y = np.asarray(rl, float)

    def loss(z):
        g, d = z
        if g <= 0.05:
            return 1e3
        return float(np.mean((passk_from_p(tilted_p(a, b, g, d), k) - y) ** 2))

    best = None
    for z0 in ([1.0, 0.5], [2.0, 1.0], [1.5, 0.0], [0.7, 1.0]):
        r = minimize(loss, z0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-11, "maxiter": 400})
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x[0]), float(best.x[1]), float(np.sqrt(best.fun))


def fit_shift(a, b, target_p1):
    lo, hi = -6.0, 12.0
    f_lo = tilted_p(a, b, 1.0, lo).mean() - target_p1
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f = tilted_p(a, b, 1.0, mid).mean() - target_p1
        if f_lo * f <= 0:
            hi = mid
        else:
            lo, f_lo = mid, f
    return 0.5 * (lo + hi)


def hist_from_p(pp, n, N):
    """문항별 성공 확률 pp(구적점)에서 n개 표본의 정확도 c/n 가 12개 구간에 드는 기대 문항 수."""
    thr = [int(np.floor(e * n + 1e-9)) for e in EDGES[:10]] + [n - 1]  # c <= thr[i] <=> 정확도 <= 0, .1, ..., .9 그리고 c <= n-1
    cdf = np.stack([binom.cdf(t, n, pp) for t in thr], axis=1)
    probs = np.concatenate([cdf[:, :1], np.diff(cdf, axis=1), 1.0 - cdf[:, -1:]], axis=1)  # 12열: {0}, (0,.1], ..., (.8,.9], (.9,1), {1}
    return N * probs.mean(axis=0)


def tv(x, y, N):
    return float(np.sum(np.abs(np.asarray(x) - np.asarray(y))) / (2 * N))


def curve_of(bench, model):
    if f"{bench}|{model}" in F2:
        v = F2[f"{bench}|{model}"]
        return np.array(v["k"]), np.array(v["base"]), np.array(v["rl"])
    for key, v in EX.items():
        if key.startswith("Fig10") and bench in key and model in key:
            return np.array(v["base"]["k"]), np.array(v["base"]["v"]), np.array(v["rl"]["v"])
    raise KeyError((bench, model))


out = {"panels": []}
for key, h in H.items():
    if key == "fig5":
        continue
    bench, model = h["bench"], h["model"]
    N = N_OF[bench]
    k, base, rl = curve_of(bench, model)
    n = int(round(k[-1]))
    hb = np.array([round(x) for x in h["base_count"]])
    hr = np.array([round(x) for x in h["rl_count"]])
    assert hb.sum() == N and hr.sum() == N
    rec = {"key": key, "N": N, "n_assumed": n, "obs_base": hb.tolist(), "obs_rl": hr.tolist()}
    # H1
    rec["H1_bin0_obs"] = [int(hb[0]), int(hr[0])]
    rec["H1_bin0_from_curve_end"] = [round(N * (1 - base[-1]), 2), round(N * (1 - rl[-1]), 2)]
    rec["H1_abs_diff"] = [round(abs(hb[0] - N * (1 - base[-1])), 2), round(abs(hr[0] - N * (1 - rl[-1])), 2)]
    # H2: 구간 경계로 평균 정확도의 범위. 구간 i의 아래·위 끝
    # 구간: 0:{0}, 1:(0,.1], ..., 9:(.8,.9], 10:(.9,1), 11:{1}. 평균 정확도의 하한은 구간의 아래 끝, 상한은 위 끝
    lo = np.array([0, 0.0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0])
    hi = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.0])
    for who, cnt, c1 in (("base", hb, base[0]), ("rl", hr, rl[0])):
        lo_m, hi_m = float((cnt * lo).sum() / N), float((cnt * hi).sum() / N)
        rec[f"H2_{who}_pass1_bounds"] = [round(lo_m, 4), round(hi_m, 4)]
        rec[f"H2_{who}_curve_k1"] = round(float(c1), 4)
        rec[f"H2_{who}_inside"] = bool(lo_m - 1e-9 <= c1 <= hi_m + 1e-9)
    # H3
    a, b, rmse = fit_beta(k, base)
    g, d, rmse_rl = fit_tilt(a, b, k, rl)
    d1 = fit_shift(a, b, rl[0])
    pb = hist_from_p(tilted_p(a, b, 1.0, 0.0), n, N)
    pr = hist_from_p(tilted_p(a, b, g, d), n, N)
    ps = hist_from_p(tilted_p(a, b, 1.0, d1), n, N)
    rec.update({
        "beta_a": round(a, 4), "beta_b": round(b, 4), "beta_fit_rmse_points": round(rmse * 100, 2),
        "tilt_g": round(g, 3), "tilt_d": round(d, 3), "tilt_rmse_points": round(rmse_rl * 100, 2), "shift_d": round(d1, 3),
        "pred_base": [round(float(x), 2) for x in pb], "pred_rl_tilt": [round(float(x), 2) for x in pr], "pred_rl_shift": [round(float(x), 2) for x in ps],
        "TV_base_pred": round(tv(pb, hb, N), 4),
        "TV_rl_tilt": round(tv(pr, hr, N), 4),
        "TV_rl_shift": round(tv(ps, hr, N), 4),
        "TV_rl_no_change": round(tv(hb, hr, N), 4),
        # 0.0 구간은 H1 항등식으로 곡선 끝값이 이미 정하므로, 끝점과 무관한 중간 구간 1–10(0 초과 1 미만)만의 거리도 본다
        "L1mid_base_pred": round(float(np.abs(pb[1:11] - hb[1:11]).sum() / (2 * N)), 4),
        "L1mid_rl_tilt": round(float(np.abs(pr[1:11] - hr[1:11]).sum() / (2 * N)), 4),
        "L1mid_rl_shift": round(float(np.abs(ps[1:11] - hr[1:11]).sum() / (2 * N)), 4),
        "L1mid_rl_no_change": round(float(np.abs(hb[1:11] - hr[1:11]).sum() / (2 * N)), 4),
        # 0.0 구간과 1.0 구간(양 끝)의 예측 대 관측, 그리고 RL 뒤 두 끝 구간의 변화 방향
        "ends_obs_base": [int(hb[0]), int(hb[11])], "ends_obs_rl": [int(hr[0]), int(hr[11])],
        "ends_pred_base": [round(float(pb[0]), 1), round(float(pb[11]), 1)],
        "ends_pred_rl_tilt": [round(float(pr[0]), 1), round(float(pr[11]), 1)],
        "ends_pred_rl_shift": [round(float(ps[0]), 1), round(float(ps[11]), 1)],
        "obs_zero_bin_rises": bool(hr[0] > hb[0]), "pred_tilt_zero_bin_rises": bool(pr[0] > pb[0]), "pred_shift_zero_bin_rises": bool(ps[0] > pb[0]),
        "obs_top_bin_rises": bool(hr[11] > hb[11]), "pred_tilt_top_bin_rises": bool(pr[11] > pb[11]),
    })
    out["panels"].append(rec)

P = out["panels"]
out["H1_summary"] = {
    "n_panels": len(P),
    "max_abs_diff_problems": max(max(p["H1_abs_diff"]) for p in P),
    "n_panels_all_diff_le_0.5": sum(1 for p in P if max(p["H1_abs_diff"]) <= 0.5),
}
out["H2_summary"] = {"n_values": 2 * len(P), "n_inside": sum(int(p["H2_base_inside"]) + int(p["H2_rl_inside"]) for p in P)}
out["H3_summary"] = {
    "median_TV": {k_: round(float(np.median([p[k_] for p in P])), 4) for k_ in ("TV_base_pred", "TV_rl_tilt", "TV_rl_shift", "TV_rl_no_change")},
    "max_TV": {k_: round(float(np.max([p[k_] for p in P])), 4) for k_ in ("TV_base_pred", "TV_rl_tilt", "TV_rl_shift", "TV_rl_no_change")},
    "median_L1mid": {k_: round(float(np.median([p[k_] for p in P])), 4) for k_ in ("L1mid_base_pred", "L1mid_rl_tilt", "L1mid_rl_shift", "L1mid_rl_no_change")},
    "n_tilt_beats_no_change_mid": sum(1 for p in P if p["L1mid_rl_tilt"] < p["L1mid_rl_no_change"]),
    "n_tilt_beats_shift_mid": sum(1 for p in P if p["L1mid_rl_tilt"] < p["L1mid_rl_shift"]),
    "n_tilt_beats_no_change": sum(1 for p in P if p["TV_rl_tilt"] < p["TV_rl_no_change"]),
    "n_tilt_beats_shift": sum(1 for p in P if p["TV_rl_tilt"] < p["TV_rl_shift"]),
    "n_obs_zero_bin_rises": sum(1 for p in P if p["obs_zero_bin_rises"]),
    "n_pred_tilt_zero_bin_rises": sum(1 for p in P if p["pred_tilt_zero_bin_rises"]),
    "n_pred_shift_zero_bin_rises": sum(1 for p in P if p["pred_shift_zero_bin_rises"]),
    "n_obs_top_bin_rises": sum(1 for p in P if p["obs_top_bin_rises"]),
    "n_pred_tilt_top_bin_rises": sum(1 for p in P if p["pred_tilt_top_bin_rises"]),
}
json.dump(out, open(HERE / "hist_analysis_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out["H1_summary"]), json.dumps(out["H2_summary"]))
print(json.dumps(out["H3_summary"], ensure_ascii=False))
for p in P:
    print(p["key"], "n", p["n_assumed"], "H1", p["H1_abs_diff"], "H2", p["H2_base_inside"], p["H2_rl_inside"], "TV base/tilt/shift/none", p["TV_base_pred"], p["TV_rl_tilt"], p["TV_rl_shift"], p["TV_rl_no_change"],
          "ends obs", p["ends_obs_base"], p["ends_obs_rl"], "pred", p["ends_pred_base"], p["ends_pred_rl_tilt"])
