"""R1-R3(2026-12-28): 받아 둔 10,000토큰 미리보기를 격자 탐색 + 닫힌 식 선형 최소제곱으로 정확히 적합한다(Adam 없음, 무작위 없음).
  r1  τ 제약 해제: 시그모이드 τ를 창 [0, 1](정규화 축) 안 대 [-3, 4]에서 맞춰 스펙트럼 첫 칸 몰림, 창 밖 비율, R², 폭을 비교
  r2  토큰별 지수·쌍곡·시그모이드(창 안, 해제) 적합의 AIC 비교, 시그모이드가 이기는 토큰 비율
  r3  τ 삼분위별 정렬 평균 손실 변화와 계단 후 지속 하락. 비교용: 저장소 규칙으로 제외된 토큰(선택 효과만 있는 집합)과 계단 없는 매끄러운 곡선 120개(결정적)
방법: 토큰마다 y = end + delta * b(x; 모수)에서 b는 비선형 모수 격자 위의 기저, (end, delta)는 닫힌 식 최소제곱.
시그모이드 b = 1 - sigmoid(lam (x - tau)), 지수 b = exp(-x/s), 쌍곡 b = 1/(1 + x/s), x는 [0, 1]로 정규화한 축.
실행: python3 analysis/stepwise_r_checks.py r1|r2|r3  (축마다 수 초-수십 초, torch 없음) 결과: analysis/stepwise_r_results.json
"""
import json, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "stepwise_r_results.json")
AX = ["step_axis_1m", "d_axis_1m", "m_axis_1m"]
axdf = pd.read_parquet(f"{ROOT}/data/previews/axes.parquet").set_index("asset")
LAMS = np.geomspace(0.5, 400.0, 40)          # 정규화 축 단위의 날카로움(1/창)
TAUS = np.round(np.arange(-3.0, 4.0 + 1e-9, 0.02), 4)  # 해제 격자(창 안은 0-1)
SGRID = np.geomspace(0.003, 30.0, 200)


def save(key, obj):
    cur = json.load(open(RES)) if os.path.exists(RES) else {}
    cur[key] = obj
    json.dump(cur, open(RES, "w"), indent=1, ensure_ascii=False)


def load(name):
    x = np.array(axdf.loc[name, "axis_values"], dtype=float)
    Y = np.stack(pd.read_parquet(f"{ROOT}/data/previews/{name}.parquet")["loss"].values).astype(np.float64)
    return x, (x - x[0]) / (x[-1] - x[0]), Y


def best_over_basis(Yc, tss, B, chunk=900):
    """B: (ncombo, n) 기저. 토큰별 RSS를 최소로 하는 기저 번호와 기울기(delta). 닫힌 식: RSS = TSS - (Yc.cb)^2/(cb.cb)."""
    N = Yc.shape[0]
    best_score = np.full(N, -1.0); best_idx = np.zeros(N, int); best_slope = np.zeros(N)
    Bc = B - B.mean(1, keepdims=True)
    den = (Bc ** 2).sum(1)
    ok = den > 1e-12
    for s in range(0, len(B), chunk):
        sl = slice(s, s + chunk)
        G = Yc @ Bc[sl].T                      # (N, chunk)
        score = np.where(ok[sl][None, :], G ** 2 / np.where(ok[sl], den[sl], 1.0)[None, :], -1.0)
        j = score.argmax(1)
        sc = score[np.arange(N), j]
        upd = sc > best_score
        best_score = np.where(upd, sc, best_score); best_idx = np.where(upd, s + j, best_idx)
        best_slope = np.where(upd, G[np.arange(N), j] / den[sl][j], best_slope)
    rss = np.maximum(tss - best_score, 1e-12)
    return best_idx, best_slope, rss


def sigmoid_basis(xn, taus, lams):
    T, Lm = np.meshgrid(taus, lams, indexing="ij")
    t, l = T.ravel(), Lm.ravel()
    B = 1.0 - 1.0 / (1.0 + np.exp(-np.clip(l[:, None] * (xn[None, :] - t[:, None]), -50, 50)))
    return B, t, l


def fit_sigmoid(xn, Y, tau_lo, tau_hi):
    """창 제약(tau_lo..tau_hi) 안의 격자 최적. 반환: tau, lam, delta, end, rss, r2"""
    mask = (TAUS >= tau_lo - 1e-9) & (TAUS <= tau_hi + 1e-9)
    B, t, l = sigmoid_basis(xn, TAUS[mask], LAMS)
    ym = Y.mean(1, keepdims=True); Yc = Y - ym
    tss = (Yc ** 2).sum(1)
    idx, slope, rss = best_over_basis(Yc, tss, B)
    b = B[idx]
    end = ym[:, 0] - slope * b.mean(1)
    return dict(tau=t[idx], lam=l[idx], delta=slope, end=end, rss=rss, tss=tss, r2=1 - rss / np.maximum(tss, 1e-12))


def fit_family(xn, Y, kind):
    if kind == "exp":
        B = np.exp(-xn[None, :] / SGRID[:, None])
    else:
        B = 1.0 / (1.0 + xn[None, :] / SGRID[:, None])
    ym = Y.mean(1, keepdims=True); Yc = Y - ym; tss = (Yc ** 2).sum(1)
    idx, slope, rss = best_over_basis(Yc, tss, B)
    return dict(s=SGRID[idx], delta=slope, rss=rss, r2=1 - rss / np.maximum(tss, 1e-12))


def aic(rss, n, k, c=True):
    a = n * np.log(rss / n) + 2 * k
    return a + (2 * k * (k + 1) / (n - k - 1) if c else 0)


def keep_pos(delta, r2):
    keep = ~((np.abs(delta) < 0.3) & (r2 < 0.5))
    return keep, delta > 0


def q(v):
    return [round(float(a), 4) for a in np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])]


# ------------------------------------------------------------------ r1
def part_r1():
    out = {"note": "τ는 정규화 축(창 = 0..1). 해제 격자는 -3..4(간격 0.02), 날카로움 격자 40개(0.5-400). keep/pos는 저장소 규칙(|δ|<0.3이면서 R²<0.5 제외, δ>0)"}
    for name in AX:
        t0 = time.time()
        x, xn, Y = load(name); n = len(x)
        fw = fit_sigmoid(xn, Y, 0.0, 1.0)
        fr = fit_sigmoid(xn, Y, -3.0, 4.0)
        kw, pw = keep_pos(fw["delta"], fw["r2"]); kr, pr = keep_pos(fr["delta"], fr["r2"])
        sw, sr = kw & pw, kr & pr
        edges = np.linspace(0, 1, 41)
        cw, _ = np.histogram(fw["tau"][sw], bins=edges)
        # 해제 적합: 창 밖 비율, 창 안 첫 칸
        tau_r = fr["tau"][sr]
        below = tau_r < 0.0; above = tau_r > 1.0; inside = ~below & ~above
        cr, _ = np.histogram(tau_r[inside], bins=edges)
        width_w = 4.394 / fw["lam"]; width_r = 4.394 / fr["lam"]
        res = dict(n_tokens=int(len(Y)), n_points=n,
                   window=dict(n_spectrum=int(sw.sum()), frac_first_bin=float(cw[0] / cw.sum()), frac_tau_at_0_edge=float(np.mean(fw["tau"][sw] <= 0.02)),
                               frac_tau_at_1_edge=float(np.mean(fw["tau"][sw] >= 0.98)), median_r2_all=float(np.median(fw["r2"])),
                               median_r2_spectrum=float(np.median(fw["r2"][sw])), median_width_over_window=float(np.median(width_w[sw])),
                               frac_r2_gt_0p5_all=float(np.mean(fw["r2"] > 0.5))),
                   relaxed=dict(n_spectrum=int(sr.sum()), frac_below_window=float(below.mean()), frac_above_window=float(above.mean()),
                                frac_inside_window=float(inside.mean()), frac_first_bin_among_inside=float(cr[0] / max(cr.sum(), 1)),
                                frac_first_bin_of_all=float(cr[0] / sr.sum()),
                                frac_at_new_lower_bound=float(np.mean(tau_r <= -2.98)), frac_at_new_upper_bound=float(np.mean(tau_r >= 3.98)),
                                tau_below_quantiles=q(tau_r[below]) if below.any() else None,
                                median_r2_all=float(np.median(fr["r2"])), median_r2_spectrum=float(np.median(fr["r2"][sr])),
                                median_width_over_window=float(np.median(width_r[sr])), median_width_below=float(np.median(width_r[sr][below])) if below.any() else None,
                                median_width_inside=float(np.median(width_r[sr][inside])),
                                frac_r2_gt_0p5_all=float(np.mean(fr["r2"] > 0.5))),
                   gain=dict(median_r2_gain_all=float(np.median(fr["r2"] - fw["r2"])), frac_r2_gain_gt_0p05=float(np.mean(fr["r2"] - fw["r2"] > 0.05)),
                             frac_tokens_tau_moved_outside=float(np.mean((fr["tau"] < -1e-9) | (fr["tau"] > 1 + 1e-9))),
                             frac_edge_tokens_moved_outside=float(np.mean(((fr["tau"] < -1e-9) | (fr["tau"] > 1 + 1e-9))[(fw["tau"] <= 0.02) | (fw["tau"] >= 0.98)]))))
        # 창 적합에서 첫 칸(τ <= 0.025)에 있던 토큰이 해제 적합에서 어디로 가는가
        first = sw & (fw["tau"] <= 0.025)
        res["first_bin_tokens"] = dict(n=int(first.sum()), relaxed_tau_quantiles=q(fr["tau"][first]), frac_relaxed_below_window=float(np.mean(fr["tau"][first] < 0)),
                                       frac_relaxed_at_lower_bound=float(np.mean(fr["tau"][first] <= -2.98)),
                                       median_r2_window=float(np.median(fw["r2"][first])), median_r2_relaxed=float(np.median(fr["r2"][first])),
                                       median_width_window=float(np.median(width_w[first])), median_width_relaxed=float(np.median(width_r[first])))
        # 캐시된 Adam 적합과의 일치 점검(창 적합 R²)
        npz = os.path.join(ROOT, ".scratch", f"fit_{name}_8000.npz")
        if os.path.exists(npz):
            F = dict(np.load(npz))
            res["adam_cache_check"] = dict(median_r2_adam=float(np.median(F["r2"])), median_r2_grid_window=float(np.median(fw["r2"])),
                                           corr_r2=float(np.corrcoef(F["r2"], fw["r2"])[0, 1]), median_r2_diff_grid_minus_adam=float(np.median(fw["r2"] - F["r2"])))
        res["seconds"] = round(time.time() - t0, 1)
        out[name] = res
        print(name, res["window"]["frac_first_bin"], res["relaxed"]["frac_below_window"], res["relaxed"]["frac_first_bin_of_all"], res["seconds"], flush=True)
    save("r1", out)
    return out


# ------------------------------------------------------------------ r2
def part_r2():
    out = {"note": "AICc = n ln(RSS/n) + 2k + 보정. 시그모이드 k = 4, 지수와 쌍곡 k = 3. 세 모형 모두 같은 격자·닫힌 식 최소제곱(정확한 비교)"}
    for name in AX:
        x, xn, Y = load(name); n = len(x)
        fw = fit_sigmoid(xn, Y, 0.0, 1.0); fr = fit_sigmoid(xn, Y, -3.0, 4.0)
        fe = fit_family(xn, Y, "exp"); fh = fit_family(xn, Y, "hyp")
        res = {}
        for tag, fs in (("sigmoid_window", fw), ("sigmoid_relaxed", fr)):
            a_s = aic(fs["rss"], n, 4); a_e = aic(fe["rss"], n, 3); a_h = aic(fh["rss"], n, 3)
            best_other = np.minimum(a_e, a_h)
            kp, pp = keep_pos(fs["delta"], fs["r2"])
            sel_sets = {"all": np.ones(len(Y), bool), "keep_pos": kp & pp, "r2_best_gt_0p5": np.maximum.reduce([fs["r2"], fe["r2"], fh["r2"]]) > 0.5,
                        "r2_best_gt_0p8": np.maximum.reduce([fs["r2"], fe["r2"], fh["r2"]]) > 0.8,
                        "interior_tau(0.1-0.9)_kept": kp & pp & (fs["tau"] > 0.1) & (fs["tau"] < 0.9) & (fs["lam"] < 400)}
            r = {}
            for sname, m in sel_sets.items():
                d = a_s[m] - best_other[m]            # 음수 = 시그모이드가 낫다
                r[sname] = dict(n=int(m.sum()), sigmoid_wins=float(np.mean(d < 0)), sigmoid_wins_by_gt2=float(np.mean(d < -2)),
                                sigmoid_wins_by_gt10=float(np.mean(d < -10)), other_wins_by_gt2=float(np.mean(d > 2)),
                                exp_best_of_other=float(np.mean((a_e < a_h)[m])), median_delta_aic_sigmoid_minus_best_other=float(np.median(d)),
                                median_r2=dict(sigmoid=float(np.median(fs["r2"][m])), exp=float(np.median(fe["r2"][m])), hyp=float(np.median(fh["r2"][m]))))
            res[tag] = r
        # 모형별 R² 분포(전체)
        res["median_r2_all"] = dict(sigmoid_window=float(np.median(fw["r2"])), sigmoid_relaxed=float(np.median(fr["r2"])), exp=float(np.median(fe["r2"])), hyp=float(np.median(fh["r2"])))
        res["frac_r2_gt_0p5"] = dict(sigmoid_window=float(np.mean(fw["r2"] > 0.5)), sigmoid_relaxed=float(np.mean(fr["r2"] > 0.5)), exp=float(np.mean(fe["r2"] > 0.5)), hyp=float(np.mean(fh["r2"] > 0.5)))
        # 시그모이드(창)가 이기는 토큰 중 폭이 창의 몇 배인가(매끄러운 감소를 흉내 내는 큰 폭인지)
        a_s = aic(fw["rss"], n, 4); best_other = np.minimum(aic(fe["rss"], n, 3), aic(fh["rss"], n, 3))
        winners = (a_s - best_other) < -2
        w = 4.394 / fw["lam"]
        res["sigmoid_window_winners_width"] = dict(n=int(winners.sum()), median_width_over_window=float(np.median(w[winners])) if winners.any() else None,
                                                   frac_width_lt_0p3=float(np.mean(w[winners] < 0.3)) if winners.any() else None,
                                                   frac_width_lt_1_spacing=float(np.mean(w[winners] < 1.0 / (n - 1))) if winners.any() else None,
                                                   frac_tau_interior=float(np.mean((fw["tau"][winners] > 0.1) & (fw["tau"][winners] < 0.9))) if winners.any() else None)
        out[name] = res
        print(name, {k: round(v["all"]["sigmoid_wins"], 3) for k, v in res.items() if k.startswith("sigmoid") and isinstance(v, dict) and "all" in v}, flush=True)
    save("r2", out)
    return out


# ------------------------------------------------------------------ r3
GRID = np.linspace(-0.2, 0.5, 15)  # 상대 위치(정규화 축, 창 길이 단위)


def aligned_raw(xn, Y, tau, delta, resid_sd):
    """토큰마다 pre 수준(상대 위치 -0.2..-0.1의 평균 손실)을 빼고 tau 기준으로 정렬한 평균 손실 변화. 격자점을 덮는 토큰만 평균한다."""
    sums = np.zeros(len(GRID)); cnt = np.zeros(len(GRID))
    amp = []
    for i in range(len(tau)):
        rel = xn - tau[i]
        pre_m = (rel >= -0.2) & (rel <= -0.1)
        if pre_m.sum() < 1:
            continue
        pre = Y[i][pre_m].mean()
        v = np.interp(GRID, rel, Y[i] - pre, left=np.nan, right=np.nan)
        ok = ~np.isnan(v)
        sums[ok] += v[ok]; cnt[ok] += 1
    return sums / np.maximum(cnt, 1), cnt


def summarize(curve, cnt):
    g = GRID
    pre = float(np.nanmean(curve[(g >= -0.2) & (g <= -0.1)]))
    near = float(np.nanmean(curve[(g >= 0.1) & (g <= 0.2)])); far = float(np.nanmean(curve[(g >= 0.4) & (g <= 0.5)]))
    step = pre - near                      # 계단 크기(양수 = 하락)
    drift = far - near                     # 계단 뒤 추가 변화(음수 = 계속 하락)
    return dict(step=round(step, 4), drift_after=round(drift, 4), drift_over_step=round(drift / step, 3) if abs(step) > 1e-9 else None,
                curve=[round(float(v), 4) for v in curve], n_covering=[int(c) for c in cnt])


def tertiles(xn, Y, f, mask):
    tau = f["tau"][mask]; delta = f["delta"][mask]; Ym = Y[mask]
    qs = np.quantile(tau, [0, 1 / 3, 2 / 3, 1])
    out = {}
    for i, nm in enumerate(["early", "middle", "late"]):
        m = (tau >= qs[i]) & (tau <= qs[i + 1])
        c, cnt = aligned_raw(xn, Ym[m], tau[m], delta[m], None)
        d = summarize(c, cnt)
        d.update(tau_range=[round(float(qs[i]), 3), round(float(qs[i + 1]), 3)], n=int(m.sum()), median_delta=round(float(np.median(delta[m])), 3),
                 median_width_over_window=round(float(np.median(4.394 / f["lam"][mask][m])), 3))
        out[nm] = d
    return out


def part_r3():
    out = {"note": "정렬 평균 손실 변화 = 토큰별(상대 위치 -0.2..-0.1 평균 손실)을 뺀 손실을 tau(정규화 축) 기준 상대 위치에서 평균. step = pre - 평균(+0.1..+0.2), drift_after = 평균(+0.4..+0.5) - 평균(+0.1..+0.2). 비교용 영가설 집합 = 저장소 규칙으로 제외된 토큰(|delta|<0.3이고 R2<0.5)을 같은 tau·폭 조건으로 정렬(선택 효과만 있는 집합)"}
    for name in AX:
        x, xn, Y = load(name)
        f = fit_sigmoid(xn, Y, -3.0, 4.0)
        kp, pp = keep_pos(f["delta"], f["r2"])
        width = 4.394 / f["lam"]
        cond = (f["tau"] > 0.15) & (f["tau"] < 0.85) & (width < 0.4)
        sel = kp & pp & cond
        sel_r2 = sel & (f["r2"] > 0.5)
        null = (~kp) & cond
        res = dict(n_kept_interior_sharp=int(sel.sum()), n_kept_interior_sharp_r2_gt_0p5=int(sel_r2.sum()), n_null=int(null.sum()),
                   kept=tertiles(xn, Y, f, sel), kept_r2_gt_0p5=tertiles(xn, Y, f, sel_r2) if sel_r2.sum() > 60 else None,
                   null_excluded=tertiles(xn, Y, f, null))
        # 폭이 한 체크포인트 간격보다 좁은(한 점 도약) 토큰의 비율
        res["frac_kept_interior_width_lt_1_spacing"] = float(np.mean(width[sel] < 1.0 / (len(x) - 1)))
        out[name] = res
        print(name, res["n_kept_interior_sharp"], res["n_null"], flush=True)
    x, xn, _ = load("step_axis_1m")
    s = np.geomspace(0.02, 5.0, 60)
    Ys = np.vstack([np.exp(-xn[None, :] / s[:, None]) + 1.5, 1.0 / (1.0 + xn[None, :] / s[:, None]) + 1.5])
    fb = fit_sigmoid(xn, Ys, -3.0, 4.0)
    out["smooth_baseline_T_grid"] = dict(n_tokens=int(len(Ys)), median_r2=float(np.median(fb["r2"])), tau_quantiles=q(fb["tau"]),
                                         frac_tau_in_window_0p15_0p85=float(np.mean((fb["tau"] > 0.15) & (fb["tau"] < 0.85))),
                                         frac_tau_below_window=float(np.mean(fb["tau"] < 0)), median_width_over_window=float(np.median(4.394 / fb["lam"])))
    save("r3", out)
    return out


if __name__ == "__main__":
    w = sys.argv[1]
    {"r1": part_r1, "r2": part_r2, "r3": part_r3}[w]()
    print(w, "done")
