"""R2-R4 계산(2026-12-28). numpy, scipy만 쓰고 표본 추출은 없다. 닫힌 식, 정확한 최소제곱, 결정적 격자만 쓴다.

part
  r2  그림 1, 2, 3, 5(위), 8의 곡선(fig_curves_reads.json, read_fig_curves.py가 만듦)으로 모델·필터별 곡선 재구성:
      읽기 검산(범례 최저·최고값), 격자 간격, 최저 위치가 격자 경계인지, 풀이 필터 최저를 넘는 교차 토큰, 경계 민감도,
      그림 8 범례가 최고값인지(최종값 아님) 점검
  r3  그림 6 외삽의 불확실성을 델타법(닫힌 식)으로 전파: 직선(3점, 4점)·2차 모형 비교표, 읽기 오차 하한, 그림 5 패널의 2차 적합
  r4  교차 에폭에서 필터 가치 배율 q(M, m)를 반복 가치 식으로 역산하고 로그선형 모형을 적합, 교차 에폭 예측을 읽은 값과 대조
  all
실행: 저장소 루트에서 OMP_NUM_THREADS=1 python3 data_filtering_bitter/analysis/filtering_r_checks.py <part>
결과: analysis/filtering_r_results.json
"""
import json, math, os, sys
import numpy as np
from scipy import stats, optimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import filtering_checks as fc  # noqa: E402  (g, FIG1, ols_extrap 재사용)

RES = os.path.join(HERE, "filtering_r_results.json")
CUR = json.load(open(os.path.join(HERE, "fig_curves_reads.json")))
READS = json.load(open(os.path.join(HERE, "fig56_reads.json")))
POOL_TOK = 6.7e8
L10 = math.log10


def save(part, obj):
    cur = json.load(open(RES)) if os.path.exists(RES) else {}
    cur[part] = obj
    json.dump(cur, open(RES, "w"), indent=1, ensure_ascii=False)


def curve(c):
    return sorted((float(a), float(b)) for a, b in c)


def cmetrics(c, better="low"):
    t = np.array([a for a, _ in c]); y = np.array([b for _, b in c])
    idx = int(np.argmin(y) if better == "low" else np.argmax(y))
    ratios = (t[1:] / t[:-1]).tolist()
    return dict(n=len(c), tokens=[round(x / 1e9, 3) for x in t], values=[round(float(v), 4) for v in y],
                step_ratios=[round(r, 3) for r in ratios], best_index=idx, best_value=round(float(y[idx]), 4),
                best_tokens_B=round(float(t[idx]) / 1e9, 3), best_at_first=idx == 0, best_at_last=idx == len(c) - 1,
                last_slope_per_doubling=round(float((y[-1] - y[-2]) / math.log2(t[-1] / t[-2])), 4),
                first_slope_per_doubling=round(float((y[1] - y[0]) / math.log2(t[1] / t[0])), 4))


def cross(pool, ref, shift=0.0):
    """풀 곡선(토큰, NLL)이 처음으로 ref - shift 아래로 내려가는 격자점과 로그 선형 보간 토큰."""
    r = ref - shift
    for i, (t, y) in enumerate(pool):
        if y < r:
            if i == 0:
                return dict(grid_tokens=t, interp_tokens=None, bracket=None, margin=r - y, note="첫 격자점에서 이미 아래")
            t0, y0 = pool[i - 1]
            f = (y0 - r) / (y0 - y)
            it = t0 * (t / t0) ** f
            return dict(grid_tokens=t, interp_tokens=it, bracket=(t0, t), margin=round(r - y, 4))
    return None


def part_r2():
    out = {}
    # 1) 읽기 검산: 곡선 최저(그림 1, 3, 5)·최고(그림 8)와 범례 숫자의 차(범례 숫자 집합에서 가장 가까운 값)
    leg = {"1": fc.FIG1}
    chk = {}
    for pn, d in CUR["fig1"].items():
        if pn == "_cal":
            continue
        rows = {}
        for s, cs in d.items():
            m = min(v for _, v in curve(cs[0]))
            rows[s] = round(m - fc.FIG1[pn][s], 4)
        chk[pn] = rows
    out["legend_check_fig1_min_minus_legend"] = chk
    out["legend_check_fig1_max_abs"] = max(abs(v) for r in chk.values() for v in r.values())
    chk3 = {}
    FIG3 = {"random": fc.FIG3_RANDOM, "shuffled": fc.FIG3_SHUF}
    for key, d in CUR["fig3"].items():
        kind, pn = key.split("_")
        rows = {"Pool": round(min(v for _, v in curve(d["Pool"][0])) - fc.FIG3_POOL[pn], 4)}
        for s, cs in d.items():
            if s == "Pool":
                continue
            pct = s.strip("+%")
            rows[s] = round(min(v for _, v in curve(cs[0])) - FIG3[kind][pn][pct], 4)
        chk3[key] = rows
    out["legend_check_fig3_min_minus_legend"] = chk3
    out["legend_check_fig3_max_abs"] = max(abs(v) for r in chk3.values() for v in r.values())
    # 2) 그림 1: 곡선 지표
    f1 = {}
    for pn, d in CUR["fig1"].items():
        if pn == "_cal":
            continue
        f1[pn] = {s: cmetrics(curve(cs[0])) for s, cs in d.items()}
    out["fig1_metrics"] = f1
    # 3) 풀이 필터 최저를 넘는 교차(670M 풀, 그림 1)와 그림 5 아래 N*와 대조
    bottom = {"80M": READS["fig5_bottom"]["80M"][0], "330M": READS["fig5_bottom"]["330M"][0], "1B": READS["fig5_bottom"]["1B"][0]}
    cr = {}
    for pn, d in CUR["fig1"].items():
        if pn == "_cal":
            continue
        pool = curve(d["CC"][0])
        cr[pn] = {}
        for s in ("RW", "EN", "SW", "RP"):
            ref = min(v for _, v in curve(d[s][0]))
            c = cross(pool, ref)
            if c is None:
                cr[pn][s] = None
                continue
            c = {k: (round(v / 1e9, 4) if k in ("grid_tokens", "interp_tokens") and v else v) for k, v in c.items()}
            if c.get("bracket"):
                c["bracket"] = [round(x / 1e9, 4) for x in c["bracket"]]
            c["epochs_grid"] = round(c["grid_tokens"] * 1e9 / POOL_TOK, 2)
            c["epochs_interp"] = round(c["interp_tokens"] * 1e9 / POOL_TOK, 2) if c.get("interp_tokens") else None
            cr[pn][s] = c
        if pn in bottom:
            cr[pn]["fig5_bottom_N_star_B"] = round(bottom[pn]["N_star"] / 1e9, 3)
            cr[pn]["fig5_bottom_epochs"] = round(bottom[pn]["epochs"], 2)
    out["fig1_pool_crossing"] = cr
    # 4) 그림 5(위): 1B 모델, 풀 크기 0.7B, 2B, 10B
    f5 = {}
    for pn, d in CUR["fig5_top"].items():
        if pn == "_cal":
            continue
        f5[pn] = {s: cmetrics(curve(cs[0])) for s, cs in d.items()}
    out["fig5_top_metrics"] = f5
    pool_size = {"700M": 6.7e8, "2B": 2.0e9, "10B": 1.0e10}
    cr5 = {}
    for pn, d in CUR["fig5_top"].items():
        if pn == "_cal":
            continue
        pool = curve(d["CC"][0]); rw = curve(d["RW"][0])
        ref = min(v for _, v in rw)
        shifts = {}
        for sh in (0.0, 0.01, 0.03, 0.06):
            c = cross(pool, ref, sh)
            shifts[str(sh)] = None if c is None else dict(
                grid_tokens_B=round(c["grid_tokens"] / 1e9, 3),
                interp_tokens_B=round(c["interp_tokens"] / 1e9, 3) if c.get("interp_tokens") else None,
                epochs_interp=round(c["interp_tokens"] / pool_size[pn], 2) if c.get("interp_tokens") else None,
                epochs_grid=round(c["grid_tokens"] / pool_size[pn], 2), margin=c["margin"])
        cr5[pn] = dict(rw_best=round(ref, 4), rw_best_at_first=cmetrics(rw)["best_at_first"], pool_last=round(pool[-1][1], 4),
                       pool_best_at_last=cmetrics(pool)["best_at_last"], crossing_if_rw_min_lowered_by=shifts)
        # 그림 5 아래(같은 1B 모델)의 N* 마커 위치에서 위쪽 곡선의 풀 NLL이 RW 최저보다 얼마나 높은가
        bm = {"700M": READS["fig5_bottom"]["1B"][0], "2B": READS["fig5_bottom"]["1B"][3], "10B": READS["fig5_bottom"]["1B"][4]}[pn]
        tt = np.log2([a for a, _ in pool]); vv = [b for _, b in pool]
        pv = float(np.interp(math.log2(bm["N_star"]), tt, vv))
        cr5[pn]["pool_nll_at_fig5_bottom_Nstar"] = dict(N_star_B=round(bm["N_star"] / 1e9, 3), epochs=round(bm["epochs"], 2),
                                                        pool_nll=round(pv, 4), minus_rw_best=round(pv - ref, 4))
        # 최저가 격자 안쪽이면 이웃 세 점(로그2 토큰 간격이 같다고 보고)을 지나는 포물선의 꼭짓점으로 최저를 다듬는다
        mrw = cmetrics(rw)
        if 0 < mrw["best_index"] < len(rw) - 1:
            i = mrw["best_index"]
            y0_, y1_, y2_ = rw[i - 1][1], rw[i][1], rw[i + 1][1]
            a_ = (y0_ + y2_) / 2 - y1_; b_ = (y2_ - y0_) / 2
            if a_ > 0:
                vmin = y1_ - b_ * b_ / (4 * a_)
                c = cross(pool, vmin)
                cr5[pn]["rw_parabola_refined_min"] = dict(
                    min=round(vmin, 4), lowered_by=round(y1_ - vmin, 4), vertex_offset_doublings=round(-b_ / (2 * a_), 3),
                    pool_crossing_still_exists=c is not None, margin=None if c is None else c["margin"])
        # RW가 첫 격자점에서 최저일 때: 처음 두 점의 기울기로 뒤로 외삽한 가상의 최저(RW 1에폭 지점까지)
        if cmetrics(rw)["best_at_first"]:
            sl = cmetrics(rw)["first_slope_per_doubling"]
            rw_tok = 0.13 * pool_size[pn]
            d2 = math.log2(rw[0][0] / rw_tok)
            cr5[pn]["rw_backward_extrap"] = dict(first_slope_per_doubling=sl, doublings_back_to_rw_1epoch=round(d2, 2),
                                                 hypothetical_nll_drop=round(max(0.0, sl) * d2, 4))
    out["fig5_top_crossing"] = cr5
    # 5) 그림 8: 범례 숫자가 곡선의 최고값인가(최종 점 아님), 최고가 최종 점인 곡선 비율, 일치 격자에서의 풀 대비 차이
    f8 = {}
    n_total = n_last = n_first = 0
    gaps = []
    matched = {}
    for key, d in CUR["fig8"].items():
        task, pn = key.split("_")
        f8[key] = {}
        for s, cs in d.items():
            m = cmetrics(curve(cs[0]), "high")
            f8[key][s] = dict(best=m["best_value"], best_idx=m["best_index"], n=m["n"], best_at_last=m["best_at_last"],
                              last=m["values"][-1], best_minus_last=round(m["best_value"] - m["values"][-1], 4))
            n_total += 1; n_last += m["best_at_last"]; n_first += m["best_at_first"]
            gaps.append(m["best_value"] - m["values"][-1])
        # 같은 토큰 수의 점에서 풀과 각 필터의 차이(마지막 공통 토큰)
        cc = dict(curve(d["CC"][0]))
        row = {}
        for s, cs in d.items():
            if s == "CC":
                continue
            c = dict(curve(cs[0]))
            common = [t for t in cc if any(abs(t / u - 1) < 0.02 for u in c)]
            if common:
                t = max(common)
                u = min(c, key=lambda z: abs(z / t - 1))
                row[s] = dict(tokens_B=round(t / 1e9, 3), pool_minus_filter=round(cc[t] - c[u], 4))
        matched[key] = row
    out["fig8_best_vs_last"] = dict(curves=n_total, best_at_last=n_last, best_at_first=n_first,
                                    mean_best_minus_last=round(float(np.mean(gaps)), 4), max=round(float(np.max(gaps)), 4))
    out["fig8_curve_metrics"] = f8
    out["fig8_matched_final_tokens_pool_minus_filter"] = matched
    # 범례 숫자와 곡선 최고값의 일치(그림 8): 범례를 읽은 단어에서 가져오지 않고, 곡선 최고를 0.0005 격자에서 보고
    lv = CUR["fig8_legend_values"]
    dev = []
    for key, d in CUR["fig8"].items():
        for s_, cs in d.items():
            b = max(v for _, v in curve(cs[0]))
            dev.append(min(abs(b - l) for l in lv[key]))
    out["fig8_curve_max_vs_legend_value"] = dict(curves=len(dev), max_abs_diff=round(max(dev), 4), mean_abs_diff=round(float(np.mean(dev)), 4))
    out["fig8_legend_note"] = "범례 숫자는 곡선의 최고값(5곳 대조에서 0.001 안), 최종 점이 아님. 비교는 곡선마다 최고 점이 다른 토큰 수에서 나온 값"
    # 6) 그림 2: 파레토 프런티어의 점 수
    out["fig2_points"] = {k: len(cs[0]) for k, cs in CUR["fig2"].items()}
    save("r2", out)
    return out


# ---------------------------------------------------------------- r3
def poly_fit_delta(x, y, deg, x0):
    """다항 최소제곱과 델타법: Var(yhat) = s2 g' (X'X)^-1 g (g = 설계 행), C = 10^yhat -> SE(C)/C = ln10 SE(yhat)."""
    x = np.asarray(x, float); y = np.asarray(y, float); n = len(x)
    X = np.vander(x, deg + 1)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    df = n - (deg + 1)
    sse = float(res @ res)
    s2 = sse / df if df > 0 else float("nan")
    g = np.vander(np.array([x0]), deg + 1)[0]
    cov = s2 * np.linalg.inv(X.T @ X) if df > 0 else None
    yh = float(g @ beta)
    se = math.sqrt(float(g @ cov @ g)) if cov is not None else float("nan")
    tq = stats.t.ppf(0.975, df) if df > 0 else float("nan")
    return dict(deg=deg, n=n, df=df, pred_log10=round(yh, 3), se_log10=round(se, 4) if df > 0 else None,
                rel_se_C=round(math.log(10) * se, 3) if df > 0 else None,
                t975=round(tq, 3) if df > 0 else None,
                ci_t_decades=[round(yh - tq * se, 2), round(yh + tq * se, 2)] if df > 0 else None,
                ci_normal_decades=[round(yh - 1.96 * se, 2), round(yh + 1.96 * se, 2)] if df > 0 else None,
                resid_sd=round(math.sqrt(s2), 4) if df > 0 else None, coeffs=[round(float(b), 5) for b in beta])


def part_r3():
    out = {}
    f6 = READS["fig6"]
    x0 = L10(2.4e14)
    stars = {"blue_4epoch": 3.6e30, "orange_600tok_per_param": 9.0e29}
    table = {}
    for name in stars:
        pts = f6[name]
        lx = [L10(p["pool"]) for p in pts]; ly = [L10(p["compute"]) for p in pts]
        mdl = {"linear_4pts": poly_fit_delta(lx, ly, 1, x0), "linear_3pts(7B 제외)": poly_fit_delta(lx[:3], ly[:3], 1, x0),
               "quadratic_4pts": poly_fit_delta(lx, ly, 2, x0)}
        # 선형 4점의 오차 분해: 기울기 불확실성의 기여(델타법)
        lx_a = np.array(lx); n = len(lx)
        sxx = float(((lx_a - lx_a.mean()) ** 2).sum())
        s2 = mdl["linear_4pts"]["resid_sd"] ** 2
        mdl["linear_4pts_decomposition"] = dict(se_slope=round(math.sqrt(s2 / sxx), 4), x0_minus_xbar=round(x0 - lx_a.mean(), 3),
                                              se_from_slope=round(math.sqrt(s2 / sxx) * (x0 - lx_a.mean()), 4),
                                              se_from_mean=round(math.sqrt(s2 / n), 4))
        # 읽기 오차 하한: 마커 중심 0.3 pt(y 로그 단위: 14 decade / 86.6 pt = 0.16 dex/pt), x는 6 decade / 116.15 pt = 0.0517 dex/pt
        mdl["reading_error_floor"] = dict(sigma_y_dex=round(0.3 * 14 / 86.58, 3), sigma_x_dex=round(0.3 * 6 / 116.15, 3),
                                          note="선형 4점에서 읽기 오차만으로의 예측 SE(델타법, y 잡음 σ_y)",
                                          se_log10=round(math.sqrt((0.3 * 14 / 86.58) ** 2 * (1 / n + (x0 - lx_a.mean()) ** 2 / sxx)), 4))
        mdl["paper_star"] = stars[name]
        mdl["paper_star_log10"] = round(L10(stars[name]), 3)
        table[name] = mdl
    out["fig6_extrapolation"] = table
    # 두 선의 예측 비(4배)와 델타법 SE의 비교: |log10 차| / SE
    d = L10(3.6e30) - L10(9.0e29)
    se2 = math.sqrt(table["blue_4epoch"]["linear_4pts"]["se_log10"] ** 2 + table["orange_600tok_per_param"]["linear_4pts"]["se_log10"] ** 2)
    out["blue_vs_orange_log10_gap"] = dict(gap=round(d, 3), se_independent_lines=round(se2, 4),
                                           note="두 선이 같은 N*(M, m)에서 나온 단면이라 독립이 아니므로 SE는 상한이 아니라 참고")
    # 그림 5 패널: 풀 크기에 대한 로그 에폭의 2차/1차 적합과 패널 끝 점(7B는 100B 목표)에서의 델타 SE
    pan = {}
    for p, rows in READS["fig5_bottom"].items():
        pts = [(t["pool"], t["epochs"]) for t in rows if t["kind"] in ("empirical",)]
        lx = [L10(a) for a, _ in pts]; ly = [L10(b) for _, b in pts]
        target = {"80M": 1.5e9, "330M": 1.0e10, "1B": 1.0e10, "7B": 1.0e11}[p]
        pan[p] = {"empirical_points": len(pts), "target_pool": target}
        for deg in (1, 2):
            if len(pts) >= deg + 1:
                pan[p][f"deg{deg}_log10_epochs_at_target"] = poly_fit_delta(lx, ly, deg, L10(target))
        proj = [t for t in rows if t["kind"] in ("projected", "star") and abs(t["pool"] / target - 1) < 0.05]
        if proj:
            pan[p]["paper_point_at_target"] = dict(kind=proj[0]["kind"], epochs=round(proj[0]["epochs"], 2),
                                                   log10=round(L10(proj[0]["epochs"]), 3))
    out["fig5_panel_fits"] = pan
    save("r3", out)
    return out


# ---------------------------------------------------------------- r4
F_RW = 0.13


def q_implied(E, f=F_RW, rstar=15.39):
    return fc.g(E, rstar) / (f * fc.g(E / f, rstar))


def cross_epoch_from_q(q, f=F_RW, rstar=15.39):
    h = lambda E: fc.g(E, rstar) - q * f * fc.g(E / f, rstar)
    lo, hi = 0.05, 400.0
    if h(lo) * h(hi) > 0:
        return float("nan")
    return optimize.brentq(h, lo, hi)


def ols(X, y):
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, k = X.shape
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    sse = float(res @ res)
    df = n - k
    s2 = sse / df if df > 0 else float("nan")
    cov = s2 * np.linalg.inv(X.T @ X) if df > 0 else np.full((k, k), np.nan)
    aic = n * math.log(sse / n) + 2 * k + (2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else float("nan"))
    return dict(beta=b, se=np.sqrt(np.diag(cov)), sse=sse, df=df, aic_c=aic, resid=res)


def part_r4():
    out = {"setup": "교차점(실측)마다 풀 에폭 E, 풀 크기 m, 모델 크기 M. q = g(E) / (f g(E/f)) (f = 0.13 RefinedWeb 비율, g는 반복 가치 식 D'/U). "
                    "로그선형 모형 log10 q = a + b log10(m/1e9) + c log10(M/1e8). 교차 에폭은 q를 식에 넣어 다시 풀어 대조한다."}
    msz = {"80M": 80e6, "330M": 330e6, "1B": 1e9, "7B": 7e9}
    for rstar, emax in [(15.39, 1e9), (6.0, 1e9), (15.39, 20.0), (6.0, 20.0)]:
        key = f"rstar_{rstar:g}" + ("" if emax > 1e8 else "_E_le_20")
        rows = []
        for p, v in READS["fig5_bottom"].items():
            for t in v:
                if t["kind"] != "empirical" or t["epochs"] > emax:
                    continue
                q = q_implied(t["epochs"], rstar=rstar)
                rows.append(dict(model=p, M=msz[p], pool=t["pool"], E=t["epochs"], q=q))
        y = np.array([math.log10(r["q"]) for r in rows])
        lm = np.array([L10(r["pool"] / 1e9) for r in rows])
        lM = np.array([L10(r["M"] / 1e8) for r in rows])
        one = np.ones(len(rows))
        models = {"const": np.c_[one], "pool_only": np.c_[one, lm], "model_only": np.c_[one, lM], "pool_and_model": np.c_[one, lm, lM],
                  "pool_x_model": np.c_[one, lm, lM, lm * lM]}
        fit = {}
        for name, X in models.items():
            o = ols(X, y)
            pred_q = 10 ** (X @ o["beta"])
            pred_E = np.array([cross_epoch_from_q(q, rstar=rstar) for q in pred_q])
            obs_E = np.array([r["E"] for r in rows])
            logerr = np.log10(pred_E) - np.log10(obs_E)
            fit[name] = dict(beta=[round(float(b), 4) for b in o["beta"]], se=[round(float(s), 4) for s in o["se"]], df=o["df"],
                             rmse_log10_q=round(math.sqrt(o["sse"] / len(rows)), 4), aic_c=round(o["aic_c"], 2),
                             rmse_log10_epochs=round(float(np.sqrt(np.nanmean(logerr ** 2))), 3),
                             max_abs_log10_epoch_err=round(float(np.nanmax(np.abs(logerr))), 3))
        # 상수 q 대비 F 검정(부분 모형), 풀 항과 모델 항의 개별 t
        c0 = ols(models["const"], y); c1 = ols(models["pool_and_model"], y)
        F = ((c0["sse"] - c1["sse"]) / 2) / (c1["sse"] / c1["df"])
        fit["F_const_vs_pool_and_model"] = dict(F=round(F, 2), p=round(float(1 - stats.f.cdf(F, 2, c1["df"])), 4))
        # 7B 목표(100B 풀, 31.9 에폭)에 대한 예측(투영 점은 적합에 안 씀)
        o = ols(models["pool_and_model"], y)
        x_t = np.array([1.0, L10(99.27), L10(7e9 / 1e8)])
        q_t = 10 ** float(x_t @ o["beta"])
        fit["predict_7B_100B"] = dict(q=round(q_t, 3), epochs=round(cross_epoch_from_q(q_t, rstar=rstar), 1), paper_target_epochs=31.9)
        o1 = ols(models["const"], y)
        fit["predict_7B_100B_const_q"] = dict(q=round(10 ** float(o1["beta"][0]), 3),
                                              epochs=round(cross_epoch_from_q(10 ** float(o1["beta"][0]), rstar=rstar), 1))
        out[key] = dict(points=[dict(model=r["model"], pool_B=round(r["pool"] / 1e9, 3), E=round(r["E"], 2), q=round(r["q"], 3)) for r in rows], fits=fit)
    save("r4", out)
    return out


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("r2", part_r2), ("r3", part_r3), ("r4", part_r4)):
        if w in (name, "all"):
            fn(); print(name, "done")
