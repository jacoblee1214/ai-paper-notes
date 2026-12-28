"""273 Smooth Scaling Laws Hide Stepwise Token Learning 검산 (numpy/scipy, 결정적, 몬테카를로 없음).
입력: data/previews/*.parquet(저자 공개 10,000토큰 미리보기), .scratch/fit_*.npz(fit_axes.py의 캐시).
출력: analysis/stepwise_checks_results.json"""
import os, json, numpy as np, pandas as pd
from scipy.optimize import curve_fit, minimize
from scipy.stats import norm
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
EP = 8000
AX = {"step_axis_1m": "T(스텝)", "d_axis_1m": "D(10억 토큰)", "m_axis_1m": "M(GFLOPs/토큰)"}
axdf = pd.read_parquet(f"{ROOT}/data/previews/axes.parquet").set_index("asset")
R = {}


def load(name):
    x = np.array(axdf.loc[name, "axis_values"], dtype=float)
    Y = np.stack(pd.read_parquet(f"{ROOT}/data/previews/{name}.parquet")["loss"].values).astype(float)
    F = dict(np.load(f"{ROOT}/.scratch/fit_{name}_{EP}.npz"))
    return x, Y, F


def pl(a, k, al, E):
    return k * a ** (-al) + E


def fit_pl(a, L, p0=None):
    a0 = a / a[0]
    best = None
    for al0 in (0.1, 0.3, 0.6, 1.0):
        try:
            p, _ = curve_fit(lambda t, k, al, E: pl(t, k, al, E), a0, L,
                             p0=[L[0] - L[-1] + 0.1, al0, L[-1] - 0.05], bounds=([0, 1e-3, 0], [1e3, 5, 10]), maxfev=20000)
            s = np.sum((pl(a0, *p) - L) ** 2)
            if best is None or s < best[0]:
                best = (s, p)
        except Exception:
            pass
    return best[1], best[0]


def sigm(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def pulse(u, lam, delta):
    return delta * lam * 0.25 / np.cosh(np.clip(0.5 * lam * u, -40, 40)) ** 2


def recon(xe, taus, deltas, lams, g_lam, g_delta, N):
    """공유 펄스 g(식 4)의 sech^2 모수(g_lam, g_delta)로 토큰 전체를 평행 이동한 합 / N (식 6)."""
    return np.array([pulse(a - taus, g_lam, g_delta).sum() for a in xe]) / N


def rate_emp(x, m):
    return np.sqrt(x[:-1] * x[1:]), -np.diff(m) / np.diff(x)


# ---------------- A. 평균 손실 곡선의 거듭제곱 적합, 남겨 둔 점 예측 ----------------
A = {}
for name in AX:
    x, Y, F = load(name)
    m = Y.mean(0)
    n = len(x)
    rec = {"n_points": n, "span_decades": float(np.log10(x[-1] / x[0])), "mean_loss_first": float(m[0]), "mean_loss_last": float(m[-1]),
           "total_drop": float(m[0] - m[-1])}
    p, sse = fit_pl(x, m)
    rec["full"] = {"alpha": float(p[1]), "E": float(p[2]), "k": float(p[0]), "rmse": float(np.sqrt(sse / n))}
    # 선형 로그 적합(2모수)과 비교
    c = np.polyfit(np.log(x), m, 1)
    rec["loglinear_rmse"] = float(np.sqrt(np.mean((np.polyval(c, np.log(x)) - m) ** 2)))
    # E 프로파일: SSE가 최소의 1.1배 이내인 (alpha 범위)
    als = []
    for E in np.linspace(max(0, m[-1] - 1.5), m[-1] - 1e-3, 400):
        z = m - E
        if np.any(z <= 0):
            continue
        cc = np.polyfit(np.log(x / x[0]), np.log(z), 1)
        pred = E + np.exp(np.polyval(cc, np.log(x / x[0])))
        s = np.sum((pred - m) ** 2)
        als.append((E, -cc[0], s))
    als = np.array(als)
    ok = als[:, 2] <= 1.1 * sse + 1e-12
    rec["alpha_range_sse_within_10pct"] = [float(als[ok, 1].min()), float(als[ok, 1].max())] if ok.any() else None
    rec["E_range_sse_within_10pct"] = [float(als[ok, 0].min()), float(als[ok, 0].max())] if ok.any() else None
    # 남겨 둔 점: 앞 60%로 맞추고 뒤 40% 예측
    ho = {}
    for frac in (0.5, 0.7):
        k = int(round(frac * n))
        pp, _ = fit_pl(x[:k], m[:k])
        a0 = x[:k][0]
        pred = pl(x[k:] / a0, *pp)
        cc = np.polyfit(np.log(x[:k]), m[:k], 1)
        pred_ll = np.polyval(cc, np.log(x[k:]))
        ho[str(frac)] = {"fit_points": k, "extrap_factor": float(x[-1] / x[k - 1]), "extrap_decades": float(np.log10(x[-1] / x[k - 1])),
                         "holdout_rmse_powerlaw": float(np.sqrt(np.mean((pred - m[k:]) ** 2))),
                         "holdout_rmse_loglinear": float(np.sqrt(np.mean((pred_ll - m[k:]) ** 2))),
                         "pred_last_powerlaw": float(pred[-1]), "pred_last_loglinear": float(pred_ll[-1]), "actual_last": float(m[-1]),
                         "alpha_fit": float(pp[1]), "E_fit": float(pp[2])}
    rec["holdout"] = ho
    # 점별 표본 표준오차(토큰 표본 1만 개 대 100만 개): 토큰 평균의 SE는 경로 차이로 쓰면 짝 자료라 작다
    d = Y - Y.mean(1, keepdims=True)
    rec["token_loss_std_first"] = float(Y[:, 0].std()); rec["se_of_mean_first"] = float(Y[:, 0].std() / np.sqrt(len(Y)))
    A[name] = rec
R["A_mean_curve_fits"] = A

# ---------------- B. 토큰별 시그모이드 적합의 품질, 전이 폭, 경계 몰림 ----------------
B = {}
for name in AX:
    x, Y, F = load(name)
    span = x[-1] - x[0]
    keep = ~((np.abs(F["delta"]) < 0.3) & (F["r2"] < 0.5))
    pos = F["delta"] > 0
    width = 4.394 / F["lam"]  # 10-90% 전이 폭(축 단위)
    spacing = np.diff(x)
    # 각 토큰의 tau 위치 체크포인트 간격
    idx = np.clip(np.searchsorted(x, F["tau"]), 1, len(x) - 1)
    loc_spacing = spacing[idx - 1]
    edge = (F["tau"] < x[0] + 0.02 * span) | (F["tau"] > x[-1] - 0.02 * span)
    q = lambda v: [float(t) for t in np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])]
    mean_raw = Y.mean(0)
    # 평균 시그모이드 곡선
    pred = F["end"][:, None] + F["delta"][:, None] * (1 - sigm(F["lam"][:, None] * (x[None, :] - F["tau"][:, None])))
    mean_sig = pred.mean(0)
    r2_level = 1 - np.sum((mean_raw - mean_sig) ** 2) / np.sum((mean_raw - mean_raw.mean()) ** 2)
    rx, rr = rate_emp(x, mean_raw); _, rs = rate_emp(x, mean_sig)
    r2_rate = 1 - np.sum((rr - rs) ** 2) / np.sum((rr - rr.mean()) ** 2)
    # 기준선: 점 3개 모수 거듭제곱 하나가 평균 곡선을 설명하는 R^2
    p, sse = fit_pl(x, mean_raw)
    r2_pl_level = 1 - sse / np.sum((mean_raw - mean_raw.mean()) ** 2)
    # 토큰당 모수 대 자료 점
    kept_med = float(np.median(F["tau"][keep & pos]))
    # 전이 폭의 tau 의존성: kept & pos 토큰을 tau 사분위로 나눠 폭의 중앙값
    sel = keep & pos
    qs = np.quantile(F["tau"][sel], [0, 1 / 3, 2 / 3, 1])
    wby = []
    for i in range(3):
        mk = sel & (F["tau"] >= qs[i]) & (F["tau"] <= qs[i + 1])
        wby.append({"tau_range": [float(qs[i]), float(qs[i + 1])], "median_width": float(np.median(width[mk])),
                    "median_width_over_tau": float(np.median(width[mk] / np.maximum(F["tau"][mk], 1e-9))),
                    "median_spacing": float(np.median(loc_spacing[mk])), "n": int(mk.sum())})
    inter = keep & pos & ~edge
    qi = np.quantile(F["tau"][inter], [0, 1 / 3, 2 / 3, 1]); wint = []
    for i in range(3):
        mk = inter & (F["tau"] >= qi[i]) & (F["tau"] <= qi[i + 1])
        wint.append({"tau_range": [float(qi[i]), float(qi[i + 1])], "median_width": float(np.median(width[mk])),
                     "median_width_over_tau": float(np.median(width[mk] / F["tau"][mk])), "n": int(mk.sum()),
                     "median_r2": float(np.median(F["r2"][mk]))})
    B[name] = {"n_tokens": int(len(x) and Y.shape[0]), "r2_quantiles_all": q(F["r2"]), "frac_r2_gt_0.5_all": float(np.mean(F["r2"] > 0.5)),
               "frac_r2_gt_0.8_all": float(np.mean(F["r2"] > 0.8)), "kept_fraction_repo_rule": float(keep.mean()),
               "r2_quantiles_kept": q(F["r2"][keep]), "frac_r2_gt_0.8_kept": float(np.mean(F["r2"][keep] > 0.8)),
               "frac_delta_positive": float(pos.mean()), "tau_median_kept_pos": kept_med,
               "width_median_kept_pos": float(np.median(width[sel])), "width_over_span_median": float(np.median(width[sel]) / span),
               "frac_width_lt_1spacing": float(np.mean(width[sel] < loc_spacing[sel])),
               "frac_width_lt_2spacing": float(np.mean(width[sel] < 2 * loc_spacing[sel])),
               "frac_tau_at_edge_2pct": float(edge[keep].mean()),
               "width_by_tau_tertile": wby, "n_interior_kept_pos": int(inter.sum()), "interior_width_by_tau_tertile": wint,
               "interior_median_r2": float(np.median(F["r2"][inter])), "interior_frac_r2_gt_0.5": float(np.mean(F["r2"][inter] > 0.5)),
               "edge_tokens_median_width_over_span": float(np.median(width[keep & pos & edge]) / span),
               "mean_curve_R2_level_sigmoids": float(r2_level), "mean_curve_R2_level_single_powerlaw": float(r2_pl_level),
               "rate_R2_sigmoids_vs_empirical": float(r2_rate),
               "params_per_token": 4, "points_per_token": int(len(x))}
R["B_token_fit_quality"] = B

# ---------------- C. 학습 시간 스펙트럼 모형 비교, 지수 대응 ----------------
def binfit(counts, edges):
    """푸아송 우도로 세 모형을 40칸 히스토그램에 맞춰 AIC를 비교한다. 밀도 모형: 거듭제곱, 지수, 로그정규."""
    c = counts.astype(float); lo, hi = edges[:-1], edges[1:]
    tot = c.sum()
    res = {}
    def mass_pl(th):
        b = th[0]
        if abs(b - 1) < 1e-6: b = 1 + 1e-6
        F_ = lambda t: t ** (1 - b) / (1 - b)
        w = F_(hi) - F_(lo); return w / w.sum()
    def mass_exp(th):
        s = th[0]; F_ = lambda t: -np.exp(-t / s); w = F_(hi) - F_(lo); return w / w.sum()
    def mass_ln(th):
        mu, sg = th; F_ = lambda t: norm.cdf((np.log(t) - mu) / sg); w = np.clip(F_(hi) - F_(lo), 1e-300, None); return w / w.sum()
    scl = edges[0]
    def nll(mass_f, th):
        mass = np.clip(mass_f(th), 1e-12, None); return -(c * np.log(mass)).sum()
    out = {}
    # 축 스케일 정규화: 모든 edge를 edges[0]로 나눈다
    e = edges / scl; lo, hi = e[:-1], e[1:]
    for nm, f, th0, bnd in (("power_law", mass_pl, [1.5], [(0.01, 8)]), ("exponential", mass_exp, [2.0], [(0.05, 500)]),
                            ("lognormal", mass_ln, [np.log(1.5), 0.5], [(-3, 5), (0.05, 5)])):
        best = None
        for t0 in ([th0] if nm != "power_law" else [[0.5], [1.5], [3.0]]):
            r = minimize(lambda th: nll(f, th), t0, bounds=bnd, method="L-BFGS-B")
            if best is None or r.fun < best.fun: best = r
        k = len(th0)
        out[nm] = {"params": [float(v) for v in best.x], "nll": float(best.fun), "aic": float(2 * best.fun + 2 * k)}
        # 체계적 편차: 가장 큰 칸 잔차(표준화)
        mass = f(best.x); exp_c = mass * tot
        out[nm]["max_abs_pearson_resid"] = float(np.max(np.abs((c - exp_c) / np.sqrt(np.maximum(exp_c, 1e-9)))))
        out[nm]["chi2_per_bin"] = float(np.sum((c - exp_c) ** 2 / np.maximum(exp_c, 1e-9)) / (len(c) - k))
    return out

C = {}
for name in AX:
    x, Y, F = load(name)
    keep = ~((np.abs(F["delta"]) < 0.3) & (F["r2"] < 0.5)); pos = F["delta"] > 0
    sel = keep & pos
    tau = F["tau"][sel]
    edges = np.linspace(x[0], x[-1], 41)
    counts, _ = np.histogram(tau, bins=edges)
    dens = counts / np.diff(edges) / counts.sum()
    cen = np.sqrt(edges[:-1] * edges[1:])
    ok = counts > 0
    # 로그-로그 가중 최소제곱(가중 1/count): 논문이 그림 3C에서 보는 직선 기울기
    w = np.sqrt(counts[ok])
    sl, ic = np.polyfit(np.log(cen[ok]), np.log(dens[ok]), 1, w=w)
    # 첫 칸(경계 몰림) 제외 기울기
    ok2 = ok.copy(); ok2[0] = False
    sl2, _ = np.polyfit(np.log(cen[ok2]), np.log(dens[ok2]), 1, w=np.sqrt(counts[ok2]))
    mods = binfit(counts, edges)
    mods_int = binfit(counts[1:], edges[1:])
    # 손실 도함수 기울기: 평균 곡선의 로그-로그
    m = Y.mean(0); rx, rr = rate_emp(x, m)
    okr = rr > 0
    slr, _ = np.polyfit(np.log(rx[okr]), np.log(rr[okr]), 1)
    alpha = A[name]["full"]["alpha"]
    C[name] = {"n_in_spectrum": int(sel.sum()), "counts_first_bin": int(counts[0]), "counts_last_bin": int(counts[-1]),
               "frac_first_bin": float(counts[0] / counts.sum()), "frac_last_bin": float(counts[-1] / counts.sum()),
               "spectrum_loglog_slope_all_bins": float(sl), "spectrum_loglog_slope_without_first_bin": float(sl2),
               "rate_loglog_slope": float(slr), "n_rate_points_positive": int(okr.sum()), "alpha_meancurve_fit": float(alpha),
               "alpha_plus_1": float(alpha + 1), "models": mods, "models_without_first_bin": mods_int,
               "delta_aic_expo_minus_power_without_first_bin": float(mods_int["exponential"]["aic"] - mods_int["power_law"]["aic"]),
               "delta_aic_lognormal_minus_power_without_first_bin": float(mods_int["lognormal"]["aic"] - mods_int["power_law"]["aic"]),
               "delta_aic_expo_minus_power": float(mods["exponential"]["aic"] - mods["power_law"]["aic"]),
               "delta_aic_lognormal_minus_power": float(mods["lognormal"]["aic"] - mods["power_law"]["aic"])}
R["C_spectrum_models"] = C

# ---------------- D. 재구성: 공유 펄스, 델타 펄스, 토큰 분할 ----------------
D = {}
for name in AX:
    x, Y, F = load(name)
    N = Y.shape[0]
    keep = ~((np.abs(F["delta"]) < 0.3) & (F["r2"] < 0.5))
    posk = keep & (F["delta"] > 0); negk = keep & (F["delta"] < 0)
    m = Y.mean(0); rx, rr = rate_emp(x, m)
    # 시그모이드 내포 도함수(정확한 합)
    def sig_rate(xe):
        return np.array([ (pulse(a - F["tau"][keep], F["lam"][keep], F["delta"][keep])).sum() for a in xe]) / N
    rs = sig_rate(rx)
    # 공유 펄스: 논문처럼 tau가 [20%,80%] 구간인 토큰의 평균 펄스 -> sech^2 대표값(모수 평균)
    lo, hi = x[0] + 0.1 * (x[-1] - x[0]), x[0] + 0.9 * (x[-1] - x[0])
    mk = posk & (F["tau"] >= lo) & (F["tau"] <= hi)
    # 평균 펄스 g의 적분은 평균 delta, 폭은 평균 lambda^-1 가중. 공유 모수: 중앙값
    g_lam = float(np.median(F["lam"][mk])); g_delta = float(np.mean(F["delta"][mk]))
    gdn = float(np.mean(np.abs(F["delta"][negk & (F["tau"] >= lo) & (F["tau"] <= hi)]))) if negk.sum() else 0.0
    rc = np.array([pulse(a - F["tau"][posk], g_lam, g_delta).sum() - pulse(a - F["tau"][negk], g_lam, gdn).sum() for a in rx]) / N
    # 델타 펄스: 폭 0, 질량만. 같은 rate 격자에서 스펙트럼 히스토그램을 평활 없이 쓴다 -> 체크포인트 간격 폭의 사각 펄스
    bw = np.diff(x)
    sp_pos = np.array([np.sum((F["tau"][posk] >= x[i]) & (F["tau"][posk] < x[i + 1])) for i in range(len(x) - 1)])
    sp_neg = np.array([np.sum((F["tau"][negk] >= x[i]) & (F["tau"][negk] < x[i + 1])) for i in range(len(x) - 1)])
    rd = (sp_pos * g_delta - sp_neg * gdn) / bw / N
    def stats(a, b):
        ok = np.isfinite(a) & np.isfinite(b)
        r = float(np.corrcoef(a[ok], b[ok])[0, 1])
        okl = (a > 0) & (b > 0)
        lr = float(np.sqrt(np.mean((np.log(a[okl]) - np.log(b[okl])) ** 2))) if okl.sum() > 3 else None
        return {"pearson": r, "log_rmse": lr, "n_pos_pairs": int(okl.sum()), "sum_ratio": float(b.sum() / a.sum())}
    # 토큰 분할: 짝수 행에서 스펙트럼을 만들어 홀수 행의 경험 도함수를 재구성
    ev = np.arange(N) % 2 == 0; od = ~ev
    Yo = Y[od]; mo = Yo.mean(0); rxo, rro = rate_emp(x, mo)
    pe = posk & ev; ne = negk & ev
    rc_split = np.array([pulse(a - F["tau"][pe], g_lam, g_delta).sum() - pulse(a - F["tau"][ne], g_lam, gdn).sum() for a in rx]) / ev.sum()
    # 같은 절반(짝수) 자기 경험 도함수와의 비교
    Ye = Y[ev]; me = Ye.mean(0); _, rre = rate_emp(x, me)
    # 경험 도함수의 홀수-짝수 일치(잡음 천장)

    # ---- 블록(6개 체크포인트씩) 단위 손실 감소: 체크포인트 잡음 완화 ----
    kb = 6
    bi = list(range(0, len(x) - kb, kb)); bj = [i + kb for i in bi]
    xa, xb = x[bi], x[bj]
    emp_drop = np.array([m[i] - m[j] for i, j in zip(bi, bj)])
    def block_sig(tau_, lam_, dl_, end_):
        return np.array([(dl_ * (sigm(lam_ * (b - tau_)) - sigm(lam_ * (a - tau_)))).sum() for a, b in zip(xa, xb)]) / N
    blk_token = block_sig(F["tau"][keep], F["lam"][keep], F["delta"][keep], None)
    blk_shared = np.array([(g_delta * (sigm(g_lam * (b - F["tau"][posk])) - sigm(g_lam * (a - F["tau"][posk])))).sum()
                           - (gdn * (sigm(g_lam * (b - F["tau"][negk])) - sigm(g_lam * (a - F["tau"][negk])))).sum() for a, b in zip(xa, xb)]) / N
    blk_delta = np.array([(g_delta * ((F["tau"][posk] > a) & (F["tau"][posk] <= b)).sum() - gdn * ((F["tau"][negk] > a) & (F["tau"][negk] <= b)).sum())
                          for a, b in zip(xa, xb)]) / N
    def bstats(a_, b_):
        ok_ = (a_ > 0) & (b_ > 0)
        return {"pearson": float(np.corrcoef(a_, b_)[0, 1]), "nmae_over_mean_empirical": float(np.mean(np.abs(a_ - b_)) / np.mean(np.abs(a_))),
                "log_rmse": float(np.sqrt(np.mean((np.log(a_[ok_]) - np.log(b_[ok_])) ** 2))) if ok_.sum() > 2 else None,
                "total_ratio_recon_over_empirical": float(b_.sum() / a_.sum()), "n_blocks": int(len(a_))}
    # 토큰 분할: 짝수 행 스펙트럼 -> 홀수 행 경험 블록
    mo_ = Yo.mean(0); emp_odd = np.array([mo_[i] - mo_[j] for i, j in zip(bi, bj)])
    blk_shared_ev = np.array([(g_delta * (sigm(g_lam * (b - F["tau"][pe])) - sigm(g_lam * (a - F["tau"][pe])))).sum()
                              - (gdn * (sigm(g_lam * (b - F["tau"][ne])) - sigm(g_lam * (a - F["tau"][ne])))).sum() for a, b in zip(xa, xb)]) / ev.sum()
    me_ = Ye.mean(0); emp_even = np.array([me_[i] - me_[j] for i, j in zip(bi, bj)])
    blocks = {"block_checkpoints": kb, "n_blocks": len(bi), "empirical_drop_by_block": [float(v) for v in emp_drop],
              "token_sigmoid_kept_only_vs_empirical": bstats(emp_drop, blk_token),
              "shared_pulse_spectrum_vs_empirical": bstats(emp_drop, blk_shared),
              "delta_pulse_spectrum_vs_empirical": bstats(emp_drop, blk_delta),
              "shared_pulse_vs_token_sigmoid": bstats(blk_token, blk_shared),
              "split_even_spectrum_vs_odd_empirical": bstats(emp_odd, blk_shared_ev),
              "noise_ceiling_even_vs_odd_empirical": bstats(emp_odd, emp_even)}
    D[name] = {"blocks": blocks, "shared_pulse": {"lam_median": g_lam, "delta_mean": g_delta, "width_10_90": 4.394 / g_lam},
               "sigmoid_implied_vs_empirical": stats(rr, rs),
               "spectrum_recon_vs_sigmoid_implied": stats(rs, rc),
               "spectrum_recon_vs_empirical": stats(rr, rc),
               "delta_pulse_recon_vs_empirical": stats(rr, rd),
               "split_half_spectrum_even_vs_empirical_odd": stats(rro, rc_split),
               "noise_ceiling_even_vs_odd_empirical": stats(rro, rre),
               "n_rate_points": int(len(rr)), "frac_rate_points_negative": float(np.mean(rr <= 0)),
               "rate_range": [float(rr[rr > 0].min()) if (rr > 0).any() else None, float(rr.max())]}
R["D_reconstruction"] = D

# ---------------- E. 해석적 지수 대응과 스펙트럼 모형 식별 ----------------
E = {}
lg = np.linspace(np.log(1e-3), np.log(1e5), 4000); a = np.exp(lg)  # 공유 sech^2 펄스 폭 w=1(축 단위 1)로 둔 격자
def conv_rate(a_eval, p_func, tau_grid, lam):
    # L'(a) = ∫ p(τ) g(a-τ) dτ, g의 적분은 1(평균 Δ를 1로 정규화)
    dt = np.gradient(tau_grid)
    P = p_func(tau_grid)
    out = np.array([np.sum(P * pulse(aa - tau_grid, lam, 1.0) * dt) for aa in a_eval])
    return out
tg = np.linspace(1.0, 4e3, 400000)
rows = []
for beta in (1.2, 1.5, 2.0, 3.0):
    # p(τ) = (β-1) τ^-β, τ≥1 (총질량 1)
    pf = lambda t, b=beta: (b - 1) * t ** (-b)
    ae = np.array([30.0, 100.0, 300.0, 1000.0])
    for lam in (1.0, 0.1):  # 폭 4.4, 44
        r = conv_rate(ae, pf, tg, lam)
        sl = np.diff(np.log(r)) / np.diff(np.log(ae))
        rows.append({"beta": beta, "lam": lam, "local_slopes_rate": [float(s) for s in sl], "expected_rate_slope": -beta,
                     "expected_L_minus_E_slope": -(beta - 1)})
E["power_spectrum_to_rate_slopes"] = rows
tg2 = np.linspace(100.0, 3e6, 600000)
rows2 = []
ae = np.exp(np.linspace(np.log(15000.0), np.log(71000.0), 12))
for beta in (1.5, 2.0, 3.0):
    pf = lambda t, b=beta: (b - 1) * 100.0 ** (b - 1) * t ** (-b)
    for wdt in (7300.0, 14000.0, 20700.0):
        lam = 4.394 / wdt
        r_ = conv_rate(ae, pf, tg2, lam)
        sl = float(np.polyfit(np.log(ae), np.log(r_), 1)[0])
        rows2.append({"beta": beta, "width_10_90": wdt, "fitted_slope_15k_71k": sl, "expected": -beta})
E["window_slopes_with_realistic_width"] = rows2
# L-E = ∫_a^∞ rate: 거듭제곱이면 기울기 -(β-1)
rowsL = []
for beta in (1.2, 1.5, 2.0, 3.0):
    ae = np.array([30.0, 100.0, 300.0, 1000.0])
    # τ<1에서 질량 0, 닫힌 형식: tau>a 질량 = a^-(β-1) (펄스 폭 << a)
    vals = ae ** (-(beta - 1))
    rowsL.append({"beta": beta, "L_minus_E": [float(v) for v in vals], "slope": float(np.polyfit(np.log(ae), np.log(vals), 1)[0])})
E["tail_mass_slopes"] = rowsL
# 창(window) 15k-71k의 0.68 디케이드에서 거듭제곱 스펙트럼 대 지수·로그정규 스펙트럼 구분 가능성
lo, hi = 15000.0, 71000.0
ts = np.linspace(lo, hi, 2000)
res = []
for beta in (1.0, 1.5, 2.0, 3.0):
    p_pl = ts ** (-beta); p_pl /= np.trapz(p_pl, ts)
    # 같은 양끝 비율을 갖는 지수 스펙트럼
    ratio = (hi / lo) ** (-beta)
    s = (hi - lo) / (-np.log(ratio)) if ratio < 1 else np.inf
    p_ex = np.exp(-(ts - lo) / s); p_ex /= np.trapz(p_ex, ts)
    dev = np.abs(np.log(p_ex / p_pl))
    res.append({"beta": beta, "exp_scale": float(s), "max_log_dev_interior": float(dev.max()), "max_rel_dev_pct": float(100 * (np.exp(dev.max()) - 1)),
                "at_tau": float(ts[dev.argmax()])})
E["window_power_vs_exponential"] = res
# 위 편차를 5,000개 토큰의 40칸 히스토그램이 구분하는지: 칸당 기대 개수와 푸아송 상대 오차
E["poisson_rel_error_per_bin"] = {"n_tokens_5000_bins40_mean_count": 125.0, "rel_error_mean_bin_pct": float(100 / np.sqrt(125.0)),
                                   "rel_error_late_bin_pct_if_count_40": float(100 / np.sqrt(40.0)),
                                   "n_tokens_600k_bins40_mean_count": 15000.0, "rel_error_mean_bin_pct_600k": float(100 / np.sqrt(15000.0))}
R["E_analytic"] = E

# ---------------- F. 결정적 반례: 단계 없는 부드러운 토큰의 시그모이드 적합 ----------------
import sys, torch
sys.path.insert(0, HERE)
from tokfit import fit_sigmoids
torch.set_num_threads(1)
x = np.array(axdf.loc["step_axis_1m", "axis_values"], dtype=float)
s_grid = np.exp(np.linspace(np.log(5e3), np.log(2e5), 60))  # 시간상수 60개, 로그 균등
curves_exp = 1.0 * np.exp(-x[None, :] / s_grid[:, None]) + 1.5
curves_hyp = 1.0 / (1 + x[None, :] / s_grid[:, None]) + 1.5
Fs = {}
for nm, Yc in (("exponential_decay", curves_exp), ("hyperbolic_decay", curves_hyp)):
    f = fit_sigmoids(x, Yc, epochs=8000, lr=0.02, tau_lo=0.0, tau_hi=1.0)
    keepf = np.abs(f["delta"]) > 0.0
    Fs[nm] = {"r2_quantiles": [float(v) for v in np.quantile(f["r2"], [0, 0.1, 0.5, 0.9, 1])],
              "frac_r2_gt_0.9": float(np.mean(f["r2"] > 0.9)), "frac_r2_gt_0.8": float(np.mean(f["r2"] > 0.8)),
              "frac_r2_gt_0.5": float(np.mean(f["r2"] > 0.5)),
              "median_width_over_span": float(np.median(4.394 / f["lam"]) / (x[-1] - x[0])),
              "tau_range_fit": [float(f["tau"].min()), float(f["tau"].max())]}
    # 부드러운 세계에서의 공유 펄스 재구성 정확도(질량 가중 s^-1 -> 총 곡선), 정확한 도함수 대비
    w = s_grid ** (-0.0)  # 균등 가중
    exact_rate = (w[:, None] * np.exp(-x[None, :] / s_grid[:, None]) / s_grid[:, None]).sum(0) if nm == "exponential_decay" else \
                 (w[:, None] * (1 / s_grid[:, None]) / (1 + x[None, :] / s_grid[:, None]) ** 2).sum(0)
    sig_rate = np.array([pulse(a - f["tau"], f["lam"], f["delta"]).sum() for a in x])
    gl = float(np.median(f["lam"])); gd = float(np.mean(f["delta"]))
    sh_rate = np.array([pulse(a - f["tau"], gl, gd).sum() for a in x])
    Fs[nm]["rate_corr_sigmoid_sum_vs_exact"] = float(np.corrcoef(sig_rate, exact_rate)[0, 1])
    Fs[nm]["rate_corr_shared_pulse_vs_exact"] = float(np.corrcoef(sh_rate, exact_rate)[0, 1])
    okp = (sh_rate > 0) & (exact_rate > 0)
    Fs[nm]["log_rmse_shared_pulse_vs_exact"] = float(np.sqrt(np.mean((np.log(sh_rate[okp] / sh_rate[okp].mean()) - np.log(exact_rate[okp] / exact_rate[okp].mean())) ** 2)))
R["F_smooth_token_counter"] = Fs

# ---------------- G. 합성 Mano ----------------
try:
    name = "synthetic_mano_uniform_validation_10k"
    x = np.array(axdf.loc[name, "axis_values"], dtype=float)
    dfm = pd.read_parquet(f"{ROOT}/data/previews/{name}.parquet")
    Y = np.stack(dfm["loss"].values).astype(float); Ld = dfm["difficulty"].values
    F = dict(np.load(f"{ROOT}/.scratch/fit_{name}_{EP}.npz"))
    m = Y.mean(0)
    c = np.polyfit(x, m, 1); r2_lin = 1 - np.sum((np.polyval(c, x) - m) ** 2) / np.sum((m - m.mean()) ** 2)
    p, sse = fit_pl(x, m)
    r2_pl = 1 - sse / np.sum((m - m.mean()) ** 2)
    keep = ~((np.abs(F["delta"]) < 0.3) & (F["r2"] < 0.5))
    by = {}
    for L_ in sorted(set(Ld)):
        mk = (Ld == L_) & keep & (F["delta"] > 0)
        by[int(L_)] = {"n": int(mk.sum()), "tau_median": float(np.median(F["tau"][mk])) if mk.any() else None,
                       "n_total": int((Ld == L_).sum()), "r2_median_all": float(np.median(F["r2"][Ld == L_])),
                       "width_median": float(np.median(4.394 / F["lam"][mk])) if mk.any() else None}
    G = {"n_points": len(x), "x_range": [float(x[0]), float(x[-1])], "mean_loss_first_last": [float(m[0]), float(m[-1])],
         "r2_mean_curve_linear_in_step": float(r2_lin), "r2_mean_curve_powerlaw3": float(r2_pl), "powerlaw_alpha": float(p[1]), "powerlaw_E": float(p[2]),
         "kept_fraction": float(keep.mean()), "r2_quantiles_all": [float(v) for v in np.quantile(F["r2"], [0.1, 0.25, 0.5, 0.75, 0.9])], "by_difficulty": by}
    # 난이도별 평균 곡선 대 토큰 시그모이드
    G["token_r2_quantiles_L1_L10_median"] = {int(L_): float(np.median(F["r2"][Ld == L_])) for L_ in (1, 5, 10)}
    # 계단 스펙트럼 -> 합. 난이도 균등 분포일 때 tau 분포는 10개 봉우리
    ok = keep & (F["delta"] > 0)
    h, e = np.histogram(F["tau"][ok], bins=40, range=(x[0], x[-1]))
    G["spectrum_nonzero_bins"] = int((h > 0).sum()); G["spectrum_max_bin_frac"] = float(h.max() / h.sum())
    R["G_synthetic_mano"] = G
except FileNotFoundError:
    R["G_synthetic_mano"] = None

json.dump(R, open(f"{HERE}/stepwise_checks_results.json", "w"), indent=1, ensure_ascii=False)
print("ok")
