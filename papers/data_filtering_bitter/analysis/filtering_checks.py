"""A Bitter Lesson for Data Filtering (arXiv:2605.19407) 검증 계산.
사용: python3 analysis/filtering_checks.py [fig6|fig5|tables|downstream|repeat|theory|all]
입력: analysis/fig56_reads.json (read_fig56.py가 PDF 벡터에서 읽은 값), 본문 그림 1·3·8의 범례 글자(아래에 옮겨 적음)
출력: analysis/filtering_checks_results.json
numpy와 scipy(t 분위수)만 쓰고, 학습·추론은 하지 않는다.
"""
import json, math, os, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
READS = json.load(open(os.path.join(HERE, "fig56_reads.json")))
OUT = {}
log10 = math.log10


# ------------------------------------------------------------------ 그림 6 적합과 외삽
def ols_extrap(x, y, x0):
    """로그-로그 최소제곱과 x0에서의 예측값, 95% 예측 구간(t 분포, 자유도 n-2)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    sse = float(res @ res)
    r2 = 1 - sse / float(((y - y.mean()) ** 2).sum())
    s2 = sse / (n - 2)
    sxx = float(((x - x.mean()) ** 2).sum())
    pred = a + b * x0
    se_pred = math.sqrt(s2 * (1 + 1 / n + (x0 - x.mean()) ** 2 / sxx))
    se_mean = math.sqrt(s2 * (1 / n + (x0 - x.mean()) ** 2 / sxx))
    tq = stats.t.ppf(0.975, n - 2)
    return dict(slope=b, intercept=a, r2=r2, resid_sd=math.sqrt(s2), pred_log=pred,
                pi_lo=pred - tq * se_pred, pi_hi=pred + tq * se_pred,
                ci_lo=pred - tq * se_mean, ci_hi=pred + tq * se_mean, t=tq, n=n)


def fig6():
    res = {}
    f6 = READS["fig6"]
    x0 = log10(2.4e14)
    series = {"blue_4epoch": f6["blue_4epoch"], "orange_600tok_per_param": f6["orange_600tok_per_param"]}
    stars = {"blue_4epoch": 3.6e30, "orange_600tok_per_param": 9.0e29}
    for name, pts in series.items():
        lx = [log10(p["pool"]) for p in pts]
        ly = [log10(p["compute"]) for p in pts]
        full = ols_extrap(lx, ly, x0)
        r = dict(points=[(p["pool"], p["compute"]) for p in pts], paper_star=stars[name])
        r["fit4"] = full
        r["fit4_pred"] = 10 ** full["pred_log"]
        r["fit4_pi"] = (10 ** full["pi_lo"], 10 ** full["pi_hi"])
        r["fit4_ci"] = (10 ** full["ci_lo"], 10 ** full["ci_hi"])
        r["pred_vs_paper_log10"] = full["pred_log"] - log10(stars[name])
        # 7B 점(맨 위)을 빼고 3점으로 맞춘 뒤 넷째 점 예측, 그리고 240T 외삽
        f3 = ols_extrap(lx[:3], ly[:3], x0)
        r["fit3_pred_240T"] = 10 ** f3["pred_log"]
        r["fit3_pi_240T"] = (10 ** f3["pi_lo"], 10 ** f3["pi_hi"])
        r["fit3_slope"] = f3["slope"]
        f3_at4 = ols_extrap(lx[:3], ly[:3], lx[3])
        r["fit3_predicts_4th"] = dict(pred=10 ** f3_at4["pred_log"], actual=pts[3]["compute"],
                                      log10_err=f3_at4["pred_log"] - ly[3], pi=(10 ** f3_at4["pi_lo"], 10 ** f3_at4["pi_hi"]))
        # 앞 두 점만(80M, 330M)으로 3·4번째를 예측하는 거리 시험
        f2x, f2y = lx[:2], ly[:2]
        sl = (f2y[1] - f2y[0]) / (f2x[1] - f2x[0])
        r["fit2_pred_3rd_4th_log10_err"] = [f2y[0] + sl * (lx[2] - f2x[0]) - ly[2], f2y[0] + sl * (lx[3] - f2x[0]) - ly[3]]
        # 구간별 기울기(볼록성)와 2차 곡선 외삽
        r["segment_slopes"] = [(ly[i + 1] - ly[i]) / (lx[i + 1] - lx[i]) for i in range(len(lx) - 1)]
        c2 = np.polyfit(lx, ly, 2)
        r["quad_coeffs"] = c2.tolist()
        r["quad_pred_240T"] = 10 ** float(np.polyval(c2, x0))
        # 외삽 거리(자릿수)
        r["extrap_decades_pool"] = x0 - max(lx)
        r["extrap_decades_compute"] = log10(stars[name]) - max(ly)
        r["x_range_decades_pool"] = max(lx) - min(lx)
        res[name] = r
    # 4에폭 선에서 C = 6 M N*, N* = 4m  =>  M = C/(24 m).  600 tok/param 선에서 C = 3600 M^2
    b = f6["blue_4epoch"]
    o = f6["orange_600tok_per_param"]
    res["implied_M_blue"] = [p["compute"] / (24 * p["pool"]) for p in b]
    res["implied_M_orange"] = [math.sqrt(p["compute"] / 3600) for p in o]
    res["nominal_M"] = [80e6, 330e6, 1e9, 7e9]
    res["blue_tokens_per_param"] = [4 * p["pool"] / (p["compute"] / (24 * p["pool"])) for p in b]
    m240 = 2.4e14
    res["at_240T"] = dict(
        blue_M=3.6e30 / (24 * m240), blue_tokens_per_param=4 * m240 / (3.6e30 / (24 * m240)),
        orange_M=math.sqrt(9.0e29 / 3600), orange_tokens=600 * math.sqrt(9.0e29 / 3600),
        orange_epochs=600 * math.sqrt(9.0e29 / 3600) / m240,
        chinchilla20_M_at_1e30=math.sqrt(1e30 / 120), chinchilla20_tokens_at_1e30=20 * math.sqrt(1e30 / 120),
        ratio_to_frontier_5e26=1e30 / 5e26, ratio_to_2030_forecast_1e29=1e30 / 1e29)
    # 두 선이 같은 N*(M, m) 곡면의 두 단면이라는 점: 240T에서 두 예측의 비
    res["blue_over_orange_at_240T"] = 3.6e30 / 9.0e29
    OUT["fig6"] = res
    return res


# ------------------------------------------------------------------ 그림 5 읽은 값
def fig5():
    f5 = READS["fig5_bottom"]
    labels = {"80M": [3.9, 9.6, 121.6], "330M": [1.0, 1.4, 2.1, 4.2, 75.4], "1B": [0.9, 0.8, 1.2, 1.6, 7.2], "7B": [0.9, 0.8, 1.7, 31.9]}
    res = {}
    for p, v in f5.items():
        rows = []
        for t, lab in zip(v, labels[p]):
            rows.append(dict(kind=t["kind"], pool=t["pool"], N_star=t["N_star"], epochs_read=t["epochs"], epochs_label=lab,
                             rel_err=t["epochs"] / lab - 1))
        res[p] = rows
    # 1B 모델에서 N*/m (에폭)이 풀 크기에 따라 커진다 -> 로그-로그 기울기
    e = [(t["pool"], t["epochs"]) for t in f5["1B"]]
    lx = [log10(a) for a, _ in e]; ly = [log10(b) for _, b in e]
    res["1B_epochs_slope_vs_pool"] = np.polyfit(lx, ly, 1)[0]
    res["1B_epochs_slope_last3"] = np.polyfit(lx[-3:], ly[-3:], 1)[0]
    # 3점 이상 지나는 2차 다항식은 자유도 0이다: 7B 패널의 점은 실측 2 + 투영 1 + 목표 1
    res["panel_point_counts"] = {p: dict(empirical=sum(t["kind"] == "empirical" for t in v), projected=sum(t["kind"] in ("projected", "star") for t in v)) for p, v in f5.items()}
    # 그림 5 위쪽 10B 패널 읽기(점별 y를 평균 NLL로 환산): 교차 구간 민감도
    pool_y = [132.1, 139.33, 145.65, 150.64, 153.86, 156.04]
    rw_y = [150.4, 154.2, 155.87, 155.43]
    nll = lambda y: 2.75 + (158.1 - y) / 46.1
    pool = [nll(y) for y in pool_y]; rw = [nll(y) for y in rw_y]
    res["top10B_pool_nll"] = pool; res["top10B_rw_nll"] = rw
    best_rw = min(rw)
    res["top10B_margin_last_pool_vs_best_rw"] = best_rw - pool[-1]
    res["top10B_slope_per_doubling_last"] = pool[-2] - pool[-1]
    # 선형 보간으로 교차 토큰(점 간격이 2배이고 마지막 점이 약 1.04e11 토큰)
    last_tok = 1.04e11
    fr = (pool[-2] - best_rw) / (pool[-2] - pool[-1])
    res["top10B_cross_tokens_interp"] = (last_tok / 2) * 2 ** fr
    res["top10B_cross_epochs_interp"] = res["top10B_cross_tokens_interp"] / 1e10
    # 0.01 NLL이 교차 토큰을 얼마나 움직이나
    d = 0.01 / (pool[-2] - pool[-1])
    res["top10B_cross_shift_factor_per_0.01nll"] = 2 ** d
    OUT["fig5"] = res
    return res


# ------------------------------------------------------------------ 그림 1, 3 표
FIG1 = {  # 그림 1 범례: 평균 NLL(C4, Cosmopedia, FineWeb-Edu)의 모델별 최저값
    "15M": dict(EN=4.15, RW=4.23, SW=4.27, RP=4.40, CC=4.44, DB=5.22),
    "80M": dict(EN=3.68, SW=3.68, CC=3.75, RP=3.82, RW=3.88, DB=5.06),
    "330M": dict(CC=3.45, SW=3.47, EN=3.56, RP=3.61, RW=3.92, DB=5.20),
    "1B": dict(CC=3.37, SW=3.46, RP=3.58, EN=3.59, RW=3.93, DB=5.29),
}
FIG3_POOL = {"15M": 4.38, "80M": 3.74, "330M": 3.47, "1B": 3.40}  # 그림 3 위·아래 줄의 Pool (CC) 값
FIG3_RANDOM = {"15M": {"20": 4.41, "50": 4.44, "100": 4.45, "200": 4.50},
               "80M": {"20": 3.76, "100": 3.77, "50": 3.78, "200": 3.78},
               "330M": {"20": 3.47, "100": 3.49, "50": 3.49, "200": 3.49},
               "1B": {"20": 3.38, "50": 3.40, "200": 3.41, "100": 3.43}}
FIG3_SHUF = {"15M": {"100": 4.49, "200": 4.57, "400": 4.70, "800": 4.87},
             "80M": {"100": 3.77, "200": 3.81, "400": 3.89, "800": 4.02},
             "330M": {"200": 3.44, "400": 3.45, "100": 3.45, "800": 3.49},
             "1B": {"400": 3.36, "100": 3.37, "200": 3.39, "800": 3.43}}


def tables():
    res = {}
    gaps = {}
    for m, d in FIG1.items():
        best_f = min((v, k) for k, v in d.items() if k != "CC")
        gaps[m] = dict(pool=d["CC"], best_filter=best_f[1], best_filter_nll=best_f[0], pool_minus_best_filter=d["CC"] - best_f[0],
                       pool_rank=1 + sum(v < d["CC"] for v in d.values()))
    res["fig1_gaps"] = gaps
    same = {m: dict(fig1=FIG1[m]["CC"], fig3=FIG3_POOL[m], diff=FIG3_POOL[m] - FIG1[m]["CC"]) for m in FIG1}
    res["same_pool_fig1_vs_fig3"] = same
    res["same_pool_abs_diff_range"] = (min(abs(v["diff"]) for v in same.values()), max(abs(v["diff"]) for v in same.values()))
    # 주입 데이터의 최대 이득(음수가 이득)과, 같은 풀 값을 그림 1로 잡았을 때의 이득
    inj = {}
    for m in FIG1:
        best_r = min(FIG3_RANDOM[m].items(), key=lambda kv: kv[1])
        best_s = min(FIG3_SHUF[m].items(), key=lambda kv: kv[1])
        inj[m] = dict(random_best=(best_r[0], best_r[1], best_r[1] - FIG3_POOL[m], best_r[1] - FIG1[m]["CC"]),
                      shuffled_best=(best_s[0], best_s[1], best_s[1] - FIG3_POOL[m], best_s[1] - FIG1[m]["CC"]))
    res["injection_best_vs_pool"] = inj
    res["max_gain_over_fig3_pool"] = max(-min(v["random_best"][2], v["shuffled_best"][2]) for v in inj.values())
    OUT["tables"] = res
    return res


# ------------------------------------------------------------------ 부록 B 하류 평가
DOWN = {  # 그림 8: 모델별 최종 정확도
    "330M": {"SIQA": dict(EN=.384, CC=.379, SW=.378, RP=.378, RW=.376, DB=.348),
             "ARC-E": dict(CC=.397, SW=.389, EN=.388, RP=.388, RW=.354, DB=.311),
             "PIQA": dict(SW=.634, CC=.629, EN=.627, RP=.617, RW=.616, DB=.561)},
    "1B": {"SIQA": dict(CC=.389, EN=.379, SW=.374, RP=.373, RW=.370, DB=.354),
           "ARC-E": dict(CC=.409, SW=.399, EN=.395, RP=.387, RW=.344, DB=.309),
           "PIQA": dict(EN=.635, CC=.634, SW=.626, RP=.622, RW=.608, DB=.564)},
}
# 문항 수는 논문에 없다: lm-evaluation-harness 기본 분할을 가정(ARC-Easy test 2376, PIQA validation 1838, SocialIQA validation 1954)
NQ = {"SIQA": 1954, "ARC-E": 2376, "PIQA": 1838}
CHANCE = {"SIQA": 1 / 3, "ARC-E": 0.25, "PIQA": 0.5}


def downstream():
    res = {}
    for model, tasks in DOWN.items():
        for task, d in tasks.items():
            n = NQ[task]
            se = lambda p: math.sqrt(p * (1 - p) / n)
            row = {"n": n, "chance": CHANCE[task], "se_cc": se(d["CC"]), "cc": d["CC"]}
            zs = {}
            for k, v in d.items():
                if k == "CC":
                    continue
                diff = d["CC"] - v
                z = diff / math.sqrt(se(d["CC"]) ** 2 + se(v) ** 2)   # 짝 자료가 아닌 독립 가정(짝이면 SE가 더 작아 z가 더 큼)
                zs[k] = dict(diff=diff, z=z)
            row["cc_minus"] = zs
            row["cc_above_chance_z"] = (d["CC"] - CHANCE[task]) / se(d["CC"])
            res[f"{model}/{task}"] = row
    # 상위 3개(CC, SW, EN) 사이 최대 차이의 SE 배수
    close = {}
    for key, row in res.items():
        model, task = key.split("/")
        d = DOWN[model][task]
        top = [d[k] for k in ("CC", "SW", "EN")]
        n = NQ[task]
        sd = math.sqrt(2 * np.mean(top) * (1 - np.mean(top)) / n)
        close[key] = dict(max_gap=max(top) - min(top), se_diff=sd, gap_over_se=(max(top) - min(top)) / sd)
    res["top3_gap"] = close
    OUT["downstream"] = res
    return res


# ------------------------------------------------------------------ 반복 가치 식(Muennighoff 외 식 5)과의 대조
RSTAR = 15.39  # data_constrained/ 분석의 논문 적합값. 구간은 6.0 이상으로만 식별된다(03 §2.3)


def g(E, rstar=RSTAR):
    """E 에폭 학습에서 유효 고유 데이터 배율 D'/U = 1 + R* (1 - exp(-(E-1)/R*))."""
    return 1 + rstar * (1 - math.exp(-(E - 1) / rstar)) if E >= 1 else E


def repeat():
    res = {}
    # 1) 교차점 에폭에서 풀의 반복 가치
    pts = {"1B@0.67B": 0.93, "1B@2.2B": 1.62, "1B@10B": 7.22, "330M@2.3B": 4.18, "80M@0.67B": 3.94, "80M@1.5B": 121.7,
           "330M@10B(투영)": 75.2, "7B@100B(목표)": 31.9, "4에폭 선": 4.0, "240T에서 600tok/param 선": 12.5}
    res["value_fraction_pool"] = {k: dict(epochs=E, d_eff_over_raw=g(E) / E if E >= 1 else 1.0) for k, E in pts.items()}
    res["value_fraction_pool_rstar6"] = {k: g(E, 6.0) / E if E >= 1 else 1.0 for k, E in pts.items()}
    # 2) 정제된 부분집합의 에폭: 같은 총 토큰 N에서 비율 f인 부분집합은 1/f배 에폭
    for f, name in [(0.13, "RW"), (0.021, "DB")]:
        res[f"subset_{name}"] = {k: dict(pool_epochs=E, subset_epochs=E / f, subset_value_fraction=g(E / f) / (E / f) if E / f >= 1 else 1.0)
                                 for k, E in pts.items() if k in ("1B@0.67B", "1B@10B", "330M@2.3B")}
    # 3) 품질 가중 q가 상수이면 교차 에폭은 풀 크기와 무관하다(식의 척도 불변성): 수치 확인
    def cross_epoch(q, f, lo=1.0, hi=200.0):
        # 풀 N=E*m 토큰의 유효량 m g(E)와 부분집합 q*f*m*g(E/f)... 같은 총 토큰 N에서 같아지는 E
        h = lambda E: g(E) - q * f * g(E / f)
        a, b = lo, hi
        if h(a) * h(b) > 0:
            return None
        for _ in range(100):
            c = (a + b) / 2
            if h(a) * h(c) <= 0:
                b = c
            else:
                a = c
        return (a + b) / 2
    res["const_q_cross_epoch_RW"] = {str(q): cross_epoch(q, 0.13) for q in (1.1, 1.2, 1.3, 1.5, 2.0)}
    # 4) 교차 에폭에서 읽힌 q: 관측된 E*에서 풀 유효량이 부분집합 유효량과 같다고 두면 q = g(E*)/(f g(E*/f))
    res["implied_q_RW"] = {k: g(E) / (0.13 * g(E / 0.13)) for k, E in pts.items() if k.startswith(("1B", "330M@2", "80M@0"))}
    OUT["repeat"] = res
    return res


# ------------------------------------------------------------------ 정리 7.1과 사실 C.2 수치 검산
def theory():
    rng = np.random.default_rng(0)
    res = {}
    # 정리 7.1: k개 과제, 서로 직교하는 입력 부분공간, 순위 r 근사
    k, d, m = 4, 12, 9
    # 입력 공분산: 과제 i는 좌표 3i..3i+2만 쓴다(직교)
    Sig = []
    for i in range(k):
        A = np.zeros((d, d))
        B = rng.standard_normal((3, 3)); S = B @ B.T / 3 + 0.2 * np.eye(3)
        A[3 * i:3 * i + 3, 3 * i:3 * i + 3] = S
        Sig.append(A)
    p = np.array([0.4, 0.3, 0.2, 0.1])
    u = [rng.standard_normal(m) for _ in range(k)]
    v = []
    for i in range(k):
        w = np.zeros(d); w[3 * i:3 * i + 3] = rng.standard_normal(3); v.append(w)
    Mi = [np.outer(u[i], v[i]) for i in range(k)]
    Mstar = sum(Mi)
    Sigma = sum(p[i] * Sig[i] for i in range(k))
    # Sigma^{1/2}
    w_, V_ = np.linalg.eigh(Sigma)
    root = V_ @ np.diag(np.sqrt(np.clip(w_, 0, None))) @ V_.T
    sv = np.linalg.svd(Mstar @ root, compute_uv=False)
    rho = int((sv > 1e-9).sum())
    def loss(M):  # 잡음 제외 모집단 위험 sum_i p_i tr((M*_i - M) Sig_i (M*_i - M)^T)
        return sum(p[i] * np.trace((Mi[i] - M) @ Sig[i] @ (Mi[i] - M).T) for i in range(k))
    rows = []
    U_, S_, Vt_ = np.linalg.svd(Mstar @ root)
    for r in range(0, k + 1):
        Ar = (U_[:, :r] * S_[:r]) @ Vt_[:r]
        Mopt = Ar @ np.linalg.pinv(root)
        pred = float((sv[r:] ** 2).sum())
        # 무작위 순위 r 행렬 500개가 이보다 낮지 않다(하한 확인)
        best_rand = min(loss(rng.standard_normal((m, r)) @ rng.standard_normal((r, d)) * 0.5) for _ in range(500)) if r > 0 else loss(np.zeros((m, d)))
        rows.append(dict(r=r, closed_form_tail=pred, achieved=float(loss(Mopt)), best_of_500_random=float(best_rand)))
    res["prop71"] = dict(rho=rho, singular_values=sv[:rho].tolist(), rows=rows,
                         max_abs_err=max(abs(x["closed_form_tail"] - x["achieved"]) for x in rows))
    # 같은 모형에서 '좋은 과제만'(과제 0, 1) 평가: 혼합으로 학습 vs 좋은 과제만으로 학습
    good = [0, 1]
    def loss_good(M):
        q = np.array([p[i] for i in good]); q = q / q.sum()
        return sum(q[j] * np.trace((Mi[i] - M) @ Sig[i] @ (Mi[i] - M).T) for j, i in enumerate(good))
    ro = []
    # 좋은 과제만 학습: Sigma_g, M*_g
    Sg = sum(p[i] * Sig[i] for i in good) / sum(p[i] for i in good)
    Mg = sum(Mi[i] for i in good)
    wg, Vg = np.linalg.eigh(Sg); rootg = Vg @ np.diag(np.sqrt(np.clip(wg, 0, None))) @ Vg.T
    Ug, Sgv, Vgt = np.linalg.svd(Mg @ rootg)
    for r in range(1, k + 1):
        Mmix = (U_[:, :r] * S_[:r]) @ Vt_[:r] @ np.linalg.pinv(root)
        Mflt = (Ug[:, :r] * Sgv[:r]) @ Vgt[:r] @ np.linalg.pinv(rootg)
        ro.append(dict(r=r, mix_trained_loss_on_good=float(loss_good(Mmix)), filtered_trained_loss_on_good=float(loss_good(Mflt))))
    res["good_only_eval"] = ro
    res["good_only_filtered_never_worse"] = all(x["filtered_trained_loss_on_good"] <= x["mix_trained_loss_on_good"] + 1e-9 for x in ro)

    # 사실 C.2: KL 개선 = -log( P_D(y*|x) + (1-P_D(y*|x)) * E_{D|!=y*}[phi] / E_{D|y*}[phi] )
    errs = []
    for trial in range(200):
        n = 60; ny = 4
        y = rng.integers(0, ny, n); s = rng.random(n) + 0.05
        phi = (rng.random(n) < 0.5).astype(float)
        if phi[y == 0].sum() == 0 or phi.sum() == 0:
            continue
        PD = np.array([s[y == c].sum() for c in range(ny)]) / s.sum()
        Pf = np.array([(s * phi)[y == c].sum() for c in range(ny)]) / (s * phi).sum()
        # 기대값은 s 가중: E_D[phi] = sum s phi / sum s
        ED = (s * phi).sum() / s.sum()
        EDy = (s * phi)[y == 0].sum() / s[y == 0].sum()
        EDn = (s * phi)[y != 0].sum() / s[y != 0].sum() if (y != 0).any() else 0
        lhs = (-np.log(PD[0])) - (-np.log(Pf[0]))          # KL(Pt||P_D) - KL(Pt||P_phiD), Pt=one-hot
        rhs = -np.log(PD[0] + (1 - PD[0]) * EDn / EDy)
        errs.append(abs(lhs - rhs))
    res["factC2_max_abs_err"] = max(errs)
    res["factC2_trials"] = len(errs)
    OUT["theory"] = res
    return res


def supply():
    """데이터 공급 산술: 부분집합이 E 에폭까지만 쓰인다고 할 때 지원하는 최대 계산량(C = 6 M T, T = E U, M = T / (토큰/매개변수))."""
    res = {}
    for name, U in (("DCLM-Baseline(3.8T, DCLM 논문)", 3.8e12), ("DCLM-Baseline(풀의 2.1%, 5.0T)", 0.021 * 240e12), ("RefinedWeb(풀의 13%, 31.2T)", 0.13 * 240e12), ("풀 240T", 240e12)):
        row = {}
        for E in (4, 16):
            T = E * U
            for tpp in (20, 600):
                M = T / tpp
                row[f"E{E}_tpp{tpp}"] = dict(tokens=T, params=M, flops=6 * M * T)
        res[name] = row
    res["frontier_5e26_chinchilla_tokens"] = 20 * math.sqrt(5e26 / 120)
    OUT["supply"] = res
    return res


PARTS = dict(supply=supply, fig6=fig6, fig5=fig5, tables=tables, downstream=downstream, repeat=repeat, theory=theory)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in PARTS.items():
        if which in ("all", name):
            fn()
    path = os.path.join(HERE, "filtering_checks_results.json")
    prev = json.load(open(path)) if os.path.exists(path) else {}
    prev.update(OUT)
    json.dump(prev, open(path, "w"), indent=1, default=float)
    print(json.dumps(OUT, indent=1, default=float)[:20000])
