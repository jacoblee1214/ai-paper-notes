"""R2-R4 계산(2026-12-28). numpy, scipy만 쓰고 표본 추출은 없다. 모든 값은 닫힌 식 또는 정확한 재귀다.

part
  r2  그림 1, 2, 3, 8, 9에서 읽은 값(figs_decay_reads.json, read_figs_decay.py가 만듦)으로 감쇠 길이·종료 학습률별
      검증 손실 차이를 정리하고 03 3절의 학습률 몫·평균 위치와의 상관(Pearson, Spearman)을 계산
  r3  3.2절 곡률 모형을 헤시안 고유값 분포(멱법칙 rho(h) ~ h^-a, 균일)로 확장: 모드별 편향항의 닫힌 식과 구적(결정적 격자)
  r4  4절 장난감 모형에서 1-sqrt WSD와 EMA/SMA 평균(두 정의)을 정확한 재귀로 계산, M별 교차점과 상수
  all
실행: 저장소 루트에서 OMP_NUM_THREADS=1 python3 lr_decay_curriculum/analysis/lrdecay_r_checks.py <part>
결과: analysis/lrdecay_r_results.json
"""
import json, os, sys
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lrdecay_checks as lc  # noqa: E402  (lr_wsd, lr_cos, run_ascend, run_uniform, ascend_x1 재사용)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "lrdecay_r_results.json")


def save(part, obj):
    cur = json.load(open(RES)) if os.path.exists(RES) else {}
    cur[part] = obj
    json.dump(cur, open(RES, "w"), indent=1, ensure_ascii=False)


def mode_stats(eta, hs):
    """모드별: w_t = eta_t prod_{s>t}(1 - eta_s h). 데이터 목표에 실리는 총 가중 W = h sum w = 1 - P0, 평균 위치 m = sum w u / sum w."""
    T = len(eta)
    u = (np.arange(T) + 0.5) / T
    W = np.empty(len(hs)); m = np.empty(len(hs))
    for k, h in enumerate(hs):
        lg = np.log1p(-eta * h)
        tail = np.concatenate([np.cumsum(lg[::-1])[::-1][1:], [0.0]])
        w = eta * np.exp(tail)
        W[k] = h * w.sum(); m[k] = (w * u).sum() / w.sum()  # 목표에 실리는 총 가중 = h sum w = 1 - P0
    return W, m


def schedules(T, warm_frac):
    peak, warm = 3e-3, int(round(warm_frac * T))
    return {
        "constant": lc.lr_wsd(T, peak, peak, 0.0, warm),
        "WSD 6% -> 1e-5": lc.lr_wsd(T, peak, 1e-5, 0.06, warm),
        "WSD 18% -> 1e-5": lc.lr_wsd(T, peak, 1e-5, 0.18, warm),
        "WSD 37% -> 1e-5": lc.lr_wsd(T, peak, 1e-5, 0.37, warm),
        "cosine -> 1e-5": lc.lr_cos(T, peak, 1e-5, warm),
        "WSD 18% -> 1e-3": lc.lr_wsd(T, peak, 1e-3, 0.18, warm),
        "WSD 18% -> 2e-3": lc.lr_wsd(T, peak, 2e-3, 0.18, warm),
    }


# 그림 2(b)(d)와 1(a)(c)에서 읽은 최종 검증 손실 차이(Uniform - Ascend, 양수 = 오름차순이 더 낮은 손실)
def observed_gaps():
    r = json.load(open(os.path.join(HERE, "figs_decay_reads.json")))
    g = {
        "constant": r["2b_diff_by_decay_length"]["Zero"][-1][1],
        "WSD 6% -> 1e-5": r["2b_diff_by_decay_length"]["Short"][-1][1],
        "WSD 18% -> 1e-5": r["2b_diff_by_decay_length"]["Mid"][-1][1],
        "WSD 37% -> 1e-5": r["2b_diff_by_decay_length"]["Long"][-1][1],
        "WSD 18% -> 1e-3": r["2d_diff_by_end_lr"]["1e-3"][-1][1],
        "WSD 18% -> 2e-3": r["2d_diff_by_end_lr"]["2e-3"][-1][1],
        "cosine -> 1e-5": r["1c_cosine"]["Uniform"][-1][1] - r["1c_cosine"]["Ascend"][-1][1],
    }
    return {k: round(v, 4) for k, v in g.items()}, r


def corr(x, y):
    a = stats.pearsonr(x, y); b = stats.spearmanr(x, y)
    return dict(pearson=round(float(a[0]), 3), pearson_p=round(float(a[1]), 4),
                spearman=round(float(b[0]), 3), spearman_p=round(float(b[1]), 4), n=len(x))


def part_r2():
    gaps, r = observed_gaps()
    out = {"observed_final_gap_uniform_minus_ascend": gaps,
           "gap_source": "그림 2(b)(d) 곡선의 마지막 점(1.537e4 단계), 코사인은 그림 1(c) 확대창의 두 곡선 차"}
    # 그림 사이 교차 검증: 2(a)(c) 확대창의 손실 차이 대 2(b)(d)의 차이
    chk = {}
    for k, v in r["2a_decay_length_inset"].items():
        chk["2a_" + k] = round(v["Uniform"][-1][1] - v["Ascend"][-1][1], 4)
    for k, v in r["2c_end_lr_inset"].items():
        chk["2c_" + k] = round(v["Uniform"][-1][1] - v["Ascend"][-1][1], 4)
    out["inset_gap_crosscheck"] = chk
    out["fig1_vs_fig2"] = {"1a_gap": round(r["1a_constant"]["Uniform"][-1][1] - r["1a_constant"]["Ascend"][-1][1], 4),
                           "1b_gap": round(r["1b_wsd"]["Uniform"][-1][1] - r["1b_wsd"]["Ascend"][-1][1], 4),
                           "1c_gap": round(r["1c_cosine"]["Uniform"][-1][1] - r["1c_cosine"]["Ascend"][-1][1], 4),
                           "8a_gap_preselect_constant": round(r["8a_constant_preselect"]["Uniform"][-1][1] - r["8a_constant_preselect"]["Ascend"][-1][1], 4),
                           "8b_gap_preselect_wsd": round(r["8b_wsd_preselect"]["Uniform"][-1][1] - r["8b_wsd_preselect"]["Ascend"][-1][1], 4),
                           "3m_cosine_folding": {k: round(v[-1][1], 4) for k, v in r["3m_cosine"].items()},
                           "3r_constant_folding": {k: round(v[-1][1], 4) for k, v in r["3r_constant"].items()}}
    out["fig1_vs_fig2"]["interpretation_1b"] = "그림 1(b)의 WSD 차(-0.003)는 그림 2의 Long(37%) 차(-0.004)와 같다."
    # 학습률 곡선에서 읽은 일정
    out["lr_curves_read"] = {"1b": r["lr_curves"]["1b_wsd"], "2a": r["lr_curves"]["2a"], "2c": r["lr_curves"]["2c"],
                             "1c_cosine": r["lr_curves"]["1c_cosine_end"]}
    out["fig9"] = r["fig9"]
    # 상관: 읽은 T와 워밍업(5%)으로 일정을 만들고 지표를 계산
    res = {}
    for label, (T, wf) in {"read_T15375_warm5%": (15375, 0.05), "assumed_T14305_warm1%": (14305, 0.01)}.items():
        S = schedules(T, wf)
        names = list(gaps)
        y = [gaps[n] for n in names]
        mets = {n: lc.metrics(S[n]) for n in names}
        hs = np.array([0.1, 0.3, 1.0, 3.0])
        mp = {n: mode_stats(S[n], hs)[1] for n in names}
        block = {"share_last20": {n: round(mets[n]["share_last20"], 4) for n in names},
                 "mean_rank_weighted": {n: round(mets[n]["mean_rank_weighted"], 4) for n in names},
                 "corr_share_last20": corr([mets[n]["share_last20"] for n in names], y),
                 "corr_mean_rank_weighted": corr([mets[n]["mean_rank_weighted"] for n in names], y)}
        for j, h in enumerate(hs):
            block[f"corr_final_iterate_pos_h{h:g}"] = corr([mp[n][j] for n in names], y)
        # 코사인을 뺀 6개(감쇠 모양이 같은 WSD 계열 + 상수)
        nn = [n for n in names if not n.startswith("cosine")]
        block["corr_share_last20_wsd_family_only"] = corr([mets[n]["share_last20"] for n in nn], [gaps[n] for n in nn])
        res[label] = block
    out["correlation"] = res
    # 선형 적합: 이득 ~ a + b * (몫/0.2)
    S = schedules(15375, 0.05)
    x = np.array([lc.metrics(S[n])["share_last20"] / 0.2 for n in gaps]); y = np.array(list(gaps.values()))
    b, a = np.polyfit(x, y, 1)
    out["linear_fit_gap_vs_share_ratio"] = dict(intercept=round(float(a), 4), slope=round(float(b), 4),
        resid_sd=round(float(np.std(y - (a + b * x), ddof=2)), 4),
        note="x = 마지막 20% 데이터의 학습률 몫 / 0.2(균일 몫). 7개 구성, 두 점이 같은 그림에서 공유되어 독립이 아님")
    # 다운스트림(표 11, 1, 8과제 평균) 대비 검증 손실 순서
    out["val_gap_vs_downstream_3_schedules"] = {
        "constant": {"val_gap": gaps["constant"], "downstream_gain_table11": 1.57},
        "cosine -> 1e-5": {"val_gap": gaps["cosine -> 1e-5"], "downstream_gain_table11": 0.60},
        "WSD (그림 1(b) = 37% 감쇠로 읽힘)": {"val_gap": gaps["WSD 37% -> 1e-5"], "downstream_gain_table1": -0.22}}
    save("r2", out); return out


# ---------------------------------------------------------------- r3
def part_r3():
    T = 15375
    S = schedules(T, 0.05)
    hs = np.geomspace(1e-2, 1e2, 241)  # 곡률. eta*h <= 0.3
    stats_ = {n: mode_stats(e, hs) for n, e in S.items()}
    spectra = {"uniform_in_h (a=0)": 0.0, "power a=0.5": 0.5, "log-uniform (a=1)": 1.0, "power a=1.5": 1.5, "power a=2": 2.0}
    dl = np.log(hs[1] / hs[0])
    out = {"setup": dict(T=T, warmup="5%", h_range=[1e-2, 1e2], grid=len(hs), peak=3e-3,
                         model="모드별 최종 평균 오차 e(h) = L[P0 + W(1 - m)] (오름차순) 대 L[P0 + 0.5 W] (균일), P0 = 1 - W, "
                               "W = 1 - prod_s(1 - eta_s h), m = sum_t w_t u_t / sum_t w_t (w_t = eta_t prod_{s>t}(1 - eta_s h)). 손실 기여 0.5 h e^2, 밀도 rho(h) ~ h^-a. "
                               "분산(잡음) 항은 두 순서에서 같다고 보고 뺌. 이득 G는 균일 - 오름차순 손실(양수 = 오름차순이 유리)")}
    gaps = observed_gaps()[0]
    names = list(S)
    tab = {}
    for sp, a in spectra.items():
        om = hs ** (1 - a) * dl
        om = om / om.sum()
        row = {}
        for n in names:
            W, m = stats_[n]
            Eu = (1 - W) + 0.5 * W
            Ea = (1 - W) + W * (1 - m)
            G = float((om * 0.5 * hs * (Eu ** 2 - Ea ** 2)).sum())
            Wbar = float((om * W).sum())
            mbar = float((om * W * m).sum() / Wbar)
            row[n] = dict(G=round(G, 5), mean_position_W_weighted=round(mbar, 4), mean_W=round(Wbar, 4))
        # 순위 상관(이득 예측 대 그림에서 읽은 검증 손실 차)
        x = [row[n]["G"] for n in names]; y = [gaps[n] for n in names]
        row["corr_with_observed_val_gap"] = corr(x, y)
        row["G_ratio_to_constant"] = {n: round(row[n]["G"] / row["constant"]["G"], 3) for n in names}
        tab[sp] = row
    out["by_spectrum"] = tab
    # 지수 a 훑기(0-5): 이득 G가 읽은 검증 손실 차(0.087 ... -0.036)의 모양을 얼마나 따라가는가. 척도 c 하나(원점 통과)로 gap ~ c G
    y = np.array([gaps[n] for n in names])
    scan = {}
    for a in np.arange(0.0, 5.01, 0.5):
        om = hs ** (1 - a) * dl; om = om / om.sum()
        G = np.array([float((om * 0.5 * hs * ((1 - stats_[n][0]) + 0.5 * stats_[n][0]) ** 2
                             - om * 0.5 * hs * ((1 - stats_[n][0]) + stats_[n][0] * (1 - stats_[n][1])) ** 2).sum()) for n in names])
        c = float((G * y).sum() / (G * G).sum())
        scan[f"a={a:g}"] = dict(G_ratio_to_constant={n: round(float(g / G[0]), 3) for n, g in zip(names, G)},
                                scale_c=round(c, 3), rmse=round(float(np.sqrt(((y - c * G) ** 2).mean())), 4),
                                spearman=round(float(stats.spearmanr(G, y)[0]), 3))
    out["exponent_scan"] = scan
    out["observed_gap_ratio_to_constant"] = {n: round(float(g / y[0]), 3) for n, g in zip(names, y)}
    # h 구간별 기여(a = 2): 이득의 로그 구간 분포, 어느 곡률에서 일정 간 차이가 생기는가
    om = hs ** (1 - 2.0) * dl; om = om / om.sum()
    W, m = stats_["constant"]; Wc, mc = W, m
    contrib = {}
    for n in ("constant", "WSD 18% -> 1e-5", "cosine -> 1e-5"):
        W, m = stats_[n]
        g = om * 0.5 * hs * (((1 - W) + 0.5 * W) ** 2 - ((1 - W) + W * (1 - m)) ** 2)
        edges = [1e-2, 3e-2, 1e-1, 3e-1, 1e0, 1e1, 1e2]
        contrib[n] = {f"{edges[i]:g}-{edges[i+1]:g}": round(float(g[(hs >= edges[i]) & (hs < edges[i + 1])].sum()), 6) for i in range(len(edges) - 1)}
    out["gain_by_curvature_band_a2"] = contrib
    # 닫힌 식 점검: 상수 학습률에서 W = 1 - (1 - eta h)^T, m은 닫힌 식
    eta, hh = 3e-3, 1.0
    q = 1 - eta * hh
    t = np.arange(T) + 0.5
    # u = t/T, w_t = eta q^(T-1-t')  (t'=0..T-1)
    tp = np.arange(T)
    w = eta * q ** (T - 1 - tp)
    closed_W = 1 - q ** T  # = h sum w
    # sum w_t t' = eta * sum_{k=0}^{T-1} q^k (T-1-k), 닫힌 식: (T-1)(1-q^T)/(1-q) - [q - T q^T + (T-1) q^(T+1)]/(1-q)^2 에 eta 곱
    S1 = (1 - q ** T) / (1 - q)
    S2 = (q - T * q ** T + (T - 1) * q ** (T + 1)) / (1 - q) ** 2  # sum k q^k
    closed_pos = eta * ((T - 1) * S1 - S2) / closed_W
    num_pos = (w * (tp + 0.5) / T).sum() / w.sum()
    out["closed_form_check_constant_h1"] = dict(W_numeric=float(hh * w.sum()), W_closed=float(closed_W),
                                                mean_u_numeric=float(num_pos), mean_u_closed_approx=float((closed_pos + 0.5) / T))
    save("r3", out); return out


# ---------------------------------------------------------------- r4
def run_ascend_comb(eta, M, ck, cw, L=1.0):
    """최종 가중치 = sum_j cw[j] * w(ck[j]) (ck: 1-기반 단계, 마지막 단계 M). 정확한 재귀.
    x축(결정적)은 값 그대로, y축은 계수 벡터 a(t)로 분산을 계산한다. 반환: 손실, x성분, 분산."""
    x1 = lc.ascend_x1(M) * L
    sig2 = L * L / 3.0
    ckset = {int(c): float(w) for c, w in zip(ck, cw)}
    w1 = L
    a = np.zeros(M)
    acc_c = np.zeros(M)
    w1bar = 0.0
    for t in range(M):
        w1 = (1 - eta[t]) * w1 + eta[t] * x1[t]
        a[:t] *= (1 - eta[t])
        a[t] = eta[t]
        if (t + 1) in ckset:
            w1bar += ckset[t + 1] * w1
            acc_c[:t + 1] += ckset[t + 1] * a[:t + 1]
    V = float((acc_c ** 2).sum() * sig2)
    return 0.5 * (w1bar ** 2 + V), w1bar, V


def eta_wsd_1sqrt(M, T0, peak=0.5, end=0.0):
    eta = np.full(M, peak)
    r = (np.arange(1, T0 + 1) - 0.5) / T0
    eta[M - T0:] = peak * (1 - np.sqrt(r)) + end * np.sqrt(r)
    return eta


def ema_weights(k, alpha, form):
    """k개 체크포인트(오래된 -> 최신)의 평균 가중. form: 'recursion'(부록 B, 최신 = alpha), 'alg1'(최신 = 1/sum alpha^i), 'sma'."""
    i = np.arange(k)[::-1]  # 최신이 0
    if form == "recursion":
        w = np.where(np.arange(k) == 0, (1 - alpha) ** (k - 1), alpha * (1 - alpha) ** i)
    elif form == "alg1":
        w = alpha ** i
    else:
        w = np.ones(k)
    return w / w.sum()


def part_r4():
    out = {"loss": "L(w) = 0.5||w||^2, L = 1, d = 1/M, 오름차순. 1-sqrt 감쇠는 eta = peak(1 - sqrt(r)) + end sqrt(r). peak = 0.5. "
                   "EMA는 상수 학습률(0.5)에서 마지막 k = 6개 체크포인트(간격 s = n/5, n = M^(2/3))를 평균"}
    rows = []
    Ms = [64, 128, 256, 512, 1024, 2048, 4096]
    for M in Ms:
        T01 = M - int(0.9 * M)
        n = int(round(M ** (2 / 3)))
        s = max(1, n // 5)
        ck = [M - s * j for j in range(5, -1, -1)]  # 6개, 마지막 = M
        rec = dict(M=M, T0_0p1M=T01, n_M23=n, s=s)
        # 균일 기준(하한 근방): eta = 1/t
        rec["uniform_1_over_t"] = lc.run_uniform(1.0 / np.arange(1, M + 1), M)[0]
        rec["wsd_invk_0p1M(03 5절)"] = lc.run_ascend(lc.eta_wsd_invk(M, T01), M)[0]
        rec["wsd_1sqrt_0p1M_to_0"] = run_ascend_comb(eta_wsd_1sqrt(M, T01), M, [M], [1.0])[0]
        rec["wsd_1sqrt_0p1M_to_0p05"] = run_ascend_comb(eta_wsd_1sqrt(M, T01, end=0.05), M, [M], [1.0])[0]
        rec["wsd_1sqrt_M23_to_0"] = run_ascend_comb(eta_wsd_1sqrt(M, n), M, [M], [1.0])[0]
        rec["wsd_1sqrt_M23_to_1_over_n(WSMD)"] = run_ascend_comb(eta_wsd_1sqrt(M, n, end=1.0 / n), M, [M], [1.0])[0]
        rec["wsd_1sqrt_M23_to_third(고정 바닥 1/3 peak)"] = run_ascend_comb(eta_wsd_1sqrt(M, n, end=0.5 / 3), M, [M], [1.0])[0]
        for form in ("recursion", "alg1", "sma"):
            rec[f"const0.5_ema_{form}"] = run_ascend_comb(np.full(M, 0.5), M, ck, ema_weights(6, 0.2, form))[0]
        # 1-sqrt 감쇠의 최적 길이 T0(격자 24개, 끝 학습률 0)
        grid = sorted(set(int(x) for x in np.round(np.geomspace(4, M // 2, 24))))
        bl, bT = min((run_ascend_comb(eta_wsd_1sqrt(M, T), M, [M], [1.0])[0], T) for T in grid)
        rec["best_wsd_1sqrt_to_0"] = bl; rec["best_wsd_1sqrt_T0"] = bT
        # SWA(모든 n 단계 평균)
        rec["const0.5_swa_M23"] = lc.run_swa(0.5, M, n)[0]
        # 균일 순서에 같은 처방
        rec["uniform_wsd_1sqrt_0p1M"] = lc.run_uniform(eta_wsd_1sqrt(M, T01), M)[0]
        rows.append(rec)
    out["rows"] = [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]
    lm = np.log(Ms)
    keys = [k for k in rows[0] if k not in ("M", "T0_0p1M", "n_M23", "s", "best_wsd_1sqrt_T0")]
    out["slopes_logloss_vs_logM_M>=256"] = {k: round(float(np.polyfit(lm[2:], np.log([r[k] for r in rows])[2:], 1)[0]), 3) for k in keys}
    base = "wsd_1sqrt_0p1M_to_0"
    ratios = {}
    for k in keys:
        ratios[k] = {r["M"]: round(r[base] / r[k], 3) for r in rows}
    out["ratio_wsd_1sqrt_0p1M_over_each"] = ratios
    # 교차: 기준(1-sqrt WSD 0.1M)보다 손실이 낮은 M 목록(격자 위). 한 방향으로만 갈리면 격자 안에 교차가 없다
    out["M_where_method_has_lower_loss_than_wsd_1sqrt_0p1M"] = {k: [r["M"] for r in rows if r[k] < r[base]] for k in keys}
    out["best_T0_over_M"] = {r["M"]: round(r["best_wsd_1sqrt_T0"] / r["M"], 3) for r in rows}
    out["ratio_best_wsd_1sqrt_over_swa"] = {r["M"]: round(r["best_wsd_1sqrt_to_0"] / r["const0.5_swa_M23"], 3) for r in rows}
    # 실제 단계 수 M = 15375, 14305
    real = {}
    for M in (14305, 15375):
        T01 = M - int(0.9 * M); n = int(round(M ** (2 / 3))); s = n // 5
        ck = [M - s * j for j in range(5, -1, -1)]
        real[M] = dict(
            wsd_1sqrt_0p1M=run_ascend_comb(eta_wsd_1sqrt(M, T01), M, [M], [1.0])[0],
            wsd_1sqrt_M23_to_1_over_n=run_ascend_comb(eta_wsd_1sqrt(M, n, end=1.0 / n), M, [M], [1.0])[0],
            ema_recursion=run_ascend_comb(np.full(M, 0.5), M, ck, ema_weights(6, 0.2, "recursion"))[0],
            ema_alg1=run_ascend_comb(np.full(M, 0.5), M, ck, ema_weights(6, 0.2, "alg1"))[0],
            sma6=run_ascend_comb(np.full(M, 0.5), M, ck, ema_weights(6, 0.2, "sma"))[0],
            swa_M23=lc.run_swa(0.5, M, n)[0])
        real[M] = {k: float(f"{v:.5g}") for k, v in real[M].items()}
    out["at_real_steps"] = real
    # EMA 가중 확인
    out["ema_weights_k6_alpha0.2"] = {f: [round(float(x), 4) for x in ema_weights(6, 0.2, f)] for f in ("recursion", "alg1", "sma")}
    save("r4", out); return out


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("r2", part_r2), ("r3", part_r3), ("r4", part_r4)):
        if w in (name, "all"):
            o = fn(); print(name, "done")
