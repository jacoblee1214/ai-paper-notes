"""Lost in Simulation(arXiv:2601.17087) 재계산.

입력은 논문 표·그림에서 읽은 값뿐입니다(참가자별·과제별 원자료는 공개되지 않았습니다).
그림 2-4의 막대 높이와 오차 막대에서 복원한 (성공 수, 완료 수)는 counts.py가 만듭니다.
numpy·scipy만 쓰고, 모델 호출·네트워크 없음, 몇 초 안에 끝납니다.
실행: tools/memguard.sh 1024 python3 -I analysis/recompute.py   (저장소 루트에서)
"""
import json, math, os, sys
import numpy as np
from scipy import stats, special, optimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from counts import build, GROUPS  # noqa: E402

rng = np.random.default_rng(20261208)
S = np.array([0, 20, 40, 60, 80, 100]) / 100.0       # 시뮬레이터 5회 실행으로 정한 난이도 구간의 성공률
B = 4000                                               # 부트스트랩 반복
DEFFS = {"rho0": 1.0, "rho0.05": 1.15, "rho0.10": 1.30, "rho0.20": 1.60}  # 1 + (4-1) rho, 참가자당 과제 4개
OUT = {}

# ---------------------------------------------------------------- 도구
def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj

def logit_fit(X, k, n):
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        eta = X @ beta
        mu = 1 / (1 + np.exp(-eta))
        W = np.maximum(n * mu * (1 - mu), 1e-12)
        z = eta + (k - n * mu) / W
        XtW = X.T * W
        cov = np.linalg.inv(XtW @ X)
        new = cov @ (XtW @ z)
        done = np.max(np.abs(new - beta)) < 1e-10
        beta = new
        if done:
            break
    mu = 1 / (1 + np.exp(-(X @ beta)))
    ll = float(np.sum(k * np.log(mu) + (n - k) * np.log(1 - mu)))
    return beta, cov, ll

cells, _ = build()
G = list(GROUPS)
K = {g: np.array([c["k"] for c in cells[g]], float) for g in G}
N = {g: np.array([c["n"] for c in cells[g]], float) for g in G}

def rate(g):
    return K[g] / N[g]

def macro(g_k, g_n):
    p = g_k / g_n
    se = math.sqrt(float(np.sum(p * (1 - p) / g_n))) / 6
    return float(p.mean()), se

def ece(g_k, g_n):
    p = g_k / g_n
    w = g_n / g_n.sum()
    return float(np.sum(w * np.abs(p - S)))

def sgn_gap(g_k, g_n):  # 사람 - 시뮬레이터 (가중)
    p = g_k / g_n
    w = g_n / g_n.sum()
    return float(np.sum(w * (p - S)))

# 풀링 집단
POOL = {
    "US_all": G[:6], "SAE_all": G[:3], "AAVE_all": G[3:6],
}
for name, gs in POOL.items():
    K[name] = sum(K[g] for g in gs)
    N[name] = sum(N[g] for g in gs)

# ---------------------------------------------------------------- 1. 복원 검증
REP = {  # 논문 표 2·3 (성공률, ECE)
    "SAE_all": (50.6, 11.7), "SAE_18-34": (49.2, 13.0), "SAE_35-54": (52.2, 11.3), "SAE_55+": (52.1, 14.5),
    "AAVE_all": (39.4, 20.3), "AAVE_18-34": (41.0, 18.9), "AAVE_35-54": (39.9, 21.6), "AAVE_55+": (33.4, 20.5),
    "India_18-34": (46.2, 18.9), "Kenya_18-34": (43.5, 15.6), "Nigeria_18-34": (43.7, 17.6),
    "US_all": (45.2, 15.1),
}
rep = {}
for g, (rs, re_) in REP.items():
    p = K[g] / N[g]
    macro_rate = float(p.mean() * 100)
    micro_rate = float(K[g].sum() / N[g].sum() * 100)
    rep[g] = {"N": int(N[g].sum()), "K": int(K[g].sum()), "paper_success": rs, "macro_success": round(macro_rate, 2),
              "micro_success": round(micro_rate, 2), "paper_ECE": re_, "ECE_completion_weighted": round(ece(K[g], N[g]) * 100, 2),
              "ECE_equal_weight": round(float(np.mean(np.abs(p - S))) * 100, 2)}
OUT["reconstruction"] = rep
tot = sum(int(N[g].sum()) for g in G)
OUT["total_completions"] = tot
OUT["participants_est_N_div4"] = round(tot / 4, 1)
OUT["table7_weights_check"] = {"paper": [0.150, 0.150, 0.156, 0.185, 0.165, 0.193],
                               "recomputed_US_pooled": [round(float(x), 3) for x in N["US_all"] / N["US_all"].sum()]}
OUT["completions_per_group"] = {g: int(N[g].sum()) for g in G}
OUT["participants_per_group_est"] = {g: round(float(N[g].sum()) / 4, 1) for g in G}

# ---------------------------------------------------------------- 2. 선택(평균으로의 회귀) 영점
# 과제 난이도 구간은 GPT-4o 시뮬레이터 5회 실행의 성공 수 k(0..5)로 정해졌습니다(§3.2). 같은 5회 실행의 비율이
# 곧 비교 대상(시뮬레이터 성공률)이므로, 사람이 시뮬레이터와 똑같이 행동해도 선택된 과제의 다음 성공률은
# 사후 평균으로 회귀합니다. 과제별 참 성공률 p의 모집단은 공개 τ-bench retail 궤적(gpt-4o, 115과제×4시행)에서
# 과제별 성공 수 분포 [22, 18, 9, 22, 44](k=0..4)로 베타-이항 모형을 최대우도로 적합합니다.
cnt4 = np.array([22, 18, 9, 22, 44])
def nll(th):
    a, b = np.exp(th)
    return -float(np.sum(cnt4 * stats.betabinom.logpmf(np.arange(5), 4, a, b)))
res = optimize.minimize(nll, np.log([0.5, 0.5]), method="Nelder-Mead")
a_hat, b_hat = [float(x) for x in np.exp(res.x)]
mu_hat, kap_hat = a_hat / (a_hat + b_hat), a_hat + b_hat
OUT["prior_fit"] = {"counts_k0_to_k4_of_4": cnt4.tolist(), "a": a_hat, "b": b_hat, "mean": mu_hat, "kappa": kap_hat,
                    "note": "공개 궤적 gpt-4o retail 4시행(과제 115개)의 과제별 성공 수 분포에 적합"}
PRIORS = {"fitted": (a_hat, b_hat)}
for kap in (1.0, 2.0, 4.0):
    PRIORS[f"kappa{int(kap)}_mu0.678"] = (0.678 * kap, 0.322 * kap)  # 논문 표 1의 GPT-4o 사용자 평균 67.8%

def post_params(a, b, k, nr=5):
    return a + k, b + nr - k

def null_bin_dist(a, b, k, n, tasks=3):
    """사람이 시뮬레이터와 같이 행동한다는 영가설에서 구간 k의 사람 성공 수 X ~ n회 시행, 과제 3개 평균 성공률 p̄.
    p̄의 평균 m, 분산 v/3을 맞춘 베타로 근사해 베타-이항 분포로 둔다."""
    al, be = post_params(a, b, k)
    m = al / (al + be)
    v = al * be / ((al + be) ** 2 * (al + be + 1))
    vt = v / tasks
    kp = m * (1 - m) / vt - 1
    return m, stats.betabinom(n, m * kp, (1 - m) * kp)

def null_ece_and_p(g, a, b):
    ks = np.arange(6)
    n = N[g].astype(int)
    kobs = K[g].astype(int)
    w = n / n.sum()
    exp_abs = []
    pv = []
    m_list = []
    for i in range(6):
        m, d = null_bin_dist(a, b, ks[i], n[i])
        m_list.append(m)
        xs = np.arange(n[i] + 1)
        exp_abs.append(float(np.sum(d.pmf(xs) * np.abs(xs / n[i] - S[i]))))
        lo, hi = d.cdf(kobs[i]), d.sf(kobs[i] - 1)
        pv.append(float(min(1.0, 2 * min(lo, hi))))
    return float(np.sum(w * np.array(exp_abs))), pv, m_list

def binomial_floor(g):  # p = s 라고 두고 이항 표집 잡음만
    n = N[g].astype(int)
    w = n / n.sum()
    tot = 0.0
    for i in range(6):
        if S[i] in (0.0, 1.0):
            continue
        xs = np.arange(n[i] + 1)
        tot += w[i] * float(np.sum(stats.binom.pmf(xs, n[i], S[i]) * np.abs(xs / n[i] - S[i])))
    return tot

rtm = {}
for g in ["US_all", "SAE_all", "AAVE_all"] + G:
    row = {"ECE_obs": round(ece(K[g], N[g]) * 100, 2), "floor_binomial_p_eq_s": round(binomial_floor(g) * 100, 2)}
    for pn, (a, b) in PRIORS.items():
        e, pv, ms = null_ece_and_p(g, a, b)
        row[f"ECE_null_{pn}"] = round(e * 100, 2)
        if g == "US_all":
            row[f"bin_p_{pn}"] = [round(x, 4) for x in pv]
            row[f"bin_p_holm_{pn}"] = [round(float(x), 4) for x in holm(np.array(pv))]
            row[f"bin_expected_human_{pn}"] = [round(x * 100, 1) for x in ms]
    rtm[g] = row
OUT["selection_null"] = rtm
OUT["selection_null_expected_macro_success"] = {pn: round(float(np.mean([(a + k) / (a + b + 5) for k in range(6)])) * 100, 1) for pn, (a, b) in PRIORS.items()}

# 구간별 사람 성공률, 시뮬레이터 값, 격차(미국 합산)
bins = []
for i in range(6):
    k, n = int(K["US_all"][i]), int(N["US_all"][i])
    lo, hi = wilson(k, n)
    bins.append({"bin": i + 1, "sim": S[i] * 100, "n": n, "k": k, "human": round(k / n * 100, 1),
                 "wilson": [round(lo * 100, 1), round(hi * 100, 1)], "gap_human_minus_sim": round(k / n * 100 - S[i] * 100, 1)})
OUT["us_bins"] = bins

# ---------------------------------------------------------------- 3. 집단별 성공률, ECE와 구간
def boot_ece(g):
    p = K[g] / N[g]
    n = N[g].astype(int)
    w = n / n.sum()
    samp = rng.binomial(n[None, :], p[None, :], size=(B, 6)) / n[None, :]
    e = (np.abs(samp - S[None, :]) * w[None, :]).sum(1)
    macro_s = samp.mean(1)
    gap = (samp * w[None, :]).sum(1) - (S[None, :] * w[None, :]).sum(1)
    return e, macro_s, gap

grp_rows = {}
boots = {}
for g in ["US_all", "SAE_all", "AAVE_all"] + G:
    e, ms, gp = boot_ece(g)
    boots[g] = e
    m, se = macro(K[g], N[g])
    obs_e = ece(K[g], N[g])
    grp_rows[g] = {
        "N": int(N[g].sum()), "macro_success": round(m * 100, 1), "macro_success_ci95_naive": [round((m - 1.96 * se) * 100, 1), round((m + 1.96 * se) * 100, 1)],
        "se_pts": round(se * 100, 2),
        "ECE": round(obs_e * 100, 1), "ECE_boot_ci95": [round(float(np.percentile(e, 2.5)) * 100, 1), round(float(np.percentile(e, 97.5)) * 100, 1)],
        "ECE_boot_mean": round(float(e.mean()) * 100, 1),
        "signed_gap_human_minus_sim_weighted": round(sgn_gap(K[g], N[g]) * 100, 1),
        "signed_gap_ci95": [round(float(np.percentile(gp, 2.5)) * 100, 1), round(float(np.percentile(gp, 97.5)) * 100, 1)],
        "ECE_excess_over_selection_null_fitted": round((obs_e - rtm[g]["ECE_null_fitted"] / 100) * 100, 1),
        "ECE_excess_boot_ci95": [round((float(np.percentile(e, 2.5)) - rtm[g]["ECE_null_fitted"] / 100) * 100, 1), round((float(np.percentile(e, 97.5)) - rtm[g]["ECE_null_fitted"] / 100) * 100, 1)],
        "macro_human_minus_50": round((m - 0.5) * 100, 1),
        "macro_human_minus_50_ci95_naive": [round((m - 0.5 - 1.96 * se) * 100, 1), round((m - 0.5 + 1.96 * se) * 100, 1)],
    }
OUT["groups"] = grp_rows

# ECE 집단 간 차이 (SAE 18-34 대비), 부트스트랩, Holm
base = "SAE_18-34"
cmp_rows = []
ps = []
for g in G:
    if g == base:
        continue
    d = boots[g] - boots[base]
    p = float(2 * min((d <= 0).mean(), (d >= 0).mean()))
    p = max(p, 1.0 / B)
    ps.append(p)
    cmp_rows.append({"group": g, "ECE_diff_vs_SAE18-34": round((ece(K[g], N[g]) - ece(K[base], N[base])) * 100, 1),
                     "ci95": [round(float(np.percentile(d, 2.5)) * 100, 1), round(float(np.percentile(d, 97.5)) * 100, 1)], "p_boot": p})
for r, a in zip(cmp_rows, holm(np.array(ps))):
    r["p_holm"] = round(float(a), 4)
d = boots["AAVE_all"] - boots["SAE_all"]
OUT["ece_vs_SAE_18_34"] = cmp_rows
OUT["ece_AAVE_vs_SAE_all"] = {"diff": round((ece(K["AAVE_all"], N["AAVE_all"]) - ece(K["SAE_all"], N["SAE_all"])) * 100, 1),
                              "ci95": [round(float(np.percentile(d, 2.5)) * 100, 1), round(float(np.percentile(d, 97.5)) * 100, 1)]}

# ---------------------------------------------------------------- 4. 성공률 집단 비교 (방언, 나이, 나라)
def zdiff(g1, g2, deff=1.0):
    m1, s1 = macro(K[g1], N[g1])
    m2, s2 = macro(K[g2], N[g2])
    se = math.sqrt(s1 ** 2 + s2 ** 2) * math.sqrt(deff)
    z = (m1 - m2) / se
    return m1 - m2, se, z, 2 * (1 - stats.norm.cdf(abs(z)))

pair_rows = []
def add_pair(label, g1, g2):
    r = {"label": label}
    d, se, z, p = zdiff(g1, g2)
    r["diff_pts"] = round(d * 100, 1)
    r["ci95_naive"] = [round((d - 1.96 * se) * 100, 1), round((d + 1.96 * se) * 100, 1)]
    for nm, df in DEFFS.items():
        r["p_" + nm] = round(zdiff(g1, g2, df)[3], 4)
    pair_rows.append(r)
    return r

add_pair("SAE 대 AAVE, 미국 전체", "SAE_all", "AAVE_all")
for ag in ("18-34", "35-54", "55+"):
    add_pair(f"SAE 대 AAVE, {ag}", f"SAE_{ag}", f"AAVE_{ag}")
OUT["dialect_pairs"] = pair_rows

five = ["SAE_18-34", "AAVE_18-34", "India_18-34", "Kenya_18-34", "Nigeria_18-34"]
cr = []
ps = {nm: [] for nm in DEFFS}
for i in range(5):
    for j in range(i + 1, 5):
        d, se, z, p = zdiff(five[i], five[j])
        row = {"pair": f"{five[i].split('_')[0]} 대 {five[j].split('_')[0]}", "diff_pts": round(d * 100, 1),
               "ci95_naive": [round((d - 1.96 * se) * 100, 1), round((d + 1.96 * se) * 100, 1)]}
        for nm, df in DEFFS.items():
            pp = zdiff(five[i], five[j], df)[3]
            row["p_" + nm] = round(pp, 4)
            ps[nm].append(pp)
        cr.append(row)
for nm in DEFFS:
    adj = holm(np.array(ps[nm]))
    for r, a in zip(cr, adj):
        r["p_holm_" + nm] = round(float(a), 4)
OUT["country_pairs_18_34"] = cr

# 같은 비교를 로지스틱 모형(구간 효과 보정)으로. 집단 x 구간 격자 위 이항 자료.
def design(groups, extra_cols):
    rows, ks, ns = [], [], []
    for g in groups:
        for i in range(6):
            r = [1.0] + [f(g) for f in extra_cols] + [1.0 if i == j else 0.0 for j in range(1, 6)]
            rows.append(r); ks.append(K[g][i]); ns.append(N[g][i])
    return np.array(rows), np.array(ks), np.array(ns)

us = G[:6]
dial = lambda g: 1.0 if g.startswith("AAVE") else 0.0
a35 = lambda g: 1.0 if "35-54" in g else 0.0
a55 = lambda g: 1.0 if "55+" in g else 0.0
X1, k1, n1 = design(us, [dial, a35, a55])
b1, c1, ll1 = logit_fit(X1, k1, n1)
X2, k2, n2 = design(us, [dial, a35, a55, lambda g: dial(g) * a35(g), lambda g: dial(g) * a55(g)])
b2, c2, ll2 = logit_fit(X2, k2, n2)
lr_int = 2 * (ll2 - ll1)
X0, k0, n0 = design(us, [a35, a55])
b0, c0, ll0 = logit_fit(X0, k0, n0)
lr_dial = 2 * (ll1 - ll0)
lg = {"beta_SAE_minus_AAVE_adj_age_bin": round(-float(b1[1]), 3), "se_naive": round(float(math.sqrt(c1[1, 1])), 3),
      "paper_beta": 0.61, "LR_dialect_chi2_1df": round(lr_dial, 2)}
for nm, df in DEFFS.items():
    lg["p_dialect_" + nm] = float(1 - stats.chi2.cdf(lr_dial / df, 1))
    lg["p_interaction_" + nm] = float(1 - stats.chi2.cdf(lr_int / df, 2))
lg["LR_interaction_chi2_2df"] = round(lr_int, 2)
strat = {}
for ag, idx in (("18-34", (1,)), ("35-54", (1, 4)), ("55+", (1, 5))):
    v = np.zeros(len(b2)); v[list(idx)] = 1
    est = -float(v @ b2)
    se = math.sqrt(float(v @ c2 @ v))
    strat[ag] = {"beta_SAE_minus_AAVE": round(est, 3), "se_naive": round(se, 3),
                 "p_naive": round(float(2 * (1 - stats.norm.cdf(abs(est / se)))), 4)}
    for nm, df in DEFFS.items():
        strat[ag]["p_" + nm] = round(float(2 * (1 - stats.norm.cdf(abs(est / (se * math.sqrt(df)))))), 4)
strat["paper"] = {"35-54": {"beta": 0.67, "p": 0.01}, "55+": {"beta": 1.24, "p": 0.001}, "18-34": "보고하지 않음"}
lg["age_stratified"] = strat
# 18-34 대비 55+의 방언 격차 차이(로그오즈)
v = np.zeros(len(b2)); v[5] = 1
est = -float(v @ b2); se = math.sqrt(float(v @ c2 @ v))
lg["gap_55_minus_gap_18_34_logodds"] = {"est": round(est, 3), "se_naive": round(se, 3),
                                         "p_naive": round(float(2 * (1 - stats.norm.cdf(abs(est / se)))), 4),
                                         "p_rho0.10": round(float(2 * (1 - stats.norm.cdf(abs(est / (se * math.sqrt(1.3)))))), 4)}
# 매크로 성공률 격차의 차이
def macro_gap(ag):
    m1, s1 = macro(K[f"SAE_{ag}"], N[f"SAE_{ag}"]); m2, s2 = macro(K[f"AAVE_{ag}"], N[f"AAVE_{ag}"])
    return m1 - m2, s1 ** 2 + s2 ** 2
g1, v1 = macro_gap("18-34"); g3, v3 = macro_gap("55+"); g2, v2 = macro_gap("35-54")
dd = g3 - g1; sed = math.sqrt(v1 + v3)
lg["macro_gap_by_age_pts"] = {"18-34": round(g1 * 100, 1), "35-54": round(g2 * 100, 1), "55+": round(g3 * 100, 1),
                              "diff_55_minus_18-34": round(dd * 100, 1), "ci95_naive": [round((dd - 1.96 * sed) * 100, 1), round((dd + 1.96 * sed) * 100, 1)],
                              "p_naive": round(float(2 * (1 - stats.norm.cdf(abs(dd / sed)))), 4)}
# 연령 추세(방언별): 18-34 대비 55+ 성공률 차
for dname in ("SAE", "AAVE"):
    d_, se_, z_, p_ = zdiff(f"{dname}_55+", f"{dname}_18-34")
    lg[f"age_effect_{dname}_55_minus_18-34"] = {"diff_pts": round(d_ * 100, 1), "p_naive": round(p_, 4),
                                                 "ci95_naive": [round((d_ - 1.96 * se_) * 100, 1), round((d_ + 1.96 * se_) * 100, 1)]}
# 5집단 로지스틱 omnibus (18-34 나라·방언)
X5, k5, n5 = design(five, [lambda g, j=j: 1.0 if g == five[j] else 0.0 for j in range(1, 5)])
b5, c5, ll5 = logit_fit(X5, k5, n5)
X5_0, k5_0, n5_0 = design(five, [])
_, _, ll5_0 = logit_fit(X5_0, k5_0, n5_0)
lr5 = 2 * (ll5 - ll5_0)
lg["five_group_omnibus_chi2_4df"] = round(lr5, 2)
for nm, df in DEFFS.items():
    lg["five_group_omnibus_p_" + nm] = float(1 - stats.chi2.cdf(lr5 / df, 4))
# 세 나라만(방언 제외)
three = ["India_18-34", "Kenya_18-34", "Nigeria_18-34"]
X3, k3, n3 = design(three, [lambda g, j=j: 1.0 if g == three[j] else 0.0 for j in range(1, 3)])
_, _, ll3 = logit_fit(X3, k3, n3)
X3_0, k3_0, n3_0 = design(three, [])
_, _, ll3_0 = logit_fit(X3_0, k3_0, n3_0)
lg["three_country_omnibus_chi2_2df"] = round(2 * (ll3 - ll3_0), 2)
lg["three_country_omnibus_p_naive"] = float(1 - stats.chi2.cdf(2 * (ll3 - ll3_0), 2))
OUT["logistic"] = lg

# ---------------------------------------------------------------- 5. 정렬 보존(구간 단위)과 기울기
def spearman_rows(p):  # p: (R,6)
    ranks = stats.rankdata(p, axis=1)
    sr = stats.rankdata(S)
    a = ranks - ranks.mean(1, keepdims=True)
    b = sr - sr.mean()
    return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum())

def slope_rows(p):
    x = S - S.mean()
    return (p * x).sum(1) / (x ** 2).sum()

rk = {}
for g in ["US_all"] + G:
    p = K[g] / N[g]; n = N[g].astype(int)
    samp = rng.binomial(n[None, :], p[None, :], size=(B, 6)) / n[None, :]
    rho = float(spearman_rows(p[None, :])[0]); sl = float(slope_rows(p[None, :])[0])
    rs, ss = spearman_rows(samp), slope_rows(samp)
    kt = float(stats.kendalltau(S, p).statistic)
    rk[g] = {"spearman": round(rho, 3), "spearman_boot_ci95": [round(float(np.percentile(rs, 2.5)), 3), round(float(np.percentile(rs, 97.5)), 3)],
             "kendall_tau": round(kt, 3), "slope_human_on_sim": round(sl, 3),
             "slope_boot_ci95": [round(float(np.percentile(ss, 2.5)), 3), round(float(np.percentile(ss, 97.5)), 3)]}
OUT["bin_order_and_slope"] = rk
OUT["expected_slope_from_regression"] = {pn: round(5 / (a + b + 5), 3) for pn, (a, b) in PRIORS.items()}

# 6개 구간 사이의 순서가 구성상 얼마나 보장되는가(사람=시뮬레이터 영가설에서 Spearman 기댓값은 선택 때문에 이미 높음)
# 영가설 하에서 구간 사람 성공률의 기댓값 m_k=(a+k)/(kappa+5)는 k에 단조 증가하므로 기댓값의 Spearman은 1.
# 따라서 관측 Spearman 0.83-1.0은 사람이 시뮬레이터와 같다는 가설과도 일치하고, 순서 보존의 독립 증거가 아니다.

# ---------------------------------------------------------------- 6. 시뮬레이터 모델 간 차이 (표 1)
T1 = {"GPT-4o": (67.8, 1.2), "Sonnet 3.7": (67.0, 3.3), "Sonnet 4.5": (75.9, 3.5), "Kimi-K2-Thinking": (71.3, 1.9)}
names = list(T1)
rows, pv = [], []
for i in range(4):
    for j in range(i + 1, 4):
        (m1, s1), (m2, s2) = T1[names[i]], T1[names[j]]
        v1_, v2_ = s1 ** 2 / 3, s2 ** 2 / 3
        se = math.sqrt(v1_ + v2_)
        t = (m1 - m2) / se
        df = (v1_ + v2_) ** 2 / (v1_ ** 2 / 2 + v2_ ** 2 / 2)
        p = float(2 * (1 - stats.t.cdf(abs(t), df)))
        rows.append({"pair": f"{names[i]} 대 {names[j]}", "diff": round(m1 - m2, 1), "welch_t": round(t, 2), "df": round(df, 1),
                     "ci95": [round((m1 - m2) - stats.t.ppf(0.975, df) * se, 1), round((m1 - m2) + stats.t.ppf(0.975, df) * se, 1)],
                     "p": round(p, 4)})
        pv.append(p)
for r, a in zip(rows, holm(np.array(pv))):
    r["p_holm"] = round(float(a), 4)
OUT["table1_pairs"] = rows
OUT["table1_max_minus_min"] = round(max(v[0] for v in T1.values()) - min(v[0] for v in T1.values()), 1)
# 단일 시행 이항 오차(과제 115개, 짝 구조 무시) 참고값
OUT["table1_single_run_binomial_se_pts"] = round(math.sqrt(0.7 * 0.3 / 115) * 100, 2)

# ---------------------------------------------------------------- 7. 대화 행동 (표 6)
T6 = {  # 평균: turns, actions, wt_u, wt_a, q_u, q_a, p_u, p_a
    "sim": (16.2, 7.9, 13.4, 55.0, 18.8, 51.8, 39.2, 52.0),
    "SAE_all": (15.0, 7.4, 12.6, 53.0, 11.6, 56.6, 19.1, 41.1),
    "AAVE_all": (14.9, 7.4, 12.4, 52.8, 10.0, 56.4, 19.7, 42.5),
    "India": (16.3, 7.4, 11.5, 53.1, 9.9, 57.7, 20.1, 40.8),
    "Kenya": (14.4, 8.0, 13.7, 54.6, 8.9, 54.7, 21.4, 39.1),
    "Nigeria": (14.4, 7.5, 11.2, 55.6, 4.3, 56.8, 18.7, 41.4),
}
CONV = {"sim": 90, "SAE_all": int(N["SAE_all"].sum()), "AAVE_all": int(N["AAVE_all"].sum()), "India": int(N["India_18-34"].sum()),
        "Kenya": int(N["Kenya_18-34"].sum()), "Nigeria": int(N["Nigeria_18-34"].sum())}
def prop_ci(p1, n1, p2, n2, deff_each):
    d = p1 - p2
    se = math.sqrt(p1 * (1 - p1) / n1 * deff_each[0] + p2 * (1 - p2) / n2 * deff_each[1])
    return d, d - 1.96 * se, d + 1.96 * se
beh = {}
for lab, idx in (("question_in_user_turns", 4), ("politeness_in_user_turns", 6), ("question_in_agent_turns", 5), ("politeness_in_agent_turns", 7)):
    for hum in ("SAE_all", "AAVE_all", "India", "Kenya", "Nigeria"):
        ps_, ph = T6["sim"][idx] / 100, T6[hum][idx] / 100
        mu_s, mu_h = T6["sim"][0] / 2, T6[hum][0] / 2   # 한쪽 발화 수 ~ 전체 턴 수의 절반(가정)
        res_ = {"sim": T6["sim"][idx], "human": T6[hum][idx], "diff_pts": round((ps_ - ph) * 100, 1),
                "cohen_h": round(2 * math.asin(math.sqrt(ps_)) - 2 * math.asin(math.sqrt(ph)), 2)}
        for sc, (rho, mode) in {"turn_level_naive": (0.0, "turn"), "rho0.1": (0.1, "turn"), "rho0.3": (0.3, "turn"), "conversation_level_worst": (1.0, "conv")}.items():
            if mode == "turn":
                n_s, n_h = CONV["sim"] * mu_s, CONV[hum] * mu_h
                deff = (1 + (mu_s - 1) * rho, 1 + (mu_h - 1) * rho)
            else:
                n_s, n_h, deff = CONV["sim"], CONV[hum], (1, 1)
            d, lo, hi = prop_ci(ps_, n_s, ph, n_h, deff)
            res_["ci95_" + sc] = [round(lo * 100, 1), round(hi * 100, 1)]
        beh.setdefault(lab, {})[hum] = res_
OUT["behavior"] = beh
OUT["behavior_assumptions"] = "한쪽 발화 수 = 전체 턴의 절반으로 가정. 시뮬레이터 대화 90개(18과제 x 5시행, 과제 18개에 군집). 표 6에 SD가 없어 턴·단어 수 차이는 검정하지 않음."

# ---------------------------------------------------------------- 8. 오류 귀속 (표 5), 오류 유형(표 4) 정수 점검
T5 = {"Agent": (22, 11), "User": (18, 28), "Both": (1, 5), "Other": (4, 1)}
rows, pv = [], []
for k_, (s_, h_) in T5.items():
    odds, p = stats.fisher_exact([[s_, 45 - s_], [h_, 45 - h_]])
    rows.append({"source": k_, "sim_k_of_45": s_, "human_k_of_45": h_, "sim_pct": round(s_ / 45 * 100, 1), "human_pct": round(h_ / 45 * 100, 1),
                 "diff_pts": round((s_ - h_) / 45 * 100, 1), "p_fisher": round(float(p), 4)})
    pv.append(p)
for r, a in zip(rows, holm(np.array(pv))):
    r["p_holm"] = round(float(a), 4)
# 두 열(사람 실패의 사용자 귀속 28/45 대 시뮬레이터 18/45)의 Newcombe 구간
def newcombe(k1_, n1_, k2_, n2_):
    l1, u1 = wilson(k1_, n1_); l2, u2 = wilson(k2_, n2_)
    d = k1_ / n1_ - k2_ / n2_
    return d, d - math.sqrt((k1_ / n1_ - l1) ** 2 + (u2 - k2_ / n2_) ** 2), d + math.sqrt((u1 - k1_ / n1_) ** 2 + (k2_ / n2_ - l2) ** 2)
for r in rows:
    d, lo, hi = newcombe(r["sim_k_of_45"], 45, r["human_k_of_45"], 45)
    r["newcombe95_pts"] = [round(lo * 100, 1), round(hi * 100, 1)]
OUT["table5"] = rows
OUT["table5_rounding_note"] = "11/45=24.4인데 논문은 24.5(열 합 100.0을 맞춘 반올림으로 보임)"

T4 = {  # (arg, miss, extra, output)
    "sim": (32.2, 17.8, 5.6, 31.4),
    "SAE_all": (25.2, 18.5, 9.5, 16.2), "SAE_18-34": (27.9, 15.8, 7.6, 18.9), "SAE_35-54": (24.5, 18.5, 10.6, 17.0), "SAE_55+": (23.2, 21.3, 10.3, 12.2),
    "AAVE_all": (39.0, 23.0, 10.7, 15.5), "AAVE_18-34": (36.8, 25.3, 13.3, 15.5), "AAVE_35-54": (37.8, 20.4, 8.7, 16.4), "AAVE_55+": (45.8, 24.1, 9.6, 13.3),
    "India_18-34": (33.3, 18.2, 7.9, 20.4), "Kenya_18-34": (38.5, 17.2, 7.8, 23.6), "Nigeria_18-34": (33.8, 22.3, 10.8, 21.7),
}
def consistent(pct, n):
    return any(abs(round(100 * k / n, 1) - pct) < 0.051 for k in range(0, n + 1))
chk = {}
tot_cells = 0
for key, vals in T4.items():
    if key == "sim":
        bases = {"all_runs_90": 90, "failed_runs_45": 45}
    else:
        bases = {"all_conversations": int(N[key].sum()), "failed_conversations": int(N[key].sum() - K[key].sum())}
    chk[key] = {bn: [consistent(v, nn) for v in vals] for bn, nn in bases.items()}
OUT["table4_integrality"] = chk
sim_out = [k for k in range(0, 91) if abs(100 * k / 90 - 31.4) < 0.06]
OUT["table4_sim_output_31.4_over_90_integer_exists"] = len(sim_out) > 0
OUT["table4_sim_output_nearest"] = {"28/90": round(100 * 28 / 90, 1), "29/90": round(100 * 29 / 90, 1)}

# ---------------------------------------------------------------- 9. 프롬프트 개입 (표 8, 부록 A.8-A.9)
DE = {"SAE_all": 2.4, "SAE_18-34": -5.0, "SAE_35-54": 3.3, "SAE_55+": 5.5, "AAVE_all": -4.9, "AAVE_18-34": -2.6,
      "AAVE_35-54": -6.0, "AAVE_55+": -0.3, "India_18-34": -6.2, "Kenya_18-34": -4.2, "Nigeria_18-34": 1.0}
nine = [g for g in G]
dv = np.array([DE[g] for g in nine]); base_e = np.array([REP[g][1] for g in nine])
t, p = stats.ttest_1samp(dv, 0.0)
r, pr = stats.pearsonr(base_e, dv)
nbo = len(nine)
# r의 피셔 변환 구간
zr = math.atanh(r); sez = 1 / math.sqrt(nbo - 3)
OUT["intervention_politeness"] = {
    "n_groups": nbo, "mean_delta_ece": round(float(dv.mean()), 2), "sd": round(float(dv.std(ddof=1)), 2),
    "t_vs_0": round(float(t), 2), "p": round(float(p), 3),
    "ci95_mean": [round(float(dv.mean() - stats.t.ppf(0.975, nbo - 1) * dv.std(ddof=1) / math.sqrt(nbo)), 2),
                  round(float(dv.mean() + stats.t.ppf(0.975, nbo - 1) * dv.std(ddof=1) / math.sqrt(nbo)), 2)],
    "pearson_r_baseline_ece_vs_delta": round(float(r), 2), "p_r": round(float(pr), 3),
    "r_ci95_fisher": [round(math.tanh(zr - 1.96 * sez), 2), round(math.tanh(zr + 1.96 * sez), 2)],
    "n_improved": int((dv < 0).sum()), "n_worse": int((dv > 0).sum()),
}
# 같은 18과제를 5회 다시 돌렸을 때 구간이 바뀌는 과제 비율(순수 5회 시행 잡음, 사전분포별)
def p_same_bin(a, b, k):
    al, be = post_params(a, b, k)
    # 재표집 k'가 k와 같을 확률 = 베타-이항 질량
    return float(stats.betabinom.pmf(k, 5, al, be))
exp_shift = {}
for pn, (a, b) in PRIORS.items():
    exp_shift[pn] = round(float(np.mean([1 - p_same_bin(a, b, k) for k in range(6)])), 3)
OUT["rebin_expected_shift_fraction_noise_only"] = exp_shift
OUT["rebin_observed"] = {"tasks_shifted": 11, "of": 18, "fraction": round(11 / 18, 3)}
# 시뮬레이터 평균 성공률의 5회 실행 SD (A.9)
OUT["demographic_prompt_runs"] = {"India": (55.6, 6.1), "Kenya": (51.1, 6.5), "Nigeria": (47.8, 4.4),
                                  "note": "5회 실행 평균±SD, 기본 설정 50.0(5회로 구간을 정의한 그 값). SE=SD/sqrt(5)=2.0-2.9"}

# ---------------------------------------------------------------- 10. 신뢰할 수 없는 대리의 크기 요약표
summ = {}
for g in ["US_all", "SAE_all", "AAVE_all"] + G:
    gr = grp_rows[g]
    summ[g] = {"sim_success_by_construction": 50.0, "human_macro": gr["macro_success"], "bias_sim_minus_human_pts": round(50.0 - gr["macro_success"], 1),
               "ci95_bias": [round(50.0 - gr["macro_success_ci95_naive"][1], 1), round(50.0 - gr["macro_success_ci95_naive"][0], 1)],
               "ECE": gr["ECE"], "ECE_binomial_floor": rtm[g]["floor_binomial_p_eq_s"],
               "ECE_selection_null_fitted": rtm[g]["ECE_null_fitted"]}
OUT["proxy_size_summary"] = summ

json.dump(OUT, open(os.path.join(HERE, "recompute_results.json"), "w"), indent=1, ensure_ascii=False, default=float)
print("저장: recompute_results.json")
