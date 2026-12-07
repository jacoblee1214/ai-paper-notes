"""판정자 불확실성을 무시한 순위 구간과 반영한 구간의 포함 확률 토이 (numpy, CPU, 수 십 초).

A. M=2, 후보별 판정자 오차가 어긋나는(불변성 위반) 경우: 식별 가능 조건이 깨지면 무시한 구간이 무너지는가, 반영 정도(tau) 민감도
B. M=3, 강한 불변성인데 식별 불가인 경우: 둘러싸는 삼각형 사후(해석적 근사, Stan 아님)로 무시/반영 비교, 사전분포 강도 민감도
C. 정답 일부가 있을 때(PPI 류)와 비교

Stan(HMC)을 쓰지 않았고 B의 사후는 n -> 무한 근사입니다 (아래 주석). 논문의 베이즈 모형과 같지 않은 단순화입니다.
실행: python3 -I analysis/coverage_toy.py -> coverage_toy_results.json
"""
import json
import os
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "coverage_toy_results.json")
rng = np.random.default_rng(7_366)
res = {}


def rank_desc(x):  # 1 = 최고. x: (..., K)
    return np.argsort(np.argsort(-x, axis=-1), axis=-1) + 1


def interval_cov(draws, true_rank):
    """draws: (B, K) 점수 사후/부트스트랩 표본. 각 후보 순위의 95% 구간이 참 순위를 포함하는지와 구간 폭."""
    r = rank_desc(draws)
    lo, hi = np.quantile(r, [0.025, 0.975], axis=0)
    return (lo <= true_rank) & (true_rank <= hi), hi - lo


# ======================================================================== A
K, n, R = 12, 1000, 400
pi_true = np.linspace(0.30, 0.85, K)
th0, th1 = 0.15, 0.85  # 판정자의 기준 FPR, TPR
true_rank_A = rank_desc(pi_true)
resA = {}
for s in (0.0, 0.03, 0.06, 0.10):  # 후보별 FPR 편향 sd (불변성 위반 크기)
    for tau in (0.0, 0.02, 0.05, 0.10):  # 구간에 넣는 에피스테믹 sd (사전분포의 ω 에 해당하는 역할)
        cov_all, wid_all = [], []
        for _ in range(R):
            d0 = np.clip(th0 + s * rng.standard_normal(K), 0.0, 0.5)  # 후보별 FPR
            gam = d0 + pi_true * (th1 - d0)
            ghat = rng.binomial(n, gam) / n
            se = np.sqrt(np.maximum(ghat * (1 - ghat), 1e-4) / n)
            draws = ghat + np.sqrt(se**2 + tau**2) * rng.standard_normal((400, K))
            c, w = interval_cov(draws, true_rank_A)
            cov_all.append(c.mean()); wid_all.append(w.mean())
        resA[f"s={s}|tau={tau}"] = {"coverage": float(np.mean(cov_all)), "mean_width_ranks": float(np.mean(wid_all))}
res["A_M2_constancy_violation"] = {"K": K, "n": n, "reps": R, "table": resA,
                                   "note": "tau=0 은 판정자 불확실성 무시(표집 오차만). s=0 이면 정리 1(i)에 따라 식별 가능."}

# ======================================================================== B
M = 3
w_score = np.array([1.0, 2.0, 3.0])
P = 4000  # 사전 표본 수


def prior_pool(beta):
    """열 m 의 사전: Dirichlet(1 + beta*e_m). 가정 3(최저 점수 확률이 m 에 대해 감소)을 기각 표본으로 강제. (논문의 가중치 전파 사전과 다른 단순화)"""
    out = []
    while len(out) < P:
        a = np.ones((M, M)) + beta * np.eye(M)
        th = np.stack([rng.dirichlet(a[m]) for m in range(M)], axis=1)  # 열 m
        if th[0, 0] > th[0, 1] > th[0, 2]:
            out.append(th)
    th = np.array(out)
    inv = np.linalg.inv(th)
    area = np.abs(np.linalg.det(th))  # 심플렉스 넓이는 |det| 에 비례
    return th, inv, area


pools = {b: prior_pool(b) for b in (0.0, 5.0, 20.0)}

TH_GOOD = np.array([[0.75, 0.20, 0.05], [0.20, 0.55, 0.25], [0.05, 0.25, 0.70]]).T  # 열 m = 참 점수 m 일 때 판정 분포
TH_COMPRESS = np.array([[0.60, 0.35, 0.05], [0.25, 0.55, 0.20], [0.05, 0.50, 0.45]]).T  # 고득점을 2점으로 눌러 내는 판정자
TH_GOOD = TH_GOOD.copy(); TH_COMPRESS = TH_COMPRESS.copy()
# 위 정의의 행/열: np.array([...]).T 이므로 열 m 이 위 리스트의 m 번째 행


def make_candidates(kind, Kc):
    if kind == "separated":
        return rng.dirichlet(np.ones(M), size=Kc)
    if kind == "mixed":  # 양극화(1점·3점 위주) 후보와 중간(2점 위주) 후보가 섞임: 판정 평균이 순서를 뒤섞기 쉬운 구성
        h = Kc // 2
        return np.vstack([rng.dirichlet([0.3, 0.3, 0.3], size=h), rng.dirichlet([3, 6, 3], size=Kc - h)])
    # clustered: 기대 점수가 서로 가까운 후보들 (대부분 2점대에 몰림)
    base = np.array([0.2, 0.5, 0.3])
    p = base + 0.06 * rng.standard_normal((Kc, M))
    p = np.clip(p, 0.02, None)
    return p / p.sum(1, keepdims=True)


def run_B(kind, Th, Kc=8, nq=400, reps=100, Bdraw=40):
    cov = {"ignore": [], "b0": [], "b5": [], "b20": []}
    wid = {k: [] for k in cov}
    fallback = {k: 0 for k in ("b0", "b5", "b20")}
    spear = []
    posterior_means = {"b0": [], "b20": []}
    for _ in range(reps):
        pi = make_candidates(kind, Kc)
        gam = (Th @ pi.T).T  # (K, M)
        counts = np.array([rng.multinomial(nq, g) for g in gam])
        true_rank = rank_desc(pi @ w_score)
        gdraw = np.stack([[rng.dirichlet(c + 1.0) for c in counts] for _ in range(Bdraw)])  # (B,K,M) 표집 오차
        # 판정자 불확실성 무시: 판정 평균 점수의 순위
        c, w = interval_cov(gdraw @ w_score, true_rank)
        cov["ignore"].append(c.mean()); wid["ignore"].append(w.mean())
        spear.append(np.corrcoef(true_rank, rank_desc(counts @ w_score / nq))[0, 1])
        for b, key in ((0.0, "b0"), (5.0, "b5"), (20.0, "b20")):
            th, inv, area = pools[b]
            mu = np.empty((Bdraw, Kc))
            for i in range(Bdraw):
                p_all = np.einsum("pab,kb->pka", inv, gdraw[i])  # (P,K,M)  pi_k = Theta^-1 gamma_k
                ok = (p_all.min(axis=(1, 2)) >= 0)  # 모든 후보점이 판정자 삼각형 안
                wgt = np.where(ok, area ** (-Kc), 0.0)
                if wgt.sum() == 0:  # 둘러싸는 사전 표본이 없으면 위반이 가장 작은 것을 쓴다
                    j = np.argmax(p_all.min(axis=(1, 2)))
                    fallback[key] += 1
                else:
                    j = rng.choice(P, p=wgt / wgt.sum())
                mu[i] = np.clip(p_all[j], 0, None) @ w_score
            c, w = interval_cov(mu, true_rank)
            cov[key].append(c.mean()); wid[key].append(w.mean())
            if key in posterior_means:
                posterior_means[key].append(rank_desc(mu.mean(0)))
    agree = float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(posterior_means["b0"], posterior_means["b20"])]))
    return {
        "coverage": {k: float(np.mean(v)) for k, v in cov.items()},
        "mean_width_ranks": {k: float(np.mean(v)) for k, v in wid.items()},
        "fallback_frac_of_draws": {k: v / (reps * Bdraw) for k, v in fallback.items()},
        "spearman_judge_mean_vs_true": float(np.mean(spear)),
        "spearman_post_mean_rank_prior_b0_vs_b20": agree,
    }


TH_ASYM = np.array([[0.80, 0.19, 0.01], [0.10, 0.80, 0.10], [0.00, 0.50, 0.50]]).T  # 3점을 2점으로 자주 내리는 비대칭 판정자
resB = {}
resB["mixed|asym_judge"] = run_B("mixed", TH_ASYM)
for kind in ("separated", "clustered"):
    for name, Th in (("good_judge", TH_GOOD), ("compressing_judge", TH_COMPRESS)):
        resB[f"{kind}|{name}"] = run_B(kind, Th)
res["B_M3_strong_constancy_nonidentifiable"] = {
    "K": 8, "n_per_candidate": 400, "reps": 100, "posterior_draws": 40, "prior_pool": P, "results": resB,
    "note": ("사후 = 사전(Theta) x Area(Theta)^-K x 1[모든 후보점이 삼각형 안] (n->무한 근사: pi 에 균등 사전일 때 p(gamma|Theta) 는 삼각형 안에서 1/Area). "
             "표집 오차는 gamma 를 Dirichlet(counts+1) 로 뽑아 붙인 플러그인."),
}

# ======================================================================== C  (정답 일부가 있을 때)
def run_C(s, frac, R=400, n=1000):
    cov = {"naive": [], "ppi": [], "labeled_only": []}
    ci_hw = {k: [] for k in cov}
    rk = {k: [] for k in cov}
    rw = {k: [] for k in cov}
    for _ in range(R):
        d0 = np.clip(th0 + s * rng.standard_normal(K), 0.0, 0.5)
        Y = rng.random((K, n)) < pi_true[:, None]
        f = np.where(Y, rng.random((K, n)) < th1, rng.random((K, n)) < d0[:, None])
        nl = int(frac * n)
        lab = np.zeros(n, bool); lab[:nl] = True  # 라벨 부분집합 (질문은 무작위 순서라 앞 nl 개와 동일)
        naive = f.mean(1)
        se_n = np.sqrt(naive * (1 - naive) / n)
        ppi = f[:, ~lab].mean(1) + (Y[:, lab].astype(float) - f[:, lab]).mean(1)
        var_ppi = f[:, ~lab].var(1) / (n - nl) + (Y[:, lab].astype(float) - f[:, lab]).var(1) / nl
        lo_only = Y[:, lab].mean(1)
        se_lo = np.sqrt(np.maximum(lo_only * (1 - lo_only), 1e-4) / nl)
        for key, est, se in (("naive", naive, se_n), ("ppi", ppi, np.sqrt(var_ppi)), ("labeled_only", lo_only, se_lo)):
            cov[key].append(np.mean(np.abs(est - pi_true) <= 1.96 * se))  # 참 정확도의 95% 구간 포함
            ci_hw[key].append(np.mean(1.96 * se))
            draws = est + se * rng.standard_normal((400, K))
            c, w = interval_cov(draws, true_rank_A)
            rk[key].append(c.mean()); rw[key].append(w.mean())
    return {
        "acc_ci_coverage": {k: float(np.mean(v)) for k, v in cov.items()},
        "acc_ci_halfwidth": {k: float(np.mean(v)) for k, v in ci_hw.items()},
        "rank_interval_coverage": {k: float(np.mean(v)) for k, v in rk.items()},
        "rank_interval_width": {k: float(np.mean(v)) for k, v in rw.items()},
    }


resC = {}
for s in (0.0, 0.06):
    for frac in (0.05, 0.10):
        resC[f"s={s}|labeled={frac}"] = run_C(s, frac)
res["C_ppi_with_labels"] = {"K": K, "n": n, "table": resC,
                            "note": "naive = 판정 평균을 정확도로 읽은 구간(편향 무시). 라벨 5%는 질문 50개."}

json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
