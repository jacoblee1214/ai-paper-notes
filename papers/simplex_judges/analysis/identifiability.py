"""식별 가능성 정리(Theorem 1, 2, 4)를 numpy로 검산합니다. CPU, 수 초.

실행: python3 -I analysis/identifiability.py  -> identifiability_results.json
"""
import json
import os
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "identifiability_results.json")
rng = np.random.default_rng(20261207)
res = {}


def rank_order(x):
    return tuple(np.argsort(-np.asarray(x)))


# ---------------------------------------------------------------- Theorem 1(i)
# M=2, J=1, 강한 불변성(가정 1) + 가정 3(theta1 > theta0): gamma_k = theta0 + pi_k (theta1 - theta0)
n_trial, K = 5000, 6
ok = ok_flip = 0
viol = {0.0: 0, 0.02: 0, 0.05: 0, 0.10: 0}
for _ in range(n_trial):
    pi = rng.uniform(0, 1, K)
    th0 = rng.uniform(0, 0.6)
    th1 = rng.uniform(th0 + 1e-3, 1.0)
    g = th0 + pi * (th1 - th0)
    ok += rank_order(g) == rank_order(pi)
    # 가정 3 위반(label flipping): theta1 < theta0 이면 순서가 정확히 뒤집힘
    gf = th1 + pi * (th0 - th1)
    ok_flip += rank_order(gf) == rank_order(-pi)
    # 불변성 위반: 후보마다 (theta0, theta1)에 N(0, s^2) 잡음. 무한 표본이어도 순서가 깨지는 비율
    for s in viol:
        t0 = np.clip(th0 + s * rng.standard_normal(K), 0, 0.95)
        t1 = np.clip(th1 + s * rng.standard_normal(K), t0 + 1e-3, 1.0)
        gg = t0 + pi * (t1 - t0)
        viol[s] += rank_order(gg) != rank_order(pi)
res["thm1i"] = {
    "trials": n_trial, "K": K,
    "order_preserved_under_A1_A3": ok / n_trial,
    "order_reversed_when_A3_violated": ok_flip / n_trial,
    "frac_trials_order_broken_by_candidate_specific_noise_sd": {str(k): v / n_trial for k, v in viol.items()},
}

# ---------------------------------------------------------------- Theorem 1(ii)
# 두 판정자 = 후보 1, 2. 판정자 j 는 비자기 후보에 같은 (theta0_j, theta1_j). 관측: gamma^{(j)}_k, k != j.
def thm1ii_trial(K):
    pi = rng.uniform(0, 1, K)
    th0 = rng.uniform(0, 0.5, 2)
    th1 = th0 + rng.uniform(0.15, 0.5, 2)
    th1 = np.minimum(th1, 1.0)
    # gam[j][k]: 판정자 j 가 후보 k 에게 준 점수 분포 (자기 후보 k=j 는 관측에서 제외)
    gam = {j: th0[j] + pi * (th1[j] - th0[j]) for j in (0, 1)}
    # 복원: 핵심 후보 3, 4 (색인 2, 3) 를 기준
    c3, c4 = 2, 3
    r = np.empty(K)
    for k in range(2, K):
        r[k] = (gam[0][k] - gam[0][c3]) / (gam[0][c4] - gam[0][c3])  # 판정자 1 시각의 (pi_k-pi_3)/(pi_4-pi_3)
    r[0] = (gam[1][0] - gam[1][c3]) / (gam[1][c4] - gam[1][c3])  # 후보 1 은 판정자 2 시각
    r[1] = (gam[0][1] - gam[0][c3]) / (gam[0][c4] - gam[0][c3])  # 후보 2 는 판정자 1 시각
    sign = np.sign(pi[c4] - pi[c3])
    return rank_order(sign * r) == rank_order(pi)


res["thm1ii"] = {str(Kc): float(np.mean([thm1ii_trial(Kc) for _ in range(3000)])) for Kc in (4, 5, 8)}

# K=3 반례: 같은 관측, 뒤바뀐 pi_1, pi_2 순서
true = dict(pi=np.array([0.8, 0.7, 0.5]), th0=np.array([0.20, 0.10]), d=np.array([0.5, 0.6]))  # 판정자1=후보1, 판정자2=후보2
obs = {
    "g2_c1": true["th0"][1] + true["pi"][0] * true["d"][1], "g2_c3": true["th0"][1] + true["pi"][2] * true["d"][1],
    "g1_c2": true["th0"][0] + true["pi"][1] * true["d"][0], "g1_c3": true["th0"][0] + true["pi"][2] * true["d"][0],
}
alt = None
for _ in range(2_000_000):
    p = rng.uniform(0.02, 0.98, 3)
    if not (p[1] > p[0] > p[2]):  # 순서 뒤집기: 참은 pi1 > pi2 > pi3, 대안은 pi2 > pi1 > pi3
        continue
    d2 = (obs["g2_c1"] - obs["g2_c3"]) / (p[0] - p[2]); a2 = obs["g2_c3"] - p[2] * d2
    d1 = (obs["g1_c2"] - obs["g1_c3"]) / (p[1] - p[2]); a1 = obs["g1_c3"] - p[2] * d1
    if d1 > 0 and d2 > 0 and a1 >= 0 and a2 >= 0 and a1 + d1 <= 1 and a2 + d2 <= 1:
        alt = dict(pi=p.round(4).tolist(), th0=[round(a1, 4), round(a2, 4)], d=[round(d1, 4), round(d2, 4)])
        break
res["thm1ii_K3_counterexample"] = {
    "true": {k: v.tolist() for k, v in true.items()}, "observables": {k: round(float(v), 4) for k, v in obs.items()},
    "alternative_same_observables_flipped_order": alt,
}

# ---------------------------------------------------------------- Theorem 2 (M>=3) 구성 검산
def random_theta(M):
    """열이 확률벡터(열 m = 참 점수 m 일 때 판정 분포), 가정 3 (최저 점수 확률이 m 에 대해 감소) 만족."""
    while True:
        th = rng.dirichlet(np.ones(M) * 2.0, size=M).T  # 열마다 simplex
        if np.all(np.diff(th[0]) < -1e-3):
            return th


def thm2_trial(M, functional):
    th = random_theta(M)
    w = functional
    # a: 1^T a = 0 이고 w^T a = 0
    A = np.vstack([np.ones(M), w])
    _, _, vt = np.linalg.svd(A)
    a = vt[-1] * 1.0  # 영공간의 한 방향 (M>=3)
    eps = 0.05
    pibar = np.ones(M) / M
    p1, p2 = pibar + eps * a / 2, pibar - eps * a / 2
    if p1.min() < 0 or p2.min() < 0:
        return None
    g1, g2 = th @ p1, th @ p2
    u = np.linalg.solve(th.T, w)
    ubar = u.mean()
    Delta = np.outer(u - ubar, a)
    out = {}
    h = 1e-6
    for sign in (+1, -1):
        th2 = th + sign * h * Delta
        if th2.min() < 0 or not np.all(np.diff(th2[0]) < 0):
            return None
        q1, q2 = np.linalg.solve(th2, g1), np.linalg.solve(th2, g2)
        if min(q1.min(), q2.min()) < 0:
            return None
        out[sign] = float(w @ (q1 - q2))
    base = float(w @ (p1 - p2))
    deriv_formula = -eps * float(a @ a) * float(((u - ubar) ** 2).sum())
    deriv_num = (out[+1] - out[-1]) / (2 * h)
    return dict(base=base, plus=out[+1], minus=out[-1], flips=(out[+1] * out[-1] < 0),
                deriv_rel_err=abs(deriv_num - deriv_formula) / abs(deriv_formula))


def run_thm2(M, w, label):
    trials = [thm2_trial(M, w) for _ in range(800)]
    trials = [t for t in trials if t]
    return {
        "label": label, "M": M, "valid_trials": len(trials),
        "tie_at_h0_max_abs": max(abs(t["base"]) for t in trials),
        "frac_opposite_signs_at_plus_minus_h": float(np.mean([t["flips"] for t in trials])),
        "median_rel_err_derivative_formula": float(np.median([t["deriv_rel_err"] for t in trials])),
        "p99_rel_err_derivative_formula": float(np.percentile([t["deriv_rel_err"] for t in trials], 99)),
    }


res["thm2"] = [
    run_thm2(3, np.array([0.0, 1.0, 2.0]), "기대 점수, M=3"),
    run_thm2(3, np.array([1.0, 0.0, 0.0]), "최저 점수 유병률 pi_1 순위, M=3"),
    run_thm2(4, np.arange(4.0), "기대 점수, M=4"),
    run_thm2(5, np.arange(5.0), "기대 점수, M=5"),
]
# M=2: 1^T a = 0, w^T a = 0 을 동시에 만족하는 a 의 차원 = M-2 = 0
for M in (2, 3, 4, 5):
    A = np.vstack([np.ones(M), np.arange(M, dtype=float)])
    res.setdefault("null_dim", {})[str(M)] = int(M - np.linalg.matrix_rank(A))

# ---------------------------------------------------------------- Theorem 4 필요충분 조건 점검
# 후보 l (상위), l+1 (하위): 혼동 행렬 (theta1 = Pr(Ŝ=2|S=1), theta2 = Pr(Ŝ=2|S=2))
def preserved_bruteforce(t1a, t2a, t1b, t2b, grid=41):
    xs = np.unique(np.concatenate([np.linspace(0, 1, grid), [1e-9, 1 - 1e-9]]))
    for pa in xs:
        for pb in xs:
            if pa > pb + 1e-12 or (pa > pb and pb in (0.0, 1 - 1e-9)):
                # a 가 참 순위상 위(pi_a > pi_b)인데 gamma_a <= gamma_b 인 점이 있으면 보존 실패
                ga = t1a * (1 - pa) + t2a * pa
                gb = t1b * (1 - pb) + t2b * pb
                if ga <= gb + 1e-12:
                    return False
    return True


def cond_paper(t1a, t2a, t1b, t2b):
    c9 = t2a > t1b
    c10 = (t1a > t1b) or (abs(t1a - t1b) < 1e-12 and t2a > t1a)
    c11 = (t2a > t2b) or (abs(t2a - t2b) < 1e-12 and t2b > t1b)
    return c9 and c10 and c11


def cond_vertex(t1a, t2a, t1b, t2b):
    # g 가 선형이므로 세 꼭짓점 (0,0),(1,0),(1,1) 의 값이 모두 >=0 이고 하나라도 >0 이면 열린 삼각형 안에서 g>0
    g = [t1a - t1b, t2a - t1b, t2a - t2b]
    return min(g) >= -1e-12 and max(g) > 1e-12


n_cmp = n_dis_paper = n_dis_vertex = n_viol9_only = n_A3 = 0
for _ in range(3000):
    t1a, t1b = rng.uniform(0, 1, 2)
    t2a, t2b = rng.uniform(0, 1, 2)
    # 후보 안의 가정 3 (theta2 > theta1) 을 선택적으로 요구한 부분집합도 센다
    bf = preserved_bruteforce(t1a, t2a, t1b, t2b)
    n_cmp += 1
    n_dis_paper += cond_paper(t1a, t2a, t1b, t2b) != bf
    n_dis_vertex += cond_vertex(t1a, t2a, t1b, t2b) != bf
    if t2a > t1a and t2b > t1b:
        n_A3 += 1
        c9 = t2a > t1b
        if (not c9) and ((t1a >= t1b) and (t2a >= t2b)):
            n_viol9_only += 1
res["thm4"] = {
    "random_confusion_pairs": n_cmp,
    "disagree_paper_conditions_vs_bruteforce": n_dis_paper,
    "disagree_vertex_conditions_vs_bruteforce": n_dis_vertex,
    "pairs_with_A3_per_candidate": n_A3,
    "A3_pairs_where_cond9_fails_but_10_11_hold": n_viol9_only,
    "note": "무작위 쌍에서는 등호 경계가 측도 0 이라 두 조건 모두 일치. (9)는 후보별 가정 3 아래 (10)의 귀결이라 중복.",
}

# ---------------------------------------------------------------- 판정자 J>=2 (강한 불변성) 에서도 같은 모호성이 남는가
# 모호성 군: 1^T A = 1^T 인 가역 A.  pi' = A pi,  Theta'^{(j)} = Theta^{(j)} A^{-1}  은 모든 판정자의 gamma = Theta pi 를 그대로 둔다.
def thmJ_trial(M, J, h=1e-4):
    w = np.arange(M, dtype=float)
    ths = [random_theta(M) for _ in range(J)]
    _, _, vt = np.linalg.svd(np.vstack([np.ones(M), w]))
    a = vt[-1]
    eps = 0.05
    p1, p2 = np.ones(M) / M + eps * a / 2, np.ones(M) / M - eps * a / 2
    if p1.min() < 0 or p2.min() < 0:
        return None
    R = rng.standard_normal((M, M))
    B = R - R.mean(axis=0, keepdims=True)  # 열 합 0
    out = []
    for sgn in (+1, -1):
        A = np.eye(M) + sgn * h * B
        Ai = np.linalg.inv(A)
        q1, q2 = A @ p1, A @ p2
        t2 = [t @ Ai for t in ths]
        if min(q1.min(), q2.min()) < 0 or any(x.min() < 0 for x in t2) or any(not np.all(np.diff(x[0]) < 0) for x in t2):
            return None
        same = max(np.abs(t2[j] @ q1 - ths[j] @ p1).max() for j in range(J))
        colsum = max(np.abs(x.sum(axis=0) - 1).max() for x in t2)
        out.append((float(w @ (q1 - q2)), same, colsum))
    return dict(flip=out[0][0] * out[1][0] < 0, same_gamma_err=max(out[0][1], out[1][1]), colsum_err=max(out[0][2], out[1][2]))


resJ = {}
for J in (2, 3, 5):
    tr = [thmJ_trial(3, J) for _ in range(600)]
    tr = [t for t in tr if t]
    resJ[str(J)] = {"valid": len(tr), "frac_flip": float(np.mean([t["flip"] for t in tr])),
                    "max_gamma_change": max(t["same_gamma_err"] for t in tr), "max_colsum_err": max(t["colsum_err"] for t in tr)}
res["thm2_multi_judge_ambiguity_group"] = resJ

# ---------------------------------------------------------------- 식 (1) 넓이 비와 정리 3 (증강 심플렉스의 높이)
def area_tri(P):  # P: 3개 점 (각 3차원 확률벡터). 앞 두 좌표로 사영한 평면 넓이 (모든 점이 합 1이므로 넓이 비는 보존)
    a, b, c = P
    return 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))


eq1_err = height_err = 0.0
for _ in range(2000):
    th = random_theta(3)
    pi = rng.dirichlet(np.ones(3))
    g = th @ pi
    cols = [th[:, m] for m in range(3)]
    r = area_tri([g, cols[1], cols[2]]) / area_tri(cols)
    eq1_err = max(eq1_err, abs(r - pi[0]))
    # 높이: 꼭짓점 (theta_m, m) 을 지나는 평면에서 gamma 의 높이 = pi . (1,2,3)
    X = np.array([[cols[m][0], cols[m][1], 1.0] for m in range(3)])
    coef = np.linalg.solve(X, np.array([1.0, 2.0, 3.0]))
    height = coef @ np.array([g[0], g[1], 1.0])
    height_err = max(height_err, abs(height - pi @ np.array([1.0, 2.0, 3.0])))
res["eq1_and_thm3"] = {"max_abs_err_area_ratio_vs_pi1": eq1_err, "max_abs_err_height_vs_expected_score": height_err, "trials": 2000}

_c = lambda o: o.item() if hasattr(o, "item") else str(o)
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1, default=_c)
print(json.dumps(res, ensure_ascii=False, indent=1, default=_c))
