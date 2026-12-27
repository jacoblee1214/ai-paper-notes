"""Why Transformers Need Adam (arXiv:2402.16788) 검산: 닫힌 식과 고정 입력의 선형대수만 쓴다.
학습, 모델의 Hessian 계산, 무작위 표집(몬테카를로)은 하지 않는다. 시작점과 직교 행렬은 모두 명시한 고정 값이다.
실행: OMP_NUM_THREADS=1 python3 analysis/hessian_checks.py  (numpy, 수 초) -> hessian_checks_results.json
"""
import json
import math
import os
from itertools import combinations

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}


# ---------------------------------------------------------------- §1 명제 1 (GD 하한)
def prop1():
    res = {}
    for kappa in (10.0, 5000.0):
        mu, L = 1.0, kappa
        q = (kappa - 1) / (kappa + 1)  # 논문 식 (5)의 계수 1 - 2/(kappa+1)
        w0 = np.array([math.sqrt(mu / L), math.sqrt(L / mu)])  # 증명의 시작점
        lam = np.array([L, mu])

        def loss(t, eta):
            return 0.5 * float(np.sum(lam * (1 - eta * lam) ** (2 * t) * w0**2))

        eta_star = 2 / (L + mu)
        ratios = {t: loss(t + 1, eta_star) / loss(t, eta_star) for t in (1, 10, 1000)}
        # 증명 (11)은 |1-eta*L|^t (지수 t)로 적었다. 올바른 지수는 2t. 두 판의 한 스텝 비를 비교
        g_paper = lambda t, eta: 0.5 * float(np.sum(lam * np.abs(1 - eta * lam) ** t * w0**2))
        ratio_paper = g_paper(11, eta_star) / g_paper(10, eta_star)
        # t별 최소 손실의 eta (격자, 지수 2t): 2/(L+mu)와 같은가
        grid = np.linspace(0.2 * eta_star, 1.8 * eta_star, 200001)
        argmins = {}
        for t in (1, 5, 50, 500):
            vals = 0.5 * (L * (1 - grid * L) ** (2 * t) * w0[0] ** 2 + mu * (1 - grid * mu) ** (2 * t) * w0[1] ** 2)
            argmins[t] = float(grid[int(np.argmin(vals))] / eta_star)
        # 모든 eta에 대해 한 스텝 비가 q 이상인가? (논문 식 5의 문자 그대로의 해석)
        etas = np.linspace(0.05 * eta_star, 1.95 * eta_star, 4001)
        viol = 0
        for e in etas:
            for t in (50,):
                if loss(t + 1, e) / loss(t, e) < q - 1e-15:
                    viol += 1
        res[str(int(kappa))] = {
            "q_paper_eq5": q,
            "q_squared": q * q,
            "exact_step_ratio_at_eta_star": ratios,
            "step_ratio_with_paper_exponent_t": ratio_paper,
            "argmin_eta_over_eta_star_by_t": argmins,
            "etas_with_step_ratio_below_q_at_t50": viol,
            "etas_tested": int(len(etas)),
            "iterations_to_1e-6_GD_exact": math.log(1e-6) / (2 * math.log(q)),
            "iterations_to_1e-6_if_ratio_q": math.log(1e-6) / math.log(q),
        }
    return res


# ---------------------------------------------------------------- §2 사례 1-4와 정리 1
def householder(u):
    u = np.array(u, float)
    return np.eye(len(u)) - 2 * np.outer(u, u) / (u @ u)


Q_FIXED = [
    householder([1, 2, 3]) @ householder([2, -1, 1]),
    householder([3, 1, -2]) @ householder([1, 1, 4]),
    householder([-1, 2, 2]) @ householder([5, 1, 1]),
]
LAM3 = [[1, 2, 3], [99, 100, 101], [4998, 4999, 5000]]
LAM4 = [[1, 99, 4998], [2, 100, 4999], [3, 101, 5000]]


def build(lams, Qs):
    d = sum(len(l) for l in lams)
    H = np.zeros((d, d))
    off = 0
    blocks = []
    for Q, l in zip(Qs, lams):
        n = len(l)
        Hl = Q @ np.diag(l) @ Q.T
        H[off : off + n, off : off + n] = Hl
        blocks.append((off, off + n))
        off += n
    return H, blocks


W0S = [np.array([math.sin(k * (i + 1)) + 0.1 for i in range(9)]) for k in (1, 2, 3, 4, 5, 6)]


def adam_stats(H, blocks, w0):
    g = H @ w0
    D = np.abs(g)  # D^0 = diag(|grad L(w0)|), beta2 = 1, eps = 0
    Dm = 1 / np.sqrt(D)
    Hhat = (Dm[:, None] * H) * Dm[None, :]
    ev = np.linalg.eigvalsh(Hhat)
    kappa_hat = ev[-1] / ev[0]
    eta_opt = 2 / (ev[-1] + ev[0])  # D^-1 H와 닮은 행렬이라 고유값 같음
    rho = (kappa_hat - 1) / (kappa_hat + 1)
    # 정리 1의 양
    lam_l1 = []
    kl = []
    for a, b in blocks:
        e = np.linalg.eigvalsh(H[a:b, a:b])
        lam_l1.append(e[-1])
        kl.append(e[-1] / e[0])
    C1 = [np.min(np.abs(g[a:b])) / lam_l1[i] for i, (a, b) in enumerate(blocks)]
    C2 = [np.max(np.abs(g[a:b])) / lam_l1[i] for i, (a, b) in enumerate(blocks)]
    r = (max(C2) ** 2) / (min(C1) ** 2)  # 식 (7)
    eta_thm = min(C1)
    # 정확한 한 스텝 최악 비율: sup_w L(w')/L(w) = ||H^{1/2}(I - eta D^-1 H)H^{-1/2}||_2^2
    def worst(eta):
        M = np.eye(len(g)) - eta * (H / D[:, None])
        w, V = np.linalg.eigh(H)
        Hh = V @ np.diag(np.sqrt(w)) @ V.T
        Hih = V @ np.diag(1 / np.sqrt(w)) @ V.T
        return float(np.linalg.norm(Hh @ M @ Hih, 2) ** 2)

    bound = 1 - 1 / (r * max(kl))
    return {
        "kappa_hat_precond": float(kappa_hat),
        "asymptotic_loss_rate_best_eta": float(rho**2),
        "iters_to_1e-6_best_eta": float(math.log(1e-6) / (2 * math.log(rho))),
        "r": float(r),
        "max_block_kappa": float(max(kl)),
        "thm1_rate_bound": float(bound),
        "thm1_worst_step_ratio_at_eta_thm": worst(eta_thm),
        "thm1_holds": bool(worst(eta_thm) <= bound + 1e-12),
        "thm1_iters_to_1e-6_bound": float(math.log(1e-6) / math.log(bound)) if bound < 1 else None,
    }


def cases():
    res = {}
    H3, b3 = build(LAM3, Q_FIXED)
    H4, b4 = build(LAM4, Q_FIXED)
    for name, H, b in (("case3", H3, b3), ("case4", H4, b4)):
        ev = np.linalg.eigvalsh(H)
        q = (ev[-1] - ev[0]) / (ev[-1] + ev[0])
        res[name] = {
            "kappa": float(ev[-1] / ev[0]),
            "block_kappas": [float(np.linalg.cond(H[a:b_, a:b_])) for a, b_ in b],
            "GD_best_eta_loss_rate": float(q**2),
            "GD_iters_to_1e-6": float(math.log(1e-6) / (2 * math.log(q))),
            "adam_beta2_1": [adam_stats(H, b, w) for w in W0S],
        }
    # 두 사례의 전체 고유값이 같은가
    e3 = np.linalg.eigvalsh(H3)
    e4 = np.linalg.eigvalsh(H4)
    res["same_full_spectrum"] = bool(np.allclose(e3, e4, rtol=1e-9))
    res["max_eig_diff"] = float(np.max(np.abs(e3 - e4)))
    # 논문 본문의 계산: r <= 1000 이고 max kappa_l ~ 1 이면 5배. 정확한 최대 kappa_l로 다시
    kl3 = [3 / 1, 101 / 99, 5000 / 4998]
    res["claim_5x"] = {
        "block_kappas_exact": kl3,
        "kappa_over_(1000*max_kl)": 5000 / (1000 * max(kl3)),
        "r_threshold_for_beating_GD": 5000 / max(kl3),
        "paper_precond_kappas_7.09_18.98_18.76_times_kl": [7.09 * kl3[0], 18.98 * kl3[1], 18.76 * kl3[2]],
    }
    # 문자 그대로 Q가 i.i.d. 가우스(비직교)이면 스펙트럼이 Lambda와 다르다: 명시한 비직교 Q 세 개
    nonorth = [
        np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0], [1.0, 0.0, 1.0]]),
        np.array([[0.5, -1.2, 0.3], [1.1, 0.4, -0.8], [-0.7, 0.9, 1.6]]),
        np.array([[1.5, 0.2, -0.4], [-0.3, 0.8, 1.2], [0.9, -1.4, 0.6]]),
    ]
    lit = []
    for Qn in nonorth:
        e_blocks = [np.sort(np.linalg.eigvalsh(Qn @ np.diag(l) @ Qn.T)) for l in LAM3]
        lit.append(
            {
                "cond_Q": float(np.linalg.cond(Qn)),
                "block_eigs": [e.tolist() for e in e_blocks],
                "global_kappa": float(max(e[-1] for e in e_blocks) / min(e[0] for e in e_blocks)),
            }
        )
    res["literal_gaussian_Q_counterexamples_case3"] = lit
    return res


# ---------------------------------------------------------------- §3 JS 거리의 민감도
def js_distance(p, q):
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = (a > 1e-300) & (b > 1e-300)
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    return math.sqrt(max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m)))


def smoothed(eigs, grid, sigma):
    d = np.zeros_like(grid)
    for e in eigs:
        d += np.exp(-((grid - e) ** 2) / (2 * sigma**2))
    return d


def js_sensitivity():
    res = {"sqrt_ln2_upper_bound": math.sqrt(math.log(2))}
    for sigma in (0.3, 1.0, 3.0, 10.0, 30.0):
        step = sigma / 8
        grid = np.arange(-6 * sigma, 5000 + 6 * sigma, step)
        row = {}
        for name, lams in (("case3", LAM3), ("case4", LAM4)):
            dens = [smoothed(l, grid, sigma) for l in lams]
            row[name] = float(np.mean([js_distance(dens[i], dens[j]) for i, j in combinations(range(3), 2)]))
        res[f"sigma_{sigma}"] = row
    return res


# ---------------------------------------------------------------- §4 표 1, 표 3, 비용 산술
def table_checks():
    t1 = {"ResNet18": 0.10, "VGG16": 0.09, "GPT2_pretrained": 18.84, "MLP_mixer": 34.90, "BERT": 53.38, "GPT2": 83.23, "ViT_base": 286.41}
    cnn = ["ResNet18", "VGG16"]
    others = [k for k in t1 if k not in cnn]
    # 정확 순열 검정: CNN 2개가 가장 작은 2개일 확률 (모든 7C2 = 21 분할)
    vals = list(t1.values())
    names = list(t1)
    obs = np.mean([t1[k] for k in others]) - np.mean([t1[k] for k in cnn])
    cnt = 0
    tot = 0
    for idx in combinations(range(7), 2):
        a = [vals[i] for i in idx]
        b = [vals[i] for i in range(7) if i not in idx]
        diff = np.mean(b) - np.mean(a)
        tot += 1
        cnt += diff >= obs - 1e-12
    # 순위합(Mann-Whitney U) 단측 p
    ranks = {n: r for r, n in enumerate(sorted(names, key=lambda n: t1[n]), 1)}
    # Table 3 (간이 SLQ) 대 Table 1 (원본)
    t3 = {"BERT": 98.8344, "ResNet18": 0.3569}
    res = {
        "table1": t1,
        "n_models": 7,
        "perm_test_one_sided_p_cnn_lowest": cnt / tot,
        "perm_test_min_possible_one_sided_p": 1 / math.comb(7, 2),
        "ratio_BERT_over_ResNet18_table1": t1["BERT"] / t1["ResNet18"],
        "ratio_BERT_over_ResNet18_table3_simplified": t3["BERT"] / t3["ResNet18"],
        "table3_vs_table1_BERT": t3["BERT"] / t1["BERT"],
        "table3_vs_table1_ResNet18": t3["ResNet18"] / t1["ResNet18"],
        "table3_time_ratio_BERT": 20 / (4 * 3600),
        "table3_time_ratio_ResNet18": 65 / (87.5 * 3600),
        "GPT2_scratch_over_pretrained": t1["GPT2"] / t1["GPT2_pretrained"],
        "ViT_over_GPT2": t1["ViT_base"] / t1["GPT2"],
        "max_standard_js_distance_natural_log": math.sqrt(math.log(2)),
        "max_standard_js_distance_base2": 1.0,
        "n_values_above_standard_bound": int(sum(v > 1.0 for v in t1.values())),
    }
    # SLQ 비용: 논문 부록 D.1
    res["slq_cost"] = {
        "one_Hv_gpu_days_8xA100": 9,
        "min_Hv_queries_m_times_nv": 100 * 10,
        "total_days_8xA100": 9 * 100 * 10,
        "gpt2_tokens_B": 9,
    }
    # 간이 SLQ가 줄인 양: numv 10->1, m 100->10, 블록 50%, 배치 1024->32
    res["simplified_slq_reduction_factor_hvp_count"] = (10 * 100) / (1 * 10)
    res["simplified_slq_reduction_factor_batch"] = 1024 / 32
    res["simplified_slq_reduction_factor_blocks"] = 2
    return res


OUT["prop1_GD_lower_bound"] = prop1()
OUT["cases_theorem1"] = cases()
OUT["js_sigma_sensitivity"] = js_sensitivity()
OUT["tables"] = table_checks()
json.dump(OUT, open(os.path.join(HERE, "hessian_checks_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(OUT, indent=1, ensure_ascii=False)[:9000])
