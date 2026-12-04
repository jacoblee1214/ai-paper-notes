"""공개 궤적(historical_trajectories) 4개로 pass^k, 분산, 모델 비교, 논문 표의 표본 오차를 재계산한다.

입력: ../data/*.json (sierra-research/tau-bench의 historical_trajectories, 각 50 MB 이하)
출력: recompute_results.json
실행: python3 -I recompute.py   (numpy, scipy 사용. 부트스트랩 포함 수 초, 메모리 수십 MB)

모델 호출이나 에이전트 실행은 없다. 입력은 이미 저장된 궤적의 reward뿐이다.
"""
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
from scipy.special import comb as scomb

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
RNG = np.random.default_rng(20261205)
B_BOOT = 4000

FILES = {
    "gpt-4o": {"retail": "gpt-4o-retail.json", "airline": "gpt-4o-airline.json"},
    "sonnet-3.5-new": {"retail": "sonnet-35-new-retail.json", "airline": "sonnet-35-new-airline.json"},
}
# 저장소 README의 리더보드(Pass^1..4)
README_LB = {
    ("gpt-4o", "airline"): [0.420, 0.273, 0.220, 0.200],
    ("gpt-4o", "retail"): [0.604, 0.491, 0.430, 0.383],
    ("sonnet-3.5-new", "airline"): [0.460, 0.326, 0.263, 0.225],
    ("sonnet-3.5-new", "retail"): [0.692, 0.576, 0.509, 0.462],
}
# 논문 표 2 (pass^1, %) 와 표 3
TABLE2 = {
    "gpt-4o": (61.2, 35.2), "gpt-4-turbo": (57.7, 32.4), "gpt-4-32k": (56.5, 33.0),
    "gpt-3.5-turbo": (20.0, 10.8), "claude-3-opus": (44.2, 34.7), "claude-3-sonnet": (26.3, 27.6),
    "claude-3-haiku": (19.0, 14.4), "gemini-1.5-pro": (21.7, 14.0), "gemini-1.5-flash": (17.4, 26.0),
    "mistral-large": (30.7, 22.4), "mixtral-8x22b": (17.7, 31.6), "meta-llama-3-70B": (14.8, 14.4),
}
N_TASKS = {"retail": 115, "airline": 50}


def load(path):
    d = json.loads(Path(path).read_text())
    by = defaultdict(dict)
    for x in d:
        by[x["task_id"]][x["trial"]] = int(round(x["reward"]))
    tids = sorted(by)
    trials = sorted(next(iter(by.values())))
    R = np.array([[by[t][j] for j in trials] for t in tids])  # (T, n)
    return tids, R


def hat(c, n, k):
    return scomb(c, k) / scomb(n, k)


def passhat_task(R, k):
    n = R.shape[1]
    return hat(R.sum(1), n, k)


def passat_task(R, k):
    n = R.shape[1]
    c = R.sum(1)
    return 1 - scomb(n - c, k) / scomb(n, k)


def var_hat_grid(n, k, p):
    """닫힌 식 Var[C(c,k)/C(n,k)] (p는 배열)."""
    tot = np.zeros_like(p)
    for j in range(k + 1):
        if n - k < k - j:
            continue
        w = comb(k, j) * comb(n - k, k - j) / comb(n, k)
        tot = tot + w * p ** (2 * k - j)
    return tot - p ** (2 * k)


GRID = np.linspace(0, 1, 101)


def npmle(c, n, iters=800):
    """과제별 성공 확률 p_t의 분포를 격자 위 NPMLE(EM)로 추정한다."""
    from scipy.stats import binom
    L = binom.pmf(c[:, None], n, GRID[None, :])  # (T, G)
    w = np.full(len(GRID), 1 / len(GRID))
    for _ in range(iters):
        post = L * w
        post /= post.sum(1, keepdims=True)
        w = post.mean(0)
    post = L * w
    post /= post.sum(1, keepdims=True)
    return w, post


def boot_ci(x, stat, B=B_BOOT, rng=RNG):
    T = len(x)
    idx = rng.integers(0, T, size=(B, T))
    vals = np.array([stat(x[i]) for i in idx])
    return vals


def main():
    out = {"readme_leaderboard_check": {}, "passk_curves": {}, "variance": {}, "extrapolation": {},
           "heterogeneity": {}, "model_comparison": {}, "table2_forensics": {}}
    D = {}
    for m, dd in FILES.items():
        for dom, f in dd.items():
            tids, R = load(DATA / f)
            D[(m, dom)] = (tids, R)
            out["heterogeneity"][f"{m}/{dom}"] = {}

    # 1) README 리더보드 재계산 + pass^k 곡선(+ 과제 부트스트랩 95% 구간) + pass@k
    for (m, dom), (tids, R) in D.items():
        T, n = R.shape
        res = {"T": T, "n": n}
        pk = {}
        for k in range(1, n + 1):
            h = passhat_task(R, k)
            a = passat_task(R, k)
            bs = np.array([h[i].mean() for i in RNG.integers(0, T, size=(B_BOOT, T))])
            pk[str(k)] = {"pass_hat": float(h.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                          "se_boot": float(bs.std(ddof=1)), "pass_at": float(a.mean())}
        res["curve"] = pk
        out["passk_curves"][f"{m}/{dom}"] = res
        rl = README_LB[(m, dom)]
        mine = [round(pk[str(k)]["pass_hat"], 3) for k in range(1, 5)]
        out["readme_leaderboard_check"][f"{m}/{dom}"] = {"readme": rl, "recomputed": mine,
                                                         "max_abs_diff": float(max(abs(a - b) for a, b in zip(rl, mine)))}

    # 2) 분산: 과제 부트스트랩 SE(총) vs 시행 잡음만(경험적 베이즈) vs 과제 표집 몫, 과제당 시행 수 n 변화
    for (m, dom), (tids, R) in D.items():
        T, n = R.shape
        c = R.sum(1)
        w, post = npmle(c, n)
        rows = {}
        for k in range(1, n + 1):
            h = passhat_task(R, k)
            se_tot = float(np.std([h[i].mean() for i in RNG.integers(0, T, size=(B_BOOT, T))], ddof=1))
            v_trial = (post * var_hat_grid(n, k, GRID)[None, :]).sum(1)  # 과제별 E[Var | c_t]
            se_trial = float(np.sqrt(v_trial.sum()) / T)
            rows[str(k)] = {"se_total_boot": se_tot, "se_trial_noise_EB": se_trial,
                            "trial_share_of_var": float(se_trial**2 / se_tot**2)}
        out["variance"][f"{m}/{dom}"] = rows

        # n을 바꿨을 때(같은 p 분포 w 가정) 기대 SE: 과제 표집 + 시행 잡음 (모집단 모형)
        pk = lambda k: float((w * GRID**k).sum())
        proj = {}
        for n2 in (3, 4, 8, 16, 32):
            r2 = {}
            for k in (1, 2, 4, 8):
                if k > n2:
                    continue
                # Var(mean_t Hhat_t) = (1/T) [Var_p(p^k) + E_p Var(Hhat|p)]
                vp = float((w * GRID ** (2 * k)).sum() - pk(k) ** 2)
                vt = float((w * var_hat_grid(n2, k, GRID)).sum())
                r2[str(k)] = {"pass_hat_k_EB": pk(k), "se": float(np.sqrt((vp + vt) / T)),
                              "se_floor_n_inf": float(np.sqrt(vp / T))}
            proj[str(n2)] = r2
        out["variance"][f"{m}/{dom}"]["_projection_by_n"] = proj

    # 3) pass^8 외삽: n=4 자료에서 NPMLE로 k=8을 추정하고, n=8 자료(sonnet)로 외삽을 검증
    for (m, dom), (tids, R) in D.items():
        T, n = R.shape
        sub_sets = {"all": R}
        if n == 8:
            sub_sets = {"first4": R[:, :4], "last4": R[:, 4:], "all8": R}
        for name, Rs in sub_sets.items():
            n_s = Rs.shape[1]
            c = Rs.sum(1)

            def stat(cc):
                w_, _ = npmle(cc, n_s, iters=300)
                return [float((w_ * GRID**k).sum()) for k in (1, 2, 4, 8, 16)]
            w0, _ = npmle(c, n_s)
            est = [float((w0 * GRID**k).sum()) for k in (1, 2, 4, 8, 16)]
            idx = RNG.integers(0, T, size=(300, T))
            bs = np.array([stat(c[i]) for i in idx])
            res = {"n": n_s, "k": [1, 2, 4, 8, 16], "est": est,
                   "ci90": [[float(np.percentile(bs[:, j], 5)), float(np.percentile(bs[:, j], 95))] for j in range(5)]}
            if n_s >= 8:
                h8 = passhat_task(Rs, 8)
                bs8 = np.array([h8[i].mean() for i in RNG.integers(0, T, size=(B_BOOT, T))])
                res["direct_pass_hat_8"] = float(h8.mean())
                res["direct_ci90"] = [float(np.percentile(bs8, 5)), float(np.percentile(bs8, 95))]
            out["extrapolation"][f"{m}/{dom}/{name}"] = res

    # 4) 이질성: 과제별 c/n 분포, 항상 실패/항상 성공/섞인 과제, 시행 간 분산 몫
    for (m, dom), (tids, R) in D.items():
        T, n = R.shape
        c = R.sum(1)
        pbar = c.sum() / (T * n)
        within = float((c * (n - c) / (n * (n - 1))).mean())  # E[p_t(1-p_t)] 불편 추정
        total = pbar * (1 - pbar)
        out["heterogeneity"][f"{m}/{dom}"] = {
            "T": T, "n": n, "pass1": float(pbar),
            "tasks_never_solved": int((c == 0).sum()), "tasks_always_solved": int((c == n).sum()),
            "tasks_mixed": int(((c > 0) & (c < n)).sum()),
            "within_task_var_share_of_single_trial": float(within / total),
            "c_hist": {str(i): int((c == i).sum()) for i in range(n + 1)},
        }
    # 두 모델 모두 전부 실패한 과제
    for dom in ("retail", "airline"):
        a = D[("gpt-4o", dom)][1].sum(1) == 0
        b = D[("sonnet-3.5-new", dom)][1].sum(1) == 0
        out["heterogeneity"][f"both_never_solved/{dom}"] = {
            "gpt4o_zero": int(a.sum()), "sonnet_zero": int(b.sum()), "both_zero": int((a & b).sum()),
            "task_ids_both_zero": [int(D[("gpt-4o", dom)][0][i]) for i in np.where(a & b)[0]]}

    # 5) 모델 비교: sonnet-3.5-new 대 gpt-4o, 같은 과제 짝 부트스트랩, k=1,2,4, Holm (6개)
    tests = []
    for dom in ("retail", "airline"):
        Ra = D[("sonnet-3.5-new", dom)][1]
        Rb = D[("gpt-4o", dom)][1]
        T = Ra.shape[0]
        for k in (1, 2, 4):
            ha, hb = passhat_task(Ra, k), passhat_task(Rb, k)
            d = ha - hb
            idx = RNG.integers(0, T, size=(20000, T))
            bs = d[idx].mean(1)
            p = 2 * min((np.sum(bs <= 0) + 1) / (len(bs) + 1), (np.sum(bs >= 0) + 1) / (len(bs) + 1))
            tests.append({"domain": dom, "k": k, "diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                          "p_boot": float(min(p, 1.0)),
                          "tasks_a_better": int((d > 0).sum()), "tasks_b_better": int((d < 0).sum()), "tasks_tied": int((d == 0).sum())})
    order = np.argsort([t["p_boot"] for t in tests])
    m_ = len(tests)
    run = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m_ - rank) * tests[i]["p_boot"])
        run = max(run, adj)
        tests[i]["p_holm"] = float(run)
    out["model_comparison"] = {"a": "sonnet-3.5-new", "b": "gpt-4o", "tests": tests,
                               "caveat": "사용자 시뮬레이터 모델과 실행 시점이 두 실행에서 같은지 파일에 기록돼 있지 않다. 짝은 같은 과제(115, 50)다."}

    # 6) 논문 표 2 포렌식: 값이 T*n 격자에 맞는 시행 수 n, 그리고 셀별 SE와 이웃 비교
    rho = {}
    for dom in ("retail", "airline"):
        vals = []
        for m in ("gpt-4o", "sonnet-3.5-new"):
            tids, R = D[(m, dom)]
            h = passhat_task(R, 1)
            pb = h.mean()
            vals.append(h.var(ddof=1) / (pb * (1 - pb)))
        rho[dom] = float(np.mean(vals))
    out["table2_forensics"]["rho_var_ratio"] = rho
    cells = {}
    for model, (r, a) in TABLE2.items():
        row = {}
        for dom, v in (("retail", r), ("airline", a)):
            T = N_TASKS[dom]
            ns = [n for n in range(1, 21) if abs(round(round(v / 100 * T * n) / (T * n) * 100, 1) - v) < 1e-9]
            p = v / 100
            se = float(np.sqrt(p * (1 - p) * rho[dom] / T))
            row[dom] = {"value": v, "n_consistent": ns[:8], "se_pass1": se, "wilson_like_halfwidth95": 1.96 * se}
        cells[model] = row
    out["table2_forensics"]["cells"] = cells
    # 도메인별 이웃(순위 인접) 비교, 비짝지음 보수 SE
    from math import erf, sqrt
    comp = []
    for di, dom in enumerate(("retail", "airline")):
        T = N_TASKS[dom]
        items = sorted(((TABLE2[m][di], m) for m in TABLE2), reverse=True)
        for (v1, m1), (v2, m2) in zip(items, items[1:]):
            p1, p2 = v1 / 100, v2 / 100
            se = sqrt((p1 * (1 - p1) + p2 * (1 - p2)) * rho[dom] / T)
            z = (p1 - p2) / se if se > 0 else float("inf")
            pv = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
            comp.append({"domain": dom, "hi": m1, "lo": m2, "diff_pts": round(v1 - v2, 1), "z_unpaired": round(z, 2), "p": pv})
    ps = np.array([c_["p"] for c_ in comp])
    order = np.argsort(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        comp[i]["p_holm"] = float(run)
    out["table2_forensics"]["adjacent_pairs"] = comp
    out["table2_forensics"]["adjacent_not_distinguishable"] = [
        f"{c_['domain']}: {c_['hi']} vs {c_['lo']} ({c_['diff_pts']}p)" for c_ in comp if c_["p_holm"] > 0.05]
    out["table2_forensics"]["table3_vs_table2"] = {"gpt-4o airline": {"table2": 35.2, "table3_left": 33.2,
                                                                      "note": "같은 설정(FC, 정책 포함)의 값이 다르다. 둘 다 T=50, n=5 격자(88/250, 83/250)에는 맞는다."}}

    # 7) 모든 쌍 비교(도메인별 66쌍, Holm 132개), 비짝지음 보수 SE
    allp = []
    names = list(TABLE2)
    for di, dom in enumerate(("retail", "airline")):
        T = N_TASKS[dom]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                p1, p2 = TABLE2[names[i]][di] / 100, TABLE2[names[j]][di] / 100
                se = sqrt((p1 * (1 - p1) + p2 * (1 - p2)) * rho[dom] / T)
                z = abs(p1 - p2) / se if se > 0 else 0.0
                allp.append({"domain": dom, "a": names[i], "b": names[j], "diff_pts": round(100 * abs(p1 - p2), 1),
                             "p": 2 * (1 - 0.5 * (1 + erf(z / sqrt(2))))})
    ps = np.array([c_["p"] for c_ in allp])
    order = np.argsort(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        allp[i]["p_holm"] = float(run)
    sig = [c_ for c_ in allp if c_["p_holm"] < 0.05]
    out["table2_forensics"]["all_pairs"] = {"tests": len(allp), "significant_after_holm": len(sig),
                                            "significant": [f"{c_['domain']}: {c_['a']} vs {c_['b']} ({c_['diff_pts']}p)" for c_ in sig],
                                            "min_detectable_diff_pts_95_at_p0.4": {dom: round(100 * 1.96 * sqrt(2 * 0.24 * rho[dom] / N_TASKS[dom]), 1) for dom in ("retail", "airline")}}

    # 8) 논문 주장 점검: 그림 4(gpt-4o)에서 읽은 pass^8, 정확 이항(Wilson) 구간
    from scipy.stats import beta
    f4 = json.loads((HERE / "fig4_results.json").read_text())
    g = f4["gpt-4o"]
    T = 115
    pc = {}
    for k_, v_ in ((8, g["pass_hat_k"]["8"]),):
        pass
    h8 = g["pass_hat_k"]["8"] if "8" in g["pass_hat_k"] else g["pass_hat_k"][8]
    cnts = {}
    for cnt in (28, 29, 30):  # 읽은 값 25.4%는 29/115=25.2%에 가장 가깝다
        z = 1.96
        ph = cnt / T
        den = 1 + z * z / T
        ctr = (ph + z * z / (2 * T)) / den
        hw = z * sqrt(ph * (1 - ph) / T + z * z / (4 * T * T)) / den
        cnts[str(cnt)] = {"pass_hat_8": ph, "wilson95": [ctr - hw, ctr + hw],
                          "clopper_pearson95": [float(beta.ppf(0.025, cnt, T - cnt + 1)), float(beta.ppf(0.975, cnt + 1, T - cnt))]}
    p1 = g["pass_hat_k"]["1"] if "1" in g["pass_hat_k"] else g["pass_hat_k"][1]
    pa8 = g["pass_at_k"]["8"] if "8" in g["pass_at_k"] else g["pass_at_k"][8]
    out["paper_claims"] = {
        "fig4_gpt4o_retail": {kk: g[kk] for kk in g},
        "fig4_pass_hat_8_read_pct": h8, "fig4_pass_hat_1_read_pct": p1, "table2_pass1_pct": 61.2,
        "calibration_note": "그림에서 읽은 pass^1(61.4)이 표 2(61.2)와 0.2p 안에서 맞고, 다른 4개 모델도 0.1-0.4p 안에서 맞는다",
        "k_equals_n_8_is_binomial": cnts,
        "task_split_implied_at_n8": {"always_pass": round(h8 / 100 * T, 1), "never_pass": round((1 - pa8 / 100) * T, 1),
                                     "mixed": round((pa8 - h8) / 100 * T, 1)},
        "jensen_independent_tasks_pass1^8": (p1 / 100) ** 8,
    }

    (HERE / "recompute_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    # 요약 출력
    for k, v in out["readme_leaderboard_check"].items():
        print("README", k, v["max_abs_diff"])
    for k, v in out["heterogeneity"].items():
        print("het", k, {a: b for a, b in v.items() if a in ("pass1", "tasks_never_solved", "tasks_mixed", "within_task_var_share_of_single_trial", "both_zero")})
    for t in tests:
        print("cmp", t["domain"], t["k"], round(t["diff"], 3), [round(x, 3) for x in t["ci95"]], round(t["p_boot"], 4), round(t["p_holm"], 4))
    for k, v in out["extrapolation"].items():
        print("ext", k, [round(x, 3) for x in v["est"]], v.get("direct_pass_hat_8"))
    print("not distinguishable:", len(out["table2_forensics"]["adjacent_not_distinguishable"]), "of", len(comp))
    return 0


if __name__ == "__main__":
    sys.exit(main())
