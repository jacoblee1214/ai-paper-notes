"""Entropy-Preserving RL (arXiv:2603.11682) 표 재계산, 식 검산, 곡선 점검. 결과는 recompute_results.json.
모델 학습·추론·몬테카를로 없음. 난수는 쓰지 않는다(고정 배열과 결정적 격자 열거만).
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   (numpy, scipy, sympy)
"""
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
D = json.load(open(HERE / "digitize_results.json"))
R = {}

# ---------- 부록 C.3 표 1-4 (인쇄값). (평균, 표준편차, 최고) 순서: TN/TC 또는 AIME24/25, dH(절대, 상대%)
T = {
    "T1 Qwen3-8B AppWorld": {"cols": ["TN", "TC"], "n_tasks": [168, 417], "rows": {
        "RLOO": [(.53, .05, .64), (.32, .05, .40), (.01, 4)], "GRPO": [(.46, .01, .46), (.21, .02, .23), (-.09, -64)],
        "LOOP": [(.40, .02, .42), (.19, .02, .22), (-.08, -53)], "GSPO": [(.56, .04, .60), (.32, .03, .36), (.00, 2)],
        "DAPO": [(.51, .03, .55), (.28, .01, .29), (.06, 40)], "GRPO+H": [(.48, .03, .52), (.26, .02, .28), (-.01, -6)],
        "ADAPO": [(.53, .02, .57), (.30, .02, .33), (-.00, -2)], "REPO-R": [(.49, .01, .49), (.25, .02, .27), (-.01, -9)]}},
    "T2 Qwen3-32B AppWorld": {"cols": ["TN", "TC"], "n_tasks": [168, 417], "rows": {
        "RLOO": [(.77, .02, .79), (.61, .06, .71), (-.18, -36)], "GRPO": [(.67, .03, .71), (.46, .03, .49), (-.29, -57)],
        "LOOP": [(.66, .02, .68), (.45, .03, .47), (-.31, -60)], "GSPO": [(.69, .01, .70), (.51, .00, .51), (-.07, -14)],
        "DAPO": [(.73, .04, .77), (.52, .02, .55), (1.52, 298)], "GRPO+H": [(.71, .02, .74), (.49, .02, .51), (.14, 27)],
        "ADAPO": [(.78, .02, .82), (.58, .03, .62), (.52, 102)], "REPO-R": [(.73, .04, .78), (.54, .06, .63), (.03, 7)]}},
    "T3 Qwen3-8B AIME(4K)": {"cols": ["A24", "A25"], "n_tasks": [30, 30], "rows": {
        "RLOO": [(.47, .01, .48), (.33, .01, .34), (-.04, -29)], "GRPO": [(.45, .02, .47), (.32, .02, .35), (-.07, -47)],
        "GSPO": [(.43, .03, .47), (.34, .01, .34), (.05, 37)], "DAPO": [(.43, .01, .44), (.32, .02, .33), (.23, 158)],
        "ADAPO": [(.43, .00, .43), (.34, .02, .36), (.13, 93)], "REPO-R": [(.45, .01, .46), (.34, .01, .35), (.13, 91)]}},
    "T4 Qwen3-32B AIME(4K)": {"cols": ["A24", "A25"], "n_tasks": [30, 30], "rows": {
        "RLOO": [(.53, .01, .55), (.39, .01, .40), (.04, 28)], "GRPO": [(.51, .01, .52), (.36, .02, .39), (.06, 40)],
        "DAPO": [(.43, .01, .44), (.31, .03, .35), (.75, 519)], "ADAPO": [(.46, .03, .50), (.34, .01, .35), (.29, 198)],
        "REPO-R": [(.49, .02, .51), (.35, .02, .38), (.17, 117)]}},
}

# 1. dH 절대/상대에서 역산한 초기 엔트로피 H0 구간(반올림 +-0.005, +-0.5%p)과 표 안 일치
h0 = {}
for tn, t in T.items():
    iv = {}
    for a, row in t["rows"].items():
        d, p = row[2]
        if p == 0 or d == 0:
            continue
        lo_d, hi_d = sorted([abs(d) - .005, abs(d) + .005])
        lo_p, hi_p = abs(p) / 100 - .005, abs(p) / 100 + .005
        lo, hi = max(lo_d, 0) / hi_p, hi_d / max(lo_p, 1e-9)
        iv[a] = (round(lo, 3), round(hi, 3), round(abs(d) / (abs(p) / 100), 3))
    L = max(v[0] for v in iv.values()); H = min(v[1] for v in iv.values())
    h0[tn] = {"rows": iv, "intersection": [round(L, 3), round(H, 3)], "consistent": L <= H}
R["implied_H0_from_tables"] = h0

# 2. 'Best' 열이 '체크포인트 고정 + 3시드 최댓값'이면 가능한 상한: 평균 + sd*sqrt(4/3)(표본 sd) 또는 sqrt(2)(모집단 sd). 반올림 여유 포함
viol = []
for tn, t in T.items():
    for a, row in t["rows"].items():
        for ci, c in enumerate(t["cols"]):
            m, s, b = row[ci]
            up_s = m + .005 + (s + .005) * math.sqrt(4 / 3)
            up_p = m + .005 + (s + .005) * math.sqrt(2)
            if b - .005 > up_p:
                viol.append([tn, a, c, m, s, b, round(up_s, 3), round(up_p, 3)])
R["best_exceeds_3seed_max_bound"] = {"n_cells": sum(len(t["rows"]) * 2 for t in T.values()), "n_violations": len(viol), "violations": viol}

# 3. 짝 비교: 제안법 대 기준선, n=3 시드, 평균+-sd만으로 Welch t(표본 sd 가정, 모집단 sd 가정 둘 다), Holm
def welch(m1, s1, m2, s2, n=3, pop=False):
    k = n / (n - 1) if pop else 1.0
    s1, s2 = s1 * math.sqrt(k), s2 * math.sqrt(k)
    se = math.sqrt(s1**2 / n + s2**2 / n)
    if se == 0:
        return float("nan"), float("nan")
    t = (m1 - m2) / se
    df = (s1**2 / n + s2**2 / n) ** 2 / ((s1**2 / n) ** 2 / (n - 1) + (s2**2 / n) ** 2 / (n - 1))
    return t, 2 * stats.t.sf(abs(t), df)

pairs = [("ADAPO", "DAPO"), ("REPO-R", "GRPO"), ("ADAPO", "GRPO"), ("REPO-R", "DAPO")]
cmp_rows = []
for tn, t in T.items():
    for a, b in pairs:
        if a in t["rows"] and b in t["rows"]:
            for ci, c in enumerate(t["cols"]):
                ma, sa, _ = t["rows"][a][ci]; mb, sb, _ = t["rows"][b][ci]
                t1, p1 = welch(ma, sa, mb, sb); t2, p2 = welch(ma, sa, mb, sb, pop=True)
                se_ = math.sqrt(sa**2 / 3 + sb**2 / 3)
                df_ = (sa**2 / 3 + sb**2 / 3) ** 2 / ((sa**2 / 3) ** 2 / 2 + (sb**2 / 3) ** 2 / 2) if se_ > 0 else 2
                q_ = stats.t.ppf(0.975, df_)
                cmp_rows.append({"ci95_pp": [round((ma - mb - q_ * se_) * 100, 1), round((ma - mb + q_ * se_) * 100, 1)], "table": tn, "col": c, "a": a, "b": b, "diff_pp": round((ma - mb) * 100, 1), "p_sample_sd": None if math.isnan(p1) else round(p1, 4), "p_pop_sd": None if math.isnan(p2) else round(p2, 4)})
def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i]); out = [None] * len(ps); run = 0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); out[i] = run
    return out
main = [r for r in cmp_rows if (r["a"], r["b"]) in (("ADAPO", "DAPO"), ("REPO-R", "GRPO")) and r["p_sample_sd"] is not None]
adj = holm([r["p_sample_sd"] for r in main])
for r, a in zip(main, adj):
    r["holm_sample_sd"] = round(a, 4)
R["paired_vs_baseline"] = {"main_family_n": len(main), "rows": cmp_rows,
    "n_raw_p_lt_0.05_main": sum(r["p_sample_sd"] < .05 for r in main), "n_holm_lt_0.05_main": sum(a < .05 for a in adj),
    "n_diff_positive_main": sum(r["diff_pp"] > 0 for r in main)}

# 4. 시험 세트 표본 오차: 한 모델의 정확도 이항 SE(문항 수 n)
se = {}
for name, n, p in [("TN 168", 168, .5), ("TC 417", 417, .3), ("AIME 30", 30, .45)]:
    se[name] = {"binomial_SE_pp": round(100 * math.sqrt(p * (1 - p) / n), 2), "one_task_pp": round(100 / n, 2)}
R["test_set_se"] = se

# 5. 디지타이즈한 곡선: 초기 엔트로피 대 표 H0, 평균 곡선의 최고 점수 시점 엔트로피 변화
fig_tab = {"fig4": "T1 Qwen3-8B AppWorld", "fig5": "T2 Qwen3-32B AppWorld", "fig6": "T3 Qwen3-8B AIME(4K)"}
name_map = {"GSPO/RLOO": None}
cur = {}
for fig, tn in fig_tab.items():
    f = D[fig]
    pn = list(f.keys())
    acc_panels = [k for k in pn if k not in ("label", "Entropy")]
    ent = f["Entropy"]["curves"]
    out = {"label": f["label"], "table": tn, "H0_fig": {}, "H0_table_interval": h0[tn]["intersection"]}
    for a, c in ent.items():
        out["H0_fig"][a] = c["first"]
    pe = {}
    for a, c in ent.items():
        E = np.array(c["points"])
        accs = []
        for k in acc_panels:
            if a in f[k]["curves"]:
                A = np.array(f[k]["curves"][a]["points"])
                accs.append(np.interp(E[:, 0], A[:, 0], A[:, 1]))
        if not accs:
            continue
        m = np.mean(accs, axis=0)
        i = int(m.argmax())
        pe[a] = {"iter_best": round(float(E[i, 0]), 1), "H_at_best": round(float(E[i, 1]), 4), "dH_abs_vs_first": round(float(E[i, 1] - E[0, 1]), 4),
                 "dH_rel_pct": round(float(100 * (E[i, 1] / E[0, 1] - 1)), 1), "H_last": round(float(E[-1, 1]), 4), "H_max": round(float(E[:, 1].max()), 4)}
    out["best_ckpt_entropy_change"] = pe
    cur[fig] = out
R["digitized_entropy_vs_tables"] = cur

# 6. 누적 엔트로피 대 시계(반복 번호): 곡선 위 (알고리즘, 반복) 점에서 점수와 상관. 같은 반복에서 알고리즘 간 순위 상관도 본다.
def cum_ent(c):
    E = np.array(c["points"])
    it, h = E[:, 0], E[:, 1]
    return it, np.concatenate([[0], np.cumsum(0.5 * (h[1:] + h[:-1]) * np.diff(it))]) / 1.0, h
conf = {}
for fig in ("fig4", "fig5", "fig6"):
    f = D[fig]; ent = f["Entropy"]["curves"]
    for k in [k for k in f if k not in ("label", "Entropy")]:
        rows = []
        for a, c in f[k]["curves"].items():
            if a not in ent:
                continue
            it, C, h = cum_ent(ent[a])
            A = np.array(c["points"])
            acc = np.interp(it, A[:, 0], A[:, 1])
            for j in range(len(it)):
                rows.append((a, it[j], C[j], h[j], acc[j]))
        arr = np.array([(r[1], r[2], r[3], r[4]) for r in rows], float)
        it_, C_, h_, y_ = arr.T
        rho_C = stats.spearmanr(C_, y_)[0]; rho_it = stats.spearmanr(it_, y_)[0]; rho_h = stats.spearmanr(h_, y_)[0]
        # 반복 번호를 통제한 부분 상관(순위 잔차)
        def resid(v, x):
            rv = stats.rankdata(v); rx = stats.rankdata(x); b = np.polyfit(rx, rv, 1); return rv - np.polyval(b, rx)
        pc = stats.pearsonr(resid(C_, it_), resid(y_, it_))[0]
        ph = stats.pearsonr(resid(h_, it_), resid(y_, it_))[0]
        # 고정 반복(마지막 공통 반복의 80%)에서 알고리즘 간 순위 상관
        algs = sorted({r[0] for r in rows})
        t_star = 0.8 * min(max(r[1] for r in rows if r[0] == a) for a in algs)
        pts = []
        for a in algs:
            sub = [r for r in rows if r[0] == a]
            j = int(np.argmin([abs(r[1] - t_star) for r in sub]))
            pts.append((sub[j][2], sub[j][3], sub[j][4]))
        pts = np.array(pts)
        conf[f"{fig} {k}"] = {"n_points": len(rows), "spearman_acc_cumEntropy": round(float(rho_C), 3), "spearman_acc_iteration": round(float(rho_it), 3),
                              "spearman_acc_entropy_now": round(float(rho_h), 3), "partial_given_iteration_cumEntropy": round(float(pc), 3),
                              "partial_given_iteration_entropy_now": round(float(ph), 3), "fixed_iter": round(float(t_star), 1), "n_algs": len(algs),
                              "spearman_across_algs_cumEntropy": round(float(stats.spearmanr(pts[:, 0], pts[:, 2])[0]), 3),
                              "spearman_across_algs_entropy_now": round(float(stats.spearmanr(pts[:, 1], pts[:, 2])[0]), 3)}
R["cumulative_entropy_clock_confound"] = conf

# 7. 그림 1 아래 줄: 점수 대 누적 엔트로피 점(칸별)
f1 = {}
for name, v in D["fig1_bottom"].items():
    P = np.array([[p[0], p[1], p[2]] for p in v["points"]], float)
    hi = P[P[:, 2] == 1]
    f1[name] = {"n_markers": len(P), "n_highlight": len(hi), "spearman_all": round(float(stats.spearmanr(P[:, 0], P[:, 1])[0]), 3),
                "spearman_highlight": round(float(stats.spearmanr(hi[:, 0], hi[:, 1])[0]), 3) if len(hi) > 3 else None,
                "x_range": [round(float(P[:, 0].min()), 1), round(float(P[:, 0].max()), 1)], "y_max": round(float(P[:, 1].max()), 3)}
R["fig1_bottom_scatter"] = f1

# ---------- 이론 검산 ----------
rng = np.random.RandomState(0)  # 고정 배열 생성용(표집이 아님): 같은 입력을 매번 재현
def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()
def H(p): return -(p * np.log(p)).sum()
V = 6
z = rng.randn(V); pi = softmax(z); Rw = rng.randn(V)
A = Rw - (pi * Rw).sum(); logp = np.log(pi); Lc = logp - (pi * logp).sum()
U = np.eye(V) - pi[None, :]                      # u(a) = e_a - pi (표 형태 softmax의 점수 벡터)
g = (pi[:, None] * A[:, None] * U).sum(0); h = -(pi[:, None] * Lc[:, None] * U).sum(0)
thm = {}
thm["g_dot_h"] = float(g @ h)
thm["cor2_minus_E_pi_A_L"] = float(-(pi * A * Lc * pi).sum())  # 따름정리 2/1: -E_a[pi(a) A L] = -sum pi^2 A L
# 정리 1의 이중 기댓값 식
dbl = -sum(pi[a] * pi[b] * A[a] * Lc[b] * (U[a] @ U[b]) for a in range(V) for b in range(V))
thm["theorem1_double_expectation"] = float(dbl)
# 유한 걸음: dH(alpha)/alpha -> g.h
thm["finite_step"] = {}
for al in (1e-1, 1e-2, 1e-4, 1e-6):
    pn = softmax(z + al * g)
    thm["finite_step"][str(al)] = float((H(pn) - H(pi)) / al)
# 코롤러리 1 가정(u(a)^T u(a') = 0)이 표 형태에서 틀림: 비대각 항 크기
off = np.array([[U[a] @ U[b] for b in range(V)] for a in range(V)])
thm["tabular_offdiag_u_dot_u_max"] = float(np.abs(off - np.diag(np.diag(off))).max())
thm["tabular_diag_norm2_range"] = [float(np.diag(off).min()), float(np.diag(off).max())]
# 명제 3 / REPO-D: A_REPO = A - beta*L
beta = 0.7
gR = (pi[:, None] * (A - beta * Lc)[:, None] * U).sum(0)
thm["prop3_lhs"] = float(gR @ h); thm["prop3_rhs"] = float(g @ h + beta * (h @ h))
thm["A7_gREPO_minus_(g+beta*h)_maxabs"] = float(np.abs(gR - (g + beta * h)).max())
b_star = -(g @ h) / (h @ h)
gD = (pi[:, None] * (A - b_star * Lc)[:, None] * U).sum(0)
thm["repoD_beta_star"] = float(b_star); thm["repoD_dH_first_order"] = float(gD @ h)
# 선형 로짓 정책(비표 형태)에서 정리 1의 항등성
phi = rng.randn(V, 4)       # 행동별 특징, 로짓 = phi @ w
w = rng.randn(4); pl = softmax(phi @ w); lg = np.log(pl); Ll = lg - (pl * lg).sum(); Al = Rw - (pl * Rw).sum()
Ul = phi - (pl[:, None] * phi).sum(0)   # grad_w log pi(a) = phi_a - E phi
gl = (pl[:, None] * Al[:, None] * Ul).sum(0); hl = -(pl[:, None] * Ll[:, None] * Ul).sum(0)
thm["linear_policy_thm1_double"] = float(-sum(pl[a] * pl[b] * Al[a] * Ll[b] * (Ul[a] @ Ul[b]) for a in range(V) for b in range(V)))
thm["linear_policy_g_dot_h"] = float(gl @ hl)
thm["linear_policy_finite_diff_1e-6"] = float((H(softmax(phi @ (w + 1e-6 * gl))) - H(pl)) / 1e-6)
R["theory_tabular_checks"] = thm

# 정리 2: PPO 클립 경계 산술
R["theorem2_arith"] = {
    "eps_low_0.2_updates_to_reach_90pct_drop": round(math.log(0.1) / math.log(0.8), 2),
    "eps_low_0.2_updates_to_reach_64pct_drop": round(math.log(0.36) / math.log(0.8), 2),
    "eps_high_0.28_updates_to_double": round(math.log(2) / math.log(1.28), 2),
    "gspo_crossover_upper": round(math.log(1.28) / math.log(1 + 4e-4), 1),
    "gspo_crossover_lower": round(math.log(0.8) / math.log(1 - 3e-4), 1),
}

# 정리 3: bf16 지터 편향의 닫힌 식과 격자 효과
def jensen(u):
    a = u / 2
    return (math.sinh(a) / a) ** 2 - 1
bf = {"jensen_bias_exact": {}, "paper_eq9_bias": {}}
for k in (-5, -4, -3):   # ulp = 2^k
    u = 2.0**k
    bf["jensen_bias_exact"][f"ulp 2^{k}={u}"] = jensen(u); bf["paper_eq9_bias"][f"ulp 2^{k}"] = u * u / 12
def bf16(x):
    x = np.asarray(x, np.float32); b = x.view(np.uint32).astype(np.uint64)
    r = ((b >> 16) & 1) + 0x7FFF
    return (((b + r) >> 16) << 16).astype(np.uint32).view(np.float32).astype(np.float64)
lat = {}
thr_up, thr_lo = math.log(1.28), math.log(0.8)
for e in range(-2, 5):          # |log pi_old| in [2^e, 2^(e+1))
    xs = -np.linspace(2.0**e, 2.0 ** (e + 1), 4001)[:-1]
    ds = np.linspace(-0.4, 0.4, 1601)
    obs = bf16(xs[None, :] + ds[:, None]) - bf16(xs)[None, :]
    up = (obs >= thr_up).mean(1); lo = (obs <= thr_lo).mean(1)
    d50u = float(np.interp(0.5, up, ds)); d50l = float(np.interp(0.5, lo[::-1], ds[::-1]))
    lat[f"|logp| in [{2.0**e:g},{2.0**(e+1):g}) ulp=2^{e-7}"] = {
        "log_ratio_at_50pct_upper": round(d50u, 4), "log_ratio_at_50pct_lower": round(d50l, 4),
        "eff_eps_high": round(math.exp(d50u) - 1, 4), "eff_eps_low": round(1 - math.exp(d50l), 4),
        "P_upper_clip_at_nominal": round(float(np.interp(thr_up, ds, up)), 3), "P_lower_clip_at_nominal": round(float(np.interp(thr_lo, ds, lo)), 3)}
bf["lattice_effective_thresholds_nominal_0.28_0.20"] = lat
# 지터만(독립 균등 오차 모델, 논문 부록 A.8): 참 비율이 문턱일 때 관측 비율이 문턱을 넘을 확률 = 0.5(로그 공간 대칭)
bf["independent_uniform_model_median_unbiased"] = "log r_obs = log r_true - delta, delta 대칭 -> 문턱에서 넘을 확률 0.5, 평균(선형) 편향만 1+u^2/12"
R["theorem3_bf16"] = bf

# REPO-R: 원시 logp 사용(부록 D.2)이 중심화 L을 대신할 때 생기는 전체 척도 (1 +- zeta*H)
sc = {}
for zeta in (0.0001, 0.001, 0.01, 0.05):
    for Hh in (0.15, 0.5, 1.5):
        sc[f"zeta={zeta},H={Hh}"] = {"pos_adv_extra_scale": round(1 + zeta * Hh, 5), "neg_adv_extra_scale": round(1 - zeta * Hh, 5)}
R["repoR_raw_logp_extra_scale"] = sc
# ADAPO 제어 범위
R["adapo_range"] = {"steps_0.28_to_0.32": round(math.log(0.32 / 0.28) / math.log(1.05), 2), "steps_0.28_to_0.20": round(math.log(0.28 / 0.20) / math.log(0.95), 2),
                    "repoR_zeta_doublings_1e-4_to_0.05": round(math.log2(0.05 / 1e-4), 2), "repoD_zeta_doublings_1e-3_to_10": round(math.log2(10 / 1e-3), 2)}

(HERE / "recompute_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print("saved")
