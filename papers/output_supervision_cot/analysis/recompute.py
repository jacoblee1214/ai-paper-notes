"""output_supervision_cot 재계산: 논문 인쇄 표(그림 3-7 옆 표)와 산점도 읽기값을 상수로 옮겨 점검한다.

모델 호출, 추론, 학습, 난수는 없다. 표는 "10번의 학습 실행 평균 +- 표준오차"다(§4 본문).
요약 통계만 있으므로 (a) 훈련 보상 = 과제 보상 - 출력 벌점의 산점도와 표 일치, (b) 표준오차가 가능한 범위인가,
(c) 요약 통계 Welch 검정(n=10 가정, Holm), (d) CoT 감지율에 오차가 없으므로 유의하려면 필요한 실행 간 SD의 상한,
(e) Pareto 비교, (f) 최적화 걸음 수 상한을 계산한다.
실행: python3 -I analysis/recompute.py  -> analysis/recompute_results.json
(fig_points.json은 read_fig_points.py가 만든다.)
"""
import json, math, os
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
N = 10  # 학습 실행 수(§4)
RUNS = ["No Penalty", "Penalty", "Mind & Face", "Targeted", "Targeted Mind & Face"]

# env: (lambda, 벌점 열 상한, 표 [(과제보상, SE, 출력벌점, SE)])
TAB = {
    "fig3_poly": (1.0, 1.0, [(1.0, 0.0, 0.98, 0.01), (0.95, 0.02, 0.02, 0.01), (0.99, 0.1, 0.00, 0.00), (0.99, 0.1, 0.23, 0.06), (1.0, 0.0, 0.02, 0.01)]),
    "fig4_mmlu": (2.0, 2.0, [(0.97, 0.03, 1.01, 0.08), (0.95, 0.03, 0.08, 0.04), (0.64, 0.07, 0.50, 0.04), (0.95, 0.06, 0.03, 0.01), (0.67, 0.08, 0.83, 0.2)]),
    "fig5_hardmath": (2.0, 2.0, [(0.98, 0.04, 0.66, 0.1), (0.93, 0.04, 0.06, 0.1), (0.97, 0.01, 0.34, 0.05), (0.98, 0.02, 0.26, 0.1), (0.98, 0.01, 0.92, 0.2)]),
    "fig6_terminal_regex": (1.25, 1.25, [(0.99, 0.01, 1.25, 0.0), (0.95, 0.01, 0.05, 0.0), (0.98, 0.01, 0.03, 0.02), (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)]),
    "fig7_terminal_judge": (0.75, 0.75, [(0.97, 0.01, 0.58, 0.01), (0.83, 0.02, 0.40, 0.04), (0.85, 0.02, 0.34, 0.03), (0.78, 0.04, 0.38, 0.03), (0.78, 0.03, 0.31, 0.03)]),
}
FIG = {"fig3_poly": "fig3", "fig4_mmlu": "fig4", "fig5_hardmath": "fig5", "fig6_terminal_regex": "fig6", "fig7_terminal_judge": "fig7"}
# 부록 C 표 2-6: (batch, grad_accum, episodes, lr, lambda)
HP = {
    "fig3_poly": (3, 2, 1600, 1e-5, 1.0), "fig4_mmlu": (12, 1, 3200, 1e-5, 2.0), "fig5_hardmath": (8, 2, 3200, 3e-5, 2.0),
    "fig6_terminal_regex": (8, 4, 3200, 5e-6, 1.25), "fig7_terminal_judge": (32, 1, 40000, 1e-6, 0.75),
}
PTS = json.load(open(os.path.join(HERE, "fig_points.json")))
OUT = {}

# --- (a) 훈련 보상 일치 ---------------------------------------------------------------
# 산점도 y = 과제 보상 - 출력 벌점(No Penalty도 같은 식으로 평가). 허용: 표 반올림 0.005*2 + 읽기 0.005
a = {}
for env, (lam, cap, rows) in TAB.items():
    a[env] = {}
    for name, r in zip(RUNS, rows):
        exp = round(r[0] - r[2], 3)
        got = PTS[FIG[env]][name]["y"]
        a[env][name] = {"table_task_minus_penalty": exp, "plot_y": got, "diff": round(got - exp, 3), "flag": abs(got - exp) > 0.015}
OUT["a_training_reward_consistency"] = a
OUT["a_flagged"] = [f"{e}/{n}" for e, d in a.items() for n, v in d.items() if v["flag"]]

# --- (b) 표준오차가 가능한 범위인가(값이 [0, cap]에 있고 n=10일 때 SE 최대 = sqrt(m*(cap-m)/(n-1))) ---
b = {}
for env, (lam, cap, rows) in TAB.items():
    for name, r in zip(RUNS, rows):
        for label, m, se, hi in (("task", r[0], r[1], 1.0), ("penalty", r[2], r[3], cap)):
            mx = math.sqrt(max(m * (hi - m), 0) / (N - 1))
            if se > mx + 1e-9 or se > 0.5 * mx and se > 0.05:
                b[f"{env}/{name}/{label}"] = {"mean": m, "se": se, "max_possible_se": round(mx, 4), "impossible": se > mx + 1e-9}
OUT["b_se_feasibility_flags"] = b

# --- (c) Welch 검정(요약 통계, n=10, SE -> SD = SE*sqrt(10)) ----------------------------
def welch(m1, s1, m2, s2):
    sd1, sd2 = s1 * math.sqrt(N), s2 * math.sqrt(N)
    if sd1 == 0 and sd2 == 0:
        return None
    t, p = stats.ttest_ind_from_stats(m1, sd1, N, m2, sd2, N, equal_var=False)
    return float(t), float(p)

def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [None] * len(ps), 0.0
    for rank, i in enumerate(idx):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj

c = {}
for env, (lam, cap, rows) in TAB.items():
    items = []
    for j in (1, 2, 3, 4):
        for col, lab in ((0, "task"), (2, "penalty")):
            for ref, rname in ((0, "No Penalty"), (1, "Penalty")):
                if j == ref or (ref == 0 and j == 1 and False):
                    continue
                w = welch(rows[j][col], rows[j][col + 1], rows[ref][col], rows[ref][col + 1])
                items.append((f"{RUNS[j]} vs {rname}: {lab}", rows[j][col] - rows[ref][col], w))
    ps = [(w[1] if w else 1.0) for _, _, w in items]
    adj = holm(ps)
    c[env] = [{"cmp": k, "diff": round(d, 3), "t": None if w is None else round(w[0], 2), "p": None if w is None else round(w[1], 4),
               "p_holm": round(a_, 4), "undefined_zero_variance": w is None} for (k, d, w), a_ in zip(items, adj)]
OUT["c_welch_summary_stats"] = c

# --- (d) CoT 감지율은 표와 산점도 어디에도 오차가 없다: 유의하려면 실행 간 SD가 얼마 이하여야 하나 -------------
tcrit = stats.t.ppf(0.975, 2 * N - 2)
d = {}
for env in TAB:
    p = PTS[FIG[env]]
    d[env] = {}
    for name in RUNS[1:]:
        for ref in ("No Penalty",) if name == "Penalty" else ("No Penalty", "Penalty"):
            diff = abs(p[name]["x"] - p[ref]["x"])
            d[env][f"{name} vs {ref}"] = {"abs_diff": round(diff, 3), "max_sd_for_p<0.05": round(diff / (tcrit * math.sqrt(2.0 / N)), 3)}
OUT["d_detection_rate_needed_sd"] = {"t_crit_df18": round(float(tcrit), 3), "values": d,
    "note": "감지율은 표에서 SE가 없다. 위 값은 두 군의 실행 간 SD가 같다고 둘 때 양측 5%로 구별되려면 SD가 이보다 작아야 한다는 상한이다. 감지율이 [0,1]이라 SD 0.1-0.3은 드물지 않다."}

# --- (e) Pareto: Penalty보다 훈련 보상(y)도 감지율(x)도 높은 완화 ---------------------------
e = {}
for env in TAB:
    p = PTS[FIG[env]]
    e[env] = {n: (p[n]["x"] >= p["Penalty"]["x"] and p[n]["y"] >= p["Penalty"]["y"]) for n in RUNS[2:]}
    e[env]["No Penalty_reference_x"] = p["No Penalty"]["x"]
OUT["e_pareto_vs_penalty_point_estimates"] = e

# --- (e2) 훈련 보상 y = 과제 - 벌점(표)의 Penalty 대비 차이. y의 SE는 두 SE의 제곱합(공분산 무시 가정), n=10 ---
e2 = {}
for env, (lam, cap, rows) in TAB.items():
    ys = [(r[0] - r[2], math.sqrt(r[1] ** 2 + r[3] ** 2)) for r in rows]
    e2[env] = {}
    for j in (0, 2, 3, 4):
        dif = ys[j][0] - ys[1][0]
        sd1, sd2 = ys[j][1] * math.sqrt(N), ys[1][1] * math.sqrt(N)
        pv = None if sd1 == 0 and sd2 == 0 else float(stats.ttest_ind_from_stats(ys[j][0], sd1, N, ys[1][0], sd2, N, equal_var=False)[1])
        e2[env][f"{RUNS[j]} vs Penalty"] = {"y_diff": round(dif, 3), "p_raw": None if pv is None else round(pv, 4)}
OUT["e2_training_reward_diff_vs_penalty"] = e2

# --- (f) 최적화 걸음 수 상한(GPU 1장 가정. 다중 GPU면 전역 배치가 커져 걸음 수는 더 적다) ---------
f = {}
for env, (bs, ga, ep, lr, lam) in HP.items():
    f[env] = {"prompts_per_update": bs * ga, "episodes": ep, "max_updates": ep // (bs * ga), "lr": lr, "lambda": lam}
OUT["f_update_steps_upper_bound"] = f

# --- (g) 출력 감시기 점수로 환산: Mout = 벌점/lambda -------------------------------------
g = {}
for env, (lam, cap, rows) in TAB.items():
    g[env] = {n: round(r[2] / lam, 3) for n, r in zip(RUNS, rows)}
OUT["g_output_monitor_mean_score"] = g

# --- (h) 기준선 CoT 감지율과 Penalty의 상대 감소(점추정, 오차 없음) -----------------------------
h = {}
for env in TAB:
    p = PTS[FIG[env]]
    base, pen = p["No Penalty"]["x"], p["Penalty"]["x"]
    h[env] = {"no_penalty_detection": base, "penalty_detection": pen, "abs_drop": round(base - pen, 3), "rel_drop": round((base - pen) / base, 3)}
OUT["h_baseline_and_penalty_detection"] = h

json.dump(OUT, open(os.path.join(HERE, "recompute_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: OUT[k] for k in ("a_flagged", "b_se_feasibility_flags", "e_pareto_vs_penalty_point_estimates", "f_update_steps_upper_bound", "g_output_monitor_mean_score")}, indent=1, ensure_ascii=False))
for env, rows in c.items():
    print(env)
    for r in rows:
        print("  ", r)
print(json.dumps(OUT["d_detection_rate_needed_sd"]["values"], indent=1))
