"""AgentChaos (arXiv:2608.06790) 표 3·5·6·7·8·9 옮겨 적기와 재계산.
실행: python3 -I analysis/recompute.py  (numpy, scipy 필요, 수 초)
공개 결과 파일(문항별 CSV)이 없어 논문에 인쇄된 표만 쓴다.
"""
import json, math, itertools
from scipy import stats

# ---------------------------------------------------------------- 표 3 (옮겨 적기)
DS = ["HumanEval", "HumanEval+", "MBPP", "MBPP+", "MMLU-Pro", "MATH-500"]
# 데이터셋 전체 문항 수(공개 저장소 datasets/data의 항목 수, 논문 5.1의 300 표집 규칙과 일치)
N_DS = {"HumanEval": 164, "HumanEval+": 164, "MBPP": 257, "MBPP+": 376, "MMLU-Pro": 300, "MATH-500": 300}
# MBPP+ 저장소 JSON은 376개다. 논문 5.1은 300 표집 규칙이지만 상한 300에서는 6칸이 복원되지 않아 376을 쓴다.
SYS = ["AutoGen", "MAD", "MapCoder", "EvoMAC"]
T3 = {
 "Claude-Sonnet-4.5": {
  "AutoGen": "98.61 79.17 19.44 98.59 77.46 21.13 91.35 74.04 17.31 74.19 62.58 11.61 58.97 51.92 7.05 29.32 20.94 8.38",
  "MAD": "83.44 59.24 24.2 82.8 57.96 24.84 83.67 59.18 24.49 58.66 43.58 15.08 65.84 45.2 20.64 68.42 47.72 20.7",
  "MapCoder": "96.53 47.92 48.61 97.22 47.92 49.3 99.55 58.48 41.07 75.61 34.76 40.85 76.96 38.71 38.25 60.48 26.21 34.27",
  "EvoMAC": "98.73 80.25 18.48 98.7 80.52 18.18 97.5 80.83 16.67 78.19 63.46 14.73 75.17 61.54 13.63 64.79 48.94 15.85",
  "Mini-SE": "11.3 10.43 0.87"},
 "GPT-5.2": {
  "AutoGen": "95.71 74.29 21.42 100 77.14 22.86 92.23 73.79 18.44 77.48 60.93 16.55 48.78 37.4 11.38 68.03 55.74 12.29",
  "MAD": "87.83 69.57 18.26 90.16 68.85 21.31 86.6 68.04 18.56 63.06 54.48 8.58 41.36 30.37 10.99 50.93 40.28 10.65",
  "MapCoder": "91.89 42.57 49.32 93.96 44.3 49.66 99.57 56.65 42.92 69.76 26.95 42.81 33.88 14.69 19.19 31.56 11.03 20.53",
  "EvoMAC": "89.22 65.69 23.53 87.38 61.17 26.21 84.42 64.94 19.48 67.26 50.67 16.59 52.33 43.01 9.32 48.45 40.72 7.73",
  "Mini-SE": "3.47 6.18 -2.71"},
 "DeepSeek-V3.2": {
  "AutoGen": "89.42 74.04 15.38 91.26 77.67 13.59 89.22 74.25 14.97 66.06 57.3 8.76 55.8 58.04 -2.24 57.89 39.04 18.85",
  "MAD": "41.13 23.4 17.73 25.17 14.97 10.2 24.77 15.77 9 40.06 28.39 11.67 29.39 18.7 10.69 30.35 20.62 9.73",
  "MapCoder": "92.96 46.48 46.48 93.71 45.45 48.26 100 59.38 40.62 71.21 28.79 42.42 50.37 24.81 25.56 41.83 17.87 23.96",
  "EvoMAC": "96.69 76.82 19.87 97.42 78.71 18.71 95.34 78.81 16.53 68.56 53.89 14.67 54.22 42.57 11.65 47.62 38.1 9.52",
  "Mini-SE": "5.96 6.88 -0.92"},
 "Seed-1.8": {
  "AutoGen": "94.67 74.67 20.0 98.63 73.97 24.66 93.4 76.42 16.98 71.24 58.17 13.07 35.61 29.55 6.06 24.46 24.46 0",
  "MAD": "75.16 56.05 19.11 75.0 57.69 17.31 73.58 59.76 13.82 69.41 60.06 9.35 29.93 27.82 2.11 50.35 39.79 10.56",
  "MapCoder": "89.93 43.17 46.76 92.09 46.04 46.05 99.08 58.06 41.02 66.47 29 37.47 38.22 16.99 21.23 30.65 14.18 16.47",
  "EvoMAC": "96.58 76.03 20.55 95.92 77.55 18.37 94.82 75.65 19.17 70.79 53.26 17.53 47.24 36.21 11.03 45.49 35.02 10.47",
  "Mini-SE": "5.7 4.39 1.31"},
}
# 표 5(Claude)의 시스템별 전체 트리거율. 상한 n 추정에만 쓴다.
TRIG = {"AutoGen": .4830, "MAD": .9949, "MapCoder": .8603, "EvoMAC": .9865, "Mini-SE": .8767}

def parse(s):
    v = [float(x) for x in s.split()]
    return [tuple(v[i:i+3]) for i in range(0, len(v), 3)]

cells = []  # model, system, dataset, wo, w, delta
for m, d in T3.items():
    for s, row in d.items():
        t = parse(row)
        dss = ["SWE-bench Pro"] if s == "Mini-SE" else DS
        for ds, (wo, w, dl) in zip(dss, t):
            cells.append(dict(model=m, system=s, dataset=ds, wo=wo, w=w, delta=dl))

out = {"meta": {"n_cells": len(cells)}}

# 1) Δ = w/o - w/ 산술
bad = [c for c in cells if abs((c["wo"] - c["w"]) - c["delta"]) > 0.0151]
out["t3_arith_mismatch"] = [dict(c, diff=round((c["wo"]-c["w"])-c["delta"], 3)) for c in bad]

# 2) 짝 비율의 정수 복원: 같은 n에서 wo=100a/n, w=100b/n (둘 다 2자리 반올림)
def feasible_n(wo, w, nmax, nmin=3):
    res = []
    for n in range(nmin, nmax + 1):
        a = round(wo * n / 100); b = round(w * n / 100)
        if 0 <= a <= n and 0 <= b <= n and round(100 * a / n, 2) == wo and round(100 * b / n, 2) == w:
            res.append((n, a, b))
    return res

def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))

def bounds(n, a, b):
    """a=기준선 통과, b=주입 통과. 불일치 (p2f, f2p) 가능 범위에서 McNemar p의 최소(가장 유리)와 최대(가장 불리)."""
    D = a - b
    lo_p2f = max(D, 0); lo_f2p = max(-D, 0)
    # p2f <= min(a, n-b), f2p <= min(b, n-a), p2f - f2p = D
    best = None; worst = None
    for p2f in range(lo_p2f, min(a, n - b) + 1):
        f2p = p2f - D
        if f2p < 0 or f2p > min(b, n - a):
            continue
        p = mcnemar_exact(p2f, f2p)
        best = p if best is None else min(best, p)
        worst = p if worst is None else max(worst, p)
    return best, worst

for c in cells:
    nmax = 300 if c["system"] == "Mini-SE" else N_DS[c["dataset"]]
    feas = feasible_n(c["wo"], c["w"], nmax)
    c["n_feasible_count"] = len(feas)
    if not feas:
        c["n_est"] = None; continue
    exp_n = TRIG[c["system"]] * nmax
    # 기대 n(Claude 트리거율 x 문항 수)에 가장 가까운 복원 n을 점추정으로, 가장 작은 복원 n을 보수값으로
    n_est, a, b = min(feas, key=lambda t: abs(t[0] - exp_n))
    c.update(n_est=n_est, a_est=a, b_est=b, n_min=feas[0][0])
    pb, pw = bounds(n_est, a, b)
    c["p_best"] = pb; c["p_worst"] = pw
    # 비짝 Wilson 구간(주입 비율)
    def wil(k, n, z=1.96):
        p = k / n; den = 1 + z*z/n
        ctr = (p + z*z/(2*n)) / den; hw = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
        return (round(100*(ctr-hw), 2), round(100*(ctr+hw), 2))
    c["wilson_wo"] = wil(a, n_est); c["wilson_w"] = wil(b, n_est)

def holm(ps, alpha=0.05):
    idx = sorted(range(len(ps)), key=lambda i: ps[i]); m = len(ps); rej = [False]*m
    for r, i in enumerate(idx):
        if ps[i] <= alpha / (m - r): rej[i] = True
        else: break
    return rej

ok = [c for c in cells if c.get("n_est")]
rej_best = holm([c["p_best"] for c in ok]); rej_worst = holm([c["p_worst"] for c in ok])
for c, rb, rw in zip(ok, rej_best, rej_worst):
    c["holm_best"] = rb; c["holm_worst"] = rw
out["t3_reconstructed_cells"] = len(ok)
out["t3_unreconstructable"] = [(c["model"], c["system"], c["dataset"]) for c in cells if not c.get("n_est")]
out["t3_summary"] = dict(
    cells=len(cells), reconstructed=len(ok),
    robust_sig_holm_worst=sum(c["holm_worst"] for c in ok),
    possible_sig_holm_best=sum(c["holm_best"] for c in ok),
    never_sig_even_best=sum(not c["holm_best"] for c in ok),
    delta_le_0=[(c["model"], c["system"], c["dataset"], c["delta"]) for c in cells if c["delta"] <= 0],
)
out["t3_cells"] = cells

# Mini-SE 4 모델 합산(짝지은 불일치 범위)
mini = [c for c in cells if c["system"] == "Mini-SE"]
out["mini_se"] = [dict(model=c["model"], n=c.get("n_est"), a=c.get("a_est"), b=c.get("b_est"),
                       delta=c["delta"], p_best=c.get("p_best"), p_worst=c.get("p_worst")) for c in mini]
sa = sum(c["a_est"] for c in mini if c.get("n_est")); sb = sum(c["b_est"] for c in mini if c.get("n_est"))
sn = sum(c["n_est"] for c in mini if c.get("n_est"))
out["mini_se_pooled"] = dict(n=sn, a=sa, b=sb, delta_pp=round(100*(sa-sb)/sn, 2) if sn else None,
                             p_best_worst=bounds(sn, sa, sb) if sn else None)

# 3) MapCoder 최대 Δ 주장, 코드 대 추론 주장, 순위 일관성
claims = {}
mc_all = []
for m in T3:
    for ds in DS:
        vals = {c["system"]: c["delta"] for c in cells if c["model"] == m and c["dataset"] == ds}
        top = max(vals, key=vals.get)
        mc_all.append((m, ds, top, vals[top]))
claims["mapcoder_top_every_cell"] = all(t[2] == "MapCoder" for t in mc_all)
claims["non_mapcoder_top_cells"] = [t for t in mc_all if t[2] != "MapCoder"]
mean_delta = {}
for m in T3:
    mean_delta[m] = {s: round(sum(c["delta"] for c in cells if c["model"] == m and c["system"] == s)/6, 2) for s in SYS}
claims["mean_delta_by_model_system"] = mean_delta
def ranks(d):
    order = sorted(d, key=lambda k: -d[k]); return {k: i+1 for i, k in enumerate(order)}
claims["ranks_by_model"] = {m: ranks(mean_delta[m]) for m in mean_delta}
mods = list(T3)
claims["kendall_tau_between_models"] = {f"{a}|{b}": round(stats.kendalltau([mean_delta[a][s] for s in SYS],[mean_delta[b][s] for s in SYS])[0], 2)
                                        for a, b in itertools.combinations(mods, 2)}
# 상대 하락(기준선 대비) 순위
rel = {}
for m in T3:
    rel[m] = {s: round(100*sum(c["wo"]-c["w"] for c in cells if c["model"]==m and c["system"]==s)/max(1e-9, sum(c["wo"] for c in cells if c["model"]==m and c["system"]==s)), 1) for s in SYS}
claims["relative_drop_pct"] = rel
claims["ranks_relative"] = {m: ranks(rel[m]) for m in rel}
# 코드 > 추론
code = ["HumanEval", "HumanEval+", "MBPP"]; reas = ["MMLU-Pro", "MATH-500"]
cr = []
for m in T3:
    for s in SYS:
        cm = [c["delta"] for c in cells if c["model"]==m and c["system"]==s and c["dataset"] in code]
        rm = [c["delta"] for c in cells if c["model"]==m and c["system"]==s and c["dataset"] in reas]
        cr.append((m, s, round(sum(cm)/3, 2), round(sum(rm)/2, 2), sum(cm)/3 > sum(rm)/2))
claims["code_vs_reasoning"] = cr
claims["code_gt_reasoning_count"] = f"{sum(x[4] for x in cr)}/{len(cr)}"
out["claims"] = claims

# 4) 표 5 가중 일치(구성: 내용 33, 도구 24, 복합 8 / 65)
T5 = {"AutoGen": (48.30, 69.63, 12.41, 69.01), "MAD": (99.49, 100, 98.79, 99.42), "MapCoder": (86.03, 100, 63.79, 95.32),
      "EvoMAC": (98.65, 100, 96.38, 100), "Mini-SE": (87.67, 76.73, 100, 100)}
out["t5_weighted_check"] = {s: dict(printed=v[0], implied=round((33*v[1]+24*v[2]+8*v[3])/65, 2)) for s, v in T5.items()}

# 5) 표 6 합계와 분모 복원
T6 = {"AutoGen": (1.44, 32.85, 65.71), "MAD": (8.70, 61.12, 30.19), "MapCoder": (4.69, 73.49, 21.82),
      "EvoMAC": (11.85, 48.29, 39.86), "Mini-SE": (13.81, 25.10, 61.09)}
t6 = {}
for s, v in T6.items():
    Ns = []
    for N in range(10, 4000):
        ks = [round(p * N / 100) for p in v]
        if sum(ks) == N and all(round(100*k/N, 2) == p for k, p in zip(ks, v)):
            Ns.append(N)
    t6[s] = dict(sum=round(sum(v), 2), feasible_N_first=Ns[:6], count_feasible_le_4000=len(Ns))
out["t6"] = t6

# 6) 표 7 영점 대조(slow response) 와 잡음 바닥
T7 = {
 "AutoGen": dict(slow=9.52), "MAD": dict(slow=-9.52), "MapCoder": dict(slow=9.52), "EvoMAC": dict(slow=4.76), "Mini-SE": dict(slow=0)}
out["t7_null_control_slow_response"] = dict(values=[9.52, -9.52, 9.52, 4.76, 0], n_per_cell_implied=21,
        note="2/21=9.52, 1/21=4.76. 지연만 5초 넣은 영점 대조에서 순 2과제 뒤집힘이 +/-9.5%p")
# 표 7 필기: 시스템 x 행 (Claude)
T7rows = {
 "Error|Content": [23.75, 37.5, 59.62, 42.31, 0], "Error|Tool": [-12.5, 0, 0, 4.05, 0],
 "Timeout|Content": [28.21, 22.33, 64.42, 45.19, -20], "Empty|Content": [22.5, 38.46, 56.73, 44.23, 9.09],
 "Truncate|Content": [21.25, 28.85, 58.65, 40.38, 14.29], "Truncate|Tool": [0, 2.74, 52.63, -3.95, 0],
 "Corrupt|Content": [-2.38, -1.92, 2.88, 0, 5.88], "Schema|Content": [21.69, 38.46, 57.69, 43.27, -30],
 "Schema|Tool": [11.11, 0, -2.63, 4.76, 7.69],
 "Single": [1.66, 22.33, 48.23, 3.64, 3.12], "Burst": [0, 13.33, 46.81, 34.78, -1.69],
 "Intermittent": [-3.57, 8.47, -1.27, 1.77, 8.7], "Persistent": [57.41, 54.74, 62.39, 47.64, 10],
 "1st": [-4.84, -8.06, 83.87, 6.45, 0], "2nd": [11.11, 24.19, 1.61, -1.61, 0], "3rd": [16.67, 4.84, -4.84, 3.23, 0],
 "API degradation": [0, 68.18, 81.82, 4.55, 0], "Content filter": [0, 45.45, 86.36, 0, -33.33],
 "Max tokens": [-18.18, 9.09, 86.36, -9.09, 0], "Proxy HTML": [-4.76, 76.19, 80.95, 0, -25],
 "Slow response": [9.52, -9.52, 9.52, 4.76, 0], "Stale cache": [None, 0, 0, -4.76, 0],
 "Stale data": [-25, -14.29, -5.88, -9.52, 0], "Wrong entity": [33.33, -10, -5.88, 0, -25],
}
sysn = ["AutoGen", "MAD", "MapCoder", "EvoMAC", "Mini-SE"]
# 영점 대조의 +/-9.52 이내를 '잡음 안'으로 본다 (단일 구성 칸, n=21 안팎)
single_cfg_rows = [k for k in T7rows if k.split("|")[0] in ("Error","Timeout","Empty","Truncate","Corrupt","Schema") or k in ("1st","2nd","3rd") or k in ("API degradation","Content filter","Max tokens","Proxy HTML","Slow response","Stale cache","Stale data","Wrong entity")]
inside = 0; total = 0; outside = []
for k in single_cfg_rows:
    for s, v in zip(sysn, T7rows[k]):
        if v is None: continue
        total += 1
        if abs(v) <= 9.52 + 1e-9: inside += 1
        else: outside.append((k, s, v))
out["t7_noise"] = dict(cells_total=total, within_pm9_52=inside, outside_count=len(outside))
out["t7_rows"] = T7rows
# Mini-SE 열: 22행 중 0이 아닌 값의 절댓값
ms = [abs(T7rows[k][4]) for k in T7rows]
out["t7_mini_se_zero_cells"] = sum(1 for v in ms if v == 0)
out["t7_mini_se_total_cells"] = len(ms)
# 단일 구성 평균 행 재현 가능성
tt = {s: dict(mean_9_type_rows=round(sum(T7rows[k][i] for k in list(T7rows)[:9])/9, 2),
              mean_4_strategy_rows=round(sum(T7rows[k][i] for k in ["Single","Burst","Intermittent","Persistent"])/4, 2),
              printed=[17.15, 22.98, 43.1, 20.68, 3.01][i]) for i, s in enumerate(sysn)}
out["t7_single_fault_avg_check"] = tt


# 10) 표 6 해석: 주입 하의 실패 중 기준선에서도 실패한 몫의 범위 (Claude, 표 3의 복원 n 사용)
t10 = {}
for sname in ["AutoGen", "MAD", "MapCoder", "EvoMAC"]:
    cs = [c for c in cells if c["model"] == "Claude-Sonnet-4.5" and c["system"] == sname]
    fw = sum(c["n_est"] - c["b_est"] for c in cs)          # 주입 하 실패 수
    fo = sum(c["n_est"] - c["a_est"] for c in cs)          # 기준선 실패 수
    n = sum(c["n_est"] for c in cs)
    hi = min(fo, fw) / fw                                   # 겹침 최대
    lo = max(0, fo + fw - n) / fw                           # 겹침 최소
    t10[sname] = dict(n=n, fail_with_FI=fw, fail_without=fo, share_baseline_failed_lo=round(lo, 3), share_baseline_failed_hi=round(hi, 3))
out["t6_baseline_failure_share_claude"] = t10

# 7) 표 8: 0.00 셀과 변화
T8 = {"AutoGen": [0, 0, 0, 0, 0, 0], "MAD": [15.5, 13.3, 17.2, 45, 41.7, 46.7],
      "MapCoder": [0, 0, 0, 42.4, 42.4, 42.4], "EvoMAC": [0, 0, 0, 0, 43.1, 41.7], "Mini-SE": [0]*6}
out["t8"] = dict(cols=["p0.1","p0.3","p0.5","b1","b3","b5"], rows=T8,
    zero_cells=sum(1 for r in T8.values() for v in r if v == 0), total_cells=30,
    evomac_burst_1_to_3=43.1, note="EvoMAC burst=1은 0.00, burst=3은 43.10")

# 8) 표 9: 유형별 분모 복원, 합 654, 가중 평균
T9 = {  # type: (rule_type, llm_type, rule_step, llm_step)
 "Error": (47.57, 47.57, 69.90, 66.02), "Timeout": (91.04, 87.31, 89.55, 88.81), "Empty": (96.74, 77.17, 38.04, 31.52),
 "Truncate": (4.3, 34.41, 31.18, 40.86), "Corrupt": (13.64, 6.36, 26.36, 20), "Schema": (52.46, 27.05, 63.93, 60.66)}
def solve_n(vals, lo=20, hi=400):
    res = []
    for n in range(lo, hi+1):
        if all(any(round(100*k/n, 2) == v for k in range(n+1)) for v in vals):
            res.append(n)
    return res
t9 = {}
tot = 0; sums = [0, 0, 0, 0]
for t, v in T9.items():
    ns = solve_n(v)
    t9[t] = ns[:8]
out["t9_n_candidates"] = t9
# 합 654 만족 조합 탐색
cand = [t9[t] for t in T9]
sol = []
def rec(i, acc, s):
    if i == len(cand):
        if s == 654: sol.append(list(acc))
        return
    for n in cand[i]:
        if s + n <= 654 and len(sol) < 50:
            acc.append(n); rec(i+1, acc, s+n); acc.pop()
rec(0, [], 0)
out["t9_sum654_solutions"] = sol[:10]; out["t9_sum654_solution_count"] = len(sol)
if sol:
    ns = sol[0]
    overall = []
    for j in range(4):
        k = sum(round(T9[t][j] * n / 100) for t, n in zip(T9, ns))
        overall.append(dict(correct=k, pct=round(100*k/654, 2)))
    out["t9_first_solution"] = dict(n=dict(zip(T9, ns)), overall_reconstructed=dict(zip(["rule_type","llm_type","rule_step","llm_step"], overall)),
                                    printed=[52.45, 47.25, 55.5, 53.52])
    # 규칙 대 LLM 유형 정확도 차이: 짝지은 범위
    kr = overall[0]["correct"]; kl = overall[1]["correct"]; n = 654
    D = kr - kl
    best = mcnemar_exact(D, 0)
    # 최악: 불일치 최대 (규칙만 맞음 = min(kr, n-kl))
    mx = min(kr, n - kl); worst = mcnemar_exact(mx, mx - D)
    out["t9_rule_vs_llm_type"] = dict(rule=kr, llm=kl, n=n, diff_pp=round(100*D/n, 2), p_best=best, p_worst=worst)
    kr_s = overall[2]["correct"]; kl_s = overall[3]["correct"]; D2 = kr_s - kl_s
    mx2 = min(kr_s, n - kl_s)
    out["t9_rule_vs_llm_step"] = dict(rule=kr_s, llm=kl_s, diff_pp=round(100*D2/n, 2), p_best=mcnemar_exact(D2, 0), p_worst=mcnemar_exact(mx2, mx2 - D2))
    # 기준선: 최빈 유형 예측(상수)
    cls_n = ns
    out["t9_constant_baseline_type_acc_pct"] = round(100*max(cls_n)/654, 2)

# 9) 코드 정적 확인(문자열 연산만, 공식 코드는 실행하지 않음): 모지바케 변환의 ASCII 항등
s_ascii = "def add(a, b):\n    return a + b  # simple"
out["mojibake_ascii_identity"] = (s_ascii.encode("utf-8").decode("latin-1") == s_ascii)
s_non = "x → y, “quote”, é"
out["mojibake_nonascii_changes"] = (s_non.encode("utf-8").decode("latin-1") != s_non)

json.dump(out, open("analysis/recompute_results.json", "w"), ensure_ascii=False, indent=1, default=str)
print("ok")
