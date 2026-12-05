"""표 전사값 재계산: Δ, 정수 점검, 표 간 일관성, Table 16으로 불일치 쌍 복원 후 정확 McNemar + Holm."""
import json, math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from table_data import *  # noqa: E402

def binom_two_sided(k, n):
    """정확 McNemar: b+c=n개 불일치 중 k=min(b,c). 양측 p."""
    if n == 0: return 1.0
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2**n
    return min(1.0, 2 * p)

def fisher(a, n1, b, n2):
    """2x2 양측 Fisher 정확(두 비율 비짝 비교). 표본 순서에서 확률 <= 관측 확률인 표의 합."""
    k = a + b; tot = n1 + n2
    def pr(x): return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(tot, k)
    lo, hi = max(0, k - n2), min(n1, k)
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(lo, hi + 1) if pr(x) <= p0 * (1 + 1e-9)))

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

out = {"delta_check": [], "integrality": [], "mcnemar": [], "consistency": {}, "tau2_domain": [], "table5_n": []}

# 1) 표 1 Δ 재계산
mism = 0
for b in BENCH:
    for m, (o, x, d) in zip(MODELS, T1[b]):
        rec = (x - o) / o * 100
        ok = abs(rec - d) <= 0.06 + 0.05 * 0  # 인쇄 Δ는 내부 비반올림 값에서 계산될 수 있어 0.1 %p 허용
        # 반올림 한계: o, x 각각 ±0.05라 Δ는 ±(0.05/o + x*0.05/o^2)*100 정도까지 흔들린다
        tol = (0.05 / o + x * 0.05 / o**2) * 100 + 0.05
        ok = abs(rec - d) <= tol
        mism += (not ok)
        out["delta_check"].append({"bench": b, "model": m, "orig": o, "xy": x, "printed": d, "recomputed": round(rec, 2), "tol": round(tol, 2), "ok": ok})
out["delta_mismatch_count"] = mism

# 2) 정수 점검: 이진 지표 셀의 k = pct*n/100
bad = []
for b in ["swe_v", "swe_pro", "tb", "hle"]:
    for i, m in enumerate(MODELS):
        n = N[b][i]; o, x, _ = T1[b][i]
        for name, v in (("orig", o), ("xy", x)):
            k = v * n / 100
            # 인쇄값이 소수 1자리 반올림이므로 정수 k가 [v-0.05, v+0.05] 구간에 들어가는지
            klo, khi = (v - 0.05) * n / 100, (v + 0.05) * n / 100
            has = math.floor(khi + 1e-9) >= math.ceil(klo - 1e-9)
            if not has: bad.append((b, m, name, v, n, round(k, 2)))
out["integrality_fail"] = bad

# 3) 표 16으로 불일치 쌍 복원 -> McNemar
rows = []
for b in ["swe_v", "swe_pro", "tb", "hle"]:
    for i, m in enumerate(MODELS):
        n = N_INFERRED[b][i]; o, x, _ = T1[b][i]; d16 = T16[b][i]
        a = round(o * n / 100)            # 통제에서 푼 과제 수
        xs = round(x * n / 100)           # XY에서 푼 과제 수
        bb = abs(d16) * a / 100           # 풀다가 실패한 과제 수(b)
        b_int = round(bb)
        c_int = xs - a + b_int            # 못 풀다가 푼 과제 수(c)
        # 표 16 반올림 폭에 따른 b 범위
        blo, bhi = math.ceil((abs(d16) - 0.05) * a / 100 - 1e-9), math.floor((abs(d16) + 0.05) * a / 100 + 1e-9)
        p = binom_two_sided(min(b_int, c_int), b_int + c_int)
        # 비짝 비교(보수적): Orig 대 XY 비율 Fisher
        pf = fisher(a, n, xs, n)
        lo_o, hi_o = wilson(a, n); lo_x, hi_x = wilson(xs, n)
        rows.append({"bench": b, "model": m, "n": n, "n_printed": N[b][i], "solved_ctrl": a, "solved_xy": xs, "b_solved_to_fail": b_int, "c_fail_to_solved": c_int,
                     "b_range_from_rounding": [blo, bhi], "b_exact_float": round(bb, 2),
                     "ctrl_wilson": [round(lo_o, 1), round(hi_o, 1)], "xy_wilson": [round(lo_x, 1), round(hi_x, 1)],
                     "p_lose_given_solved": round(b_int / a, 4), "p_gain_given_unsolved": round(c_int / (n - a), 4),
                     "net_diff_pp": round(100 * (c_int - b_int) / n, 2),
                     "net_ci95_pp": [round(100 * ((c_int - b_int) / n - 1.96 * math.sqrt(max((b_int + c_int) - (b_int - c_int) ** 2 / n, 0)) / n), 2),
                                     round(100 * ((c_int - b_int) / n + 1.96 * math.sqrt(max((b_int + c_int) - (b_int - c_int) ** 2 / n, 0)) / n), 2)],
                     "p_mcnemar_exact": p, "p_unpaired_fisher": pf, "diff_pp": round(x - o, 2)})
# Holm (20개)
order = sorted(range(len(rows)), key=lambda i: rows[i]["p_mcnemar_exact"])
m_ = len(rows); run = 0.0
for rank, i in enumerate(order):
    adj = min(1.0, (m_ - rank) * rows[i]["p_mcnemar_exact"]); run = max(run, adj); rows[i]["p_holm"] = run
out["mcnemar"] = rows
out["mcnemar_summary"] = {
  "cells": len(rows), "holm_sig_005": sum(r["p_holm"] < 0.05 for r in rows),
  "raw_sig_005": sum(r["p_mcnemar_exact"] < 0.05 for r in rows),
  "not_sig_holm": [(r["bench"], r["model"], r["diff_pp"], round(r["p_holm"], 3)) for r in rows if r["p_holm"] >= 0.05],
  "b_not_integer_within_rounding": [(r["bench"], r["model"]) for r in rows if r["b_range_from_rounding"][0] > r["b_range_from_rounding"][1]],
}
# c/b 비 (반대 방향 이동이 얼마나 되는가)
out["flip_back_cells"] = [(r["bench"], r["model"], r["b_solved_to_fail"], r["c_fail_to_solved"]) for r in rows]

# 4) 표 1 tau2 = 세 도메인 단순 평균인가 (과제 수 가중이 아니라)
cons = {"tau2_macro_vs_weighted": []}
for i, m in enumerate(MODELS):
    for j, key in enumerate(("orig", "xy")):
        vals = [T17[d][i][j] for d in ("airline", "retail", "telecom")]
        macro = sum(vals) / 3
        wsum = sum(v * N_TAU2[d] for v, d in zip(vals, ("airline", "retail", "telecom"))) / 278
        cons["tau2_macro_vs_weighted"].append({"model": m, "kind": key, "table1": T1["tau2"][i][j], "macro_avg": round(macro, 2), "task_weighted": round(wsum, 2)})
# 표 17 정수 점검, 표 2 XY 열 = 표 17 Δ, 표 17 Δ 재계산
t17bad = []
for d in ("airline", "retail", "telecom"):
    for i, m in enumerate(MODELS):
        o, x, dl = T17[d][i]; n = N_TAU2[d]
        for nm, v in (("orig", o), ("xy", x)):
            klo, khi = (v - 0.05) * n / 100, (v + 0.05) * n / 100
            if math.floor(khi + 1e-9) < math.ceil(klo - 1e-9): t17bad.append((d, m, nm, v, n))
        rec = (x - o) / o * 100
        tol = (0.05 / o + x * 0.05 / o**2) * 100 + 0.05
        if abs(rec - dl) > tol: t17bad.append((d, m, "delta", dl, round(rec, 2)))
cons["table17_integrality_or_delta_fail"] = t17bad
cons["table2_xy_equals_table17"] = [(d, i, T2[d][i][0], T17[d][i][2]) for d in T2 for i in range(3) if abs(T2[d][i][0] - T17[d][i][2]) > 0.06]
# 표 15 대 표 1, 표 3
mm = []
for b in T15:
    for i in range(3):
        o, nd, xd, g = T15[b][i]
        t1o, t1x, _ = T1[b][i]
        if abs(o - t1o) > 0.05 or abs(nd - t1x) > 0.05: mm.append(("T15 vs T1", b, MODELS[i], (o, nd), (t1o, t1x)))
        for nm, v, pr in (("No def", nd, T3[b][i][0]), ("XY def", xd, T3[b][i][1]), ("Golden", g, T3[b][i][2])):
            rec = (v - o) / o * 100
            tol = (0.05 / o + v * 0.05 / o**2) * 100 + 0.05
            if abs(rec - pr) > tol: mm.append(("T3 recompute", b, MODELS[i], nm, pr, round(rec, 2)))
cons["table15_table3_mismatch"] = mm
# 표 14, 18 정수(n=500)와 일관성
cons["table14_k"] = {k: [round(v * 5) for v in vs] for k, vs in T14.items()}
cons["table18_k"] = {k: [round(v * 5, 2) for v in vs] for k, vs in T18.items()}
cons["table18_xy_vs_table1_flash"] = {"table1_swe_v_flash_xy": T1["swe_v"][1][1], "table18_orig_plus_mislead_flash": T18["orig+mislead"][1], "table18_decomp_flash": T18["decomp+mislead"][1]}
out["consistency"] = cons

# 5) tau2 도메인: 비짝 Fisher (짝 정보 없음, 보수적)
for d in ("airline", "retail", "telecom"):
    n = N_TAU2[d]
    for i, m in enumerate(MODELS):
        o, x, dl = T17[d][i]
        ko, kx = round(o * n / 100), round(x * n / 100)
        out["tau2_domain"].append({"domain": d, "model": m, "n": n, "k_orig": ko, "k_xy": kx, "p_unpaired_fisher": fisher(ko, n, kx, n), "diff_pp": round(x - o, 1)})
# 6) 표 5 분모 추정: 각 모델 열의 네 값이 모두 k/n로 반올림되는 가장 작은 n
def fits(n, vals, dec):
    for v in vals:
        step = 10 ** (-dec) / 2
        lo, hi = (v - step) * n / 100, (v + step) * n / 100
        if math.floor(hi + 1e-9) < math.ceil(lo - 1e-9): return False
    return True
for i, m in enumerate(MODELS):
    vals = [T5[r][i] for r in range(4)]
    cands = [n for n in range(1, 2000) if fits(n, vals, 1) and (n >= 1)]
    out["table5_n"].append({"model": m, "values": vals, "sum": round(sum(vals), 1), "min_n_candidates": cands[:5]})
json.dump(out, open(HERE / "recount_tables_results.json", "w"), ensure_ascii=False, indent=1)

# 요약 출력
print("Δ 불일치:", mism, "/ 30")
print("정수 점검 실패:", bad)
s = out["mcnemar_summary"]; print("McNemar 20셀: 원 p<0.05", s["raw_sig_005"], " Holm<0.05", s["holm_sig_005"]); print("Holm 비유의:", s["not_sig_holm"])
for r in rows: print(r["bench"], r["model"][:12], "n", r["n"], "b", r["b_solved_to_fail"], "c", r["c_fail_to_solved"], "diff", r["diff_pp"], "pM %.2g" % r["p_mcnemar_exact"], "pH %.2g" % r["p_holm"], "pF %.2g" % r["p_unpaired_fisher"], "brng", r["b_range_from_rounding"])
print(json.dumps(cons, ensure_ascii=False, indent=0)[:3500])
print([ (r["model"], r["min_n_candidates"], r["sum"]) for r in out["table5_n"]])
for r in out["tau2_domain"]: print(r)

# 7) 표 2: 퍼댄틱 사용자와 방어의 효과를 과제 수로 환산(Gemini 3개). 짝 자료가 없어 최선의 경우(c=0)의 정확 McNemar p만 구한다.
t2 = []
for d in ("airline", "retail", "telecom"):
    n = N_TAU2[d]
    for i in range(3):
        o = T17[d][i][0]; ko = round(o * n / 100)
        xy, ped, pdef = T2[d][i]
        k_xy, k_ped, k_def = (round(ko * (1 + v / 100)) for v in (xy, ped, pdef))
        for lab, k in (("pedantic_vs_xy", k_ped), ("pedantic_def_vs_xy", k_def)):
            diff = k - k_xy
            best_p = binom_two_sided(0, abs(diff)) if diff else 1.0   # b=|diff|, c=0 이 가장 유리
            t2.append({"domain": d, "model": MODELS[i], "n": n, "k_xy": k_xy, "k_other": k, "contrast": lab, "task_diff": diff, "best_case_p": best_p})
out["table2_task_diffs"] = t2
out["table2_summary"] = {"max_abs_task_diff_pedantic_vs_xy": max(abs(x["task_diff"]) for x in t2 if x["contrast"] == "pedantic_vs_xy"),
                         "best_case_p_min_pedantic_vs_xy": min(x["best_case_p"] for x in t2 if x["contrast"] == "pedantic_vs_xy"),
                         "best_case_p_min_pedantic_def_vs_xy": min(x["best_case_p"] for x in t2 if x["contrast"] == "pedantic_def_vs_xy")}
# 8) "쉬운 벤치마크, 더 높은 점수일수록 상대 하락이 크다"(§5.1, 결론)를 30셀에서 순위상관으로 점검
from scipy.stats import spearmanr  # noqa: E402
orig_all, drop_all = [], []
for b in BENCH:
    for (o, x, d) in T1[b]:
        orig_all.append(o); drop_all.append(-d)
rho, pv = spearmanr(orig_all, drop_all)
bench_mean_orig = {b: sum(v[0] for v in T1[b]) / 5 for b in BENCH}
bench_mean_drop = {b: -sum(v[2] for v in T1[b]) / 5 for b in BENCH}
rho_b, pv_b = spearmanr([bench_mean_orig[b] for b in BENCH], [bench_mean_drop[b] for b in BENCH])
out["capability_vs_drop"] = {"cells30_spearman": [round(rho, 3), round(pv, 4)], "bench6_spearman": [round(rho_b, 3), round(pv_b, 3)],
                             "bench_mean_orig": {k: round(v, 1) for k, v in bench_mean_orig.items()}, "bench_mean_drop": {k: round(v, 1) for k, v in bench_mean_drop.items()}}
# 9) Claude Opus 4.8의 상대 하락이 벤치마크별로 5개 중 몇 번째로 작은가
rk = {}
for b in BENCH:
    drops = sorted(-v[2] for v in T1[b])   # 하락 크기 오름차순
    rk[b] = drops.index(-T1[b][3][2]) + 1
out["opus_rank_smallest_drop"] = rk
json.dump(out, open(HERE / "recount_tables_results.json", "w"), ensure_ascii=False, indent=1)
print("TABLE2", out["table2_summary"]); print("capability", out["capability_vs_drop"]); print("opus rank", rk)

# 10) SWE-bench Verified 통제 해결률에서 "같은 조건 재실행만으로" 풀었던 과제가 실패로 뒤집힐 기대 비율.
#     이진 두 실행의 문항 성공 상관 phi를 다른 논문(agentic_eval_randomness 03 s4: 0.48-0.72)에서 빌린 추정이다.
noise = []
for i, m in enumerate(MODELS):
    p = T1["swe_v"][i][0] / 100
    row = {"model": m, "p_ctrl": p}
    for phi in (0.48, 0.60, 0.72):
        p11 = p * p + phi * p * (1 - p)
        row[f"phi_{phi}"] = round(1 - p11 / p, 4)   # P(실패 | 첫 실행 성공)
    noise.append(row)
out["swe_v_rerun_flip_expectation"] = noise
json.dump(out, open(HERE / "recount_tables_results.json", "w"), ensure_ascii=False, indent=1)
print("NOISE", noise)
