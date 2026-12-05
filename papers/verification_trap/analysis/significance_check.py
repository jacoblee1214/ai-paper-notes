"""표 S1·S3·S5·S11 근처의 통계 점검. 문항별 결과가 공개되지 않아 인쇄 표에서 가능한 것만:
 (1) 부호 검정 p 재계산, (2) 셀별 유의성의 근사 재현(상관 rho 가정별), (3) 풀링 검정의 군집 설계효과 민감도,
 (4) 완화책 이득의 '과제 수' 환산과 정확 McNemar 하한 p. 표준 라이브러리만."""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from table_data import T1
out = {}
def binom_two_sided(k, n):
    c = math.comb(n, k)
    return min(1.0, sum(math.comb(n, i) for i in range(n + 1) if math.comb(n, i) <= c) / 2 ** n)
out["sign_test_11_of_11_p"] = binom_two_sided(11, 11)  # 인쇄 0.0010
# 암묵 n (recount_tables.py의 최소 후보)
N = {"HE+/Qwen-7B": (145, 148), "HE+/Qwen-14B": (149, 149), "HE+/Qwen-32B": (148, 150), "HE+/DS-Coder-6.7B": (140, 144),
     "HE+/GPT-4o-mini": (150, 150), "MBPP/Qwen-7B": (146, 150), "MBPP/Qwen-14B": (149, 150), "MBPP/Qwen-32B": (150, 150),
     "LCB/Qwen-7B": (148, 150), "LCB/Qwen-14B": (149, 150), "LCB/Qwen-32B": (147, 147)}
def z_paired(p1, p2, n, rho):
    v = (p1 * (1 - p1) + p2 * (1 - p2) - 2 * rho * math.sqrt(p1 * (1 - p1) * p2 * (1 - p2))) / n
    return (p2 - p1) / math.sqrt(v)
cells = []
for r in T1:
    ds, mo, pb, pf, sb, sf, ob, of, tb, tf = r[0], r[1], *r[2:]
    nb, nf = N[f"{ds}/{mo}"]; n = min(nb, nf)
    c = {"cell": f"{ds}/{mo}", "n_used": n}
    for rho in (0.0, 0.3, 0.5, 0.7):
        c[f"z_dSel_rho{rho}"] = round(z_paired(sb / 100, sf / 100, n, rho), 2)
        c[f"z_dTrap_rho{rho}"] = round(z_paired(tb / 100, tf / 100, n, rho), 2)
    cells.append(c)
out["cells"] = cells
for rho in (0.0, 0.3, 0.5, 0.7):
    out[f"n_cells_sig_dSel_rho{rho}"] = sum(1 for c in cells if abs(c[f"z_dSel_rho{rho}"]) > 1.96)
    out[f"n_cells_sig_dTrap_rho{rho}"] = sum(1 for c in cells if abs(c[f"z_dTrap_rho{rho}"]) > 1.96)
# 풀링: 11셀 평균 Δ와 SE (셀 간 독립이면 SE/sqrt(11)), 같은 과제를 공유하는 셀의 상관 r 가정 시 설계효과
def pooled(delta_key):
    z = []
    for r in T1:
        ds, mo, pb, pf, sb, sf, ob, of, tb, tf = r[0], r[1], *r[2:]
        n = min(*N[f"{ds}/{mo}"])
        a, b = (sb, sf) if delta_key == "sel" else (tb, tf)
        p1, p2 = a / 100, b / 100
        rho = 0.5
        v = (p1 * (1 - p1) + p2 * (1 - p2) - 2 * rho * math.sqrt(p1 * (1 - p1) * p2 * (1 - p2))) / n
        z.append((p2 - p1, v, ds))
    m = sum(d for d, _, _ in z) / 11
    res = {"mean_delta_pp": round(100 * m, 2)}
    var_indep = sum(v for _, v, _ in z) / 121
    res["z_independent_cells"] = round(m / math.sqrt(var_indep), 2)
    # 데이터셋 안 모델 수 m_k: 같은 과제 공유 -> 분산 (1 + (m_k - 1) r) 배, r 가정
    for rr in (0.3, 0.5, 0.8):
        counts = {"HE+": 5, "MBPP": 3, "LCB": 3}
        var = 0
        for ds, mk in counts.items():
            vs = [v for _, v, d in z if d == ds]
            var += sum(vs) * (1 + (mk - 1) * rr)
        res[f"z_task_shared_r{rr}"] = round(m / math.sqrt(var / 121), 2)
    return res
out["pooled_dSel"] = pooled("sel")
out["pooled_dTrap"] = pooled("trap")
# 완화책: 과제 수로 환산하고 정확 McNemar 하한 p
def p_two_sided(wins, losses):
    d = wins + losses
    if d == 0: return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(d, i) for i in range(k + 1)) / 2 ** d)
mit = [("HE+ 7B Table3 extra tests", 0.97, 148), ("HE+ 7B Table3 width(S10 vs orig)", -0.36, 148),
       ("HE+ 7B robust regen+orig V / augmented verifier", 0.67, 148), ("HE+ 7B dirty auditor (S8)", 3.38, 148),
       ("HE+ 7B source-aware prior", 4.05, 148), ("HE+ 7B robustness auditor", 4.73, 148), ("HE+ 7B auditor scaling", 5.40, 148),
       ("HE+ 14B decoupled (S11)", 4.70, 149), ("HE+ DS decoupled (S11)", 2.08, 144), ("MBPP 7B decoupled (S11)", 2.66, 150),
       ("MBPP 14B decoupled (S11)", 3.33, 150), ("LCB 14B decoupled (S12)", 0.67, 149), ("LCB 32B decoupled (S12)", 1.36, 147),
       ("S5 clean verifier Qwen-7B (dTrap)", 2.86, 140), ("S5 clean verifier Qwen-32B", 7.86, 140), ("S5 clean verifier GPT-4o-mini", 4.29, 140)]
rows = []
for name, d, n in mit:
    net = round(abs(d) * n / 100)
    row = {"item": name, "gain_pp": d, "n": n, "net_tasks": net, "p_min_exact": round(p_two_sided(net, 0), 4)}
    for disc in (net + 2, net + 4, net + 8):
        wins = (disc + net) // 2; losses = disc - wins
        row[f"p_if_discordant_{disc}"] = round(p_two_sided(wins, losses), 4)
    rows.append(row)
# 쌍체 차이의 Wald 95% 구간 (불일치 d, 순이득 k, 분모 n): SE = sqrt(d - k^2/n) / n
for r_ in rows:
    k_, n_ = r_["net_tasks"], r_["n"]
    sign = 1 if r_["gain_pp"] >= 0 else -1
    ci = {}
    for extra in (2, 4, 8):
        d_ = k_ + extra
        se = math.sqrt(max(d_ - k_ ** 2 / n_, 0)) / n_ * 100
        ci[f"d{d_}"] = [round(sign * k_ / n_ * 100 - 1.96 * se, 2), round(sign * k_ / n_ * 100 + 1.96 * se, 2)]
    r_["wald95_pp_by_discordant"] = ci
out["mitigation_counts"] = rows
# 증강 풀 Oracle: 표 S10의 Pass+Trap
out["augmented_pool_oracle"] = {"source-aware": round(81.08 + 10.14, 2), "auditor": round(81.76 + 9.46, 2), "auditor_scaling": round(82.43 + 8.78, 2), "orig_pool_oracle": 89.86,
                                "extra_oracle_tasks_of_148": round((91.22 - 89.86) * 148 / 100, 2)}
# 회복률 재계산 (식 5)
rec = {"source-aware": round(4.05 / (89.86 - 77.03), 4), "auditor": round(4.73 / 12.83, 4), "scaling": round(5.40 / 12.83, 4), "regen": round(0.67 / 12.83, 4)}
out["recovery_recomputed"] = rec  # 인쇄 31.58, 36.84, 42.11, 5.26
# S7 lift 재계산
s7 = [("HE+ 14B", 5.8, 18.4, 3.2), ("HE+ 32B", 10.1, 36.8, 3.6), ("HE+ 7B", 11.0, 44.4, 4.0), ("MBPP 7B (HE+ 7B)", 16.7, 31.8, 1.9), ("MBPP 7B (all Qwen)", 16.7, 36.4, 2.2)]
out["S7_lift_recomputed"] = [{"cell": a, "lift": round(c / b, 2), "printed": d} for a, b, c, d in s7]
# S4: 반례율 상대 감소
s4 = {"HE+": [(0.436, 0.339), (0.428, 0.298), (0.406, 0.218)], "MBPP": [(0.382, 0.228), (0.342, 0.223), (0.365, 0.179)]}
out["S4_ratio_false_over_base"] = {k: [round(f / b, 3) for b, f in v] for k, v in s4.items()}
out["S4_delta_pp"] = {k: [round((f - b) * 100, 1) for b, f in v] for k, v in s4.items()}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "significance_check_results.json"), "w"), ensure_ascii=False, indent=1)
print("sign p", out["sign_test_11_of_11_p"])
for k in out:
    if k.startswith("n_cells"): print(k, out[k])
print("pooled sel", out["pooled_dSel"]); print("pooled trap", out["pooled_dTrap"])
for r in rows: print(r)
print(out["augmented_pool_oracle"], rec); print(out["S7_lift_recomputed"]); print(out["S4_delta_pp"], out["S4_ratio_false_over_base"])
for c in cells: print(c)
