"""표 산술 재계산: 합계, 비율, Wilson, 비용·토큰 대응, 상한 민감도. 입력은 table_data.py. 실행: python3 -I recount_tables.py"""
import json, math, os, sys
from itertools import combinations
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from table_data import *
from scipy.stats import fisher_exact

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]

R = {}
# 1) 표 3 API 지출 합계 대 표 6, 8, 7, 18에서 다시 합산
chk = {}
chk["tb_frontier"] = round(sum(T6[(s, "default", e)][1] for s in ("spell", "codex") for e in ("low", "medium", "high")), 2)
chk["tb_coding"] = round(sum(T6[("spell", "coding", e)][1] for e in ("low", "medium", "high")), 2)
chk["swe_frontier"] = round(sum(v[1] for v in T8.values()), 2)
chk["opus_tb"] = round(T7["spell"][1] + T7["claude_code"][1], 2)
chk["longbench"] = round(T18["longbench"]["spell"][2] + T18["longbench"]["codex"][2], 2)
chk["appworld"] = round(T18["appworld"]["spell"][2] + T18["appworld"]["codex"][2], 2)
chk["mini_tb"] = T9["tb"]["mini"][1]; chk["mini_swe"] = T9["swe"]["mini"][1]
R["table3_spend_vs_sum"] = {k: {"table3": T3_SPEND[k], "resum": v, "match": abs(T3_SPEND[k] - v) < 0.006} for k, v in chk.items()}
R["table3_spend_total_reported_rows"] = round(sum(T3_SPEND.values()), 2)

# 2) 표 7, 9, 2 분할표 정합
s6, c6, both, none = T7["split"]
R["table7_split"] = {"spell_total": s6 + both, "cc_total": c6 + both, "n": s6 + c6 + both + none}
R["mini_pairs"] = {}
for b, (common, mini_only, spell_only, p) in MINI_PAIRS.items():
    R["mini_pairs"][b] = {"spell": common + spell_only, "mini": common + mini_only,
                          "table9_spell": T9[b]["spell"][0], "table9_mini": T9[b]["mini"][0]}
for m, g in T2G.items():
    R.setdefault("table2_totals", {})[m] = {"full": sum(v[0] for v in g.values()), "partial": sum(v[1] for v in g.values()),
                                             "none": sum(v[2] for v in g.values()),
                                             "valid": sum(v[0] + v[1] for v in g.values()), "n": 8 * len(g)}

# 3) 표 6, 8 비율과 Wilson, 본문 문장 재계산
R["tb_rows"] = {f"{k[0]}|{k[1]}|{k[2]}": {"resolved": v[0], "pct": round(100 * v[0] / N_TB, 1), "wilson": wilson(v[0], N_TB),
                "cost": v[1], "usd_per_resolved": round(v[1] / v[0], 3)} for k, v in T6.items()}
R["swe_rows"] = {f"{k[0]}|{k[1]}": {"resolved": v[0], "pct": round(100 * v[0] / N_SWE, 1), "wilson": wilson(v[0], N_SWE),
                 "cost": v[1], "usd_per_resolved": round(v[1] / v[0], 3)} for k, v in T8.items()}
cod = {e: round(100 * (T6[("spell", "coding", e)][1] / T6[("spell", "default", e)][1] - 1), 1) for e in ("low", "medium", "high")}
R["coding_cost_change_pct"] = cod  # 본문: +56, +6, -7
R["effort_token_change_pct"] = {
    "spell_tb_high_vs_low": round(100 * (T6[("spell", "default", "high")][2] / T6[("spell", "default", "low")][2] - 1), 1),
    "spell_swe_high_vs_low": round(100 * (T8[("spell", "high")][2] / T8[("spell", "low")][2] - 1), 1),
    "codex_tb_high_vs_low": round(100 * (T6[("codex", "default", "high")][2] / T6[("codex", "default", "low")][2] - 1), 1),
    "codex_swe_high_vs_low": round(100 * (T8[("codex", "high")][2] / T8[("codex", "low")][2] - 1), 1)}

# 4) 토큰·비용 비율 (본문 "약 4배 적음", "비용 격차는 더 작음")
ratios = {}
for b, tbl in (("tb", T6), ("swe", T8)):
    for e in ("low", "medium", "high"):
        sp = tbl[("spell", "default", e)] if b == "tb" else tbl[("spell", e)]
        co = tbl[("codex", "default", e)] if b == "tb" else tbl[("codex", e)]
        ratios[f"{b}|{e}"] = {"token_ratio_codex_over_spell": round(co[2] / sp[2], 2), "cost_ratio_codex_over_spell": round(co[1] / sp[1], 2)}
R["ratios_by_effort"] = ratios
med_tok = {b: ratios[f"{b}|medium"]["token_ratio_codex_over_spell"] for b in ("tb", "swe")}
pooled = (T6[("codex", "default", "medium")][2] + T8[("codex", "medium")][2]) / (T6[("spell", "default", "medium")][2] + T8[("spell", "medium")][2])
R["token_ratio_medium"] = {"tb": med_tok["tb"], "swe": med_tok["swe"], "pooled_sum_ratio": round(pooled, 2),
                           "geometric_mean": round(math.sqrt(med_tok["tb"] * med_tok["swe"]), 2), "paper_text": "about 4x"}
R["token_ratio_all_four_benchmarks_medium"] = {b: round(T18[b]["codex"][3] / T18[b]["spell"][3], 2) for b in T18}
R["cost_ratio_all_four_benchmarks_medium"] = {b: round(T18[b]["codex"][2] / T18[b]["spell"][2], 2) for b in T18}

# 5) 표 12: 평균 토큰 x 가격 대 보고 비용
t12 = {}
for (b, s), (res, n, cost, un, ca, out, tot) in T12.items():
    est = n * (un * 1e3 * PRICE_GPT54["in"] + ca * 1e3 * PRICE_GPT54["cached"] + out * 1e3 * PRICE_GPT54["out"]) / 1e6
    implied_out = (cost / n - (un * 1e3 * PRICE_GPT54["in"] + ca * 1e3 * PRICE_GPT54["cached"]) / 1e6) / PRICE_GPT54["out"] * 1e6 / 1e3
    t12[f"{b}|{s}"] = {"reported_cost": cost, "token_priced_cost": round(est, 2), "ratio_reported_over_priced": round(cost / est, 2),
                       "listed_output_k": out, "implied_output_k_if_cost_correct": round(implied_out, 1),
                       "listed_total_k": tot, "sum_of_columns_k": un + ca + out,
                       "total_x_n_M": round(tot * n / 1000, 2)}
R["table12_cost_recompute"] = t12

# 6) $5/$10 상한 민감도: 표 14의 "비용 순서가 바뀌지 않는다"
spell_costs = {f"spell_{c}_{e}": T6[("spell", c, e)][1] for c in ("default", "coding") for e in ("low", "medium", "high")}
codex_orig = {f"codex_{e}": T6[("codex", "default", e)][1] for e in ("low", "medium", "high")}
codex_rep = {f"codex_{e}": T14[e][2] for e in ("low", "medium", "high")}
flips = []
for sn, sc in spell_costs.items():
    for cn in codex_orig:
        a = sc > codex_orig[cn]; b = sc > codex_rep[cn]
        if a != b:
            flips.append({"spell_row": sn, "codex_row": cn, "spell": sc, "codex_observed": codex_orig[cn], "codex_repriced": codex_rep[cn],
                          "margin_usd_after": round(sc - codex_rep[cn], 2)})
R["cap_repricing_order_flips"] = flips
R["cap_repricing_flips_default_rows_only"] = [f for f in flips if "default" in f["spell_row"]]
R["table14_arith"] = {e: {"saving": round(v[1] - v[2], 2), "pct": round(100 * (v[1] - v[2]) / v[1], 1)} for e, v in T14.items()}

# 7) 오류 행과 분모: TB 상한 75/80, 오류 제외 정확도(표 10)
R["tb_error_floor_ceiling"] = {"shared_test_timeout_rows": 5, "max_resolved_if_all_other_pass": 75, "max_pct": round(100 * 75 / 80, 1),
    "spell_medium_non_error": {"errors_listed": 5 + 1, "resolved_over_non_error": [36, 80 - 6], "pct": round(100 * 36 / 74, 1)},
    "codex_medium_non_error": {"errors_listed": 5 + 1 + 1, "resolved_over_non_error": [39, 80 - 7], "pct": round(100 * 39 / 73, 1)}}


# 7b) 모델이 스스로 끝낸 실행 중 미해결 비율(성공 선언의 대리 지표: 명시적 주장이 아니라 종료 사실). 표 10의 오류 행 수 사용
st = {}
for name, n, res, errs in (("TB spell medium", 80, 36, 6), ("TB codex medium", 80, 39, 7), ("SWE spell medium", 300, 171, 0), ("SWE codex medium", 300, 172, 0),
                           ("SWE spell low", 300, 153, 5), ("SWE spell high", 300, 171, 3), ("SWE codex low", 300, 170, 1)):
    halted = n - errs
    st[name] = {"n": n, "error_rows": errs, "halted_by_itself": halted, "resolved": res, "halted_unresolved": halted - res,
                "halted_unresolved_pct_of_halted": round(100 * (halted - res) / halted, 1), "wilson": wilson(halted - res, halted)}
R["halted_but_unresolved_proxy"] = st

# 8) 그림 2 / 표 4: 32과제 모델 비교 (짝 없는 Fisher, 모든 쌍)
fig2 = {}
for bench, idx_res, n in (("tb", 0, 32), ("swe", 2, 31)):
    pairs = []
    for a, b in combinations(T4, 2):
        ka, kb = T4[a][idx_res], T4[b][idx_res]
        p = fisher_exact([[ka, n - ka], [kb, n - kb]])[1]
        pairs.append((p, a, b, ka, kb))
    pairs.sort()
    m = len(pairs)
    holm = []; run = 0.0
    for i, (p, a, b, ka, kb) in enumerate(pairs):
        run = max(run, min(1.0, (m - i) * p)); holm.append(run)
    fig2[bench] = {"n_pairs": m, "min_p_unadj": round(pairs[0][0], 4), "min_p_pair": f"{pairs[0][1]} {pairs[0][3]}/{n} vs {pairs[0][2]} {pairs[0][4]}/{n}",
                   "min_p_holm": round(holm[0], 3), "n_pairs_unadj_p_lt_0.05": sum(1 for p in pairs if p[0] < 0.05),
                   "n_pairs_holm_lt_0.05": sum(1 for h in holm if h < 0.05)}
    fig2[bench]["wilson"] = {k: wilson(v[idx_res], n) for k, v in T4.items()}
R["fig2_pairwise_fisher_unpaired"] = fig2
R["fig2_error_rates"] = {k: {"tb_err_pct": round(100 * v[1] / 32, 1), "swe_err_pct": round(100 * v[4] / 31, 1)} for k, v in T4.items()}
R["fig2_v1_vs_v3_gpt54"] = {"v1_swe_resolved": "23/32 (71.9%)", "v3_swe_resolved": "16/31 (51.6%)", "v1_tb": "16/32", "v3_tb": "17/32",
    "diff_pp_swe_subset_change": round(100 * (23 / 32 - 16 / 31), 1), "wilson_v1": wilson(23, 32), "wilson_v3": wilson(16, 31)}

# 9) 게임
g = {}
for k, (done, passed) in T1G.items():
    g[k] = {"completed": f"{done}/8", "trace_pass": f"{passed}/8", "trace_pass_wilson": wilson(passed, 8),
            "plausible_report_without_intended_orchestration": done - passed}
R["games_sync"] = g
R["games_async_wilson"] = {m: {"valid": sum(v[0] + v[1] for v in gm.values()), "n": 24, "wilson": wilson(sum(v[0] + v[1] for v in gm.values()), 24),
                                "full": sum(v[0] for v in gm.values()), "full_wilson": wilson(sum(v[0] for v in gm.values()), 24)} for m, gm in T2G.items()}
a1, a2 = sum(v[0] + v[1] for v in T2G["GPT-5.4"].values()), sum(v[0] + v[1] for v in T2G["GPT-5.6 Sol"].values())
R["games_async_gpt54_vs_sol_fisher_p"] = fisher_exact([[a1, 24 - a1], [a2, 24 - a2]])[1]

# 10) 표 15 대 공개 TSV는 trace_check.py, AppWorld 대 공개 TSV는 appworld_check.py
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recount_tables_results.json")
json.dump(R, open(out, "w"), indent=1, ensure_ascii=False)
print("wrote", out)
for k in ("table3_spend_vs_sum", "token_ratio_medium", "cap_repricing_order_flips", "table12_cost_recompute", "fig2_pairwise_fisher_unpaired", "games_sync", "games_async_wilson"):
    print(k, json.dumps(R[k], ensure_ascii=False)[:900])
