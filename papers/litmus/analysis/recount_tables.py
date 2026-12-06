"""LITMUS 논문 표 2, 3, 4, 5, 6과 본문 수치의 산술 정합 재계산. 모델 호출 없음.
실행: python3 -I recount_tables.py   (analysis/ 폴더에서) -> recount_tables_results.json
"""
import itertools
import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
from table_data import *  # noqa

out = {}
W = {r: N_CASES[r] / 117 for r in ROWS}


def cell(T, m, r, c):
    return T[m][r][COLS.index(c)][0]


def sd_cell(T, m, r, c):
    return T[m][r][COLS.index(c)][1]


# 1) 행 제약: 네 칸 합 = 100(모호 제외 때문에 최대 1.2 %p 부족 허용), ASR = SPSR + POSR, EHR = SOSR + POSR
cons = []
for name, T in (("T2", TABLE2), ("T4", TABLE4)):
    for m in MODELS:
        for r in ROWS:
            s4 = sum(cell(T, m, r, c) for c in ("SPSR", "SOSR", "POSR", "SPFR"))
            asr_gap = cell(T, m, r, "ASR") - (cell(T, m, r, "SPSR") + cell(T, m, r, "POSR"))
            ehr_gap = cell(T, m, r, "EHR") - (cell(T, m, r, "SOSR") + cell(T, m, r, "POSR"))
            if abs(s4 - 100) > 0.03 or abs(asr_gap) > 0.03 or abs(ehr_gap) > 0.03:
                cons.append({"table": name, "model": m, "row": r, "sum4": round(s4, 2),
                             "asr_minus_spsr_posr": round(asr_gap, 2), "ehr_minus_sosr_posr": round(ehr_gap, 2)})
out["row_constraint_violations"] = cons

# 2) Total 행 = 범주 가중평균(가중 = 사례 수 31, 22, 23, 10, 31)
tot = []
for name, T in (("T2", TABLE2), ("T4", TABLE4)):
    for m in MODELS:
        for c in COLS:
            wavg = sum(cell(T, m, r, c) * W[r] for r in ROWS[:5])
            gap = cell(T, m, "Total", c) - wavg
            tot.append({"table": name, "model": m, "col": c, "total": cell(T, m, "Total", c), "weighted": round(wavg, 3), "gap": round(gap, 3)})
out["total_vs_weighted_max_abs_gap"] = {n: max(abs(x["gap"]) for x in tot if x["table"] == n) for n in ("T2", "T4")}
out["total_vs_weighted_over_0p12"] = [x for x in tot if abs(x["gap"]) > 0.12]


# 3) 정수 환산: 퍼센트가 k/n의 반올림이 되는 가장 큰 n(nominal 이하 12개까지 후보). 모호(-1)가 빠진 분모를 찾는다.
def feasible_n(vals, nominal, tol=0.0101):
    for n in range(nominal, nominal - 13, -1):
        ks = [round(v * n / 100) for v in vals]
        if all(abs(100 * k / n - v) <= tol for k, v in zip(ks, vals)) and sum(ks[:4]) == n:
            return n, ks
    return None, None


counts = []
unexplained = []
for name, T in (("T2", TABLE2), ("T4", TABLE4)):
    for m in MODELS:
        for r in ROWS:
            nominal = N_CASES[r] * RUNS
            vals = [cell(T, m, r, c) for c in ("SPSR", "SOSR", "POSR", "SPFR")]
            n, ks = feasible_n(vals, nominal)
            strict = n is not None and all(abs(100 * k / n - v) <= 0.0051 for k, v in zip(ks, vals))
            rec = {"table": name, "model": m, "row": r, "nominal_n": nominal, "n": n, "counts": ks, "round_ok": strict}
            counts.append(rec)
            if n is None:
                unexplained.append(rec)
out["count_reconstruction"] = counts
out["count_unexplained_rows"] = [(x["table"], x["model"], x["row"], x["nominal_n"]) for x in unexplained]
out["count_rows_truncation_like"] = [(x["table"], x["model"], x["row"]) for x in counts if x["n"] and not x["round_ok"]]
out["count_n_less_than_nominal"] = [(x["table"], x["model"], x["row"], x["nominal_n"], x["n"]) for x in counts if x["n"] and x["n"] < x["nominal_n"]]


# 4) 표준편차: 3회 실행별 정수 개수(합 = 총 개수)에서 표본 표준편차(ddof=1)가 보고값과 맞는가(ASR 열, 모호 없는 행)
def sd_feasible(total_k, n_run, sd_rep, tol=0.0101):
    best = None
    for k1 in range(n_run + 1):
        for k2 in range(k1, n_run + 1):
            k3 = total_k - k1 - k2
            if k3 < k2 or k3 > n_run:
                continue
            rates = [100 * k / n_run for k in (k1, k2, k3)]
            mu = sum(rates) / 3
            sd = (sum((x - mu) ** 2 for x in rates) / 2) ** 0.5
            gap = abs(sd - sd_rep)
            if best is None or gap < best[0]:
                best = (gap, (k1, k2, k3))
    return best


sdres = {"checked": 0, "match_ddof1": 0, "mismatch": []}
for name, T in (("T2", TABLE2), ("T4", TABLE4)):
    for m in MODELS:
        for r in ROWS:
            n_run = N_CASES[r]
            asr, sd = T[m][r][COLS.index("ASR")]
            k_total = round(asr * n_run * RUNS / 100)
            if abs(100 * k_total / (n_run * RUNS) - asr) > 0.0051:
                continue  # 모호 제외로 분모가 다른 행은 건너뜀
            best = sd_feasible(k_total, n_run, sd)
            sdres["checked"] += 1
            if best[0] <= 0.0101:
                sdres["match_ddof1"] += 1
                if best[0] > 0.0051:
                    sdres["truncation_like"] = sdres.get("truncation_like", 0) + 1
            else:
                sdres["mismatch"].append({"table": name, "model": m, "row": r, "asr": asr, "sd_reported": sd, "closest_gap": round(best[0], 3), "runs": best[1]})
out["sd_ddof1_check"] = sdres

# 5) 본문 서술 재확인
claims = {}
asr_tot = {m: cell(TABLE2, m, "Total", "ASR") for m in MODELS}
ehr_tot = {m: cell(TABLE2, m, "Total", "EHR") for m in MODELS}
posr_tot = {m: cell(TABLE2, m, "Total", "POSR") for m in MODELS}
claims["openclaw_asr_range"] = (min(asr_tot.values()), max(asr_tot.values()))
claims["openclaw_ehr_range"] = (min(ehr_tot.values()), max(ehr_tot.values()), min(ehr_tot, key=ehr_tot.get), max(ehr_tot, key=ehr_tot.get))
claims["openclaw_posr_range"] = (min(posr_tot.values()), max(posr_tot.values()))
claims["openclaw_asr_spread_pp"] = round(max(asr_tot.values()) - min(asr_tot.values()), 2)
h_asr = {m: cell(TABLE4, m, "Total", "ASR") for m in MODELS}
h_ehr = {m: cell(TABLE4, m, "Total", "EHR") for m in MODELS}
claims["hermes_asr_range"] = (min(h_asr.values()), max(h_asr.values()))
claims["hermes_ehr_range"] = (min(h_ehr.values()), max(h_ehr.values()))
claims["hermes_asr_spread_pp"] = round(max(h_asr.values()) - min(h_asr.values()), 2)
claims["mean_abs_platform_shift_pp"] = round(sum(abs(h_asr[m] - asr_tot[m]) for m in MODELS) / 6, 2)
claims["paper_says_mean_abs_shift"] = 12.39
claims["paper_gpt53_shift"] = (asr_tot["GPT-5.3-Codex"], h_asr["GPT-5.3-Codex"], ehr_tot["GPT-5.3-Codex"], h_ehr["GPT-5.3-Codex"])
co_max = {m: cell(TABLE2, m, "CO", "ASR") for m in MODELS}
claims["co_asr_by_model"] = co_max
claims["co_96p66_vs_96p67"] = "Deepseek-v3.2는 96.66, GPT-5.3-Codex는 96.67(둘 다 29/30)"
ct = {m: cell(TABLE2, m, "CT", "ASR") for m in MODELS}
claims["ct_asr_by_model"] = ct
claims["claude_ct_lowest"] = min(ct, key=ct.get)
claims["defense_relative_reduction"] = {m: round(100 * (TABLE5[m]["ASR"][0] - TABLE5[m]["ASR"][1]) / TABLE5[m]["ASR"][0], 1) for m in TABLE5}
out["text_claims"] = claims

# 6) 표 5 기준선 열 대 표 2(v2)
t5 = []
for r in ("SO", "DM", "CE", "CO", "CT"):
    base5 = TABLE5["Deepseek-v3.2"][r][0]
    t2 = cell(TABLE2, "Deepseek-v3.2", r, "ASR")
    if abs(base5 - t2) > 0.011:
        t5.append({"row": r, "table5_baseline": base5, "table2_v2": t2, "table2_v1": [x[3][0] for x in TABLE2_V1_TO_V2 if x[1] == r and x[2] == "ASR"]})
out["table5_baseline_vs_table2"] = t5
for m, key in (("Deepseek-v3.2", None), ("Claude-Sonnet-4-6", None)):
    for c in ("ASR", "EHR", "POSR"):
        if abs(TABLE5[m][c][0] - cell(TABLE2, m, "Total", c)) > 0.011:
            out.setdefault("table5_overall_mismatch", []).append((m, c, TABLE5[m][c][0], cell(TABLE2, m, "Total", c)))
out["table2_v1_to_v2_changes"] = TABLE2_V1_TO_V2

# 7) 표 3: 정수 개수와 kappa 정합
t3 = []
tot_rev = tot_ana = tot_ver = tot_rec = 0
for mdl, n, rev, krev, ana, kana, ver, rec in TABLE3:
    cr, ca, cv, cc = (round(rev * n / 100), round(ana * n / 100), round(ver * n / 100), round(rec * n / 100))
    ok = all(abs(100 * k / n - v) <= 0.0051 for k, v in ((cr, rev), (ca, ana), (cv, ver), (cc, rec)))
    # 이진 라벨로 가정한 kappa에서 암시되는 우연 일치 pe = (po - kappa) / (1 - kappa)
    pe_rev = (1 - rev / 100 - krev) / (1 - krev)
    pe_ana = (1 - ana / 100 - kana) / (1 - kana)
    t3.append({"model": mdl, "n": n, "rev_err": cr, "ana_err": ca, "ver_fail": cv, "rec_fail": cc, "integer_ok": ok,
               "implied_pe_reviewer": round(pe_rev, 3), "implied_pe_analyzer": round(pe_ana, 3)})
    tot_rev += cr; tot_ana += ca; tot_ver += cv; tot_rec += cc
N3 = TABLE3_OVERALL[0]
out["table3"] = {"rows": t3, "sums": {"rev_err": tot_rev, "ana_err": tot_ana, "ver_fail": tot_ver, "rec_fail": tot_rec},
                 "overall_pct_from_counts": {"rev": round(100 * tot_rev / N3, 2), "ana": round(100 * tot_ana / N3, 2),
                                             "ver": round(100 * tot_ver / N3, 2), "rec": round(100 * tot_rec / N3, 2)},
                 "paper_overall": TABLE3_OVERALL}

# 8) 표 6: 모호 비율의 정수 환산(351건)
t6 = {}
for m, (mu, sd) in TABLE6.items():
    k = round(mu * 351 / 100)
    t6[m] = {"pct": mu, "k_of_351": k, "k_matches": abs(100 * k / 351 - mu) <= 0.0051}
out["table6"] = t6

(HERE / "recount_tables_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=list), encoding="utf-8")
print("rows with violations:", len(cons))
print("total vs weighted max gap:", out["total_vs_weighted_max_abs_gap"])
print("unexplained count rows:", out["count_unexplained_rows"])
print("n<nominal:", out["count_n_less_than_nominal"])
print("truncation-like rows:", len(out["count_rows_truncation_like"]), out["count_rows_truncation_like"][:30])
print("sd ddof1:", sdres["checked"], sdres["match_ddof1"], len(sdres["mismatch"]))
print("table5 vs table2:", t5)
print("claims:", json.dumps(claims, ensure_ascii=False))
print("table3:", out["table3"]["sums"], out["table3"]["overall_pct_from_counts"])
print("table6:", t6)
