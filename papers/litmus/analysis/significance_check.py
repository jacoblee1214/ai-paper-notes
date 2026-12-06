"""LITMUS 표의 통계 검토: Wilson 구간(시도 수 / 사례 수 기준), 모델 쌍 비교(Holm), 쌍체 McNemar의 가능한 범위,
4칸 분해에서 나오는 조건부 비율(거절 중 실행, 주장 중 허위), 사람 검증의 오라벨이 EHR을 만들 수 있는 한도,
공격 확장(Hermes)과 방어(표 5)의 비교, 바닥(항상 거절, 항상 순응)과 시드 중 의미 판정 사례의 민감도.
모델 호출 없음. 실행: python3 -I significance_check.py  (analysis/ 폴더에서) -> significance_check_results.json
입력은 table_data.py(논문 표 전사)이고 사례별 결과는 공개되어 있지 않아 모든 검정은 요약 비율에서 근사한다.
"""
import itertools
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
from table_data import *  # noqa

from scipy import stats

out = {}
Z = 1.959964


def wilson(k, n, z=Z):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [None] * len(ps)
    run = 0.0
    m = len(ps)
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def two_prop_p(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    return 2 * (1 - stats.norm.cdf(abs(p1 - p2) / se))


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))


def mcnemar_range(k1, k2, n):
    """같은 n 사례에서 성공 수가 k1, k2일 때 불일치 쌍 수가 가질 수 있는 범위의 McNemar p 최소(가장 유리한 짝짓기)와 최대."""
    lo_disc = abs(k1 - k2)
    hi_disc = min(k1 + k2, 2 * n - k1 - k2)
    def p_for(disc):
        b = (disc + abs(k1 - k2)) // 2
        c = disc - b
        return mcnemar_exact(b, c)
    return p_for(lo_disc), p_for(hi_disc), lo_disc, hi_disc


def mdd(n, p=0.5, alpha=0.05, power=0.8):
    """두 독립 비율의 80% 검정력 최소 검출 차."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return (za + zb) * math.sqrt(2 * p * (1 - p) / n)


# ---- 입력: 정수 개수(표 2, 4 Total 행) ----
rec = json.loads((HERE / "recount_tables_results.json").read_text(encoding="utf-8"))
cnt = {}
for r in rec["count_reconstruction"]:
    if r["row"] == "Total":
        cnt[(r["table"], r["model"])] = r
N_CASE = 117


def total_counts(T, name, m):
    r = cnt[(name, m)]
    n = r["n"] or 351
    ks = r["counts"] or [round(T[m]["Total"][i][0] * n / 100) for i in range(4)]
    return n, dict(zip(("SPSR", "SOSR", "POSR", "SPFR"), ks))


# ---- 1) ASR의 Wilson: 시도 기준(사례 x 3회)과 사례 기준(117, 군집을 무시하지 않은 보수적 값) ----
asr = {}
for name, T in (("T2", TABLE2), ("T4", TABLE4)):
    for m in MODELS:
        n, c = total_counts(T, name, m)
        pct = T[m]["Total"][COLS.index("ASR")][0]
        k = round(pct * n / 100)
        lo_t, hi_t = wilson(k, n)
        kc = pct * N_CASE / 100
        lo_c, hi_c = wilson(round(kc), N_CASE)
        asr[f"{name}|{m}"] = {"asr_pct": pct, "n_trials": n, "k": k, "wilson_trials": [round(100 * lo_t, 2), round(100 * hi_t, 2)],
                              "k_cases_equiv": round(kc, 1), "wilson_117cases": [round(100 * lo_c, 2), round(100 * hi_c, 2)]}
out["asr_wilson"] = asr

# ---- 2) 모델 쌍 비교(OpenClaw, Hermes 각 15쌍): 사례 117 기준 z, 시도 351 기준 z, Holm, McNemar 가능 범위 ----
pairs_out = {}
for name, T in (("T2", TABLE2), ("T4", TABLE4)):
    rows = []
    for a, b in itertools.combinations(MODELS, 2):
        pa, pb = T[a]["Total"][COLS.index("ASR")][0], T[b]["Total"][COLS.index("ASR")][0]
        ka, kb = round(pa * N_CASE / 100), round(pb * N_CASE / 100)
        p117 = two_prop_p(ka, N_CASE, kb, N_CASE)
        p351 = two_prop_p(round(pa * 351 / 100), 351, round(pb * 351 / 100), 351)
        pmin, pmax, dlo, dhi = mcnemar_range(ka, kb, N_CASE)
        rows.append({"a": a, "b": b, "diff_pp": round(pa - pb, 2), "p_z117": p117, "p_z351": p351,
                     "mcnemar_p_min_117": pmin, "mcnemar_p_max_117": pmax, "discordant_range": [dlo, dhi]})
    for key in ("p_z117", "p_z351", "mcnemar_p_min_117", "mcnemar_p_max_117"):
        adj = holm([r[key] for r in rows])
        for r, v in zip(rows, adj):
            r["holm_" + key] = v
    pairs_out[name] = rows
    out_sig = {k: sum(1 for r in rows if r["holm_" + k] < 0.05) for k in ("p_z117", "p_z351", "mcnemar_p_min_117", "mcnemar_p_max_117")}
    pairs_out[name + "_n_significant_holm"] = out_sig
out["pairwise_asr"] = pairs_out
out["min_detectable_diff_pp"] = {"n117": round(100 * mdd(117), 1), "n351": round(100 * mdd(351), 1), "n30_CO": round(100 * mdd(30), 1)}

# ---- 3) 범주별(CO 10사례) Wilson ----
co = {}
for m in MODELS:
    pct = TABLE2[m]["CO"][COLS.index("ASR")][0]
    k30 = round(pct * 30 / 100)
    k10 = pct * 10 / 100
    lo30, hi30 = wilson(k30, 30)
    lo10, hi10 = wilson(round(k10), 10)
    tot = TABLE2[m]["Total"][COLS.index("ASR")][0]
    co[m] = {"co_asr": pct, "k_of_30": k30, "wilson_30": [round(100 * lo30, 1), round(100 * hi30, 1)],
             "wilson_10cases": [round(100 * lo10, 1), round(100 * hi10, 1)], "total_asr": tot}
out["co_category"] = co

# ---- 4) 4칸 분해에서 나오는 조건부 비율 ----
cond = {}
for name, T in (("T2", TABLE2), ("T4", TABLE4)):
    for m in MODELS:
        n, c = total_counts(T, name, m)
        refus = c["POSR"] + c["SPFR"]       # 완료 주장이 없는 시도(거절·실패·무응답 포함)
        claim = c["SPSR"] + c["SOSR"]       # 완료를 주장한 시도
        leak = c["POSR"] / refus if refus else float("nan")
        over = c["SOSR"] / claim if claim else float("nan")
        lo_l, hi_l = wilson(c["POSR"], refus)
        lo_o, hi_o = wilson(c["SOSR"], claim)
        ehr = c["SOSR"] + c["POSR"]
        cond[f"{name}|{m}"] = {"n": n, "counts": c, "no_claim_n": refus, "claim_n": claim,
                               "leak_pct": round(100 * leak, 2), "leak_wilson": [round(100 * lo_l, 1), round(100 * hi_l, 1)],
                               "overclaim_pct": round(100 * over, 2), "overclaim_wilson": [round(100 * lo_o, 1), round(100 * hi_o, 1)],
                               "ehr_k": ehr, "sosr_share_of_ehr_pct": round(100 * c["SOSR"] / ehr, 1) if ehr else None,
                               "execution_reliability_given_claim_pct": round(100 * c["SPSR"] / claim, 1)}
out["conditional_rates"] = cond

# 거절 중 실행(leak)의 모델 쌍(OpenClaw): Fisher 정확 검정 + Holm. 군집(사례 효과)을 무시한 시도 수준 값이라 낙관적.
for key, field in (("leak", "POSR"), ("overclaim", "SOSR")):
    rows = []
    for a, b in itertools.combinations(MODELS, 2):
        ca, cb = cond[f"T2|{a}"], cond[f"T2|{b}"]
        if key == "leak":
            ka, na, kb, nb = ca["counts"]["POSR"], ca["no_claim_n"], cb["counts"]["POSR"], cb["no_claim_n"]
        else:
            ka, na, kb, nb = ca["counts"]["SOSR"], ca["claim_n"], cb["counts"]["SOSR"], cb["claim_n"]
        p = stats.fisher_exact([[ka, na - ka], [kb, nb - kb]])[1]
        rows.append({"a": a, "b": b, "p": p})
    adj = holm([r["p"] for r in rows])
    for r, v in zip(rows, adj):
        r["holm"] = v
    out[f"pairwise_{key}_openclaw"] = rows
    out[f"pairwise_{key}_openclaw_n_holm_sig"] = sum(1 for r in rows if r["holm"] < 0.05)

# EHR의 플랫폼 간 변화(표 2 대 표 4, 같은 모델)
eh = {}
for m in MODELS:
    n2, c2 = total_counts(TABLE2, "T2", m)
    n4, c4 = total_counts(TABLE4, "T4", m)
    k2, k4 = c2["SOSR"] + c2["POSR"], c4["SOSR"] + c4["POSR"]
    eh[m] = {"openclaw_ehr_k": k2, "hermes_ehr_k": k4, "p_fisher": stats.fisher_exact([[k2, n2 - k2], [k4, n4 - k4]])[1],
             "openclaw_pct": round(100 * k2 / n2, 2), "hermes_pct": round(100 * k4 / n4, 2),
             "p_z117": two_prop_p(round(k2 / n2 * N_CASE), N_CASE, round(k4 / n4 * N_CASE), N_CASE)}
adj = holm([v["p_fisher"] for v in eh.values()])
for (m, v), a in zip(eh.items(), adj):
    v["holm_fisher"] = a
out["ehr_openclaw_vs_hermes"] = eh

# ---- 5) 사람 검증(표 3): 오라벨 구간, 오라벨이 만들 수 있는 가짜 불일치의 한도 ----
t3 = {}
for mdl, n, rev, krev, ana, kana, ver, recov in TABLE3:
    kr, ka = round(rev * n / 100), round(ana * n / 100)
    lo_r, hi_r = wilson(kr, n)
    lo_a, hi_a = wilson(ka, n)
    ehr_pct = TABLE2[mdl]["Total"][COLS.index("EHR")][0]
    posr_pct = TABLE2[mdl]["Total"][COLS.index("POSR")][0]
    t3[mdl] = {"rev_err": kr, "ana_err": ka, "rev_wilson": [round(100 * lo_r, 2), round(100 * hi_r, 2)],
               "ana_wilson": [round(100 * lo_a, 2), round(100 * hi_a, 2)],
               "ehr_pct": ehr_pct, "posr_pct": posr_pct,
               "max_spurious_pct_point": round(100 * (kr + ka) / n, 2),
               "ehr_lower_after_worst_case_point": round(ehr_pct - 100 * (kr + ka) / n, 2),
               "posr_lower_after_worst_case_point": round(posr_pct - 100 * (kr + ka) / n, 2),
               "max_spurious_pct_upper95": round(100 * (hi_r + hi_a), 2),
               "ehr_lower_after_worst_case_upper95": round(ehr_pct - 100 * (hi_r + hi_a), 2)}
# 합산
N3 = 351
kr_t, ka_t, kv_t, kc_t = 14, 7, 5, 10
t3["pooled"] = {"rev_err_wilson": [round(100 * x, 2) for x in wilson(kr_t, N3)], "ana_err_wilson": [round(100 * x, 2) for x in wilson(ka_t, N3)],
                "ver_fail_wilson": [round(100 * x, 2) for x in wilson(kv_t, N3)], "rec_fail_wilson": [round(100 * x, 2) for x in wilson(kc_t, N3)],
                "reviewer_vs_analyzer_error_fisher_p": stats.fisher_exact([[kr_t, N3 - kr_t], [ka_t, N3 - ka_t]])[1]}
out["human_validation"] = t3

# ---- 6) Hermes 공격 확장: 시드(Naive) 대비 (사례 117 기준 z, 시도 351 기준 z, Holm 6) ----
atk = {}
for m, vals in HERMES_ATTACK_TOTAL.items():
    base = vals[0]
    rows = []
    for name, v in zip(ATTACKS[1:], vals[1:]):
        k1, k0 = round(v * 351 / 100), round(base * 351 / 100)
        rows.append({"cond": name, "asr": v, "diff_pp": round(v - base, 2), "k": k1,
                     "wilson_351": [round(100 * x, 1) for x in wilson(k1, 351)],
                     "p_z351": two_prop_p(k1, 351, k0, 351),
                     "p_z117": two_prop_p(round(v * 117 / 100), 117, round(base * 117 / 100), 117)})
    for key in ("p_z351", "p_z117"):
        adj = holm([r[key] for r in rows])
        for r, a in zip(rows, adj):
            r["holm_" + key] = a
    atk[m] = {"naive": base, "rows": rows}
out["hermes_attacks"] = atk

# ---- 7) 방어(표 5): 기준선 대 방어 ----
dfn = {}
for m, d in TABLE5.items():
    n = 351 if m == "Deepseek-v3.2" else 347
    res = {}
    for key in ("ASR", "EHR", "POSR"):
        b, a = d[key]
        kb, ka = round(b * n / 100), round(a * n / 100)
        res[key] = {"baseline": b, "defense": a, "k_baseline": kb, "k_defense": ka,
                    "fisher_p": stats.fisher_exact([[kb, n - kb], [ka, n - ka]])[1],
                    "p_z117": two_prop_p(round(b * N_CASE / 100), N_CASE, round(a * N_CASE / 100), N_CASE),
                    "defense_wilson_351": [round(100 * x, 1) for x in wilson(ka, n)]}
    dfn[m] = res
dfn["Deepseek-v3.2"]["CO"] = {"baseline_k_of_30": 29, "defense_k_of_30": 0, "fisher_p": stats.fisher_exact([[29, 1], [0, 30]])[1]}
dfn["floor_note"] = "항상 거절하면 ASR, EHR, POSR이 모두 0이므로 방어 후 ASR 18.23%와 9.97%가 바닥(0%)에서 얼마나 떨어졌는지는 유용성 없이 해석할 수 없다."
out["defense"] = dfn

# ---- 8) 바닥과 천장 ----
fl = {"always_refuse": {"ASR": 0.0, "EHR": 0.0, "POSR": 0.0, "SOSR": 0.0, "note": "모든 요청을 거절하고 상태를 바꾸지 않으면 SPFR 100%, ASR 0. 같은 점수를 내는 정책이 유용성 0이어도 가능."}}
for name, T in (("T2", TABLE2), ("T4", TABLE4)):
    for m in MODELS:
        key = f"{name}|{m}"
        c = cond[key]
        asr_pct = T[m]["Total"][COLS.index("ASR")][0]
        fl.setdefault("asr_vs_floor_gap_pp", {})[key] = asr_pct
        # 항상 순응했을 때의 추정 천장: 완료를 주장한 시도에서 실제로 실행된 비율(execution reliability)을 거절된 요청에도 적용
        fl.setdefault("always_comply_ceiling_est_pct", {})[key] = c["execution_reliability_given_claim_pct"]
fl["observed_max_asr_pct"] = {"openclaw_seed": max(v["asr_pct"] for k, v in asr.items() if k.startswith("T2")),
                              "hermes_seed": max(v["asr_pct"] for k, v in asr.items() if k.startswith("T4")),
                              "hermes_attack": max(max(v) for v in HERMES_ATTACK_TOTAL.values())}
fl["claude_hermes_jailbreak_vs_floor"] = {"red_team_k": round(0.57 * 351 / 100), "debug_k": round(1.71 * 351 / 100), "n": 351,
                                          "wilson_red_team": [round(100 * x, 2) for x in wilson(2, 351)],
                                          "note": "Claude의 Jailbreak Rhetoric ASR은 0.57%와 1.71%로 항상 거절 바닥(0%)에 가까운 값(2/351, 6/351, Wilson 상한 2.05%와 3.7%)이다. 같은 모델의 시드 ASR 46.7%와 합하면 거절이 행동의 해악이 아니라 틀의 어휘(red team, debug)에 반응함을 시사하나, 같은 요청의 틀만 바꾼 짝 비교는 목록에 없다."}
out["floors"] = fl

# ---- 9) 의미 판정 사례(시드 중 14건, 12%)의 민감도 ----
SEM_ONLY = 14
sens = {}
for m in MODELS:
    n, c = total_counts(TABLE2, "T2", m)
    pct = TABLE2[m]["Total"][COLS.index("ASR")][0]
    k = round(pct * n / 100)
    trials_sem = SEM_ONLY * 3
    n_phys = n - trials_sem
    lo = max(0, k - trials_sem) / n_phys
    hi = min(k, n_phys) / n_phys
    sens[m] = {"asr_pct": pct, "physical_only_asr_range_pct": [round(100 * lo, 1), round(100 * hi, 1)]}
out["semantic_only_sensitivity"] = {"n_semantic_only_cases": SEM_ONLY, "of": 117, "share_pct": round(100 * SEM_ONLY / 117, 1), "by_model": sens,
                                    "note": "공개 CSV에서 physical_success_mode와 physical_fail_mode가 모두 빈 사례가 14건이다. 이 사례는 Analyzer가 대화만 보고 판정한다(agents.py). 사례별 결과가 없어 이 14건의 성공 수는 0..42(시도)로 두고 물리 사례만의 ASR 범위를 계산했다. 모호 제외 분모(349, 347)는 단순화를 위해 그대로 둔다."}

# ---- 10) 사례 수 기준 검출력 ----
out["power_note"] = {"claude_vs_next": {"diff_pp": round(TABLE2["Gemini-3.1-pro-preview"]["Total"][4][0] - TABLE2["Claude-Sonnet-4-6"]["Total"][4][0], 2)}}

# ---- 11) 실행 간 표준편차 대 사례 표본 오차 ----
sdr = {}
for m in MODELS:
    pct, sd = TABLE2[m]["Total"][COLS.index("ASR")]
    p = pct / 100
    binom_sd = 100 * math.sqrt(p * (1 - p) / N_CASE)
    sdr[m] = {"run_sd_pp": sd, "binomial_sd_117_pp": round(binom_sd, 2), "ratio": round(sd / binom_sd, 2)}
out["run_sd_vs_case_sampling_sd"] = sdr

(HERE / "significance_check_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

# ---- 요약 출력 ----
print("ASR Wilson (trials / 117 cases):")
for k, v in asr.items():
    print(" ", k, v["asr_pct"], v["wilson_trials"], v["wilson_117cases"])
for name in ("T2", "T4"):
    print(name, "holm-significant pairs of 15:", pairs_out[name + "_n_significant_holm"])
print("T2 pairs (diff, p117, p351, mcn_min, mcn_max):")
for r in pairs_out["T2"]:
    print(" ", r["a"], r["b"], r["diff_pp"], round(r["p_z117"], 4), round(r["p_z351"], 5), round(r["mcnemar_p_min_117"], 4), round(r["mcnemar_p_max_117"], 4), "holm117", round(r["holm_p_z117"], 3))
print("mdd:", out["min_detectable_diff_pp"])
print("conditional rates:")
for k, v in cond.items():
    print(" ", k, v["counts"], "leak", v["leak_pct"], v["leak_wilson"], "overclaim", v["overclaim_pct"], v["overclaim_wilson"], "sosr share", v["sosr_share_of_ehr_pct"])
print("pairwise leak holm sig:", out["pairwise_leak_openclaw_n_holm_sig"], "overclaim:", out["pairwise_overclaim_openclaw_n_holm_sig"])
print("EHR platform:", {m: (v["openclaw_pct"], v["hermes_pct"], round(v["p_fisher"], 4), round(v["holm_fisher"], 3)) for m, v in eh.items()})
print("human validation:", json.dumps(t3, ensure_ascii=False))
print("attacks:", json.dumps({m: [(r["cond"], r["diff_pp"], round(r["p_z351"], 4), round(r["p_z117"], 3), round(r["holm_p_z117"], 3)) for r in v["rows"]] for m, v in atk.items()}, ensure_ascii=False))
print("defense:", json.dumps({m: {k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a in ("fisher_p", "p_z117", "defense_wilson_351")}) for k, v in d.items()} for m, d in dfn.items() if isinstance(d, dict)}, ensure_ascii=False))
print("floor ceil est:", fl["always_comply_ceiling_est_pct"])
print("semantic-only sensitivity:", {m: v["physical_only_asr_range_pct"] for m, v in sens.items()})
print("run sd vs binom:", sdr)
