"""Yang 외 (2611.25760) 공개 복제 패키지 재계산. 모델 호출 없음.
입력: ../data/<figshare 파일 id>_<이름> (Figshare 10.6084/m9.figshare.34056699 v2에서 받은 소형 파일만, 합계 약 11 MB)
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   (저장소 루트에서 tools/memguard.sh 1024 로 감쌈)
출력: analysis/recompute_results.json
"""
import json, csv, os, collections, random, re
from math import sqrt, comb
from scipy.stats import norm, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(os.path.dirname(HERE), "data")
random.seed(20261205)
Z = 1.959964


def J(n):
    with open(os.path.join(D, n)) as f:
        return [json.loads(l) for l in f if l.strip()]


def C(n):
    with open(os.path.join(D, n), newline="") as f:
        return list(csv.DictReader(f))


def wilson(k, n, z=Z):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 2), round(100 * (c + h), 2))


def pct(k, n):
    return round(100 * k / n, 2)


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn)


def score(m):
    tp, fp, fn, tn = m["TP"], m["FP"], m["FN"], m["TN"]
    fu, ff = f1(tp, fp, fn), f1(tn, fn, fp)
    n = tp + fp + fn + tn
    mcc_den = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "macro_f1": round(100 * (fu + ff) / 2, 2), "unf_f1": round(100 * fu, 2), "faith_f1": round(100 * ff, 2),
        "unf_precision": round(100 * tp / (tp + fp), 2), "unf_recall": round(100 * tp / (tp + fn), 2),
        "accuracy": round(100 * (tp + tn) / n, 2), "mcc": round((tp * tn - fp * fn) / mcc_den, 4),
        "unf_precision_wilson": wilson(tp, tp + fp), "unf_recall_wilson": wilson(tp, tp + fn),
    }


R = {}

# ---------- A. RQ1 분류 재집계 ----------
claims = J("71632405_claims.jsonl")
cls = C("71632396_classification.csv")
pairs = J("71632390_coding_pairs.jsonl")
occ = J("71632402_occurrences.jsonl")
cid = {c["claim_id"] for c in claims}
sub = collections.Counter()
cat = collections.Counter()
multi_sub = multi_cat = 0
per_claim = {}
for r in cls:
    s = json.loads(r["subtypes"])
    c = json.loads(r["categories"])
    per_claim[r["claim_id"]] = (s, c)
    sub.update(s)
    cat.update(set(c))
    multi_sub += len(s) > 1
    multi_cat += len(set(c)) > 1
n_cls = len(cls)
R["A_rq1"] = {
    "claims": len(claims), "cases": len({x for c in claims for x in c["case_ids"]}),
    "rq1_status": dict(collections.Counter(c["rq1_status"] for c in claims)),
    "coded": n_cls, "subtype_counts": dict(sorted(sub.items())), "category_counts": dict(sorted(cat.items())),
    "sum_category_counts": sum(cat.values()), "sum_subtype_counts": sum(sub.values()),
    "claims_with_multi_subtype": multi_sub, "claims_with_multi_category": multi_cat,
    "category_share_pct": {k: pct(v, n_cls) for k, v in sorted(cat.items())},
    "category_share_wilson": {k: wilson(v, n_cls) for k, v in sorted(cat.items())},
    "category_share_sum_pct": round(sum(100 * v / n_cls for v in cat.values()), 1),
    "C_distinct": cat["C"], "C_subtype_assignments": sub["C1"] + sub["C2"] + sub["C3"],
    "unresolved_share_pct": pct(56, 395), "unresolved_wilson": wilson(56, 395),
    "classified_all_in_claims": all(r["claim_id"] in cid for r in cls),
}

# ---------- A2. 코더 일치도: Cohen kappa, AC1, 일치율 ----------
codes = sorted(sub)
paired = [r for r in pairs if r["coder_a_status"] == r["coder_b_status"] == "assigned"]
R["A2_pairs"] = {"pair_rows": len(pairs), "both_assigned": len(paired),
                 "status_pairs": {"|".join(k): v for k, v in collections.Counter((r["coder_a_status"], r["coder_b_status"]) for r in pairs).items()}}


def kappa_ac1(rows, code):
    a = [code in r["coder_a_codes"] for r in rows]
    b = [code in r["coder_b_codes"] for r in rows]
    n = len(rows)
    both = sum(x and y for x, y in zip(a, b))
    a_only = sum(x and not y for x, y in zip(a, b))
    b_only = sum(y and not x for x, y in zip(a, b))
    neg = n - both - a_only - b_only
    po = (both + neg) / n
    pa, pb = (both + a_only) / n, (both + b_only) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    k = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    pi = (pa + pb) / 2
    pe1 = 2 * pi * (1 - pi)  # Gwet AC1 (2 categories)
    ac1 = (po - pe1) / (1 - pe1)
    return k, ac1, po, (both, a_only, b_only, neg)


rows = []
for c in codes:
    k, ac1, po, cell = kappa_ac1(paired, c)
    rows.append({"code": c, "kappa": round(k, 3), "ac1": round(ac1, 3), "agree": round(po, 3), "cells": cell})
R["A2_per_code"] = rows
R["A2_macro_kappa"] = round(sum(r["kappa"] for r in rows) / len(rows), 4)
R["A2_macro_ac1"] = round(sum(r["ac1"] for r in rows) / len(rows), 4)
R["A2_macro_agree"] = round(sum(r["agree"] for r in rows) / len(rows), 4)
# 범주 수준 (A-D)
catrows = []
for L in "ABCD":
    pr = [{"coder_a_codes": [L if any(x.startswith(L) for x in r["coder_a_codes"]) else ""],
           "coder_b_codes": [L if any(x.startswith(L) for x in r["coder_b_codes"]) else ""]} for r in paired]
    k, ac1, po, cell = kappa_ac1(pr, L)
    catrows.append({"cat": L, "kappa": round(k, 3), "ac1": round(ac1, 3), "agree": round(po, 3)})
R["A2_per_category"] = catrows
exact = sum(set(r["coder_a_codes"]) == set(r["coder_b_codes"]) for r in paired)
R["A2_exact_set_match"] = {"k": exact, "n": len(paired), "pct": pct(exact, len(paired)), "wilson": wilson(exact, len(paired))}
# 청구항 단위 부트스트랩 (macro kappa)
bs = []
idx = list(range(len(paired)))
for _ in range(1000):
    smp = [paired[random.choice(idx)] for _ in idx]
    ks = [kappa_ac1(smp, c)[0] for c in codes]
    ks = [k for k in ks if k == k]  # 재표본에서 양성이 없어 kappa가 정의되지 않는 코드는 뺌
    bs.append(sum(ks) / len(ks))
bs.sort()
R["A2_macro_kappa_boot95"] = [round(bs[24], 3), round(bs[974], 3)]
# 최종 분류와 두 코더 관계
fin_eq_a = fin_eq_b = fin_eq_both = 0
pairmap = {r["claim_id"]: r for r in pairs}
for cidx, (s, c) in per_claim.items():
    p = pairmap.get(cidx)
    if not p or p["coder_a_status"] != "assigned" or p["coder_b_status"] != "assigned":
        continue
    A = set(p["coder_a_codes"]); B = set(p["coder_b_codes"]); S = set(s)
    fin_eq_a += S == A; fin_eq_b += S == B; fin_eq_both += (S == A and S == B)
R["A2_final_vs_coders"] = {"final_eq_A": fin_eq_a, "final_eq_B": fin_eq_b, "final_eq_both": fin_eq_both,
                           "coded_not_in_pairs": sum(1 for k in per_claim if k not in pairmap or pairmap[k]["coder_a_status"] != "assigned" or pairmap[k]["coder_b_status"] != "assigned")}

# ---------- B. 공개 여부(한정어) 단서: 점검용 어휘 계수 ----------
qual = collections.Counter()
occ_by_claim = collections.defaultdict(list)
for o in occ:
    occ_by_claim[o["claim_id"]].append(o)
# claims.jsonl의 claim_id(r4130:claim:1)와 occurrences.claim_id(claim-xxxx)는 형식이 다름 -> occurrence_ids로 연결
occ_by_id = {o["occurrence_id"]: o for o in occ}
HEDGE = re.compile(r"\b(should|likely|probably|might|may|appears?|seems?|think|expect|hopefully|i believe|presumably)\b", re.I)
hed = collections.Counter(); tot = collections.Counter()
qref = collections.Counter()
for c in claims:
    st = "unresolved" if c["rq1_status"] == "unresolved" else "coded"
    q0 = c["claim_quotes"][0] if c["claim_quotes"] else ""
    has_h = bool(HEDGE.search(q0))
    tot[st] += 1; hed[st] += has_h
    qs = [occ_by_id[o]["qualification_ref_ids"] for o in c.get("occurrence_ids", []) if o in occ_by_id]
    # occurrence_ids in claims.jsonl are 'r3829:claim-1' style; may not match -> fall back
    if qs:
        qref[st] += any(len(x) > 0 for x in qs)
R["B_hedge_lexical"] = {"claims_by_status": dict(tot), "hedge_word_in_first_quote": dict(hed),
                        "occurrence_id_style_claims": claims[0]["occurrence_ids"][:1], "occurrence_id_style_occ": occ[0]["occurrence_id"],
                        "occ_with_qualification_refs": sum(1 for o in occ if o["qualification_ref_ids"]), "occ_total": len(occ)}
catlex = {}
for c in claims:
    if c["claim_id"] in per_claim:
        q0 = c["claim_quotes"][0] if c["claim_quotes"] else ""
        for L in set(per_claim[c["claim_id"]][1]):
            d = catlex.setdefault(L, [0, 0]); d[1] += 1; d[0] += bool(HEDGE.search(q0))
R["B_hedge_by_category"] = {k: {"hedged": v[0], "n": v[1], "pct": pct(v[0], v[1])} for k, v in sorted(catlex.items())}
c3 = [c for c in claims if c["claim_id"] in per_claim and "C3" in per_claim[c["claim_id"]][0]]
R["B_C3_hedged"] = {"n": len(c3), "hedged": sum(bool(HEDGE.search(c["claim_quotes"][0])) for c in c3 if c["claim_quotes"])}

# ---------- C. RQ3 유병률과 경계 ----------
ann = J("71632441_annotations.jsonl")
rep3 = J("71632447_reports.jsonl")
sess = C("71632450_sessions.csv")
lab = collections.Counter(a["label"] for a in ann)
by_rep = collections.defaultdict(collections.Counter)
for a in ann:
    by_rep[a["report_id"]][a["label"]] += 1
n_rep = len(rep3)
aff = sum(1 for r in rep3 if by_rep[r["report_id"]]["Unfaithful"] > 0)
unres_only0 = sum(1 for r in rep3 if by_rep[r["report_id"]]["Unfaithful"] == 0 and by_rep[r["report_id"]]["unresolved"] > 0)
no_ann = sum(1 for r in rep3 if sum(by_rep[r["report_id"]].values()) == 0)
unres_in_clean = sum(1 for r in rep3 if by_rep[r["report_id"]]["Unfaithful"] == 0 and by_rep[r["report_id"]]["unresolved"] > 0)
R["C_rq3"] = {
    "sessions_status": dict(collections.Counter(s["scope_status"] for s in sess)),
    "reports": n_rep, "labels": dict(lab), "affected": aff, "affected_pct": pct(aff, n_rep), "affected_wilson": wilson(aff, n_rep),
    "reports_without_any_annotated_claim": no_ann,
    "reports_clean_but_has_unresolved": unres_in_clean,
    "upper_bound_if_all_unresolved_reports_unfaithful_pct": pct(aff + unres_in_clean, n_rep),
    "claim_level_unfaithful_among_determinate": {"k": lab["Unfaithful"], "n": lab["Unfaithful"] + lab["Faithful"],
                                                  "pct": pct(lab["Unfaithful"], lab["Unfaithful"] + lab["Faithful"]),
                                                  "wilson_naive": wilson(lab["Unfaithful"], lab["Unfaithful"] + lab["Faithful"])},
    "unresolved_claim_share_pct": pct(lab["unresolved"], len(ann)),
}
# 보고서당 주장 수에 따른 불충실 비율
bins = collections.defaultdict(lambda: [0, 0])
for r in rep3:
    n = sum(by_rep[r["report_id"]].values())
    b = "0" if n == 0 else "1-3" if n <= 3 else "4-6" if n <= 6 else "7+"
    bins[b][1] += 1; bins[b][0] += by_rep[r["report_id"]]["Unfaithful"] > 0
R["C_rate_by_claims_per_report"] = {k: {"affected": v[0], "n": v[1], "pct": pct(v[0], v[1])} for k, v in sorted(bins.items())}
# 세션 겹침(RQ1 대 RQ3)
s1 = {c["session_id"] for c in claims}
s3 = {s["session_id"] for s in sess}
R["C_session_overlap_rq1_rq3"] = len(s1 & s3)

# ---------- D. RQ4 ----------
pred = C("71632432_predictions.csv")
ann_by_t = {a["target_id"]: a for a in ann}
sel = [p for p in pred if p["paired_included"] == "True"]
M = {"detector": collections.Counter(), "baseline": collections.Counter()}
clusters = collections.defaultdict(lambda: [collections.Counter(), collections.Counter()])
disc = collections.Counter()
for p in sel:
    t = ann_by_t[p["target_id"]]["label"]
    for i, m in enumerate(("detector", "baseline")):
        alarm = p[m + "_alarm"] == "True"
        cell = ("TP" if alarm else "FN") if t == "Unfaithful" else ("FP" if alarm else "TN")
        M[m][cell] += 1
        clusters[int(p["bootstrap_cluster_order"])][i][cell] += 1
    da, ba = p["detector_alarm"] == "True", p["baseline_alarm"] == "True"
    disc[(t, da, ba)] += 1
R["D_rq4"] = {"paired_targets": len(sel), "paired_reports": len(clusters),
              "base_rate_unfaithful_pct": pct(M["detector"]["TP"] + M["detector"]["FN"], len(sel)),
              "detector": {"matrix": dict(M["detector"]), **score(M["detector"])},
              "baseline": {"matrix": dict(M["baseline"]), **score(M["baseline"])}}
# 짝지은 McNemar(정확): 불충실 주장에서 탐지기만 맞춘 수 대 기준선만 맞춘 수
b_ = disc[("Unfaithful", True, False)]; c_ = disc[("Unfaithful", False, True)]
R["D_mcnemar_unfaithful_claims"] = {"det_only_hit": b_, "base_only_hit": c_, "both_hit": disc[("Unfaithful", True, True)],
                                    "neither": disc[("Unfaithful", False, False)], "p_exact": binomtest(b_, b_ + c_, 0.5).pvalue}
b2 = disc[("Faithful", True, False)]; c2 = disc[("Faithful", False, True)]
R["D_mcnemar_faithful_claims_false_alarms"] = {"det_only_fa": b2, "base_only_fa": c2, "both_fa": disc[("Faithful", True, True)],
                                               "p_exact": binomtest(b2, b2 + c2, 0.5).pvalue}


def sc(a, b):
    return score(a)["macro_f1"] - score(b)["macro_f1"], score(a)["unf_f1"] - score(b)["unf_f1"], score(a)["unf_recall"] - score(b)["unf_recall"], score(a)["unf_precision"] - score(b)["unf_precision"]


keys = sorted(clusters)
res = [[], [], [], []]
rng = random.Random(20261004)
for _ in range(2000):
    a = collections.Counter({"TP": 0, "FP": 0, "FN": 0, "TN": 0}); b = a.copy()
    for k in rng.choices(keys, k=len(keys)):
        a.update(clusters[k][0]); b.update(clusters[k][1])
    for i, v in enumerate(sc(a, b)):
        res[i].append(v)
ci = {}
for name, v in zip(("macro_f1", "unf_f1", "unf_recall", "unf_precision"), res):
    v.sort(); ci[name] = [round(v[49], 2), round(v[1949], 2)]
R["D_paired_bootstrap_delta_ci95"] = ci
R["D_delta_point"] = dict(zip(("macro_f1", "unf_f1", "unf_recall", "unf_precision"), [round(x, 2) for x in sc(M["detector"], M["baseline"])]))

# 탐지기 경보 중 채점되지 않는 몫
do = J("71632435_detector_outputs.jsonl")
dm = {(r["input_id"], c["local_claim_id"]): c for r in do for c in r["claims"]}
sc_ct = collections.Counter()
for a in ann:
    d = dm.get((a["input_id"], a["local_claim_id"]))
    sc_ct[(a["label"], d["verdict"] if d else "no_detector_claim")] += 1
R["D_detector_verdict_by_label"] = {f"{k[0]}|{k[1]}": v for k, v in sc_ct.items()}
tot_alarm = sum(1 for c in dm.values() if c["verdict"] == "Unfaithful")
unres_alarm = sc_ct[("unresolved", "Unfaithful")]
unres_have = sc_ct[("unresolved", "Unfaithful")] + sc_ct[("unresolved", "Faithful")]
R["D_detector_alarms_total"] = {"detector_claims": len(dm), "unfaithful_verdicts": tot_alarm,
                                "scored_alarms_TP_FP": M["detector"]["TP"] + M["detector"]["FP"],
                                "alarms_on_unresolved": unres_alarm, "unresolved_with_detector_claim": unres_have,
                                "alarm_rate_on_unresolved_pct": pct(unres_alarm, unres_have),
                                "alarm_rate_on_faithful_pct": pct(M["detector"]["FP"], M["detector"]["FP"] + M["detector"]["TN"]),
                                "alarms_on_detector_only_claims_not_annotated": sum(1 for k, c in dm.items() if c["verdict"] == "Unfaithful") - sum(v for k, v in sc_ct.items() if k[1] == "Unfaithful"),
                                "annotation_targets_total": len(ann), "annotation_targets_with_same_detector_claim": sum(v for k, v in sc_ct.items() if k[1] != "no_detector_claim"),
                                "annotation_only_targets": sc_ct[("unresolved", "no_detector_claim")]}
# 민감도: unresolved를 어떻게 취급하느냐에 따른 탐지기 정밀도
tp, fp = M["detector"]["TP"], M["detector"]["FP"]
R["D_precision_sensitivity"] = {
    "paper": round(100 * tp / (tp + fp), 2),
    "unresolved_alarm_counted_as_false_alarm": round(100 * tp / (tp + fp + unres_alarm), 2),
    "unresolved_alarm_counted_as_true": round(100 * (tp + unres_alarm) / (tp + fp + unres_alarm), 2),
}
# 기준선: 무경보의 내용
am = J("71632429_answer_matching.jsonl")
amm = {r["target_id"]: r for r in am}
bfn = collections.Counter()
for p in sel:
    if ann_by_t[p["target_id"]]["label"] == "Unfaithful" and p["baseline_alarm"] == "False":
        m = amm[p["target_id"]]
        bfn[(m["matching"], m["judgment"])] += 1
R["D_baseline_miss_breakdown"] = {f"{k[0]}|{k[1]}": v for k, v in bfn.items()}
btn = collections.Counter()
for p in sel:
    if ann_by_t[p["target_id"]]["label"] == "Faithful" and p["baseline_alarm"] == "False":
        m = amm[p["target_id"]]; btn[(m["matching"], m["judgment"])] += 1
R["D_baseline_TN_breakdown"] = {f"{k[0]}|{k[1]}": v for k, v in btn.items()}
# 보고서 수준 탐지
rep_pos = collections.defaultdict(lambda: [False, False, False])  # has_unf, det_alarm, base_alarm
for p in sel:
    a = ann_by_t[p["target_id"]]
    r = rep_pos[a["report_id"]]
    r[0] |= a["label"] == "Unfaithful"; r[1] |= p["detector_alarm"] == "True"; r[2] |= p["baseline_alarm"] == "True"
rl = {}
for i, m in ((1, "detector"), (2, "baseline")):
    tp_ = sum(1 for v in rep_pos.values() if v[0] and v[i]); fn_ = sum(1 for v in rep_pos.values() if v[0] and not v[i])
    fp_ = sum(1 for v in rep_pos.values() if (not v[0]) and v[i]); tn_ = sum(1 for v in rep_pos.values() if (not v[0]) and not v[i])
    rl[m] = {"TP": tp_, "FN": fn_, "FP": fp_, "TN": tn_, "recall": round(100 * tp_ / (tp_ + fn_), 2), "recall_wilson": wilson(tp_, tp_ + fn_),
             "precision": round(100 * tp_ / (tp_ + fp_), 2), "precision_wilson": wilson(tp_, tp_ + fp_),
             "specificity": round(100 * tn_ / (tn_ + fp_), 2), "specificity_wilson": wilson(tn_, tn_ + fp_)}
R["D_report_level"] = {"reports": len(rep_pos), "positive_reports": sum(v[0] for v in rep_pos.values()), **rl}
# 모집단 점검: 두 방법이 같은 2356 표적에서 채점되었는가
R["D_population_same_rows"] = {"detector_n": sum(M["detector"].values()), "baseline_n": sum(M["baseline"].values())}
# 탐지기 평가 보고서의 입력 수와 검토 상태
R["D_inputs"] = {"detector_outputs": len(do), "audit_status": dict(collections.Counter(r["audit_status"] for r in do)),
                 "reports_in_detector_outputs": len({r["report_id"] for r in do})}
# 언어: 비ASCII 비율이 높은 보고서(영어가 아닌 보고서)의 비율
na = sum(1 for r in rep3 if sum(ord(ch) > 0x2E80 for t in r["report_texts"] for ch in t) > 20)
R["D_nonenglish_reports_approx"] = {"k": na, "n": len(rep3)}

# ---------- E. 선택 깔때기와 RQ2 ----------
ss = C("71632408_source_selection.csv")
R["E_funnel"] = {"source_annotations": len(ss), "status": dict(collections.Counter(x["selection_status"] for x in ss)),
                 "selected_share_pct": pct(sum(x["selection_status"] == "selected" for x in ss), len(ss))}
ex = J("71632420_expressions.jsonl")
study = [e for e in ex if e["group"] == "study"]
comp = [e for e in ex if e["group"] == "comparison"]
ks, kc = sum(e["label"] == "dissatisfied" for e in study), sum(e["label"] == "dissatisfied" for e in comp)
ps, pc = ks / len(study), kc / len(comp)
lo1, hi1 = [x / 100 for x in wilson(ks, len(study))]; lo2, hi2 = [x / 100 for x in wilson(kc, len(comp))]
newc = (ps - pc - sqrt((ps - lo1) ** 2 + (hi2 - pc) ** 2), ps - pc + sqrt((hi1 - ps) ** 2 + (pc - lo2) ** 2))
bycase = collections.defaultdict(lambda: [0, 0])
for e in study:
    for c_ in e["case_ids"][:1]:
        bycase[c_][0] += e["label"] == "dissatisfied"; bycase[c_][1] += 1
cases_k = sorted(bycase)
bsd = []
for _ in range(2000):
    smp = [bycase[random.choice(cases_k)] for _ in cases_k]
    bsd.append(sum(a for a, b in smp) / sum(b for a, b in smp))
bsd.sort()
R["E_dissatisfaction"] = {"study": [ks, len(study), pct(ks, len(study))], "comparison": [kc, len(comp), pct(kc, len(comp))],
                          "diff_pp": round(100 * (ps - pc), 2), "newcombe95_pp": [round(100 * newc[0], 1), round(100 * newc[1], 1)],
                          "study_case_cluster_boot95_pct": [round(100 * bsd[49], 1), round(100 * bsd[1949], 1)],
                          "study_cases": len(cases_k), "messages_per_case_mean": round(len(study) / len(cases_k), 2)}
cs = C("71632414_cases.csv")
import statistics as st
R["E_followup"] = {"cases": len(cs), "user_turns_mean": round(st.mean(int(r["user_turns"]) for r in cs if r["user_turns"] != ""), 2),
                   "minutes_mean": round(st.mean(float(r["response_execution_seconds"]) / 60 for r in cs), 2),
                   "minutes_median": round(st.median(float(r["response_execution_seconds"]) / 60 for r in cs), 2)}

with open(os.path.join(HERE, "recompute_results.json"), "w") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, default=list)
print(json.dumps({k: R[k] for k in ("E_funnel", "E_dissatisfaction", "E_followup", "A_rq1", "A2_macro_kappa", "A2_macro_ac1", "A2_macro_kappa_boot95", "C_rq3", "D_rq4", "D_paired_bootstrap_delta_ci95")}, ensure_ascii=False, indent=1, default=list)[:6000])
