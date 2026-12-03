"""Precise but Uncoupled (arXiv:2607.15388): 공개 결과 파일에서 표를 재계산하고 통계 검정을 한다.

입력(모두 `data/`, 저자 공개본, 모델 호출 없음):
  data/data/outcomes.parquet          문항별 최종·첫 제출 정오 (53,224 궤적)
  data/data/problems.parquet          문항 메타데이터 (difficulty_score)
  data/data/coupling_metrics.parquet  리뷰 에피소드 95,799행 (answer_before/after, 정오 라벨)
  data/data/evaluator_replay.parquet  세 판정자 재채점 요약
  data/derived/matrix_2x5_precise_uncoupled_strict.csv  저자 10칸 표
  repo/results/derived_tables/rq3_collaboration_tier_mode_metrics.csv  티어별 리뷰 혼동 텐서

실행(저장소 루트에서):
  OMP_NUM_THREADS=1 tools/memguard.sh 1024 python3 -I precise_uncoupled/analysis/recompute.py
결과: precise_uncoupled/analysis/recompute_results.json
"""
import csv
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "data", "data")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recompute_results.json")
res = {}


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def newcombe(k1, n1, k2, n2, z=1.959964):
    """독립 비율 차 p1-p2의 Newcombe(Wilson 혼합) 95% 구간."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1, z)
    l2, u2 = wilson(k2, n2, z)
    d = p1 - p2
    return (d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
            d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def mcnemar(a, b):
    """a, b: 같은 문항의 bool 배열. 정확 McNemar(양측). a-b의 차와 불일치 쌍 수를 돌려준다."""
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    n10 = int((a & ~b).sum())
    n01 = int((~a & b).sum())
    n = n10 + n01
    p = binomtest(n10, n, 0.5).pvalue if n else 1.0
    return {"a_only": n10, "b_only": n01, "diff_pp": 100 * (a.mean() - b.mean()), "p": p}


def holm(pvals):
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj = [None] * m
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (m - r) * pvals[i]))
        adj[i] = run
    return adj


def paired_boot_ci(a, b, draws=2000, seed=20261203):
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    idx = rng.integers(0, n, size=(draws, n))
    m = d[idx].mean(axis=1) * 100
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ---------------------------------------------------------------- 1. Table 1, 18
o = pd.read_parquet(os.path.join(D, "outcomes.parquet"),
                    columns=["problem_uid", "benchmark_id", "protocol_id", "actor_model_id",
                             "final_correct", "first_pass_correct"])
p = pd.read_parquet(os.path.join(D, "problems.parquet"), columns=["problem_uid", "difficulty_score"])
# 티어 = round(difficulty_score) (파이썬 은행가 반올림). 저자 summary.json의 티어별 문항 수 116/517/20/1106/...와 일치하는지 아래에서 확인.
p["tier"] = p.difficulty_score.apply(lambda x: None if pd.isna(x) else int(round(x)))
tier_counts = p.dropna(subset=["tier"]).groupby("tier").size().to_dict()
res["tier_counts_recomputed"] = {int(k): int(v) for k, v in tier_counts.items()}
res["tier_counts_paper"] = {1: 116, 2: 517, 3: 20, 4: 1106, 5: 1078, 6: 497, 7: 358, 8: 328, 9: 146, 10: 15}
res["tier_counts_match"] = res["tier_counts_recomputed"] == res["tier_counts_paper"]

om = o[(o.benchmark_id == "omnimath2") & (o.actor_model_id == "gpt_oss_120b")].merge(p[["problem_uid", "tier"]], on="problem_uid")
wide_f = om.pivot(index="problem_uid", columns="protocol_id", values="final_correct")
wide_1 = om.pivot(index="problem_uid", columns="protocol_id", values="first_pass_correct")
tier = p.set_index("problem_uid").tier.reindex(wide_f.index)
N = len(wide_f)
res["N"] = N

t1 = {}
for proto in ["baseline_llm", "single_agent", "per", "broadcast"]:
    kf = int(wide_f[proto].sum())
    k1 = int(wide_1[proto].sum())
    n1 = int(wide_1[proto].notna().sum())
    t1[proto] = {"final_k": kf, "final_pct": 100 * kf / N, "final_wilson": [100 * x for x in wilson(kf, N)],
                 "pass1_k": k1, "pass1_n": n1, "pass1_pct": 100 * k1 / n1, "pass1_wilson": [100 * x for x in wilson(k1, n1)]}
res["table1"] = t1

paired = {}
for a, b in [("broadcast", "per"), ("broadcast", "single_agent"), ("per", "single_agent")]:
    r = mcnemar(wide_f[a], wide_f[b])
    r["boot95_pp"] = paired_boot_ci(wide_f[a], wide_f[b])
    paired[f"final_{a}_minus_{b}"] = r
ok = wide_1["broadcast"].notna() & wide_1["per"].notna()
r = mcnemar(wide_1.loc[ok, "broadcast"], wide_1.loc[ok, "per"])
r["boot95_pp"] = paired_boot_ci(wide_1.loc[ok, "broadcast"], wide_1.loc[ok, "per"])
paired["pass1_broadcast_minus_per"] = r
# 논문 Table 22: 독립 비율 Newcombe [2.6, 5.5] 와 비교
paired["newcombe_independent_final_B_minus_P"] = [100 * x for x in newcombe(
    int(wide_f.broadcast.sum()), N, int(wide_f.per.sum()), N)]
res["paired_overall"] = paired

# 티어별 (Table 18 + 쌍 검정 + Holm)
rows = []
for t in range(1, 11):
    m = (tier == t).values
    n = int(m.sum())
    row = {"tier": t, "n": n}
    for proto in ["baseline_llm", "single_agent", "per", "broadcast"]:
        row[proto] = 100 * wide_f.loc[m, proto].mean()
    row["B-P"] = mcnemar(wide_f.loc[m, "broadcast"], wide_f.loc[m, "per"])
    row["B-S"] = mcnemar(wide_f.loc[m, "broadcast"], wide_f.loc[m, "single_agent"])
    row["P-S"] = mcnemar(wide_f.loc[m, "per"], wide_f.loc[m, "single_agent"])
    rows.append(row)
for key in ["B-P", "B-S", "P-S"]:
    adj = holm([r[key]["p"] for r in rows])
    for r, a in zip(rows, adj):
        r[key]["p_holm10"] = a
res["by_tier"] = rows
# 논문 주장 확인: 티어 6-9 에서 PER/Broadcast 의 Single 대비 이득 범위
res["tiers6to9_gain_over_single"] = {
    "per": [r["P-S"]["diff_pp"] for r in rows if 6 <= r["tier"] <= 9],
    "broadcast": [r["B-S"]["diff_pp"] for r in rows if 6 <= r["tier"] <= 9]}
res["tiers1to2_gain_over_single"] = {
    "per": [r["P-S"]["diff_pp"] for r in rows if r["tier"] <= 2],
    "broadcast": [r["B-S"]["diff_pp"] for r in rows if r["tier"] <= 2]}
# 티어 4-9 의 B-P 차이를 합쳐 검정
m49 = ((tier >= 4) & (tier <= 9)).values
res["B_minus_P_tiers4to9"] = mcnemar(wide_f.loc[m49, "broadcast"], wide_f.loc[m49, "per"])

# 다른 칸(5벤치 x 2 actor) 의 최종 정확도: 순위가 어떻게 갈리는지
cells = []
for (b, a), g in o.groupby(["benchmark_id", "actor_model_id"]):
    w = g.pivot(index="problem_uid", columns="protocol_id", values="final_correct")
    r = mcnemar(w["broadcast"], w["per"])
    cells.append({"benchmark": b, "actor": a, "n": len(w), "per_pct": 100 * w.per.mean(),
                  "broadcast_pct": 100 * w.broadcast.mean(), "B_minus_P": r})
res["final_acc_cells_B_vs_P"] = cells

# ---------------------------------------------------------------- 2. 리뷰 혼동 텐서 (Table 10-11)
rq3 = pd.read_csv(os.path.join(ROOT, "repo", "results", "derived_tables", "rq3_collaboration_tier_mode_metrics.csv"))
sub = {}
for mode in ["per", "broadcast"]:
    g = rq3[rq3["mode"] == mode]
    s = lambda c: float(g[c].fillna(0).sum())
    tp, fp, fn, tn = (s("reviewer_detection__TP_review"), s("reviewer_detection__FP_review"),
                      s("reviewer_detection__FN_review"), s("reviewer_detection__TN_review"))
    wr_c, wr_w = s("reviewer_conditioned_tensor__C_wrong_revise_correct"), s("reviewer_conditioned_tensor__C_wrong_revise_wrong")
    cr_c, cr_w = s("reviewer_conditioned_tensor__C_correct_revise_correct"), s("reviewer_conditioned_tensor__C_correct_revise_wrong")
    prec, rec, far = tp / (tp + fp), tp / (tp + fn), fp / (fp + tn)
    # 양성 사전확률 pi = P(후보가 틀림) : prec = rec*pi / (rec*pi + far*(1-pi))
    odds = (prec / (1 - prec)) * (far / rec)
    pi = odds / (1 + odds)
    # 쓸모있는 revise 에피소드 수와 coupling 가중 평균
    g2 = g.dropna(subset=["reviewer_feedback_incorporation__UsefulReviseFeedbackIncorporationRate"])
    sub[mode] = {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "review_instances": tp + fp + fn + tn,
                 "precision": prec, "recall": rec, "FAR": far, "implied_prevalence_wrong": pi,
                 "repair_rate": wr_c / (wr_c + wr_w), "wrong_revise_correct": wr_c, "wrong_revise_wrong": wr_w,
                 "misleading_resistance": cr_c / (cr_c + cr_w),
                 "precision_wilson": wilson(int(tp), int(tp + fp)),
                 "coupling_tp_weighted": float((g2["reviewer_feedback_incorporation__UsefulReviseFeedbackIncorporationRate"]
                                               * g2["reviewer_detection__TP_review"]).sum() / g2["reviewer_detection__TP_review"].sum())}
    # 항등식: repair = coupling * P(correct | changed)
    sub[mode]["P_correct_given_changed_implied"] = sub[mode]["repair_rate"] / sub[mode]["coupling_tp_weighted"]
for mode in sub:
    v = sub[mode]
    v["youden_J"] = v["recall"] - v["FAR"]
    v["precision_at_prevalence_50"] = v["recall"] / (v["recall"] + v["FAR"])
# 반복 이득(repair)의 비 5.6배를 coupling 비와 "바뀐 답이 맞을 확률" 비로 로그 분해
lg = lambda x: math.log(x)
rr = sub["broadcast"]["repair_rate"] / sub["per"]["repair_rate"]
cr = sub["broadcast"]["coupling_tp_weighted"] / sub["per"]["coupling_tp_weighted"]
qr = sub["broadcast"]["P_correct_given_changed_implied"] / sub["per"]["P_correct_given_changed_implied"]
res["repair_ratio_decomposition"] = {"repair_ratio": rr, "coupling_ratio": cr, "p_correct_given_changed_ratio": qr,
                                     "log_share_coupling": lg(cr) / lg(rr), "log_share_quality_of_change": lg(qr) / lg(rr)}
res["table10_11_recomputed"] = sub
# 티어별 정밀도가 PER vs Broadcast 에서 어떻게 움직이는지
prt = {}
for mode in ["per", "broadcast"]:
    g = rq3[(rq3["mode"] == mode)].copy()
    g["prec"] = g["reviewer_detection__Prec_review"]
    prt[mode] = {r.tier: [float(r.prec) if not pd.isna(r.prec) else None,
                          float(r.reviewer_feedback_incorporation__UsefulReviseFeedbackIncorporationRate)
                          if not pd.isna(r.reviewer_feedback_incorporation__UsefulReviseFeedbackIncorporationRate) else None]
                 for r in g.itertuples()}
res["tier_precision_coupling"] = prt

# ---------------------------------------------------------------- 3. 공개 에피소드 행: 대칭 감사 10칸 재계산
cm_cols = ["dataset", "actor_family", "protocol", "matrix_4x2x5", "review_action", "before_correct", "after_correct",
           "answer_changed", "strict_pre_gate_eligible", "answer_pair_parsed", "primary_eligibility_bucket",
           "intervening_system_candidate_updates"]
cm = pd.read_parquet(os.path.join(D, "coupling_metrics.parquet"), columns=cm_cols)
cm = cm[cm.matrix_4x2x5.astype(bool)]
mx = list(csv.DictReader(open(os.path.join(ROOT, "data", "derived", "matrix_2x5_precise_uncoupled_strict.csv"))))
mrows, all_match = [], True
for r in mx:
    c = cm[(cm.dataset == r["dataset"]) & (cm.actor_family == r["actor_family"]) & (cm.protocol == r["protocol"])]
    rev = c[c.review_action.eq("revise") & c.before_correct.notna()]
    pk, pn = int(rev.before_correct.eq(False).sum()), len(rev)
    st = c[c.strict_pre_gate_eligible.astype(bool) & c.answer_pair_parsed.astype(bool) & c.review_action.eq("revise") & c.before_correct.eq(False)]
    uk, un = int(st.answer_changed.eq(True).sum()), len(st)
    rb = st[st.after_correct.notna()]
    rk, rn = int(rb.after_correct.eq(True).sum()), len(rb)
    match = (pk, pn, uk, un, rk, rn) == (int(r["precision_successes"]), int(r["precision_n"]), int(r["uptake_successes"]),
                                         int(r["uptake_n"]), int(r["repair_successes"]), int(r["repair_n"]))
    all_match &= match
    mrows.append({"dataset": r["dataset"], "actor": r["actor_family"], "protocol": r["protocol"],
                  "precision": [pk, pn], "uptake": [uk, un], "repair": [rk, rn], "match_author_table": match,
                  "uptake_wilson": wilson(uk, un), "repair_wilson": wilson(rk, rn), "precision_wilson": wilson(pk, pn)})
res["matrix_2x5"] = {"all_cells_match_author_csv": all_match, "cells": mrows}

# PER vs Broadcast strict uptake / repair 비교(칸별 독립 Newcombe)
cmp_rows = []
for ds in sorted({r["dataset"] for r in mrows}):
    for ac in sorted({r["actor"] for r in mrows}):
        per = next(r for r in mrows if (r["dataset"], r["actor"], r["protocol"]) == (ds, ac, "per"))
        bc = next(r for r in mrows if (r["dataset"], r["actor"], r["protocol"]) == (ds, ac, "broadcast"))
        d = {"dataset": ds, "actor": ac}
        for key in ["precision", "uptake", "repair"]:
            k1, n1 = per[key]
            k2, n2 = bc[key]
            d[key] = {"per": [k1, n1], "broadcast": [k2, n2],
                      "diff_pp": 100 * (k1 / n1 - k2 / n2) if n1 and n2 else None,
                      "newcombe_pp": [100 * x for x in newcombe(k1, n1, k2, n2)] if n1 and n2 else None}
        cmp_rows.append(d)
res["matrix_per_vs_broadcast"] = cmp_rows

# 게이트 효과: Broadcast(Omni-MATH, gpt-oss) 에서 revise & 틀린 후보 에피소드를 버킷별로
gate = {}
for proto in ["per", "broadcast"]:
    c = cm[(cm.dataset == "omnimath2") & (cm.actor_family == "gpt_oss_120b") & (cm.protocol == proto)
           & cm.review_action.eq("revise") & cm.before_correct.eq(False) & cm.answer_changed.notna()]
    by = {}
    for bkt, g in c.groupby("primary_eligibility_bucket"):
        by[bkt] = [int(g.answer_changed.eq(True).sum()), len(g)]
    pre = c[c.strict_pre_gate_eligible.astype(bool)]
    post = c[c.primary_eligibility_bucket.eq("gate_confounded")]
    gate[proto] = {"by_bucket_changed_n": by,
                   "all_labeled_changed_rate": [int(c.answer_changed.eq(True).sum()), len(c)],
                   "pre_gate_changed_rate": [int(pre.answer_changed.eq(True).sum()), len(pre)],
                   "post_gate_changed_rate": [int(post.answer_changed.eq(True).sum()), len(post)]}
res["gate_split_omnimath_gptoss"] = gate
# 모든 Broadcast 에피소드에서 게이트 앞/뒤 (저자 METRICS.md: 322/1479 대 685/1603)
b = cm[cm.protocol.eq("broadcast") & cm.review_action.eq("revise") & cm.before_correct.eq(False) & cm.answer_changed.notna()]
res["gate_split_broadcast_all_cells"] = {
    "pre_gate": [int(b[b.strict_pre_gate_eligible.astype(bool)].answer_changed.eq(True).sum()), int(b.strict_pre_gate_eligible.astype(bool).sum())],
    "gate_confounded": [int(b[b.primary_eligibility_bucket.eq("gate_confounded")].answer_changed.eq(True).sum()),
                        int(b.primary_eligibility_bucket.eq("gate_confounded").sum())]}

# ---------------------------------------------------------------- 4. 판정자 재채점 (evaluator_replay)
rp = pd.read_parquet(os.path.join(D, "evaluator_replay.parquet"))
rep = []
for r in rp.itertuples():
    pv = binomtest(int(r.broadcast_only_positive), int(r.broadcast_only_positive + r.per_only_positive), 0.5).pvalue
    rep.append({"evaluator": r.evaluator_display, "n_valid": int(r.n_common_valid), "per_pct": 100 * r.per_positive_rate,
                "broadcast_pct": 100 * r.broadcast_positive_rate, "gap_pp": 100 * r.broadcast_minus_per,
                "boot_ci_pp": [100 * r.ci_lo, 100 * r.ci_hi], "b_only": int(r.broadcast_only_positive),
                "p_only": int(r.per_only_positive), "mcnemar_p": pv})
res["evaluator_replay"] = rep

# ---------------------------------------------------------------- 5. 논문 표 값 재계산 (파일 없는 부분)
# Table 6 (Gemma 3, N=835): 문항 파일 없음 -> 보고된 비율에서 독립 Newcombe(보수적)
n = 835
g3 = {"baseline": 0.426, "single": 0.605, "per": 0.656, "broadcast": 0.587}
res["gemma3_table6_unpaired"] = {
    "per_minus_broadcast_pp": 100 * (g3["per"] - g3["broadcast"]),
    "newcombe_pp": [100 * x for x in newcombe(round(g3["per"] * n), n, round(g3["broadcast"] * n), n)],
    "note": "문항별 결과가 공개되지 않아 독립 비율로 계산한 보수적 구간. 쌍 검정은 불가"}
# Table 14 (within-PER): 문항 파일 없음. 기본 PER 대 EMB 차 1.1pp 의 검정력
n = 4181
d = 0.863 - 0.852
se_unpaired = math.sqrt(2 * 0.857 * 0.143 / n)
res["emb_vs_per_final"] = {
    "diff_pp": 100 * d, "unpaired_se_pp": 100 * se_unpaired, "unpaired_95_pp": [100 * (d - 1.96 * se_unpaired), 100 * (d + 1.96 * se_unpaired)],
    "newcombe_pp": [100 * x for x in newcombe(round(0.863 * n), n, round(0.852 * n), n)],
    "min_discordant_pairs_for_p05": None}
# 쌍 검정에서 1.1pp(=46문항 순증)가 p<0.05 가 되려면 필요한 불일치 쌍 수 상한
need = None
for disc in range(46, 2000):
    b_ = (disc + 46) // 2
    c_ = disc - b_
    if binomtest(b_, disc, 0.5).pvalue < 0.05:
        need = disc
    else:
        if need is not None:
            break
res["emb_vs_per_final"]["max_discordant_pairs_for_p_lt_05"] = need
res["emb_vs_per_final"]["note"] = ("ACK/EMB 문항별 결과는 공개 파일에 없다. 순증 46문항(1.1pp)이 쌍 검정으로 유의하려면 "
                                   "두 변형이 갈린 문항이 이 수 이하여야 한다. 독립 비율 구간은 0을 포함.")
ack = 0.825
res["ack_vs_per_final_unpaired_newcombe_pp"] = [100 * x for x in newcombe(round(ack * n), n, round(0.852 * n), n)]

# Fig.4 와 Table 14 의 불일치
res["fig4_vs_table14_coupling"] = {"ack": {"fig4": 0.175, "table14": 0.200}, "emb": {"fig4": 0.227, "table14": 0.247},
                                   "base_per": 0.336, "note": "저자 LIMITATIONS 3.1이 Table 14 값(0.200/0.247)을 채택. Fig.4 값은 어느 공개 집계에도 없음."}

with open(OUT, "w") as f:
    json.dump(res, f, ensure_ascii=False, indent=1, default=float)
print("saved", OUT)
