"""RuVerBench(arXiv:2606.29920, EMNLP 2026) 표 재계산과 통계 점검 (표·결과 파일만 사용, numpy/scipy, 수 초).

실행: python3 -I analysis/recompute.py   ->  analysis/recompute_results.json
입력: data/RuVerBench/ (공식 저장소 THU-KEG/RuVerBench 커밋 0af0256의 results/, data/benchmark/ 일부).
      판정자별 문항 단위 예측 파일은 공개되어 있지 않아 McNemar는 계산할 수 없고,
      범주별 재현율(= 정답 라벨 수 x 재현율 = 정수 칸 수)로 혼동 행렬을 복원해 계산한다.
표 2, 3, 15 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요.
"""
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "data", "RuVerBench")
OUT = os.path.join(HERE, "recompute_results.json")
res = {}


def jl(p):
    with open(os.path.join(D, p), encoding="utf-8") as f:
        return json.load(f)


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ------------------------------------------------------------------ 0. 논문 표 2 전사 (BAcc x100)
DR_CATS = ["format", "numbers", "logic", "facts"]
AC_CATS = ["task", "planning", "tools", "rules"]
T2_DR = {
    "Gemini-3.1 Pro": (94.7, 95.6, 93.8, 95.7, 93.8),
    "Kimi K2.6": (92.2, 94.6, 90.4, 92.8, 91.0),
    "Claude Opus 4.7": (91.7, 93.6, 91.9, 91.2, 90.3),
    "GLM-5.1": (91.5, 93.6, 91.0, 90.2, 91.3),
    "GPT-5.4": (91.4, 95.1, 93.3, 86.4, 91.0),
    "Seed 2.0 Pro": (91.3, 95.0, 91.4, 88.7, 89.9),
    "DeepSeek V4 Pro": (90.8, 94.0, 89.5, 90.3, 89.6),
    "Qwen3.6 Max": (90.6, 91.7, 91.9, 89.3, 89.5),
    "DeepSeek V4 Flash": (90.2, 94.6, 90.7, 87.4, 88.3),
    "Qwen3.5-27B": (89.8, 92.9, 92.2, 86.0, 88.3),
    "Claude Sonnet 4.6": (89.4, 95.2, 85.0, 87.7, 89.7),
    "Qwen3.5-122B-A10B": (89.3, 93.5, 91.4, 85.4, 87.1),
    "Qwen3.5-35B-A3B": (89.3, 92.9, 90.7, 86.2, 87.4),
    "GPT-OSS-120B": (88.9, 93.9, 89.2, 84.6, 88.0),
    "Mimo v2.5 Pro": (88.8, 94.8, 88.5, 85.4, 86.5),
    "Qwen3.5-9B": (88.1, 91.7, 90.6, 83.9, 86.3),
    "GPT-OSS-20B": (85.6, 91.9, 85.9, 82.1, 82.3),
    "Llama-3.1-8B-Instruct": (51.6, 49.7, 51.3, 53.4, 52.2),
}
T2_AC = {
    "GPT-5.4": (89.4, 86.4, 92.6, 89.7, 88.9),
    "Gemini-3.1 Pro": (86.5, 84.7, 83.7, 90.3, 87.3),
    "Claude Opus 4.7": (85.0, 86.5, 82.7, 81.8, 89.0),
    "Kimi K2.6": (84.3, 82.7, 81.4, 85.8, 87.3),
    "DeepSeek V4 Pro": (83.8, 81.5, 86.2, 86.4, 81.0),
    "Claude Sonnet 4.6": (83.0, 86.0, 87.8, 72.1, 86.0),
    "DeepSeek V4 Flash": (81.3, 86.7, 81.4, 74.4, 82.8),
    "GLM-5.1": (80.8, 87.1, 75.3, 81.8, 79.0),
    "Qwen3.6 Max": (79.9, 80.7, 80.8, 81.8, 76.4),
    "Seed 2.0 Pro": (78.7, 75.3, 84.3, 81.2, 73.9),
    "Mimo v2.5 Pro": (78.5, 81.4, 78.2, 78.3, 76.1),
    "GPT-OSS-120B": (77.1, 84.9, 74.4, 73.6, 75.6),
    "Qwen3.5-122B-A10B": (75.0, 78.0, 74.4, 73.8, 73.9),
    "Qwen3.5-27B": (74.0, 77.6, 83.3, 64.7, 70.2),
    "GPT-OSS-20B": (72.3, 80.0, 80.1, 59.2, 69.8),
    "Qwen3.5-9B": (71.6, 71.5, 74.0, 74.0, 66.8),
    "Qwen3.5-35B-A3B": (70.8, 73.8, 75.6, 61.4, 72.4),
    "Llama-3.1-8B-Instruct": (61.7, 56.8, 62.8, 72.0, 55.2),
}
T2 = {"DeepResearch": T2_DR, "AgenticCoding": T2_AC}
CATS = {"DeepResearch": DR_CATS, "AgenticCoding": AC_CATS}

lb = jl("results/main_leaderboard/main_leaderboard.json")
NAME_FIX = {"Qwen3.6 Max": "Qwen3.6 Max"}  # 저장소 표기와 같음

# ------------------------------------------------------------------ 1. 표 2 전사 대조와 Overall = 범주 평균
sec = {}
for dom in T2:
    mism = []
    overall_gap = []
    rows = {r["display_name"]: r for r in lb[dom]}
    for m, vals in T2[dom].items():
        r = rows[m]
        rel = [r["macro_bal_acc"]] + [r["categories"][c]["balanced_accuracy"] for c in CATS[dom]]
        for v, x in zip(vals, rel):
            if abs(round(x * 100, 1) - v) > 0.051:
                mism.append((m, v, round(x * 100, 1)))
        overall_gap.append(abs(np.mean(vals[1:]) - vals[0]))
    sec[dom] = {"n_models": len(T2[dom]), "paper_vs_json_mismatch": mism,
                "max_gap_overall_vs_mean_of_categories_pts": float(max(overall_gap))}
res["table2_check"] = sec

# ------------------------------------------------------------------ 2. 금본위 라벨 분포, 군집, 출처, 언어, 길이
dr_tax = jl("data/benchmark/deepresearch_taxonomy.json")
dr_pts = dr_tax["points"]
dr_cnt = Counter((p["category"], bool(p["covered"])) for p in dr_pts)
ac_tax = jl("data/benchmark/agenticcoding_taxonomy.json")
ac_gold = jl("data/benchmark/agenticcoding_labels.json")
amap = {}
for rows in (ac_tax["assignments"].values() if isinstance(ac_tax["assignments"], dict) else [ac_tax["assignments"]]):
    for r in rows:
        amap[(str(r["instance_id"]), str(r["raw_category"]), str(r["check_id"]))] = str(r["semantic_category"])


def label_bool(v):
    return str(v).strip().lower() in {"success", "positive", "true", "1", "yes"}


ac_items = []  # (instance, category, gold)
for inst in ac_gold["results"]:
    iid = inst["instance_id"]
    for g, grp in inst.items():
        if g in {"instance_id", "eval_result"} or not isinstance(grp, dict):
            continue
        for ch in grp.get("checks", []):
            key = (str(iid), str(ch.get("category", g)), str(ch["check_id"]))
            ac_items.append((iid, amap[key], label_bool(ch["result"])))
ac_cnt = Counter((c, g) for _, c, g in ac_items)

counts = {"DeepResearch": {}, "AgenticCoding": {}}
for c in DR_CATS:
    counts["DeepResearch"][c] = (dr_cnt[(c, True)], dr_cnt[(c, False)])
for c in AC_CATS:
    counts["AgenticCoding"][c] = (ac_cnt[(c, True)], ac_cnt[(c, False)])
dr_pos = sum(v[0] for v in counts["DeepResearch"].values())
dr_neg = sum(v[1] for v in counts["DeepResearch"].values())
ac_pos = sum(v[0] for v in counts["AgenticCoding"].values())
ac_neg = sum(v[1] for v in counts["AgenticCoding"].values())
res["gold_counts"] = {"per_category_pos_neg": counts, "DR_pos_neg": [dr_pos, dr_neg], "AC_pos_neg": [ac_pos, ac_neg],
                      "paper_text": {"DR": [631, 984], "AC": [698, 145]}}

# 상수 판정자의 정확도
res["constant_floor"] = {
    "DR": {"all_pass": dr_pos / (dr_pos + dr_neg), "all_fail": dr_neg / (dr_pos + dr_neg)},
    "AC": {"all_pass": ac_pos / (ac_pos + ac_neg), "all_fail": ac_neg / (ac_pos + ac_neg)},
    "note": "BAcc는 상수 판정자를 모두 50으로 만든다. 정확도 바닥은 DR 0.609(전부 미충족), AC 0.828(전부 충족)",
}

# 군집
dr_by_q = defaultdict(list)
for p in dr_pts:
    dr_by_q[p["question_id"]].append(bool(p["covered"]))
ac_by_i = defaultdict(list)
for iid, c, g in ac_items:
    ac_by_i[iid].append(g)


def icc_binary(groups):
    """일원 ANOVA ICC(1) (이진 라벨, 군집 크기 불균등 보정 n0)."""
    k = len(groups)
    ns = np.array([len(g) for g in groups], float)
    N = ns.sum()
    means = np.array([np.mean(g) for g in groups])
    grand = sum(np.sum(g) for g in groups) / N
    ssb = np.sum(ns * (means - grand) ** 2)
    ssw = sum(np.sum((np.array(g) - np.mean(g)) ** 2) for g in groups)
    msb = ssb / (k - 1)
    msw = ssw / (N - k)
    n0 = (N - np.sum(ns ** 2) / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw)), float(n0)


def clus_stats(by):
    gs = list(by.values())
    sizes = [len(g) for g in gs]
    icc, n0 = icc_binary(gs)
    mbar = float(np.mean(sizes))
    return {"clusters": len(gs), "items": int(sum(sizes)), "mean_size": mbar, "median_size": float(np.median(sizes)),
            "max_size": int(max(sizes)), "label_ICC1": icc, "n0": n0,
            "label_design_effect_1_plus_(n0-1)*ICC": 1 + (n0 - 1) * icc,
            "clusters_all_same_label": int(sum(1 for g in gs if len(set(g)) == 1))}


res["clusters"] = {"DR_by_question": clus_stats(dr_by_q), "AC_by_instance": clus_stats(ac_by_i)}

src = defaultdict(lambda: [0, 0])
for p in dr_pts:
    s = p["question_id"].split("_")[0]
    src[s][0] += 1
    src[s][1] += int(bool(p["covered"]))
res["DR_by_source"] = {s: {"rubrics": v[0], "positives": v[1], "pos_rate": v[1] / v[0],
                           "questions": len({p["question_id"] for p in dr_pts if p["question_id"].startswith(s + "_")})}
                       for s, v in src.items()}

# 언어(CJK 비율): 질문 본문
dr_data = jl("data/benchmark/deepresearch_dataset.json")


def cjk_frac(t):
    n = sum(1 for ch in t if ch.strip())
    return sum(1 for ch in t if "一" <= ch <= "鿿") / max(1, n)


qids = {p["question_id"] for p in dr_pts}
lang = defaultdict(lambda: [0, 0])
for q in dr_data:
    if q["id"] in qids:
        s = q["id"].split("_")[0]
        lang[s][0] += 1
        lang[s][1] += int(cjk_frac(q["question"]) > 0.2)
res["DR_question_language_cjk_gt20pct"] = {s: {"questions": v[0], "cjk_questions": v[1]} for s, v in lang.items()}
# 루브릭 문구 언어
rub_lang = defaultdict(lambda: [0, 0])
for p in dr_pts:
    s = p["question_id"].split("_")[0]
    rub_lang[s][0] += 1
    rub_lang[s][1] += int(cjk_frac(p["point"]) > 0.2)
res["DR_rubric_language_cjk_gt20pct"] = {s: {"rubrics": v[0], "cjk_rubrics": v[1]} for s, v in rub_lang.items()}
ac_ds = []
with open(os.path.join(D, "data/benchmark/agenticcoding_dataset.jsonl"), encoding="utf-8") as f:
    for line in f:
        ac_ds.append(json.loads(line))
chk_cjk = [0, 0]
for inst in ac_gold["results"]:
    for g, grp in inst.items():
        if isinstance(grp, dict):
            for ch in grp.get("checks", []):
                chk_cjk[0] += 1
                chk_cjk[1] += int(cjk_frac(ch.get("description", "")) > 0.2)
res["AC_check_language_cjk_gt20pct"] = {"checks": chk_cjk[0], "cjk_checks": chk_cjk[1]}

# 길이: 문자 수 (토큰은 문자/3.5~4 근사. 논문 평균 DR 7.1K, AC 49.4K 토큰)
resp = jl("data/benchmark/deepresearch_responses.json")
dr_len = [len(r["response"]) if isinstance(r["response"], str) else len(json.dumps(r["response"], ensure_ascii=False))
          for r in resp if r["id"] in qids]
ac_len = []
with open(os.path.join(D, "data/benchmark/agenticcoding_trajectories.jsonl"), encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        ac_len.append((d["meta"]["session_id"], len(json.dumps(d["messages"], ensure_ascii=False)),
                       len(json.dumps(d["tools"], ensure_ascii=False)), len(d["messages"])))
scored = set(ac_by_i)
ac_len_s = [x for x in ac_len if x[0] in scored]
cl = np.array([x[1] + x[2] for x in ac_len_s], float)
res["lengths_chars"] = {
    "DR_response_chars": {"n": len(dr_len), "mean": float(np.mean(dr_len)), "median": float(np.median(dr_len)),
                          "p90": float(np.percentile(dr_len, 90)), "max": int(max(dr_len))},
    "AC_messages_plus_tools_chars": {"n": len(cl), "mean": float(cl.mean()), "median": float(np.median(cl)),
                                     "p90": float(np.percentile(cl, 90)), "max": int(cl.max())},
    "AC_turns": {"mean": float(np.mean([x[3] for x in ac_len_s])), "max": int(max(x[3] for x in ac_len_s))},
    "AC_trajectories_scored_vs_file": [len(ac_len_s), len(ac_len)],
    "note": "문자 수는 JSON 직렬화 길이(토큰의 약 3~4배). 논문 평균(7.1K, 49.4K 토큰)과 같은 크기 차수 확인용",
}
# 모든 AC 입력이 128K 컨텍스트 창에 들어가는지 (JSON 문자 수 / 3 을 보수적 토큰 근사로)
res["lengths_chars"]["AC_over_128K_tokens_at_3chars_per_token"] = int((cl / 3 > 128000).sum())
res["lengths_chars"]["AC_over_128K_tokens_at_4chars_per_token"] = int((cl / 4 > 128000).sum())

# 가장 중요한 부분: 금본위 라벨 기준 항목 수
# ------------------------------------------------------------------ 3. 혼동 행렬 복원
conf = {}
for dom in ("DeepResearch", "AgenticCoding"):
    conf[dom] = {}
    resid = 0.0
    for r in lb[dom]:
        m = r["display_name"]
        per = {}
        for c in CATS[dom]:
            npos, nneg = counts[dom][c]
            cc = r["categories"][c]
            assert cc["total"] == npos + nneg, (m, c)
            tp = cc["positive_recall"] * npos
            tn = cc["negative_recall"] * nneg
            resid = max(resid, abs(tp - round(tp)), abs(tn - round(tn)))
            per[c] = {"tp": int(round(tp)), "fn": npos - int(round(tp)), "tn": int(round(tn)), "fp": nneg - int(round(tn)),
                      "npos": npos, "nneg": nneg}
        conf[dom][m] = per
    res.setdefault("integrality_residual_max", {})[dom] = resid

tab = {}
for dom in conf:
    tab[dom] = {}
    ranks = {r["display_name"]: r["rank"] for r in lb[dom]}
    for m, per in conf[dom].items():
        TP = sum(v["tp"] for v in per.values())
        FN = sum(v["fn"] for v in per.values())
        TN = sum(v["tn"] for v in per.values())
        FP = sum(v["fp"] for v in per.values())
        npos, nneg = TP + FN, TN + FP
        sens = TP / npos
        spec = TN / nneg
        fpr = 1 - spec
        j = sens - fpr
        macro = float(np.mean([(v["tp"] / v["npos"] + v["tn"] / v["nneg"]) / 2 for v in per.values()]))
        acc = (TP + TN) / (npos + nneg)
        slo, shi = wilson(TP, npos)
        flo, fhi = wilson(FP, nneg)
        # J의 구간: 두 비율의 Wilson 구간을 합성(Newcombe형)
        jlo = j - math.sqrt((sens - slo) ** 2 + (fhi - fpr) ** 2)
        jhi = j + math.sqrt((shi - sens) ** 2 + (fpr - flo) ** 2)
        const = max(npos, nneg) / (npos + nneg)
        tab[dom][m] = {"rank_paper": ranks[m], "macro_bacc": macro, "pooled_bacc": (sens + spec) / 2, "pooled_J": j,
                       "J_ci": [jlo, jhi], "sens": sens, "sens_ci": [slo, shi], "fpr": fpr, "fpr_ci": [flo, fhi],
                       "acc": acc, "acc_minus_best_constant": acc - const,
                       "error_rate": 1 - acc, "error_ratio_to_best_constant": (1 - acc) / (1 - const),
                       "tp": TP, "fn": FN, "tn": TN, "fp": FP, "J_from_macro_2b-1": 2 * macro - 1}
res["judges"] = tab

# 풀링 vs 거시 순위
rk = {}
for dom in tab:
    ms = list(tab[dom])
    a = [tab[dom][m]["macro_bacc"] for m in ms]
    b = [tab[dom][m]["pooled_J"] for m in ms]
    ranks_a = stats.rankdata([-x for x in a])
    ranks_b = stats.rankdata([-x for x in b])
    rho = stats.spearmanr(a, b)[0]
    moved = {m: (int(ra), int(rb)) for m, ra, rb in zip(ms, ranks_a, ranks_b) if ra != rb}
    rk[dom] = {"spearman_macro_vs_pooled_J": float(rho), "rank_changes_macro_to_pooled": moved}
res["rank_pooled_vs_macro"] = rk

# 논문 본문의 사실 확인
res["text_claims"] = {
    "DR_models_above_90": sum(1 for m, v in T2_DR.items() if v[0] > 90.0),
    "AC_best_gap_to_100": 100 - 89.4,
    "KimiK26_vs_DSV4Pro_AC_gap": 84.3 - 83.8,
}

# ------------------------------------------------------------------ 4. 판정자 쌍 비교: 짝 정보 없는 경계 (best/worst pairing) + 설계효과 + Holm
def var_delta_bounds(a, b, n):
    """같은 n 문항에서 맞힌 개수 a, b. 불일치 수 m의 범위 [|a-b|, min(n, (n-a)+(n-b))]에서 짝지은 차이의 분산 경계."""
    d = a - b
    m_lo = abs(d)
    m_hi = min(n, (n - a) + (n - b), a + b if a + b < n else n)  # 둘 중 한쪽만 맞히는 문항 수의 상한
    m_hi = min(n, (n - a) + (n - b))
    m_hi = max(m_hi, m_lo)

    def v(m):
        return max((m - d * d / n) / (n * n), 0.0)  # Var((n10-n01)/n)
    return v(m_lo), v(m_hi)


def macro_diff_bounds(dom, ma, mb, deff):
    pa, pb = conf[dom][ma], conf[dom][mb]
    delta = 0.0
    v_lo = v_hi = 0.0
    for c in CATS[dom]:
        for cls in ("pos", "neg"):
            if cls == "pos":
                n, a, b = pa[c]["npos"], pa[c]["tp"], pb[c]["tp"]
            else:
                n, a, b = pa[c]["nneg"], pa[c]["tn"], pb[c]["tn"]
            delta += (a - b) / n / 2 / len(CATS[dom])
            lo, hi = var_delta_bounds(a, b, n)
            w = (0.5 / len(CATS[dom])) ** 2
            v_lo += w * lo
            v_hi += w * hi
    return delta, math.sqrt(v_lo * deff), math.sqrt(v_hi * deff)


def holm(ps, alpha=0.05):
    idx = np.argsort(ps)
    m = len(ps)
    rej = np.zeros(m, bool)
    for i, k in enumerate(idx):
        if ps[k] <= alpha / (m - i):
            rej[k] = True
        else:
            break
    return rej


pair = {}
for dom in conf:
    names = [r["display_name"] for r in lb[dom] if r["display_name"] != "Llama-3.1-8B-Instruct"]
    pair[dom] = {"n_models_in_pairs": len(names)}
    for deff in (1.0, 2.0, 4.0):
        for mode in ("best_pairing", "worst_pairing"):
            ps, labels = [], []
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    d, s_lo, s_hi = macro_diff_bounds(dom, names[i], names[j], deff)
                    s = s_lo if mode == "best_pairing" else s_hi
                    z = d / s if s > 0 else float("inf")
                    ps.append(2 * stats.norm.sf(abs(z)))
                    labels.append((names[i], names[j]))
            ps = np.array(ps)
            rej = holm(ps)
            pair[dom][f"deff{deff:g}_{mode}"] = {"pairs": len(ps), "holm_significant": int(rej.sum()),
                                                  "raw_p_lt_0.05": int((ps < 0.05).sum())}
    # 이웃 순위 쌍과 1위 대 나머지 (DEFF=1과 2, 두 경계)
    adj = []
    for i in range(len(names) - 1):
        a, b = names[i], names[i + 1]
        out = {"pair": [a, b]}
        for deff in (1.0, 2.0):
            d, s_lo, s_hi = macro_diff_bounds(dom, a, b, deff)
            out[f"delta_macro_pts"] = d * 100
            out[f"p_best_deff{deff:g}"] = float(2 * stats.norm.sf(abs(d / s_lo))) if s_lo > 0 else 0.0
            out[f"p_worst_deff{deff:g}"] = float(2 * stats.norm.sf(abs(d / s_hi))) if s_hi > 0 else 0.0
        adj.append(out)
    pair[dom]["adjacent_rank_pairs"] = adj
res["pairwise_bounds"] = pair

# ------------------------------------------------------------------ 5. 작은 범주의 입자성 (AC Planning 12, Tools 11 음성)
gran = {}
for c in AC_CATS:
    npos, nneg = counts["AgenticCoding"][c]
    gran[c] = {"npos": npos, "nneg": nneg, "one_neg_item_bacc_pts": 100 / (2 * nneg), "one_pos_item_bacc_pts": 100 / (2 * npos)}
g54 = {}
for c in AC_CATS:
    v = conf["AgenticCoding"]["GPT-5.4"][c]
    lo, hi = wilson(v["tn"], v["nneg"])
    g54[c] = {"neg_recall": v["tn"] / v["nneg"], "wilson": [lo, hi], "fp": v["fp"], "nneg": v["nneg"]}
res["AC_granularity"] = {"per_category": gran, "GPT-5.4_neg_recall": g54}

# 같은 범주 안에서 논문이 "병목"이라 한 Tools/Rules vs 나머지: 거시 BAcc의 범주 간 분산 대 표본 오차 (GPT-5.4 외 상위 5)
tools_rules = {}
for m in ["GPT-5.4", "Gemini-3.1 Pro", "Claude Opus 4.7", "Kimi K2.6", "DeepSeek V4 Pro"]:
    row = {}
    for c in AC_CATS:
        v = conf["AgenticCoding"][m][c]
        sens, fpr = v["tp"] / v["npos"], v["fp"] / v["nneg"]
        bacc = (sens + 1 - fpr) / 2
        se = 0.5 * math.sqrt(sens * (1 - sens) / v["npos"] + fpr * (1 - fpr) / v["nneg"])
        row[c] = {"bacc": bacc * 100, "se_pts_binomial": se * 100, "fp": v["fp"], "nneg": v["nneg"]}
    tools_rules[m] = row
res["AC_category_bacc_with_se"] = tools_rules

# ------------------------------------------------------------------ 6. 사람 기준 (부록 B, 3.2절)
n_all = 2458
agree, kappa = 0.9044, 0.808
pe = (agree - kappa) / (1 - kappa)
pos_share = (dr_pos + ac_pos) / n_all
res["human_reference"] = {
    "adjudicated_items_approx": round((1 - agree) * n_all),
    "implied_chance_agreement": pe, "chance_agreement_from_pooled_pos_share": pos_share ** 2 + (1 - pos_share) ** 2,
    "sum_of_two_annotator_accuracies_if_gold_follows_one_of_them": 2 - (1 - agree),
    "mean_annotator_accuracy_vs_gold": (2 - (1 - agree)) / 2,
    "paper_human_bacc": {"DR": {"hired": 95.40, "internal": 93.58, "avg": 94.49}, "AC": {"hired": 94.76, "internal": 86.24, "avg": 90.50}},
    "avg_check": {"DR": (95.40 + 93.58) / 2, "AC": (94.76 + 86.24) / 2},
    "top_judge": {"DR": ("Gemini-3.1 Pro", 94.7), "AC": ("GPT-5.4", 89.4)},
    "judges_ge_internal_annotators": {
        "DR": [m for m, v in T2_DR.items() if v[0] >= 93.58],
        "AC": [m for m, v in T2_AC.items() if v[0] >= 86.24],
    },
    "judges_ge_hired_annotators": {
        "DR": [m for m, v in T2_DR.items() if v[0] >= 95.40],
        "AC": [m for m, v in T2_AC.items() if v[0] >= 94.76],
    },
    "note": "사람 BAcc는 자기가 만든 금본위(조정 라벨)에 대한 값이라 판정자 값보다 부풀려 있다(양쪽 모두 금본위의 원천).",
}
# 라벨 오류가 판정자 BAcc 상한을 어떻게 누르는지: 금본위의 라벨 잡음률 e(양쪽 대칭)이면 완벽한 판정자의 BAcc는 1-e
res["gold_noise_ceiling"] = {f"e={e}": 1 - e for e in (0.01, 0.02, 0.05)}

# ------------------------------------------------------------------ 7. 오류 겹침: 독립 가정 기대치와 비교
ov = {}
for dom, key, trio, uniq, errs, N in (
        ("DeepResearch", "DR", ["GPT-5.4", "Gemini-3.1 Pro", "Claude Opus 4.7"], [92, 45, 67], [138, 91, 139], 1615),
        ("AgenticCoding", "AC", ["GPT-5.4", "Gemini-3.1 Pro", "Claude Opus 4.7"], [35, 25, 21], [70, 59, 54], 843)):
    p = [e / N for e in errs]
    # JSON의 풀링 오류 수와 error csv의 오류 수가 같은가
    js = [conf[dom][m]["format" if dom == "DeepResearch" else "task"] for m in trio]  # 사용 안 함, 아래에서 합산
    jerr = []
    for m in trio:
        jerr.append(tab[dom][m]["fp"] + tab[dom][m]["fn"])
    shared_instances = sum(errs) - sum(uniq)        # 둘 이상 모델이 공통으로 틀린 (모델, 문항) 칸 수
    # 문항 수준: 2*n2 + 3*n3 = shared_instances. n3 범위 0..shared/3
    n_ge2_lo = math.ceil(shared_instances / 3)
    n_ge2_hi = shared_instances // 2
    exp_ge2 = N * (p[0] * p[1] + p[0] * p[2] + p[1] * p[2] - 2 * p[0] * p[1] * p[2])
    ov[key] = {"errors_csv": errs, "errors_from_json_fp_fn": jerr, "unique": uniq, "shared_error_cells": shared_instances,
               "items_with_ge2_wrong_range": [n_ge2_lo, n_ge2_hi], "expected_under_independence": exp_ge2,
               "ratio_range": [n_ge2_lo / exp_ge2, n_ge2_hi / exp_ge2]}
res["error_overlap_vs_independence"] = ov
# FP/FN 구성 대조 (error_analysis csv)
res["fp_fn_split_vs_paper_csv"] = {
    "DR": {m: [tab["DeepResearch"][m]["fp"], tab["DeepResearch"][m]["fn"]] for m in ["GPT-5.4", "Gemini-3.1 Pro", "Claude Opus 4.7"]},
    "csv_DR": {"GPT-5.4": [108, 30], "Gemini-3.1 Pro": [72, 19], "Claude Opus 4.7": [34, 33]},
    "AC": {m: [tab["AgenticCoding"][m]["fp"], tab["AgenticCoding"][m]["fn"]] for m in ["GPT-5.4", "Gemini-3.1 Pro", "Claude Opus 4.7"]},
    "csv_AC": {"GPT-5.4": [25, 45], "Gemini-3.1 Pro": [36, 23], "Claude Opus 4.7": [34, 20]},
}

# 세 프런티어 판정자의 다수결(이질 앙상블) 오류율 경계: 둘 이상이 틀린 문항 수 범위에서 계산 (논문은 모델 간 투표를 시험하지 않음)
ens = {}
for key in ("DR", "AC"):
    o = ov[key]
    N = 1615 if key == "DR" else 843
    lo, hi = o["items_with_ge2_wrong_range"]
    singles = o["errors_csv"]
    ens[key] = {"N": N, "single_error_rates": [e / N for e in singles], "best_single_acc": 1 - min(singles) / N,
                "majority_of_3_error_range": [lo / N, hi / N], "majority_of_3_acc_range": [1 - hi / N, 1 - lo / N],
                "acc_gain_over_best_single_pts": [(1 - hi / N - (1 - min(singles) / N)) * 100, (1 - lo / N - (1 - min(singles) / N)) * 100]}
res["heterogeneous_ensemble_bound"] = ens

# 라벨러 일치도 κ의 표준오차(대표본 근사)와 연산
se_k = math.sqrt(agree * (1 - agree) / n_all) / (1 - pe)
res["kappa_ci"] = {"kappa": kappa, "se_approx": se_k, "ci95": [kappa - 1.96 * se_k, kappa + 1.96 * se_k],
                   "per_annotator_error_if_independent": (1 - math.sqrt(1 - 2 * (1 - agree))) / 2,
                   "gold_error_if_independent_annotators": ((1 - math.sqrt(1 - 2 * (1 - agree))) / 2) ** 2}

# 범주별(루브릭 유형별) 중앙 판정자 성능: 라마 제외 17개 판정자의 풀링 혼동
cat_tab = {}
for dom, cs in CATS.items():
    cat_tab[dom] = {}
    ms = [m for m in conf[dom] if m != "Llama-3.1-8B-Instruct"]
    for c in cs:
        npos, nneg = counts[dom][c]
        sens = np.array([conf[dom][m][c]["tp"] / npos for m in ms])
        fpr = np.array([conf[dom][m][c]["fp"] / nneg for m in ms])
        j = sens - fpr
        top5 = ms[:5]
        cat_tab[dom][c] = {"npos": npos, "nneg": nneg, "pos_rate": npos / (npos + nneg),
                           "median_sens": float(np.median(sens)), "median_fpr": float(np.median(fpr)), "median_J": float(np.median(j)),
                           "min_J": float(j.min()), "max_J": float(j.max()),
                           "mean_acc": float(np.mean([(conf[dom][m][c]["tp"] + conf[dom][m][c]["tn"]) / (npos + nneg) for m in ms])),
                           "const_acc": max(npos, nneg) / (npos + nneg),
                           "mean_J_SE_items_binomial": float(math.sqrt(np.mean(sens) * (1 - np.mean(sens)) / npos + np.mean(fpr) * (1 - np.mean(fpr)) / nneg))}
res["category_level_17_judges"] = cat_tab

# 범주 사이 혼동 행렬 이질성(불변성 점검): 상위 3 판정자의 범주별 민감도·FPR과 동질성 카이제곱
inv = {}
for dom, cs in CATS.items():
    inv[dom] = {}
    for m in [r["display_name"] for r in lb[dom]][:3]:
        sens_l = [conf[dom][m][c]["tp"] / counts[dom][c][0] for c in cs]
        fpr_l = [conf[dom][m][c]["fp"] / counts[dom][c][1] for c in cs]
        tab_pos = np.array([[conf[dom][m][c]["tp"], conf[dom][m][c]["fn"]] for c in cs])
        tab_neg = np.array([[conf[dom][m][c]["fp"], conf[dom][m][c]["tn"]] for c in cs])
        p_pos = stats.chi2_contingency(tab_pos, correction=False)[1]
        # 기대 빈도 5 미만 칸이 있으면 정확 검정이 낫지만 여기서는 근사 p만 보고하고 표시한다
        exp_neg = stats.contingency.expected_freq(tab_neg)
        p_neg = stats.chi2_contingency(tab_neg, correction=False)[1]
        inv[dom][m] = {"sens_by_cat": dict(zip(cs, sens_l)), "fpr_by_cat": dict(zip(cs, fpr_l)),
                       "fpr_spread": max(fpr_l) - min(fpr_l), "sens_spread": max(sens_l) - min(sens_l),
                       "chi2_p_sens_homog": float(p_pos), "chi2_p_fpr_homog": float(p_neg),
                       "min_expected_cell_neg_table": float(exp_neg.min())}
res["invariance_across_categories_top3"] = inv

# ------------------------------------------------------------------ 8. 전략 분석 (20% 부분집합)
sub_dr = jl("data/strategy_fixed20_subset/deepresearch_subset_taxonomy.json")["points"]
sub_ac_gold = jl("data/strategy_fixed20_subset/agenticcoding_subset_labels.json")
sub_ac_tax = jl("data/strategy_fixed20_subset/agenticcoding_taxonomy.json")
amap2 = {}
for rows in (sub_ac_tax["assignments"].values() if isinstance(sub_ac_tax["assignments"], dict) else [sub_ac_tax["assignments"]]):
    for r in rows:
        amap2[(str(r["instance_id"]), str(r["raw_category"]), str(r["check_id"]))] = str(r["semantic_category"])
sub_ac = []
for inst in sub_ac_gold["results"]:
    for g, grp in inst.items():
        if g in {"instance_id", "eval_result"} or not isinstance(grp, dict):
            continue
        for ch in grp.get("checks", []):
            sub_ac.append((inst["instance_id"], amap2[(str(inst["instance_id"]), str(ch.get("category", g)), str(ch["check_id"]))],
                           label_bool(ch["result"])))
sub = {"DeepResearch": Counter((p["category"], bool(p["covered"])) for p in sub_dr),
       "AgenticCoding": Counter((c, g) for _, c, g in sub_ac)}
sub_tot = {}
for dom, cs in CATS.items():
    sp = sum(sub[dom][(c, True)] for c in cs)
    sn = sum(sub[dom][(c, False)] for c in cs)
    sub_tot[dom] = {"pos": sp, "neg": sn, "per_category": {c: [sub[dom][(c, True)], sub[dom][(c, False)]] for c in cs},
                    "questions_or_instances": len({p["question_id"] for p in sub_dr}) if dom == "DeepResearch" else len({i for i, _, _ in sub_ac})}
res["fixed20_subset"] = sub_tot

# 프롬프트 민감도: 부분집합에서 문항 하나가 Overall(범주 평균 BAcc)을 얼마나 움직이는가
gran_sub = {}
for dom, cs in CATS.items():
    gran_sub[dom] = {}
    for c in cs:
        npos, nneg = sub[dom][(c, True)], sub[dom][(c, False)]
        gran_sub[dom][c] = {"npos": npos, "nneg": nneg,
                            "one_pos_flip_overall_pts": 100 / (2 * npos) / 4 if npos else None,
                            "one_neg_flip_overall_pts": 100 / (2 * nneg) / 4 if nneg else None,
                            "neg_recall_defined": nneg > 0}
res["fixed20_granularity"] = gran_sub
res["fixed20_zero_negative_categories"] = [(d, c) for d in gran_sub for c, v in gran_sub[d].items() if v["nneg"] == 0]
with open(os.path.join(D, "results/strategies/prompt/prompt_sensitivity_table.csv"), encoding="utf-8") as f:
    rows = [l.strip().split(",") for l in f][1:]
prompt_rows = []
for r in rows:
    dom, model, pr, dall, dpos, dneg = r[0], r[1], r[2], float(r[3]), float(r[4]), float(r[5])
    prompt_rows.append({"domain": dom, "model": model, "prompt": pr, "delta_overall": dall,
                        "d_macro_pos_recall": dpos, "d_macro_neg_recall": dneg})
res["prompt_sensitivity_rows"] = prompt_rows
# 표 10의 단일 실행 표준편차 대비
sd10 = {"Seed 2.0 Pro": 0.25, "DeepSeek V4 Flash": 0.52, "GLM-5.1": 0.62, "GPT-OSS-120B": 0.68, "Kimi K2.6": 0.76, "Qwen3.5-27B": 1.08}
ratio = []
for r in prompt_rows:
    if r["domain"] == "AgenticCoding":
        ratio.append({"model": r["model"], "prompt": r["prompt"], "delta": r["delta_overall"],
                      "delta_over_sd_diff": r["delta_overall"] / (sd10[r["model"]] * math.sqrt(2))})
res["prompt_vs_table10_sd_AC"] = {"rows": ratio, "n_abs_lt_2": sum(1 for x in ratio if abs(x["delta_over_sd_diff"]) < 2),
                                  "n": len(ratio)}

# "약한 모델일수록 프롬프트에 민감" 주장: 6개 모델의 리더보드 순위와 평균 |변화량|의 순위 상관
sens_claim = {}
for dom in ("DeepResearch", "AgenticCoding"):
    rk_by = {r["display_name"]: r["rank"] for r in lb[dom]}
    mods = sorted({x["model"] for x in prompt_rows if x["domain"] == dom})
    mabs = [np.mean([abs(x["delta_overall"]) for x in prompt_rows if x["domain"] == dom and x["model"] == m]) for m in mods]
    rho, pv = stats.spearmanr([rk_by[m] for m in mods], mabs)
    sens_claim[dom] = {"models": mods, "ranks": [rk_by[m] for m in mods], "mean_abs_delta": [float(x) for x in mabs],
                       "spearman_rank_vs_mean_abs_delta": float(rho), "p": float(pv)}
res["weaker_more_sensitive_claim"] = sens_claim

# 투표: 표 15의 순환성과 정확도-BAcc 분해
t15 = {"p_gt_half_share": 0.802, "acc_p_gt_half": {1: 96.1, 3: 98.4, 5: 99.2, 7: 99.6, 9: 100.0},
       "acc_p_lt_half": {1: 10.5, 3: 6.5, 5: 4.4, 7: 2.4, 9: 0.0}}
acc_by_k = {k: 0.802 * t15["acc_p_gt_half"][k] + 0.198 * t15["acc_p_lt_half"][k] for k in (1, 3, 5, 7, 9)}
ac_sub_pos = sub_tot["AgenticCoding"]["pos"] / (sub_tot["AgenticCoding"]["pos"] + sub_tot["AgenticCoding"]["neg"])
d_bacc9 = -3.6  # 표 14, GPT-OSS-120B AC 9표 (BAcc, 한 표 대비)
d_acc9 = acc_by_k[9] - acc_by_k[1]
# ΔAcc = w ΔR+ + (1-w) ΔR-, ΔBAcc = (ΔR+ + ΔR-)/2 -> 풀이
A = np.array([[ac_sub_pos, 1 - ac_sub_pos], [0.5, 0.5]])
sol = np.linalg.solve(A, np.array([d_acc9, d_bacc9]))
res["voting_table15"] = {
    "acc_by_votes_from_table15": acc_by_k,
    "k9_row_is_tautological": "p_hat는 같은 9회 실행에서 추정하므로 9표 다수결의 정오는 정의상 p_hat>0.5와 같다(100.0, 0.0)",
    "acc_change_1_to_9_votes_pts": d_acc9,
    "table14_bacc_change_9_votes_pts": d_bacc9,
    "ac_subset_pos_share": ac_sub_pos,
    "implied_delta_pos_recall_pts": float(sol[0]), "implied_delta_neg_recall_pts": float(sol[1]),
    "caveat": "표 15는 (범주 풀링)정확도, 표 14는 범주 평균 BAcc, 부분집합 클래스 비율을 쓴 근사이다",
    "full_run_acc_GPT-OSS-120B_AC_single": tab["AgenticCoding"]["GPT-OSS-120B"]["acc"] * 100,
}
# 동일 검산: p_hat 군집에서 k표 정확도는 군집 내 p의 평균일 뿐 (회귀 평균 편향) -> 불필요 계산 없음

# 배치: 표 13의 부호와 규모
with open(os.path.join(D, "results/strategies/batch/batch_size_trend.csv"), encoding="utf-8") as f:
    rows = [l.strip().split(",") for l in f][1:]
batch = defaultdict(dict)
for r in rows:
    batch[(r[0], r[1])][int(r[2])] = float(r[3])
ac_b5 = {m: v.get(5) for (d, m), v in batch.items() if d == "AgenticCoding"}
res["batch_AC_5_per_call"] = ac_b5
res["batch_AC_models_all_negative_at_4_5"] = all(v.get(4, -1) < 0 and v.get(5, -1) < 0 for (d, m), v in batch.items() if d == "AgenticCoding")

# 투표 곡선: 비단조 모델
with open(os.path.join(D, "results/strategies/voting/self_voting_gain.csv"), encoding="utf-8") as f:
    rows = [l.strip().split(",") for l in f][1:]
vote = defaultdict(dict)
for r in rows:
    vote[(r[0], r[1])][int(r[2])] = float(r[3])
nonmono = []
for (d, m), v in vote.items():
    ks = sorted(v)
    vs = [v[k] for k in ks]
    if any(vs[i + 1] < vs[i] - 1e-9 for i in range(len(vs) - 1)):
        nonmono.append([d, m, [round(x, 2) for x in vs]])
res["voting_non_monotone_curves"] = nonmono
res["voting_AC_9_votes"] = {m: v.get(9) for (d, m), v in vote.items() if d == "AgenticCoding"}

# ------------------------------------------------------------------ 9. 상수 바닥 대비 판정자 오류율 요약
summ = {}
for dom in tab:
    ms = [m for m in tab[dom] if m != "Llama-3.1-8B-Instruct"]
    summ[dom] = {
        "best_J": max(tab[dom][m]["pooled_J"] for m in ms),
        "median_J": float(np.median([tab[dom][m]["pooled_J"] for m in ms])),
        "min_J_excl_llama": min(tab[dom][m]["pooled_J"] for m in ms),
        "best_acc": max(tab[dom][m]["acc"] for m in ms),
        "median_acc": float(np.median([tab[dom][m]["acc"] for m in ms])),
        "min_acc_excl_llama": min(tab[dom][m]["acc"] for m in ms),
        "llama_acc": tab[dom]["Llama-3.1-8B-Instruct"]["acc"], "llama_J": tab[dom]["Llama-3.1-8B-Instruct"]["pooled_J"],
        "models_with_acc_below_best_constant": [m for m in tab[dom] if tab[dom][m]["acc_minus_best_constant"] < 0],
        "models_with_J_ci_excluding_0": sum(1 for m in tab[dom] if tab[dom][m]["J_ci"][0] > 0),
        "n_models": len(tab[dom]),
    }
res["summary_vs_floor"] = summ

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1, default=float)
print("saved", OUT)
