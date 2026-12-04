"""TRAIL(arXiv:2505.08638) 공개 주석과 trace 구조로 하는 재계산 (LLM 호출 없음).

입력: repo/benchmarking/processed_annotations_{gaia,swe_bench}/*.json (정답 주석),
      repo/benchmarking/data/{GAIA,SWE Bench}/*.json (trace 원본, 크기와 span 구조만 읽음)
출력: analysis/trail_stats_results.json
공식 채점 코드 calculate_scores.py의 지표를 같은 논리로 다시 구현해 자명한 예측기의 점수를 잰다.
실행: python3 -I analysis/trail_stats.py   (저장소 폴더 trail/ 에서)
"""
import glob
import json
import os
import re
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.path.join(ROOT, "repo", "benchmarking")
OUT = os.path.join(HERE, "trail_stats_results.json")

# 공식 calculate_scores.py의 범주 목록 (21개; 논문 분류 체계 20개 + Incorrect Memory Usage)
ALL_CATS = [
    "Language-only", "Tool-related", "Poor Information Retrieval", "Incorrect Memory Usage",
    "Tool Output Misinterpretation", "Incorrect Problem Identification", "Tool Selection Errors",
    "Formatting Errors", "Instruction Non-compliance", "Tool Definition Issues",
    "Environment Setup Errors", "Rate Limiting", "Authentication Errors", "Service Errors",
    "Resource Not Found", "Resource Exhaustion", "Timeout Issues", "Context Handling Failures",
    "Resource Abuse", "Goal Deviation", "Task Orchestration",
]
GROUP = {}
for c in ["Language-only", "Tool-related", "Poor Information Retrieval", "Incorrect Memory Usage",
          "Tool Output Misinterpretation", "Incorrect Problem Identification", "Tool Selection Errors",
          "Formatting Errors", "Instruction Non-compliance"]:
    GROUP[c] = "Reasoning"
for c in ["Tool Definition Issues", "Environment Setup Errors", "Rate Limiting", "Authentication Errors",
          "Service Errors", "Resource Not Found", "Resource Exhaustion", "Timeout Issues"]:
    GROUP[c] = "SystemExecution"
for c in ["Context Handling Failures", "Resource Abuse", "Goal Deviation", "Task Orchestration"]:
    GROUP[c] = "Planning"


def normalize_category(category, all_categories=ALL_CATS):
    """공식 normalize_category와 같은 논리(일치 실패 시 소문자 원문을 돌려줌)."""
    if not category:
        return ""
    category = category.lower().strip()
    nospace = category.replace(" ", "")
    for std in all_categories:
        if category == std.lower() or nospace == std.lower().replace(" ", ""):
            return std
    for std in all_categories:
        if nospace in std.lower().replace(" ", ""):
            return std
    return category


def load_json_tolerant(path):
    """공식 채점 코드는 json.load 실패 시 그 trace를 건너뛴다. 여기서는 후행 쉼표를 고쳐 읽고 실패 여부를 따로 기록."""
    raw = open(path, encoding="utf-8").read()
    try:
        return json.loads(raw), False
    except json.JSONDecodeError:
        fixed = re.sub(r",(\s*[\]}])", r"\1", raw)
        return json.loads(fixed), True


def walk_spans(spans, out):
    for s in spans:
        out.append(s)
        walk_spans(s.get("child_spans") or [], out)


def trace_info(path):
    t = json.load(open(path, encoding="utf-8"))
    flat = []
    walk_spans(t["spans"], flat)
    kinds = Counter()
    for s in flat:
        a = s.get("span_attributes") or {}
        kinds[a.get("openinference.span.kind", "NONE")] += 1
    return {
        "bytes": os.path.getsize(path),
        "n_spans": len(flat),
        "span_ids": [s["span_id"] for s in flat],
        "span_kind": {s["span_id"]: (s.get("span_attributes") or {}).get("openinference.span.kind", "NONE") for s in flat},
        "span_name": {s["span_id"]: s.get("span_name") for s in flat},
        "kinds": kinds,
    }


def weighted_f1(Y, P):
    """공식은 sklearn f1_score(average='weighted', zero_division=0). 같은 값을 직접 계산."""
    tp = (Y * P).sum(0)
    fp = ((1 - Y) * P).sum(0)
    fn = (Y * (1 - P)).sum(0)
    sup = Y.sum(0)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    return float((f1 * sup).sum() / sup.sum())


def score_trace(gt, pred_pairs, n_cat=len(ALL_CATS)):
    """gt: list of (loc, cat_norm); pred_pairs: list of (loc, cat_norm). 공식 calculate_metrics와 같은 정의."""
    gt_pairs = set(gt)
    gt_locs = {l for l, _ in gt}
    pr_pairs = set(pred_pairs)
    pr_locs = {l for l, _ in pred_pairs}
    joint = len(gt_pairs & pr_pairs) / len(gt_pairs) if gt_pairs else 0
    loc = len(gt_locs & pr_locs) / len(gt_locs) if gt_locs else 0
    y = np.zeros(n_cat)
    p = np.zeros(n_cat)
    for _, c in gt:
        if c in ALL_CATS:
            y[ALL_CATS.index(c)] = 1
    for _, c in pred_pairs:
        if c in ALL_CATS:
            p[ALL_CATS.index(c)] = 1
    return loc, joint, y, p


def rand_loc_expected_lt_pre(t, mult=1):
    gl = {l for l, _ in t["gt"]}
    lt = [s for s in t["info"]["span_ids"] if t["info"]["span_kind"][s] in ("LLM", "TOOL")]
    k = min(mult * len(t["gt"]), len(lt))
    return k / len(lt) if gl and lt else 0


def main():
    rng = np.random.default_rng(0)
    res = {}
    splits = {"GAIA": ("processed_annotations_gaia", "GAIA"), "SWE Bench": ("processed_annotations_swe_bench", "SWE Bench")}
    traces = {}  # split -> list of dict
    for sp, (adir, ddir) in splits.items():
        lst = []
        for f in sorted(glob.glob(os.path.join(BENCH, adir, "*.json"))):
            tid = os.path.basename(f)[:-5]
            ann, was_bad = load_json_tolerant(f)
            info = trace_info(os.path.join(BENCH, "data", ddir, tid + ".json"))
            errs = ann.get("errors", [])
            gt = [(e.get("location", ""), normalize_category(e.get("category", ""))) for e in errs]
            lst.append({"id": tid, "bad_json": was_bad, "errors": errs, "gt": gt, "info": info,
                        "scores": (ann.get("scores") or [{}])[0]})
        traces[sp] = lst

    # ---- A. 정답 주석 통계 ----
    A = {}
    for sp, lst in traces.items():
        n_err = [len(t["errors"]) for t in lst]
        raw_cats = Counter(e.get("category") for t in lst for e in t["errors"])
        norm = Counter(c for t in lst for _, c in t["gt"])
        unmatched = {c: n for c, n in norm.items() if c not in ALL_CATS}
        spell_variants = {c: n for c, n in raw_cats.items() if c not in ALL_CATS}
        uniq_locs = [len({l for l, _ in t["gt"]}) for t in lst]
        pairs_uniq = [len(set(t["gt"])) for t in lst]
        n_spans = [t["info"]["n_spans"] for t in lst]
        grp = Counter(GROUP.get(c, "NA") for t in lst for _, c in t["gt"])
        impact = Counter(e.get("impact") for t in lst for e in t["errors"])
        loc_missing = sum(1 for t in lst for l, _ in t["gt"] if l not in set(t["info"]["span_ids"]))
        # 같은 span에 오류가 여럿
        multi_at_span = sum(1 for t in lst for c in Counter(l for l, _ in t["gt"]).values() if c > 1)
        err_span_kinds = Counter(t["info"]["span_kind"].get(l, "MISSING") for t in lst for l in {l for l, _ in t["gt"]})
        all_span_kinds = Counter()
        for t in lst:
            all_span_kinds.update(t["info"]["kinds"])
        sec = Counter(t["scores"].get("security_score") for t in lst)
        A[sp] = {
            "n_traces": len(lst), "bad_json_files": [t["id"] for t in lst if t["bad_json"]],
            "n_errors": int(sum(n_err)), "traces_with_zero_errors": int(sum(1 for x in n_err if x == 0)),
            "errors_per_trace_mean": float(np.mean(n_err)), "errors_per_trace_median": float(np.median(n_err)),
            "errors_per_trace_max": int(max(n_err)),
            "unique_error_locations_total": int(sum(uniq_locs)), "unique_loc_per_trace_mean": float(np.mean(uniq_locs)),
            "unique_loc_cat_pairs_total": int(sum(pairs_uniq)),
            "spans_total": int(sum(n_spans)), "spans_per_trace_mean": float(np.mean(n_spans)),
            "spans_per_trace_min_max": [int(min(n_spans)), int(max(n_spans))],
            "error_span_fraction": float(sum(uniq_locs) / sum(n_spans)),
            "locations_not_in_trace": int(loc_missing),
            "spans_with_multiple_errors": int(multi_at_span),
            "raw_category_counts": dict(raw_cats), "normalized_category_counts": dict(norm),
            "non_standard_spellings": spell_variants, "unmatched_after_normalize": unmatched,
            "group_counts": dict(grp), "impact": dict(impact),
            "gold_error_span_kind": dict(err_span_kinds), "all_span_kind": dict(all_span_kinds),
            "security_score_dist": {str(k): v for k, v in sec.items()},
        }
    res["gold"] = A
    tot_err = sum(A[s]["n_errors"] for s in A)
    res["gold_total"] = {"n_traces": sum(A[s]["n_traces"] for s in A), "n_errors": tot_err,
                         "formatting_plus_instruction": sum(
                             traces_c for traces_c in [
                                 sum(1 for sp in traces for t in traces[sp] for _, c in t["gt"]
                                     if c in ("Formatting Errors", "Instruction Non-compliance"))]),
                         "spans_total": sum(A[s]["spans_total"] for s in A),
                         "unique_error_spans": sum(A[s]["unique_error_locations_total"] for s in A)}

    # ---- B. trace 길이와 토큰 환산 (표 2의 평균으로 바이트당 토큰을 보정) ----
    # 표 2 (gpt-4.1 토크나이저) 평균 입력 길이: GAIA 286.85K, SWE 616.92K
    T2_MEAN = {"GAIA": 286850, "SWE Bench": 616920}
    T2_MINMAX = {"GAIA": (20940, 7500000), "SWE Bench": (120400, 2050000)}
    B = {}
    for sp, lst in traces.items():
        by = np.array([t["info"]["bytes"] for t in lst], float)
        tpb = T2_MEAN[sp] / by.mean()
        tok = by * tpb
        B[sp] = {
            "bytes_total_MB": float(by.sum() / 1e6), "bytes_min_mean_max_MB": [float(by.min() / 1e6), float(by.mean() / 1e6), float(by.max() / 1e6)],
            "tokens_per_byte_calibrated": float(tpb),
            "est_tokens_min_max": [float(tok.min()), float(tok.max())],
            "table2_min_max_gpt41": list(T2_MINMAX[sp]),
            "frac_over_200K": float((tok > 200000).mean()), "frac_over_1M": float((tok > 1000000).mean()),
            "n_over_1M": int((tok > 1000000).sum()), "n_over_200K": int((tok > 200000).sum()),
            "n_over_128K": int((tok > 128000).sum()),
        }
    res["length"] = B

    # ---- B2. 컨텍스트 초과 trace는 공식 채점에서 빠진다: 살아남는 부분집합의 난이도 ----
    # run_eval.py는 ContextWindowExceededError 시 "No output generated." 파일을 쓰고, calculate_scores.py는 JSON을 못 찾아 그 trace를 건너뛴다.
    # 한도: o1·o3·gpt 토크나이저 200K, claude 200K(표 2에서 평균이 gpt 대비 0.916배), 1M 모델 1M. 토큰은 표 2 평균으로 보정한 추정.
    sub = {}
    claude_factor = {"GAIA": 262670 / 286850, "SWE Bench": 727750 / 616920}
    for sp, lst in traces.items():
        by_ = np.array([t["info"]["bytes"] for t in lst], float)
        tok_gpt = by_ * B[sp]["tokens_per_byte_calibrated"]
        for name, limit, f in (("200K_gpt_tokenizer(o1,o3)", 200000, 1.0), ("200K_claude_tokenizer", 200000, claude_factor[sp]), ("1M_gpt_tokenizer", 1000000, 1.0)):
            keep = [i for i, t in enumerate(lst) if tok_gpt[i] * f <= limit and not t["bad_json"]]
            allv = [i for i, t in enumerate(lst) if not t["bad_json"]]
            def rb(idx):
                return float(np.mean([rand_loc_expected_lt_pre(lst[i]) for i in idx])) if idx else None
            sub[f"{sp}/{name}"] = {"n_kept": len(keep), "n_all": len(allv),
                                   "random_loc_baseline_kept": rb(keep), "random_loc_baseline_all": rb(allv),
                                   "mean_gold_errors_kept": float(np.mean([len(lst[i]["gt"]) for i in keep])) if keep else None,
                                   "mean_gold_errors_all": float(np.mean([len(lst[i]["gt"]) for i in allv]))}
    res["context_subset"] = sub

    # ---- C. 지표 성질: 자명한 예측기 ----
    def run_predictor(make_pred, reps=1):
        out = {}
        for sp, lst in traces.items():
            locs, joints, Ys, Ps = [], [], [], []
            for _ in range(reps):
                Y, P, L, J = [], [], [], []
                for t in lst:
                    if t["bad_json"]:  # 공식 코드는 후행 쉼표 파일을 건너뜀
                        continue
                    pred = make_pred(t)
                    l, j, y, p = score_trace(t["gt"], pred)
                    L.append(l); J.append(j); Y.append(y); P.append(p)
                locs.append(np.mean(L)); joints.append(np.mean(J))
                Ys.append(weighted_f1(np.vstack(Y), np.vstack(P)))
            out[sp] = {"loc": float(np.mean(locs)), "joint": float(np.mean(joints)), "cat_f1": float(np.mean(Ys))}
        return out

    prior = Counter(c for sp in traces for t in traces[sp] for _, c in t["gt"] if c in ALL_CATS)
    top = [c for c, _ in prior.most_common()]
    C = {}
    C["all_spans_x_all_21_cats"] = run_predictor(lambda t: [(s, c) for s in t["info"]["span_ids"] for c in ALL_CATS])
    for m in (1, 2, 3):
        C[f"all_spans_x_top{m}_cats"] = run_predictor(lambda t, m=m: [(s, c) for s in t["info"]["span_ids"] for c in top[:m]])
    for m in (1, 2, 3, 4, 5, 6, 8):
        C[f"no_location_top{m}_cats"] = run_predictor(lambda t, m=m: [("", c) for c in top[:m]])
    # 무작위: 정답 오류 수와 같은 개수의 span을 무작위로(범주는 전체 사전확률 표본)
    pc = np.array([prior[c] for c in ALL_CATS], float); pc /= pc.sum()

    def rand_pred(t):
        k = len(t["gt"])
        ids = t["info"]["span_ids"]
        sel = rng.choice(len(ids), size=min(k, len(ids)), replace=False)
        cs = rng.choice(len(ALL_CATS), size=len(sel), p=pc)
        return [(ids[i], ALL_CATS[j]) for i, j in zip(sel, cs)]
    C["random_k_spans_prior_cats(100 reps)"] = run_predictor(rand_pred, reps=100)

    # 무작위 위치 위치정확도 기대값(해석식): k개 span을 무작위로 고르면 정답 위치 하나를 맞힐 확률 k/N
    def rand_loc_expected(t, mult):
        gl = {l for l, _ in t["gt"]}
        n = t["info"]["n_spans"]
        k = min(mult * len(t["gt"]), n)
        return k / n if gl else 0
    for mult in (1, 2, 5):
        C[f"random_loc_expected_k={mult}x_gold_errors"] = {
            sp: {"loc": float(np.mean([rand_loc_expected(t, mult) for t in lst if not t["bad_json"]]))} for sp, lst in traces.items()}
    # 정답 오류 span은 모두 LLM 또는 TOOL 종류(CHAIN·AGENT 없음)이므로, 후보를 이 둘로 좁힌 무작위 기준선도 계산
    def rand_loc_expected_lt(t, mult):
        gl = {l for l, _ in t["gt"]}
        lt = [s for s in t["info"]["span_ids"] if t["info"]["span_kind"][s] in ("LLM", "TOOL")]
        k = min(mult * len(t["gt"]), len(lt))
        return k / len(lt) if gl and lt else 0
    for mult in (1, 2):
        C[f"random_loc_expected_LLM_TOOL_spans_only_k={mult}x_gold_errors"] = {
            sp: {"loc": float(np.mean([rand_loc_expected_lt(t, mult) for t in lst if not t["bad_json"]]))} for sp, lst in traces.items()}
    res["trivial_predictors"] = C

    # ---- D. 표 1 값의 표본 오차 상한과 Holm ----
    from scipy import stats
    n_eff = {"GAIA": sum(1 for t in traces["GAIA"] if not t["bad_json"]), "SWE Bench": len(traces["SWE Bench"])}
    T1 = {  # 모델: (GAIA catF1, loc, joint, SWE catF1, loc, joint)
        "Llama-4-Scout": (0.041, 0.000, 0.000, 0.050, 0.000, 0.000),
        "Llama-4-Maverick": (0.122, 0.023, 0.000, 0.191, 0.083, 0.000),
        "GPT-4.1": (0.218, 0.107, 0.028, 0.166, 0.000, 0.000),
        "o1": (0.138, 0.040, 0.013, None, None, None),
        "o3": (0.296, 0.535, 0.092, None, None, None),
        "Claude-3.7-Sonnet": (0.254, 0.204, 0.047, None, None, None),
        "Gemini-2.5-Pro": (0.389, 0.546, 0.183, 0.148, 0.238, 0.050),
        "Gemini-2.5-Flash": (0.337, 0.372, 0.100, 0.213, 0.060, 0.000),
    }
    res["table1_input"] = T1
    D = {"n_eff": n_eff, "se_upper_bound": {}, "pairs": {}}
    # 위치·결합 정확도는 trace별 [0,1] 값의 평균이므로 분산 <= p(1-p) (Popoviciu). 이 값을 SE 상한으로 쓴다(3회 실행 평균이라 실행 간 분산은 포함 안 됨).
    def se_ub(p, n):
        return float(np.sqrt(max(p * (1 - p), 1e-12) / n))
    names = list(T1)
    for si, (sp, off) in enumerate((("GAIA", 0), ("SWE Bench", 3))):
        for mi, mname in enumerate(("cat_f1", "loc", "joint")):
            if mname == "cat_f1":
                continue  # F1은 trace별 평균이 아니라 풀링 지표라 이 상한을 쓰지 않는다
            key = f"{sp}/{mname}"
            vals = {m: T1[m][off + mi] for m in names if T1[m][off + mi] is not None}
            D["se_upper_bound"][key] = {m: {"value": v, "se_ub": se_ub(v, n_eff[sp]),
                                           "ci95_half": 1.96 * se_ub(v, n_eff[sp])} for m, v in vals.items()}
            ps, labs = [], []
            ms = list(vals)
            for i in range(len(ms)):
                for j in range(i + 1, len(ms)):
                    a, b = ms[i], ms[j]
                    se = np.sqrt(se_ub(vals[a], n_eff[sp]) ** 2 + se_ub(vals[b], n_eff[sp]) ** 2)
                    z = (vals[a] - vals[b]) / se
                    ps.append(2 * (1 - stats.norm.cdf(abs(z)))); labs.append((a, b, vals[a] - vals[b], float(z)))
            # Holm
            order = np.argsort(ps)
            m_ = len(ps); adj = [None] * m_; run = 0.0
            for rank, idx in enumerate(order):
                run = max(run, min(1.0, (m_ - rank) * ps[idx]))
                adj[idx] = run
            D["pairs"][key] = {"n_pairs": m_, "n_sig_raw05": int(sum(p < 0.05 for p in ps)),
                               "n_sig_holm05": int(sum(a < 0.05 for a in adj)),
                               "sig_holm": [f"{l[0]} vs {l[1]} diff={l[2]:+.3f} z={l[3]:.2f} p_holm={adj[k]:.3g}"
                                            for k, l in enumerate(labs) if adj[k] < 0.05]}
    # 표본 변동 크기의 참고값: 범주 F1(풀링)에 대해 정답 trace를 부트스트랩해 고정 예측기의 점수 변동을 잼
    lst_all = [t for t in traces["GAIA"] if not t["bad_json"]]
    Y = np.vstack([score_trace(t["gt"], [])[2] for t in lst_all])
    Pm = np.zeros_like(Y)
    for c in top[:6]:
        Pm[:, ALL_CATS.index(c)] = 1
    base = weighted_f1(Y, Pm)
    bs = []
    for _ in range(2000):
        idx = rng.integers(0, len(Y), len(Y))
        bs.append(weighted_f1(Y[idx], Pm[idx]))
    D["catf1_bootstrap_ref"] = {"predictor": "GAIA 상위 6범주를 모든 trace에 예측(기준선)", "point": base,
                                 "boot_sd": float(np.std(bs)), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    res["table1_uncertainty"] = D

    # ---- E. 길이와 성능의 상관(표 3) 점검 ----
    E = {}
    all_t = [(sp, t) for sp in traces for t in traces[sp] if not t["bad_json"]]
    by = np.array([t["info"]["bytes"] for _, t in all_t], float)
    nsp = np.array([t["info"]["n_spans"] for _, t in all_t], float)
    nerr = np.array([len(t["gt"]) for _, t in all_t], float)
    is_swe = np.array([sp == "SWE Bench" for sp, _ in all_t], float)
    # 무작위 위치 기준선의 trace별 기대 위치정확도(k=정답 오류 수)
    rl = np.array([min(len(t["gt"]), t["info"]["n_spans"]) / t["info"]["n_spans"] for _, t in all_t])
    # 정답 span을 이미 아는 "모든 span 나열 한도 K개" 같은 기계적 효과: 오류 수가 늘수록 recall 분모가 커짐
    E["n_pooled"] = len(all_t)
    E["spearman_bytes_vs_random_loc_baseline_pooled"] = float(stats.spearmanr(by, rl)[0])
    E["spearman_bytes_vs_n_spans"] = float(stats.spearmanr(by, nsp)[0])
    E["spearman_bytes_vs_n_gold_errors"] = float(stats.spearmanr(by, nerr)[0])
    E["spearman_bytes_vs_is_swe"] = float(stats.spearmanr(by, is_swe)[0])
    for sp in traces:
        idx = np.array([s == sp for s, _ in all_t])
        E[f"{sp}_n"] = int(idx.sum())
        E[f"{sp}_spearman_bytes_vs_random_loc_baseline"] = float(stats.spearmanr(by[idx], rl[idx])[0])
        E[f"{sp}_spearman_bytes_vs_n_gold_errors"] = float(stats.spearmanr(by[idx], nerr[idx])[0])
        E[f"{sp}_spearman_bytes_vs_n_spans"] = float(stats.spearmanr(by[idx], nsp[idx])[0])
    # 표 3의 상관 계수가 n=148(또는 117, 31)에서 가지는 p값 (Pearson t 검정)
    def p_of_r(r, n):
        t = r * np.sqrt((n - 2) / (1 - r * r))
        return float(2 * stats.t.sf(abs(t), n - 2))
    E["table3_p_values"] = {f"r={r}": {f"n={n}": p_of_r(r, n) for n in (31, 117, 148)} for r in (-0.379, -0.291, -0.296, -0.508, -0.349, -0.225)}
    res["length_vs_performance"] = E

    # ---- F. 주석자 일치(재검토율) 산술 ----
    F = {}
    F["swe"] = {"spans_reviewed": 444, "pct_modified": 5.63, "implied_spans_modified": 444 * 0.0563,
                "pct_by_category": {"Resource Abuse": 33.33, "Language-only": 20.83, "Tool-related": 12.5},
                "denominators_that_make_pcts_integer": [d for d in range(1, 60) if all(abs(round(p * d / 100) * 100 / d - p) < 0.01 for p in (33.33, 20.83, 12.5))][:3]}
    F["gaia"] = {"spans_reviewed": 697, "pct_modified": 5.31, "implied_spans_modified": 697 * 0.0531,
                 "pct_by_category": {"Language-only": 23.08, "Resource Abuse": 19.23, "Poor Information Retrieval": 19.23},
                 "denominators_that_make_pcts_integer": [d for d in range(1, 60) if all(abs(round(p * d / 100) * 100 / d - p) < 0.01 for p in (23.08, 19.23))][:3]}
    # 검토된 span 수 vs 전체: 검토 trace 비율과 span 비율
    F["reviewed_traces"] = {"swe": 30, "gaia": 33, "total": 63, "total_traces_dataset": 148}
    F["reviewed_span_share"] = {"swe_444_of_1010": 444 / 1010, "gaia_697_of_977": 697 / 977}
    # 수정된 span 수 대비 정답 오류 span 비율(검토 trace의 오류 span 비율은 전체 평균으로 추정)
    F["modified_spans_over_est_error_spans"] = {
        "swe": 444 * 0.0563 / (444 * A["SWE Bench"]["error_span_fraction"]),
        "gaia": 697 * 0.0531 / (697 * A["GAIA"]["error_span_fraction"])}
    res["agreement_arithmetic"] = F

    # ---- G. 논문 표 5와 공개 데이터 대조 ----
    G = {
        "table5_paper": {"GAIA": {"traces": 118, "spans": 977, "errors": 579, "unique_error_spans": 383},
                         "SWE": {"traces": 31, "spans": 1010, "errors": 256, "unique_error_spans": 192}},
        "text_paper": {"total_traces": 148, "total_errors": 841, "spans": 1987, "error_spans": 575,
                       "traces_with_errors_gaia": 114, "traces_with_errors_swe": 30,
                       "formatting_plus_instruction": 353},
        "public": {sp: {"traces": A[sp]["n_traces"], "spans": A[sp]["spans_total"], "errors": A[sp]["n_errors"],
                        "unique_error_spans": A[sp]["unique_error_locations_total"],
                        "traces_with_errors": A[sp]["n_traces"] - A[sp]["traces_with_zero_errors"]} for sp in A},
    }
    res["paper_vs_public"] = G

    # ---- H. 추가 점검: 추론 강도 절제(표 4), 초록의 11%, 사람 점수(표 6의 상관) ----
    H = {}
    ab = {"high": (0.296, 0.535, 0.092), "medium": (0.277, 0.373, 0.104), "low": (0.264, 0.331, 0.071)}
    H["table4_monotone_check"] = {
        "cat_f1_decreasing": ab["high"][0] > ab["medium"][0] > ab["low"][0],
        "loc_decreasing": ab["high"][1] > ab["medium"][1] > ab["low"][1],
        "joint_decreasing": ab["high"][2] > ab["medium"][2] > ab["low"][2]}
    n = n_eff["GAIA"]
    H["o3_effort_pairs_unpaired_ub"] = {}
    ps = []; keys = []
    for mi, mname in ((1, "loc"), (2, "joint")):
        for a, b in (("high", "medium"), ("medium", "low"), ("high", "low")):
            pa, pb = ab[a][mi], ab[b][mi]
            se = np.sqrt(se_ub(pa, n) ** 2 + se_ub(pb, n) ** 2)
            z = (pa - pb) / se
            ps.append(2 * (1 - stats.norm.cdf(abs(z)))); keys.append(f"{mname}:{a}-{b} diff={pa - pb:+.3f} z={z:.2f}")
    order = np.argsort(ps); m_ = len(ps); adj = [None] * m_; run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, min(1.0, (m_ - rank) * ps[idx])); adj[idx] = run
    H["o3_effort_pairs_unpaired_ub"] = {k: float(a) for k, a in zip(keys, adj)}
    H["abstract_11pct"] = {"mean_of_two_splits": (0.183 + 0.050) / 2,
                            "trace_weighted": (n_eff["GAIA"] * 0.183 + n_eff["SWE Bench"] * 0.050) / (n_eff["GAIA"] + n_eff["SWE Bench"])}
    from scipy.stats import pearsonr
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        v = pearsonr([5, 5, 5, 5], [5, 4, 5, 5])[0]
    H["pearson_with_constant_human_scores"] = {"value": None if v != v else float(v), "note": "상수 입력이면 scipy가 NaN을 돌려줌"}
    sc = {}
    for sp, lst in traces.items():
        d = {}
        for k in ("reliability_score", "security_score", "instruction_adherence_score", "plan_opt_score", "overall"):
            vals = []
            for t in lst:
                v_ = t["scores"].get(k)
                try:
                    vals.append(float(v_))
                except (TypeError, ValueError):
                    pass
            d[k] = {"n": len(vals), "mean": float(np.mean(vals)) if vals else None, "sd": float(np.std(vals)) if vals else None,
                    "dist": dict(Counter(vals))}
        ok = [t for t in lst if all(t["scores"].get(k) is not None for k in ("reliability_score", "security_score", "instruction_adherence_score", "plan_opt_score", "overall"))]
        d["overall_equals_mean_of_four"] = float(np.mean([abs(float(t["scores"]["overall"]) - np.mean([float(t["scores"][k]) for k in ("reliability_score", "security_score", "instruction_adherence_score", "plan_opt_score")])) < 0.01 for t in ok])) if ok else None
        sc[sp] = d
    H["human_scores"] = sc
    res["extra_checks"] = H
    res["per_trace"] = [{"split": sp, "id": t["id"], "bytes": t["info"]["bytes"], "n_spans": t["info"]["n_spans"], "n_gold_errors": len(t["gt"]), "n_gold_locations": len({l for l, _ in t["gt"]})} for sp in traces for t in traces[sp]]
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("saved", OUT)


if __name__ == "__main__":
    main()
