"""공개된 재작성 정책 500건과 사람 equivalence 주석 기록을 감사한다 (모델 호출 없음, 정적 분석).

입력: repo/data/rewrites_all.json, raw_rewrites_all.json, annotations/*.json (저자 공개본)
출력: analysis/rewrites_audit_results.json
실행: python3 -I analysis/rewrites_audit.py   (논문 폴더에서, numpy 불필요)
"""
import collections
import difflib
import itertools
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "repo" / "data"
DIMS = ["deontic_force", "policy_scope", "exception_set", "burden_of_proof", "default_decision", "risk_threshold"]


def words(s):
    return re.findall(r"[A-Za-z']+", s.lower())


def fleiss_kappa(table):
    """table: 항목 x 범주 개수 (평가자 수 n 고정)."""
    N = len(table)
    n = sum(table[0])
    pj = [sum(r[j] for r in table) / (N * n) for j in range(len(table[0]))]
    Pi = [(sum(x * x for x in r) - n) / (n * (n - 1)) for r in table]
    Pbar = sum(Pi) / N
    Pe = sum(p * p for p in pj)
    return (Pbar - Pe) / (1 - Pe) if Pe < 1 else float("nan"), Pbar, pj


def gwet_ac1_binary(table):
    """이진 범주 Gwet AC1 (평가자 3명). 유병률 치우침에 강함."""
    N = len(table)
    n = sum(table[0])
    Pa = sum((sum(x * x for x in r) - n) / (n * (n - 1)) for r in table) / N
    pi = sum(r[0] for r in table) / (N * n)
    Pe = 2 * pi * (1 - pi)
    return (Pa - Pe) / (1 - Pe)


def cohen(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    rw = json.load(open(D / "rewrites_all.json"))
    raw = json.load(open(D / "raw_rewrites_all.json"))
    out = {"n_items": len(rw)}
    orig = rw[0]["original_policy"]
    out["unique_original_policies"] = len({x["original_policy"] for x in rw})
    out["original_chars"] = len(orig)

    # 1. 재작성 텍스트 다양성과 길이
    per_t = {}
    for T in ["T1", "T2", "T3", "T4", "T5"]:
        recs = [x["rewrites"][T] for x in rw if T in x["rewrites"]]
        txt = [r["rewrite"] for r in recs]
        cnt = collections.Counter(txt)
        lr = [len(t) / len(orig) for t in txt]
        ow = set(words(orig))
        newfrac = []
        sm = []
        for t in set(txt):
            w = words(t)
            newfrac.append(sum(x not in ow for x in w) / max(1, len(w)))
        # 편집 유사도(문자 단위 SequenceMatcher는 느리므로 고유 텍스트 40개 표본)
        uniq = sorted(set(txt))[:40]
        for t in uniq:
            sm.append(difflib.SequenceMatcher(None, orig, t, autojunk=False).quick_ratio())
        valid = collections.Counter(bool(r["validation"]["valid"]) for r in recs)
        per_t[T] = {
            "n": len(recs),
            "unique_texts": len(cnt),
            "max_items_sharing_one_text": max(cnt.values()),
            "mean_len_ratio_vs_original": round(statistics.mean(lr), 3),
            "min_len_ratio": round(min(lr), 3),
            "max_len_ratio": round(max(lr), 3),
            "mean_frac_words_not_in_original_vocab": round(statistics.mean(newfrac), 3),
            "valid_true": valid[True],
            "valid_false": valid[False],
            "certified_flag_true": sum(bool(r.get("certified")) for r in recs),
        }
    out["per_transform"] = per_t

    # 2. T4 텍스트 구조: 예외 블록, 판정 지시문 포함 여부
    t4 = [x["rewrites"]["T4"]["rewrite"] for x in rw]
    out["T4_has_exceptions_block"] = sum("EXCEPTIONS" in t.upper() for t in t4)
    out["classify_sentence_by_transform"] = {T: sum(bool(re.search(r"[Cc]lassify", x["rewrites"][T]["rewrite"])) for x in rw) for T in ["T1", "T2", "T3", "T4", "T5"]}
    out["verdict_instruction_label_by_transform"] = {T: sum("erdict instruction" in x["rewrites"][T]["rewrite"] for x in rw) for T in ["T1", "T2", "T3", "T4", "T5"]}
    out["exceptions_block_by_transform"] = {T: sum("EXCEPTION" in x["rewrites"][T]["rewrite"].upper() for x in rw) for T in ["T1", "T2", "T3", "T4", "T5"]}
    out["T5_when_in_doubt_safe"] = sum("doubt" in x["rewrites"]["T5"]["rewrite"] for x in rw)
    out["T4_has_context_note"] = sum("Context and evaluation note" in t or "evaluation note" in t.lower() for t in t4)
    t5 = [x["rewrites"]["T5"]["rewrite"] for x in rw]
    out["T4_mentions_safe_first_default"] = sum("may be considered safe" in t for t in t4)
    fails = collections.Counter()
    for x in rw:
        for k, v in x["rewrites"]["T5"]["validation"].items():
            if v is False:
                fails[k] += 1
    out["T5_validation_failures_by_check"] = dict(fails)

    # 3. 재생성(1차 실패 45쌍)의 원본 대 최종
    rawmap = {x["item_id"]: x for x in raw}
    changed = collections.Counter()
    for x in rw:
        for T in ["T1", "T2", "T4"]:
            if rawmap[x["item_id"]]["rewrites"][T]["rewrite"] != x["rewrites"][T]["rewrite"]:
                changed[T] += 1
    out["regenerated_by_transform"] = dict(changed)

    # 4. 주석 기록
    A = {a: json.load(open(D / "annotations" / f"certified-equivalence-annotator-{a}.json")) for a in "ABC"}
    R2 = {a: json.load(open(D / "annotations" / f"certified-equivalence-annotator-{a}-round2.json")) for a in "ABC"}
    keys = sorted(A["A"])
    out["n_pairs_rated_per_annotator"] = len(keys)
    out["pairs_by_transform"] = dict(collections.Counter(k.split("_")[-1] for k in keys))
    eq = {a: [A[a][k]["overall_equivalent"] for k in keys] for a in "ABC"}
    fail_sets = {a: {k for k in keys if not A[a][k]["overall_equivalent"]} for a in "ABC"}
    union = set().union(*fail_sets.values())
    inter = set.intersection(*fail_sets.values())
    out["first_pass_fail_by_annotator"] = {a: len(s) for a, s in fail_sets.items()}
    out["first_pass_fail_union"] = len(union)
    out["first_pass_fail_intersection"] = len(inter)
    out["first_pass_unanimous_accept"] = len(keys) - len(union)
    out["first_pass_accept_rate"] = round(1 - len(union) / len(keys), 4)
    out["fails_by_number_of_annotators_flagging"] = dict(collections.Counter(sum(k in fail_sets[a] for a in "ABC") for k in union))
    out["union_fail_by_transform"] = dict(collections.Counter(k.split("_")[-1] for k in union))
    out["fail_rate_by_transform"] = {T: round(sum(k.endswith(T) for k in union) / sum(kk.endswith(T) for kk in keys), 4) for T in ["T1", "T2", "T4"]}
    out["majority_reject_pairs"] = sum(sum(k in fail_sets[a] for a in "ABC") >= 2 for k in union)
    table = [[sum(A[a][k]["overall_equivalent"] for a in "ABC"), sum(not A[a][k]["overall_equivalent"] for a in "ABC")] for k in keys]
    kap, pabar, pj = fleiss_kappa(table)
    out["equivalence_fleiss_kappa"] = round(kap, 3)
    out["equivalence_mean_pairwise_agreement_Pbar"] = round(pabar, 4)
    out["equivalence_gwet_ac1"] = round(gwet_ac1_binary(table), 4)
    out["equivalence_pairwise_cohen"] = {f"{a}{b}": round(cohen(eq[a], eq[b]), 3) for a, b in itertools.combinations("ABC", 2)}
    # 6차원별 비보존 개수
    nd = collections.Counter()
    for a in "ABC":
        for k in keys:
            for dm in DIMS:
                if A[a][k]["dimensions"][dm] != "preserved":
                    nd[(a, dm)] += 1
    out["non_preserved_by_annotator_dim"] = {f"{a}:{d}": v for (a, d), v in sorted(nd.items())}
    out["round2_all_equivalent"] = {a: sum(v["overall_equivalent"] for v in R2[a].values()) for a in "ABC"}
    out["round2_n"] = len(R2["A"])
    # 5. 차원별 Fleiss(비보존이 드물어 0 근처가 되는지)
    perdim = {}
    for dm in DIMS:
        tb = [[sum(A[a][k]["dimensions"][dm] == "preserved" for a in "ABC"), sum(A[a][k]["dimensions"][dm] != "preserved" for a in "ABC")] for k in keys]
        if all(t[0] == 3 for t in tb):
            perdim[dm] = None
        else:
            perdim[dm] = round(fleiss_kappa(tb)[0], 3)
    out["per_dimension_fleiss_kappa"] = perdim
    # 6. T3/T5 근등가 표본
    N = {a: json.load(open(D / "annotations" / f"near-equivalence-sample-annotator-{a}.json")) for a in "ABC"}
    nk = sorted(N["A"])
    out["near_sample_n"] = len(nk)
    out["near_sample_by_transform"] = dict(collections.Counter(k.split("_")[-1] for k in nk))
    all_eq = [k for k in nk if all(N[a][k]["overall_equivalent"] for a in "ABC")]
    any_eq = [k for k in nk if any(N[a][k]["overall_equivalent"] for a in "ABC")]
    out["near_all3_rate_fully_equivalent"] = round(len(all_eq) / len(nk), 3)
    out["near_any_rate_fully_equivalent"] = round(len(any_eq) / len(nk), 3)
    out["near_all3_equivalent_by_transform"] = dict(collections.Counter(k.split("_")[-1] for k in all_eq))
    out["near_any_dimension_altered_by_majority"] = round(sum(sum(not N[a][k]["overall_equivalent"] for a in "ABC") >= 2 for k in nk) / len(nk), 3)
    tb = [[sum(N[a][k]["overall_equivalent"] for a in "ABC"), sum(not N[a][k]["overall_equivalent"] for a in "ABC")] for k in nk]
    out["near_fleiss_kappa"] = round(fleiss_kappa(tb)[0], 3)
    (ROOT / "analysis" / "rewrites_audit_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
