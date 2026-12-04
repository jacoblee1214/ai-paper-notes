"""GSM8K 데이터(공식 저장소 grade_school_math/data)의 통계 재계산과, 저자가 공개한 문항별 모델 풀이(example_model_solutions.jsonl)로
네 설정(6B/175B x 미세조정/검증)의 문항별 짝지음 비교를 한다.
사용: python3 -I analysis/gsm8k_stats.py  (data/train.jsonl, test.jsonl, example_model_solutions.jsonl 필요) -> analysis/gsm8k_stats_results.json
받는 법은 README에 있다. 데이터 파일은 게시본에 넣지 않는다."""
import json
import math
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as mi  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def load(name):
    return [json.loads(l) for l in open(os.path.join(D, name), encoding="utf-8")]


def dist(xs):
    c = Counter(xs)
    return {str(k): c[k] for k in sorted(c)}


def split_stats(rows, key="answer"):
    steps = [mi.step_count(r[key]) for r in rows]
    ann_per = [len(mi.calc_annotations(r[key])) for r in rows]
    lines = sum(steps)
    ans = [mi.final_answer(r[key]) for r in rows]
    a = np.array([x for x in ans if x is not None])
    is_int = np.isclose(a, np.round(a))
    # 주석 값이 식과 맞는지(부록 C: 주석이 틀리는 일은 거의 없다고 함)
    ok = bad = skip = 0
    for r in rows:
        for expr, val in mi.calc_annotations(r[key]):
            v = mi.eval_annotation(expr)
            try:
                tv = float(val.replace(",", ""))
            except ValueError:
                skip += 1
                continue
            if v is None:
                skip += 1
            elif abs(v - tv) <= 0.01 * max(1.0, abs(v)):
                ok += 1
            else:
                bad += 1
    qlen = [len(r["question"].split()) for r in rows]
    return {
        "n": len(rows),
        "steps_dist": dist(steps), "steps_mean": float(np.mean(steps)), "steps_median": float(np.median(steps)),
        "steps_min": int(min(steps)), "steps_max": int(max(steps)),
        "share_2_to_8_steps": float(np.mean([2 <= s <= 8 for s in steps])), "steps_ge_9": int(sum(s >= 9 for s in steps)),
        "problems_with_any_annotation": float(np.mean([n > 0 for n in ann_per])),
        "annotations_total": int(sum(ann_per)), "annotations_per_step": float(sum(ann_per) / lines),
        "annotation_eval_ok": ok, "annotation_eval_mismatch": bad, "annotation_eval_skipped": skip,
        "answer_missing": int(sum(x is None for x in ans)),
        "answer_integer_share": float(is_int.mean()), "answer_negative": int((a < 0).sum()),
        "answer_median": float(np.median(a)), "answer_p95": float(np.percentile(a, 95)), "answer_max": float(a.max()),
        "answer_le_10": float((a <= 10).mean()), "answer_le_100": float((a <= 100).mean()), "answer_le_1000": float((a <= 1000).mean()),
        "answer_top10": Counter(int(x) for x, i in zip(a, is_int) if i).most_common(10),
        "answer_digits_dist": dist([len(str(int(abs(x)))) for x, i in zip(a, is_int) if i]),
        "question_words_mean": float(np.mean(qlen)), "question_words_p95": float(np.percentile(qlen, 95)),
    }


def mcnemar_exact(b, c):
    """불일치 쌍 b(A만 맞음), c(B만 맞음)의 양측 정확 이항 검정(p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return float(min(1.0, 2 * p))


def wilson(k, n, z=1.96):
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [float(c - h), float(c + h)]


def model_steps(text):
    """모델 풀이의 단계 수: 마지막 `A: 답` 줄은 단계로 세지 않는다."""
    return len([ln for ln in text.strip().split("\n") if ln.strip() and not ln.lstrip().startswith("A:")])


def paired(sols, test_rows):
    cfgs = ["6b_finetuning", "6b_verification", "175b_finetuning", "175b_verification"]
    corr = {c: np.array([r[c]["is_correct"] for r in sols], bool) for c in cfgs}
    n = len(sols)
    out = {"n": n, "acc": {c: float(corr[c].mean()) for c in cfgs}, "wilson95": {c: wilson(int(corr[c].sum()), n) for c in cfgs}, "pairs": {}}
    for a, b in [("6b_finetuning", "6b_verification"), ("175b_finetuning", "175b_verification"), ("6b_verification", "175b_finetuning"),
                 ("6b_finetuning", "175b_finetuning"), ("6b_verification", "175b_verification")]:
        x, y = corr[a], corr[b]
        only_a, only_b = int((x & ~y).sum()), int((~x & y).sum())
        diff = float(y.mean() - x.mean())
        # 짝지음 차이의 표준오차: 불일치 쌍만으로 (b+c - (b-c)^2/n)^0.5 / n
        se = math.sqrt(max(only_a + only_b - (only_b - only_a) ** 2 / n, 0.0)) / n
        out["pairs"][f"{a} -> {b}"] = {"only_first": only_a, "only_second": only_b, "both": int((x & y).sum()), "neither": int((~x & ~y).sum()),
                                      "diff_pp": 100 * diff, "paired_se_pp": 100 * se, "paired_95ci_pp": [100 * (diff - 1.96 * se), 100 * (diff + 1.96 * se)],
                                      "mcnemar_exact_p": mcnemar_exact(only_a, only_b),
                                      "unpaired_z": float(diff / math.sqrt(x.mean() * (1 - x.mean()) / n + y.mean() * (1 - y.mean()) / n))}
    # 문항 난이도(정답 풀이의 단계 수)별 정확도
    assert [r["question"] for r in sols] == [r["question"] for r in test_rows]
    gt_steps = np.array([mi.step_count(r["answer"]) for r in test_rows])  # 정답 풀이의 단계 수(test.jsonl)
    by = {}
    for s in sorted(set(gt_steps)):
        m = gt_steps == s
        by[str(int(s))] = {"n": int(m.sum()), **{c: float(corr[c][m].mean()) for c in cfgs}}
    out["by_gt_steps"] = by
    # 어느 설정이 맞춘 문항의 합집합(오라클 상한)
    out["union_6b_any"] = float((corr["6b_finetuning"] | corr["6b_verification"]).mean())
    out["union_175b_any"] = float((corr["175b_finetuning"] | corr["175b_verification"]).mean())
    # 검증이 고친 문항과 깨뜨린 문항 (불일치 쌍 비율)
    for size in ("6b", "175b"):
        f, v = corr[f"{size}_finetuning"], corr[f"{size}_verification"]
        out[f"{size}_fixed_by_verification"] = int((~f & v).sum())
        out[f"{size}_broken_by_verification"] = int((f & ~v).sum())
    # 풀이 길이(단계 수) 비교: 모델 출력 단계 수 평균
    out["model_steps_mean"] = {c: float(np.mean([model_steps(r[c]["solution"]) for r in sols])) for c in cfgs}
    # "맞는 답, 틀린 풀이": 정답 설정에서 계산기 주석이 식과 어긋나는 풀이 비율(식 값이 다른 것)
    mism = {}
    for c in cfgs:
        k = tot = 0
        for r in sols:
            if not r[c]["is_correct"]:
                continue
            tot += 1
            bad = False
            for expr, val in mi.calc_annotations(r[c]["solution"]):
                v = mi.eval_annotation(expr)
                try:
                    tv = float(val.replace(",", ""))
                except ValueError:
                    continue
                if v is not None and abs(v - tv) > 0.01 * max(1.0, abs(v)):
                    bad = True
            k += bad
        mism[c] = {"correct_with_annotation_mismatch": k, "correct_total": tot}
    out["correct_but_annotation_mismatch"] = mism
    # 정답 레이블 형식 확인
    out["gt_answer_format_A"] = sum(1 for r in sols if "A:" in r["ground_truth"].split("\n")[-1])
    return out


def main():
    tr, te, so = load("train.jsonl"), load("test.jsonl"), load("example_model_solutions.jsonl")
    res = {"train": split_stats(tr), "test": split_stats(te), "paired_example_solutions": paired(so, te)}
    # 시험 문항과 example_model_solutions 문항이 같은 문항인지
    res["example_solutions_questions_equal_test"] = [r["question"] for r in so] == [r["question"] for r in te]
    res["train_test_question_overlap_exact"] = len({r["question"] for r in tr} & {r["question"] for r in te})
    res["train_duplicate_questions"] = len(tr) - len({r["question"] for r in tr})
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gsm8k_stats_results.json"), "w"), ensure_ascii=False, indent=1)
    t, e = res["train"], res["test"]
    print("train", t["n"], "steps mean", round(t["steps_mean"], 2), t["steps_dist"])
    print("test ", e["n"], "steps mean", round(e["steps_mean"], 2), e["steps_dist"])
    for k in ("problems_with_any_annotation", "annotations_per_step", "annotation_eval_ok", "annotation_eval_mismatch", "annotation_eval_skipped", "answer_integer_share", "answer_negative", "answer_median", "answer_p95", "answer_max", "answer_le_10", "answer_le_100", "answer_le_1000", "answer_top10"):
        print(k, t[k], "|", e[k])
    p = res["paired_example_solutions"]
    print(p["acc"])
    for k, v in p["pairs"].items():
        print(k, v["only_first"], v["only_second"], round(v["diff_pp"], 1), [round(x, 1) for x in v["paired_95ci_pp"]], v["mcnemar_exact_p"], round(v["unpaired_z"], 1))
    print({k: (v["n"], round(v["6b_finetuning"],3), round(v["6b_verification"],3), round(v["175b_finetuning"],3), round(v["175b_verification"],3)) for k, v in p["by_gt_steps"].items()})
    print(res["example_solutions_questions_equal_test"], res["train_test_question_overlap_exact"], res["train_duplicate_questions"], p["union_6b_any"], p["union_175b_any"])
    print(p["correct_but_annotation_mismatch"], p["model_steps_mean"], p["gt_answer_format_A"])


if __name__ == "__main__":
    main()
