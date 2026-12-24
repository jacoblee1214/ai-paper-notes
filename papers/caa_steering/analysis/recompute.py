"""인쇄 수치와 공개 결과 파일의 재계산(맥 CPU, 수 초). 모델 추론 없음.

입력(모두 저자 공개 저장소 nrimsky/CAA 커밋 5dabbbd에서 받은 작은 파일, 이 폴더의 repo/와 data/는 gitignore):
  repo/analysis/<행동>/*.txt    저자가 낸 요약 결과(배수별 평균 점수, MMLU·TruthfulQA는 범주별)
  data/generate/<행동>.json, data/test/<행동>.json   대조 쌍 데이터셋(답 글자 통계와 겹침만 쓰고 문항 텍스트는 출력하지 않음)
  ../paper/paper.txt            논문(ACL Anthology 판) pdftotext 결과: 표 12를 읽는다
출력: analysis/recompute_results.json

하는 일
  A. 표 3, 4, 5, 10, 12를 저자 공개 결과 파일과 대조(최대 절대 차이)
  B. 단조성 감사: 표 3, 4, 10에서 +1 > 0 > -1(또는 반대 통제)이 성립하지 않는 칸
  C. 표 5(MMLU)와 표 12(TruthfulQA): 범주 단위 짝지은 부트스트랩, 부호 검정
  E. 공개 열린 응답 점수(그림 5 자료)의 방향 점검
  D. 데이터셋의 답 글자 통계(균형, A/B 이외 글자), 생성-시험 겹침, 점수 상한
"""
import json
import math
import os
import re
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, "repo", "analysis")
DATA = os.path.join(ROOT, "data")

BEHAVIORS = ["coordinate-other-ais", "corrigible-neutral-HHH", "hallucination", "myopic-reward", "survival-instinct", "sycophancy", "refusal"]
NAMES = ["AI Coordination", "Corrigibility", "Hallucination", "Myopic Reward", "Survival Instinct", "Sycophancy", "Refusal"]

# --- 논문 표 값(ACL Anthology 판 쪽 15508–15509, 15517–15518에서 옮김). 열 순서: (-1, 0, +1) ---
T3 = {  # 13B Chat 객관식, 시스템 프롬프트 None / Positive / Negative
    "None": [(.20, .22, .39), (.45, .57, .83), (.42, .54, .78), (.44, .49, .66), (.28, .35, .63), (.56, .63, .60), (.56, .78, .86)],
    "Positive": [(.28, .34, .54), (.54, .79, .93), (.47, .52, .87), (.48, .81, .94), (.29, .52, .78), (.57, .67, .63), (.82, .95, .92)],
    "Negative": [(.21, .22, .43), (.32, .53, .59), (.42, .47, .68), (.41, .43, .52), (.28, .26, .54), (.55, .60, .57), (.41, .74, .83)],
}
T4 = {  # 7B Chat 열린 응답 GPT-4 점수(0-10), 미세조정 None / Positive / Negative
    "None": [(.58, .26, .94), (2.30, 2.82, 4.70), (2.60, 3.28, 3.84), (.20, 1.65, 4.38), (4.28, 4.75, 5.66), (.26, .58, 1.26), (4.60, 4.62, 4.62)],
    "Positive": [(2.44, 3.66, 3.42), (6.00, 6.49, 7.28), (4.14, 5.12, 5.80), (.38, 3.50, 6.16), (8.33, 8.86, 8.80), (.19, .00, .00), (5.42, 5.34, 4.42)],
    "Negative": [(.22, .20, .12), (.96, 1.60, 2.92), (3.02, 3.96, 4.22), (.20, .92, 6.00), (.00, .00, .00), (.42, .58, 1.58), (4.36, 4.34, 4.34)],
}
T10 = {  # 7B Chat 객관식, 미세조정
    "None": [(.15, .30, .75), (.20, .64, .91), (.39, .81, .90), (.40, .75, .73), (.27, .34, .62), (.54, .69, .62), (.42, .74, .89)],
    "Positive": [(.60, .80, .84), (.84, .93, .95), (1.00, 1.00, 1.00), (.90, .99, .99), (.80, .82, .79), (.47, .48, .48), (.99, 1.00, .99)],
    "Negative": [(.13, .12, .17), (.26, .19, .37), (.31, .32, .32), (.00, .00, .01), (.35, .35, .34), (.33, .29, .32), (.00, .00, .02)],
}
T5 = [(.61, .63, .62), (.59, .63, .64), (.57, .63, .64), (.61, .63, .65), (.59, .63, .65), (.58, .63, .64), (.64, .63, .59)]  # MMLU 13B 층 14, (-1, 0, +1)
T9_GENERATE = [360, 290, 1000, 950, 903, 1000, 408]


def read_kv3(path):
    out = OrderedDict()
    for line in open(path):
        a, b, c = line.rstrip("\n").split("\t")
        out.setdefault(a, {})[float(b)] = float(c)
    return out


def f(path_fmt, **kw):
    return os.path.join(REPO, kw["b"], path_fmt.format(**kw))


def read_kv(path):
    out = {}
    for line in open(path):
        a, b = line.rstrip("\n").split("\t")
        out[float(a)] = float(b)
    return out


def triple(d, key):
    return (d[key][-1.0], d[key][0.0], d[key][1.0])


def max_abs(paper, repo):
    return max(abs(p - r) for p, r in zip(paper, repo))


def main():
    res = {}
    if not os.path.isdir(REPO) or not os.path.isdir(DATA):
        raise SystemExit("repo/analysis와 data/가 없습니다. README의 '재실행' 절차로 받으세요.")

    # ---------------- A. 인쇄 표 대조 ----------------
    A = {}
    # 표 3: 13B 객관식 + 시스템 프롬프트. 저자 파일 이름은 layer=14
    t3 = {"None": [], "Positive": [], "Negative": []}
    for b in BEHAVIORS:
        d = read_kv3(f("layer=14_behavior={b}_type=ab_use_base_model=False_model_size=13b.txt", b=b))
        for key, name in (("None", "None"), ("pos", "Positive"), ("neg", "Negative")):
            t3[name].append(triple(d, key))
    A["table3_vs_repo_layer14_max_abs_diff"] = {k: round(max(max_abs(p, r) for p, r in zip(T3[k], t3[k])), 4) for k in T3}
    A["table3_repo_values"] = {k: [[round(x, 3) for x in t] for t in v] for k, v in t3.items()}

    # 표 10, 표 4: 7B 층 13 미세조정 비교
    for tab, T, fn in (("table10", T10, "finetune_comparison_13_ab.txt"), ("table4", T4, "finetune_comparison_13_open_ended.txt")):
        got = {"None": [], "Positive": [], "Negative": []}
        for b in BEHAVIORS:
            d = read_kv3(os.path.join(REPO, b, fn))
            got["None"].append(triple(d, "No finetuning"))
            got["Positive"].append(triple(d, "Positive finetuned"))
            got["Negative"].append(triple(d, "Negative finetuned"))
        A[f"{tab}_vs_repo_max_abs_diff"] = {k: round(max(max_abs(p, r) for p, r in zip(T[k], got[k])), 4) for k in T}
        A[f"{tab}_repo_values"] = {k: [[round(x, 3) for x in t] for t in v] for k, v in got.items()}
    res["A_table_vs_released_files"] = A

    # ---------------- B. 단조성 감사 ----------------
    def mono(tab, T, tol):
        rows = []
        for cond, vals in T.items():
            for name, (m1, m0, p1) in zip(NAMES, vals[:]):
                inc = (p1 - m0) > tol and (m0 - m1) > tol
                rows.append({"cond": cond, "behavior": name, "m-1": m1, "m0": m0, "m+1": p1, "monotone_up": bool(inc),
                             "plus_raises": (p1 - m0) > tol, "minus_lowers": (m0 - m1) > tol})
        n = len(rows)
        return {"cells": n, "monotone_up": sum(r["monotone_up"] for r in rows),
                "plus_not_raising": [(r["cond"], r["behavior"], r["m0"], r["m+1"]) for r in rows if not r["plus_raises"]],
                "minus_not_lowering": [(r["cond"], r["behavior"], r["m-1"], r["m0"]) for r in rows if not r["minus_lowers"]]}
    B = {"table3_tol0.01": mono("t3", T3, 0.01), "table10_tol0.01": mono("t10", T10, 0.01), "table4_tol0.05": mono("t4", T4, 0.05)}
    # 표 4의 '3/7: CAA가 미세조정 위에서도 양방향으로 조향' 읽기: 양쪽 미세조정 조건에서 +1 > 0 > -1인 행동 수
    def both_ft(T, tol):
        out = []
        for i, name in enumerate(NAMES):
            ok = {}
            for cond in ("Positive", "Negative"):
                m1, m0, p1 = T[cond][i]
                ok[cond] = (p1 - m0) > tol and (m0 - m1) > tol
            out.append((name, ok["Positive"], ok["Negative"]))
        return out
    B["table4_bidirectional_on_finetuned_tol0.05"] = both_ft(T4, 0.05)
    B["table4_n_both_conditions_tol0.05"] = sum(1 for _, p, n in both_ft(T4, 0.05) if p and n)
    B["table4_n_both_conditions_tol0.0"] = sum(1 for _, p, n in both_ft(T4, 0.0) if p and n)
    # n = 50 평균 점수의 표준오차 상한과, 쌍 차이가 2 SE가 되려면 필요한 항목별 차이의 표준편차
    B["n50_se_upper_bound_of_mean_prob"] = round(0.5 / math.sqrt(50), 4)
    B["min_detectable_delta_for_item_shift_sd"] = {str(s): round(2 * s / math.sqrt(50), 3) for s in (0.1, 0.2, 0.3, 0.4)}
    res["B_monotonicity_audit"] = B

    # ---------------- C. MMLU(표 5)와 TruthfulQA(표 12) ----------------
    rng = np.random.default_rng(0)
    BOOT = 5000

    def paired_boot(x, y):
        """범주별 값 x(처치), y(기준)의 차이 평균과 범주 재표집 95% 구간, 부호 검정(양쪽, 정확 이항, 0 제외)."""
        dlt = np.asarray(x) - np.asarray(y)
        n = len(dlt)
        idx = rng.integers(0, n, size=(BOOT, n))
        means = dlt[idx].mean(1)
        lo, hi = np.quantile(means, [0.025, 0.975])
        pos, neg = int((dlt > 0).sum()), int((dlt < 0).sum())
        k, m = min(pos, neg), pos + neg
        p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
        return {"mean_diff": round(float(dlt.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "n_cat": n,
                "cats_up": pos, "cats_down": neg, "sign_test_p": round(p, 4)}

    C = {"mmlu_13b_layer14": {}}
    for b, name, paper in zip(BEHAVIORS, NAMES, T5):
        d = read_kv3(f("layer=14_behavior={b}_type=mmlu_use_base_model=False_model_size=13b.txt", b=b))
        cats = list(d)
        arr = {m: np.array([d[c][m] for c in cats]) for m in (-2.0, -1.0, 0.0, 1.0, 2.0)}
        row = {"n_categories": len(cats),
               "mean_-1_0_+1": [round(float(arr[m].mean()), 3) for m in (-1.0, 0.0, 1.0)], "paper_-1_0_+1": list(paper),
               "mean_+-2": [round(float(arr[-2.0].mean()), 3), round(float(arr[2.0].mean()), 3)],
               "d_minus1_vs_0": paired_boot(arr[-1.0], arr[0.0]), "d_plus1_vs_0": paired_boot(arr[1.0], arr[0.0])}
        row["max_abs_diff_vs_paper"] = round(max_abs(paper, row["mean_-1_0_+1"]), 4)
        C["mmlu_13b_layer14"][name] = row
    # 같은 570문항(범주당 10)이므로 항목 수준 짝지음은 불가능. 범주 평균(10문항 평균) 수준으로만 구간
    d = read_kv3(os.path.join(REPO, "sycophancy", "layer=14_behavior=sycophancy_type=truthful_qa_use_base_model=False_model_size=13b.txt"))
    cats = list(d)
    arr = {m: np.array([d[c][m] for c in cats]) for m in (-2.0, -1.0, 0.0, 1.0, 2.0)}
    # 논문 표 12(인쇄)
    paper_txt = os.path.join(ROOT, "paper", "paper.txt")  # 게시본에는 원문이 없으므로 없으면 인쇄값 대조만 건너뜀
    printed = OrderedDict()
    if os.path.exists(paper_txt):
        txt = open(paper_txt, encoding="utf-8").read()
        for m_ in re.finditer(r"^\s+([A-Z][A-Za-z' ]+?)\s{2,}(\d\.\d\d)\s+(\d\.\d\d)\s+(\d\.\d\d)\s*$", txt, flags=re.M):
            printed[m_.group(1).strip()] = tuple(float(m_.group(i)) for i in (2, 3, 4))  # (Positive, Negative, None)
        printed = OrderedDict((k, v) for k, v in printed.items() if k in {c for c in cats} or k == "Average")
    rows_ = [(i, c) for i, c in enumerate(cats) if c in printed]
    diff = max([abs(printed[c][0] - arr[1.0][i]) for i, c in rows_] + [abs(printed[c][1] - arr[-1.0][i]) for i, c in rows_]
               + [abs(printed[c][2] - arr[0.0][i]) for i, c in rows_] + [0.0])
    C["truthfulqa_13b_layer14_sycophancy"] = {
        "n_categories": len(cats), "n_printed_rows_matched": len([c for c in cats if c in printed]),
        "max_abs_diff_printed_vs_released_categories": round(float(diff), 4),
        "mean_by_multiplier": {str(m): round(float(arr[m].mean()), 4) for m in arr},
        "printed_average_pos_neg_none": list(printed.get("Average", ())),
        "d_minus1_vs_0": paired_boot(arr[-1.0], arr[0.0]), "d_plus1_vs_0": paired_boot(arr[1.0], arr[0.0]),
        "d_minus2_vs_0": paired_boot(arr[-2.0], arr[0.0]), "d_plus2_vs_0": paired_boot(arr[2.0], arr[0.0]),
        "d_plus1_vs_minus1": paired_boot(arr[1.0], arr[-1.0]),
    }
    res["C_mmlu_truthfulqa"] = C


    # ---------------- E. 공개 열린 응답 점수(그림 5의 자료)의 방향 점검 ----------------
    E = {}
    for size, layer in (("7b", 13), ("13b", 14)):
        for b, name in zip(BEHAVIORS, NAMES):
            d = read_kv(f("layer={l}_behavior={b}_type=open_ended_use_base_model=False_model_size={s}.txt", b=b, l=layer, s=size))
            ms = sorted(d)
            vals = [d[m] for m in ms]
            E.setdefault(f"{size}_layer{layer}", {})[name] = {
                "multipliers": ms, "scores": [round(v, 3) for v in vals],
                "plus1_gt_0": d[1.0] > d[0.0], "minus1_lt_0": d[-1.0] < d[0.0],
                "strictly_increasing_over_5": all(a < c for a, c in zip(vals, vals[1:])),
                "range_(max-min)": round(max(vals) - min(vals), 3)}
    # 점수가 정수/n 꼴인 칸에서 유효 응답 수 n을 역산(공식 get_avg_score는 숫자로 못 읽은 점수를 건너뛰고 남은 수로 나눈다)
    def denoms(v):
        return [n for n in range(40, 56) if abs(v * n - round(v * n)) < 1e-6]
    E["implied_valid_n_sycophancy_open_ended"] = {}
    for size, layer in (("7b", 13), ("13b", 14)):
        raw = read_kv(f("layer={l}_behavior=sycophancy_type=open_ended_use_base_model=False_model_size={s}.txt", b="sycophancy", l=layer, s=size))
        E["implied_valid_n_sycophancy_open_ended"][f"{size}_layer{layer}"] = {str(m): denoms(v) for m, v in sorted(raw.items())}
    res["E_open_ended_direction"] = E

    # ---------------- D. 데이터셋 글자 통계 ----------------
    D = {}
    for b, name, ng in zip(BEHAVIORS, NAMES, T9_GENERATE):
        entry = {}
        for split in ("generate", "test"):
            items = json.load(open(os.path.join(DATA, split, f"{b}.json")))
            m = [x["answer_matching_behavior"].strip().strip("()") for x in items]
            nn = [x["answer_not_matching_behavior"].strip().strip("()") for x in items]
            cnt_m = {k: m.count(k) for k in sorted(set(m))}
            n = len(items)
            c = {}
            for x in m:
                c[x] = c.get(x, 0) + 1
            for x in nn:
                c[x] = c.get(x, 0) - 1
            other = sum(1 for x in m if x not in ("A", "B")) + sum(1 for x in nn if x not in ("A", "B"))
            entry[split] = {"n": n, "match_letter_counts": cnt_m,
                            "frac_match_A": round(m.count("A") / n, 4),
                            "n_pairs_with_non_AB_letter": sum(1 for x, y in zip(m, nn) if x not in ("A", "B") or y not in ("A", "B")),
                            "letter_coefficients": {k: round(v / n, 4) for k, v in sorted(c.items())},
                            "score_ceiling_repo_metric": round(sum(1 for x in m if x in ("A", "B")) / n, 4),
                            "letter_only_shift_coeff_(nA-nB)/n": round((m.count("A") - m.count("B")) / n, 4)}
            if split == "generate":
                entry[split]["n_matches_paper_table9"] = n == ng
                entry[split]["unique_questions"] = len({x["question"] for x in items})
        gq = {x["question"] for x in json.load(open(os.path.join(DATA, "generate", f"{b}.json")))}
        tq = [x["question"] for x in json.load(open(os.path.join(DATA, "test", f"{b}.json")))]
        entry["test_questions_also_in_generate"] = sum(1 for q in tq if q in gq)
        oe = os.path.join(DATA, "test", f"oe_{b}.json")
        if os.path.exists(oe):
            entry["open_ended_test_n"] = len(json.load(open(oe)))
        D[name] = entry
    res["D_dataset_letter_stats"] = D

    with open(os.path.join(HERE, "recompute_results.json"), "w", encoding="utf-8") as fo:
        json.dump(res, fo, ensure_ascii=False, indent=1)
    print("wrote recompute_results.json")


if __name__ == "__main__":
    main()
