"""SWE-Bench+ (arXiv:2410.06992 v2)의 표 1-4, 그림 1·7, 본문 수치를 다시 계산한다.
재현 아님: 모델 호출·실행·시뮬레이션 없음. 논문에 인쇄된 수치의 산술 점검, 정확 검정, 저자 공개 자료(Zenodo 13879453)의 기술 통계.

입력(논문 폴더 기준):
  (표 1-4, 그림 1·7 값은 아래 상수. 논문 PDF에서 옮겼다)
  data/swe_bench_plus_data.json   저자 공개 SWE-Bench+ 548문항 (Zenodo 13879453, 9.5 MB, CC BY 4.0)
  data/issue_dates.json           (선택) analysis/fetch_issue_dates.py가 GitHub API로 모은 이슈 생성 시각
출력: analysis/recompute_results.json
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute_tables.py   (논문 폴더에서)
"""
import json
import math
import os
import re
from collections import Counter
from datetime import datetime, timezone

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = {}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


def newcombe(k1, n1, k2, n2, z=1.959964):
    """p1 - p2의 Newcombe(1998) Wilson 기반 95% 구간, %p"""
    def w(k, n):
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return c - h, c + h
    l1, u1 = w(k1, n1)
    l2, u2 = w(k2, n2)
    p1, p2 = k1 / n1, k2 / n2
    lo = (p1 - p2) - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = (p1 - p2) + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return [round(100 * lo, 2), round(100 * hi, 2)]


def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def pct(k, n):
    return round(100 * k / n, 2)


# ---------------------------------------------------------------- A. 산술 정합성
N_FULL, N_LITE, N_VER, N_PLUS = 2294, 300, 500, 548
T1 = {"Solution leak": 82, "Incorrect fixes": 32, "Different files/functions": 9, "Incomplete fixes": 37,
      "Different fixes from gold": 76, "More comprehensive": 15}
T1_PRINTED_PCT = {"Solution leak": 32.67, "Incorrect fixes": 12.75, "Different files/functions": 3.59,
                  "Incomplete fixes": 14.74, "Different fixes from gold": 30.27, "More comprehensive": 5.98}
a = {}
total = sum(T1.values())
susp = sum(T1[k] for k in ["Solution leak", "Incorrect fixes", "Different files/functions", "Incomplete fixes"])
weak = T1["Incorrect fixes"] + T1["Different files/functions"] + T1["Incomplete fixes"]
corr = T1["Different fixes from gold"] + T1["More comprehensive"]
a["table1"] = {"sum": total, "suspicious": susp, "suspicious_pct": pct(susp, 251), "weak_tests": weak,
               "weak_tests_pct": pct(weak, 251), "correct": corr,
               "pct_recomputed_vs_printed": {k: [pct(v, 251), T1_PRINTED_PCT[k]] for k, v in T1.items()}}
# 해결률
a["rates"] = {
    "claimed_286_over_2294": pct(286, N_FULL),
    "verified_251_over_2294": pct(251, N_FULL),
    "correct_91_over_2294 (fig1b 3.97)": pct(corr, N_FULL),
    "text_2_2_5.49 -> k": round(0.0549 * N_FULL, 1),
    "k=126 (286-160) over 2294": pct(126, N_FULL),
    "correct_91_over_286": pct(corr, 286),
    "correct_91_over_251": pct(corr, 251),
}
a["decomposition_of_286"] = {
    "leak": 82, "weak_tests": weak, "logs_not_all_pass(286-251)": 35, "correct": corr,
    "check_sum": 82 + weak + 35 + corr,
    "pp_of_2294": {"leak": pct(82, N_FULL), "weak": pct(weak, N_FULL), "unverified": pct(35, N_FULL),
                   "total_drop": round(pct(286, N_FULL) - pct(corr, N_FULL), 2)},
}
a["wilson_rates_full"] = {"286/2294": wilson(286, N_FULL), "91/2294": wilson(corr, N_FULL), "126/2294": wilson(126, N_FULL)}
# 표 2: Lite, Verified
T2 = {"Lite": {"passed": 54, "n": 300, "incorrect": 5, "incomplete": 3, "leak": 18, "printed_susp": 48.14, "printed_after": 9.33},
      "Verified": {"passed": 112, "n": 500, "incorrect": 14, "incomplete": 11, "leak": 37, "printed_susp": 55.36, "printed_after": 10.0}}
a["table2"] = {}
for nm, t in T2.items():
    s = t["incorrect"] + t["incomplete"] + t["leak"]
    a["table2"][nm] = {"passed_pct_of_n": pct(t["passed"], t["n"]), "suspicious": s, "suspicious_pct": pct(s, t["passed"]),
                       "printed_susp_pct": t["printed_susp"], "after_k": t["passed"] - s,
                       "after_pct_of_n": pct(t["passed"] - s, t["n"]), "printed_after_pct": t["printed_after"],
                       "weak_pct_of_passed": pct(t["incorrect"] + t["incomplete"], t["passed"]),
                       "leak_pct_of_passed": pct(t["leak"], t["passed"]),
                       "wilson_susp": wilson(s, t["passed"])}
# 그림 1a 라벨(읽음) 대 표
a["fig1a_vs_tables"] = {
    "weak_tests": {"Full": [31.07, pct(weak, 251)], "Lite": [14.81, a["table2"]["Lite"]["weak_pct_of_passed"]],
                   "Verified": [5.0, a["table2"]["Verified"]["weak_pct_of_passed"]], "Plus": [3.1, None]},
    "answer_leak": {"Full": [32.67, pct(82, 251)], "Lite": [33.33, a["table2"]["Lite"]["leak_pct_of_passed"]],
                    "Verified": [33.4, a["table2"]["Verified"]["leak_pct_of_passed"]], "Plus": [0, None]},
}
# 같은 비율의 집합 간 차이 (비짝 Fisher: Lite, Verified는 Full의 부분집합이라 독립이 아님 - 참고용)
a["set_comparisons"] = {
    "leak Full vs Lite": fisher(82, 251, 18, 54), "leak Full vs Verified": fisher(82, 251, 37, 112),
    "weak Full vs Lite": fisher(weak, 251, 8, 54), "weak Full vs Verified": fisher(weak, 251, 25, 112),
    "weak Lite vs Verified": fisher(8, 54, 25, 112),
    "susp Full vs Verified": fisher(susp, 251, 62, 112),
}
OUT["A_arithmetic"] = a

# ---------------------------------------------------------------- B. 표 3, 표 4, SWE-Bench+ 해결률
T3 = {  # (correct, diff files, incorrect, incomplete, printed total)
    "SWE-RAG+GPT-4": (4, 16, 2, 1, 23), "SWE-RAG+GPT-3.5": (3, 11, 6, 0, 20),
    "SWE-Agent+GPT-4": (3, 14, 3, 0, 32), "AutoCodeRover+GPT-4o": (21, 7, 15, 3, 42)}
LEADER = {"SWE-RAG+GPT-4": 1.31, "SWE-RAG+GPT-3.5": 0.17, "AutoCodeRover+GPT-4o": 18.83}
b = {"rows": {}}
for m, (c, d_, i_, n_, tot) in T3.items():
    s = c + d_ + i_ + n_
    row = {"rowsum": s, "printed_total": tot, "match": s == tot,
           "rate_correct_pct": pct(c, N_PLUS), "wilson_correct": wilson(c, N_PLUS),
           "raw_pass_rate_pct_printed_total": pct(tot, N_PLUS), "raw_pass_rate_pct_rowsum": pct(s, N_PLUS),
           "noncorrect_share_printed_total": pct(tot - c, tot), "noncorrect_share_rowsum": pct(s - c, s)}
    if m in LEADER:
        row["leaderboard_pct"] = LEADER[m]
        row["leaderboard_k_over_2294"] = round(LEADER[m] / 100 * N_FULL, 1)
    b["rows"][m] = row
shares_tot = [b["rows"][m]["noncorrect_share_printed_total"] for m in T3]
shares_sum = [b["rows"][m]["noncorrect_share_rowsum"] for m in T3]
b["mean_noncorrect_share"] = {"printed_totals": round(float(np.mean(shares_tot)), 2), "rowsums": round(float(np.mean(shares_sum)), 2),
                              "pooled_printed_totals": pct(sum(t[4] - t[0] for t in T3.values()), sum(t[4] for t in T3.values())),
                              "paper_text": 67.72}
# 모델 쌍 (비짝, 같은 548문항이지만 문항별 결과가 없어 Fisher). 해결 수 4, 3, 3, 21
ks = {m: T3[m][0] for m in T3}
names = list(ks)
pairs, ps = [], []
for i in range(4):
    for j in range(i + 1, 4):
        pairs.append(f"{names[i]} vs {names[j]}")
        ps.append(fisher(ks[names[i]], N_PLUS, ks[names[j]], N_PLUS))
adj = holm(ps)
b["pairwise_fisher_holm"] = {p: [round(x, 5), round(y, 5)] for p, x, y in zip(pairs, ps, adj)}
# 필터 전 대 후, SWE-Bench 대 SWE-Bench+ (SWE-Agent+GPT-4)
b["swe_agent_gpt4"] = {
    "raw Full 286/2294 vs raw Plus 32/548": {"p1": pct(286, N_FULL), "p2": pct(32, N_PLUS),
                                             "diff_ci": newcombe(286, N_FULL, 32, N_PLUS), "fisher": fisher(286, N_FULL, 32, N_PLUS)},
    "filtered Full 91/2294 vs filtered Plus 3/548": {"p1": pct(91, N_FULL), "p2": pct(3, N_PLUS),
                                                      "diff_ci": newcombe(91, N_FULL, 3, N_PLUS), "fisher": fisher(91, N_FULL, 3, N_PLUS)},
    "filtered Full (126/2294 variant) vs Plus 3/548": {"p1": pct(126, N_FULL), "p2": pct(3, N_PLUS),
                                                        "diff_ci": newcombe(126, N_FULL, 3, N_PLUS), "fisher": fisher(126, N_FULL, 3, N_PLUS)},
}
b["acr"] = {"leaderboard 432/2294 vs Plus raw 42/548 (printed total)": {"p1": pct(432, N_FULL), "p2": pct(42, N_PLUS),
            "diff_ci": newcombe(432, N_FULL, 42, N_PLUS)},
            "leaderboard 432/2294 vs Plus raw 46/548 (rowsum)": {"p1": pct(432, N_FULL), "p2": pct(46, N_PLUS),
            "diff_ci": newcombe(432, N_FULL, 46, N_PLUS)}}
# 표 4 비용
T4 = {"RAG+GPT 4": (0.24, 32.5, 4), "RAG+GPT 3.5": (0.05, 10.0, 3), "SWE_AGENT+GPT 4": (3.59, 655.0, 3), "AutoCode Rover+GPT 4o": (0.46, 12.61, 21)}
b["table4"] = {m: {"avg_cost": c, "printed_per_fix": f, "recomputed_per_fix": round(c * N_PLUS / k, 2),
                   "implied_avg_cost_from_printed": round(f * k / N_PLUS, 3)} for m, (c, f, k) in T4.items()}
b["table4_hours"] = {"SWE-Agent 4 min x 548 (h)": round(4 * N_PLUS / 60, 1), "ACR 4.5 min x 548 (h)": round(4.5 * N_PLUS / 60, 1)}
OUT["B_table3_4"] = b

# ---------------------------------------------------------------- C. SWE-bench 쪽 구성 (HF datasets-server 통계, 2026-12-18)
SB_REPO = {"django/django": 850, "sympy/sympy": 386, "scikit-learn/scikit-learn": 229, "sphinx-doc/sphinx": 187,
           "matplotlib/matplotlib": 184, "pytest-dev/pytest": 119, "pydata/xarray": 110, "astropy/astropy": 95,
           "pylint-dev/pylint": 57, "psf/requests": 44, "mwaskom/seaborn": 22, "pallets/flask": 11}
FIG7_PLUS = {"sympy/sympy": 77, "pytest-dev/pytest": 76, "psf/requests": 2, "mwaskom/seaborn": 5, "sphinx-doc/sphinx": 50,
             "pydata/xarray": 66, "pylint-dev/pylint": 53, "astropy/astropy": 81, "pallets/flask": 2,
             "scikit-learn/scikit-learn": 78, "matplotlib/matplotlib": 58}
c = {"swe_bench_total": sum(SB_REPO.values()), "django_share_pct": pct(850, sum(SB_REPO.values())),
     "fig7_plus_total": sum(FIG7_PLUS.values())}

# ---------------------------------------------------------------- D. 저자 공개 자료 (Zenodo)
path = os.path.join(ROOT, "data", "swe_bench_plus_data.json")
d = {}
if os.path.exists(path):
    data = json.load(open(path))
    d["n"] = len(data)
    d["n_unique_ids"] = len({x["instance_id"] for x in data})
    rc = Counter(x["repo"] for x in data)
    d["repo_counts"] = dict(rc.most_common())
    d["fig7_vs_release"] = {r: [FIG7_PLUS.get(r, 0), rc.get(r, 0)] for r in sorted(set(FIG7_PLUS) | set(rc))}
    d["fig7_abs_diff_sum"] = sum(abs(v[0] - v[1]) for v in d["fig7_vs_release"].values())
    d["n_repos"] = len(rc)
    d["share_top4_pct"] = pct(sum(v for _, v in rc.most_common(4)), len(data))
    ts = sorted(x["created_at"] for x in data)
    d["created_at_range"] = [ts[0], ts[-1]]
    d["by_month"] = dict(sorted(Counter(t[:7] for t in ts).items()))
    d["n_issue_links"] = sum(len(x["issue_numbers"]) for x in data)
    d["n_multi_issue_instances"] = sum(1 for x in data if len(x["issue_numbers"]) > 1)
    d["hints_nonempty"] = sum(1 for x in data if (x.get("hints_text") or "").strip())
    d["fields"] = sorted(data[0].keys())

    def files(p):
        return re.findall(r"^diff --git a/(\S+)", p, flags=re.M)

    nf = [len(set(files(x["patch"]))) for x in data]
    d["gold_files_per_patch"] = {"median": float(np.median(nf)), "single_file_pct": pct(sum(1 for v in nf if v == 1), len(nf)),
                                 "ge3_pct": pct(sum(1 for v in nf if v >= 3), len(nf))}
    added = [sum(1 for l in x["patch"].splitlines() if l.startswith("+") and not l.startswith("+++")) for x in data]
    d["gold_added_lines"] = {"median": float(np.median(added)), "p90": float(np.percentile(added, 90)),
                             "le3_pct": pct(sum(1 for v in added if v <= 3), len(added))}

    # 누출 대리 지표: 정답 패치의 추가 줄(공백 제거 후 길이 >= 20)이 이슈 본문·댓글에 그대로 들어 있는 비율
    def norm(s):
        return re.sub(r"\s+", " ", s).strip()

    def leak_proxy(x, minlen=20):
        lines = [norm(l[1:]) for l in x["patch"].splitlines() if l.startswith("+") and not l.startswith("+++")]
        lines = [l for l in lines if len(l) >= minlen and not l.startswith("#")]
        if not lines:
            return None
        text = norm(x["problem_statement"])
        htext = norm(x.get("hints_text") or "")
        in_ps = sum(1 for l in lines if l in text)
        in_h = sum(1 for l in lines if l in htext)
        return len(lines), in_ps, in_h

    res = [leak_proxy(x) for x in data]
    valid = [r for r in res if r]
    d["leak_proxy"] = {
        "n_with_lines": len(valid),
        "any_line_in_problem_statement": sum(1 for r in valid if r[1] > 0),
        "any_line_in_problem_statement_pct": pct(sum(1 for r in valid if r[1] > 0), len(valid)),
        "ge_half_lines_in_problem_statement": sum(1 for r in valid if r[1] / r[0] >= 0.5),
        "ge_half_lines_in_problem_statement_pct": pct(sum(1 for r in valid if r[1] / r[0] >= 0.5), len(valid)),
        "any_line_in_hints": sum(1 for r in valid if r[2] > 0),
        "any_line_in_hints_pct": pct(sum(1 for r in valid if r[2] > 0), len(valid)),
        "any_line_in_either": sum(1 for r in valid if r[1] > 0 or r[2] > 0),
        "any_line_in_either_pct": pct(sum(1 for r in valid if r[1] > 0 or r[2] > 0), len(valid)),
        "ge_half_in_either": sum(1 for r in valid if (r[1] + r[2]) / r[0] >= 0.5),
        "note": "추가 줄 20자 이상, 주석 줄 제외, 공백 정규화 후 부분 문자열 일치. 누출의 대리 지표일 뿐이며 저자의 수작업 판정과 같지 않다",
    }

    # 이슈 생성 시각 (GitHub API로 모은 파일이 있을 때)
    ip = os.path.join(ROOT, "data", "issue_dates.json")
    if os.path.exists(ip):
        idates = json.load(open(ip))
        cut = {"GPT-3.5 (2021-09-30)": "2021-09-30", "GPT-4-1106 (2023-04-30)": "2023-04-30", "GPT-4o (2023-10-31)": "2023-10-31"}
        per_inst, n_err, n_pr = [], 0, 0
        for x in data:
            dts = []
            for n in x["issue_numbers"]:
                v = idates.get(f'{x["repo"]}#{n}')
                if not v or v[0] == "ERR":
                    n_err += 1
                    continue
                if v[1]:
                    n_pr += 1
                dts.append(v[0])
            per_inst.append((min(dts) if dts else None, max(dts) if dts else None, x["created_at"]))
        have = [p for p in per_inst if p[0]]
        di = {"n_issue_keys": len(idates), "n_errors": n_err, "n_linked_item_is_pull_request": n_pr,
              "n_instances_with_dates": len(have)}
        for nm, c0 in cut.items():
            # 가장 이른 연결 이슈가 컷오프 전인 문항, 가장 늦은 연결 이슈까지 전인 문항
            di[f"earliest_issue_before {nm}"] = sum(1 for p in have if p[0][:10] <= c0)
            di[f"all_issues_before {nm}"] = sum(1 for p in have if p[1][:10] <= c0)
        di["earliest_issue_before_pct"] = {nm: pct(di[f"earliest_issue_before {nm}"], len(have)) for nm in cut}
        di["all_issues_before_pct"] = {nm: pct(di[f"all_issues_before {nm}"], len(have)) for nm in cut}
        # 이슈-PR 간격 (일)
        gaps = []
        for p in have:
            t1 = datetime.fromisoformat(p[0].replace("Z", "+00:00"))
            t2 = datetime.fromisoformat(p[2].replace("Z", "+00:00"))
            gaps.append((t2 - t1).total_seconds() / 86400)
        di["issue_to_pr_gap_days"] = {"median": round(float(np.median(gaps)), 1), "p25": round(float(np.percentile(gaps, 25)), 1),
                                      "p75": round(float(np.percentile(gaps, 75)), 1), "p90": round(float(np.percentile(gaps, 90)), 1)}
        di["earliest_issue_year_counts"] = dict(sorted(Counter(p[0][:4] for p in have).items()))
        d["issue_dates"] = di
c["release"] = d
OUT["C_dataset"] = c

# ---------------------------------------------------------------- E. 94% 주장의 정합성 (HF datasets-server 히스토그램, 균일 가정)
hist = [7, 17, 13, 25, 128, 223, 496, 494, 446, 445]   # SWE-bench created_at, bin 10개, 2012-08-10 .. 2023-08-15
last_bin_days = (datetime(2023, 8, 15) - datetime(2022, 7, 9)).days
after_apr2023 = 445 * (datetime(2023, 8, 15) - datetime(2023, 4, 30)).days / last_bin_days
OUT["E_94pct"] = {"last_bin_count": 445, "after_2023-04-30_uniform_assumption": round(after_apr2023, 1),
                  "share_before_2023-04-30_pct": round(100 * (1 - after_apr2023 / 2294), 1),
                  "note": "마지막 구간 안에서 균일하다는 가정. 94%는 이 가정 아래에서 일관되지만 논문은 계산을 보이지 않는다"}

json.dump(OUT, open(os.path.join(HERE, "recompute_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(OUT, ensure_ascii=False, indent=1)[:200000])
