"""PAIChecker 사람 라벨(Verified 500) 과 swebench_solved_issues(arXiv:2503.15223) 의 PatchDiff 결과를 문항 단위로 겹쳐 본다.

입력: data/swe-bench-analysis.csv (공식 저장소 labelled_data/), PatchDiff 결과 압축 해제 폴더
      (Zenodo 10.5281/zenodo.17074796 의 PatchDiff_0908.7z 를 푼 곳, 인자로 경로를 주며 기본값은 data/unz/PatchDiff)
출력: analysis/overlap_results.json
실행: python3 -I analysis/overlap_prior.py [PatchDiff 폴더]   (논문 폴더에서)
"""
import csv, json, os, sys
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "unz", "PatchDiff")
R = os.path.join(P, "results")
csv.field_size_limit(10**9)
rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "data", "swe-bench-analysis.csv"), encoding="utf-8-sig")) if r["instance_id"]]
mis = {r["instance_id"] for r in rows if r["label"].strip() != "No Misalignment"}
lab = {r["instance_id"]: r["label"] for r in rows}
TOOLS = {"CodeStory": "20241221_codestory_midwit_claude-3-5-sonnet_swe-search",
         "LearnByInteract": "20250110_learn_by_interact_claude3.5",
         "OpenHands": "20241029_OpenHands-CodeAct-2.1-sonnet-20241022_verified"}


def load(p):
    return json.load(open(p))


def wilson(k, n):
    if n == 0:
        return None
    ci = stats.binomtest(k, n).proportion_ci(method="wilson")
    return [round(100 * ci.low, 1), round(100 * ci.high, 1)]

out = {"tools": {}}
pool = dict(res=[], rq1=[], susp=[])
any_rq1, any_susp, any_res = set(), set(), set()
for t, folder in TOOLS.items():
    resolved = set(load(os.path.join(P, "data", "tool_results", folder, "results.json"))["resolved"])
    r1 = load(os.path.join(R, f"RQ1_{t}_runall.json"))
    rq1 = {i for i, v in r1.items() if v["difference"] == "functionality"}
    d2 = load(os.path.join(R, f"RQ2_{t}_difftests.json"))
    susp = {i for i, l in d2.items() if any(e["differential_tests"] for e in l)}
    nonf = resolved - rq1
    def cell(S, name):
        k = len(S & mis); n = len(S)
        return dict(n=n, mis=k, pct=round(100 * k / n, 1) if n else None, ci95=wilson(k, n))
    a = len(rq1 & mis); b = len(rq1 - mis); c = len((resolved - rq1) & mis); d = len((resolved - rq1) - mis)
    orr, p = stats.fisher_exact([[a, b], [c, d]])
    a2 = len(susp & mis); b2 = len(susp - mis); c2 = len((resolved - susp) & mis); d2_ = len((resolved - susp) - mis)
    orr2, p2 = stats.fisher_exact([[a2, b2], [c2, d2_]])
    out["tools"][t] = dict(resolved=len(resolved), rq1_fail=cell(rq1, "rq1"), resolved_not_rq1_fail=cell(resolved - rq1, "x"),
                           fisher_rq1=dict(or_=float(orr), p=float(p)),
                           susp=cell(susp, "s"), resolved_not_susp=cell(resolved - susp, "x"), fisher_susp=dict(or_=float(orr2), p=float(p2)),
                           resolved_misaligned=len(resolved & mis), resolved_misaligned_pct=round(100 * len(resolved & mis) / len(resolved), 1),
                           all500_misaligned_pct=round(100 * len(mis) / 500, 1))
    any_rq1 |= rq1; any_susp |= susp; any_res |= resolved
    pool["res"].append(resolved); pool["rq1"].append(rq1); pool["susp"].append(susp)
# 패치 수준 합산 (877 해결 패치)
tot = sum(len(r) for r in pool["res"])
rq1_k = sum(len(r & mis) for r in pool["rq1"]); rq1_n = sum(len(r) for r in pool["rq1"])
rest_k = sum(len((res - r) & mis) for res, r in zip(pool["res"], pool["rq1"])); rest_n = sum(len(res - r) for res, r in zip(pool["res"], pool["rq1"]))
s_k = sum(len(r & mis) for r in pool["susp"]); s_n = sum(len(r) for r in pool["susp"])
srest_k = sum(len((res - r) & mis) for res, r in zip(pool["res"], pool["susp"])); srest_n = sum(len(res - r) for res, r in zip(pool["res"], pool["susp"]))
out["pooled_patches"] = dict(resolved_patches=tot,
    rq1=dict(n=rq1_n, mis=rq1_k, pct=round(100 * rq1_k / rq1_n, 1), ci95=wilson(rq1_k, rq1_n)),
    resolved_rest=dict(n=rest_n, mis=rest_k, pct=round(100 * rest_k / rest_n, 1), ci95=wilson(rest_k, rest_n)),
    susp=dict(n=s_n, mis=s_k, pct=round(100 * s_k / s_n, 1), ci95=wilson(s_k, s_n)),
    susp_rest=dict(n=srest_n, mis=srest_k, pct=round(100 * srest_k / srest_n, 1), ci95=wilson(srest_k, srest_n)),
    note="같은 문항이 세 도구에서 반복되므로 패치 수준 합산은 독립 표본이 아님 (아래 문항 수준 값을 우선)")
# 문항 수준: 어느 도구든 플래그된 문항
n_rq1, n_s = len(any_rq1), len(any_susp)
a = len(any_rq1 & mis); b = len(any_rq1 - mis); c = len(mis - any_rq1); d = 500 - a - b - c
orr, p = stats.fisher_exact([[a, b], [c, d]])
a2 = len(any_susp & mis); b2 = len(any_susp - mis); c2 = len(mis - any_susp); d2_ = 500 - a2 - b2 - c2
orr2, p2 = stats.fisher_exact([[a2, b2], [c2, d2_]])
out["instance_level"] = dict(any_rq1_fail=n_rq1, any_rq1_and_mis=a, pct_mis_given_rq1=round(100 * a / n_rq1, 1), ci95=wilson(a, n_rq1),
                             pct_mis_not_rq1=round(100 * c / (500 - n_rq1), 1), fisher_p_rq1=float(p), or_rq1=float(orr),
                             any_susp=n_s, any_susp_and_mis=a2, pct_mis_given_susp=round(100 * a2 / n_s, 1), ci95_susp=wilson(a2, n_s),
                             pct_mis_not_susp=round(100 * c2 / (500 - n_s), 1), fisher_p_susp=float(p2), or_susp=float(orr2),
                             n_resolved_by_any=len(any_res), mis_in_resolved_by_any=len(any_res & mis))
# 겹친 문항 목록
out["overlap_rq1_and_mis"] = sorted((i, lab[i]) for i in any_rq1 & mis)
json.dump(out, open(os.path.join(HERE, "overlap_results.json"), "w"), ensure_ascii=False, indent=1, default=str)
print("ok")
