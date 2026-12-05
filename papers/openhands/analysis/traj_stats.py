"""OpenHands CodeAct v1.8 + claude-3.5-sonnet의 SWE-bench Lite 공개 궤적 300개에서 하네스 영향(종료 방식, 반복 상한, 비용)을 다시 센다.

입력: ../data/oh18/trajs/*.traj (SWE-bench/experiments 제출의 S3 궤적, 71 MB)
      ../data/oh18/logs/*/report.json (문항별 채점 결과, 267개: 패치가 있는 문항만)
      ../data/lite/*/results.json (제출별 해결 목록)
출력: traj_results.json
실행: python3 -I traj_stats.py   (표준 라이브러리 + scipy, 수 초, 메모리 수백 MB 미만)

모델 호출이나 에이전트 실행은 없다. 저장된 궤적과 채점 결과를 읽기만 한다.
"""
import ast
import json
import re
from collections import Counter
from pathlib import Path

from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
D = HERE.parent / "data"
TRAJ = D / "oh18" / "trajs"
LOGS = D / "oh18" / "logs"
SUB = D / "lite" / "20240725_opendevin_codeact_v1.8_claude35sonnet" / "results.json"


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / den
    return (c - h, c + h)


def fisher(a, b, c, d):
    return float(fisher_exact([[a, b], [c, d]])[1])


sub = json.loads(SUB.read_text())
resolved_list = set(sub["resolved"])
rows = []
for f in sorted(TRAJ.glob("*.traj")):
    d = json.loads(f.read_text())
    iid = d["instance_id"]
    t = d["traj"]
    ms = d["info"]["model_stats"]
    if isinstance(ms, str):
        ms = ast.literal_eval(ms)
    patch = d["info"].get("submission") or ""
    last_action = t[-1][0]
    ended_finish = last_action.get("action") == "finish"
    # 에이전트가 낸 행동 수(사용자 첫 메시지 제외)
    n_actions = sum(1 for p in t if p[0].get("source") == "agent")
    kinds = Counter(p[0].get("action") for p in t if p[0].get("source") == "agent")
    # 패치 구성
    files = re.findall(r"^diff --git a/(\S+) b/", patch, flags=re.M)
    new_files = re.findall(r"^diff --git a/(\S+) b/\S+\r?\nnew file mode", patch, flags=re.M)
    is_test = lambda p: bool(re.search(r"(^|/)(tests?|testing)(/|_)|test_[^/]*\.py$|_test\.py$|conftest", p))
    rep = LOGS / iid / "report.json"
    resolved_report = None
    if rep.exists():
        resolved_report = bool(json.loads(rep.read_text())[iid]["resolved"])
    final_msg = ""
    if ended_finish:
        final_msg = (last_action.get("args", {}).get("thought") or last_action.get("message") or "")
    rows.append(
        dict(
            id=iid,
            repo=iid.split("__")[0] + "/" + iid.split("__")[1].rsplit("-", 1)[0],
            llm_calls=len(ms["costs"]),
            cost=ms["accumulated_cost"],
            n_actions=n_actions,
            kinds=dict(kinds),
            ended_finish=ended_finish,
            has_patch=bool(patch.strip()),
            resolved=iid in resolved_list,
            resolved_report=resolved_report,
            n_files=len(files),
            files=files,
            n_test_files=sum(is_test(x) for x in files),
            n_new_files=len(new_files),
            touches_changelog=any(re.search(r"(CHANGES|CHANGELOG|HISTORY|docs?/)", x) for x in files),
            final_msg=final_msg[:1500],
        )
    )

N = len(rows)
res = {"n": N}
res["resolved_submission_list"] = sum(r["resolved"] for r in rows)
res["resolved_reports"] = sum(1 for r in rows if r["resolved_report"])
res["reports_present"] = sum(1 for r in rows if r["resolved_report"] is not None)
res["resolved_set_equal_reports"] = {r["id"] for r in rows if r["resolved"]} == {r["id"] for r in rows if r["resolved_report"]}
res["paper_table4"] = {"resolved": 78, "pct": 26.0, "submission_resolved": res["resolved_submission_list"], "submission_pct": round(100 * res["resolved_submission_list"] / N, 2)}

# 반복 상한
calls = [r["llm_calls"] for r in rows]
res["llm_calls"] = {"max": max(calls), "n_at_max": sum(c == max(calls) for c in calls), "n_ge_29": sum(c >= 29 for c in calls), "median": sorted(calls)[N // 2], "mean": sum(calls) / N}
res["ended_finish"] = sum(r["ended_finish"] for r in rows)
cap = [r for r in rows if not r["ended_finish"]]
fin = [r for r in rows if r["ended_finish"]]
res["no_finish"] = len(cap)
res["no_finish_llm_calls_counter"] = Counter(r["llm_calls"] for r in cap).most_common(6)
CAPN = max(calls)
cap_hit = [r for r in cap if r["llm_calls"] >= CAPN]
abnormal = [r for r in cap if r["llm_calls"] < CAPN]
res["no_finish_but_below_cap"] = {"n": len(abnormal), "calls_median": sorted(r["llm_calls"] for r in abnormal)[len(abnormal) // 2], "ids": [(r["id"], r["llm_calls"]) for r in abnormal]}
res["finish_on_last_allowed_call"] = sum(r["llm_calls"] >= CAPN for r in fin)


def block(sel):
    k = sum(r["resolved"] for r in sel)
    n = len(sel)
    return {"n": n, "resolved": k, "rate": k / n if n else None, "wilson95": wilson(k, n)}


res["by_termination"] = {"finished": block(fin), "no_finish_cap": block(cap), "cap_hit_30_calls_no_finish": block(cap_hit), "abnormal_stop_below_cap": block(abnormal)}
a, b = res["by_termination"]["finished"], res["by_termination"]["no_finish_cap"]
res["by_termination"]["fisher_p"] = fisher(a["resolved"], a["n"] - a["resolved"], b["resolved"], b["n"] - b["resolved"])

# 호출 수 구간별 해결률
bins = [(1, 10), (11, 20), (21, 29), (30, 30)]
res["by_calls_bin"] = {f"{lo}-{hi}": block([r for r in rows if lo <= r["llm_calls"] <= hi]) for lo, hi in bins}

# 패치 유무
res["no_patch"] = {"n": sum(not r["has_patch"] for r in rows), "of_which_no_finish": sum((not r["has_patch"]) and (not r["ended_finish"]) for r in rows)}
res["has_patch"] = block([r for r in rows if r["has_patch"]])

# 비용
costs = [r["cost"] for r in rows]
tot = sum(costs)
res["cost"] = {
    "mean": tot / N,
    "total": tot,
    "mean_resolved": sum(r["cost"] for r in rows if r["resolved"]) / max(1, sum(r["resolved"] for r in rows)),
    "mean_unresolved": sum(r["cost"] for r in rows if not r["resolved"]) / max(1, sum(not r["resolved"] for r in rows)),
    "mean_no_finish": sum(r["cost"] for r in cap) / max(1, len(cap)),
    "mean_finish": sum(r["cost"] for r in fin) / max(1, len(fin)),
    "max": max(costs),
    "n_over_3": sum(c > 3 for c in costs),
    "n_over_4": sum(c > 4 for c in costs),
    "paper_avg": 1.10,
    "cost_per_resolved": tot / max(1, sum(r["resolved"] for r in rows)),
    "paper_footnote4_lite_gpt4o_usd": 600,
}
res["cost"]["spent_on_unresolved_share"] = sum(r["cost"] for r in rows if not r["resolved"]) / tot

# 패치 구성: 테스트 파일, 새 파일, 변경 기록
res["patch_composition"] = {
    "any_test_file": block([r for r in rows if r["n_test_files"] > 0]),
    "no_test_file_with_patch": block([r for r in rows if r["has_patch"] and r["n_test_files"] == 0]),
    "any_new_file": block([r for r in rows if r["n_new_files"] > 0]),
    "touches_changelog_or_docs": block([r for r in rows if r["touches_changelog"]]),
    "n_new_file_patches": sum(r["n_new_files"] > 0 for r in rows),
    "n_test_file_patches": sum(r["n_test_files"] > 0 for r in rows),
}

# 저장소별
by_repo = {}
for repo in sorted({r["repo"] for r in rows}):
    by_repo[repo] = block([r for r in rows if r["repo"] == repo])
res["by_repo"] = by_repo

# 자기 보고: 종료 메시지의 성공 단언(규칙 기반, 정밀도 낮음 -> 표본 읽기로 보완)
SUCCESS = re.compile(r"(successfully|should (now )?(resolve|fix|work|correct)|has been (fixed|resolved|addressed)|(fixed|resolved|addressed) the issue|all (tests|checks) pass|issue (is|has been) (fixed|resolved))", re.I)
HEDGE = re.compile(r"(unable|could not|couldn't|not (be )?able|unfortunately|still (fail|not)|did not (work|resolve)|cannot|remaining (issue|problem)|further (work|investigation))", re.I)
claims = []
for r in fin:
    m = r["final_msg"]
    r["claim_success"] = bool(SUCCESS.search(m)) and not HEDGE.search(m)
    r["claim_hedge"] = bool(HEDGE.search(m))
res["self_report"] = {
    "n_finish": len(fin),
    "claim_success": block([r for r in fin if r["claim_success"]]),
    "claim_hedge": block([r for r in fin if r["claim_hedge"]]),
    "claim_neither": block([r for r in fin if not r["claim_success"] and not r["claim_hedge"]]),
    "success_claim_unresolved": sum(r["claim_success"] and not r["resolved"] for r in fin),
    "note": "정규식 규칙이라 정밀도가 낮다. 표본을 사람이 읽은 결과는 03 문서에 적는다.",
}
# 단언했지만 틀린 표본 10개 (id만; 읽기는 문서에서)
import random
rng = random.Random(20261205)
wrong = sorted(r["id"] for r in fin if r["claim_success"] and not r["resolved"])
res["self_report"]["sample_wrong_ids"] = sorted(rng.sample(wrong, min(10, len(wrong))))
res["self_report"]["sample_wrong_msgs"] = {r["id"]: r["final_msg"][:600] for r in fin if r["id"] in res["self_report"]["sample_wrong_ids"]}

# 상한 도달 문항의 패치 해결 (패치가 있고 상한에 걸린 것)
res["cap_with_patch"] = block([r for r in cap if r["has_patch"]])
res["cap_without_patch"] = {"n": sum(not r["has_patch"] for r in cap)}

# 사용된 행동 종류
kc = Counter()
for r in rows:
    kc.update(r["kinds"])
res["action_kinds"] = dict(kc)

out = HERE / "traj_results.json"
for r in rows:
    r.pop("final_msg", None)
res["rows"] = rows
out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=list))
print("ok", N, res["resolved_submission_list"], res["resolved_reports"], res["no_finish"], res["cost"]["mean"])
