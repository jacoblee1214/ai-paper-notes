"""VAL 역프롬프트(2305.15771 표 4, 이 논문 Sec 4가 인용)를 저자 공개 결과 파일로 다시 센다.

입력(gitignore): ../data/backprompt/{bw,log,my}_gpt4_bp.json = PlanBench 저장소 llm_planning_analysis/results/<영역>/gpt-4_chat/
  task_1_plan_generation_backprompting.json (영역별 50문항, 문항마다 correct, steps)
  ../data/planbench/<영역>__gpt-4_chat__task_1_plan_generation.json = 같은 모델의 원샷 결과(문항별 llm_correct 또는 correct)
출력: backprompt_files_results.json. 표준 라이브러리만 쓴다. 실행: cd analysis && python3 -I recompute_backprompt_files.py
"""
import json
from math import sqrt
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "data"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def ok(i):
    return str(i.get("llm_correct", i.get("correct"))).lower() == "true"


JOBS = {
    "Blocksworld": ("backprompt/bw_gpt4_bp.json", "planbench/blocksworld__gpt-4_chat__task_1_plan_generation.json", (41, 3.68)),
    "Logistics": ("backprompt/log_gpt4_bp.json", "planbench/logistics__gpt-4_chat__task_1_plan_generation.json", (35, 3.31)),
    "Mystery BW": ("backprompt/my_gpt4_bp.json", "planbench/mystery_blocksworld__gpt-4_chat__task_1_plan_generation.json", (5, 7.0)),
}
R = {}
for dom, (bpf, onef, (k_tab, avg_tab)) in JOBS.items():
    bp = json.load(open(D / bpf))["instances"]
    one = {i["instance_id"]: i for i in json.load(open(D / onef))["instances"]}
    ids = [int(i["instance_id"]) for i in bp]
    succ = [i for i in bp if ok(i)]
    avg = sum(int(i["steps"]) for i in succ) / len(succ)
    in_one = [i for i in bp if i["instance_id"] in one]
    failed = [i for i in in_one if not ok(one[i["instance_id"]])]
    bp_ok_failed = sum(ok(i) for i in failed)
    R[dom] = {
        "n_backprompt": len(bp), "success": len(succ), "success_table4": k_tab, "avg_steps_success": round(avg, 2),
        "avg_steps_table4": avg_tab, "wilson95": wilson(len(succ), len(bp)),
        "ids_min_max": [min(ids), max(ids)], "ids_consecutive": ids == list(range(min(ids), min(ids) + len(ids))),
        "found_in_oneshot_file": len(in_one), "failed_in_oneshot_file": len(failed),
        "success_among_oneshot_failed": [bp_ok_failed, len(failed), round(100 * bp_ok_failed / len(failed), 1) if failed else None,
                                          wilson(bp_ok_failed, len(failed)) if failed else None],
        "success_among_oneshot_ok": [sum(ok(i) for i in in_one if ok(one[i["instance_id"]])), len(in_one) - len(failed)],
    }
json.dump(R, open("backprompt_files_results.json", "w"), ensure_ascii=False, indent=1)
for k, v in R.items():
    print(k, v)
