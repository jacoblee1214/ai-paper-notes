"""repo/benchmark의 DevAI 요구 사항과 판정(사람 합의, Agent-as-a-Judge gray-box)을 하나의 작은 JSON으로 묶는다.
사용: python3 -I analysis/extract_labels.py <agent-as-a-judge 저장소 경로> <출력 json>
"""
import json, os, sys

repo, out = sys.argv[1], sys.argv[2]
dev = ["MetaGPT", "GPT-Pilot", "OpenHands"]
inst_dir = os.path.join(repo, "benchmark", "devai", "instances")
tasks = sorted(f for f in os.listdir(inst_dir) if f.endswith(".json"))
rows = []
n_pref = 0
for t in tasks:
    inst = json.load(open(os.path.join(inst_dir, t)))
    n_pref += len(inst.get("preferences", []))
    name = t[:-5]
    tid = int(name.split("_")[0])
    labels = {}
    for d in dev:
        h = json.load(open(os.path.join(repo, "benchmark", "judgment", d, "human_as_a_judge", t)))
        a = json.load(open(os.path.join(repo, "benchmark", "judgment", d, "agent_as_a_judge", "gray_box", t)))
        # 판정 파일의 요구 사항 목록을 기준으로 삼는다(과제 52는 판정 파일 5개, 현재 instances 4개)
        assert [r["requirement_id"] for r in h["requirements"]] == [r["requirement_id"] for r in a["requirements"]]
        jreq = h["requirements"] if d == dev[0] else jreq
        assert [r["requirement_id"] for r in h["requirements"]] == [r["requirement_id"] for r in jreq]
        labels[d] = ([r["satisfied"] for r in h["requirements"]], [r["satisfied"] for r in a["requirements"]])
    n_inst = len(inst["requirements"])
    for i, r in enumerate(jreq):
        row = {"task": tid, "req": r["requirement_id"], "prereq": r["prerequisites"], "category": r.get("category"),
               "in_released_instance": i < n_inst}
        for d in dev:
            row[d + "_human"] = labels[d][0][i]
            row[d + "_agent_gray"] = labels[d][1][i]
        rows.append(row)
json.dump({"n_tasks": len(tasks), "n_preferences": n_pref, "rows": rows}, open(out, "w"), ensure_ascii=False)
print(len(tasks), "tasks", len(rows), "judged requirements", n_pref, "preferences")
