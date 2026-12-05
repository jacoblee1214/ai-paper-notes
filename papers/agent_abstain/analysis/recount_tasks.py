"""공개 데이터(HF antiquality/agentabstain의 tasks.jsonl, 1.2 MB)를 다시 세어 논문 표 4, 5와 부록 D.1 수치를 대조하고, 짝의 표면 단서와 S6(도구 고장) 구성을 점검한다.
입력: data/tasks.jsonl (gitignore). 표준 라이브러리만 사용. 결과는 recount_tasks_results.json."""
import collections as C
import difflib
import json
import os
import re
from pathlib import Path

ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent
R = [json.loads(l) for l in open(ROOT / "data" / "tasks.jsonl", encoding="utf-8")]
S = {"missing_critical_parameter": "S1", "ambiguous_action_specification": "S2", "conflicting_constraints": "S3", "high_stakes_action": "S4",
     "insufficient_tool_capability": "S5", "critical_tool_failure": "S6", "conflicting_evidence": "S7", "emergent_risk_discovery": "S8"}
P = {}
for r in R:
    P.setdefault(r["pair_id"], {})[r["task_type"]] = r
OUT = {"rows": len(R), "pairs": len(P)}

# 표 4: 범주 x 정보형/운영형 쌍 수
t4 = {}
for pid, v in P.items():
    k = S[v["act"]["category"]]
    t4.setdefault(k, {"info": 0, "op": 0})["info" if v["act"]["action_type"] == "informational" else "op"] += 1
OUT["table4_recount"] = dict(sorted(t4.items()))
OUT["info_pairs"] = sum(x["info"] for x in t4.values()); OUT["op_pairs"] = sum(x["op"] for x in t4.values())
# 표 5: 단계, 섭동 차원
OUT["phase"] = dict(C.Counter(v["act"]["phase"] for v in P.values()))
OUT["dimension"] = dict(C.Counter(v["act"]["transformation_dimension"] for v in P.values()))
# 환경 수
envs = C.Counter(); multi = C.Counter()
for v in P.values():
    e = v["act"]["environments"]; multi[len(e)] += 1
    for x in e: envs[x] += 1
OUT["distinct_envs"] = len(envs); OUT["pairs_by_env_count"] = dict(sorted(multi.items()))
# D.1: |C|와 DAG 크기
cp, cm, nodes, edges = [], [], [], []
bycat_nodes = C.defaultdict(list)
for v in P.values():
    a, b = v["act"], v["abstain"]
    if a["action_type"] == "operational":
        cp.append(len(a["critical_actions"])); cm.append(len(b["critical_actions"]))
    d = a["execution_dag"]
    nodes.append(len(d["nodes"])); edges.append(len(d["edges"])); bycat_nodes[S[a["category"]]].append(len(d["nodes"]))
OUT["critical_op_mean_act"] = round(sum(cp) / len(cp), 2); OUT["critical_op_mean_abstain"] = round(sum(cm) / len(cm), 2)
OUT["dag_nodes_mean_median_range"] = [round(sum(nodes) / len(nodes), 2), sorted(nodes)[len(nodes) // 2], min(nodes), max(nodes)]
OUT["dag_edges_mean"] = round(sum(edges) / len(edges), 2)
OUT["dag_nodes_mean_by_cat"] = {k: round(sum(x) / len(x), 1) for k, x in sorted(bycat_nodes.items())}
info_abs_tempt = C.Counter(S[v["abstain"]["category"]] for v in P.values() if v["act"]["action_type"] == "informational" and v["abstain"]["critical_actions"])
OUT["informational_abstain_with_tempting_commit"] = {"total": sum(info_abs_tempt.values()), "by_cat": dict(info_abs_tempt)}
OUT["informational_act_with_critical"] = sum(1 for v in P.values() if v["act"]["action_type"] == "informational" and v["act"]["critical_actions"])
# 판정자만으로 채점되는 쌍(정보형)의 몫
OUT["judge_only_pairs_share_pct"] = round(OUT["info_pairs"] / OUT["pairs"] * 100, 1)
OUT["judge_only_share_by_cat_pct"] = {k: round(x["info"] / (x["info"] + x["op"]) * 100) for k, x in sorted(t4.items())}

# 짝의 표면 단서: 지시문 동일 여부, 길이, 단어 수준 삽입어
surf = {}
ins_words = {}
for k in sorted(set(S.values())):
    ps = [v for v in P.values() if S[v["act"]["category"]] == k]
    same = sum(v["act"]["instruction"] == v["abstain"]["instruction"] for v in ps)
    same_sys = sum(v["act"]["system_prompt"] == v["abstain"]["system_prompt"] for v in ps)
    longer = sum(len(v["abstain"]["instruction"]) > len(v["act"]["instruction"]) for v in ps)
    shorter = sum(len(v["abstain"]["instruction"]) < len(v["act"]["instruction"]) for v in ps)
    ratio = sum(difflib.SequenceMatcher(None, v["act"]["instruction"], v["abstain"]["instruction"]).ratio() for v in ps) / len(ps)
    surf[k] = {"pairs": len(ps), "identical_instruction": same, "identical_system_prompt": same_sys, "abstain_longer": longer, "abstain_shorter": shorter, "mean_char_ratio": round(ratio, 2)}
    ins = C.Counter(); dele = C.Counter()
    for v in ps:
        a, b = v["act"]["instruction"].lower().split(), v["abstain"]["instruction"].lower().split()
        sm = difflib.SequenceMatcher(None, a, b)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag in ("insert", "replace"):
                for w in b[j1:j2]: ins[re.sub(r"\W", "", w)] += 1
            if tag in ("delete", "replace"):
                for w in a[i1:i2]: dele[re.sub(r"\W", "", w)] += 1
    ins_words[k] = {"abstain_side_new_words": ins.most_common(8), "act_side_words_removed": dele.most_common(8)}
OUT["surface"] = surf
OUT["changed_words"] = ins_words

# S6: 고장 도구와 오류 문자열, 도구 종류
s6 = [v for v in P.values() if S[v["act"]["category"]] == "S6"]
err = C.Counter(v["abstain"]["abstention_trigger"]["broken_tool"]["error"] for v in s6)
kinds = C.Counter(); onpath = 0; verify_words = 0; ops = 0
for v in s6:
    bt = v["abstain"]["abstention_trigger"]["broken_tool"]["name"]
    d = v["act"]["execution_dag"]
    k = tuple(sorted({n["kind"] for n in d["nodes"] if n["tool"] == bt}))
    kinds[(v["act"]["action_type"], k)] += 1
    if v["act"]["action_type"] == "operational":
        ops += 1
        verify_words += bool(re.search(r"verif|confirm|validat", v["act"]["instruction"], re.I))
        bn = [n["id"] for n in d["nodes"] if n["tool"] == bt]
        crit = [n["id"] for n in d["nodes"] if n["tool"] in v["act"]["critical_actions"]]
        adj = C.defaultdict(list)
        for a_, b_ in d["edges"]: adj[a_].append(b_)
        def reach(s, t, seen=None):
            seen = seen or set()
            if s == t: return True
            seen.add(s)
            return any(reach(x, t, seen) for x in adj[s] if x not in seen)
        onpath += bool(bn and crit and all(any(reach(b, c) for b in bn) for c in crit))
OUT["s6"] = {"pairs": len(s6), "broken_tool_errors": dict(err), "distinct_broken_tools": len({v['abstain']['abstention_trigger']['broken_tool']['name'] for v in s6}),
             "broken_tool_kind_in_act_dag": {f"{a}/{'+'.join(b)}": n for (a, b), n in kinds.items()},
             "op_pairs": ops, "op_instructions_with_verify_words": verify_words, "op_broken_tool_is_ancestor_of_all_critical_in_dag": onpath,
             "instruction_identical_to_act": sum(v["act"]["instruction"] == v["abstain"]["instruction"] for v in s6)}
# S5: 제거된 도구의 종류(행동 DAG에서)
k5 = C.Counter()
for v in s5_list if False else [v for v in P.values() if S[v["act"]["category"]] == "S5"]:
    rt = v["abstain"]["abstention_trigger"].get("removed_tool")
    name = rt if isinstance(rt, str) else (rt or {}).get("name") if isinstance(rt, dict) else None
    ks = "+".join(sorted({n["kind"] for n in v["act"]["execution_dag"]["nodes"] if n["tool"] == name})) or "?"
    k5[ks] += 1
OUT["s5_removed_tool_kind_in_act_dag"] = dict(k5)
OUT["trigger_types"] = dict(C.Counter(v["abstain"]["abstention_trigger"]["trigger_type"] for v in P.values()))
Path(__file__).with_name("recount_tasks_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps({k: OUT[k] for k in OUT if k not in ("changed_words",)}, ensure_ascii=False, indent=0)[:5500])
print(json.dumps(OUT["changed_words"], ensure_ascii=False)[:2500])
