"""공식 저장소 repo/prompts 의 프롬프트를 논문 설명과 대조한다(정적). 사용: python3 -I analysis/prompt_check.py -> analysis/prompt_check_results.json"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "repo" / "prompts"
out = {}
pn = json.load(open(P / "prompts_naive.json"))
fv = json.load(open(P / "fever.json"))
out["hotpotqa_exemplars"] = {k: pn[k].count("Question:") for k in ("webthink_simple6", "webact_simple6", "cotqa_simple6", "webqa_simple6")}
out["fever_exemplars"] = {k: fv[k].count("Claim:") for k in fv}
a3 = json.load(open(P / "alfworld_3prompts.json"))
types = ["put", "clean", "heat", "cool", "puttwo", "examine"]
res = {}
for t in types:
    for i in range(3):
        r, a = a3[f"react_{t}_{i}"], a3[f"act_{t}_{i}"]
        acts = lambda s: [l[1:].strip() for l in s.split("\n") if l.startswith(">") and not l[1:].strip().startswith("think:")]
        ra, aa = acts(r), acts(a)
        res[f"{t}_{i}"] = {"react_actions": len(ra), "act_actions": len(aa), "same_action_sequence": ra == aa,
                           "react_thoughts": len([l for l in r.split("\n") if l.startswith("> think:")]), "act_thoughts": len([l for l in a.split("\n") if l.startswith("> think:")])}
out["alfworld_react_vs_act_pairs"] = res
out["alfworld_same_sequence_count"] = sum(v["same_action_sequence"] for v in res.values())
out["alfworld_prompt_keys_have_react_im"] = any("im" in k.split("_") for k in a3)
out["alfworld_notebook_uses"] = "react_{v}_1 + react_{v}_0 (6개 순열 중 하나)"
(ROOT / "analysis" / "prompt_check_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "alfworld_react_vs_act_pairs"}, ensure_ascii=False))
print({k: (v["react_actions"], v["act_actions"], v["same_action_sequence"], v["react_thoughts"]) for k, v in res.items()})
