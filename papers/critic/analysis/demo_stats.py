"""CRITIC 공개 프롬프트의 데모에서 '초기 답을 고치는가'를 센다(정적 읽기, 모델 호출 없음).
repo/CRITIC/prompts/<과제>/critic.md 를 읽는다. 실행: python3 -I demo_stats.py -> demo_stats_results.json
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "repo" / "CRITIC" / "prompts"
out = {}
for task in ("ambig_qa", "trivia_qa", "hotpot_qa"):
    text = (ROOT / task / "critic.md").read_text(encoding="utf-8")
    blocks = [b for b in text.split("\n---") if "Proposed Answer:" in b]
    rows = []
    for b in blocks:
        prop = re.search(r"Proposed Answer:(.*?)\n\nWhat's the problem", b, re.S)
        fin = re.search(r"most possible answer:(.*)$", b.strip(), re.S)
        if not (prop and fin):
            rows.append({"parsed": False})
            continue
        norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower().split("answer is:")[-1]).strip()
        p, f = norm(prop.group(1)), norm(fin.group(1))
        rows.append({"parsed": True, "proposed": p[:60], "final": f[:60], "changed": p != f})
    ok = [r for r in rows if r["parsed"]]
    out[task] = {"demos": len(blocks), "parsed": len(ok), "changed": sum(r["changed"] for r in ok),
                 "unchanged": sum(not r["changed"] for r in ok), "detail": rows}
Path(__file__).with_name("demo_stats_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print({k: {kk: vv for kk, vv in v.items() if kk != "detail"} for k, v in out.items()})
