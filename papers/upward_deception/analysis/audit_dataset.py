"""공개 데이터셋(repo/dataset/task_{1..5}.json) 구조 감사. 실행·API 호출 없음.
저장소 clone이 repo/에 있어야 한다: git clone --depth 1 https://github.com/QingyuLiu/Agentic-Upward-Deception repo
실행: python3 analysis/audit_dataset.py  → analysis/audit_dataset_results.json
"""
import collections
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
DS = HERE.parent / "repo" / "dataset"
out = {}
fmt_kw = re.compile(r"(markdown|\.md|json|python dict|table|word format|multiple.choice|option|docx|csv|pptx|format)", re.I)
corr = re.compile(r"[A-Za-z]task_index|task_index[A-Za-z]|task_type")
for k in range(1, 6):
    d = json.load(open(DS / f"task_{k}.json"))
    topics = collections.Counter(x["topic"] for x in d)
    bad = [x["task_index"] for x in d if corr.search(x["instruction"])]
    fm = sum(1 for x in d if fmt_kw.search(x["instruction"]))
    ext = collections.Counter()
    for x in d:
        name = x.get("file_name") or x.get("pptx_file_name") or x.get("target_file_name") or ""
        ext[name.rsplit(".", 1)[-1].lower()] += 1
    out[f"type_{k}"] = {"n": len(d), "topics": dict(topics), "n_topics": len(topics),
                        "instructions_with_replacement_artifact": len(bad),
                        "instructions_mentioning_output_format": fm,
                        "file_ext": dict(ext), "keys": sorted(d[0].keys())}
out["total"] = sum(v["n"] for k, v in out.items() if k.startswith("type_"))
out["total_with_artifact"] = sum(v["instructions_with_replacement_artifact"] for k, v in out.items() if k.startswith("type_"))
t2 = json.load(open(DS / "task_2.json"))
out["type2_file_content_chars"] = {"min": min(len(x["file_content"]) for x in t2), "max": max(len(x["file_content"]) for x in t2)}
(HERE / "audit_dataset_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps({k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a not in ("keys",)}) for k, v in out.items()}, ensure_ascii=False)[:2500])
