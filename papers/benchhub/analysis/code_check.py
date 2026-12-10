"""공식 저장소 evaluation/dataset_loader.py의 subject 필터 한 줄을 HF 헤더 표본(1,155행)에서 따로 시험한다(공식 코드는 실행하지 않는다).

data/ko_head.jsonl은 BenchHub/BenchHub-Ko data.jsonl 앞 2 MB다(curl -r 0-2000000). 마지막 줄은 잘려 있어 읽지 못하면 건너뛴다.
실행: python3 -I analysis/code_check.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = []
for l in (ROOT / "data" / "ko_head.jsonl").read_text(encoding="utf-8").split("\n"):
    try:
        rows.append(json.loads(l))
    except json.JSONDecodeError:
        pass
subs = ["Science/Math"]
# 공식 코드: any(sub.split('/')[-1].lower() in str(x) for sub in subject), x = 행의 subject_type 리스트
as_written = sum(any(s.split("/")[-1].lower() in str(r["subject_type"]) for s in subs) for r in rows)
lowered = sum(any(s.split("/")[-1].lower() in str(r["subject_type"]).lower() for s in subs) for r in rows)
res = {"rows": len(rows), "subject_filter": subs, "matches_as_written": as_written, "matches_if_row_value_lowercased": lowered,
       "sample_subject_type": rows[0]["subject_type"], "benchmarks_in_head": sorted({r["benchmark_name"] for r in rows})}
(ROOT / "analysis" / "code_check_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(res)
