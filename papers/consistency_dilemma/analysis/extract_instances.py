"""공개 저장소의 원시 응답 JSON(11개 attempt 폴더)을 한 파일씩 읽어 점수 행만 CSV로 뽑는다.

입력: repo/data/responses/attempts/<29..39>/*.json (읽기 전용, 한 파일씩 스트리밍)
출력: data/instances.csv (gitignore). 열: attempt, benchmark, model, test, slot_id, concept, include, final, bench_correct
실행: python3 -I analysis/extract_instances.py
"""
import csv, json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "repo" / "data" / "responses" / "attempts"
OUT = HERE.parent / "data" / "instances.csv"
OUT.parent.mkdir(exist_ok=True)
n = 0
with OUT.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["attempt", "benchmark", "model", "test", "slot_id", "concept", "include", "final", "bench_correct", "prereq"])
    for a in range(29, 40):
        d = ROOT / str(a)
        for name in sorted(os.listdir(d)):
            if not name.endswith(".json"):
                continue
            try:
                j = json.loads((d / name).read_text())
            except Exception:
                continue
            n += 1
            w.writerow([a, j.get("benchmark"), j.get("model"), j.get("test_name"), j.get("slot_id"),
                        j.get("concept"), j.get("include_in_scoring"), j.get("final_judgment"),
                        j.get("benchmark_answered_correctly"), "|".join(map(str, j.get("prereq_fail_reasons") or []))])
print("files", n)
