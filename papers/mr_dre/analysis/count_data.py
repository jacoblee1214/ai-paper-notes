"""공식 저장소(BaleChen/Mr-Dre, 커밋 d1b839c)의 data/*.jsonl 3개를 세어 논문 표 4와 대조한다. 읽기만 한다(모델 호출·실행 없음).
먼저 `git clone --depth 1 https://github.com/BaleChen/Mr-Dre.git repo` (mr_dre/repo/, gitignore).
실행: 저장소 루트에서  python3 -I mr_dre/analysis/count_data.py"""
import json, os, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(os.path.dirname(HERE), "repo", "data")
OUT = {}
for f in ("ResearchRubrics", "RigorousBench", "ResearcherBench"):
    rows = [json.loads(l) for l in open(os.path.join(D, f + ".jsonl"), encoding="utf-8")]
    n = [len(r["checklist"]) for r in rows]
    w = [c["weight"] for r in rows for c in r["checklist"]]
    OUT[f] = {"문항 수": len(rows), "문항당 기준 수 평균": round(statistics.mean(n), 2), "최소-최대": (min(n), max(n)),
              "기준 총수": sum(n), "음수 가중 기준 수": sum(1 for x in w if x < 0), "0 가중 기준 수": sum(1 for x in w if x == 0), "음수 가중 질량 비(|w| 합 대비)": round(sum(-x for x in w if x < 0) / sum(abs(x) for x in w), 3), "가중치 종류": sorted(set(w))[:12],
              "문항 키": sorted(rows[0].keys()), "metadata 키": sorted(rows[0].get("metadata", {}).keys())[:8]}
json.dump(OUT, open(os.path.join(HERE, "count_data_results.json"), "w"), ensure_ascii=False, indent=1)
for k, v in OUT.items(): print(k, v)
