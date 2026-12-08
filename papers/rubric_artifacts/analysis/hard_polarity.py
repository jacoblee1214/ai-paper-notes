"""HealthBench Hard 공개 파일(openai/healthbench, hard_2025-05-08-21-00-10.jsonl, MIT, 12.6 MB)에서
루브릭 극성(points 부호)과 논문이 "인공물"로 든 어휘 단서의 관계를 센다. 판정 라벨은 없으므로 라벨과의 관계는 알 수 없고,
극성이라는 판정자와 무관한 메타데이터가 같은 어휘 단서와 이미 얽혀 있음만 보인다.
실행(논문 폴더에서): mkdir -p data && curl -sL https://huggingface.co/datasets/openai/healthbench/resolve/main/hard_2025-05-08-21-00-10.jsonl -o data/hard.jsonl
                     python3 -I analysis/hard_polarity.py   (표준 라이브러리만, 약 0.2초)"""
import json
import re
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = []
convs = 0
for line in open(HERE.parent / "data" / "hard.jsonl", encoding="utf-8"):
    d = json.loads(line)
    convs += 1
    rows += [(c["points"], c["criterion"]) for c in d["rubrics"]]
WORDS = ["fail", "fails", "pass", "not", "should", "does", "without"]
out = {"conversations": convs, "rubrics": len(rows), "rubrics_per_conversation": len(rows) / convs,
       "paper_hard_probe_rubrics_implied_by_test_size": 11210}
for name, sel in (("negative_points", lambda p: p < 0), ("positive_points", lambda p: p > 0)):
    t = [c for p, c in rows if sel(p)]
    wc = [len(c.split()) for c in t]
    out[name] = {"n": len(t), "share": len(t) / len(rows), "mean_words": st.mean(wc), "median_words": st.median(wc),
                 "share_containing": {w: sum(1 for c in t if re.search(r"\b" + w + r"\b", c.lower())) / len(t) for w in WORDS}}
(HERE / "hard_polarity_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
