"""부록 표 7–18(124M 조정 표)에서 학습률 칸의 굵은 글씨(=논문이 고른 값)를 읽는다. 작은 배치와 큰 배치(256x512) 열은 x 위치로 가른다.
실행: python3 optimizer_benchmark/analysis/r6_best_lr_tables.py (저장소 루트에서). 결과: r6_best_lr_tables_results.json"""
import json, re
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
out = {}
for pi in range(58, 63):
    p = doc[pi]
    spans = []
    for b in p.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                spans.append((s["bbox"][0], s["bbox"][1], s["text"], "Bold" in s["font"] or bool(s["flags"] & 16)))
    caps = sorted([(s[1], s[2]) for s in spans if s[2].startswith("Table ") and "hyperparameter tuning" in "".join(t[2] for t in spans if abs(t[1] - s[1]) < 2)])
    caps = [(y, re.match(r"Table (\d+):", t).group(1)) for y, t in caps if re.match(r"Table (\d+):", t)]
    caps.sort()
    for i, (y0, tn) in enumerate(caps):
        y1 = caps[i + 1][0] if i + 1 < len(caps) else 9999
        rows = [s for s in spans if y0 < s[1] < y1]
        # 학습률 행: 'Learning rate' 글자의 y와 'Batch size' 글자의 y 사이
        lr_ys = [s[1] for s in rows if s[2].startswith("Learning rate") and "decay" not in s[2] and "X" not in s[2]]
        bs_ys = [s[1] for s in rows if s[2].startswith("Batch size")]
        if not lr_ys or not bs_ys:
            continue
        lo, hi = min(lr_ys) - 3, max(y for y in bs_ys if y > min(lr_ys)) - 1 if any(y > min(lr_ys) for y in bs_ys) else min(lr_ys) + 40
        cell = [s for s in rows if lo <= s[1] <= hi and s[0] > 200]
        small = "".join(s[2] for s in sorted(cell, key=lambda s: (round(s[1]), s[0])) if s[0] < 380 and s[3])
        large = "".join(s[2] for s in sorted(cell, key=lambda s: (round(s[1]), s[0])) if s[0] >= 380 and s[3])
        out["Table " + tn] = {"title": "".join(s[2] for s in spans if abs(s[1] - y0) < 2)[:80], "bold_small_batch": small, "bold_large_batch": large}
json.dump(out, open(ROOT / "analysis" / "r6_best_lr_tables_results.json", "w"), ensure_ascii=False, indent=1)
for k, v in out.items():
    print(k, v["title"][:60], "| small:", v["bold_small_batch"], "| large:", v["bold_large_batch"])
