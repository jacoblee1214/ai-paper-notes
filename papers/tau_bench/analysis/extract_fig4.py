"""논문 그림 4(τ-retail의 pass^k 실선, pass@k 점선)를 PDF 벡터에서 읽는다 (PyMuPDF, 1초 미만).

축 보정: y축 눈금 레이블 중심으로 0%=243.80, 100%=170.00 (플롯 상자는 ylim -2~100이라 상자 바닥 245.3이 0%가 아니다), x는 k에 선형(k=1이 327.6, k=8이 356.2, 눈금 레이블 위치로 확인).
실행: python3 -I extract_fig4.py   (결과: fig4_results.json)
"""
import json
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
pdf = HERE.parent / "paper" / "paper.pdf"
pg = pymupdf.open(str(pdf))[6]
Y0, Y100 = 243.80, 170.00
COL = {"gpt-4o": (1.0, 0.5, 0.05), "gpt-4-turbo": (0.12, 0.47, 0.71), "gpt-4-32k": (0.17, 0.63, 0.17),
       "claude-3-opus": (0.58, 0.4, 0.74), "gpt-3.5-turbo": (0.84, 0.15, 0.16)}


def near(a, b):
    return all(abs(x - y) < 0.02 for x, y in zip(a, b))


# x(k) = 323.55 + 4.07 k  (k=1 -> 327.6, k=8 -> 356.2)
def k_of(x):
    return (x - 323.55) / 4.07


out = {}
for d in pg.get_drawings():
    r = d["rect"]
    if not (r.x0 > 320 and r.y0 > 168 and r.y1 < 246 and r.x1 < 490 and len(d["items"]) >= 7):
        continue
    col = d.get("color")
    name = next((m for m, c in COL.items() if col and near(col, c)), None)
    if not name:
        continue
    dashed = bool(d.get("dashes") and d["dashes"].strip() not in ("[] 0", "[ ] 0"))
    pts = []
    for it in d["items"]:
        if it[0] == "l":
            pts.append(it[1])
            last = it[2]
    pts.append(last)
    vals = {}
    for p in pts:
        k = round(k_of(p.x))
        vals[k] = round((Y0 - p.y) / (Y0 - Y100) * 100, 1)
    out.setdefault(name, {})["pass_at_k" if dashed else "pass_hat_k"] = vals
(HERE / "fig4_results.json").write_text(json.dumps(out, indent=1))
for m, v in out.items():
    print(m, {a: {k: b[k] for k in sorted(b) if k in (1, 2, 4, 8, 16, 32)} for a, b in v.items()})
