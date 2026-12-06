"""원문 PDF의 벡터 좌표에서 그림 값을 읽는다(눈으로 읽기보다 정확).

- 그림 6(b): 사실 구성 막대(Frozen Y0 대 TIGER YT)의 세 구간 높이. 축 눈금 간격(2 단위 = 13.655 pt)으로 교정.
- 그림 4: 막대 위 숫자 라벨(텍스트)을 읽어 L0-L3의 CHAIRs, CHAIRi, BERTScore를 얻는다.
- 그림 2: 막대 위 숫자 라벨(텍스트)과 x 위치로 CHR 막대 8개를 짝짓는다.
- 그림 8: 막대 위 시간 라벨.

실행: python3 -I extract_fig_values.py  (원문 PDF `../paper/paper.pdf`, pymupdf 필요) -> fig_values_results.json
"""
import json
import re
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
PDF = HERE.parent / "paper" / "paper.pdf"
doc = pymupdf.open(PDF)


def words(page_idx, bbox):
    out = []
    for x0, y0, x1, y1, w, *_ in doc[page_idx].get_text("words"):
        if bbox[0] <= x0 <= bbox[2] and bbox[1] <= y0 <= bbox[3]:
            out.append((round(x0, 1), round(y0, 1), w))
    return out


res = {}

# ---- 그림 6(b): PDF 8쪽(인쇄 14754), 패널 (b) x 225-370, y 70-190
pg = doc[7]
ticks = sorted(
    {round(p["rect"].y0, 2) for p in pg.get_drawings() if 225 < p["rect"].x0 < 250 and 70 < p["rect"].y0 < 190 and p["rect"].width < 6 and p["rect"].height < 0.1}
)
step_pt = (ticks[-1] - ticks[0]) / (len(ticks) - 1)  # 눈금 간격 pt (= 2 단위)
per_unit = step_pt / 2.0
base = ticks[-1]  # y=0
bars = []
for p in pg.get_drawings():
    r = p["rect"]
    f = p.get("fill")
    if f and 255 < r.x0 < 360 and 70 < r.y0 < 185 and r.width > 25 and r.height > 0.5 and f != (1.0, 1.0, 1.0):
        bars.append((round(r.x0, 1), round(r.y0, 2), round(r.y1, 2), tuple(round(c, 2) for c in f)))
name_by_color = {(0.25, 0.48, 0.24): "correct_in_GX", (0.61, 0.82, 0.61): "correct_not_in_GX", (0.7, 0.13, 0.13): "wrong"}
fig6b = {}
for x0, y0, y1, col in bars:
    group = "Frozen_Y0" if x0 < 300 else "TIGER_YT"
    fig6b.setdefault(group, {})[name_by_color[col]] = round((y1 - y0) / per_unit, 2)
for g in fig6b:
    fig6b[g]["total"] = round(sum(fig6b[g].values()), 2)
res["fig6b_facts_per_sample"] = fig6b
res["fig6b_calibration"] = {"tick_step_pt": round(step_pt, 3), "pt_per_fact": round(per_unit, 4), "baseline_y": base}

# ---- 그림 4: PDF 7쪽(인쇄 14753) 상단 막대 라벨
w = words(6, (70, 60, 300, 140))
res["fig4_labels_raw"] = [(x, y, t) for x, y, t in w if re.fullmatch(r"0\.\d+", t)]

# ---- 그림 2: PDF 3쪽(인쇄 14749) 막대 라벨
w2 = words(2, (60, 120, 300, 200))
res["fig2_labels_raw"] = [(x, y, t) for x, y, t in w2 if re.fullmatch(r"\d+\.\d", t)]

# ---- 그림 8: 시간 라벨 (PDF 9쪽, 인쇄 14755)
w8 = words(8, (330, 560, 600, 700))
res["fig8_labels_raw"] = [(x, y, t) for x, y, t in w8 if re.fullmatch(r"\d+\.\ds", t)]

(HERE / "fig_values_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(res, ensure_ascii=False, indent=1)[:3500])
