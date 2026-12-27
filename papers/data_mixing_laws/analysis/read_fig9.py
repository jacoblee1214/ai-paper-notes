"""논문 그림 9(막대)를 벡터 도형에서 읽는다. y축 눈금(2.75, 2.79, 2.83)의 y좌표로 보정한다.
논문 그림은 게시하지 않고, 읽은 값만 fig9_reads.json에 남긴다(그림에서 읽은 값).

실행: OMP_NUM_THREADS=1 python3 analysis/read_fig9.py   (pymupdf, paper/paper.pdf 필요)
"""
import json
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
pg = pymupdf.open(HERE.parent / "paper" / "paper.pdf")[9]  # 10쪽
ticks, bars = {}, []
for d in pg.get_drawings():
    r = d["rect"]
    if not (340 < r.x0 < 500 and 495 < r.y0 < 545):
        continue
    if d.get("fill") and 15 < r.width < 25 and r.height > 5:    # 막대(아래쪽이 잘려 있어 y0만 쓴다)
        bars.append((round(r.x0, 2), round(r.y0, 2)))
    if r.width < 2 and abs(r.x1 - r.x0) > 1 and r.x0 < 347.3 and r.y0 == r.y1:  # 왼쪽 눈금선(길이 1.45pt)
        ticks[round(r.y0, 2)] = None
ys = sorted(ticks)                                         # 위에서 아래로: 2.83, 2.79, 2.75
vals = [2.83, 2.79, 2.75]
assert len(ys) == 3, ys
pt_per_nat = (ys[2] - ys[0]) / (vals[0] - vals[2])
bars.sort()
names = ["Default", "DoGE (Universal)", "DoGE (OOD)", "DoReMi (RedPajama)", "DoReMi (Pile)", "Ours"]
assert len(bars) == 6, bars
read = {n: round(2.75 + (ys[2] - y0) / pt_per_nat, 4) for n, (x0, y0) in zip(names, bars)}
out = {"tick_y_pt": ys, "pt_per_nat": round(pt_per_nat, 2), "loss_read": read,
       "note": "그림 9 막대 위쪽의 y좌표를 눈금 3개로 보정한 값(벡터 도형). 눈금 읽기 오차 약 0.001."}
(HERE / "fig9_reads.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False, indent=1))
