"""원문 PDF에서 논문 그림 3과 5(차트)를 잘라 report/figures/paper_fig*.png 로 저장한다. 실행: python3 -I analysis/crop_figures.py (pymupdf)"""
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
out = ROOT / "report" / "figures"
out.mkdir(parents=True, exist_ok=True)
# (쪽 번호(0부터), 자를 사각형(pt), 파일명): 그림 3은 8쪽, 그림 5는 10쪽
for page, rect, name in [(7, (105, 566, 510, 662), "paper_fig3.png"), (9, (302, 198, 510, 338), "paper_fig5.png")]:
    pix = doc[page].get_pixmap(matrix=pymupdf.Matrix(3, 3), clip=pymupdf.Rect(*rect))
    pix.save(out / name)
    print(name, pix.width, pix.height)
