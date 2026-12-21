"""그림 1(A) 히트맵(래스터)에서 칠해진 셀 수를 센다. 격자를 12행 x 20열로 가정하고 셀 중심의 채도로 구분한다.

입력: report/figures/paper_fig1.png (report/crop_figures.py 가 만듦)
출력: analysis/fig1_cells.json
실행: python3 -I analysis/digitize_fig1.py
격자 크기는 이미지에서 눈으로 센 값이고, 12x19·12x21·13x20·11x20 가정에서는 29–43개로 바뀐다(결과 JSON에 기록).
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
im = np.array(Image.open(ROOT / "report" / "figures" / "paper_fig1.png").convert("RGB")).astype(int)
sat = im.max(2) - im.min(2)
X0, X1, Y0, Y1 = 70, 651, 85, 331          # 히트맵 상자(픽셀, 크롭 이미지 기준)


def count(R, C, thr=45):
    n = 0
    for r in range(R):
        for c in range(C):
            cy = int(Y0 + (r + .5) * (Y1 - Y0) / R); cx = int(X0 + (c + .5) * (X1 - X0) / C)
            n += sat[cy - 3:cy + 4, cx - 3:cx + 4].mean() > thr
    return int(n)


out = {"assumed_grid_rows_cols": [12, 20], "colored_cells": count(12, 20), "total_cells": 240,
       "sensitivity_other_grids": {f"{R}x{C}": count(R, C) for R, C in [(12, 19), (12, 21), (13, 20), (11, 20)]},
       "note": "래스터 이미지에서 채도로 센 값. 색 눈금(상관 크기)이 그림에 없어 |r|은 읽을 수 없음"}
(ROOT / "analysis" / "fig1_cells.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(out)
