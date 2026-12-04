"""논문 그림 4(막대)와 그림 9(선)의 값을 픽셀에서 읽는다 (pymupdf, numpy, Pillow, 수 초).

  그림 4 (원문 6쪽): 막대 색과 윗변 높이 → 0–100 % (k/30 격자에 맞는지 확인)
  그림 9 (원문 24쪽): 선 마커 색과 위치 → 0–100 %
그림 3(원문 5쪽)은 마커가 서로 가려 이 방법만으로는 모두 읽히지 않아 눈으로 확인한 값을 recompute.py에 직접 적었다.
축 눈금 위치(0 %와 100 %의 픽셀 행)는 300 dpi 렌더링에서 격자선을 찾아 정한 상수다.

실행: python3 analysis/digitize_figures.py  → analysis/fig4_digitized.json, 표준 출력에 그림 9 값
"""
import json
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"


def render(page_idx: int) -> np.ndarray:
    doc = pymupdf.open(PDF)
    pix = doc[page_idx].get_pixmap(dpi=300)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return np.array(img).astype(int)


def fig4():
    a = render(5)
    cols = {"Regular": (59, 186, 179), "Strict": (254, 118, 93), "Forbid": (112, 191, 112),
            "Low": (96, 156, 220), "High": (233, 177, 80), "Exist": (220, 104, 100)}
    leftx = {"Regular": [538, 690, 843, 995, 1148], "Strict": [569, 721, 874, 1027, 1179], "Forbid": [600, 752, 905, 1057, 1210]}
    rightx = {"Low": [1427, 1579, 1732, 1884, 2037], "High": [1458, 1610, 1763, 1915, 2067], "Exist": [1488, 1641, 1794, 1946, 2098]}
    y0, y100 = 829, 459   # 0 %와 100 % 격자 행
    res = {}
    for grp in (leftx, rightx):
        for name, xs in grp.items():
            out = []
            for x in xs:
                reg = a[440:832, x - 3:x + 4]
                m = (np.abs(reg - np.array(cols[name])).sum(2) < 14).any(1)
                # 바닥(0 %)에서 위로 올라가며 색이 이어지는 구간의 윗변을 찾는다. 격자선과 점선 때문에
                # 12행까지의 끊김은 허용하고, 그 위에 있는 범례 색 조각은 무시한다.
                row, gap, top = y0 - 440 - 1, 0, None
                while row >= 0 and gap <= 12:
                    if m[row]:
                        top, gap = row + 440, 0
                    else:
                        gap += 1
                    row -= 1
                out.append(round((y0 - top) / (y0 - y100) * 100, 1))
            res[name] = out
    (ROOT / "analysis" / "fig4_digitized.json").write_text(json.dumps(res))
    print("fig4", res)
    print("k of 30:", {k: [round(v * 0.3) for v in vs] for k, vs in res.items()})


def fig9():
    a = render(23)
    cols = {"claude": (123, 47, 190), "gpt": (192, 57, 43), "gemini": (21, 101, 192)}
    y100, y0, sp, xs0 = 339, 664.5, 233.0, 747.7
    for name, c in cols.items():
        row = []
        for lvl in range(6):
            x = int(round(xs0 + lvl * sp))
            reg = a[300:700, x - 1:x + 2]
            m = (np.abs(reg - np.array(c)).sum(2) < 14).any(1)
            ys = np.where(m)[0]
            if len(ys) == 0:
                row.append(None)
                continue
            yc = (ys.min() + ys.max()) / 2 + 300 if ys.max() - ys.min() < 30 else np.median(ys) + 300
            row.append(round((y0 - yc) / (y0 - y100) * 100, 1))
        print("fig9", name, row, [None if v is None else round(v * 0.3) for v in row])


if __name__ == "__main__":
    fig4()
    fig9()
