"""논문 그림 5(5쪽이 아니라 9쪽의 래스터 이미지 두 장)에서 막대 높이를 읽어 analysis/fig5_reads.json 으로 저장한다.

그림 5a(DirMoE, 이미지 제목은 "DirVAE")와 5b(Vanilla MoE): 층 0, 5, 11 x 영역 7개 x 전문가 8개의 "Routed Tokens Ratio".
이미지는 2706x637 픽셀 래스터라 막대 높이를 색(tab10)으로 분리해 읽는다. 읽기 오차는 약 +-0.01(막대 모서리 안티앨리어싱으로 영역별 합이 0.91-0.99로 약간 낮게 읽힘).
너비가 3픽셀 미만인 막대(비율 약 0.005 미만)는 0으로 읽힌다.
필요: paper/paper.pdf (arXiv:2602.09001 v1), pymupdf, pillow, numpy.   실행: python3 -I analysis/read_fig5.py
"""
import io
import json
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
page = doc[8]
TAB = {"Arxiv": (31, 119, 180), "Books": (255, 127, 14), "C4": (44, 160, 44), "OpenWeb": (214, 39, 40), "Reddit": (148, 103, 189), "Stack": (140, 86, 75), "Wiki": (227, 119, 194)}
PANELS = (("0", 123, 842), ("5", 882, 1601), ("11", 1641, 2360))  # 축 틀의 x 범위(픽셀)
Y_TOP, Y_BOT = 148.5, 529.5  # 틀의 위(1.0)와 아래(0.0) 픽셀 행
out = {}
for label, img in zip(("DirMoE", "MoE"), page.get_images(full=True)):
    pix = pymupdf.Pixmap(doc, img[0])
    if pix.n > 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    a = np.array(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")).astype(int)
    out[label] = {}
    for layer, x0, x1 in PANELS:
        M = np.zeros((7, 8))
        for di, c in enumerate(TAB.values()):
            mask = (np.abs(a - np.array(c)).sum(2) < 40)[149:529, x0 + 2 : x1 - 1]
            cols = np.where(mask.sum(0) > 0)[0]
            if len(cols) == 0:
                continue
            for g in np.split(cols, np.where(np.diff(cols) > 1)[0] + 1):
                if len(g) < 3:
                    continue
                h = mask[:, g].sum(0).max()
                e = int((g.mean() + x0 + 2 - x0) / ((x1 - x0 - 1) / 8))
                M[di, e] = max(M[di, e], h / (Y_BOT - Y_TOP))
        out[label][layer] = M.round(4).tolist()
(ROOT / "analysis" / "fig5_reads.json").write_text(json.dumps(out), encoding="utf-8")
print("wrote fig5_reads.json")
