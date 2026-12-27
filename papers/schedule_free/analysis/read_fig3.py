"""논문 그림 3(6쪽 래스터 히트맵 558x480)에서 수렴 영역(어두운 영역)의 경계를 읽어 analysis/fig3_reads.json 으로 저장한다.

가정(축 눈금에서 역산, 읽기 오차 큼): 가로 gamma = linspace(0.01, 100.5, 열 수)(눈금 0.01, 25.13, 50.26, 75.38이 열 수의 0, 1/4, 1/2, 3/4 위치),
세로 beta = linspace(0.7, 1.0, 행 수)(눈금 0.700, 0.775, 0.851, 0.926이 행 수의 0, 1/4, 1/2, 3/4 위치, 맨 아래 행이 beta=1).
각 행에서 왼쪽부터 처음으로 어두운 영역을 벗어나는 열을 경계 gamma_c로 읽고, 닫힌 식 예측 gamma_c = 2/(lambda_max(1-beta))와 비교한다.
필요: paper/paper.pdf (arXiv:2405.15682 v4), pymupdf, pillow, numpy.   실행: python3 -I analysis/read_fig3.py
"""
import io
import json
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
page = doc[5]
img = page.get_images(full=True)[0]
pix = pymupdf.Pixmap(doc, img[0])
if pix.n > 3:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
a = np.array(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")).astype(int)
H, W, _ = a.shape
# viridis: 어두운 보라(낮은 손실)는 빨강 채널이 작고, 노랑(높은 손실)은 빨강 채널이 크다. 중간 초록은 R~40-120.
dark = a[:, :, 0] < 90  # 보라~파랑~청록 쪽(낮은 손실)
beta_of_row = lambda r: 0.7 + 0.3 * r / H
gamma_of_col = lambda c: 0.01 + 100.5 * c / W

rows = []
for r in range(5, H - 12, 25):
    line = dark[r]
    # 왼쪽 끝 띠(gamma<~1)에서 시작하는 어두운 연속 구간의 오른쪽 끝
    c = 0
    while c < W and not line[c]:
        c += 1
    start = c
    while c < W and line[c]:
        c += 1
    rows.append({"row": r, "beta": round(beta_of_row(r), 4), "dark_start_col": int(start), "dark_end_col": int(c), "gamma_c": round(gamma_of_col(c), 2)})
for x in rows:
    x["gamma_c*(1-beta)"] = round(x["gamma_c"] * (1 - x["beta"]), 3)
# 맨 아래 몇 행: beta=1 근처에서 어두운 영역이 사라지는지
bottom = [{"row": r, "beta": round(beta_of_row(r), 4), "dark_fraction": round(float(dark[r].mean()), 3)} for r in (H - 40, H - 25, H - 15, H - 10, H - 6, H - 3, H - 1)]
prod = [x["gamma_c*(1-beta)"] for x in rows if 0.7 <= x["beta"] <= 0.97 and x["gamma_c"] > 1]
out = {"image_size": [W, H], "rows": rows, "bottom_rows": bottom,
       "product_gamma_c_times_(1-beta)_median": float(np.median(prod)), "product_min": float(np.min(prod)), "product_max": float(np.max(prod)),
       "reading": "예측 2/lambda_max 에 해당하는 값이 beta에 무관하게 일정하면 1/(1-beta) 법칙과 일치. 평균 최소 손실을 쓴 그림이라 10개 문제의 lambda_max 평균과 시간 상한에 의존"}
(ROOT / "analysis" / "fig3_reads.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("product_gamma_c_times_(1-beta)_median", "product_min", "product_max")}))
for x in rows:
    print(x)
print(bottom)
