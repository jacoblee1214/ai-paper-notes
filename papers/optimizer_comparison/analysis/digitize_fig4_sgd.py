"""그림 4(모멘텀 스윕, 래스터)에서 SGD 곡선만 읽는다. 모멘텀 스윕은 SGD의 학습률을 1.0으로 고정하고 beta_1만 바꾼다
(repo configs/sweeps/momentum.yaml). SGD는 감쇠 없는 heavy-ball(use_dampening=false)이라 beta를 바꾸면 유효 학습률이
1/(1-beta)배로 바뀐다. 이 스크립트는 그 점들을 읽어 03_analysis.py가 그림 1의 SGD 학습률 곡선으로 한 예측과 비교하게 한다.
x축은 log10(1-beta)로 균등하다(눈금 0.99, 0.98, 0.95, 0.9, 0.8, 0.5, 0.0이 격자선). 의존: pymupdf, numpy, Pillow.
"""
import io
import json
from pathlib import Path
import numpy as np
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
im = np.array(Image.open(io.BytesIO(doc.extract_image(225)["image"])).convert("RGB")).astype(int)
SGD = np.array((102, 194, 165))
BETAS = [0.99, 0.98, 0.95, 0.9, 0.8, 0.5, 0.0]
# 패널: 왼쪽 격자선 열(0.99), 오른쪽 격자선 열(0.0), 가로 격자선 (행 -> 값)
PAN = {
    "150m_standard": (130.5, 814.5, {59.5: 3.40, 125.5: 3.35, 191.5: 3.30, 257.5: 3.25, 323.5: 3.20, 389.5: 3.15, 455.5: 3.10, 521.5: 3.05}),
    "150m_noQKz": (950.5, 1634.5, {59.5: 3.40, 125.5: 3.35, 191.5: 3.30, 257.5: 3.25, 323.5: 3.20, 389.5: 3.15, 455.5: 3.10, 521.5: 3.05}),
    "300m_standard": (1771.5, 2455.5, {59.5: 3.20, 125.5: 3.15, 191.5: 3.10, 257.5: 3.05, 323.5: 3.00, 389.5: 2.95, 455.5: 2.90, 521.5: 2.85}),
}
out = {}
for nm, (xl, xr, hy) in PAN.items():
    Ay = np.polyfit(list(hy.keys()), list(hy.values()), 1)
    # x = log10(1-beta): 0.99 -> -2, 0.0 -> 0
    def xpix(b):
        return xl + (np.log10(1 - b) + 2) / 2 * (xr - xl)
    pts = {}
    for b in BETAS[1:6]:
        xc = xpix(b)
        ys = []
        for x in range(int(round(xc)) - 2, int(round(xc)) + 3):
            for y in range(62, 521):
                if np.abs(im[y, x] - SGD).sum() < 45:
                    ys.append(y)
        if not ys:
            pts[str(b)] = None
            continue
        ys = np.sort(np.array(ys))
        gaps = np.where(np.diff(ys) > 3)[0]
        g = max(np.split(ys, gaps + 1), key=len)
        thick = int(g.max() - g.min() + 1)
        top_clipped = bool(g.min() <= 63)
        pts[str(b)] = dict(loss=round(float(np.polyval(Ay, np.median(g))), 4), thick=thick, clipped_at_top=top_clipped)
    out[nm] = pts
(ROOT / "analysis" / "fig4_sgd_points.json").write_text(json.dumps(out, indent=1))
for nm, p in out.items():
    print(nm, p)
