"""논문 그림 3(a), 그림 5(a-d)의 래스터에서 마커 중심을 읽어 수치로 바꾼다 (결정적 계산, 표본 추출 없음).

입력: paper/paper.pdf 안의 임베디드 이미지. 마커 색(빨강 기준선, 파랑 DoReMi)을 침식 후 연결 성분으로 찾는다.
보정: 그림 3(a)는 표 5의 200k 값(기준선 20.03, DoReMi 26.56)으로 y축을 맞추고(눈금 10, 25와 교차 확인),
      그림 5는 회색 영역의 흰 격자선 행을 눈금 값(그림을 보고 적은 값)에 대응시킨다. x축은 10k 간격 20점이다.
결과: analysis/fig_reads.json (읽기 오차는 약 +-0.05 눈금 안팎이라고 가정하지 않고, 마커 중심 오차 수 픽셀로 본다)
실행: python3 analysis/read_figs.py   (pymupdf, pillow, scipy)
"""
import json
from pathlib import Path
import numpy as np
import pymupdf
from PIL import Image
from scipy import ndimage as ndi
import io

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper/paper.pdf")


def page_images(pn):
    out = []
    for im in doc[pn].get_images(full=True):
        pm = pymupdf.Pixmap(doc, im[0])
        if pm.n >= 4:
            pm = pymupdf.Pixmap(pymupdf.csRGB, pm)
        rects = doc[pn].get_image_rects(im[0])
        out.append((rects[0], Image.open(io.BytesIO(pm.tobytes("png"))).convert("RGB")))
    # 위치 순서: 위에서 아래, 왼쪽에서 오른쪽
    out.sort(key=lambda t: (round(t[0].y0 / 50), t[0].x0))
    return [t[1] for t in out]


def blobs(img, rgb, tol=60, er=13):
    a = np.asarray(img).astype(np.int16)
    m = np.abs(a - np.array(rgb, dtype=np.int16)).sum(2, dtype=np.int16) < tol
    m = ndi.binary_erosion(m, structure=np.ones((er, er)))
    lab, n = ndi.label(m)
    c = ndi.center_of_mass(m, lab, range(1, n + 1))
    pts = sorted((x, y) for y, x in c)
    return pts


def series(pts, legend_x_min, legend_y_min):
    # 범례 마커 제거: 범례 영역(오른쪽 아래)의 점은 x가 격자 점 간격과 맞지 않는다. 20점이 되도록 y가 가장 큰 범례 점을 뺀다
    keep = [p for p in pts if not (p[1] > legend_y_min and legend_x_min < p[0] < legend_x_min + 400)]
    return keep


def grid_rows(img):
    a = np.asarray(img)
    h, w, _ = a.shape
    col = a[:, int(w * 0.405)].astype(int)  # 격자선이 지나는 열 (범례와 겹치지 않는 위쪽 행만 쓸 것)
    white = (col.sum(1) > 740)
    rows = []
    y = 0
    while y < h:
        if white[y]:
            y0 = y
            while y < h and white[y]:
                y += 1
            rows.append((y0 + y - 1) / 2)
        else:
            y += 1
    return rows


res = {}
# ---------------- 그림 3(a) (6쪽, 인덱스 5): 첫 이미지
im3a = page_images(5)[0]
for name, rgb in (("baseline", (228, 76, 52)), ("doremi", (52, 138, 189))):
    pts = blobs(im3a, rgb)
    pts = [p for p in pts if not (1150 < p[0] < 1400 and p[1] > 1100)]  # 범례
    res[("fig3a", name)] = pts
b = res[("fig3a", "baseline")]
d = res[("fig3a", "doremi")]
assert len(b) == 20 and len(d) == 20, (len(b), len(d))
# y 보정: 표 5의 200k 값
y_b, y_d = b[-1][1], d[-1][1]
scale = (y_b - y_d) / (26.56 - 20.03)
f3a = {
    "steps": [10000 * (i + 1) for i in range(20)],
    "baseline": [round(20.03 - (p[1] - y_b) / scale, 2) for p in b],
    "doremi": [round(26.56 - (p[1] - y_d) / scale, 2) for p in d],
    "px_per_point": scale,
}
# 교차 확인: 눈금 25 (격자선)
rows = grid_rows(im3a)
f3a["grid_rows_px"] = rows
f3a["grid_rows_as_values"] = [round(20.03 - (r - y_b) / scale, 2) for r in rows]
OUT = {"fig3a": f3a}

# ---------------- 그림 5 (9쪽, 인덱스 8): 네 이미지, 눈금 값은 그림을 보고 적음
imgs = page_images(8)
# (이미지 맨 위 테두리 행을 건너뛴 뒤 격자선 행 -> 눈금 값). 눈금 값은 그림의 y축 글자를 보고 적었다.
# 격자선 행 위치(px)는 흰 격자선 검출 결과를 눈으로 확인한 값이다(검출 열이 마커와 겹치면 틀어져 고정했다).
ticks = {"280M": ([71.0, 404.0, 738.0, 1071.5], [9, 8, 7, 6]), "510M": ([135.0, 513.0, 892.0], [9, 8, 7]),
         "760M": ([116.0, 475.0, 834.0], [12, 10, 8]), "1B": ([67.0, 414.0, 761.0, 1108.5], [14, 12, 10, 8])}
for (label, (rows, tv)), img in zip(ticks.items(), imgs):
    (v0, v1) = (tv[0], tv[-1])
    scale = (rows[-1] - rows[0]) / (v0 - v1)
    ser = {}
    for name, rgb in (("baseline", (228, 76, 52)), ("doremi", (52, 138, 189))):
        pts = blobs(img, rgb)
        w, h = img.size
        pts = [p for p in pts if not (p[1] > h * 0.60 and p[0] > w * 0.30)]  # 범례(오른쪽 아래)
        ser[name] = [round(v0 - (p[1] - rows[0]) / scale, 2) for p in pts]
    OUT["fig5_" + label] = {"steps": [10000 * (i + 1) for i in range(20)], **ser, "n_points": {k: len(v) for k, v in ser.items()}, "grid_rows_px": rows}

(ROOT / "analysis/fig_reads.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False))
for k, v in OUT.items():
    print(k, {kk: vv for kk, vv in v.items() if kk in ("baseline", "doremi", "n_points")})
