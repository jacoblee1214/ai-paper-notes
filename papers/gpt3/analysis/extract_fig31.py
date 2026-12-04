"""논문(arXiv v4) 그림 3.1(계산량 대 검증 손실)의 래스터 이미지에서 점을 읽는다.

실행: python3 -I extract_fig31.py ../paper/paper.pdf fig31_points.json
그림 3.1은 PDF 벡터가 아니라 2400x1800 PNG라서, 격자선(회색)으로 축을 보정하고 색으로 곡선을 분리한다.
  - x축 눈금: 세로 격자선 6개 = 1e-6, 1e-4, 1e-2, 1, 1e2, 1e4 PetaFLOP/s-day (로그)
  - y축 눈금: 가로 격자선 6개 = 6, 5, 4, 3, 2, 1.5 (로그. 간격 비가 로그와 일치함을 확인)
  - 점선(회색)은 논문이 그린 L = 2.57 C^-0.048 이다. 이 선을 읽어 보정이 맞는지 확인한다.
  - 학습 곡선(색)의 아래쪽 가장자리를 열마다 잡아 "모델 전체의 하한 곡선"으로 쓴다. 선 굵기가 약 12 px(0.005 dex)라
    가장자리에서 6 px를 빼 중심으로 보정하고 +-6 px(0.0026 dex)를 읽기 오차로 본다.
"""
import json
import sys

import numpy as np
import pymupdf
from PIL import Image


def clusters(idx):
    out, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= 2:
            cur.append(i)
        else:
            out.append(np.mean(cur))
            cur = [i]
    out.append(np.mean(cur))
    return out


def main(pdf, out_json, png="fig31.png"):
    doc = pymupdf.open(pdf)
    page = next(p for p in doc if "Figure 3.1:" in p.get_text() and p.get_images())
    xref = page.get_images()[0][0]
    pymupdf.Pixmap(doc, xref).save(png)
    im = np.array(Image.open(png).convert("RGB")).astype(int)
    mx, mn = im.max(2), im.min(2)
    sat = mx - mn
    nonwhite = im.sum(2) < 750
    gx = clusters([i for i, c in enumerate(nonwhite.sum(0)) if c > 1300 and 300 < i < 2000])
    gy = clusters([i for i, c in enumerate(nonwhite.sum(1)) if c > 1600])
    assert len(gx) == 6 and len(gy) == 6, (gx, gy)
    lx = np.array([-6, -4, -2, 0, 2, 4.0])
    ly = np.log10([6, 5, 4, 3, 2, 1.5])
    ax = np.polyfit(gx, lx, 1)
    ay = np.polyfit(gy, ly, 1)
    res_x = np.polyval(ax, gx) - lx
    res_y = np.polyval(ay, gy) - ly
    x0, x1, y0, y1 = int(gx[0]) + 6, int(gx[-1]) - 4, int(gy[0]) + 6, int(gy[-1]) - 4
    X = lambda px: np.polyval(ax, px)      # log10 C
    Y = lambda py: np.polyval(ay, py)      # log10 L

    # 점선(회색, 채도 낮음)
    gray = (sat < 12) & (mx < 190) & (mx > 40)
    gray[:, :x0] = False; gray[:, x1:] = False; gray[:y0, :] = False; gray[y1:, :] = False
    gray[1100:1450, 700:1450] = False  # 범례 상자
    gys, gxs = np.nonzero(gray)
    keep = np.abs(Y(gys) - (np.log10(2.57) - 0.048 * X(gxs))) < 0.06
    p_dash = np.polyfit(X(gxs[keep]), Y(gys[keep]), 1)

    # 색 곡선의 열별 하한(가장 낮은 손실 = 가장 큰 y px)
    col = sat > 50
    col[:, :x0] = False; col[:, x1:] = False; col[:y0, :] = False; col[y1:, :] = False
    pts = []
    for x in range(x0, x1, 2):
        ys = np.nonzero(col[:, x])[0]
        if len(ys):
            pts.append((float(X(x)), float(Y(ys.max() - 6)), float(Y(ys.min() + 6))))
    pts = np.array(pts)
    # 가장 오른쪽 곡선(175B, 노랑): 끝점
    yellow = (im[:, :, 0] > 200) & (im[:, :, 1] > 190) & (im[:, :, 2] < 130)
    yellow[:, :x0] = False; yellow[:, x1:] = False; yellow[:y0, :] = False; yellow[y1:, :] = False
    yy, yx = np.nonzero(yellow)
    end = int(np.argmax(yx))
    R = dict(
        page_index=page.number, image_px=[im.shape[1], im.shape[0]],
        grid_x_px=gx, grid_y_px=gy, calib_resid_x_dex=float(np.abs(res_x).max()), calib_resid_y_dex=float(np.abs(res_y).max()),
        dashed_fit=dict(slope=float(p_dash[0]), intercept_log10=float(p_dash[1]), a=float(10 ** p_dash[1]), n_px=int(keep.sum())),
        envelope=dict(cols=len(pts), logC=pts[:, 0].round(4).tolist(), logL_center=pts[:, 1].round(4).tolist(),
                      logL_upper=pts[:, 2].round(4).tolist()),
        end_175B=dict(logC=float(X(yx[end])), logL=float(Y(yy[end])), n_yellow_px=int(len(yx))),
    )
    json.dump(R, open(out_json, "w"), indent=1)
    print({k: R[k] for k in ("calib_resid_x_dex", "calib_resid_y_dex", "dashed_fit", "end_175B")})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "fig31.png")
