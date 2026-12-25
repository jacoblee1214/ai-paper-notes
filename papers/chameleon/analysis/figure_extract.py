"""논문 그림 5·6(p.6–7)의 학습 곡선을 PDF 벡터에서 읽어 figure_curves.json에 저장한다.

x축은 단계 눈금 글자(0k, 5k ...)의 가운데 x좌표로, y축은 숫자 눈금 글자의 세로 가운데로 보정한다(선형 눈금).
y 눈금 글자는 반올림돼 있다(3.4, 3.5, 3.5 ...). 간격이 균등하므로 첫·끝 눈금(3.4, 3.7)만 쓰고 가운데를 보간한다.
곡선은 색으로 구분하고 범례 표식(짧은 선분)의 색과 맞춘다. 판독 오차는 눈금 글자 가운데 오차(약 0.5pt)로,
x로 약 100–250 단계, y로 약 0.002–0.05(패널마다 다름)다.
필요: paper/paper.pdf (arXiv:2405.09818 v2), PyMuPDF.   실행: python3 -I figure_extract.py
"""
import json
from pathlib import Path

import fitz

fitz.TOOLS.mupdf_display_errors(False)
HERE = Path(__file__).resolve().parent
doc = fitz.open(HERE.parent / "paper" / "paper.pdf")

# 패널: (페이지 index, 이름, x 눈금(글자→단계), y 보정(두 점 [px, 값]), 곡선 색 → 라벨)
# y 보정은 눈금 글자 위치를 읽어 아래 두 점(최저·최고 눈금)으로 한다.
PANELS = [
    (5, "fig5a_output_norm", (80, 215), [(158.0, 0.0), (69.9, 35.0)],
     {(0.89, 0.76, 0.37): "w/ QK-norm and dropout", (0.79, 0.55, 0.27): "w/o dropout", (0.49, 0.69, 0.78): "w/o QK-norm or dropout"}),
    (5, "fig5b_loss_qknorm", (250, 380), [(152.5, 3.40), (69.8, 3.70)],
     {(0.25, 0.28, 0.35): "w/o QK-norm", (0.71, 0.35, 0.57): "w/ QK-norm"}),
    (5, "fig5c_loss_dropout", (413, 545), [(157.7, 3.4), (68.0, 3.9)],
     {(0.56, 0.66, 0.34): "w/o dropout", (0.71, 0.35, 0.57): "w/ dropout"}),
    (6, "fig6a_loss_7b_34b", (85, 225), [(149.0, 2.8), (75.4, 3.2)],
     {(0.89, 0.71, 0.35): "7b", (0.82, 0.52, 0.27): "34b"}),
    (6, "fig6b_loss_no_imggen", (250, 380), [(143.4, 0.95), (68.4, 1.15)],
     {(0.67, 0.26, 0.55): "7B w/o image generation"}),
    (6, "fig6c_loss_34b_norm_reorder", (410, 545), [(151.8, 3.5), (68.5, 6.0)],
     {(0.29, 0.31, 0.39): "w/o norm reordering", (0.53, 0.73, 0.8): "w/ norm reordering"}),
]


def xcal(page, xlo, xhi):
    t = {}
    for w in page.get_text("words"):
        s = w[4]
        cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
        if s.endswith("k") and s[:-1].isdigit() and xlo - 5 <= cx <= xhi + 5 and 150 < cy < 170:
            t[int(s[:-1]) * 1000] = cx
    ks = sorted(t)
    return t[ks[0]], ks[0], t[ks[-1]], ks[-1]


out = {}
for pn, name, (xlo, xhi), (ya, yb), cols in PANELS:
    page = doc[pn]
    px0, s0, px1, s1 = xcal(page, xlo, xhi)
    fx = lambda px: s0 + (px - px0) * (s1 - s0) / (px1 - px0)
    fy = lambda py: ya[1] + (py - ya[0]) * (yb[1] - ya[1]) / (yb[0] - ya[0])
    curves = {}
    for d in page.get_drawings():
        c = tuple(round(v, 2) for v in (d.get("color") or ()))
        if c in cols and len(d["items"]) > 20 and xlo - 10 <= d["rect"].x0 and d["rect"].x1 <= xhi + 30:
            pts = []
            for it in d["items"]:
                if it[0] == "l":
                    pts += [it[1], it[2]]
            # 이어진 선분의 중복 끝점 제거
            seq = [pts[0]]
            for p in pts[1:]:
                if (p.x, p.y) != (seq[-1].x, seq[-1].y):
                    seq.append(p)
            curves[cols[c]] = [[round(fx(p.x)), round(fy(p.y), 4)] for p in seq]
    out[name] = curves
    print(name, {k: len(v) for k, v in curves.items()}, "x0=%.1f x1=%.1f" % (px0, px1))
(HERE / "figure_curves.json").write_text(json.dumps(out))
