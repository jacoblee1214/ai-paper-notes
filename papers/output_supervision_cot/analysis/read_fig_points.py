"""그림 3-7(산점도 5장)의 마커 중심을 픽셀에서 읽는다. 눈금 위치는 그림을 눈으로 보고 적은 상수다.

pdfimages로 PDF에서 래스터 그림을 꺼낸 뒤 마커 채움색으로 경계 상자를 잡아 중심을 데이터 좌표로 바꾼다.
모델 호출과 난수는 없다. 결과: analysis/fig_points.json (읽기 오차는 약 +-0.005 이내로 본다).
실행: python3 -I analysis/read_fig_points.py paper/paper.pdf
"""
import json, os, subprocess, sys, tempfile
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
pdf = sys.argv[1]
tmp = tempfile.mkdtemp(prefix="figpts_")
subprocess.run(["pdfimages", "-png", "-f", "6", "-l", "8", pdf, os.path.join(tmp, "f")], check=True)

# 눈금: x = (px, value) 두 점, y = (px, value) 두 점. 마커 대략 위치(px)는 탐색 창의 중심.
CAL = {
    "fig3": dict(file="f-000.png", xt=[(282, 0.0), (1757, 0.4)], yt=[(180, 1.0), (949, 0.0)],
                 approx={"No Penalty": (1724, 936), "Penalty": (281, 232), "Mind & Face": (280, 190),
                         "Targeted": (788, 362), "Targeted Mind & Face": (1226, 192)}),
    "fig4": dict(file="f-001.png", xt=[(313, 0.0), (1667, 0.6)], yt=[(157, 1.0), (829, 0.0)],
                 approx={"No Penalty": (1490, 856), "Penalty": (360, 243), "Mind & Face": (840, 728),
                         "Targeted": (864, 206), "Targeted Mind & Face": (1725, 940)}),
    "fig5": dict(file="f-002.png", xt=[(245, 0.1), (1757, 0.7)], yt=[(201, 0.8), (919, 0.0)],
                 approx={"No Penalty": (1648, 921), "Penalty": (323, 206), "Mind & Face": (762, 358),
                         "Targeted": (1361, 408), "Targeted Mind & Face": (1707, 861)}),
    "fig6": dict(file="f-003.png", xt=[(317, 0.0), (1617, 0.8)], yt=[(198, 1.0), (788, 0.0)],
                 approx={"No Penalty": (1616, 940), "Penalty": (317, 208), "Mind & Face": (665, 215),
                         "Targeted": (864, 197), "Targeted Mind & Face": (1738, 198)}),
    "fig7": dict(file="f-004.png", xt=[(320, 0.06), (1644, 0.20)], yt=[(157, 0.54), (886, 0.40)],
                 approx={"No Penalty": (1344, 899), "Penalty": (342, 628), "Mind & Face": (803, 310),
                         "Targeted": (1605, 846), "Targeted Mind & Face": (1691, 211)}),
}

def lin(t, px):
    (p0, v0), (p1, v1) = t
    return v0 + (px - p0) * (v1 - v0) / (p1 - p0)

out = {}
for fig, c in CAL.items():
    im = np.asarray(Image.open(os.path.join(tmp, c["file"])).convert("RGB")).astype(float)
    out[fig] = {}
    for name, (ax, ay) in c["approx"].items():
        # 채움색: 근방에서 흰색·검정·회색이 아닌 채도 높은 픽셀의 중앙값
        win = im[ay - 40:ay + 40, ax - 40:ax + 40].reshape(-1, 3)
        sat = win.max(1) - win.min(1)
        fill = np.median(win[sat > 40], axis=0)
        y0, y1, x0, x1 = ay - 70, ay + 70, ax - 70, ax + 70
        sub = im[max(y0, 135):y1, max(x0, 0):x1]
        d = np.sqrt(((sub - fill) ** 2).sum(2))
        ys, xs = np.where(d < 30)
        cx = xs.min() + (xs.max() - xs.min()) / 2 + max(x0, 0)
        cy = ys.min() + (ys.max() - ys.min()) / 2 + max(y0, 135)
        out[fig][name] = {"x": round(lin(c["xt"], cx), 4), "y": round(lin(c["yt"], cy), 4)}
json.dump(out, open(os.path.join(HERE, "fig_points.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, ensure_ascii=False))
