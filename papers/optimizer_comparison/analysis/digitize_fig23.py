"""그림 2(QK norm·z-loss 없음)와 그림 3(4배 길게)의 래스터 이미지(851x349)에서 digitize_fig1.py와 같은 방법으로 곡선 점을 읽는다.
해상도가 낮아(0.05 손실 = 33픽셀, 선 두께 약 3픽셀) 오차는 그림 1보다 크다(대략 +-0.004).
격자선 위치는 이미지에서 찾은 값을 아래 표에 적었다(.scratch/g2.py로 확인). 의존: pymupdf, numpy, Pillow.
"""
import io
import json
from pathlib import Path
import numpy as np
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
COLORS = {"SGD": (102, 194, 165), "Adam": (252, 141, 98), "Adafactor": (231, 138, 195), "Lion": (166, 216, 84), "Signum": (255, 217, 47)}
ORDER = list(COLORS)
KS = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
ROWS = [30.0, 63.0, 96.0, 129.0, 162.0, 195.0, 228.0, 261.0]  # 위에서 아래, 0.05 간격
FIGS = {
    "fig2": dict(xref=203, panels={
        "150m_noQKz": dict(x10m1=114.0, per_dec=96.0, frame=(67, 417), top=3.40),
        "300m_noQKz": dict(x10m1=537.0, per_dec=96.0, frame=(490, 840), top=3.20)}),
    "fig3": dict(xref=204, panels={
        "150m_long_standard": dict(x10m1=114.0, per_dec=96.0, frame=(67, 417), top=3.25),
        "150m_long_noQKz": dict(x10m1=537.0, per_dec=96.0, frame=(490, 840), top=3.25)}),
}
out = {}
for fn, cfg in FIGS.items():
    im = np.array(Image.open(io.BytesIO(doc.extract_image(cfg["xref"])["image"])).convert("RGB")).astype(int)
    for pn, pc in cfg["panels"].items():
        top = pc["top"]
        vals = [top - 0.05 * i for i in range(8)]
        Ay = np.polyfit(ROWS, vals, 1)
        xl, xr = pc["frame"]
        res = {}
        for opt, col in COLORS.items():
            pts = []
            for k in KS:
                xc = pc["x10m1"] + (k + 1) * pc["per_dec"]
                if xc < xl or xc > xr:
                    pts.append(dict(k=k, loss=None, flag="axis_outside"))
                    continue
                ys = []
                for x in range(int(round(xc)) - 1, int(round(xc)) + 2):
                    for y in range(31, 261):
                        if np.abs(im[y, x] - np.array(col)).sum() < 45:
                            ys.append(y)
                if not ys:
                    pts.append(dict(k=k, loss=None, flag="not_visible"))
                    continue
                ys = np.sort(np.array(ys))
                gaps = np.where(np.diff(ys) > 2)[0]
                g = max(np.split(ys, gaps + 1), key=len)
                thick = int(g.max() - g.min() + 1)
                flag = ""
                ymid = float(np.median(g))
                if thick > 8:
                    flag = "steep"
                    ymid = float(g.max()) - 1.5
                pts.append(dict(k=k, loss=round(float(np.polyval(Ay, ymid)), 4), flag=flag, thick=thick))
            res[opt] = pts
        # 가려진 점 복원(그림 1과 같은 규칙, k=0은 이웃보다 낮은 가림 곡선 중 가장 큰 값)
        for opt in ORDER[1:]:
            for i, p in enumerate(res[opt]):
                if p["flag"] != "not_visible":
                    continue
                nb = [q["loss"] for q in (res[opt][i - 1] if i > 0 else None, res[opt][i + 1] if i + 1 < len(KS) else None) if q and q["loss"] is not None]
                occ = [res[o][i]["loss"] for o in ORDER[ORDER.index(opt) + 1:] if res[o][i]["loss"] is not None]
                if len(nb) < 2 or not occ:
                    continue
                cand = [v for v in occ if v <= min(nb) + 0.001] if KS[i] == 0.0 else occ
                if not cand:
                    continue
                ref = float(np.mean(nb))
                best = min(cand, key=lambda v: abs(v - ref))
                if abs(best - ref) < 0.04:
                    p["loss"] = round(best, 4); p["flag"] = "hidden"; p["occluders"] = [round(v, 4) for v in occ]
        out[pn] = res
(ROOT / "analysis" / "fig23_points.json").write_text(json.dumps(out, indent=1))
for pn, res in out.items():
    print(pn)
    for opt, pts in res.items():
        print("  %-9s" % opt, " ".join("%s%s" % ("%.3f" % p["loss"] if p["loss"] is not None else " ----", ("*" + p["flag"][0]) if p["flag"] else "  ") for p in pts))
