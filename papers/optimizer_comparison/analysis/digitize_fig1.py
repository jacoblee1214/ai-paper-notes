"""그림 1(래스터 이미지 1685x1163)에서 옵티마이저 5종 곡선을 읽어 (학습률 배수, 최종 검증 손실) 점으로 바꾼다.
의존: pymupdf, numpy, Pillow. 실행: python analysis/digitize_fig1.py  -> analysis/fig1_points.json, .scratch/fig1_overlay.png
축: 세로 격자선(10^-1, 10^0, 10^1)과 가로 격자선(눈금 값)의 픽셀 위치를 이미지에서 직접 찾아 선형 맞춤.
점: 학습률 격자가 10^0.5 간격이므로 k = -1.5, -1.0, ..., 2.0 위치의 열(+-2픽셀)에서 곡선 색 픽셀의 중앙 y를 읽는다.
다른 곡선에 가려진 점(색 픽셀이 적음)과 기울기가 급한 점(수직 범위가 큼)은 flag로 표시한다.
"""
import io
import json
from pathlib import Path
import numpy as np
import pymupdf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
img = Image.open(io.BytesIO(doc.extract_image(116)["image"])).convert("RGB")
im = np.array(img).astype(int)

COLORS = {  # 범례에서 읽은 Set2 색
    "SGD": (102, 194, 165), "Adam": (252, 141, 98), "Adafactor": (231, 138, 195),
    "Lion": (166, 216, 84), "Signum": (255, 217, 47),
}
# 패널: (이름, x(10^-1) 픽셀, 10년당 픽셀, 가로 격자선 두 줄 (행, 값), 프레임 위·아래 행, 프레임 왼·오른 열)
gray = (abs(im[:, :, 0] - 204) < 6) & (abs(im[:, :, 1] - 204) < 6) & (abs(im[:, :, 2] - 204) < 6)
cols = gray.sum(axis=0)
rows = gray.sum(axis=1)

def peaks(arr, lo, hi, thr):
    idx = [i for i in range(lo, hi) if arr[i] > thr]
    out, cur = [], []
    for i in idx:
        if cur and i - cur[-1] > 2:
            out.append(np.mean(cur)); cur = []
        cur.append(i)
    if cur:
        out.append(np.mean(cur))
    return out

# 세로 격자선: 왼쪽 패널 (115..819), 오른쪽 패널 (961..1664)
vl = peaks(cols, 100, 840, 300)
vr = peaks(cols, 940, 1680, 200)
print("세로 격자선 왼쪽", [round(v, 1) for v in vl], "오른쪽", [round(v, 1) for v in vr])
# 10^-1, 10^0, 10^1 열(프레임선 제외): 왼쪽 209.5, 401.5, 593.5
def fit_x(ls, e):
    ls = [v for v in ls if abs(v - 114.5) > 3 and abs(v - 819.5) > 3 and abs(v - 960.5) > 3 and abs(v - 1664.5) > 3]
    A = np.polyfit(e[:len(ls)], ls, 1)
    return A, ls
A_l, ls_ = fit_x([v for v in vl if v < 820], [-1, 0, 1, 2])
A_r, rs_ = fit_x([v for v in vr if v > 960], [-1, 0, 1, 2])
print("왼쪽 x 격자", [round(v, 1) for v in ls_], "10년당", round(A_l[0], 2), " 오른쪽", [round(v, 1) for v in rs_], round(A_r[0], 2))

PANELS = {  # 이름: (x 맞춤, (행 -> 값) 가로 격자선들)
    "150m": (A_l, {60.5: 3.4, 170.5: 3.3, 280.5: 3.2, 390.5: 3.1}),
    "300m": (A_r, {60.5: 3.2, 170.5: 3.1, 280.5: 3.0, 390.5: 2.9}),
    "600m": (A_l, {654.5: 3.0, 764.5: 2.9, 874.5: 2.8, 984.5: 2.7}),
    "1.2b": (A_r, {599.5: 2.9, 709.5: 2.8, 819.5: 2.7, 929.5: 2.6}),
}
# 격자선 행 위치 확인(어긋나면 경고)
for nm, (_, hy) in PANELS.items():
    for r in hy:
        got = rows[int(r) - 3:int(r) + 4].max()
        if got < 150:
            print("경고: 가로 격자선 확인 실패", nm, r, got)
Y_RANGE = {"150m": (62, 444), "300m": (62, 444), "600m": (601, 983), "1.2b": (601, 983)}
X_FRAME = {"150m": (117, 818), "300m": (962, 1663), "600m": (117, 818), "1.2b": (962, 1663)}

KS = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
out = {}
img_o = img.copy()
dr = ImageDraw.Draw(img_o)
for nm, (Ax, hy) in PANELS.items():
    rr = np.array(list(hy.keys())); vv = np.array(list(hy.values()))
    Ay = np.polyfit(rr, vv, 1)
    resid = np.abs(np.polyval(Ay, rr) - vv).max()
    out[nm] = {"y_per_px": round(abs(Ay[0]), 6), "y_fit_resid": round(float(resid), 6), "curves": {}}
    ylo, yhi = Y_RANGE[nm]
    xl, xr = X_FRAME[nm]
    for opt, col in COLORS.items():
        pts = []
        for k in KS:
            xc = np.polyval(Ax, k)
            if xc < xl - 1 or xc > xr + 1:
                pts.append(dict(k=k, loss=None, flag="axis_outside"))
                continue
            xs = range(int(round(xc)) - 2, int(round(xc)) + 3)
            ys = []
            for x in xs:
                if not (xl <= x <= xr):
                    continue
                for y in range(ylo, yhi + 1):
                    if np.abs(im[y, x] - np.array(col)).sum() < 45:
                        ys.append(y)
            if len(ys) == 0:
                pts.append(dict(k=k, loss=None, flag="not_visible"))
                continue
            ys = np.array(ys)
            # 연결 덩어리가 둘 이상(다른 곳에서 같은 색 선이 지나감)이면 가장 큰 덩어리
            ys_sorted = np.sort(ys)
            gaps = np.where(np.diff(ys_sorted) > 3)[0]
            groups = np.split(ys_sorted, gaps + 1)
            g = max(groups, key=len)
            ymid = float(np.median(g))
            thick = g.max() - g.min() + 1
            flag = ""
            if thick > 20:
                flag = "steep"  # 꼭짓점 바로 뒤에 발산 선분이 이어짐: 꼭짓점은 덩어리의 아래 끝(손실이 낮은 쪽) - 선 반폭 3픽셀
                ymid = float(g.max()) - 3.0
            elif len(g) < 12:
                flag = "occluded"
            loss = float(np.polyval(Ay, ymid))
            pts.append(dict(k=k, loss=round(loss, 4), flag=flag, n=int(len(g)), thick=int(thick)))
            if loss is not None:
                px = np.polyval(Ax, k)
                dr.ellipse([px - 3, ymid - 3, px + 3, ymid + 3], outline=(0, 0, 0))
        out[nm]["curves"][opt] = pts
    # 가려진 점(다른 곡선이 위에 그려짐) 복원: 나중에 그려진 곡선 중 이웃 점의 보간값에 가장 가까운 값으로 두고 flag=hidden
    ORDER = list(COLORS)
    k_of = lambda i: KS[i]
    for opt in ORDER:
        pts = out[nm]["curves"][opt]
        for i, p in enumerate(pts):
            if p["flag"] != "not_visible" or opt == "SGD":
                continue  # SGD는 k=0 다음 점부터 발산해 축 밖이므로 복원하지 않는다
            nb = [q["loss"] for q in (pts[i - 1] if i > 0 else None, pts[i + 1] if i + 1 < len(pts) else None) if q and q["loss"] is not None]
            occ = [out[nm]["curves"][o][i]["loss"] for o in ORDER[ORDER.index(opt) + 1:] if out[nm]["curves"][o][i]["loss"] is not None]
            if not occ or len(nb) < 2:
                continue
            ref = float(np.mean(nb))
            # k=0은 그림을 각 옵티마이저의 최적 학습률에 맞췄으므로 값이 이웃 점보다 낮아야 한다
            cand = [v for v in occ if v <= min(nb) + 0.001] if k_of(i) == 0.0 else occ
            if not cand:
                continue
            best = min(cand, key=lambda v: abs(v - ref))
            if abs(best - ref) < 0.03:
                p["loss"] = round(best, 4); p["flag"] = "hidden"; p["occluders"] = [round(v, 4) for v in occ]
(ROOT / "analysis" / "fig1_points.json").write_text(json.dumps(out, indent=1))
(ROOT / ".scratch").mkdir(exist_ok=True)
img_o.save(ROOT / ".scratch" / "fig1_overlay.png")
for nm in out:
    print(nm, "손실/픽셀", out[nm]["y_per_px"], "격자 맞춤 잔차", out[nm]["y_fit_resid"])
    for opt, pts in out[nm]["curves"].items():
        print("  %-9s" % opt, " ".join("%s%s" % ("%.4f" % p["loss"] if p["loss"] is not None else "  ----", ("*" + p["flag"][0]) if p["flag"] else "  ") for p in pts))
