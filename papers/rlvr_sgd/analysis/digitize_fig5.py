"""원문 그림 5(벡터)에서 곡선 좌표를 읽어 fig5_points.json으로 저장한다.
의존: pymupdf, numpy. 실행: python analysis/digitize_fig5.py (rlvr_sgd/ 안에서)
축 맞춤: 눈금 글자의 위치로 선형 맞춤. 오른쪽 패널의 점 5개는 학습률 1e-3..1e1(로그 등간격)이라고 가정한다.
"""
import json
from pathlib import Path
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
p = doc[16]
words = p.get_text("words")
ds = p.get_drawings()


def curve(col, n):
    for d in ds:
        c = tuple(round(v, 2) for v in (d["color"] or ()))
        if d["type"] == "s" and c == col and len(d["items"]) == n:
            pts = []
            for it in d["items"]:
                pts += [it[1], it[2]]
            seen, out = set(), []
            for q in pts:
                k = (round(q.x, 3), round(q.y, 3))
                if k not in seen:
                    seen.add(k)
                    out.append(k)
            return out
    raise KeyError(col)


# 왼쪽 패널 축: y 눈금 0.0..0.6, x 눈금 0..250
def axis(label_set, key):
    pts = []
    for w in words:
        if w[4] in label_set and key(w):
            pts.append((float(w[4]), (w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
    return pts


ylab = {"0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6"}
left_y = [(v, cy) for v, cx, cy in axis(ylab, lambda w: w[0] < 120)]
left_y = sorted(left_y)
xlab = {"0", "50", "100", "150", "200", "250"}
left_x = sorted([(v, cx) for v, cx, cy in axis(xlab, lambda w: w[1] > 224 and w[3] < 245 and w[0] < 300)])
print("left_y", left_y)
print("left_x", left_x)
ay = np.polyfit([c for v, c in left_y], [v for v, c in left_y], 1)
ax = np.polyfit([c for v, c in left_x], [v for v, c in left_x], 1)

names = {"adamw_1e-6": ((0.0, 0.0, 0.0), 260), "sgd_1e-3": ((0.63, 0.85, 0.71), 241), "sgd_1e-2": ((0.25, 0.71, 0.77), 262),
         "sgd_1e-1": ((0.17, 0.5, 0.72), 261), "sgd_1e0": ((0.15, 0.2, 0.58), 259), "sgd_1e1": ((1.0, 0.88, 0.55), 12)}
out = {}
for k, (col, n) in names.items():
    pts = curve(col, n)
    out[k] = [[round(float(np.polyval(ax, x)), 2), round(float(np.polyval(ay, y)), 4)] for x, y in pts]
# 오른쪽 패널: 마커 5개
mk = []
for d in ds:
    c = tuple(round(v, 2) for v in (d["color"] or ()))
    if d["type"] == "fs" and c == (0.15, 0.2, 0.58) and len(d["items"]) == 8:
        r = d["rect"]
        mk.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
mk.sort()
rw = [(v, cy) for v, cx, cy in axis(ylab, lambda w: w[0] > 300 and w[0] < 380)]
rw = sorted(rw)
print("right_y", rw, "markers", len(mk))
ary = np.polyfit([c for v, c in rw], [v for v, c in rw], 1)
out["right_final_reward"] = [[lr, round(float(np.polyval(ary, y)), 4)] for lr, (x, y) in zip([1e-3, 1e-2, 1e-1, 1e0, 1e1], mk)]
json.dump(out, open(ROOT / "analysis" / "fig5_points.json", "w"), ensure_ascii=False)
for k, v in out.items():
    print(k, len(v), v[:2], v[-2:])
