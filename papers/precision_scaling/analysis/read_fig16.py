"""논문 그림 16(원문 34쪽, 벡터)에서 읽는다: 가운데·오른쪽 패널의 FP 가중치 학습 점(Pw = 3, 4, 5, 6, 7, 8, 12비트)과 적합 곡선(99선분),
왼쪽 패널의 140개 실행의 (실제, 예측) 산점도. 보정은 패널의 눈금선 위치와 눈금 숫자로 한다.
결과: analysis/fig16_reads.json
실행(논문 폴더에서): PYTHONDONTWRITEBYTECODE=1 python3 analysis/read_fig16.py   (pymupdf)
"""
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
page = pymupdf.open(ROOT / "paper" / "paper.pdf")[33]
dr = page.get_drawings()


def ticks(horizontal, lo, hi, xlo=None, xhi=None):
    out = []
    for x in dr:
        r = x["rect"]
        if horizontal and abs(r.width - 1.0) < 0.05 and r.height < 0.01 and lo < r.y0 < hi and xlo < r.x0 < xhi:
            out.append(round(r.y0, 2))
        if not horizontal and abs(r.height - 1.0) < 0.05 and r.width < 0.01 and xlo < r.x0 < xhi and lo < r.y0 < hi:
            out.append(round(r.x0, 2))
    return sorted(out)


def lin(p0, v0, p1, v1):
    return lambda p: v0 + (p - p0) * (v1 - v0) / (p1 - p0)


# 보정: 눈금 숫자(위에서 아래로 / 왼쪽에서 오른쪽으로)와 눈금선 위치
Y2 = ticks(True, 100, 210, 252, 255)   # 가운데 패널 3.24..3.40(0.02 간격, 위가 3.40)
assert len(Y2) == 9, Y2
fy2 = lin(Y2[-1], 3.24, Y2[0], 3.40)
Y3 = ticks(True, 100, 210, 410, 413)   # 오른쪽 패널 3.90..4.05(0.05 간격)
assert len(Y3) == 4, Y3
fy3 = lin(Y3[-1], 3.90, Y3[0], 4.05)
Y1 = ticks(True, 90, 210, 94, 97)      # 왼쪽 패널 3.2..4.6(0.2 간격)
assert len(Y1) == 8, Y1
fy1 = lin(Y1[-1], 3.2, Y1[0], 4.6)
# x: 가운데·오른쪽은 Pw = 3..16(1 간격), 눈금선 위치 = 곡선 시작(260.1, 418.1)과 끝(374.2, 532.3)을 3과 16으로
fx2 = lin(260.07, 3, 374.23, 16)
fx3 = lin(418.15, 3, 532.32, 16)
X1 = ticks(False, 204, 206, 96, 224)
assert len(X1) >= 7, X1
fx1 = lin(X1[0], 3.2, X1[-1], 4.4)
out = {"center_N220M_D13.1B": {"points": [], "curve": []}, "right_N30M_D6.7B": {"points": [], "curve": []}, "left_scatter": []}
for x in dr:
    r = x["rect"]
    cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
    if abs(r.width - 2.7) < 0.1 and abs(r.height - 2.7) < 0.1 and x.get("fill") is not None:
        if 254 < cx < 380:
            out["center_N220M_D13.1B"]["points"].append((round(fx2(cx), 3), round(fy2(cy), 5)))
        elif cx > 410:
            out["right_N30M_D6.7B"]["points"].append((round(fx3(cx), 3), round(fy3(cy), 5)))
    elif x.get("fill") is None and len(x["items"]) == 99:
        pts = [x["items"][0][1]] + [it[2] for it in x["items"]]
        if cx < 400:
            out["center_N220M_D13.1B"]["curve"] = [(round(fx2(p.x), 3), round(fy2(p.y), 5)) for p in pts]
        else:
            out["right_N30M_D6.7B"]["curve"] = [(round(fx3(p.x), 3), round(fy3(p.y), 5)) for p in pts]
    elif abs(r.width - 1.9) < 0.1 and abs(r.height - 1.9) < 0.1 and x.get("fill") is not None and cx < 230 and cy < 210:
        out["left_scatter"].append((round(fx1(cx), 4), round(fy1(cy), 4)))
(ROOT / "analysis" / "fig16_reads.json").write_text(json.dumps(out, indent=1))
print({k: (len(v["points"]), len(v["curve"])) if isinstance(v, dict) else len(v) for k, v in out.items()})
print(out["center_N220M_D13.1B"]["points"], out["right_N30M_D6.7B"]["points"])
