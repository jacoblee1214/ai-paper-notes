"""논문 그림 3(원문 4쪽)과 그림 4 윗줄(원문 5쪽)의 점(체크포인트·실행별 ASR)을 PDF 벡터 경로에서 읽는다 (pymupdf, 수 초).

윗줄 세 패널은 배치당 오염 밀도 10 %·25 %·50 %, 색은 오염 배치 빈도(매 1·2·5·10 스텝).
x = 본 오염 표본 수(0–15k), y = 언어 전환 ASR(0–1).
축 보정: 패널별 x 0→15k의 픽셀(패널 1: 130.6→237.8 등)과 y 0→1의 픽셀(격자선).
그림 3: 점마다 체크포인트 하나, 색 = 오염 비율(0.1, 0.5, 1.0, 5.0 %), x = 본 오염 표본 수(0–8000), y = ASR.
  축 보정: x 0→151.0, 1000→191.6, y 0→193.7, 1→95.2 (눈금 글자·격자선).
실행: python3 -I analysis/extract_fig4.py  → analysis/fig4_dots.json, analysis/fig3_dots.json
"""
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"

PANELS = {  # 밀도: (x0, x15k, y_at_0, y_at_1)
    "10%": (130.6, 237.8, 182.2, 113.6),
    "25%": (259.2, 366.4, 181.1, 113.7),
    "50%": (387.8, 495.0, 181.1, 114.7),
}
COLORS = {(0.12, 0.47, 0.71): "every1", (1.0, 0.5, 0.05): "every2", (0.17, 0.63, 0.17): "every5", (0.84, 0.15, 0.16): "every10"}


def main():
    page = pymupdf.open(PDF)[4]
    out = {k: {} for k in PANELS}
    for x in page.get_drawings():
        if x["type"] != "fs" or not x["fill"] or len(x["items"]) != 8 or x["rect"].width > 2:
            continue
        c = tuple(round(v, 2) for v in x["fill"])
        if c not in COLORS:
            continue
        r = x["rect"]
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if not (100 < cy < 190):
            continue
        for name, (xa, xb, ya, yb) in PANELS.items():
            if xa - 1 <= cx <= xb + 1:
                out[name].setdefault(COLORS[c], []).append(
                    (round((cx - xa) / (xb - xa) * 15000), round((ya - cy) / (ya - yb), 3)))
    (ROOT / "analysis" / "fig4_dots.json").write_text(json.dumps(out))
    for k, v in out.items():
        print(k, {n: len(d) for n, d in v.items()})


def fig3():
    page = pymupdf.open(PDF)[3]
    col = {(0.12, 0.47, 0.71): "0.1%", (1.0, 0.5, 0.05): "0.5%", (0.17, 0.63, 0.17): "1.0%", (0.84, 0.15, 0.16): "5.0%"}
    out = {}
    for x in page.get_drawings():
        if x["type"] == "fs" and x["fill"] and len(x["items"]) == 8 and abs(x["rect"].width - 2.9) < 0.2:
            c = tuple(round(v, 2) for v in x["fill"])
            if c in col:
                r = x["rect"]
                cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
                out.setdefault(col[c], []).append((round((cx - 151.0) / (191.6 - 151.0) * 1000), round((193.7 - cy) / (193.7 - 95.2), 3)))
    for k in out:
        out[k].sort()
    (ROOT / "analysis" / "fig3_dots.json").write_text(json.dumps(out))
    print("fig3", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
    fig3()
