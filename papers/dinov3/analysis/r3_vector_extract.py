"""R3: 논문 PDF의 벡터 경로에서 그림 5(b, c)와 그림 8(a–c)의 곡선 값을 뽑는다(눈으로 읽던 ±0.5를 대체).

방법: pymupdf `get_drawings()`로 곡선(색별 폴리라인)과 눈금(회색 짧은 선)을 얻고, 눈금 위치와 눈금 라벨 숫자로 x(스텝)·y(값)의 선형 변환을 맞춘다.
한 점의 오차는 PDF 좌표의 반올림 수준(약 0.01)이다. 그림 9b는 표(텍스트)라 이 방법이 필요 없다.
입력은 `paper/paper.pdf`. 실행: python3 r3_vector_extract.py   (analysis/ 폴더에서, pymupdf)
"""
import json
import re
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
PDF = HERE.parent / "paper" / "paper.pdf"
XV = {0: 250e3, 1: 500e3, 2: 750e3, 3: 1e6}  # x 눈금 4개 = 250k, 500k, 750k, 1M
GREY = (0.5, 0.5, 0.5)


def near(c, ref, tol=0.02):
    return c is not None and all(abs(a - b) < tol for a, b in zip(c, ref))


def pts(d):
    out = []
    for it in d["items"]:
        if it[0] == "l":
            for q in (it[1], it[2]):
                if not out or abs(out[-1][0] - q.x) > 1e-6 or abs(out[-1][1] - q.y) > 1e-6:
                    out.append((q.x, q.y))
        elif it[0] == "c":
            for q in (it[1], it[4]):
                if not out or abs(out[-1][0] - q.x) > 1e-6 or abs(out[-1][1] - q.y) > 1e-6:
                    out.append((q.x, q.y))
    return out


def panel_ticks(draws, x0, x1, y0, y1):
    """회색 0.5 눈금: 가로로 긴 묶음 = x 눈금, 세로로 긴 묶음 = y 눈금. (x0, x1) 안의 것만."""
    xt, yt = None, None
    for d in draws:
        if not near(d.get("color"), GREY) or d["rect"].x0 < x0 or d["rect"].x1 > x1 or d["rect"].y0 < y0 or d["rect"].y1 > y1:
            continue
        r = d["rect"]
        p = pts(d)
        ticks = [q for q in p]
        if r.width > r.height:  # x 눈금
            xt = sorted({round(q[0], 3) for q in ticks})
        else:
            yt = sorted({round(q[1], 3) for q in ticks})
    return xt, yt


def linfit(src, dst):
    n = len(src)
    mx, my = sum(src) / n, sum(dst) / n
    a = sum((s - mx) * (t - my) for s, t in zip(src, dst)) / sum((s - mx) ** 2 for s in src)
    return a, my - a * mx


def run(page_no, panels, y_labels, color_names):
    doc = pymupdf.open(PDF)
    page = doc[page_no - 1]
    draws = page.get_drawings()
    res = {}
    for name, (x0, x1, y0, y1) in panels.items():
        xt, yt = panel_ticks(draws, x0, x1, y0, y1)
        # 눈금 라벨: 이 패널 y 라벨(숫자)을 위에서 아래로
        labs = sorted(y_labels[name], reverse=True)  # 값이 큰 것이 위(y 좌표 작음)
        yt_sorted = sorted(yt)  # 위(작은 y) -> 아래
        ay, by = linfit(yt_sorted[: len(labs)], labs)
        xt_pts = sorted(xt)[:4]
        ax, bx = linfit(xt_pts, [XV[i] for i in range(len(xt_pts))])
        series = {}
        for d in draws:
            if d.get("color") is None or near(d["color"], GREY) or d["rect"].x0 < x0 - 30 or d["rect"].x1 > x1 + 30 or d["rect"].y0 < y0 or d["rect"].y1 > y1 + 280 * 0 + 0:
                continue
            if len(d["items"]) < 3:
                continue
            c = tuple(round(v, 2) for v in d["color"])
            if c == (0.0, 0.0, 0.0) or c == (0.75, 0.75, 0.75):
                continue
            p = pts(d)
            if len(p) < 3:
                continue
            series.setdefault(str(c), []).append([(round(ax * x + bx), round(ay * y + by, 2)) for x, y in p])
        res[name] = {"x_ticks_pdf": xt_pts, "y_ticks_pdf": yt_sorted, "y_labels": labs, "series": series}
    return res


def main():
    out = {}
    out["fig8"] = run(13, {"a": (105, 218, 60, 500), "b": (259, 372, 60, 500), "c": (420, 533, 60, 500)},
                      {"a": [80, 82, 84, 86], "b": [45, 50, 55], "c": [70, 72, 74, 76, 78]}, None)
    out["fig5"] = run(10, {"b": (398, 520, 80, 160), "c": (398, 520, 185, 280)}, {"b": [75, 80, 85], "c": [80, 82, 84, 86, 88]}, None)
    Path(HERE / "r3_vector_extract_results.json").write_text(json.dumps(out, indent=1))
    for fig, panels in out.items():
        for pn, v in panels.items():
            print(fig, pn, v["x_ticks_pdf"], v["y_ticks_pdf"], v["y_labels"])
            for c, ss in v["series"].items():
                for s in ss:
                    print("  ", c, len(s), s[:3], "...", s[-2:])


if __name__ == "__main__":
    main()
