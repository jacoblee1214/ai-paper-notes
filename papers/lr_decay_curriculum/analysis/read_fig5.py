"""그림 5(a)(b)의 마커를 PDF 벡터에서 읽어 (종료 학습률, 평균 점수)로 바꾼다.
입력: paper/paper.pdf (arXiv v3). 출력: analysis/fig5_reads.json
눈금 보정: 축 눈금 글자의 중심, 검산: 표 1, 표 2의 값과 대조(03 절 참조).
"""
import json, math, os
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(HERE, "..", "paper", "paper.pdf")
COLS = {(0.19, 0.51, 0.74): "Uniform+WSD", (0.9, 0.33, 0.05): "Ascend+EMA",
        (0.19, 0.64, 0.33): "Uniform+EMA", (0.46, 0.42, 0.69): "Ascend+WSD"}

def main():
    doc = pymupdf.open(PDF)
    page = doc[8]
    words = page.get_text("words")
    def center(w): return ((w[0] + w[2]) / 2, (w[1] + w[3]) / 2)
    # 눈금 글자: 로그축은 '10' 뒤 지수 글자 위치로 보정, 세로축은 숫자 중심
    panels = {
        "a": dict(x_tick_px=[141.0, 203.85, 266.7], x_tick_exp=[-5, -4, -3],
                  y_ticks={48: 128.25, 49: 107.25, 50: 86.3, 51: 65.35}, xr=(130, 300)),
        "b": dict(x_tick_px=[333.55, 396.35, 459.2], x_tick_exp=[-5, -4, -3],
                  y_ticks={46: 130.85, 47: 111.15, 48: 91.5, 49: 71.8}, xr=(325, 495)),
    }
    out = {}
    pts = []
    for x in page.get_drawings():
        if x["type"] == "fs" and x.get("fill") is not None:
            k = tuple(round(v, 2) for v in x["fill"])
            r = x["rect"]
            if k in COLS and 55 < r.y0 < 140:
                pts.append((COLS[k], (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    for pn, cfg in panels.items():
        ex = cfg["x_tick_exp"]; px = cfg["x_tick_px"]
        sx = (px[2] - px[0]) / (ex[2] - ex[0])
        yv = sorted(cfg["y_ticks"].items()); (v0, y0), (v1, y1) = yv[0], yv[-1]
        sy = (y1 - y0) / (v1 - v0)
        series = {}
        for name, xx, yy in pts:
            if not (cfg["xr"][0] < xx < cfg["xr"][1]):
                continue
            # 범례 마커(세로 위치 y>=117 이고 가로가 범례 열)는 제외
            if yy > 117 and (xx in [] or True):
                if pn == "a" and (xx < 215 or 290 < xx < 300 and yy > 130):
                    pass
            lr = 10 ** (ex[0] + (xx - px[0]) / sx)
            val = v0 + (yy - y0) / sy
            series.setdefault(name, []).append((lr, val, xx, yy))
        out[pn] = series
    return out

if __name__ == "__main__":
    raw = main()
    # 범례 마커 제거: 점수가 축 범위 밖(a 47.9 이하, b 46.2 이하)이거나 범례 좌표 근처
    res = {}
    for pn, s in raw.items():
        res[pn] = {}
        for name, lst in s.items():
            keep = []
            for lr, val, xx, yy in lst:
                # 범례 마커: 범례 상자의 두 열 위치(세로 117 이상)
                legend = yy > 117 and ((pn == "a" and (143 < xx < 148 or 208 < xx < 213)) or
                                       (pn == "b" and (336 < xx < 340 or 400 < xx < 406)))
                if not legend:
                    keep.append((lr, val))
            res[pn][name] = sorted(keep)
    json.dump(res, open(os.path.join(HERE, "fig5_reads.json"), "w"), indent=1)
    for pn in res:
        for name, v in res[pn].items():
            print(pn, name, [(f"{a:.1e}", round(b, 2)) for a, b in v])
