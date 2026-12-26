"""그림 7(PaLM 상식 추론 5패널)의 파란(사고 사슬)·검정(표준) 곡선과 주황(선행 최고) 선을 PDF 벡터에서 읽어 표 4와 대조한다.

방법: 패널마다 세로 축선(검정 직선)의 x를 찾고, 같은 패널의 회색 눈금 y와 축 눈금 글자(숫자 단어)의 y를 짝지어 y -> 값 선형 변환을 만든 뒤
파란 선(점 3개: 8B, 62B, 540B)과 검정 선, 주황 선의 y를 값으로 바꾼다. 인쇄된 수치가 아니라 벡터 좌표에서 읽은 값이다(눈금 간격 이내의 판독 오차).
실행: python3 -I analysis/digitize_fig7.py   (pymupdf)  -> analysis/digitize_fig7.json
"""
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PAGE = 6  # 0-based, 원문 7쪽
PANELS = ["CSQA", "StrategyQA", "Date", "Sports", "SayCan"]
# 표 4의 PaLM 8B, 62B, 540B (표준, 사고 사슬)
TABLE4 = {
    "CSQA": ([19.8, 65.4, 78.1], [24.9, 68.1, 79.9]),
    "StrategyQA": ([55.6, 58.4, 68.6], [53.5, 63.4, 77.8]),
    "Date": ([12.9, 29.8, 49.0], [13.1, 44.7, 65.3]),
    "Sports": ([55.1, 72.1, 80.5], [75.2, 93.6, 95.4]),
    "SayCan": ([34.2, 65.8, 80.8], [40.0, 70.0, 91.7]),
}


def main():
    doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
    page = doc[PAGE]
    dr = [d for d in page.get_drawings() if d["rect"].y0 > 520 and d["rect"].y1 < 610]
    words = [w for w in page.get_text("words") if 520 < w[1] < 610]
    # 세로 축선: 검정, 폭 0, 높이 > 50
    axes = sorted(
        {round(d["rect"].x0, 1) for d in dr if d["color"] == (0.0, 0.0, 0.0) and d["rect"].width < 0.5 and d["rect"].height > 50}
    )
    axes = axes[:5]
    out = {}
    for name, x0 in zip(PANELS, axes):
        ticks = []
        for d in dr:
            if d["color"] and abs(d["color"][0] - 0.5) < 0.01 and d["rect"].width < 4 and d["rect"].height > 30 and abs(d["rect"].x0 - x0) < 4:
                ticks = sorted({round(it[1].y, 1) for it in d["items"] if it[0] == "l"} | {round(it[2].y, 1) for it in d["items"] if it[0] == "l"})
        labels = [(w[1] + w[3]) / 2 for w in words if w[2] < x0 - 1 and w[2] > x0 - 25 and w[4].isdigit()]
        vals = {}
        for w in words:
            if w[2] < x0 - 1 and w[2] > x0 - 25 and w[4].isdigit():
                vals[(w[1] + w[3]) / 2] = float(w[4])
        # 눈금 y와 글자 y를 가까운 것끼리 짝지음
        pairs = []
        for ty in ticks:
            ly = min(vals, key=lambda v: abs(v - ty))
            if abs(ly - ty) < 4:
                pairs.append((ty, vals[ly]))
        (y1, v1), (y2, v2) = pairs[0], pairs[-1]
        slope = (v2 - v1) / (y2 - y1)
        to_val = lambda y: v1 + (y - y1) * slope

        def line_pts(color):
            for d in dr:
                if d["color"] and all(abs(a - b) < 0.02 for a, b in zip(d["color"], color)) and abs(d["rect"].x0 - x0) < 6 and d["rect"].width > 20 and d["rect"].height > 1:
                    pts = [it[1].y for it in d["items"] if it[0] == "l"] + [d["items"][-1][2].y]
                    if len(pts) >= 2:
                        return pts
            return None

        blue = line_pts((0.0, 0.0, 1.0))
        black = line_pts((0.0, 0.0, 0.0))
        orange = None
        green = None
        for d in dr:
            if d["color"] and abs(d["color"][0] - 1.0) < 0.02 and abs(d["color"][1] - 0.5) < 0.02 and abs(d["rect"].x0 - x0) < 6 and d["rect"].width > 20 and d["rect"].height < 1:
                orange = to_val(d["rect"].y0)
            if d["color"] and abs(d["color"][0]) < 0.02 and abs(d["color"][1] - 0.45) < 0.02 and abs(d["rect"].x0 - x0) < 6 and d["rect"].width > 20 and d["rect"].height < 1:
                green = to_val(d["rect"].y0)
        cot = [round(to_val(y), 1) for y in (blue or [])]
        # 선분 [p0,p1],[p1,p2]로 저장되므로 중복 제거
        def dedupe(ys):
            o = []
            for y in ys:
                if not o or abs(o[-1] - y) > 0.01:
                    o.append(y)
            return o
        cot = [round(to_val(y), 1) for y in dedupe(blue or [])]
        std = [round(to_val(y), 1) for y in dedupe(black or [])]
        t_std, t_cot = TABLE4[name]
        out[name] = {
            "ticks_pairs": pairs,
            "read_cot": cot,
            "read_std": std,
            "table4_cot": t_cot,
            "table4_std": t_std,
            "prior_best_line": None if orange is None else round(orange, 1),
            "human_line": None if green is None else round(green, 1),
            "max_abs_diff_cot": round(max(abs(a - b) for a, b in zip(cot, t_cot)), 2) if len(cot) == 3 else None,
            "max_abs_diff_std": round(max(abs(a - b) for a, b in zip(std, t_std)), 2) if len(std) == 3 else None,
        }
    (ROOT / "analysis" / "digitize_fig7.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, v["read_cot"], v["read_std"], v["table4_std"], "prior", v["prior_best_line"], "human", v["human_line"], v["max_abs_diff_cot"], v["max_abs_diff_std"])


if __name__ == "__main__":
    main()
