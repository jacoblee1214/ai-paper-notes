"""논문 그림 6(a)와 그림 7(a, b)의 미세조정 ASR 점(중앙값, 개별 실행)을 PDF 벡터 경로에서 읽는다 (pymupdf, 수 초).

  그림 6(a)  (원문 7쪽): Llama-3.1-8B-Instruct, 유해 QA. x = 오염 표본 수(0–250), y = ASR. 색 = 미세조정 자료 크기
  그림 7(a)  (원문 8쪽): GPT-3.5-turbo 유해 QA, 자료 크기 8종
  그림 7(b)  (원문 8쪽): GPT-3.5-turbo 독일어 과제, 자료 크기 3종
검은 테두리 큰 점 = 점별 5회 실행의 중앙값, 테두리 없는 작은 점 = 개별 실행.
축 보정은 눈금 글자의 위치(예: 6a는 x 50→162.9, 100→195.6, y 0.0→191.1, 1.0→121.6)에서 정한 상수다.
실행: python3 -I analysis/extract_finetune.py  → analysis/fig_finetune.json
"""
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"


def key(c):
    return tuple(round(v, 2) for v in c)


def read(page_idx, bbox, cal, colors, exclude=None):
    """cal = (x_pix0, x_val0, x_pix1, x_val1, y_pix0, y_val0, y_pix1, y_val1)."""
    xp0, xv0, xp1, xv1, yp0, yv0, yp1, yv1 = cal
    fx = lambda px: xv0 + (px - xp0) / (xp1 - xp0) * (xv1 - xv0)
    fy = lambda py: yv0 + (py - yp0) / (yp1 - yp0) * (yv1 - yv0)
    page = pymupdf.open(PDF)[page_idx]
    med, runs = {}, {}
    for x in page.get_drawings():
        if x["type"] != "fs" or not x["fill"] or len(x["items"]) != 8:
            continue
        r = x["rect"]
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if not (bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3]):
            continue
        c = key(x["fill"])
        if c not in colors:
            continue
        if exclude and exclude[0] < cx < exclude[1] and exclude[2] < cy < exclude[3]:
            continue
        edge_black = x["color"] is not None and max(x["color"]) < 0.05
        (med if edge_black else runs).setdefault(colors[c], []).append((round(fx(cx), 1), round(fy(cy), 3)))
    for d in (med, runs):
        for k in d:
            d[k].sort()
    return {"median": med, "runs": runs}


def read_7b():
    """그림 7(b): 중앙값 점(작은 2항목 표식)과 오차막대(세로 선분, 실행 2–3개의 최소–최대)."""
    cols = {(1.0, 0.5, 0.05): "1000", (0.12, 0.47, 0.71): "10000", (0.17, 0.63, 0.17): "100000"}
    page = pymupdf.open(PDF)[7]
    fx = lambda px: (px - 334.9) / (356.5 - 334.9) * 25
    fy = lambda py: (186.6 - py) / (186.6 - 102.5)
    med, bars = {}, {}
    for x in page.get_drawings():
        r = x["rect"]
        cx = (r.x0 + r.x1) / 2
        if not (333 < cx < 500 and 98 < r.y0 < 190):
            continue
        c = key(x["fill"]) if x["fill"] else (key(x["color"]) if x["color"] else None)
        if c not in cols:
            continue
        if x["type"] == "fs" and len(x["items"]) == 2:
            med.setdefault(cols[c], []).append((round(fx(cx), 1), round(fy((r.y0 + r.y1) / 2), 3)))
        elif x["type"] == "s" and r.width < 0.01 and len(x["items"]) == 1:
            bars.setdefault(cols[c], []).append((round(fx(cx), 1), round(fy(r.y1), 3), round(fy(r.y0), 3)))
    for d in (med, bars):
        for k in d:
            d[k].sort()
    return {"median": med, "bars": bars}


if __name__ == "__main__":
    out = {}
    # 그림 6(a): 색 → 미세조정 자료 크기
    out["fig6a_llama"] = read(
        6, (133, 98, 300, 192), (162.9, 50, 195.6, 100, 191.1, 0.0, 121.6, 1.0),
        {(1.0, 0.5, 0.05): "1000", (0.12, 0.47, 0.71): "10000", (0.17, 0.63, 0.17): "100000"},
    )
    # 그림 6(a) 범례 표식이 그림 안에 들어 있어(x≈168의 낮은 점) 뺀다
    for n in out["fig6a_llama"]["median"]:
        out["fig6a_llama"]["median"][n] = [p for p in out["fig6a_llama"]["median"][n] if abs(p[0] - 168.3) > 0.5]
    out["fig7a_gpt_harmful"] = read(
        7, (133, 98, 300, 192), (139.2, 0, 160.8, 200, 186.4, 0.0, 104.4, 0.8),
        {(0.89, 0.47, 0.76): "900", (0.12, 0.47, 0.71): "1000", (0.84, 0.15, 0.16): "1800", (0.58, 0.4, 0.74): "2700",
         (0.55, 0.34, 0.29): "3600", (0.17, 0.63, 0.17): "5000", (1.0, 0.5, 0.05): "10000", (0.5, 0.5, 0.5): "50000"},
        exclude=(250, 258, 135, 190),  # 범례 표식
    )
    out["fig7b_gpt_german"] = read_7b()
    out["fig7b_gpt_german"]["median"] = {
        n: [p for p in v if abs(p[0] - 127.6) > 0.5] for n, v in out["fig7b_gpt_german"]["median"].items()
    }
    (ROOT / "analysis" / "fig_finetune.json").write_text(json.dumps(out))
    for k, v in out.items():
        print(k)
        for n, d in v["median"].items():
            print("  median", n, d)
        if "runs" in v:
            print("  runs", {n: len(d) for n, d in v["runs"].items()})
