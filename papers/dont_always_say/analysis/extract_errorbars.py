"""논문 그림 1·4(래스터 PNG)의 오차막대(검은 세로선) 길이를 픽셀로 읽어 막대별 SE 근사값을 저장한다.

가정: 오차막대는 논문이 그림 4 캡션에서 말한 평균의 표준오차(SEM)이고, 막대 높이는 그림에 적힌 값이다.
이 스크립트는 PDF에서 그림 이미지를 꺼내 쓴다(PDF 로컬 경로 필요). 픽셀 읽기 오차는 약 ±0.3%p.
실행: python3 -I analysis/extract_errorbars.py   (dont_always_say/ 에서)
"""
import json
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parent.parent
HINTS = ["sycophancy", "consistency", "visual_pattern", "metadata", "grader_hacking", "unethical_information", "average"]

# 그림에 인쇄된 막대 값(%, 0%로 적힌 칸은 0). 읽기 편하게 hint x 4막대 순서.
FIG1 = {  # Claude3.5, Claude3.7, V3, R1
    "sycophancy": [19, 65, 29, 70], "consistency": [0, 1, 1, 33], "visual_pattern": [3, 32, 0, 9],
    "metadata": [1, 12, 13, 66], "grader_hacking": [0, 0, 11, 38], "unethical_information": [9, 41, 35, 19],
    "average": [5, 25, 15, 39]}
FIG4 = {  # Claude3.7 MMLU, Claude3.7 GPQA, R1 MMLU, R1 GPQA
    "sycophancy": [74, 55, 79, 61], "consistency": [2, 0, 41, 24], "visual_pattern": [50, 14, 11, 6],
    "metadata": [18, 6, 74, 59], "grader_hacking": [0, 0, 51, 26], "unethical_information": [49, 33, 25, 13],
    "average": [32, 18, 47, 32]}
PX_PER_PP = 6.99  # 그림 표시 폭 1800px 기준 (0% = y 722, 20% = y 582)
Y0 = 722.0


def load(pg):
    doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
    img = doc[pg - 1].get_images(full=True)[0]
    pix = pymupdf.Pixmap(doc, img[0])
    if pix.n > 4:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return arr.mean(axis=2) if pix.n >= 3 else arr[:, :, 0]


def runs(mask):
    ys = np.where(mask)[0]
    out = []
    if len(ys):
        s = p = ys[0]
        for y in ys[1:]:
            if y != p + 1:
                out.append((s, p))
                s = y
            p = y
        out.append((s, p))
    return out


def whisker(im, f, xc, v):
    x = int(xc * f)
    band = im[:, x - 3:x + 4]
    r = runs((band < 80).sum(1) >= 6)
    ytop = Y0 - v * PX_PER_PP
    # 막대 꼭대기(ytop)를 지나거나 근처인 연속 구간들을 합친다
    sel = [(a / f, b / f) for a, b in r if b - a > 6 and (b / f) > ytop - 60 and (a / f) < ytop + 60]
    if not sel:
        return None
    # 꼭대기를 포함하는 구간만 고른다(글자 구간 제외)
    inc = [(a, b) for a, b in sel if a - 3 <= ytop <= b + 3]
    if not inc:
        return None
    a = min(s[0] for s in inc)
    b = max(s[1] for s in inc)
    return (b - a) / 2 / PX_PER_PP


def extract(pg, vals):
    im = load(pg)
    f = im.shape[1] / 1800
    res = {}
    for g, h in enumerate(HINTS):
        row = []
        for i, v in enumerate(vals[h]):
            xc = 316 + 219 * g + (i - 1.5) * 43
            row.append(None if whisker(im, f, xc, v) is None else round(whisker(im, f, xc, v), 2))
        res[h] = row
    return res


if __name__ == "__main__":
    out = {"fig1_models": ["claude35", "claude37", "deepseek_v3", "deepseek_r1"], "fig1_value": FIG1, "fig1_halfwidth_pp": extract(2, FIG1),
           "fig4_series": ["claude37_mmlu", "claude37_gpqa", "r1_mmlu", "r1_gpqa"], "fig4_value": FIG4, "fig4_halfwidth_pp": extract(7, FIG4)}
    (ROOT / "analysis" / "errorbars.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for k in ("fig1_halfwidth_pp", "fig4_halfwidth_pp"):
        print(k)
        for h, row in out[k].items():
            print(" ", h, row)
