"""원문 PDF(arXiv v5)의 정확도 히스토그램(그림 14 쪽 22의 24패널, 그림 5 쪽 8)에서 막대 높이를 읽어 문항 수로 복원한다.

각 패널에는 12개 구간(0.0, (0,0.1], ..., (0.9,1.0), 1.0)에 기반(청록)과 RL(분홍) 막대가 있다.
왼쪽 축(빈도 = 문항 수)의 눈금 글자에 직선을 맞춰 막대 높이를 문항 수로 읽는다(오른쪽 % 축은 쓰지 않는다).
검증: 막대 합이 N과 같은지, 막대가 정수에 얼마나 가까운지는 hist_analysis.py에서 본다.
결과는 digitize_hist_results.json. 실행: python -I analysis/digitize_hist.py (pymupdf, numpy)
"""
import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pymupdf

HERE = Path(__file__).parent
doc = pymupdf.open(HERE.parent / "paper" / "paper.pdf")
TEAL = (0.0, 0.502, 0.502)
PINK = (1.0, 0.42, 0.42)
BENCH = ["AIME24", "AMC23", "MATH500", "Minerva", "GSM8K", "Olympiad"]
MODELS = ["Qwen2.5-7B", "Qwen2.5-14B", "Qwen2.5-32B", "LLaMA-3.1-8B"]


def rc(c):
    return tuple(round(x, 3) for x in c)


def fit(pairs):
    """pairs=[(값, y)] 직선 y = a*v + b. 한 직선 위에 가장 많은 점을 두는 쌍을 골라 다시 맞춘다."""
    best = None
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            (v1, y1), (v2, y2) = pairs[i], pairs[j]
            if v1 == v2:
                continue
            a = (y2 - y1) / (v2 - v1)
            b = y1 - a * v1
            inl = [(v, y) for v, y in pairs if abs(a * v + b - y) < 0.6]
            if best is None or len(inl) > len(best):
                best = inl
    v, y = zip(*best)
    a, b = np.polyfit(v, y, 1)
    res = float(np.max(np.abs(a * np.array(v) + b - np.array(y))))
    return a, b, len(best), res


def read_page(pno, panels_expected):
    page = doc[pno - 1]
    words = []
    for w in page.get_text("words"):
        if re.fullmatch(r"\d+(\.\d+)?", w[4]):
            words.append((w[0], w[2], (w[1] + w[3]) / 2, float(w[4])))
    bg = []
    bars = {"base": [], "rl": []}
    for d in page.get_drawings():
        if d["fill"] is None:
            continue
        f = rc(d["fill"])
        r = d["rect"]
        if f == (1.0, 1.0, 1.0) and len(d["items"]) == 1 and d["items"][0][0] == "re" and r.width > 60 and r.height > 40:
            bg.append(r)
        elif f in (TEAL, PINK) and 2 < r.width < 9:
            bars["base" if f == TEAL else "rl"].append(r)
    bg = [r for r in bg if r.width < 130]
    if pno == 8:  # 그림 5: 쪽 밖에 잘린 흰 상자들이 함께 잡히므로 쪽 안에서 막대가 든 상자만 쓴다
        bg = [r for r in bg if r.y0 > 0 and r.x1 < page.rect.width and any(r.contains(b) for b in bars["base"])]
    if len(bg) != panels_expected:
        raise RuntimeError(("panels", pno, len(bg)))
    bg.sort(key=lambda r: (round(r.y0 / 50), r.x0))
    out = []
    for P in bg:
        # 막대는 바닥(패널 아래 변)에 붙어 있다. 범례의 작은 상자는 바닥에 붙지 않으므로 걸러진다
        base = sorted([r for r in bars["base"] if P.x0 - 1 < r.x0 and r.x1 < P.x1 + 1 and abs(r.y1 - P.y1) < 0.5], key=lambda r: r.x0)
        rl = sorted([r for r in bars["rl"] if P.x0 - 1 < r.x0 and r.x1 < P.x1 + 1 and abs(r.y1 - P.y1) < 0.5], key=lambda r: r.x0)
        # 왼쪽 눈금 글자는 오른쪽 끝이 패널 왼쪽 변 바로 옆, 오른쪽 눈금 글자는 왼쪽 끝이 패널 오른쪽 변 바로 옆에 있다
        left = [(v, y) for xa, xb, y, v in words if P.x0 - 8 < xb < P.x0 and P.y0 - 3 < y < P.y1 + 3]
        al, bl, nl, rl_res = fit(left)
        # 높이: 막대 위 y와 아래 y의 차를 눈금 기울기로 나눔
        def height(r, a, b):
            return float((r.y1 - r.y0) / -a)
        hb_l = [height(r, al, bl) for r in base]
        hr_l = [height(r, al, bl) for r in rl]
        out.append({
            "n_bars": [len(base), len(rl)],
            "left_ticks": nl, "left_res_pt": round(rl_res, 3), 
            "base_count": [round(x, 2) for x in hb_l], "rl_count": [round(x, 2) for x in hr_l],
            "bottom_y": round(float(P.y1), 2),
        })
    return out


res = {}
p14 = read_page(22, 24)
for i, p in enumerate(p14):
    bench, model = BENCH[i // 4], MODELS[i % 4]
    p.update({"bench": bench, "model": model})
    res[f"{bench}|{model}"] = p
# 그림 5: 쪽 8, 패널 하나(Minerva, Qwen2.5-7B)
p5 = read_page(8, 1)[0]
p5.update({"bench": "Minerva", "model": "Qwen2.5-7B"})
res["fig5"] = p5
json.dump(res, open(HERE / "digitize_hist_results.json", "w"), ensure_ascii=False, indent=1)
for k, p in res.items():
    print(k, p["n_bars"], p["left_ticks"], p["left_res_pt"],
          "sum", round(sum(p["base_count"]), 2), round(sum(p["rl_count"]), 2),
          "max_int_resid", round(max(abs(x - round(x)) for x in p["base_count"] + p["rl_count"]), 3))
