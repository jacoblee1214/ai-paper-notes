"""그림 2의 성공률 곡선을 PDF 벡터 좌표에서 읽어 식 1의 AUV를 다시 계산한다(눈 읽기 대신).
입력: ../paper/paper.pdf 3쪽. 눈금선 좌표로 보정한다. 실행: python3 -I analysis/extract_fig2.py (pymupdf 필요)"""
import json
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
page = pymupdf.open(ROOT / "paper" / "paper.pdf")[2]
BLUE = (0.424, 0.580, 0.718); RED = (0.918, 0.478, 0.443)

def grid_y(rect_x0=91.8, y_lo=370, y_hi=505):
    ys = set()
    for d in page.get_drawings():
        if d["type"] == "s" and len(d["items"]) == 1 and d["items"][0][0] == "l":
            p, q = d["items"][0][1], d["items"][0][2]
            if abs(p.y - q.y) < 1e-6 and abs(p.x - 91.864) < 0.1 and y_lo < p.y < y_hi:
                ys.add(round(p.y, 3))
    return sorted(ys)

def curves():
    out = []
    for d in page.get_drawings():
        if d["type"] == "s" and len(d["items"]) in (59, 30) and d.get("fill") is None:
            pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
            out.append((tuple(round(c, 3) for c in d["color"]), [(p.x, p.y) for p in pts]))
    return out

gy = grid_y()
# 패널 (a) 알프월드: 눈금 0.0 -> 430.644, 0.8 -> 374.165. 패널 (b) 프로즌레이크: 0.1 -> 493.673, 0.7 -> 444.818
a_y0, a_y1 = 430.644, 374.165
b_y01, b_y07 = 493.673, 444.818
assert any(abs(g - a_y0) < 0.01 for g in gy) and any(abs(g - a_y1) < 0.01 for g in gy)
assert any(abs(g - b_y01) < 0.01 for g in gy) and any(abs(g - b_y07) < 0.01 for g in gy)
def val_a(y): return (a_y0 - y) / (a_y0 - a_y1) * 0.8
def val_b(y): return 0.1 + (b_y01 - y) / (b_y01 - b_y07) * 0.6

def auv(P, tmax):  # P[0..tmax], 식 1
    return sum((P[t] + P[t + 1]) / 2 for t in range(tmax)) / tmax

res = {}
curve_dump = {}
for color, pts in curves():
    name_color = "파랑" if max(abs(a - b) for a, b in zip(color, BLUE)) < 0.01 else "빨강"
    if len(pts) == 60:   # 알프월드 턴 1..60, P_0 = 0
        P = [0.0] + [val_a(y) for _, y in pts]
        curve_dump[f"AlfWorld {name_color}"] = [round(v, 4) for v in P]
        res[f"AlfWorld {name_color}"] = {"final_SR": round(P[-1], 4), "AUV": round(auv(P, 60), 4), "points": 60}
    else:                # 프로즌레이크 턴 0..30
        P = [val_b(y) for _, y in pts]
        curve_dump[f"FrozenLake {name_color}"] = [round(v, 4) for v in P]
        res[f"FrozenLake {name_color}"] = {"P0": round(P[0], 4), "final_SR": round(P[-1], 4), "AUV": round(auv(P, 30), 4), "points": 31}
res["논문 인쇄값"] = {"AlfWorld Gemini 2.5 Pro": [0.807, 0.629], "AlfWorld DeepSeek-V3.2": [0.807, 0.590],
                  "FrozenLake GLM-4-32B-0414": [0.670, 0.499], "FrozenLake Qwen3-4B-Instruct": [0.590, 0.461]}
# P_t 단조성(누적 성공률인지) 점검
mono = {}
for color, pts in curves():
    vals = [val_a(y) if len(pts) == 60 else val_b(y) for _, y in pts]
    mono["파랑" if max(abs(a - b) for a, b in zip(color, BLUE)) < 0.01 else "빨강", len(pts)] = all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))
res["단조 비감소"] = {f"{k[0]}/{k[1]}점": v for k, v in mono.items()}
# 두 곡선의 최대 차(KS D)와 독립 표본 5% 임계값 1.36*sqrt(2/n). 같은 과제를 푼 짝지은 자료가 아니므로 보수적(짝지으면 더 민감할 수 있음)
import math
def pair(name, n, getter):
    cs = [c for c in curves() if len(c[1]) == (60 if name == "AlfWorld" else 31)]
    v = [[getter(y) for _, y in pts] for _, pts in cs]
    if name == "AlfWorld": v = [[0.0] + x for x in v]
    D = max(abs(a - b) for a, b in zip(*v))
    return {"n": n, "max_curve_gap": round(D, 4), "crit_5pct_independent": round(1.36 * math.sqrt(2 / n), 4), "gap_in_tasks": round(D * n, 1)}
res["KS"] = {"AlfWorld(Gemini2.5Pro vs DeepSeek-V3.2)": pair("AlfWorld", 140, val_a), "FrozenLake(GLM-4-32B vs Qwen3-4B-Instruct)": pair("FrozenLake", 100, val_b)}
res["curves_P_t"] = curve_dump
Path(__file__).with_name("extract_fig2_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(res, ensure_ascii=False, indent=1))
