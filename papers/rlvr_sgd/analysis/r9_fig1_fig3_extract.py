"""원문 그림 1(학습·검증 보상 곡선)과 그림 3(층별 희소성)의 벡터 곡선을 읽어 r9_fig1_fig3_results.json에 저장한다.
의존: pymupdf, numpy. 실행: python rlvr_sgd/analysis/r9_fig1_fig3_extract.py (저장소 루트에서)
축 맞춤: 눈금 글자 중심의 위치로 선형 맞춤한다(그림 1은 2쪽, 그림 3은 3쪽, 0부터 센 쪽 번호).
곡선 색: 하늘색 (0.53,0.81,0.92)=SGD, 남색 (0.1,0.23,0.36)=AdamW.
"""
import json
from pathlib import Path
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
SGD, ADAM = (0.53, 0.81, 0.92), (0.1, 0.23, 0.36)


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def poly(drawings, col, n, xr):
    for d in drawings:
        c = tuple(round(v, 2) for v in (d["color"] or ()))
        r = d["rect"]
        if d["type"] == "s" and c == col and len(d["items"]) == n and xr[0] <= r.x0 and r.x1 <= xr[1]:
            pts = []
            for it in d["items"]:
                for q in (it[1], it[2]):
                    k = (round(q.x, 3), round(q.y, 3))
                    if k not in pts:
                        pts.append(k)
            return pts
    raise KeyError((col, n, xr))


def fit(words, xr, yr, xaxis_y, ytick_x):
    xs = [(num(w[4]), (w[0] + w[2]) / 2) for w in words if num(w[4]) is not None and xr[0] <= w[0] <= xr[1] and abs((w[1] + w[3]) / 2 - xaxis_y) < 2]
    ys = [(num(w[4]), (w[1] + w[3]) / 2) for w in words if num(w[4]) is not None and abs((w[0] + w[2]) / 2 - ytick_x) < 2 and yr[0] <= w[1] <= yr[1]]
    ax = np.polyfit([c for v, c in xs], [v for v, c in xs], 1)
    ay = np.polyfit([c for v, c in ys], [v for v, c in ys], 1)
    return ax, ay


out = {}
# 그림 1: 4개 패널
p = doc[2]
W, D = p.get_text("words"), p.get_drawings()
panels = {  # 이름: (x범위, 그림 안 y 눈금 중심 x, SGD 점 수, AdamW 점 수)
    "p1_train_reward_math": ((70, 180), 67.8, 261, 261),
    "p2_val_reward_math": ((190, 300), 186.4, 55, 55),
    "p3_train_reward_unlabeled": ((312, 420), 309.1, 20, 29),
    "p4_val_reward_unlabeled": ((430, 540), 427.8, 24, 33),
}
for name, (xr, ytx, ns, na) in panels.items():
    ax, ay = fit(W, xr, (60, 160), 159.8, ytx)
    pn = {}
    for lab, col, n in (("sgd", SGD, ns), ("adamw", ADAM, na)):
        pts = poly(D, col, n, xr)
        pn[lab] = [[round(float(np.polyval(ax, x)), 1), round(float(np.polyval(ay, y)), 4)] for x, y in pts]
    out[name] = pn
# 그림 3: 층별 희소성(3쪽). 점 수가 층 수(Qwen3-8B 36, Llama-3.1-8B 32)와 맞는지 아래에서 확인한다
p = doc[3]
W, D = p.get_text("words"), p.get_drawings()
for name, xr, ytx, n in (("fig3c_qwen3_8b_layerwise_sparsity", (328, 430), 322.2, 35), ("fig3d_llama31_8b_layerwise_sparsity", (445, 545), 438.9, 31)):
    ax, ay = fit(W, xr, (100, 200), 195.3, ytx)
    pn = {}
    for lab, col in (("sgd", SGD), ("adamw", ADAM)):
        pts = poly(D, col, n, xr)
        pn[lab] = [[round(float(np.polyval(ax, x)), 2), round(float(np.polyval(ay, y)), 3)] for x, y in pts]
    out[name] = pn
json.dump(out, open(ROOT / "analysis" / "r9_fig1_fig3_results.json", "w"), ensure_ascii=False)
for k, v in out.items():
    print(k, {a: len(b) for a, b in v.items()})
