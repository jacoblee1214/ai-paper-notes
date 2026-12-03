"""그림 9(qk-layernorm 없는 모델의 최대 attention logit 대 파라미터 수, LR별 6칸)를 PDF 벡터에서 읽어
(1) 점에서 읽은 값, (2) 논문 3.3절의 2차 적합 외삽(4.8B), (3) 선형 적합 외삽, (4) '불안정 = logit > 1e4' 분류를 재현한다.
의존: pymupdf, numpy. 실행: python3 -I analysis/digitize_fig9.py
보정: 격자선(회색)에서 x: 1e7,1e8,1e9 = 칸별 세로선 3개, y: 1e6(94.56)~1e1(164.91) 가로선 (칸 공통, 로그 5 decade).
"""
import json
from pathlib import Path
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
p = pymupdf.open(ROOT / "paper" / "paper.pdf")[7]

Xg = [(115.71, 132.99, 150.26), (189.97, 207.25, 224.53), (264.24, 281.51, 298.79), (338.5, 355.77, 373.05), (412.76, 430.04, 447.31), (487.02, 504.3, 521.58)]
Y1E6, Y1E1 = 94.56, 164.91
def ly(y): return 6 - (y - Y1E6) / (Y1E1 - Y1E6) * 5          # log10 logit

# 칸별 LR 라벨: 'LR' '=' 값 단어가 칸 위쪽(y 71~86)에 있다
lrs = []
words = p.get_text("words")
for xs in Xg:
    cand = [w for w in words if 70 < w[1] < 87 and xs[0] - 30 < w[0] < xs[2] + 20 and w[4].replace(".", "").isdigit() and w[4].startswith("0.")]
    lrs.append(float(cand[0][4]) if cand else None)
print("칸별 LR:", lrs)

panels = [{"lr": lr, "false_ok": [], "false_x": [], "true": [], "red": None} for lr in lrs]
def panel_of(cx):
    for i, xs in enumerate(Xg):
        if xs[0] - 6 <= cx <= xs[2] + 22: return i
    return None
def lx(i, cx):
    a, b, c = Xg[i]
    return 7 + (cx - a) / (c - a) * 2
for d in p.get_drawings():
    col, r = d["color"], d["rect"]
    if not col or not (60 < r.y0 < 175) or d["type"] != "fs" or r.width > 6: continue
    cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
    i = panel_of(cx)
    if i is None: continue
    pt = (lx(i, cx), ly(cy))
    if abs(col[0] - 0.1216) < 0.02: panels[i]["true"].append(pt)
    elif abs(col[0] - 1.0) < 0.02 and abs(col[1] - 0.498) < 0.02:
        (panels[i]["false_ok"] if len(d["items"]) == 8 else panels[i]["false_x"]).append(pt)
for d in p.get_drawings():
    if d["type"] == "s" and d["color"] == (1.0, 0.0, 0.0) and len(d["items"]) == 8 and 60 < d["rect"].y0 < 175 and d["rect"].width < 8:
        r = d["rect"]; cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        i = panel_of(cx)
        if i is not None: panels[i]["red"] = (lx(i, cx), ly(cy))

out = []
for pn in panels:
    pn["false_ok"].sort(); pn["false_x"].sort(); pn["true"].sort()
    pts = sorted(pn["false_ok"] + pn["false_x"])
    row = {"lr": pn["lr"], "n_false_ok": len(pn["false_ok"]), "n_false_x": len(pn["false_x"]), "n_true": len(pn["true"])}
    row["false_log10N_log10logit"] = [(round(a, 3), round(b, 3)) for a, b in pts]
    row["false_x_unstable"] = [(round(a, 3), round(b, 3)) for a, b in pn["false_x"]]
    row["true_max_logit"] = round(float(10 ** max(b for a, b in pn["true"])), 1) if pn["true"] else None
    row["red"] = pn["red"]
    if len(pts) >= 6:
        X = np.array([a for a, b in pts]); Y = np.array([b for a, b in pts])
        fit_pts = [(a, b) for a, b in pts if a < 9.5]          # 4.8B(=9.68) 점은 적합에서 제외
        Xf = np.array([a for a, b in fit_pts]); Yf = np.array([b for a, b in fit_pts])
        c2 = np.polyfit(Xf, Yf, 2); c1 = np.polyfit(Xf, Yf, 1)
        x48 = np.log10(4.8e9)
        row["quad_pred_4.8B_log10"] = round(float(np.polyval(c2, x48)), 3)
        row["lin_pred_4.8B_log10"] = round(float(np.polyval(c1, x48)), 3)
        row["quad_resid_max"] = round(float(np.abs(Yf - np.polyval(c2, Xf)).max()), 3)
        row["n_fit"] = len(fit_pts)
        row["ok_points_above_1e4"] = [(round(a, 2), round(b, 2)) for a, b in pn["false_ok"] if b > 4]
        row["x_points_below_1e4"] = [(round(a, 2), round(b, 2)) for a, b in pn["false_x"] if b < 4]
    out.append(row)
    print(json.dumps(row, ensure_ascii=False))
(ROOT / "analysis" / "fig9_points.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

# ---- 그림 10 (같은 쪽): 손실 대 kappa, 10M 모델. y 보정: 3.5 -> 404.7, 6.5 -> 300.9 (가로 격자선), x: kappa = 1e0..1e4 -> 378.67..496.3
def loss10(y): return 3.5 + (404.7 - y) / (404.7 - 300.9) * 3.0
fig10 = {"zero_layer_baseline": round(loss10(333.36), 3), "points": []}
for d in p.get_drawings():
    r = d["rect"]
    if d["type"] == "fs" and d["color"] and abs(d["color"][0] - 0.5) < 0.02 and 372 < r.x0 < 500 and 295 < r.y0 < 405 and r.width < 4 and len(d["items"]) == 8:
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        k = 10 ** ((cx - 378.67) / (496.3 - 378.67) * 4)
        if cy > 305: fig10["points"].append((round(k, 1), round(loss10(cy), 3)))
fig10["points"].sort()
fig10["note"] = "kappa=1e4 점은 y축 위(손실 6.5 초과)로 잘려 보이지 않는다(선만 위 경계까지 올라감)"
print("그림 10:", fig10)
(ROOT / "analysis" / "fig10_points.json").write_text(json.dumps(fig10, indent=1, ensure_ascii=False))
