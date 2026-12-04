"""논문 그림 3(GPT 곡선 4점)과 그림 8(Omniglot)에서 읽은 점으로 논문 §3·§5의 예측을 수치로 확인한다.

실행: python3 -I fig_checks.py ../paper/paper.pdf  ->  fig_checks_results.json  (fig_points.json 필요)
그림 8은 쪽 8(0-기반 7)의 마커 중심을 y 눈금 글자(0.0 -> 351.5, 1.0 -> 263.1)로 선형 보정해 읽는다.
"""
import json
import math
import os
import sys

import numpy as np
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
F = json.load(open(os.path.join(HERE, "fig_points.json")))
R = {}

def es(y):  # 식 (1), 중앙값 0이면 inf
    y = np.asarray(y, float); d2 = np.diff(y) ** 2; m = np.median(d2)
    return float(np.sign(np.argmax(y) - np.argmin(y)) * (y.max() - y.min()) / math.sqrt(m)) if m > 0 else float("inf")

x = np.array(F["mult_acc"]["curves"][0]["log10N"])
span = x[-1] - x[0]; last_frac_span = (x[-1] - x[-2]) / span
R["grid"] = dict(log10N=[round(v, 3) for v in x], last_interval_share_of_span=round(float(last_frac_span), 3))

for task in ("mult", "add"):
    acc = {(c["L"], c["temp"]): np.array(c["y"]) for c in F[f"{task}_acc"]["curves"]}
    ted = {(c["L"], c["temp"]): np.array(c["y"]) for c in F[f"{task}_ted"]["curves"]}
    out = {}
    for temp in (0.0, 1.0):
        Ls = sorted(L for (L, t) in acc if t == temp)
        rows = []
        for L in Ls:
            a, t = acc[(L, temp)], ted[(L, temp)]
            row = dict(L=L, acc=[round(float(v), 4) for v in a], ted=[round(float(v), 3) for v in t],
                       es_acc=round(es(a), 2), es_neg_ted=round(es(-t), 2),
                       acc_last_step_share=round(float((a[-1] - a[-2]) / (a[-1] - a[0])), 3) if a[-1] != a[0] else None,
                       ted_last_step_share=round(float((t[-2] - t[-1]) / (t[0] - t[-1])), 3) if t[0] != t[-1] else None)
            if L > 1:
                a1, t1 = acc[(1, temp)], ted[(1, temp)]
                row["acc_over_acc1_pow_L"] = [round(float(u / v ** L), 2) if v > 0 and u > 0 else None for u, v in zip(a, a1)]
                row["ted_over_L_ted1"] = [round(float(u / (L * v)), 2) if v > 0.01 else None for u, v in zip(t, t1)]
                row["per_token_eps_implied_by_ted"] = [round(float(u / L), 3) for u in t]
            rows.append(row)
        out[f"temp={temp}"] = rows
    R[task] = out

# TED가 L에 대해 선형인가(모델 크기별 선형 적합 R^2)
lin = {}
for task in ("mult", "add"):
    ted = {(c["L"], c["temp"]): np.array(c["y"]) for c in F[f"{task}_ted"]["curves"]}
    for temp in (0.0, 1.0):
        Ls = sorted(L for (L, t) in ted if t == temp)
        for i in range(4):
            yv = np.array([ted[(L, temp)][i] for L in Ls]); xv = np.array(Ls, float)
            b = np.polyfit(xv, yv, 1); r2 = 1 - ((yv - np.polyval(b, xv)) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
            lin[f"{task},T={temp},model{i}"] = dict(slope=round(float(b[0]), 3), r2=round(float(r2), 3))
R["ted_linear_in_L"] = lin

# ---- 그림 8: Omniglot, B(전체 중 1개 맞힘) 대 C(3개 모두 맞힘)
pg = pymupdf.open(sys.argv[1])[7]
Y = lambda y: (351.5 - y) / (351.5 - 263.1)
def markers(rgb, x0, x1):
    pts = {}
    for d in pg.get_drawings():
        r = d["rect"]; f = d.get("fill")
        if d["type"] == "fs" and f and all(abs(a - b) < 0.02 for a, b in zip(f, rgb)) and r.width < 5 and x0 < r.x0 < x1 and r.y0 > 250:
            pts[round((r.x0 + r.x1) / 2, 1)] = round(Y((r.y0 + r.y1) / 2), 4)
    return [pts[k] for k in sorted(pts)]
B = markers((0.0, 0.0, 1.0), 260, 365)
C = markers((0.67, 0.41, 0.56), 375, 490)
R["fig8"] = dict(B_acc1=B, C_all3=C, B_cubed=[round(v ** 3, 4) for v in B],
                 ratio_C_over_B3=[round(c / b ** 3, 2) if b > 0 else None for c, b in zip(C, B)])
json.dump(R, open(os.path.join(HERE, "fig_checks_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(R["fig8"]))
for task in ("mult", "add"):
    for temp, rows in R[task].items():
        for r in rows:
            print(task, temp, r["L"], "es_acc", r["es_acc"], "es_-ted", r["es_neg_ted"], "acc_last", r["acc_last_step_share"], "ted_last", r["ted_last_step_share"], r.get("acc_over_acc1_pow_L"), r.get("ted_over_L_ted1"))
