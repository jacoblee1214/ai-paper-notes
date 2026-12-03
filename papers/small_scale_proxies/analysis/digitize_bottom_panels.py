"""그림 6(분리 weight decay)과 그림 8(muP simple)의 아래 패널 'LR sensitivity' 표식을 PDF 벡터에서 읽는다.
y축은 로그이고 눈금 글자(6e-2, 4e-2, 3e-2, 2e-2, 그림 6은 1e-1 포함)의 중심으로 보정한다. x는 격자선(1e7, 1e8, 그림 8은 1e9도).
색: 파랑=범례 첫째(그림 6: Independent decay=True, 그림 8: Standard), 주황=둘째 (matplotlib 기본 순서 가정, 범례 선 색으로 확인 불가한 부분은 가정).
의존: pymupdf, numpy. 실행: python3 -I analysis/digitize_bottom_panels.py
"""
import json
from pathlib import Path
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")

def ycal(page, vals_words, xmax=310):
    """눈금 글자 중심의 y와 ln(값)으로 선형 보정. vals_words: {값: 단어 목록의 첫 글자}"""
    ws = page.get_text("words")
    pts = []
    for v, first in vals_words.items():
        cand = [w for w in ws if w[0] < xmax and w[1] > 285 and w[4] == "×" and abs(w[1] - first) < 2]
        if cand:
            pts.append((np.log(v), (cand[0][1] + cand[0][3]) / 2))
    return pts

def collect(page, grid_x, xmax=310):
    out = {"blue": [], "orange": []}
    for d in page.get_drawings():
        r, c = d["rect"], d["color"]
        if d["type"] == "fs" and c and r.width < 5 and r.y0 > 290 and r.x1 < xmax:
            key = "blue" if abs(c[0] - 0.1216) < 0.01 and abs(c[2] - 0.71) < 0.01 else ("orange" if abs(c[0] - 1) < 0.01 and abs(c[1] - 0.498) < 0.01 else None)
            if key: out[key].append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    return out

res = {}
# 그림 8 (page index 6): 눈금 6,4,3,2 (x 10^-2); x 격자 115.44=1e7, 199.01=1e8, 282.57=1e9
p8 = doc[6]
words = p8.get_text("words")
tick = {}
for w in words:
    if w[0] < 100 and w[1] > 285 and w[4] == "×": pass
lab = [(w[1], w[3]) for w in words if w[4] == "×" and w[1] > 285 and w[0] < 100]
lab.sort()
vals = [6e-2, 4e-2, 3e-2, 2e-2]
cal8 = np.polyfit(np.log(vals), [(a + b) / 2 for a, b in lab], 1)
res["fig8_labels_found"] = len(lab)
m = collect(p8, None)
def conv(pts, xs, cal, nd):
    A = [(10 ** (7 + (x - xs[0]) / (xs[1] - xs[0])), float(np.exp((y - cal[1]) / cal[0]))) for x, y in pts]
    return sorted(A)
res["fig8"] = {k: [(round(n / 1e6, 1), round(s, 4)) for n, s in conv(v, (115.44, 199.01), cal8, 0)] for k, v in m.items()}
# 그림 6 (page index 5, 왼쪽): 눈금 6,4,3,2 (x 10^-2)와 1e-1('10' '1')
p6 = doc[5]
words = p6.get_text("words")
lab = sorted([(w[1], w[3]) for w in words if w[4] == "×" and w[1] > 285 and w[0] < 100])
ten = [w for w in words if w[4] == "10" and w[0] < 100 and 290 < w[1] < 300]
ys = [(a + b) / 2 for a, b in lab]
vals6 = [6e-2, 4e-2, 3e-2, 2e-2]
pts = list(zip(np.log(vals6), ys))
if ten: pts.append((np.log(1e-1), (ten[0][1] + ten[0][3]) / 2))
cal6 = np.polyfit([a for a, b in pts], [b for a, b in pts], 1)
res["fig6_labels_found"] = len(lab)
res["fig6_cal_resid_pt"] = [round(float(b - np.polyval(cal6, a)), 2) for a, b in pts]
m = collect(p6, None, xmax=310)
res["fig6"] = {k: [(round(n / 1e6, 1), round(s, 4)) for n, s in conv(v, (116.34, 233.36), cal6, 0)] for k, v in m.items()}
for k in ("fig8", "fig6"):
    print(k, json.dumps(res[k]))
print(res.get("fig6_cal_resid_pt"), res["fig8_labels_found"], res["fig6_labels_found"])
# 비교: 그림 8의 Standard(파랑)와 그림 1 아래 패널의 qk-layernorm 값, 그림 6의 True(파랑), muP 대 Standard 비
f1 = json.loads((ROOT / "analysis" / "fig1_points.json").read_text())["bottom_markers"]["qk_true"]
f1s = {round(10 ** a / 1e6, 0): 10 ** b for a, b in f1}
cmp_ = {"fig8_standard_vs_fig1": [], "fig6_true_vs_fig1": [], "muP_over_standard": [], "fig6_false_over_true": []}
for (n, s), (n2, s2) in zip(res["fig8"]["blue"], res["fig8"]["orange"]):
    ref = f1s[min(f1s, key=lambda k: abs(k - n))]
    cmp_["fig8_standard_vs_fig1"].append((n, round(s / ref - 1, 3)))
    cmp_["muP_over_standard"].append((n, round(s2 / s, 2)))
for n, s in res["fig6"]["blue"]:
    ref = f1s[min(f1s, key=lambda k: abs(k - n))]
    cmp_["fig6_true_vs_fig1"].append((n, round(s / ref - 1, 3)))
ob = {}
for n, s in res["fig6"]["orange"]: ob[n] = s
for n, s in res["fig6"]["blue"]: cmp_["fig6_false_over_true"].append((n, round(ob[n] / s, 2)))
res["comparisons"] = cmp_
print(json.dumps(cmp_))
(ROOT / "analysis" / "bottom_panels_points.json").write_text(json.dumps(res, indent=1))
