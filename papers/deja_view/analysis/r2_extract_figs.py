"""R2: 그림 3(b), 7, 8을 PDF 벡터 경로에서 읽는다(pymupdf, 래스터 판독 없음).
축 눈금 숫자(텍스트)와 격자선(회색 선)의 위치로 선형 보정하고, 선 시리즈의 꼭짓점을 데이터 좌표로 바꾼다.
그림 3(a)(AUC@3, AUC@30, Rel. L2의 반복별 값)은 PDF에서 래스터 이미지라 벡터로 읽을 수 없다.
실행: python3 analysis/r2_extract_figs.py   (논문 PDF는 ../paper/paper.pdf, 저장소에 포함하지 않음)
"""
import json, re
from pathlib import Path
import numpy as np
import pymupdf

HERE = Path(__file__).resolve().parent
PDF = HERE.parent / "paper" / "paper.pdf"
doc = pymupdf.open(PDF)
NUM = re.compile(r"^-?\d+(\.\d+)?$")


def lines_of(path):
    return [(it[1], it[2]) for it in path["items"] if it[0] == "l"]


def series_vertices(path):
    pts = []
    for it in path["items"]:
        if it[0] == "l":
            if not pts: pts.append((it[1].x, it[1].y))
            pts.append((it[2].x, it[2].y))
    return pts


def grid_positions(page):
    """회색 단일 선분(격자선)의 x 또는 y 좌표."""
    xs, ys = [], []
    for d in page.get_drawings():
        if d["type"] != "s" or len(d["items"]) != 1 or d["items"][0][0] != "l": continue
        c = d["color"] or (0, 0, 0)
        if not (abs(c[0] - c[1]) < 0.01 and 0.4 < c[0] < 0.95): continue
        a, b = d["items"][0][1], d["items"][0][2]
        if abs(a.x - b.x) < 1e-3 and abs(a.y - b.y) > 20: xs.append((a.x, min(a.y, b.y), max(a.y, b.y)))
        if abs(a.y - b.y) < 1e-3 and abs(a.x - b.x) > 20: ys.append((a.y, min(a.x, b.x), max(a.x, b.x)))
    return xs, ys


def calibrate(vals, pix):
    A = np.vstack([pix, np.ones(len(pix))]).T
    (s, t), res, *_ = np.linalg.lstsq(A, np.array(vals), rcond=None)
    err = float(np.max(np.abs(A @ np.array([s, t]) - vals)))
    return s, t, err


def panel_axes(page, rect, snap=True):
    """rect(x0,y0,x1,y1) 안 패널의 눈금 숫자로 x, y 보정을 만든다. 격자선이 있으면 가까운 격자선 좌표로 맞춘다."""
    gx, gy = grid_positions(page)
    words = page.get_text("words")
    xl = [(w, float(w[4])) for w in words if NUM.match(w[4]) and rect[0] - 2 <= (w[0] + w[2]) / 2 <= rect[2] + 2 and rect[3] < w[1] < rect[3] + 12]
    yl = [(w, float(w[4])) for w in words if NUM.match(w[4]) and rect[1] - 6 <= (w[1] + w[3]) / 2 <= rect[3] + 2 and rect[0] - 8 <= w[2] <= rect[0] + 1]
    xp, xv, yp, yv = [], [], [], []
    for w, v in xl:
        c = (w[0] + w[2]) / 2
        cand = [g[0] for g in gx if abs(g[0] - c) < 3 and g[1] <= rect[3] + 3 and g[2] >= rect[1] - 3] if snap else []
        xp.append(cand and min(cand, key=lambda g: abs(g - c)) or c); xv.append(v)
    for w, v in yl:
        c = (w[1] + w[3]) / 2
        cand = [g[0] for g in gy if abs(g[0] - c) < 4 and g[1] <= rect[2] + 3 and g[2] >= rect[0] - 3] if snap else []
        yp.append(cand and min(cand, key=lambda g: abs(g - c)) or c); yv.append(v)
    sx, tx, ex = calibrate(xv, xp); sy, ty, ey = calibrate(yv, yp)
    return {"x": (sx, tx), "y": (sy, ty), "x_fit_err": ex, "y_fit_err": ey, "n_x": len(xv), "n_y": len(yv),
            "snapped_x": sum(1 for g in xp for _ in [0] if any(abs(g - q[0]) < 1e-6 for q in gx)), "snapped_y": sum(1 for g in yp if any(abs(g - q[0]) < 1e-6 for q in gy))}


def read_series(page, rect, color=None, min_items=2, dash=None, markers=False):
    out = []
    for d in page.get_drawings():
        r = d["rect"]
        if not (r.x0 >= rect[0] - 3 and r.x1 <= rect[2] + 3 and r.y0 >= rect[1] - 3 and r.y1 <= rect[3] + 3): continue
        if d["type"] != "s" or len(d["items"]) < min_items or not all(i[0] == "l" for i in d["items"]): continue
        c = d["color"] or (0, 0, 0)
        if color is not None and not all(abs(a - b) < 0.02 for a, b in zip(c, color)): continue
        isdash = bool(d.get("dashes") and d["dashes"] not in ("[] 0", "", None))
        if dash is not None and isdash != dash: continue
        out.append(series_vertices(d))
    return out


def to_data(pts, ax):
    return [(ax["x"][0] * x + ax["x"][1], ax["y"][0] * y + ax["y"][1]) for x, y in pts]


R = {"source": "paper/paper.pdf(arXiv v1 PDF)의 벡터 경로", "figures": {}}

# ---- 그림 7 (페이지 21): 세 패널, 실선(blue/red)=full decode, 점선(black)=per-step decode
p7 = doc[20]
panels7 = {"AUC@3": (131, 80, 236, 172), "AUC@30": (260, 80, 366, 172), "RelL2": (393, 80, 500, 172)}
fig7 = {}
for name, rect in panels7.items():
    ax = panel_axes(p7, rect)
    solid = read_series(p7, rect, dash=False, min_items=3)
    solid = [s for s in solid if len(s) == 5]
    dashed = [s for s in read_series(p7, rect, dash=True, min_items=3)]
    fig7[name] = {"axis_fit_err": [ax["x_fit_err"], ax["y_fit_err"]], "n_ticks": [ax["n_x"], ax["n_y"]],
                  "full_decode": [[round(x, 2), round(y, 4)] for x, y in to_data(solid[0], ax)] if solid else None,
                  "per_step_decode": [[round(x, 2), round(y, 4)] for x, y in to_data(dashed[0], ax)] if dashed else None}
R["figures"]["fig7"] = fig7

# ---- 그림 8 (페이지 22): 세 패널, 추론 스텝 수 대 지표 (16..100), 파랑 두 개(AUC)·빨강(Rel L2)
p8 = doc[21]
panels8 = {"AUC@3": (128, 80, 237, 172), "AUC@30": (258, 80, 368, 172), "RelL2": (390, 80, 498, 172)}
fig8 = {}
for name, rect in panels8.items():
    ax = panel_axes(p8, rect)
    sers = read_series(p8, rect, min_items=5)
    fig8[name] = {"axis_fit_err": [ax["x_fit_err"], ax["y_fit_err"]], "n_ticks": [ax["n_x"], ax["n_y"]],
                  "series": [[[round(x, 2), round(y, 4)] for x, y in to_data(s, ax)] for s in sers]}
R["figures"]["fig8"] = fig8

# ---- 그림 3(b) (페이지 5): cos 유사도, 상대 갱신 노름, 특징 노름
p3 = doc[4]
panels3 = {"cos": (163, 204, 250, 277), "rel_update": (275, 204, 357, 277), "feature_norm": (377, 204, 465, 277)}
fig3 = {}
for name, rect in panels3.items():
    ax = panel_axes(p3, rect)
    sers = read_series(p3, rect, min_items=10)
    fig3[name] = {"axis_fit_err": [ax["x_fit_err"], ax["y_fit_err"]], "n_ticks": [ax["n_x"], ax["n_y"]],
                  "series": [[[round(x, 2), round(y, 4)] for x, y in to_data(s, ax)] for s in sers]}
R["figures"]["fig3b"] = fig3
# ---- 파생 수치
D = {}
f7 = R["figures"]["fig7"]
full3 = dict(map(tuple, f7["AUC@3"]["full_decode"])); full30 = dict(map(tuple, f7["AUC@30"]["full_decode"]))
early3 = dict(map(tuple, f7["AUC@3"]["per_step_decode"])); early30 = dict(map(tuple, f7["AUC@30"]["per_step_decode"]))
D["fig7_K8_AUC3_early_to_full"] = {"early": early3[8.0], "full": full3[8.0], "relative_gain": full3[8.0] / early3[8.0] - 1, "paper_text": "0.31 -> 0.44 (~43%)"}
D["fig7_frac_of_K16"] = {str(int(k)): {"AUC3": full3[k] / full3[16.0], "AUC30": full30[k] / full30[16.0]} for k in (8.0, 10.0, 12.0, 14.0)}
D["fig7_AUC30_K8_gain_over_early_pts"] = 100 * (full30[8.0] - early30[8.0])
f8 = R["figures"]["fig8"]
a3 = dict(map(tuple, f8["AUC@3"]["series"][0])); a30 = dict(map(tuple, f8["AUC@30"]["series"][0])); rl = dict(map(tuple, f8["RelL2"]["series"][0]))
D["fig8_peak_K"] = {"AUC3": max(a3, key=a3.get), "AUC30": max(a30, key=a30.get), "RelL2_min": min(rl, key=rl.get)}
D["fig8_vs_K16"] = {str(int(k)): {"AUC3_pts": 100 * (a3[k] - a3[16.0]), "AUC30_pts": 100 * (a30[k] - a30[16.0]), "RelL2_rel_change": rl[k] / rl[16.0] - 1} for k in sorted(a3) if k >= 16}
f3 = R["figures"]["fig3b"]
cos = [q[1] for q in f3["cos"]["series"][0]]; ru = {q[0]: q[1] for q in f3["rel_update"]["series"][0]}; fn = {q[0]: q[1] for q in f3["feature_norm"]["series"][0]}
absu = {int(k): ru[k] * fn[k] for k in ru}
D["fig3b_abs_update"] = {str(k): round(v) for k, v in absu.items()}
D["fig3b_abs_update_k8_to_16_min_max"] = [min(v for k, v in absu.items() if k >= 8), max(v for k, v in absu.items() if k >= 8)]
D["fig3b_feature_norm_ratio_k16_over_k8"] = fn[16.0] / fn[8.0]
D["fig3b_rel_update_k2_k16"] = [ru[2.0], ru[16.0]]
D["fig3b_cos_k2_k8"] = [cos[1], cos[7]]
R["derived"] = D
json.dump(R, open(HERE / "r2_figs_vector_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(D, ensure_ascii=False, indent=1))
for f, v in R["figures"].items():
    for n, d in v.items():
        print(f, n, "fit_err", [round(e, 5) for e in d["axis_fit_err"]], "ticks", d["n_ticks"])
        for k, s in d.items():
            if k in ("axis_fit_err", "n_ticks"): continue
            if k == "series":
                for q in s: print("   series", q[:3], "...", q[-2:], len(q))
            else: print("  ", k, s)
