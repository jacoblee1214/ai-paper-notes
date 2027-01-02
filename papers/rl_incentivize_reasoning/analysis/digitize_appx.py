"""원문 PDF(arXiv v5)의 부록 곡선에서 점을 읽는다.

읽는 그림: 그림 17(쪽 25 위, 온도 T = 0.6 / 1.0 / 1.2 x AIME24·MATH500), 그림 18(쪽 25 아래, 엔트로피를 맞춘 RL 곡선 x 6개 벤치마크),
그림 12(쪽 21, Coder-R1 대 Qwen2.5-7B-Instruct-1M의 LiveCodeBench 두 구간), 그림 13(쪽 21, 필터링한 AIME24 18문항),
그림 16(쪽 24, KL 항과 rollout 수 n의 효과: 청록 GRPO(n=8, 450단계), 검정 n=32 220단계, 주황 +KL 450단계, 회색 Qwen2.5-7B).
색: 청록 = 기반, 분홍 = RL, 보라 = 온도를 올려 엔트로피를 맞춘 RL(그림 18).
축 보정: 눈금 글자의 중심 좌표에 직선(y는 값, x는 log2 k)을 맞춘다. 곡선은 벡터 경로(선분 17–35개)다.
그림 2·12·13·16의 표본 수 격자는 k = round(2^(j/4))이고, 그림 17·18은 눈금 보정값을 쓴다(그림 18은 곡선마다 점 수가 달라 격자를 모른다).
결과는 digitize_appx_results.json. 실행: python -I analysis/digitize_appx.py (pymupdf, numpy)
"""
import itertools
import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pymupdf

HERE = Path(__file__).parent
doc = pymupdf.open(HERE.parent / "paper" / "paper.pdf")
ROLE = {(0.0, 0.502, 0.502): "base", (1.0, 0.42, 0.42): "rl", (0.416, 0.353, 0.804): "rl_matched",
        (0.0, 0.0, 0.0): "black", (1.0, 0.647, 0.0): "orange", (0.6, 0.6, 0.6): "gray"}


def rc(c):
    return tuple(round(x, 3) for x in c)


def ransac_line(pairs, tol=0.8):
    best = None
    for (u1, v1), (u2, v2) in itertools.combinations(pairs, 2):
        if abs(u2 - u1) < 1e-9:
            continue
        a = (v2 - v1) / (u2 - u1)
        b = v1 - a * u1
        inl = [(u, v) for u, v in pairs if abs(a * u + b - v) < tol]
        if best is None or len(inl) > len(best):
            best = inl
    u, v = zip(*best)
    a, b = np.polyfit(u, v, 1)
    res = float(np.max(np.abs(a * np.array(u) + b - np.array(v))))
    return a, b, len(best), res


def numwords(page):
    out = []
    for w in page.get_text("words"):
        if re.fullmatch(r"\d*\.?\d+", w[4]):
            out.append(((w[0] + w[2]) / 2, (w[1] + w[3]) / 2, float(w[4])))
    return out


def curves_of(page, min_items=17):
    res = []
    for d in page.get_drawings():
        if d["fill"] is None and d.get("color") and rc(d["color"]) in ROLE and len(d["items"]) >= min_items and d["items"][0][0] == "l":
            pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
            res.append((ROLE[rc(d["color"])], np.array([p.x for p in pts]), np.array([p.y for p in pts]), d["dashes"]))
    return res


def panel_axes(ws, xs, ys, ymax_panel=None, ypad_top=14):
    """한 패널의 곡선 x 범위(xs)와 y 범위(ys)로 눈금 글자를 모아 축을 보정한다."""
    x0, x1 = xs
    y0, y1 = ys
    yt = [(v, yc) for xc, yc, v in ws if x0 - 40 < xc < x0 - 1 and y0 - ypad_top < yc < (ymax_panel or y1 + 6) and v <= 1.0]
    ay, by, ny, ry = ransac_line(yt)
    # x 눈금: 곡선 아래, 가장 가까운 줄에서 log2 가 정수인 글자
    cand = [(xc, yc, v) for xc, yc, v in ws if x0 - 8 < xc < x1 + 12 and y1 < yc < y1 + 75 and v >= 1 and float(v).is_integer() and np.log2(v) == int(np.log2(v))]
    rows = {}
    for xc, yc, v in cand:
        rows.setdefault(round(yc), []).append((np.log2(v), xc))
    rows = {y: r for y, r in rows.items() if len(r) >= 4}
    if not rows:
        raise RuntimeError((x0, x1, y1, sorted(cand)))
    yrow = min(rows)
    ax, bx, nx, rx = ransac_line(rows[yrow])
    return (ay, by, ny, ry), (ax, bx, nx, rx)


def read_panel(page, ws, cs, label, ymax_panel=None):
    """cs: [(role, X, Y, dashes)] 같은 패널의 곡선들."""
    # 그림 16의 회색 기반 곡선은 앞쪽이 축 밖(값이 축의 아래 끝보다 작은 구간)에서 잘려 보이지 않으므로 축 범위 판단에서는 뺀다
    vis = [c for c in cs if c[0] != "gray"] or cs
    xs = (min(X.min() for _, X, _, _ in vis), max(X.max() for _, X, _, _ in vis))
    ys = (min(Y.min() for _, _, Y, _ in vis), max(Y.max() for _, _, Y, _ in vis))
    (ay, by, ny, ry), (ax, bx, nx, rx) = panel_axes(ws, xs, ys, ymax_panel)
    out = {"name": label, "n_ytick": ny, "ytick_resid_pt": round(ry, 3), "n_xtick": nx, "xtick_resid_pt": round(rx, 3)}
    # 곡선은 k = 1에서 시작해 표본 수 n(2의 거듭제곱)에서 끝난다. 눈금 글자 중심의 치우침으로 끝 k가 2의 거듭제곱에서 벗어나면
    # (예: 1000, 125) 기준 곡선(기반, 없으면 첫 곡선)의 끝이 가장 가까운 2의 거듭제곱이 되도록 log2 k 를 상수배한다. 이 배율을 결과에 적는다.
    ref = next((c for c in cs if c[0] == "base"), cs[0])
    lk_end = (ref[1][-1] - bx) / ax
    c_scale = round(lk_end) / lk_end
    out["k_axis_scale"] = round(float(c_scale), 4)
    for role, X, Y, _ in cs:
        k = 2 ** (c_scale * (X - bx) / ax)
        v = (Y - by) / ay
        out[role] = {"k": [round(float(x), 2) for x in k[1:]], "v": [round(float(x), 4) for x in v[1:]]}
    return out


# 그림 2·12·13·16의 곡선은 같은 표본 수 격자(1, 2, 3, 4, 5, 6, 8, 9, 11, 13, 16, 19, 22, 26, 32, ..., 1024, 35개)를 쓴다.
# 이 격자는 그림 2의 읽은 값(digitize_fig2_results.json)에서 가져온다(눈금 보정이 정확한 패널의 k 는 모두 같은 35개다).
# 그림 12·13·16은 눈금 글자가 겹쳐(예: "128256") 끝쪽 축 보정이 3% 안팎 치우치므로, 점 수로 격자 위치를 정하고 보정값과의 차이를 확인만 한다.
GRID = [int(x) for x in json.load(open(HERE / "digitize_fig2_results.json"))["AIME24|Qwen2.5-7B"]["k"]]
assert len(GRID) == 35 and GRID[0] == 1 and GRID[-1] == 1024


def snap_grid(panel, start_of=None):
    worst = 0.0
    for role, d in panel.items():
        if not isinstance(d, dict) or "k" not in d:
            continue
        off = 0 if role != "gray" else None
        if role == "gray":  # 회색 곡선은 앞쪽이 축 밖이라 시작 k 를 보정값으로 찾는다
            off = int(np.argmin([abs(np.log(g) - np.log(d["k"][0])) for g in GRID]))
        n = len(d["k"])
        snapped = [float(GRID[off + i]) for i in range(n)]
        worst = max(worst, max(abs(np.log(np.array(snapped) / np.array(d["k"])))))
        d["k_calibrated"] = d["k"]
        d["k"] = snapped
    panel["k_snap_max_rel_dev"] = round(float(np.exp(worst) - 1), 4)


res = {}

# ---- 그림 17, 18 (쪽 25)
pg = doc[24]
ws = numwords(pg)
cs = curves_of(pg)
# 그림 17: 위 두 줄. 열의 곡선 시작 x = 183.4, 275.7, 367.9. 줄: AIME24 y 98-168, MATH500 y 192-255
for row, (bench, ylo, yhi) in enumerate([("AIME24", 90, 172), ("MATH500", 185, 262)]):
    for col, (T, xs0) in enumerate([("0.6", 183.4), ("1.0", 275.7), ("1.2", 367.9)]):
        sel = [c for c in cs if abs(c[1].min() - xs0) < 1 and ylo < c[2].mean() < yhi]
        assert {c[0] for c in sel} == {"base", "rl"}, (bench, T, [c[0] for c in sel])
        res[f"Fig17 {bench} T={T}"] = read_panel(pg, ws, sel, f"그림 17 {bench} T={T}", ymax_panel=yhi)
# 그림 18: 아래 두 줄. 열 시작 x = 164.1, 265.9, 367.7
F18 = [[("AIME24", "0.47"), ("AMC23", "0.51"), ("GSM8K", "0.75")], [("MATH500", "0.72"), ("Minerva", "0.63"), ("Olympiad", "0.5")]]
for row, (ylo, yhi) in enumerate([(325, 412), (440, 525)]):
    for col, xs0 in enumerate([164.1, 265.9, 367.7]):
        sel = [c for c in cs if abs(c[1].min() - xs0) < 1 and ylo < c[2].mean() < yhi]
        bench, eb = F18[row][col]
        assert {c[0] for c in sel} == {"base", "rl", "rl_matched"}, (bench, [c[0] for c in sel])
        res[f"Fig18 {bench}"] = read_panel(pg, ws, sel, f"그림 18 {bench} (E_base={eb})", ymax_panel=yhi)

# ---- 그림 12, 13 (쪽 21)
pg = doc[20]
ws = numwords(pg)
cs = curves_of(pg, 20)
for label, xs0, ylo, yhi in [("Fig12 LiveCodeBench 2024.8-2025.1", 182.5, 95, 170), ("Fig12 LiveCodeBench 2023.5-2025.1", 331.9, 80, 150)]:
    sel = [c for c in cs if abs(c[1].min() - xs0) < 1 and ylo < c[2].mean() < yhi]
    res[label] = read_panel(pg, ws, sel, label, ymax_panel=yhi)
sel = [c for c in cs if abs(c[1].min() - 244.6) < 1]
res["Fig13 AIME24 filtered"] = read_panel(pg, ws, sel, "Fig13 AIME24 filtered", ymax_panel=480)

# ---- 그림 16 (쪽 24)
pg = doc[23]
ws = numwords(pg)
cs = curves_of(pg, 20)
for label, x0, x1 in [("Fig16 Omni-MATH-Train", 90, 215), ("Fig16 Omni-MATH-Test", 240, 365), ("Fig16 MATH500", 390, 515)]:
    sel = [c for c in cs if x0 < c[1].min() and c[1].max() < x1 and 100 < c[2].mean() < 260]
    assert len(sel) == 4, (label, len(sel))
    # 기반(회색)만 더 늦게 시작한다. 같은 패널의 곡선이 모두 한 축을 쓴다
    r = read_panel(pg, ws, sel, label, ymax_panel=272)
    res[label] = r

for key in res:
    if key.startswith(("Fig12", "Fig13", "Fig16")):
        snap_grid(res[key])
json.dump(res, open(HERE / "digitize_appx_results.json", "w"), ensure_ascii=False, indent=1)
for key, v in res.items():
    roles = {r: (d["k"][0], d["v"][0], d["k"][-1], d["v"][-1]) for r, d in v.items() if isinstance(d, dict)}
    print(key, "yt", v["n_ytick"], v["ytick_resid_pt"], "xt", v["n_xtick"], v["xtick_resid_pt"], roles)
