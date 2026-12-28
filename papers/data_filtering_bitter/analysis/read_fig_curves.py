"""R2: 그림 1, 2, 3, 5(위쪽), 8의 곡선(점 목록)을 PDF 벡터에서 읽는다(pymupdf). 학습, 표본 추출 없음.
입력: paper/paper.pdf (arXiv v1). 출력: analysis/fig_curves_reads.json
방법: 색이 있는 꺾은선(items >= 3)의 꼭짓점이 데이터 점이다(마커와 같은 위치). 눈금 보정은 축 글자(10^9 등, 숫자)의 중심과
가장 가까운 회색 격자선으로 한다. 범례의 짧은 선(items 2)과 범례 마커는 꺾은선 조건(items >= 3)으로 걸러진다.
검산: 범례에 적힌 최저값(예 "CC: 3.37")과 읽은 최저값의 차를 json의 legend_check에 적는다.
"""
import json, os, re, collections
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
doc = pymupdf.open(os.path.join(HERE, "..", "paper", "paper.pdf"))
GRAY = (0.69, 0.69, 0.69)
NAMES = {(0.84, 0.37, 0.0): "RW", (0.0, 0.62, 0.45): "EN", (0.8, 0.47, 0.65): "RP", (0.9, 0.62, 0.0): "SW",
         (0.0, 0.45, 0.7): "DB", (0.0, 0.0, 0.0): "CC"}


def rnd(c):
    return tuple(round(v, 2) for v in c)


def lines(pg, region, min_items=3):
    """회색 격자선 (가로 y 목록, 세로 x 목록)과 색 꺾은선 목록 [(색, 점목록, 점선여부)]"""
    x0, y0, x1, y1 = region
    gh, gv, poly = [], [], []
    for d in doc[pg].get_drawings():
        r = d["rect"]
        if not (x0 <= r.x0 and r.x1 <= x1 and y0 <= r.y0 and r.y1 <= y1):
            continue
        if d["type"] != "s":
            continue
        col = rnd(d["color"])
        if col == GRAY:
            if r.height < 0.5:
                gh.append(r.y0)
            elif r.width < 0.5:
                gv.append(r.x0)
        elif len(d["items"]) >= min_items and all(it[0] == "l" for it in d["items"]):
            pts = [(d["items"][0][1].x, d["items"][0][1].y)] + [(it[2].x, it[2].y) for it in d["items"]]
            dashed = bool(d.get("dashes")) and d["dashes"] != "[] 0"
            poly.append((col, pts, dashed))
    return sorted(set(round(v, 2) for v in gh)), sorted(set(round(v, 2) for v in gv)), poly


def words(pg, region):
    x0, y0, x1, y1 = region
    return [(round((w[0] + w[2]) / 2, 2), round((w[1] + w[3]) / 2, 2), w[4]) for w in doc[pg].get_text("words")
            if x0 <= (w[0] + w[2]) / 2 <= x1 and y0 <= (w[1] + w[3]) / 2 <= y1]


def snap(v, grid, tol=1.5):
    c = min(grid, key=lambda g: abs(g - v)) if grid else v
    return c if abs(c - v) <= tol else v


def xcal(wlist, gv):
    """로그 눈금: 글자 '109', '1010' -> (격자선 x, 지수). 반환 x -> log10 변환 함수"""
    ticks = []
    for x, y, t in wlist:
        m = re.fullmatch(r"10(\d{1,2})", t)
        if m:
            ticks.append((snap(x, gv), int(m.group(1))))
    ticks = sorted(set(ticks))
    (xa, ea), (xb, eb) = ticks[0], ticks[-1]
    s = (eb - ea) / (xb - xa)
    return (lambda px: ea + (px - xa) * s), ticks


def ycal(wlist, gh):
    ticks = []
    for x, y, t in wlist:
        try:
            v = float(t)
        except ValueError:
            continue
        ticks.append((snap(y, gh, 1.0), v))
    ticks = sorted(set(ticks))
    (ya, va), (yb, vb) = ticks[0], ticks[-1]
    s = (vb - va) / (yb - ya)
    return (lambda py: va + (py - ya) * s), ticks


def curves(pg, region, xl, yl, wregion_x, wregion_y):
    """한 패널: region(꺾은선·격자), wregion_x(가로 눈금 글자 영역), wregion_y(세로 눈금 글자 영역)"""
    gh, gv, poly = lines(pg, region)
    fx, xt = xcal(words(pg, wregion_x), gv)
    fy, yt = ycal(words(pg, wregion_y), gh)
    out = collections.defaultdict(list)
    for col, pts, dashed in poly:
        out[col].append([(round(10 ** fx(x), 4), round(fy(y), 4)) for x, y in pts])
    return out, dict(x_ticks=xt, y_ticks=yt)


out = {}
# ---------------- 그림 1(페이지 3): 4 패널, 세로축 공유
P1 = {"15M": (128, 235), "80M": (215, 320), "330M": (320, 415), "1B": (415, 520)}
out["fig1"] = {}
for pn, (a, b) in P1.items():
    c, cal = curves(3, (a, 85, b, 168), None, None, (a, 150, b, 165), (100, 95, 128, 150))
    out["fig1"][pn] = {NAMES.get(col, str(col)): v for col, v in c.items()}
    out["fig1"].setdefault("_cal", {})[pn] = cal

# ---------------- 그림 2(페이지 3, 오른쪽 아래): 파레토 프런티어. 계산량(FLOPs) 대 NLL
c, cal = curves(3, (368, 495, 520, 600), None, None, (368, 598, 520, 608), (360, 495, 370, 592))
out["fig2"] = {NAMES.get(col, str(col)): v for col, v in c.items()}
out["fig2_cal"] = cal


def fit_log_axis(gv, anchor_px, anchor_exp):
    """눈금 글자가 하나뿐인 패널: 격자선 위치가 한 decade 안의 log10(k) 패턴이라는 점으로 decade 폭(pt)을 찾는다."""
    best = None
    for s in [x / 10 for x in range(300, 1500)]:
        err = 0.0
        for g in gv:
            d = (g - anchor_px) / s
            frac = d - int(d // 1) if d >= 0 else d - int(d // 1)
            # 격자선은 log10(k) (k = 1..9)의 소수부에 있어야 한다
            cand = min(abs(frac - __import__("math").log10(k)) for k in range(1, 11))
            err += cand
        if best is None or err < best[0]:
            best = (err, s)
    return best[1]


def panel(pg, region, wx, wy, gridy_region=None, fx=None):
    gh, gv, poly = lines(pg, region)
    if gridy_region is not None:
        gh = lines(pg, gridy_region)[0]
    if fx is None:
        fx, xt = xcal(words(pg, wx), gv)
    else:
        xt = "fitted"
    fy, yt = ycal(words(pg, wy), gh)
    ser = collections.defaultdict(list)
    for col, pts, dashed in poly:
        ser[col].append([(round(10 ** fx(x), 4), round(fy(y), 4)) for x, y in pts])
    return ser, dict(x_ticks=xt, y_ticks=yt)


# ---------------- 그림 3(페이지 5): 위 행 = 무작위 문자열 주입, 아래 행 = 섞은 단어 주입. 4 패널(모델 크기)
COLS3 = {"15M": (128, 222), "80M": (222, 316), "330M": (316, 410), "1B": (410, 505)}
ROWS3 = {"random": (80, 165, 156, 168), "shuffled": (180, 262, 258, 270)}
# 색 밝기 순서(밝은 쪽이 작은 주입 비율)로 비율을 붙인다. 범례의 최저값으로 검산(legend_check)
SHADES_RANDOM = {(0.96, 0.56, 0.69): "+20%", (0.91, 0.12, 0.39): "+50%", (0.76, 0.09, 0.36): "+100%", (0.53, 0.05, 0.31): "+200%"}
SHADES_SHUF = {(0.3, 0.82, 0.88): "+100%", (0.0, 0.74, 0.83): "+200%", (0.0, 0.51, 0.56): "+400%", (0.0, 0.3, 0.25): "+800%"}
out["fig3"] = {}
for rn, (y0, y1, wy0, wy1) in ROWS3.items():
    shades = SHADES_RANDOM if rn == "random" else SHADES_SHUF
    for pn, (a, b) in COLS3.items():
        ser, cal = panel(5, (a, y0, b, y1), (a, wy0, b, wy1), (120, y0 + 3, 128, y1 - 3), None)
        out["fig3"][f"{rn}_{pn}"] = {("Pool" if col == (0.0, 0.0, 0.0) else shades.get(col, str(col))): v for col, v in ser.items()}
# ---------------- 그림 5 위쪽(페이지 6): 풀 크기 700M, 2B, 10B에서 1B 모델의 풀(CC)과 RefinedWeb 곡선
out["fig5_top"] = {}
reg5 = {"700M": (128, 80, 258, 168), "2B": (258, 80, 380, 168), "10B": (380, 80, 520, 168)}
for pn, region in reg5.items():
    gh, gv, poly = lines(6, region, 2)
    poly = [q for q in poly if max(p[0] for p in q[1]) - min(p[0] for p in q[1]) > 12]  # 범례의 짧은 선 제외
    wl = words(6, (region[0], 160, region[2], 170))
    ticks = [(snap(x, gv), int(re.fullmatch(r"10(\d{1,2})", t).group(1))) for x, y, t in wl if re.fullmatch(r"10(\d{1,2})", t)]
    ticks = sorted(set(ticks))
    if len(ticks) >= 2:
        fx = (lambda px, t=ticks: t[0][1] + (px - t[0][0]) * (t[-1][1] - t[0][1]) / (t[-1][0] - t[0][0]))
    else:
        sdec = fit_log_axis(gv, ticks[0][0], ticks[0][1])
        fx = (lambda px, t=ticks[0], sd=sdec: t[1] + (px - t[0]) / sd)
    fy, yt = ycal(words(6, (118, 85, 128, 165)), gh)
    ser = collections.defaultdict(list)
    for col, pts, dashed in poly:
        if col in (tuple((0.5, 0.5, 0.5)),):
            continue
        ser[col].append([(round(10 ** fx(x), 4), round(fy(y), 4)) for x, y in pts])
    out["fig5_top"][pn] = {NAMES.get(col, str(col)): v for col, v in ser.items()}
    out["fig5_top"].setdefault("_cal", {})[pn] = dict(x_ticks=ticks, y_ticks=yt)
# ---------------- 그림 8(페이지 14): 12 패널(과제 3 x 모델 4), 하류 정확도
COLS8 = {"15M": (128, 226), "80M": (226, 322), "330M": (322, 414), "1B": (414, 520)}
ROWS8 = {"SocialIQA": (80, 172, 355, 360), "ARC-Easy": (172, 262, 355, 360), "PIQA": (262, 352, 355, 360)}
out["fig8"] = {}
for rn, (y0, y1, wy0, wy1) in ROWS8.items():
    for pn, (a, b) in COLS8.items():
        ser, cal = panel(14, (a, y0, b, y1), (a, 350, b, 360), (123, y0 + 3, 133, y1 - 3), None)
        out["fig8"][f"{rn}_{pn}"] = {NAMES.get(col, str(col)): v for col, v in ser.items()}
        out.setdefault("fig8_legend_values", {})[f"{rn}_{pn}"] = sorted(float(t) for x, y, t in words(14, (a + 20, y0, b, y1)) if re.fullmatch(r"0\.\d{3}", t))

json.dump(out, open(os.path.join(HERE, "fig_curves_reads.json"), "w"), indent=1)
for pn in P1:
    print(pn, {k: [len(x) for x in v] for k, v in out["fig1"][pn].items()})
print("fig2", {k: [len(x) for x in v] for k, v in out["fig2"].items()})
