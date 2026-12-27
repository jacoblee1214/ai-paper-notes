"""논문 PDF의 벡터 그림(그림 1, 6, 19)에서 마커 좌표를 읽어 (학습률 격자 번호, 손실) 값을 복원한다.

그림이 래스터가 아니라 벡터라서 픽셀 판독이 아니라 PDF 그리기 명령(원 마커의 중심)을 읽는다.
교정: 눈금선(y)과 축 라벨 단어, 마커 x 간격(학습률 격자는 2배 간격, 첫 점 1e-3).
검증: 표 1과 표 2의 최소 손실(논문이 숫자로 적은 값)과 대조한다.
실행: PYTHONDONTWRITEBYTECODE=1 python -I analysis/read_figs.py  (pymupdf 필요, 수 초)
"""
import json
import os

import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(HERE, "..", "paper", "paper.pdf")
OUT = os.path.join(HERE, "fig_reads.json")
LR0 = 1e-3  # 격자 첫 점; i번째 점은 LR0 * 2**i


def close(a, b, tol=0.02):
    return all(abs(x - y) < tol for x, y in zip(a, b))


def markers(page):
    """채움색이 선색과 같은 8항목 원 = 데이터 마커, 3항목 fs = 최소 손실 'x' 표시."""
    dr = page.get_drawings()
    pts, mins = [], []
    for x in dr:
        c = x.get("fill")
        if not c or abs(c[0] - c[1]) < 0.02 and abs(c[1] - c[2]) < 0.02:
            continue
        r = x["rect"]
        if x["type"] == "fs" and len(x["items"]) == 8 and r.width < 4:
            pts.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, tuple(round(v, 3) for v in c)))
        elif x["type"] == "fs" and len(x["items"]) == 3:
            mins.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, tuple(round(v, 3) for v in c)))
    return pts, mins


def yaxis(page, x_max):
    """첫 패널의 회색 가로 눈금선과 축 라벨 숫자로 y(pt) -> 손실 선형 교정."""
    lines = []
    for x in page.get_drawings():
        r = x["rect"]
        c = x.get("color")
        if x["type"] == "s" and c and abs(c[0] - 0.69) < 0.01 and r.height < 0.1 and r.width > 50 and r.x0 < x_max:
            lines.append(round(r.y0, 2))
    lines = sorted(set(lines))
    labels = []
    for w in page.get_text("words"):
        try:
            v = float(w[4])
        except ValueError:
            continue
        if 1.5 < v < 8 and w[0] < x_max and (w[3] - w[1]) < 14:
            labels.append(((w[1] + w[3]) / 2, v))
    pairs = []
    for ly, v in labels:
        y = min(lines, key=lambda t: abs(t - ly), default=None)
        if y is not None and abs(y - ly) < 2.5:
            pairs.append((y, v))
    pairs = sorted(set(pairs))
    (y1, v1), (y2, v2) = pairs[0], pairs[-1]
    slope = (v2 - v1) / (y2 - y1)
    return lambda y: v1 + (y - y1) * slope, pairs, (min(lines), max(lines))


def group(pts, panels, idx_of_x):
    out = {}
    for x, y, col in pts:
        p = next(k for k, (a, b) in panels.items() if a <= x < b)
        out.setdefault(p, {}).setdefault(col, []).append((x, y))
    return out


def read_page(page, panels, names, x_ymax, tick_dx):
    pts, mins = markers(page)
    f, pairs, (ytop, ybot) = yaxis(page, x_ymax)
    res = {"y_calibration_pairs": pairs, "y_axis_top_loss": f(ytop), "panels": {}}
    for pname, (a, b) in panels.items():
        pp = [p for p in pts if a <= p[0] < b]
        x0 = min(p[0] for p in pp)
        dx = (max(p[0] for p in pp) - x0) / 7.0
        cols = sorted({p[2] for p in pp})
        curves = {}
        for col in cols:
            nm = names[pname].get(col, str(col))
            cur = {}
            for x, y, c in pp:
                if c != col:
                    continue
                i = int(round((x - x0) / dx))
                cur[i] = round(f(y), 4)
            m = [q for q in mins if a <= q[0] < b and q[2] == col]
            mi = int(round((m[0][0] - x0) / dx)) if m else None
            curves[nm] = {"loss_by_grid_index": dict(sorted(cur.items())), "min_marker_index": mi}
        res["panels"][pname] = {"x0": x0, "dx": dx, "curves": curves}
    return res


def read_fig19(page):
    """그림 19(LionAR, 33쪽): 패널마다 y 축이 다르고 x는 상대 학습률(로그, 10^-2 눈금 + 10^(1/ )). 폭마다 격자가 조금씩 다르다."""
    pts, mins = markers(page)
    # 패널 경계(가로 눈금선 시작 x)와 10^-2 세로 눈금 위치
    panels = {"100_steps": (140, 262, 145.3, 202.41), "1000_steps": (262, 388, 273.0, 308.89), "20000_steps": (388, 515, 400.6, 436.54)}
    PX_PER_DECADE = 202.41 - 154.14  # 1쪽 패널 1의 10^-3 -> 10^-2 눈금 간격(48.27 pt)
    res = {}
    for pname, (a, b, xline, x1e2) in panels.items():
        lines = sorted({round(x["rect"].y0, 2) for x in page.get_drawings()
                        if x["type"] == "s" and x.get("color") and abs(x["color"][0] - 0.69) < 0.01
                        and x["rect"].height < 0.1 and abs(x["rect"].x0 - xline) < 1.5})
        pairs = []
        for w in page.get_text("words"):
            try:
                v = float(w[4])
            except ValueError:
                continue
            if a - 35 < w[0] < xline and 100 < w[1] < 200 and 2 < v < 8:
                ly = (w[1] + w[3]) / 2
                y = min(lines, key=lambda t: abs(t - ly))
                if abs(y - ly) < 2.5:
                    pairs.append((y, v))
        pairs = sorted(set(pairs))
        (y1, v1), (y2, v2) = pairs[0], pairs[-1]
        fy = lambda y: v1 + (y - y1) * (v2 - v1) / (y2 - y1)
        pp = [p for p in pts if a <= p[0] < b]
        cols = sorted({p[2] for p in pp})
        curves = {}
        for k, col in enumerate(cols):
            wname = ["128", "256", "512", "1024", "2048"][k]
            cur = sorted((x, y) for x, y, c in pp if c == col)
            m = [q for q in mins if a <= q[0] < b and q[2] == col][0]
            curves[wname] = {
                "points": [(round(-2 + (x - x1e2) / PX_PER_DECADE, 4), round(fy(y), 4)) for x, y in cur],
                "min_log10_rel_lr": round(-2 + (m[0] - x1e2) / PX_PER_DECADE, 4),
                "min_loss": round(fy(m[1]), 4),
            }
        res[pname] = {"y_calibration_pairs": pairs, "curves": curves}
    return res


def polyline(item_list):
    pts = []
    for it in item_list:
        if it[0] == "l":
            if not pts:
                pts.append((it[1].x, it[1].y))
            pts.append((it[2].x, it[2].y))
    return pts


def read_fig5(page):
    """그림 5(7쪽): 왼쪽 = 상대 가중치 갱신 ||dW||/||W||(로그 y, 파랑 = (eta, lambda), 주황 = (eta/16, 16 lambda)),
    오른쪽 = 배율 s_t (log2 y). 폴리라인 꼭짓점을 읽는다."""
    dr = page.get_drawings()
    byidx = {i: x for i, x in enumerate(dr)}
    out = {}
    # 왼쪽 패널: x 0 -> 149.9, 20 -> 232.5 (눈금 라벨 중심), y: 10^-3 = 104.89, 10^-4 = 123.07 (회색 눈금선)
    fx = lambda x: (x - 149.9) / (232.5 - 149.9) * 20.0   # 단위 1,000 스텝
    fy = lambda y: 10 ** (-3 - (y - 104.89) / (123.07 - 104.89))
    for idx, name in ((62, "rel_update_base"), (63, "rel_update_indep_scaled")):
        pts = polyline(byidx[idx]["items"])
        out[name] = [(round(fx(x) * 1000, 1), float(f"{fy(y):.4g}")) for x, y in pts]
    # 오른쪽 패널: x 0 -> 411.4, 20 -> 494.1 (라벨 중심), y: 2^-1 = 97.97, 2^-4 = 140.17
    gx = lambda x: (x - 411.4) / (494.1 - 411.4) * 20.0
    gy = lambda y: 2.0 ** (-1 - (y - 97.97) / ((140.17 - 97.97) / 3.0))
    pts = polyline(byidx[161]["items"])
    out["s_t"] = [(round(gx(x) * 1000, 1), float(f"{gy(y):.4g}")) for x, y in pts]
    return out


def read_fig4(page):
    """그림 4(6쪽): 가중치 정렬, 갱신 정렬, 정렬 비의 시간 곡선(log2 y). 파랑 = fan_in 128, 주황 = fan_in 2048 (초기 가중치 정렬이
    1/sqrt(C)로 더 작은 쪽이 주황이라는 점으로 확인). 각 패널 x: 0 -> 첫 라벨 중심, 20 -> 마지막 라벨 중심."""
    dr = {i: x for i, x in enumerate(page.get_drawings())}
    panels = {
        "weight_alignment": (25, 26, 145.8, 232.1, 137.37, 11.15, -6.0),     # (파랑 idx, 주황 idx, x(0), x(20), y(2^v0), px/옥타브, v0)
        "update_alignment": (59, 60, 276.8, 363.1, 137.37, 10.70, -6.0),
        "alignment_ratio": (86, 87, 407.8, 494.05, 132.34, 10.31, 0.0),
    }
    out = {}
    for name, (ib, io, x0, x20, y0, ppo, v0) in panels.items():
        out[name] = {}
        for label, idx in (("fan_in_128", ib), ("fan_in_2048", io)):
            pts = polyline(dr[idx]["items"])
            out[name][label] = [(round((x - x0) / (x20 - x0) * 20000, 1), round(v0 - (y - y0) / ppo, 4)) for x, y in pts]
    return out


def main():
    d = pymupdf.open(PDF)
    # 그림 1 (1쪽): 패널 3개, 폭 5개
    w5 = lambda cs: dict(zip(cs, ["128", "256", "512", "1024", "2048"]))
    names1 = {
        "independent": w5([(0.392, 0.561, 1.0), (0.514, 0.647, 1.0), (0.635, 0.737, 1.0), (0.757, 0.824, 1.0), (0.878, 0.914, 1.0)]),
        "standard": w5([(0.471, 0.369, 0.941), (0.576, 0.494, 0.953), (0.682, 0.62, 0.965), (0.788, 0.749, 0.976), (0.894, 0.875, 0.988)]),
        "no_wd": w5([(0.863, 0.149, 0.498), (0.89, 0.318, 0.6), (0.918, 0.49, 0.698), (0.945, 0.659, 0.8), (0.973, 0.831, 0.898)]),
    }
    panels1 = {"independent": (140, 262), "standard": (262, 383), "no_wd": (383, 510)}
    fig1 = read_page(d[0], panels1, names1, 150, None)
    # 그림 6 (8쪽)
    w3 = lambda cs, tag: {c: f"{tag}|{w}" for c, w in zip(cs, ["1x", "4x", "16x"])}
    names6 = {
        "indep_mup": w3([(0.392, 0.561, 1.0), (0.573, 0.694, 1.0), (0.757, 0.824, 1.0)], "indep_mup_10pct"),
        "no_mup_linear_warmup": {**w3([(0.392, 0.561, 1.0), (0.573, 0.694, 1.0), (0.757, 0.824, 1.0)], "10pct"),
                                 **w3([(0.863, 0.149, 0.498), (0.902, 0.404, 0.647), (0.945, 0.659, 0.8)], "50pct")},
        "no_mup_extra_warmup": {**w3([(0.471, 0.369, 0.941), (0.627, 0.557, 0.957), (0.788, 0.749, 0.976)], "exp50"),
                                **w3([(0.996, 0.38, 0.0), (0.996, 0.565, 0.298), (1.0, 0.753, 0.6)], "decayaway")},
    }
    # 그림 6의 가운데 패널은 색이 겹쳐 (파랑 = 10 %, 분홍 = 50 %) 패널 안에서만 구분된다
    panels6 = {"indep_mup": (140, 262), "no_mup_linear_warmup": (262, 383), "no_mup_extra_warmup": (383, 510)}
    fig6 = read_page(d[7], panels6, names6, 145, None)
    fig19 = read_fig19(d[32])
    fig5 = read_fig5(d[6])
    fig4 = read_fig4(d[5])
    json.dump({"fig1": fig1, "fig6": fig6, "fig19": fig19, "fig5": fig5, "fig4": fig4}, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("saved", OUT)


if __name__ == "__main__":
    main()
