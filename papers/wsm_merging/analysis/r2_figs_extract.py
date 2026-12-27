"""R2: 논문 PDF의 벡터 마커·곡선에서 그림 3(나머지 5개 패널), 그림 5(a–c), 그림 8, 그림 9의 값을 읽는다(C7, C8, C10).

방법은 `wsm_checks.py`의 그림 3·4 읽기와 같다. 격자선(또는 눈금 라벨 중심)의 PDF 좌표와 눈금 값으로 선형 변환을 맞추고,
마커 중심과 폴리라인 꼭짓점을 그 변환으로 환산한다. 읽기 오차는 마커 중심 좌표의 반올림 수준이다.
입력은 `paper/paper.pdf`, 출력은 `r2_figs_extract_results.json`. 실행: python3 r2_figs_extract.py   (analysis/ 폴더에서, pymupdf)
"""
import collections
import json
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
DOC = pymupdf.open(HERE.parent / "paper" / "paper.pdf")


def close(c, ref, tol=0.01):
    return c is not None and len(c) == len(ref) and all(abs(a - b) < tol for a, b in zip(c, ref))


def fit(src, dst):
    n = len(src)
    mx, my = sum(src) / n, sum(dst) / n
    a = sum((s - mx) * (t - my) for s, t in zip(src, dst)) / sum((s - mx) ** 2 for s in src)
    return a, my - a * mx


def lines_of(d):
    pts = []
    for it in d["items"]:
        if it[0] == "l":
            for q in (it[1], it[2]):
                if not pts or abs(pts[-1][0] - q.x) > 1e-6 or abs(pts[-1][1] - q.y) > 1e-6:
                    pts.append((q.x, q.y))
    return pts


def center(d):
    r = d["rect"]
    return ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)


# ------------------------------------------------------------------ 그림 3 (6개 패널, 마커)
def fig3():
    p = DOC[7]
    draws = p.get_drawings()
    words = [(w[0], w[1], w[2], w[3], w[4]) for w in p.get_text("words")]
    # 패널: (이름, x 범위, y 범위)
    panels = {"Overall": (80, 226, 60, 185), "General_KnowledgeReasoning": (236, 382, 60, 185), "LanguageUnderstanding": (392, 540, 60, 185),
              "ProfessionalKnowledge": (80, 226, 190, 284), "Math": (236, 382, 190, 284), "Code": (392, 540, 190, 284)}
    names = {(1.0, 0.0, 0.0): "WSD", (0.502, 0.502, 0.502): "before_merge", (0.58, 0.77, 0.874): "merge8", (0.377, 0.653, 0.822): "merge12",
             (0.216, 0.529, 0.754): "merge16", (0.09, 0.393, 0.671): "merge20"}
    out = {}
    for pn, (x0, x1, y0, y1) in panels.items():
        # y 눈금 라벨: 이 패널 왼쪽 라벨(x0-1..x0+6)의 숫자, 중심 y
        ylab = [((w[1] + w[3]) / 2, float(w[4])) for w in words if x0 - 1 <= w[0] <= x0 + 6 and y0 <= w[1] <= y1 and w[4].replace(".", "").isdigit()
                and (w[2] - w[0]) < 12]
        xlab = [((w[0] + w[2]) / 2, float(w[4])) for w in words if w[4] in ("100", "200", "300", "400", "500") and x0 - 5 <= w[0] <= x1 and 282 < w[1] < 296]
        ay, by = fit([a for a, _ in ylab], [b for _, b in ylab])
        ax, bx = fit([a for a, _ in xlab], [b for _, b in xlab])
        ser = collections.defaultdict(list)
        for d in draws:
            col = tuple(round(v, 3) for v in (d.get("fill") or ()))
            if d["type"] == "fs" and len(d["items"]) == 8 and d["rect"].width < 6 and col in names:
                cx, cy = center(d)
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    ser[names[col]].append((round(ax * cx + bx, 1), round(ay * cy + by, 3)))
        ser = {k: sorted(v) for k, v in ser.items()}
        res = {"y_labels": [b for _, b in ylab], "series": ser}
        at = {k: next((a for t, a in v if abs(t - 400) < 1), None) for k, v in ser.items()}
        res["at_400B"] = at
        res["max"] = {k: max(a for _, a in v) for k, v in ser.items()}
        if at.get("WSD") is not None and at.get("merge16") is not None:
            res["merge16_minus_WSD_at_400B"] = round(at["merge16"] - at["WSD"], 3)
        res["merge_max_minus_WSD_max"] = round(max(v for k, v in res["max"].items() if k.startswith("merge")) - res["max"]["WSD"], 3)
        out[pn] = res
    return out


# ------------------------------------------------------------------ 그림 5 (3패널)
def grid_lines(draws, x0, x1, y0, y1, color, width_max):
    vs, hs = [], []
    for d in draws:
        if d["type"] == "s" and len(d["items"]) == 1 and close(d.get("color"), color, 0.01) and (d.get("width") or 9) < width_max:
            r = d["rect"]
            if r.x0 < x0 - 1 or r.x1 > x1 + 1 or r.y0 < y0 - 1 or r.y1 > y1 + 1:
                continue
            if r.width < 0.5:
                vs.append(r.x0)
            elif r.height < 0.5:
                hs.append(r.y0)
    return sorted(set(round(v, 2) for v in vs)), sorted(set(round(v, 2) for v in hs))


def fig5():
    p = DOC[11]
    draws = p.get_drawings()
    cfg = {  # 패널: 박스, x 눈금 값, y 눈금 값(위에서 아래)
        "a": ((84, 221, 76, 162), [0, 2000, 4000, 6000, 8000, 10000], [60, 55, 50, 45, 40, 35, 30]),
        "b": ((244, 374, 73, 161), [0, 2000, 4000, 6000, 8000, 10000], [60, 55, 50, 45, 40, 35, 30]),
        "c": ((404, 541, 76, 162), [10000, 10020, 10040, 10060, 10080, 10100], [62, 61, 60, 59, 58, 57]),
    }
    out = {}
    for pn, ((x0, x1, y0, y1), xv, yv) in cfg.items():
        vs, hs = grid_lines(draws, x0 - 6, x1 + 2, y0 - 2, y1 + 2, (0.69, 0.69, 0.69), 0.2)
        assert len(vs) == len(xv) and len(hs) == len(yv), (pn, vs, hs)
        ax, bx = fit(vs, xv)
        ay, by = fit(hs, yv)
        series = collections.defaultdict(list)
        for d in draws:
            r = d["rect"]
            if r.x0 < x0 - 2 or r.x1 > x1 + 2 or r.y0 < y0 - 8 or r.y1 > y1 + 2:
                continue
            col = d.get("color")
            fill = d.get("fill")
            if d["type"] == "fs" and len(d["items"]) in (8, 10) and r.width < 6 and fill:  # 마커
                cx, cy = center(d)
                series["marker_%s" % (tuple(round(v, 2) for v in fill),)].append((round(ax * cx + bx, 1), round(ay * cy + by, 2)))
            elif d["type"] == "s" and col and len(d["items"]) >= 2 and (d.get("width") or 0) > 0.3:
                pts = lines_of(d)
                if len(pts) >= 3:
                    series["line_%s_n%d" % (tuple(round(v, 2) for v in col), len(pts))].append([(round(ax * x + bx, 1), round(ay * y + by, 2)) for x, y in pts])
        out[pn] = {"x_grid_pdf": vs, "y_grid_pdf": hs, "series": {k: v for k, v in series.items()}}
    return out


# ------------------------------------------------------------------ 그림 8, 9 (3패널)
def fig89(page_no, ylabels, ytop, ybot):
    p = DOC[page_no - 1]
    draws = p.get_drawings()
    # 패널 x 시작 = 검정 세로 축선
    axes = sorted(d["rect"].x0 for d in draws if d["type"] == "s" and len(d["items"]) == 1 and close(d.get("color"), (0, 0, 0), 0.01)
                  and d["rect"].width < 0.5 and ytop - 5 <= d["rect"].y0 and d["rect"].y1 <= ybot + 5)
    out = {}
    for pn, x0, yl in zip(("down_proj", "gate_proj", "up_proj"), axes, ylabels):
        x1 = x0 + 140
        vs, hs = grid_lines(draws, x0, x1, ytop - 5, ybot + 5, (0.83, 0.83, 0.83), 0.3)
        xv = [4000, 6000, 8000, 10000]
        assert len(vs) == 4 and len(hs) == len(yl), (pn, vs, hs, len(yl))
        ax, bx = fit(vs, xv)
        ay, by = fit(hs, yl)
        series = collections.defaultdict(list)
        for d in draws:
            r = d["rect"]
            if r.x0 < x0 or r.x1 > x1 or r.y0 < ytop - 5 or r.y1 > ybot + 5:
                continue
            fill = d.get("fill")
            if d["type"] == "fs" and fill and r.width < 6 and len(d["items"]) in (1, 8):
                key = {(0.5, 0.5, 0.5): "constant", (0.12, 0.47, 0.71): "merge", (0.84, 0.15, 0.16): "decay"}.get(tuple(round(v, 2) for v in fill))
                if key:
                    cx, cy = center(d)
                    series[key].append((round(ax * cx + bx, 1), round(ay * cy + by, 4)))
        ser = {k: sorted(v) for k, v in series.items()}
        # 감쇠 점은 4개 구간(Decay-4T, 6T, 8T, 10T)이라 토큰 간격이 큰 곳에서 끊어 묶는다
        dec = ser.get("decay", [])
        groups, cur = [], []
        for t, v in dec:
            if cur and t - cur[-1][0] > 600:
                groups.append(cur)
                cur = []
            cur.append((t, v))
        if cur:
            groups.append(cur)
        out[pn] = {"y_labels": yl, "series": ser, "decay_groups": groups}
    return out


def nearest(series, t, tol=30):
    c = [(abs(x - t), x, y) for x, y in series if abs(x - t) <= tol]
    return min(c)[1:] if c else None


def summarize(res):
    """C7, C8, C10에 쓰는 요약. 모든 값은 그림에서 읽은 값."""
    out = {}
    # 그림 3: 패널별 같은 400B 위치 비교(병합 8, 12, 16 가운데 400B에 점이 있는 것)와 최고점 비교
    f3 = {}
    for pn, v in res["fig3"].items():
        at = v["at_400B"]
        avail = {k: a for k, a in at.items() if k.startswith("merge") and a is not None}
        best = max(avail.items(), key=lambda kv: kv[1]) if avail else None
        f3[pn] = {"WSD_400B": at["WSD"], "before_merge_400B": at["before_merge"], "merge_at_400B": avail,
                  "best_merge_minus_WSD_at_400B": None if best is None else round(best[1] - at["WSD"], 2),
                  "max_merge_minus_max_WSD": v["merge_max_minus_WSD_max"]}
    out["fig3_per_panel"] = f3
    # 그림 5a: 감쇠(빨강)와 병합(파랑)을 같은 토큰 위치에서
    a = res["fig5"]["a"]["series"]
    const = [tuple(p) for p in a["marker_(0.5, 0.5, 0.5)"]]
    merge = [tuple(p) for p in a["marker_(0.12, 0.47, 0.71)"]]
    rows = []
    for k, lines in a.items():
        if k.startswith("line_(0.84, 0.15, 0.16)"):
            for ln in lines:
                end = ln[-1]
                m = nearest(merge, end[0], 2)
                c = nearest(const, end[0], 26)
                rows.append({"decay_start": ln[0][0], "decay_end_tok": end[0], "decay_end": end[1],
                             "merge_same_tok": None if m is None else m[1], "const_nearest": None if c is None else [c[0], c[1]],
                             "merge_minus_decay": None if m is None else round(m[1] - end[1], 2)})
    out["fig5a"] = sorted(rows, key=lambda r: r["decay_end_tok"])
    # 그림 5b: 감쇠 뒤 병합(파랑 마커)과 감쇠 끝점
    b = res["fig5"]["b"]["series"]
    out["fig5b_merge_after_decay"] = b.get("marker_(0.12, 0.47, 0.71)")
    out["fig5b_decay_lines_end"] = [[ln[0], ln[-1]] for k, ls in b.items() if k.startswith("line_(0.84") for ln in ls]
    c = res["fig5"]["c"]["series"]
    out["fig5c"] = {"decay_red": c["marker_(1.0, 0.0, 0.0)"], "merge_then_decay_blue": c["marker_(0.29, 0.49, 0.73)"]}
    # 그림 8, 9: 패널별 10000B(또는 마지막 점)에서 병합·상수·감쇠 값
    for fig in ("fig8", "fig9"):
        o = {}
        for pn, v in res[fig].items():
            s = v["series"]
            row = {"constant_last": s["constant"][-1], "merge_last": s["merge"][-1], "n_const": len(s["constant"]), "n_merge": len(s["merge"])}
            row["decay_group_ends"] = [g[-1] for g in v["decay_groups"]]
            row["decay_group_starts"] = [g[0] for g in v["decay_groups"]]
            dd = []
            for g in v["decay_groups"]:
                t_end = g[-1][0]
                m = nearest(s["merge"], t_end, 60)
                cc = nearest(s["constant"], t_end, 30)
                dd.append({"decay_end_tok": t_end, "decay_end": g[-1][1], "merge_nearest": m, "const_nearest": cc})
            row["compare_at_decay_ends"] = dd
            o[pn] = row
        out[fig] = o
        cmp = [(r["decay_end"], r["merge_nearest"][1], r["const_nearest"][1]) for v in o.values() for r in v["compare_at_decay_ends"]]
        out[fig + "_counts"] = {"n_compare": len(cmp), "merge_lt_decay": sum(m < d for d, m, c in cmp), "merge_gt_const": sum(m > c for d, m, c in cmp),
                                "merge_minus_decay_range": [round(min(m - d for d, m, c in cmp), 4), round(max(m - d for d, m, c in cmp), 4)],
                                "const_minus_merge_range": [round(min(c - m for d, m, c in cmp), 4), round(max(c - m for d, m, c in cmp), 4)]}
    return out


def main():
    res = {"fig3": fig3(), "fig5": fig5()}
    res["fig8"] = fig89(24, [[72.5, 70.0, 67.5, 65.0, 62.5, 60.0, 57.5, 55.0, 52.5], [80, 75, 70, 65, 60, 55, 50], [56, 55, 54, 53, 52, 51, 50, 49]], 74, 186)
    res["fig9"] = fig89(25, [[0.918, 0.916, 0.914, 0.912, 0.910, 0.908], [0.878, 0.876, 0.874, 0.872, 0.870, 0.868, 0.866, 0.864],
                            [0.815, 0.810, 0.805, 0.800, 0.795, 0.790, 0.785]], 317, 429)
    res["summary"] = summarize(res)
    (HERE / "r2_figs_extract_results.json").write_text(json.dumps(res, indent=1))
    for pn, v in res["fig3"].items():
        print("fig3", pn, "at400", {k: (None if a is None else round(a, 2)) for k, a in v["at_400B"].items()}, "m16-WSD", v.get("merge16_minus_WSD_at_400B"), "max-max", v["merge_max_minus_WSD_max"])
    print(json.dumps(res["summary"]["fig5a"], indent=0))
    print(json.dumps({k: res["summary"][k] for k in ("fig5b_merge_after_decay", "fig5b_decay_lines_end", "fig5c")}))
    print(json.dumps(res["summary"]["fig8"], indent=0)[:3000])


if __name__ == "__main__":
    main()
