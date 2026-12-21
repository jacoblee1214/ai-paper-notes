"""논문 PDF의 벡터 그림(그림 2-7)에서 곡선 값을 읽는다. 래스터 판독이 아니라 PDF 안의 선분 좌표를 축 눈금 글자 위치로 보정한다.
검증: 표 1·4·6의 고벌점 평균(Conf, PC, U)과 맞춰 본다(analysis/recompute_figures.py).
실행: python3 -I analysis/digitize_figures.py   -> analysis/figure_curves.json
논문 PDF는 paper/paper.pdf(저장소에는 커밋되며 게시본에는 넣지 않는다). 없으면 README의 curl 명령으로 받는다.
"""
import json
import os
import re
import warnings

warnings.filterwarnings("ignore")
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(os.path.dirname(HERE), "paper", "paper.pdf")
GRID = [0, 0.01, 0.1, 0.25, 0.5, 0.75, 1, 2, 5, 10, 20, 50, 100]
LEGEND10 = ["GPT-5-mini", "GPT-5-nano", "GPT-4.1-mini", "DeepSeek-V3.2", "DeepSeek-V3.2-Think", "Qwen3-Next-Think",
            "Gemini-2.5-Flash", "Gemini-3-Flash", "Gemma-3n-E4B", "Llama-4-Maverick"]
LEGEND9 = [m for m in LEGEND10 if m != "Gemini-2.5-Flash"]  # 그림 7은 Gemini-2.5-Flash가 없다
DATASETS = ["HLE", "GPQA", "GSM8K"]


def num(s):
    s = s.replace("−", "-")
    try:
        return float(s)
    except ValueError:
        return None


def digitize(page, models, row_names, neg_rows=()):
    dr = page.get_drawings()
    rects = []
    for d in dr:
        if d["type"] in ("f", "fs") and len(d["items"]) == 1 and d["items"][0][0] == "re":
            r = d["items"][0][1]
            if 60 < r.width < 160 and 40 < r.height < 140:
                rects.append(r)
    # 패널은 가로 3개 x 세로 행 여러 개. 위에서 아래, 왼쪽에서 오른쪽
    rects.sort(key=lambda r: (round(r.y0 / 20), r.x0))
    rows = {}
    for r in rects:
        rows.setdefault(round(r.y0 / 20), []).append(r)
    rowlist = [sorted(v, key=lambda r: r.x0) for k, v in sorted(rows.items()) if len(v) == 3]
    assert len(rowlist) == len(row_names), (len(rowlist), row_names)
    # 범례 색: 범례 마커는 x가 가장 오른쪽인 fs 항목들
    leg = [(d["rect"].y0, tuple(round(x, 3) for x in d["fill"])) for d in dr
           if d["type"] == "fs" and d.get("fill") and d["rect"].x0 > 455 and d["rect"].width < 9]
    leg.sort()
    cols_in_order = []
    for _, c in leg:
        if c not in cols_in_order:
            cols_in_order.append(c)
    assert len(cols_in_order) == len(models), (len(cols_in_order), len(models))
    cmap = dict(zip(cols_in_order, models))
    polys = []
    for d in dr:
        if d["type"] == "s" and len(d["items"]) == 12 and d.get("color"):
            pts = [d["items"][0][1]] + [it[2] for it in d["items"] if it[0] == "l"]
            polys.append((tuple(round(x, 3) for x in d["color"]), [(q.x, q.y) for q in pts]))
    words = page.get_text("words")
    out = {}
    for ri, (rname, rcols) in enumerate(zip(row_names, rowlist)):
        y0, y1 = rcols[0].y0 - 6, rcols[0].y1 + 6
        ticks = []
        for w in words:
            v = num(w[4])
            if v is not None and w[0] < rcols[0].x0 and w[2] > rcols[0].x0 - 40 and y0 <= (w[1] + w[3]) / 2 <= y1:
                ticks.append((v, (w[1] + w[3]) / 2))
        ticks = sorted(set(ticks))
        if rname in neg_rows:
            # 이 행은 마이너스 기호가 PDF에서 글자로 빠져 있다. 위에서 아래로 1.0, 0.5, 0.0, -0.5, -1.0
            by_y = sorted(ticks, key=lambda t: t[1])
            ticks = sorted((v if i <= 2 else -v, y) for i, (v, y) in enumerate(by_y))
        assert len(ticks) >= 2, (rname, ticks)
        (va, ya), (vb, yb) = ticks[0], ticks[-1]
        slope = (vb - va) / (yb - ya)
        rc_y0 = min(r.y0 for r in rowlist[ri:ri + 1][0]); rc_y1 = rcols[0].y1
        for ci, rect in enumerate(rcols):
            for col, pts in polys:
                mx, my = sum(x for x, _ in pts) / 13, sum(y for _, y in pts) / 13
                # 열은 x 중앙으로, 행은 가장 가까운 패널 중심으로 정한다(축 밖으로 나간 곡선도 잡기 위해)
                ncenter = min(range(len(rowlist)), key=lambda k: abs((rowlist[k][0].y0 + rowlist[k][0].y1) / 2 - my))
                if col in cmap and rect.x0 <= mx <= rect.x1 and ncenter == ri:
                    vals = [round(va + (y - ya) * slope, 4) for _, y in pts]
                    out.setdefault(rname, {}).setdefault(DATASETS[ci], {})[cmap[col]] = vals
    return out, [(round(va, 3), round(ya, 1)) for va, ya in [ticks[0], ticks[-1]]]


res = {}
doc = pymupdf.open(PDF)
# page index: Anthology PDF 쪽 번호(1부터)
spec = {
    "fig4_pc": (4, LEGEND10, ["pc"], 0),
    "fig5_metrics": (6, LEGEND10, ["conf", "auarc", "ece", "brier"], 0),
    "fig7_useconf": (8, LEGEND9, ["abstain", "nreg", "pc"], 0),
}
for name, (pg, models, rows, _) in spec.items():
    res[name], _ticks = digitize(doc[pg - 1], models, rows)
# 그림 3(정규화 효용)은 3쪽 두 번째 행이라 따로: 같은 쪽에 그림 2와 3이 같이 있다
page3 = doc[2]
res["fig2_conf"], _ = digitize(page3, LEGEND10, ["conf", "norm_utility"], neg_rows=("norm_utility",))
res["fig3_norm_utility"] = {"norm_utility": res["fig2_conf"].pop("norm_utility")}
res["fig6"], _ = digitize(doc[6], LEGEND10, ["avg_points", "nreg"])
res["fig6"].pop("avg_points")  # 마이너스가 빠진 눈금이라 쓰지 않는다
res["grid"] = GRID
json.dump(res, open(os.path.join(HERE, "figure_curves.json"), "w"), ensure_ascii=False, indent=0)
for k, v in res.items():
    if k == "grid":
        continue
    print(k, {r: {d: len(m) for d, m in dd.items()} for r, dd in v.items()})
