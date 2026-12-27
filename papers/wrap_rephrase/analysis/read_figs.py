"""WRAP(arXiv:2401.16380) 그림 1b, 1c, 2의 벡터 도형에서 값을 읽는다(Anthology PDF, paper/anthology.pdf).

그림은 벡터라서 pymupdf의 get_drawings로 선의 꼭짓점과 막대 사각형을 그대로 얻는다. 축 눈금 글자의 위치로 선형 보정한다.
결과: analysis/fig_reads.json. CPU 1초 안팎.
실행(폴더 안): python3 analysis/read_figs.py
"""
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "anthology.pdf")


def ticks(page, xlim, ylim, labels):
    out = {}
    for w in page.get_text("words"):
        x0, y0, x1, y1, t = w[:5]
        if xlim[0] < (x0 + x1) / 2 < xlim[1] and ylim[0] < (y0 + y1) / 2 < ylim[1] and t in labels:
            out.setdefault(t, []).append(((x0 + x1) / 2, (y0 + y1) / 2))
    return out


def lin(p0, v0, p1, v1):
    k = (v1 - v0) / (p1 - p0)
    return lambda p: v0 + k * (p - p0)


res = {}

# ---- 그림 1b (3쪽): 선 4개, 꼭짓점 17개
pg = doc[2]
xt = ticks(pg, (240, 345), (195, 210), {"100", "200"})
yt = ticks(pg, (238, 250), (90, 200), {"40", "47"})
fx = lin(xt["100"][0][0], 100, xt["200"][0][0], 200)
fy = lin(yt["40"][0][1], 40, yt["47"][0][1], 47)
names = {(0.3, 0.45, 0.69): "WRAP-85B", (0.87, 0.52, 0.32): "C4-85B", (0.33, 0.66, 0.41): "C4-170B", (0.77, 0.31, 0.32): "RW-300B"}
fig1b = {}
for d in pg.get_drawings():
    if d["type"] == "s" and len(d["items"]) > 5:
        key = tuple(round(v, 2) for v in d["color"])
        pts = [d["items"][0][1]] + [it[2] for it in d["items"] if it[0] == "l"]
        # 항목은 (p1,p2) 쌍이 이어지므로 중복 제거
        seq = []
        for it in d["items"]:
            for p in (it[1], it[2]):
                if not seq or (abs(seq[-1][0] - p.x) > 1e-6 or abs(seq[-1][1] - p.y) > 1e-6):
                    seq.append((p.x, p.y))
        fig1b[names[key]] = [[round(fx(x), 1), round(fy(y), 2)] for x, y in seq]
res["fig1b_tokens_acc"] = fig1b

# ---- 그림 1c (3쪽): 막대 7개 (WRAP 3, C4 4), 눈금 0..20
yt = ticks(pg, (395, 410), (100, 200), {"0", "5", "10", "15", "20"})
fyc = lin(yt["0"][0][1], 0, yt["20"][0][1], 20)
labels = ["WRAP 85", "WRAP 35", "WRAP 18", "C4 170", "C4 150", "C4 85", "C4 75"]
tops = {}
for d in pg.get_drawings():
    r = d["rect"]
    if r.width > 8 and abs(r.y1 - 194.4) < 0.5 and r.x0 > 410 and r.x0 < 520:
        k = round(r.x0 / 3) * 3
        tops[k] = min(tops.get(k, 1e9), r.y0)
vals = [round(fyc(194.4) + (194.4 - y) * (20 / (yt["0"][0][1] - yt["20"][0][1])), 2) for _, y in sorted(tops.items())]
res["fig1c_avg_ppl"] = dict(zip(labels, vals))

# ---- 그림 2 (5쪽): 영역 22개 x 3 모델
pg = doc[4]
yt = ticks(pg, (80, 90), (85, 150), {"0", "20", "40", "60"})
fy2 = lin(yt["0"][0][1], 0, yt["60"][0][1], 60)
domains = ["Average", "Wiki", "OWT2", "Books2", "Books", "ArXiv", "StackX", "Github", "Math", "HNews", "Enron", "Pubmed-C", "Ubuntu",
           "Pubmed-A", "FreeLaw", "NIH", "USPTO", "PG-19", "Phil", "Youtube", "OpenSubs", "CC"]
cols = {(0.35, 0.46, 0.64): "C4-170B", (0.8, 0.54, 0.39): "C4-85B", (0.37, 0.62, 0.43): "C4+QA-85B"}
fig2 = {n: {} for n in cols.values()}
bars = [d for d in pg.get_drawings() if d["type"] == "fs" and d["fill"] and tuple(round(v, 2) for v in d["fill"]) in cols and d["rect"].y1 > 140 and d["rect"].y1 < 150 and d["rect"].width > 1]
for name_key, name in cols.items():
    bs = sorted([d["rect"] for d in bars if tuple(round(v, 2) for v in d["fill"]) == name_key], key=lambda r: r.x0)
    assert len(bs) == 22, (name, len(bs))
    for dom, r in zip(domains, bs):
        fig2[name][dom] = round(fy2(r.y0), 2)
res["fig2_ppl"] = fig2
(ROOT / "analysis" / "fig_reads.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res["fig1b_tokens_acc"], indent=None)[:900])
print(res["fig1c_avg_ppl"])
for n, v in fig2.items():
    print(n, v["Average"])
