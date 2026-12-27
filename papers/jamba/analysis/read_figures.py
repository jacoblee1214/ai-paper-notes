"""논문 그림 2, 3, 4의 벡터 그래픽에서 막대·선·칸 색을 읽어 숫자로 바꾼다 (analysis/fig_reads.json).

논문 PDF(paper/paper.pdf, arXiv v2)가 필요하다: curl -L -o paper/paper.pdf https://arxiv.org/pdf/2403.19887
눈금(축 격자선) 좌표로 쪽 좌표(pt)를 값으로 환산한다. 읽기 오차는 막대 높이 약 0.2 pt 이내(그림 2에서 약 0.3K, 그림 3에서 약 7 t/s).
그림 4(히트맵)는 칸 색을 색 막대(위가 1.0, 아래가 0.0, 선형 가정)의 가장 가까운 색으로 되돌린 추정값이다(오차 약 ±0.02).

실행: python3 -I analysis/read_figures.py   (pymupdf, numpy)
"""
import json
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
out = {}

# ---- 그림 2 (5쪽): 막대 높이. 격자선 y=637.2(0K)와 540.2(140K)
p = doc[4]
bars = []
for dr in p.get_drawings():
    f, r = dr.get("fill"), dr["rect"]
    if f and tuple(round(c, 2) for c in f) == (0.26, 0.52, 0.96) and r.width > 30 and 500 < r.y0 < 660:
        bars.append(r)
bars.sort(key=lambda r: r.x0)
y0, y140 = 637.2, 540.2
out["fig2_K_tokens"] = dict(zip(["Llama-2 70B", "Mixtral 8x7B", "Jamba"], [round((y0 - r.y0) / (y0 - y140) * 140, 1) for r in bars]))

# ---- 그림 3a (6쪽): 막대. 격자선 y=331.0(0), 315.5(500)
p = doc[5]
cols = {(0.26, 0.52, 0.96): "Llama-2 13B", (0.92, 0.26, 0.21): "Llama-2 70B", (0.98, 0.74, 0.02): "Mixtral 8x7B", (0.2, 0.66, 0.33): "Jamba"}
per_pt = 500 / 15.5
res = {v: [] for v in cols.values()}
for dr in p.get_drawings():
    f, r = dr.get("fill"), dr["rect"]
    if f and 140 < r.x0 < 300 and 270 < r.y0 < 335 and 3 < r.width < 6 and 330 < r.y1 < 331.5:
        c = tuple(round(x, 2) for x in f)
        if c in cols and r.height < 60:
            res[cols[c]].append((r.x0, (330.8 - r.y0) * per_pt))
bs = ["1", "2", "4", "8", "16"]
fig3a = {}
for k, v in res.items():
    v = sorted(v)
    # 검은 테두리 사각형과 색 사각형이 겹쳐 잡히므로 색 칸(너비 약 4.2)만 쓴다
    fig3a[k] = {bs[i]: round(t) for i, (_, t) in enumerate(v)}
out["fig3a_tokens_per_s"] = fig3a

# ---- 그림 3b: 꺾은선. y격자 330.3(0), 311.9(500). x는 1K..128K 8점
fig3b = {}
names = {(0.26, 0.52, 0.96): "Llama-2 13B", (0.92, 0.26, 0.21): "Llama-2 70B", (0.98, 0.74, 0.02): "Mixtral 8x7B", (0.2, 0.66, 0.33): "Jamba"}
for dr in p.get_drawings():
    if dr.get("color") and dr.get("fill") is None and dr["rect"].x0 > 300 and dr["rect"].width > 40:
        c = tuple(round(v, 2) for v in dr["color"])
        if c not in names:
            continue
        pts = []
        for it in dr["items"]:
            if it[0] == "l":
                if not pts:
                    pts.append(it[1])
                pts.append(it[2])
        if len(pts) >= 5:
            fig3b[names[c]] = [round((330.3 - q.y) / 18.35 * 500) for q in pts]
out["fig3b_tokens_per_s_1K_to_128K"] = fig3b

# ---- 그림 4 (8쪽): 히트맵 66칸(11 깊이 x 6 길이)
p = doc[7]
im = p.get_images(full=True)[0]
pix = pymupdf.Pixmap(doc, im[0])
bar = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)[:, pix.width // 2, :] / 255.0
cells = [(x["rect"], x["fill"]) for x in p.get_drawings() if x.get("fill") and round(x["rect"].width) == 44 and round(x["rect"].height) == 12]
xs = sorted({round(r.x0) for r, _ in cells})
ys = sorted({round(r.y0) for r, _ in cells})
M = np.zeros((len(ys), len(xs)))
for r, f in cells:
    k = int(np.argmin(((bar - np.array(f[:3])) ** 2).sum(1)))
    M[ys.index(round(r.y0)), xs.index(round(r.x0))] = 1 - k / (len(bar) - 1)
out["fig4_niah_score_est"] = np.round(M, 3).tolist()

(ROOT / "analysis" / "fig_reads.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: (v if k != "fig4_niah_score_est" else f"{M.shape} mean {M.mean():.3f}") for k, v in out.items()}, indent=1))
