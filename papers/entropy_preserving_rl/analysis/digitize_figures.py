"""원문 PDF(arXiv v1)의 벡터 그림 4-6(쪽 8)과 그림 1 아래 줄(쪽 2)에서 곡선·점을 읽는다. 결과는 digitize_results.json.

그림 4(AppWorld, Qwen3-8B), 그림 5(AppWorld, Qwen3-32B), 그림 6(AIME, Qwen3-8B): 각 3칸(검증 점수 둘, 엔트로피).
색 = 알고리즘: 파랑 GRPO, 주황 REPO-R, 초록 DAPO, 빨강 ADAPO, 보라 GSPO(그림 4) 또는 RLOO(그림 5, 6). 범례 색은 쪽 8 범례 글자 순서로 확인했다.
축 보정은 눈금 글자(pdf 텍스트)의 중심 좌표로 한다. 그림 1 아래 줄은 각 칸의 점(투명 마커) 중심을 읽는다.

실행: python3 -I analysis/digitize_figures.py   (pymupdf, numpy, 약 20 MB)
"""
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pymupdf

HERE = Path(__file__).parent
doc = pymupdf.open(HERE.parent / "paper" / "paper.pdf")
COL = {
    "GRPO": (0.12, 0.47, 0.71),
    "REPO-R": (1.0, 0.5, 0.05),
    "DAPO": (0.17, 0.63, 0.17),
    "ADAPO": (0.84, 0.15, 0.16),
    "GSPO/RLOO": (0.58, 0.4, 0.74),
}


def near(a, b, tol=0.02):
    return a is not None and all(abs(x - y) < tol for x, y in zip(a, b))


def num_words(page, x0, x1, y0, y1, horizontal=True):
    out = []
    for w in doc[page - 1].get_text("words"):
        try:
            v = float(w[4].replace(",", ""))
        except ValueError:
            continue
        if horizontal and (w[3] - w[1]) > 10:
            continue
        if x0 <= (w[0] + w[2]) / 2 <= x1 and y0 <= (w[1] + w[3]) / 2 <= y1:
            out.append((v, (w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
    return out


def calib(page, px0, px1, py0, py1):
    """패널 영역 [px0,px1]x[py0,py1](쪽 좌표)에서 눈금 글자로 x, y 보정 함수를 만든다."""
    xt = num_words(page, px0 - 6, px1 + 6, py1 + 2, py1 + 14)
    yt = num_words(page, px0 - 24, px0 - 1, py0 - 6, py1 + 2)
    ax, bx = np.polyfit([v for v, _, _ in xt], [c for _, c, _ in xt], 1)
    ay, by = np.polyfit([v for v, _, _ in yt], [c for _, _, c in yt], 1)
    return (lambda p: (p - bx) / ax), (lambda p: (p - by) / ay), len(xt), len(yt)


def curves_in(page, rect):
    """rect = (x0, y0, x1, y1) 안의 곡선 경로를 색별로 모은다."""
    got = {}
    for d in doc[page - 1].get_drawings():
        if d["type"] != "s" or d["color"] is None or len(d["items"]) < 5:
            continue
        r = d["rect"]
        if r.x0 >= rect[0] - 1 and r.x1 <= rect[2] + 1 and r.y0 >= rect[1] - 1 and r.y1 <= rect[3] + 1:
            for name, c in COL.items():
                if near(d["color"], c):
                    pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
                    got[name] = (np.array([p.x for p in pts]), np.array([p.y for p in pts]))
    return got


# 패널 영역: (쪽 좌표의 대략 상자). 그림 4: y 325-392, 그림 5: y 432-512, 그림 6: y 560-635. x: 145-234, 273-361, 400-488(그림 5는 142-233, 270-360, 397-488)
FIGS = {
    "fig4": {"label": "Qwen3-8B AppWorld", "y": (325, 390), "x": [(145.9, 233.9), (273.1, 361.2), (400.3, 488.4)], "gsp": "GSPO"},
    "fig5": {"label": "Qwen3-32B AppWorld", "y": (438, 510), "x": [(142.7, 233.0), (270.1, 360.4), (397.4, 487.8)], "gsp": "RLOO"},
    "fig6": {"label": "Qwen3-8B AIME", "y": (565, 634), "x": [(145.9, 233.9), (273.1, 361.2), (400.3, 488.4)], "gsp": "RLOO"},
}
PANELS = {
    "fig4": ["Test Normal TGC", "Test Challenge TGC", "Entropy"],
    "fig5": ["Test Normal TGC", "Test Challenge TGC", "Entropy"],
    "fig6": ["AIME 2024 pass@1", "AIME 2025 pass@1", "Entropy"],
}
OUT = {}
for fig, cfg in FIGS.items():
    OUT[fig] = {"label": cfg["label"]}
    for (x0, x1), pname in zip(cfg["x"], PANELS[fig]):
        y0, y1 = cfg["y"]
        # 곡선 상자는 y 범위를 넉넉히 잡고, 보정은 축 글자로
        sx, sy, nx, ny = calib(8, x0, x1, y0, y1 + 0)
        cs = curves_in(8, (x0 - 2, y0 - 12, x1 + 2, y1 + 4))
        panel = {"calib_ticks": [nx, ny], "curves": {}}
        for name, (X, Y) in cs.items():
            label = cfg["gsp"] if name == "GSPO/RLOO" else name
            it, v = sx(X), sy(Y)
            panel["curves"][label] = {
                "n_points": int(len(v)),
                "iter_first": round(float(it[0]), 1),
                "iter_last": round(float(it[-1]), 1),
                "first": round(float(v[0]), 4),
                "last": round(float(v[-1]), 4),
                "max": round(float(v.max()), 4),
                "iter_at_max": round(float(it[int(v.argmax())]), 1),
                "points": [[round(float(a), 2), round(float(b), 5)] for a, b in zip(it, v)],
            }
        OUT[fig][pname] = panel

# 그림 1 아래 줄(쪽 2): 칸별 점 중심(x = 누적 엔트로피, y = 시험 정확도). 눈금 글자(x: 0과 70/50/80, y: 0.0과 0.9/0.7/0.8)로 보정한다.
page = doc[1]
ds = [d for d in page.get_drawings() if d["type"] == "fs" and len(d["items"]) == 8 and d["rect"].y0 > 165 and d["rect"].y1 < 245]
PAN1 = [("Qwen3-32B AppWorld TN", 110, 245, 70.0, 0.9), ("Qwen3-8B AppWorld TN", 245, 380, 50.0, 0.7), ("Qwen3-8B AIME24", 380, 520, 80.0, 0.8)]
OUT["fig1_bottom"] = {}
for name, cx0, cx1, xmax, ymax in PAN1:
    xt = num_words(2, cx0, cx1, 238, 252)
    yt = num_words(2, cx0, cx0 + 14, 165, 246)
    xt = [t for t in xt if t[0] in (0.0, xmax)]
    yt = [t for t in yt if t[0] in (0.0, ymax)]
    ax, bx = np.polyfit([v for v, _, _ in xt], [c for _, c, _ in xt], 1)
    ay, by = np.polyfit([v for v, _, _ in yt], [c for _, _, c in yt], 1)
    pts = []
    for d in ds:
        r = d["rect"]
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if cx0 + 12 <= cx < cx1 and r.y0 > 165:
            black = d["color"] is not None and sum(d["color"]) < 0.05
            pts.append(((cx - bx) / ax, (cy - by) / ay, int(black), d["fill"]))
    OUT["fig1_bottom"][name] = {
        "n_markers": len(pts),
        "n_highlight": int(sum(p[2] for p in pts)),
        "points": [[round(float(p[0]), 3), round(float(p[1]), 4), p[2], [round(c, 2) for c in p[3]]] for p in pts],
    }

(HERE / "digitize_results.json").write_text(json.dumps(OUT, ensure_ascii=False))
for fig in ("fig4", "fig5", "fig6"):
    for pn, pv in OUT[fig].items():
        if pn == "label":
            continue
        print(fig, pn, pv["calib_ticks"], {k: (v["n_points"], v["first"], v["last"], v["max"]) for k, v in pv["curves"].items()})
for k, v in OUT["fig1_bottom"].items():
    print(k, v["n_markers"], v["n_highlight"], len({tuple(p[3]) for p in v["points"]}))
