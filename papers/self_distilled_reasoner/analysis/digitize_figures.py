"""원문 PDF(arXiv v4)의 벡터 그림 3(쪽 6), 그림 4·5(쪽 8)에서 점(마커 중심)을 읽어 digitize_results.json에 저장한다.

색: 파랑 (0.12,0.47,0.71), 빨강 (0.84,0.15,0.16), 회색 (0.5,0.5,0.5). 마커는 채운 도형이고 중심이 데이터 점이다.
축 보정은 눈금 글자(pdf 텍스트)의 중심 좌표 최소제곱으로 한다. 범례 의미는 쪽 6·8 범례 글자 순서로 확인했다.
  그림 3: 빨강 = GRPO, 파랑 = OPSD (Qwen3-1.7B). 그림 4: 빨강 = 클리핑 없음, 파랑 = 클리핑 있음. 그림 5: 빨강 = 생성 길이 4096, 파랑 = 1024.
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
RED, BLUE, GRAY = (0.84, 0.15, 0.16), (0.12, 0.47, 0.71), (0.5, 0.5, 0.5)


def near(a, b, tol=0.02):
    return a is not None and all(abs(x - y) < tol for x, y in zip(a, b))


def nums(page, x0, x1, y0, y1):
    out = []
    for w in doc[page - 1].get_text("words"):
        cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            try:
                out.append((float(w[4]), cx, cy))
            except ValueError:
                pass
    return out


def panel(page, px, py, xlab, ylab, colors, grid25=False):
    """px=(x0,x1) 패널 가로 범위, py=(y0,y1) 세로 범위(쪽 좌표). xlab/ylab: 눈금 글자 상자."""
    xt = nums(page, *xlab)
    yt = nums(page, *ylab)
    ax, bx = np.polyfit([v for v, _, _ in xt], [c for _, c, _ in xt], 1)
    ay, by = np.polyfit([v for v, _, _ in yt], [c for _, _, c in yt], 1)
    pts = {}
    for d in doc[page - 1].get_drawings():
        if d["type"] != "fs" or d["fill"] is None:
            continue
        r = d["rect"]
        if not (px[0] - 4 <= r.x0 and r.x1 <= px[1] + 4 and py[0] - 4 <= r.y0 and r.y1 <= py[1] + 4):
            continue
        if not (2.0 < r.width < 4.5 and 1.0 < r.height < 4.5):
            continue
        for name, c in colors.items():
            if near(d["fill"], c):
                pts.setdefault(name, []).append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    out = {}
    for name, p in pts.items():
        p = sorted(p)
        out[name] = [[round((x - bx) / ax, 3), round((y - by) / ay, 3)] for x, y in p]
        if grid25:  # 범례 마커 제외: 학습 스텝 0, 25, ..., 100 위의 점만
            out[name] = [q for q in out[name] if abs(q[0] / 25 - round(q[0] / 25)) < 0.02]
    return out


res = {}
C3 = {"GRPO": RED, "OPSD": BLUE}
# 그림 3 (쪽 6): 칸 5개. 범례 마커(y>160)는 세로 범위로 제외
for name, px, ylab in [
    ("AIME24", (76, 155), (62, 76, 80, 146)),
    ("AIME25", (176, 255), (162, 176, 76, 146)),
    ("HMMT25", (276, 355), (262, 276, 76, 146)),
]:
    res["fig3_" + name] = panel(6, px, (79, 148), (px[0] - 2, px[1] + 2, 147, 156), ylab, C3)
res["fig3_Average_tokens_x1e6"] = panel(6, (376, 455), (79, 148), (376, 440, 147, 156), (362, 376, 80, 146), C3)
res["fig3_ZeroStdFrac"] = panel(6, (476, 535), (79, 148), (476, 535, 147, 156), (460, 474, 80, 148), {"GRPO": GRAY})
C45 = {"no_clip_or_len4096": RED, "clip_or_len1024": BLUE}
res["fig4_AIME24_clip"] = panel(8, (124, 238), (329, 413), (124, 240, 413, 421), (110, 123, 330, 413), C45, True)
res["fig5_AIME25_len"] = panel(8, (330, 422), (80, 155), (330, 422, 155, 163), (316, 329, 76, 156), C45, True)
res["fig5_AIME24_len"] = panel(8, (444, 537), (80, 155), (444, 537, 155, 163), (430, 443, 80, 150), C45, True)
(HERE / "digitize_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
for k, v in res.items():
    print(k)
    for n, p in v.items():
        print("  ", n, [(round(a, 2), round(b, 2)) for a, b in p])
