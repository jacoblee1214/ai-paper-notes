"""Mr Dre arXiv v2 그림 6(Reflect)·그림 7(Content1)의 coverage 열에서 오차 막대(표준오차)와 점 값을 PDF 벡터에서 읽는다.
눈금선 y좌표와 눈금 라벨로 pt를 %p로 환산하고, 인쇄된 점 라벨과 비교해 검증한다. Core Set 75문항, 회차 1-4.
실행: 저장소 루트에서  python3 -I mr_dre/analysis/extract_fig67_se.py
"""
import json, os, re
import fitz  # pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(os.path.dirname(HERE), "paper", "paper.pdf")
doc = fitz.open(PDF)
AG = ["OpenAI DR", "Sonar DR", "LC ODR", "Tongyi DR", "DR Tulu"]


def panels(page):
    """coverage 열(x0≈95.8)의 흰 사각형 5개 = 패널."""
    rs = []
    for d in page.get_drawings():
        r = d["rect"]
        if d.get("fill") == (1.0, 1.0, 1.0) and abs(r.x0 - 95.83) < 1.0 and 85 < r.width < 95 and 60 < r.height < 80:
            rs.append(r)
    rs.sort(key=lambda r: r.y0)
    return rs


def read(page_no, tag):
    page = doc[page_no]
    words = page.get_text("words")
    out = {}
    for ai, r in enumerate(panels(page)):
        # 눈금선: 패널 안 가로선
        ys = set()
        for d in page.get_drawings():
            for it in d["items"]:
                if it[0] == "l" and abs(it[1].y - it[2].y) < 0.01 and r.y0 - 0.5 <= it[1].y <= r.y1 + 0.5:
                    if abs(it[1].x - r.x0) < 1.0 and abs(it[2].x - r.x1) < 1.0 or abs(it[2].x - r.x0) < 1.0 and abs(it[1].x - r.x1) < 1.0:
                        ys.add(round(it[1].y, 2))
        ys = sorted(ys, reverse=True)  # 아래(작은 값)부터
        tl = [(( w[1] + w[3]) / 2, float(w[4][:-1])) for w in words
              if re.fullmatch(r"\d+%", w[4]) and w[2] < r.x0 + 1 and w[0] > r.x0 - 30 and r.y0 - 5 <= (w[1] + w[3]) / 2 <= r.y1 + 5]
        # 눈금선과 라벨 짝짓기
        pairs = []
        for y in ys:
            c = min(tl, key=lambda t: abs(t[0] - y), default=None)
            if c and abs(c[0] - y) < 4:
                pairs.append((y, c[1]))
        if len(pairs) < 2:
            out[AG[ai]] = {"error": "눈금 짝 부족", "ys": ys, "tl": tl}
            continue
        (ya, va), (yb, vb) = pairs[0], pairs[-1]
        k = (vb - va) / (yb - ya)  # %p per pt (y는 아래로 증가하므로 음수)
        # 오차 막대: 패널 안 파랑 세로선
        segs = {}
        for d in page.get_drawings():
            col = d.get("color")
            if col is None or max(col) - min(col) < 0.1:  # 검정·회색(축, 눈금) 제외
                continue
            for it in d["items"]:
                if it[0] == "l" and abs(it[1].x - it[2].x) < 0.01 and r.x0 < it[1].x < r.x1 and r.y0 - 8 <= min(it[1].y, it[2].y) and max(it[1].y, it[2].y) <= r.y1 + 8:
                    segs.setdefault(round(it[1].x, 0), set()).add((round(min(it[1].y, it[2].y), 1), round(max(it[1].y, it[2].y), 1)))
        res = {}
        for x, ss in sorted(segs.items()):
            rows = []
            for (y0, y1) in sorted(ss):
                if y1 - y0 < 0.4:
                    continue
                mid = (y0 + y1) / 2
                rows.append({"value": round(va + (mid - ya) * k, 1), "se_pp": round(abs((y1 - y0) / 2 * k), 2)})
            res[int(x)] = rows
        out[AG[ai]] = {"pp_per_pt": round(abs(k), 4), "grid_pairs": pairs, "bars_by_x": res}
    return out


R = {"fig7_content1": read(27, "fig7"), "fig6_reflect": read(26, "fig6")}
json.dump(R, open(os.path.join(HERE, "fig67_se_results.json"), "w"), ensure_ascii=False, indent=1)
for f, d in R.items():
    print(f)
    for a, v in d.items():
        print(" ", a, v if "error" in v else {"k": v["pp_per_pt"], "bars": v["bars_by_x"]})
