"""논문 그림 2-4(벡터 플롯)의 SVG에서 막대별 사람 성공률과 오차 막대(±1 SD)를 읽어 JSON으로 저장한다.
사용: python3 -I extract_fig_points.py <paper.pdf> <out.json>   (pdftocairo 필요, 모델·네트워크 호출 없음)
그림 좌표는 회색 점선 격자선(0..100)으로 보정한다."""
import re, sys, json, subprocess, tempfile, os
from collections import defaultdict

pdf, out = sys.argv[1], sys.argv[2]
PAGES = {"fig2": 5, "fig3": 7, "fig4": 8}   # ACL 판 쪽 번호
BLUE = "rgb(12.156677%, 46.665955%, 70.587158%)"
GRAY = "rgb(69.018555%, 69.018555%, 69.018555%)"
num = r"-?\d+\.?\d*(?:e-?\d+)?"

def parse(svg):
    groups = defaultdict(lambda: {"hgrid": [], "line": None, "bars": []})
    for m in re.finditer(r"<path ([^>]*)/>", svg):
        a = m.group(1)
        t = re.search(r'transform="matrix\(([^)]*)\)"', a)
        d = re.search(r' d="([^"]*)"', a)
        if not t or not d:
            continue
        key = t.group(1)
        pts = [(float(x), float(y)) for x, y in re.findall(r"(%s) (%s)" % (num, num), d.group(1))]
        if f'stroke="{GRAY}"' in a and len(pts) == 2 and abs(pts[0][1] - pts[1][1]) < 1e-6 and abs(pts[0][0] - pts[1][0]) > 50:
            groups[key]["hgrid"].append(pts[0][1])
        elif f'stroke="{BLUE}"' in a and 'stroke-width="2"' in a:
            if len(pts) == 2 and abs(pts[0][0] - pts[1][0]) < 1e-6:
                groups[key]["bars"].append((pts[0][0], pts[0][1], pts[1][1]))
            elif len(pts) >= 3:
                groups[key]["line"] = pts
    return groups

res = {}
tmp = tempfile.mkdtemp()
for name, page in PAGES.items():
    svgf = os.path.join(tmp, f"{name}.svg")
    subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), pdf, svgf], check=True)
    g = parse(open(svgf).read())
    plots = []
    for key, v in g.items():
        if v["line"] is None or len(v["hgrid"]) < 6:
            continue
        ys = sorted(set(round(y, 3) for y in v["hgrid"]))
        y0, y100 = ys[0], ys[-1]
        f = lambda y: (y - y0) / (y100 - y0) * 100
        pts = sorted(v["line"])
        bars = {round(x, 2): (f(a), f(b)) for x, a, b in v["bars"]}
        rows = []
        for x, y in pts:
            lo, hi = bars.get(round(x, 2), (None, None))
            sd = abs(hi - lo) / 2 if lo is not None else None
            rows.append({"human": round(f(y), 2), "sd": None if sd is None else round(sd, 2)})
        plots.append({"tx": key, "rows": rows, "ymid": sum(p[1] for p in pts) / len(pts)})
    # 화면 배치 순서: matrix의 e(가로), f(세로) 순
    def order(p):
        e, ff = [float(z) for z in p["tx"].split(",")[4:6]]
        return (round(ff / 50), e)
    plots.sort(key=order)
    res[name] = [{"rows": p["rows"]} for p in plots]
json.dump(res, open(out, "w"), indent=1)
for k, v in res.items():
    print(k, len(v), "plots")
