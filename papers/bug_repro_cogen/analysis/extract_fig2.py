"""그림 2(success@k 곡선)의 벡터 경로에서 k=1..20 값을 복원한다.

입력: pdftocairo -svg -f 6 -l 6 paper/paper.pdf .scratch/p6.svg (그림 2가 있는 6쪽)
방법: 곡선 5개 x 패널 4개의 경로(점 20개)에서 y 좌표를 읽고,
      k=20 값은 120개 버그 중 정수여야 한다는 조건과 그림 3, 4 벤 다이어그램의 합으로 눈금을 맞춘다.
출력: analysis/fig2_extracted.json
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
svg = (ROOT / ".scratch" / "p6.svg").read_text()
N = 120
COL = {"rgb(29.803467%, 44.7052%, 69.018555%)": "BRT-only",
       "rgb(86.665344%, 51.763916%, 32.156372%)": "Fix-only",
       "rgb(33.332825%, 65.881348%, 40.783691%)": "Freeform",
       "rgb(76.861572%, 30.587769%, 32.156372%)": "TDD",
       "rgb(50.587463%, 44.7052%, 70.195007%)": "TLD"}
PANELS = ["pass", "plausibleBRT", "pass_and_plausibleBRT", "candidateBRT"]
curves = {}
for a in re.findall(r"<path ([^>]*?)/>", svg):
    m = re.search(r' d="([^"]*)"', a)
    st = re.search(r'stroke="([^"]*)"', a)
    tr = re.search(r'transform="([^"]*)"', a)
    if not (m and st and tr) or st.group(1) not in COL:
        continue
    pts = re.findall(r"[ML] ([\-\d.]+) ([\-\d.]+)", m.group(1))
    if len(pts) != 20:
        continue
    curves.setdefault(tr.group(1), {})[COL[st.group(1)]] = [float(y) for _, y in pts]
assert len(curves) == 4, len(curves)
panels = dict(zip(PANELS, [curves[k] for k in sorted(curves, key=lambda t: float(re.findall(r"[\d.]+", t)[4]))]))

# 눈금: 패널 1, 2는 벤 다이어그램의 정수(k=20)로 선형 맞춤, 패널 3, 4는 k=20 값이 모두 정수가 되는 버그당 간격을 찾는다.
venn = {"pass": {"Freeform": 55, "Fix-only": 51, "BRT-only": 35},
        "plausibleBRT": {"Freeform": 44, "Fix-only": 30, "BRT-only": 42}}
out = {"method": "pdftocairo SVG 경로의 y 좌표, 눈금은 정수 조건으로 보정", "n_bugs": N, "panels": {}}
y0 = None
for name in ("pass", "plausibleBRT"):
    c = panels[name]
    (a1, v1), (a2, v2) = [(c[k][-1], v) for k, v in list(venn[name].items())[:2]]
    slope = (a1 - a2) / (v1 - v2)
    y0n = a1 - slope * v1
    y0 = y0n if y0 is None else y0
    out["panels"][name] = {"per_bug": slope, "zero": y0n}
for name in ("pass_and_plausibleBRT", "candidateBRT"):
    c = panels[name]
    best = None
    for step in [x / 1000 for x in range(2000, 14000)]:
        err = max(abs(((c[k][-1] - y0) / step) - round((c[k][-1] - y0) / step)) for k in c)
        if best is None or err < best[0] - 1e-9:
            best = (err, step)
    out["panels"][name] = {"per_bug": best[1], "zero": y0, "max_integer_error": best[0]}
res = {}
for name, c in panels.items():
    s, z = out["panels"][name]["per_bug"], out["panels"][name]["zero"]
    res[name] = {cfg: [round((y - z) / s, 3) for y in ys] for cfg, ys in c.items()}
out["bugs_at_k"] = res
out["bugs_at_20"] = {n: {cfg: round(v[-1]) for cfg, v in d.items()} for n, d in res.items()}
out["max_dev_from_integer_at_20"] = {n: max(abs(v[-1] - round(v[-1])) for v in d.values()) for n, d in res.items()}
# 그림 5a(걸음 수 ECDF, 7쪽): 24걸음까지 끝낸 몫을 읽고 1에서 빼 25걸음 한도에 닿은 몫을 구한다.
# 입력: pdftocairo -svg -f 7 -l 7 paper/paper.pdf .scratch/p7.svg
svg7 = (ROOT / ".scratch" / "p7.svg").read_text()
COL7 = {"rgb(12.156677%, 46.665955%, 70.587158%)": "BRT-only", "rgb(100%, 49.803162%, 5.490112%)": "Fix-only",
        "rgb(17.254639%, 62.744141%, 17.254639%)": "Freeform", "rgb(83.920288%, 15.293884%, 15.686035%)": "TDD",
        "rgb(58.03833%, 40.391541%, 74.116516%)": "TLD"}
lim = {}
for a in re.findall(r"<path ([^>]*?)/>", svg7):
    m = re.search(r' d="([^"]*)"', a)
    st = re.search(r'stroke="([^"]*)"', a)
    if not (m and st) or st.group(1) not in COL7:
        continue
    pts = [(float(x), float(y)) for x, y in re.findall(r"[ML] ([\-\d.]+) ([\d.\-]+)", m.group(1))]
    if len(pts) < 10 or abs(pts[0][1] - 33.564499) > 1e-3:  # 그림 5a의 곡선만(y가 0%에서 시작)
        continue
    y0, yend, ylast = pts[0][1], pts[-1][1], pts[-2][1]
    lim[COL7[st.group(1)]] = round(1 - (ylast - y0) / (yend - y0), 3)
out["share_trajectories_at_25_step_limit_fig5a"] = lim
(ROOT / "analysis" / "fig2_extracted.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps({"bugs_at_20": out["bugs_at_20"], "dev": out["max_dev_from_integer_at_20"],
                  "scale": {n: out["panels"][n]["per_bug"] for n in out["panels"]}}, indent=1))
