"""후속 논문 PDF에서 곡선·표를 읽는다. PDF는 `.scratch/b6/`에 둔다(저장소에 넣지 않음, curl 명령은 아래).

  curl -L -o .scratch/b6/2505.24864.pdf "https://arxiv.org/pdf/2505.24864"    # ProRL, arXiv v1(2025-05-30)
  curl -L -o .scratch/b6/2506.14245.pdf "https://arxiv.org/pdf/2506.14245"    # CoT-Pass@K (Wen 외), 받은 판(2025-10-02 갱신)
  curl -L -o .scratch/b6/2507.14843.pdf "https://arxiv.org/pdf/2507.14843"    # The Invisible Leash (Wu 외), 받은 판(2026-10-14 갱신)

읽는 것:
  ProRL 그림 4·9–13: 곡선 위에 인쇄된 pass@k 값(글자)을 그대로 읽는다(k = 1, 2, ..., 256, 기반·중간·최종 세 줄).
  CoT-Pass@K 그림 2: 쪽 4의 벡터 곡선(파랑 = 기반 Qwen2.5-32B, 주황 = DAPO-Qwen-32B). 위 줄 = Pass@K, 아래 줄 = CoT-Pass@K(any/majority/all 세 줄).
  Invisible Leash 표 1, 3, 4, 6–11: 문항별 짝지은 성공 집합의 개수(P, E, S, O).
결과는 digitize_followups_results.json. 실행: python -I analysis/digitize_followups.py (pymupdf, numpy)
"""
import itertools
import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pymupdf

HERE = Path(__file__).parent
SCR = HERE.parent / ".scratch" / "b6"
res = {}


def page_text(pdf):
    d = pymupdf.open(SCR / pdf)
    return " ".join("\n".join(p.get_text() for p in d).split())


# ---- ProRL: 곡선 위 인쇄 값
txt = page_text("2505.24864.pdf")
prorl = {}
for m in re.finditer(r"(\S+) pass@k Reasoning 1\.5B \(final\)", txt):
    name = m.group(1)
    pre = txt[max(0, m.start() - 900): m.start()]
    nums = re.findall(r"(?<![\d.])\d\.\d{3}(?!\d)", pre)
    v = [float(x) for x in nums[-27:]]
    s = [v[0:9], v[9:18], v[18:27]]
    assert len(v) == 27 and all(all(b >= a - 1e-9 for a, b in zip(x, x[1:])) for x in s), name
    prorl[name] = {"k": [1, 2, 4, 8, 16, 32, 64, 128, 256], "final": s[0], "intermediate": s[1], "base": s[2]}
res["prorl_passk"] = prorl

# ---- Invisible Leash: 표의 (P, E, S, O)
txt = page_text("2507.14843.pdf")
starts = [(m.start(), int(m.group(1))) for m in re.finditer(r"Table (\d+): (?:Support dynamics metrics)", txt)]
starts.append((len(txt), 99))
row = re.compile(r"([A-Za-z][A-Za-z0-9 \.\-_\(\)]*?) (\d+\.\d)% (\d+\.\d)% ([\d\.]+|-|–|nan) ([\d\.]+|-|–|nan) ([\d\.]+|-|–|nan) (-?[\d\.]+|-|–|nan) (\d+) (\d+) (\d+) (\d+)")
leash = {}
for (s, n), (e, _) in zip(starts, starts[1:]):
    seg = txt[s:e][:6000]
    title = re.match(r"Table \d+: Support dynamics metrics and pass@k performance of ([^,]+), compared with its base model,? ([^.]+?)\.", seg)
    rows = [{"name": m.group(1).strip()[-30:], "base_pct": float(m.group(2)), "rl_pct": float(m.group(3)), "P": int(m.group(8)), "E": int(m.group(9)), "S": int(m.group(10)), "O": int(m.group(11))} for m in row.finditer(seg)]
    if rows:
        leash[f"table{n}"] = {"rl": title.group(1) if title else None, "base": title.group(2) if title else None, "rows": rows}
# 표 3(SFT·DAPO, Qwen2.5-Math-7B, pass@256)
i = txt.find("Table 3: Observed support dynamics")
seg = txt[i: i + 2600]
rows3 = []
cur = None
for m in re.finditer(r"(?:(AIME24|AIME25|AMC23|MATH500|Minerva|Olympiad) )?(SFT|DAPO) (\d+\.\d+)% (\d+\.\d+)% [\d\.]+ [\d\.]+ [\d\.]+ -?[\d\.]+ (\d+) (\d+) (\d+) (\d+)", seg):
    cur = m.group(1) or cur  # 표에서 벤치마크 이름은 SFT 행에만 적혀 있고 DAPO 행은 바로 아래 줄이다
    rows3.append({"name": cur, "train": m.group(2), "base_pct": float(m.group(3)), "rl_pct": float(m.group(4)), "P": int(m.group(5)), "E": int(m.group(6)), "S": int(m.group(7)), "O": int(m.group(8))})
leash["table3"] = {"rows": rows3}
# 표 1 합계(모델별 Math 행)
i = txt.find("Table 1: Aggregate observed support dynamics")
seg = txt[i: i + 3500]
t1 = []
for m in re.finditer(r"([A-Z][A-Z0-9\-\.]+) Math ([\d\.]+) ([\d\.]+) ([\d\.]+) (-?[\d\.]+) (\d+) (\d+) (\d+) (\d+) Non-Math [\d\.]+ [\d\.]+ [\d\.]+ -?[\d\.]+ (\d+) (\d+) (\d+) (\d+)", seg):
    t1.append({"model": m.group(1), "math": [int(m.group(k)) for k in (6, 7, 8, 9)], "nonmath": [int(m.group(k)) for k in (10, 11, 12, 13)]})
leash["table1_rows"] = t1
res["leash"] = leash

# ---- CoT-Pass@K 그림 2 (쪽 4)
d = pymupdf.open(SCR / "2506.14245.pdf")
pg = d[3]
words = [((w[0] + w[2]) / 2, (w[1] + w[3]) / 2, float(w[4])) for w in pg.get_text("words") if re.fullmatch(r"\d*\.?\d+", w[4])]
BLUE, ORANGE = (0.1216, 0.4667, 0.7059), (1.0, 0.498, 0.0549)
lines = []
for dr in pg.get_drawings():
    col = dr.get("color")
    if col and dr["fill"] is None and len(dr["items"]) >= 5 and dr["items"][0][0] == "l":
        who = "base" if np.allclose(col, BLUE, atol=0.01) else ("rl" if np.allclose(col, ORANGE, atol=0.01) else None)
        if who:
            pts = [dr["items"][0][1]] + [it[2] for it in dr["items"]]
            lines.append((who, np.array([p.x for p in pts]), np.array([p.y for p in pts]), bool(dr["dashes"] and "[]" not in dr["dashes"])))
PANELS = [("AIME2025", 124.3), ("AIME2024", 203.4), ("MATH500", 282.6), ("AMC23", 361.8), ("Minerva", 440.9)]
ROWS = [("passk", 80, 140), ("cotpassk", 142, 200)]


def ransac(pairs, tol=0.7):
    best = None
    for (u1, v1), (u2, v2) in itertools.combinations(pairs, 2):
        if u1 == u2:
            continue
        a = (v2 - v1) / (u2 - u1)
        b = v1 - a * u1
        inl = [(u, v) for u, v in pairs if abs(a * u + b - v) < tol]
        if best is None or len(inl) > len(best):
            best = inl
    u, v = zip(*best)
    a, b = np.polyfit(u, v, 1)
    return a, b, len(best)


cot = {}
for pname, x0 in PANELS:
    for rname, ylo, yhi in ROWS:
        yt = [(v, yc) for xc, yc, v in words if x0 - 14 < xc < x0 - 2 and ylo < yc < yhi + 12 and v <= 1.0]
        ay, by, ny = ransac(yt)
        sel = [l for l in lines if abs(l[1].min() - x0) < 1 and ylo < l[2].mean() < yhi]
        rec = {"n_ytick": ny}
        byw = {"base": [], "rl": []}
        for who, X, Y, dashed in sel:
            n = len(X) - 1
            vals = [(y - by) / ay for y in Y]
            byw[who].append({"k": [2 ** i for i in range(n + 1)], "v": [round(float(v), 4) for v in vals], "dashed": dashed})
        for who in ("base", "rl"):
            cs = sorted(byw[who], key=lambda c: -c["v"][-1] - c["v"][0])  # 위쪽(값이 큰) 줄부터
            names = ["line"] if len(cs) == 1 else ["any", "middle", "all"]
            for nm, c in zip(names, cs):
                rec[f"{who}_{nm}"] = c
        cot[f"{pname}|{rname}"] = rec
res["cotpassk_fig2"] = cot

json.dump(res, open(HERE / "digitize_followups_results.json", "w"), ensure_ascii=False, indent=1)
print(len(prorl), "ProRL panels;", {k: len(v["rows"]) for k, v in leash.items() if isinstance(v, dict) and "rows" in v}, "table1 rows", len(t1))
for k, v in cot.items():
    print(k, {kk: (vv["v"][0], vv["v"][-1], len(vv["v"])) for kk, vv in v.items() if isinstance(vv, dict)})
