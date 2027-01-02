"""후속 3편의 PDF에서 수치를 읽는다(05 R3). PDF는 `.scratch/b6/`에 둔다(저장소에 넣지 않음).

  curl -L -o .scratch/b6/2507.10532.pdf "https://arxiv.org/pdf/2507.10532"    # Wu 외, 데이터 오염 (AAAI 2026), 받은 판 2025-12-17 갱신
  curl -L -o .scratch/b6/2512.16912.pdf "https://arxiv.org/pdf/2512.16912"    # Chen 외, 클리핑·엔트로피 (ICLR 2026), 받은 판 2026-01-26 갱신
  curl -L -o .scratch/b6/2601.11061.pdf "https://arxiv.org/pdf/2601.11061"    # Yan 외, 기억 회로 (ICML 2026), 받은 판 2026-06-24 갱신

읽는 것: Wu 표 2(접두 비율별 ROUGE-L·EM), 표 4(MATH-500, 디코딩 설정 4가지 x 접두 비율별 정확도), Chen 그림 1(쪽 6, Qwen2.5-Math-7B 무작위 보상, 클리핑 끔·켬 각 6회 독립 실행의 MATH500 검증 곡선),
Yan 표 1(probe-gated 감사). 결과는 digitize_followups_results.json. 실행: python -I analysis/digitize_followups.py (pymupdf, numpy)
"""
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


def text(pdf):
    d = pymupdf.open(SCR / pdf)
    return " ".join("\n".join(p.get_text() for p in d).split()), d


# ---- Wu 외: 표 2(EM), 표 4 첫 블록(정확도)
t, _ = text("2507.10532.pdf")
i = t.find("Model Dataset Size 80%-Problem 60%-Problem 40%-Problem")
seg = t[i: i + 2600]
rows = {}
model = None
for m in re.finditer(r"(?:(Qwen2\.5-Math-7B|Qwen2\.5-7B|Llama3\.1-8B) )?(MATH-500|AMC|AIME2024|AIME2025|MinervaMath|LiveMathBench) (\d+) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)", seg):
    model = m.group(1) or model
    rows[f"{model}|{m.group(2)}"] = {"N": int(m.group(3)), "rouge_em_80": [float(m.group(4)), float(m.group(5))], "rouge_em_60": [float(m.group(6)), float(m.group(7))], "rouge_em_40": [float(m.group(8)), float(m.group(9))]}
res["wu_table2"] = rows
i = t.find("Model Configuration 100% 80% 60% 40%")
seg = t[i: i + 2200]
acc = {}
model = None
for m in re.finditer(r"(?:(Qwen2\.5-Math-7B-Instruct|Qwen2\.5-Math-7B|Qwen2\.5-7B-Instruct|Qwen2\.5-7B|Llama3\.1-8B-Instruct|Llama3\.1-8B) )?(Greedy \(w/o Template\)|Avg@16 \(w/o Template\)|Greedy \(w/ Template\)|Avg@16 \(w/ Template\)) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)", seg):
    model = m.group(1) or model
    acc[f"{model}|{m.group(2)}"] = [float(m.group(k)) for k in (3, 4, 5, 6)]  # 접두 100%(원문), 80%, 60%, 40%. MATH-500(N=500)
res["wu_table4_math500_by_config"] = acc

# ---- Chen 외 그림 1 (쪽 6)
d = pymupdf.open(SCR / "2512.16912.pdf")
pg = d[5]
words = [((w[0] + w[2]) / 2, (w[1] + w[3]) / 2, w[4]) for w in pg.get_text("words") if re.fullmatch(r"[\d.]+", w[4]) and 440 < w[1] < 525]


def fit(pairs):
    v, c = zip(*pairs)
    a, b = np.polyfit(v, c, 1)
    return a, b


panels = {"unclipped": (123, (114, 122), 0), "clipped": (256, (247, 255), 1)}
runs = {}
for name, (x0, (xl, xr), _) in panels.items():
    yt = [(float(t_), y) for x, y, t_ in words if xl < x < xr and t_.startswith("0.") and len(t_) == 4]
    xt = [(float(t_), x) for x, y, t_ in words if y > 510 and x0 - 3 < x < x0 + 115]
    ay, by = fit(yt)
    ax, bx = fit(xt)
    cs = {}
    for dr in pg.get_drawings():
        if dr["fill"] is None and dr.get("color") and len(dr["items"]) >= 50 and dr["items"][0][0] == "l" and abs(dr["rect"].x0 - x0) < 2:
            pts = [dr["items"][0][1]] + [it[2] for it in dr["items"]]
            X = np.array([(p.x - bx) / ax for p in pts])
            Y = np.array([(p.y - by) / ay for p in pts])
            cs.setdefault(tuple(round(c, 2) for c in dr["color"]), {})["raw" if dr.get("stroke_opacity") < 0.5 else "smooth"] = (X, Y)
    out = []
    for col, dd in cs.items():
        X, Y = dd["raw"]
        out.append({"color": col, "n": len(X), "last_step": round(float(X[-1]), 1), "start_first5": round(float(np.mean(Y[:5])), 4), "end_last10": round(float(np.mean(Y[-10:])), 4), "min": round(float(Y.min()), 4), "max": round(float(Y.max()), 4),
                    "gain_points": round(float((np.mean(Y[-10:]) - np.mean(Y[:5])) * 100), 2), "raw_every_30": [round(float(np.interp(k, X, Y)), 4) for k in range(0, 301, 30)]})
    runs[name] = {"n_ytick": len(yt), "n_xtick": len(xt), "runs": out}
res["chen_fig1"] = runs

# ---- Yan 외 표 1
t, _ = text("2601.11061.pdf")
i = t.find("Table 1. Probe-gated shortcut audit")
seg = t[i: i + 900]
tab = []
for m in re.finditer(r"(MATH-500 wrong→right|AIME-2025|LiveMathBench|OlymMATH-en-easy\(OOD\)|OmniMATH100-rule\(OOD\)) (\d+)/(\d+) ([\d.]+)% ([\d.]+)%", seg):
    tab.append({"split": m.group(1), "gate_fired": int(m.group(2)), "n": int(m.group(3)), "rlvr_acc_pct": float(m.group(4)), "conditional_acc_pct": float(m.group(5))})
res["yan_table1"] = tab
json.dump(res, open(HERE / "digitize_followups_results.json", "w"), ensure_ascii=False, indent=1)
print(len(rows), len(acc), json.dumps(rows.get("Qwen2.5-Math-7B|MATH-500")), json.dumps(acc.get("Qwen2.5-Math-7B|Greedy (w/o Template)")), len(acc))
for k, v in runs.items():
    print(k, v["n_ytick"], v["n_xtick"], [(r["n"], r["start_first5"], r["end_last10"], r["min"], r["gain_points"]) for r in v["runs"]])
print(tab)
