"""논문 그림 2(CoT-SC 표본 수별 곡선)와 그림 3(프롬프트 대 미세조정 막대)을 PDF 벡터에서 읽는다.
사용: python3 -I analysis/read_fig_curves.py   (paper/paper.pdf 필요) -> analysis/fig_values.json
y축은 격자선과 눈금 글자로 보정한다. 그림 2의 점은 x 눈금(0, 5, 10, 15, 20)과 선분 끝점으로 표본 수를 환산한다.
"""
import json
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
COL2 = {"cotsc_to_react": (0.3, 0.45, 0.69), "react_to_cotsc": (0.87, 0.52, 0.32),
        "cotsc": (0.33, 0.66, 0.41), "react": (0.77, 0.31, 0.32), "cot": (0.51, 0.45, 0.7)}
COL3 = {"standard": (0.347, 0.459, 0.641), "cot": (0.7985, 0.5368, 0.3897),
        "act": (0.374, 0.618, 0.43), "react": (0.7108, 0.3637, 0.3755)}


def near(c, k, tol=0.03):
    return c is not None and all(abs(a - b) < tol for a, b in zip(c, k))


def fit(pairs):
    a, b = np.polyfit([p[0] for p in pairs], [p[1] for p in pairs], 1)
    resid = max(abs(a * p[0] + b - p[1]) for p in pairs)
    return a, b, resid


def fig2(pg):
    dr = pg.get_drawings()
    words = pg.get_text("words")
    out = {}
    for name, (x0, x1, ylab, ys_grid) in {
        "hotpotqa_em": (301.9, 387.8, 290, [(181.3, 26), (165.4, 28), (149.5, 30), (133.6, 32), (117.7, 34)]),
        "fever_acc": (421.3, 500.4, 405, [(189.1, 47.5), (177.5, 50.0), (165.9, 52.5), (154.3, 55.0), (142.7, 57.5), (131.1, 60.0), (119.5, 62.5), (107.9, 65.0)]),
    }.items():
        # y 보정: 격자선 y와 눈금 글자(검증용)
        a, b, resid = fit(ys_grid)
        xt = [(w[0] + w[2]) / 2 for w in words if w[4] in ("0", "5", "10", "15", "20") and 190 < w[1] < 196 and x0 - 5 < (w[0] + w[2]) / 2 < x1 + 5]
        xt = sorted(xt)
        ax, bx, rx = fit(list(zip(xt, [0, 5, 10, 15, 20])))
        panel = {}
        for d in dr:
            r = d["rect"]
            if not (x0 - 1 < r.x0 and r.x1 < x1 + 1 and len(d["items"]) == 10 and d.get("width") and d["width"] > 1):
                continue
            for k, col in COL2.items():
                if near(d.get("color"), col):
                    pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
                    panel[k] = [{"n_trials": round(ax * p.x + bx, 2), "value": round(a * p.y + b, 2)} for p in pts]
        out[name] = {"y_resid": round(resid, 3), "x_resid": round(rx, 3), "curves": panel}
    return out


def fig3(pg):
    dr = pg.get_drawings()
    # 0 -> y 185.14, 30 -> y 106.93
    a = (30 - 0) / (106.93 - 185.14)
    b = -a * 185.14
    res = {"prompt": {}, "finetune": {}}
    sizes = ["8b", "62b", "540b"]
    for d in dr:
        r = d["rect"]
        if d.get("type") != "fs" or not (95 < r.y1 <= 186) or r.y1 - r.y0 < 0.5 or r.x1 - r.x0 > 10 or r.x0 > 405 and r.x0 > 406:
            continue
        for k, col in COL3.items():
            if near(d.get("fill"), col, 0.01) and r.y1 > 184 and r.x0 < 400:
                panel = "prompt" if r.x0 < 315 else "finetune"
                x0 = 179.38 if panel == "prompt" else 317.31
                idx = int((r.x0 - x0) // 43.7)
                res[panel].setdefault(sizes[idx], {})[k] = round(a * r.y0 + b, 2)
    return res


def main():
    doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
    out = {"fig2_page5": fig2(doc[4]), "fig3_page7": fig3(doc[6]),
           "note": "벡터에서 읽은 값이라 눈금 해상도(약 0.1)의 오차가 있다. 막대와 곡선 값은 논문 본문에 숫자로 없다."}
    (ROOT / "analysis" / "fig_values.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["fig3_page7"], indent=1))
    for p, v in out["fig2_page5"].items():
        print(p, v["y_resid"], v["x_resid"])
        for k, pts in v["curves"].items():
            print(" ", k, [x["value"] for x in pts][:3], "...", pts[-1])


if __name__ == "__main__":
    main()
