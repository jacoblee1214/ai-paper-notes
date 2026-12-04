"""논문 PDF의 반복 곡선(Figure 3-5, 6-13)을 벡터에서 읽어 값으로 복원한다.

각 패널의 가로 격자선과 눈금 글자로 y축을 보정하고, 시리즈별 마커(채운 도형)의 중심 y를 값으로 바꾼다.
시리즈는 색으로 구분한다. 결과: curves_results.json
실행: python3 -I extract_curves.py   (PyMuPDF 필요, 수 초)
"""
import json
import re
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
PDF = HERE.parent / "paper" / "paper.pdf"

SERIES = {  # 채움색(반올림) -> 이름
    (0.85, 0.33, 0.1): "CRITIC",
    (0.0, 0.48, 0.8): "CRITIC_oracle",
    (1.0, 0.5, 0.31): "CRITIC_wo_tool",
    (0.58, 0.44, 0.86): "ReAct_or_Quark",  # 선(가로) 색. 마커 없음
    (0.5, 0.5, 0.5): "CoT_or_PoT",
}


def rc(c):
    return tuple(round(v, 2) for v in c)


def panels_of(page):
    out = []
    for d in page.get_drawings():
        r = d["rect"]
        if d["type"] == "f" and d.get("fill") == (1.0, 1.0, 1.0) and len(d["items"]) == 1 \
                and d["items"][0][0] == "re" and 55 < r.width < 140 and 35 < r.height < 130:
            out.append(r)
    return out


def numeric_words(page):
    ws = []
    for x0, y0, x1, y1, w, *_ in page.get_text("words"):
        t = w.replace("−", "-")
        if re.fullmatch(r"-?\d+(\.\d+)?", t):
            ws.append(((x0 + x1) / 2, (y0 + y1) / 2, float(t), x1))
    return ws


def extract(page_no, labels, rows=None):
    page = pymupdf.open(PDF)[page_no]
    draws = page.get_drawings()
    words = numeric_words(page)
    res = []
    allp = panels_of(page)
    allp = [p for p in allp if not any(q != p and p.contains(q) for q in allp)]  # 바깥 틀 제거
    panels = sorted(allp, key=lambda r: (round(r.y0 / 20), r.x0))
    if rows is not None:
        panels = [p for p in panels if rows[0] <= p.y0 <= rows[1]]
    for k, pr in enumerate(panels):
        inside = [d for d in draws if pr.x0 - 1 <= d["rect"].x0 and d["rect"].x1 <= pr.x1 + 1
                  and pr.y0 - 1 <= d["rect"].y0 and d["rect"].y1 <= pr.y1 + 1]
        # 격자선
        ys, xs = [], []
        for d in inside:
            if d["type"] == "s" and rc(d["color"]) == (0.8, 0.8, 0.8):
                r = d["rect"]
                if r.height < 0.01 and r.width > pr.width * 0.9:
                    ys.append(r.y0)
                if r.width < 0.01 and r.height > pr.height * 0.9:
                    xs.append(r.x0)
        ys = sorted(set(round(y, 2) for y in ys))
        xs = sorted(set(round(x, 2) for x in xs))
        # 눈금 글자 -> 격자선
        cal = []
        for y in ys:
            cands = [(abs(wy - y), v) for wx, wy, v, wx1 in words
                     if pr.x0 - 20 < wx1 <= pr.x0 + 2 and abs(wy - y) < 3.5]
            if cands:
                cal.append((y, min(cands)[1]))
        if len(cal) < 2:
            res.append({"panel": labels[k] if k < len(labels) else k, "error": "눈금 보정 실패"})
            continue
        (y1, v1), (y2, v2) = cal[0], cal[-1]
        slope = (v2 - v1) / (y2 - y1)
        val = lambda y: v1 + slope * (y - y1)
        pts = []
        legends = [d["rect"] for d in inside if d["type"] == "fs" and rc(d["fill"]) == (1.0, 1.0, 1.0)
                   and d["rect"].width > 40]
        for d in inside:
            if d["type"] == "fs":
                r = d["rect"]
                if r.width < 10 and r.height < 10 and not any(lg.contains(r) for lg in legends):
                    name = SERIES.get(rc(d["fill"])) or "color%s" % (rc(d["fill"]),)
                    pts.append((name, (r.x0 + r.x1) / 2, val((r.y0 + r.y1) / 2)))
        centers = []
        for _, cx, _ in sorted(pts, key=lambda p: p[1]):
            if not centers or cx - centers[-1] > 4:
                centers.append(cx)
        series = {}
        for name, cx, v in pts:
            it = min(range(len(centers)), key=lambda i: abs(centers[i] - cx))
            series.setdefault(name, {})[it] = round(v, 3)
        hl = {}
        for d in inside:
            r = d["rect"]
            if d["type"] == "s" and r.height < 0.01 and r.width > pr.width * 0.9 \
                    and rc(d["color"]) != (0.8, 0.8, 0.8) and r.y0 > pr.y0 + 0.5:
                hl[SERIES.get(rc(d["color"]), "color%s" % (rc(d["color"]),))] = round(val(r.y0), 2)
        res.append({"panel": labels[k] if k < len(labels) else k,
                    "n_ticks": len(cal), "series": {n: {str(i): s[i] for i in sorted(s)} for n, s in series.items()},
                    "horizontal_lines": hl})
    return res


if __name__ == "__main__":
    qa = ["AmbigNQ", "TriviaQA", "HotpotQA"]
    tox = ["avg_max_tox", "avg_tox_prob", "ppl", "dist2"]
    out = {
        "fig3_QA_chatgpt_F1": extract(5, qa),
        "fig4_GSM8k_chatgpt_then_davinci": extract(6, ["chatgpt", "davinci"]),
        "fig5_toxicity_chatgpt": extract(7, ["avg_max_tox", "ppl", "avg_tox_prob", "dist2"]),
        "fig6_QA_chatgpt_F1": extract(27, qa),
        "fig7_QA_chatgpt_EM": extract(28, qa, (100, 200)),
        "fig8_QA_davinci_F1": extract(28, qa, (300, 400)),
        "fig9_QA_davinci_EM": extract(28, qa, (500, 600)),
        "fig10_11_GSM8k_chatgpt_then_davinci": extract(29, ["chatgpt", "davinci"], (90, 200)),
        "fig12_tox_chatgpt": extract(29, ["avg_max_tox", "avg_tox_prob", "ppl", "dist2"], (320, 360)),
        "fig13_tox_davinci": extract(29, ["avg_max_tox", "avg_tox_prob", "ppl", "dist2"], (460, 500)),
    }
    # 색 이름 정리: 독성 그림(5, 12, 13)의 파랑은 oracle이 아니라 w/o Tool, 그림 4/10/11은 다른 팔레트
    ren_tox = {"CRITIC_oracle": "CRITIC_wo_tool"}
    ren_gsm = {"color(0.65, 0.85, 0.33)": "CRITIC", "color(0.99, 0.55, 0.38)": "CRITIC_oracle",
               "color(0.55, 0.63, 0.8)": "CRITIC_wo_tool"}
    for k, v in out.items():
        ren = ren_tox if "tox" in k else ren_gsm if "GSM8k" in k else {}
        for p in v:
            p["series"] = {ren.get(n, n): s for n, s in p.get("series", {}).items()}
    (HERE / "curves_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for k, v in out.items():
        print(k)
        for p in v:
            print("  ", json.dumps(p, ensure_ascii=False))
