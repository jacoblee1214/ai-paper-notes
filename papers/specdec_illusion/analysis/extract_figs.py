"""논문 PDF의 벡터 그림에서 점 값을 읽어 figs_points.json으로 저장한다(모델 호출 없음, 수 초).

마커 중심 좌표를 격자선·눈금 글자로 보정한다. 분석 판은 MLSys 2026 proceedings PDF(paper/paper.pdf).
  fig1   : Fig. 1  비추론 워크로드 배치별 속도 향상(처리량 기준), 쪽 5, 패널 12
  fig20  : Fig. 20 같은 설정, 요청 지연시간 기준 속도 향상, 쪽 20, 패널 12
  fig13  : Fig. 13 트리 대 체인(SGLang), 쪽 17, 패널 8
  fig8   : Fig. 8  오라클·고정·적응 제안 길이(InstructCoder), 쪽 11, 패널 2
  fig10  : Fig. 10 결합 오라클(InstructCoder, GSM8K), 쪽 12 (--with-fig17)
  fig17  : Fig. 17 같은 그림, 나머지 세 데이터셋, 쪽 19(벡터 도형이 많은 쪽, 메모리 주의), 패널 6 (--with-fig17)
사용: python3 extract_figs.py ../paper/paper.pdf [--with-fig17]
"""
import json
import re
import sys

import fitz  # PyMuPDF

BLUE = (0.12156862765550613, 0.46666666865348816, 0.7058823704719543)
ORANGE = (1.0, 0.49803921580314636, 0.054901961237192154)
GREEN = (0.1725490242242813, 0.6274510025978088, 0.1725490242242813)
PURPLE = (0.5803921818733215, 0.40392157435417175, 0.7411764860153198)
RED = (0.8392156958580017, 0.15294118225574493, 0.1568627506)


def near(a, b):
    return all(abs(x - y) < 0.01 for x, y in zip(a, b))


def cls_main(fill, n):          # Fig. 1, Fig. 20
    if near(fill, BLUE):
        return "N-gram-Fixed-3" if n == 1 else "N-gram-Fixed-5"
    for c, name in ((ORANGE, "EAGLE"), (GREEN, "EAGLE-3"), (PURPLE, "Draft Model")):
        if near(fill, c):
            return name
    return None


def cls_tree(fill, n):          # Fig. 13
    if near(fill, GREEN):
        return "EAGLE-3 Chain (k=3)"
    if near(fill, ORANGE):
        return "EAGLE Chain (k=3)"
    pink, red = abs(fill[0] - 0.89) < 0.01, abs(fill[0] - 0.839) < 0.01
    if pink or red:
        return f"{'EAGLE-3' if pink else 'EAGLE'} Tree (k={6 if n > 2 else 21})"
    return None


def cls_oracle(fill, n):        # Fig. 8, Fig. 17
    for c, name in ((BLUE, "k=1"), (ORANGE, "k=3"), (GREEN, "k=5"), (RED, "Oracle"), (PURPLE, "Adaptive")):
        if near(fill, c):
            return name
    return None


def cls_comb(fill, n):          # Fig. 10 (결합 오라클)
    for c, name in ((ORANGE, "Oracle_EAGLE3"), (GREEN, "Oracle_N-gram"), (RED, "Oracle_Combined")):
        if near(fill, c):
            return name
    return None


DS4 = ("GSM8K", "CNN/DailyMail", "ShareGPT", "InstructCoder")
FIGS = {
    "fig1": (4, [f"{m} {d}" for m in ("Llama3.1-8B", "Llama3-70B", "Qwen3-8B") for d in DS4], [1, 16, 64, 128], cls_main),
    "fig20": (19, [f"{m} {d}" for m in ("Llama3.1-8B", "Llama3-70B", "Qwen3-8B") for d in DS4], [1, 16, 64, 128], cls_main),
    "fig13": (16, [f"{m} {d}" for m in ("Qwen3-8B", "Llama3-70B") for d in DS4], [1, 16, 64, 128], cls_tree),
    "fig8": (10, ["n-gram InstructCoder", "EAGLE3 InstructCoder"], [1, 8, 16, 32, 64, 128], cls_oracle),
}
FIG10 = (11, ["InstructCoder", "GSM8K"], [1, 8, 16, 32, 64, 128], cls_comb)   # 쪽 12: 벡터 도형 많음
FIG17 = (18, [f"{m} {d}" for m in ("n-gram", "EAGLE3") for d in ("ShareGPT", "GSM8K", "CNN/DailyMail")],
         [1, 8, 16, 32, 64, 128], cls_oracle)


def extract(page, panels, bs_ticks, classify, hrange=(40, 130), xmin=0):
    dr = page.get_drawings()
    cand = [x["rect"] for x in dr if x["type"] == "f" and x["fill"] == (1.0, 1.0, 1.0)
            and 60 < x["rect"].width < 130 and hrange[0] < x["rect"].height < hrange[1] and x["rect"].x0 > xmin]
    axes = [a for a in cand if not any(b != a and a.contains(b) for b in cand)]
    axes.sort(key=lambda r: (round(r.y0 / 100), r.x0))
    assert len(axes) == len(panels), (len(axes), len(panels))
    ticks = [x["rect"] for x in dr if x["type"] == "fs" and x["fill"] == (0.0, 0.0, 0.0)]
    words = page.get_text("words")
    markers = [x for x in dr if x["type"] == "fs" and x["fill"] is not None and x["color"] is not None
               and near(x["fill"], x["color"]) and classify(x["fill"], len(x["items"]))]
    out = []
    for name, ax in zip(panels, axes):
        yt = [t for t in ticks if t.x1 <= ax.x0 + 0.1 and t.x0 >= ax.x0 - 3 and ax.y0 - 1 <= t.y0 <= ax.y1 + 1]
        cal = []
        for t in yt:
            lab = [w for w in words if re.fullmatch(r"\d\.\d+", w[4]) and abs((w[1] + w[3]) / 2 - t.y0) < 3
                   and ax.x0 - 25 < w[0] < ax.x0]
            if lab:
                cal.append((t.y0, float(lab[0][4])))
        (ya, va), (yb, vb) = cal[0], cal[-1]
        slope = (vb - va) / (yb - ya)
        xt = sorted(t.x0 for t in ticks if abs(t.y0 - ax.y1) < 1 and ax.x0 - 1 <= t.x0 <= ax.x1 + 1)
        assert len(xt) == len(bs_ticks), (name, xt)
        per_unit = (xt[-1] - xt[0]) / (bs_ticks[-1] - bs_ticks[0])
        res = {}
        for m in markers:
            r = m["rect"]
            cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            if not (ax.x0 - 3 <= cx <= ax.x1 + 3 and ax.y0 - 3 <= cy <= ax.y1 + 3):
                continue
            bs_f = bs_ticks[0] + (cx - xt[0]) / per_unit
            bs = min(bs_ticks, key=lambda b: abs(b - bs_f))
            if abs(bs_f - bs) > 0.25 * max(1, bs):   # 범례 마커 등 제외
                continue
            res.setdefault(classify(m["fill"], len(m["items"])), {})[bs] = round(va + (cy - ya) * slope, 3)
        res = {k: v for k, v in res.items() if len(v) == len(bs_ticks)}   # 범례 마커 조각 제외
        out.append({"panel": name, "series": {k: dict(sorted(v.items())) for k, v in res.items()}})
    return out


def main(pdf, with17):
    d = fitz.open(pdf)
    result = {}
    for key, (pi, panels, bs, cls) in FIGS.items():
        result[key] = extract(d[pi], panels, bs, cls, (58, 60) if key == "fig20" else (40, 130))
    if with17:
        pi, panels, bs, cls = FIG10
        result["fig10"] = extract(d[pi], panels, bs, cls, (100, 106), 0)
        pi, panels, bs, cls = FIG17
        result["fig17"] = extract(d[pi], panels, bs, cls, (97, 101), 300)
    json.dump(result, open("figs_points.json", "w"), indent=1)
    for key, panels in result.items():
        for p in panels:
            print(key, p["panel"], p["series"])


if __name__ == "__main__":
    main(sys.argv[1], "--with-fig17" in sys.argv)
