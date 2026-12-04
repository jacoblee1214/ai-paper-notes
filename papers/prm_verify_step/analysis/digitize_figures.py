"""원문 PDF(arXiv v1)의 벡터 그림에서 점을 읽어 그림 3, 4, 6의 곡선을 재분석한다. 결과는 digitize_results.json.

읽는 그림(쪽은 1부터)
  쪽 7  그림 3: best-of-N, PRM(주황)·ORM(파랑)·다수결(회색), 점 12개
  쪽 8  그림 4a: 훈련 세트 크기(문제당 라벨 수) 대 best-of-500, 4a 시리즈 4개
        그림 4b: 문제당 200개로 학습한 보상 모델 3개의 N 대 정답률
  쪽 21 그림 6: 난이도 5분위별 PRM·ORM (패널 5개, 점 16개, N=1..1000)

축 보정은 눈금 글자(pdf 텍스트)의 중심 좌표로 한다(x는 로그 눈금 10^k).
보정 점검: 그림 3 마지막 점이 표에 적힌 78.2, 72.4, 69.6과 맞는지, 그림 4a의 점 수가 맞는지 본다.
그림 4a의 '2.6배'는 선 두 개의 수평 이동으로 다시 계산한다(능동 학습 대 균일 라벨링).

실행: python3 -I analysis/digitize_figures.py   (pymupdf, numpy)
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
    "orange": (0.8549, 0.4863, 0.1882),
    "blue": (0.2235, 0.4157, 0.6941),
    "gray": (0.5019, 0.5020, 0.5019),
    "red": (0.8, 0.1451, 0.1608),
    "green": (0.2431, 0.5882, 0.3176),
}


def colname(c):
    if c is None:
        return None
    for k, v in COL.items():
        if all(abs(a - b) < 0.01 for a, b in zip(c, v)):
            return k


def polylines(page, rect=None):
    """색별 꺾은선(선분 4개 이상, 채움 없음)의 꼭짓점 목록. 한 색에 여러 개면 모두 반환."""
    out = []
    for d in doc[page - 1].get_drawings():
        its = d["items"]
        if len(its) >= 6 and d["fill"] is None and its[0][0] == "l" and colname(d["color"]):
            if rect and not (rect[0] <= d["rect"].x0 and d["rect"].x1 <= rect[2]
                             and rect[1] <= d["rect"].y0 and d["rect"].y1 <= rect[3]):
                continue
            pts = [(its[0][1].x, its[0][1].y)] + [(it[2].x, it[2].y) for it in its]
            out.append((colname(d["color"]), pts))
    return out


def words(page, y0, y1, x0, x1):
    res = []
    for w in doc[page - 1].get_text("words"):
        if y0 < w[1] < y1 and x0 < w[0] < x1:
            res.append((w[4], (w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
    return res


def fit_axis(pairs):
    """[(값, 픽셀)] -> 값 = a*픽셀 + b"""
    v = np.array([p[0] for p in pairs], float)
    px = np.array([p[1] for p in pairs], float)
    a, b = np.polyfit(px, v, 1)
    return a, b


def decade_labels(ws):
    """'100','101','102','103' 같은 글자는 10^k 눈금이다. (k, x중심)"""
    ks = {"100": 0, "101": 1, "102": 2, "103": 3}
    return [(ks[t], x) for t, x, _ in ws if t in ks]


OUT = {}

# ---------------- 그림 3 (쪽 7)
xl = decade_labels(words(7, 320, 335, 190, 440))
yl = [(float(t), y) for t, x, y in words(7, 150, 325, 170, 190) if t.replace(".", "").isdigit()]
# 눈금 글자의 x 중심은 숫자 '10' 부분이라 눈금선(200.4, 302.2, 403.9)과 어긋날 수 있어 눈금선 좌표를 쓴다
ax, bx = fit_axis([(1, 200.4), (2, 302.2), (3, 403.9)])
ay, by = fit_axis(yl)
f3 = {}
for c, pts in polylines(7):
    if len(pts) != 12:
        continue
    f3[{"orange": "PRM", "blue": "ORM", "gray": "다수결"}[c]] = {
        "N": [round(10 ** (ax * x + bx), 1) for x, _ in pts],
        "pct": [round(ay * y + by, 2) for _, y in pts],
    }
OUT["fig3"] = f3

# ---------------- 그림 4a (쪽 8, 왼쪽)
xl = decade_labels(words(8, 220, 232, 160, 290))
yl = [(float(t), y) for t, x, y in words(8, 140, 225, 150, 163) if t.isdigit()]
ax, bx = fit_axis([(k, x) for k, x in xl])
ay, by = fit_axis(yl)
names4a = {"red": "PRM + 능동 학습", "orange": "PRM (PRM_large 과정 감독)", "green": "ORM (PRM_large 결과 감독)",
           "blue": "ORM (정답 확인 감독)"}
f4a = {}
for c, pts in polylines(8, (160, 130, 300, 225)):
    f4a[names4a[c]] = {
        "x_per_problem": [round(10 ** (ax * x + bx), 2) for x, _ in pts],
        "pct": [round(ay * y + by, 2) for _, y in pts],
    }
OUT["fig4a"] = f4a

# ---------------- 그림 4b (쪽 8, 오른쪽)
xl = decade_labels(words(8, 220, 232, 330, 465))
yl = [(float(t), y) for t, x, y in words(8, 140, 225, 320, 330) if t.isdigit()]
ax, bx = fit_axis([(k, x) for k, x in xl])
ay, by = fit_axis(yl)
names4b = {"orange": "PRM (PRM_large 과정 감독)", "green": "ORM (PRM_large 결과 감독)", "blue": "ORM (정답 확인 감독)"}
f4b = {}
for c, pts in polylines(8, (330, 130, 470, 225)):
    f4b[names4b[c]] = {
        "N": [round(10 ** (ax * x + bx), 1) for x, _ in pts],
        "pct": [round(ay * y + by, 2) for _, y in pts],
    }
OUT["fig4b"] = f4b

# ---------------- 그림 6 (쪽 21): 난이도 5분위
yl = [(float(t), y) for t, x, y in words(21, 300, 435, 140, 152) if t.replace(".", "").isdigit()]
ay, by = fit_axis(yl)
panels = [(155, 210), (220, 275), (285, 340), (350, 405), (416, 470)]
f6 = {}
for qi, (x0, x1) in enumerate(panels, 1):
    axq, bxq = fit_axis([(k, x) for k, x in decade_labels(words(21, 425, 440, x0 - 5, x1 + 5)) if k in (1, 3)])
    for c, pts in polylines(21, (x0 - 3, 300, x1 + 3, 440)):
        if len(pts) != 16:
            continue
        f6.setdefault(f"분위{qi}", {})["PRM" if c == "orange" else "ORM"] = [round(ay * y + by, 4) for _, y in pts]
        f6[f"분위{qi}"]["N"] = [round(10 ** (axq * x + bxq), 1) for x, _ in pts]  # x는 눈금 글자(101, 103)로 보정
OUT["fig6"] = f6

# ---------------- 능동 학습 2.6배: 균일 라벨링 대 능동 학습의 로그-선형 적합
# 논문 4.2: "선 두 개의 기울기를 비교해 약 2.6배 데이터 효율". 점에서 y = a + s*log10(x)를 적합해
# (1) 기울기 비, (2) 같은 정답률을 내는 x의 비(수평 이동)를 둘 다 계산한다.
al = f4a["PRM + 능동 학습"]
un = f4a["PRM (PRM_large 과정 감독)"]
xa, ya = np.log10(al["x_per_problem"]), np.array(al["pct"])
xu, yu = np.log10(un["x_per_problem"]), np.array(un["pct"])


def lin(x, y, drop_last=False):
    if drop_last:
        x, y = x[:-1], y[:-1]
    s, a = np.polyfit(x, y, 1)
    return a, s


res = {}
for tag, drop in (("전체 점", False), ("마지막 점 제외(논문이 지적한 200개 점)", True)):
    aa, sa = lin(xa, ya, drop)
    au, su = lin(xu, yu, drop)
    # 같은 y에서 x 비: log10 x_u = (y-au)/su, log10 x_a = (y-aa)/sa  (y는 겹치는 구간 중간값)
    lo = max(ya[:len(xa) - (1 if drop else 0)].min(), yu[:len(xu) - (1 if drop else 0)].min())
    hi = min(ya[:len(xa) - (1 if drop else 0)].max(), yu[:len(xu) - (1 if drop else 0)].max())
    ymid = (lo + hi) / 2
    ratio_at_mid = 10 ** ((ymid - au) / su - (ymid - aa) / sa)
    # 같은 x에서 y 차이를 평균 기울기로 나눈 수평 이동(두 선이 평행하다고 볼 때)
    sbar = (sa + su) / 2
    xs = np.linspace(max(xa.min(), xu.min()), min(xa.max(), xu.max()), 50)
    gap = np.mean((aa + sa * xs) - (au + su * xs))
    res[tag] = {
        "능동 학습 기울기(%p/decade)": round(sa, 3),
        "균일 기울기(%p/decade)": round(su, 3),
        "기울기 비": round(sa / su, 3),
        "겹치는 정답률 중앙값": round(ymid, 2),
        "같은 정답률에 필요한 데이터 비(균일/능동)": round(float(ratio_at_mid), 3),
        "평행 가정 수평 이동 배율": round(float(10 ** (gap / sbar)), 3),
    }
OUT["active_learning_2_6x"] = res

# ---------------- 보정 점검과 요약
chk = {}
for k, want in (("PRM", 78.2), ("ORM", 72.4), ("다수결", 69.6)):
    chk[k] = {"판독 마지막 점": f3[k]["pct"][-1], "표 값": want, "차": round(f3[k]["pct"][-1] - want, 2),
              "마지막 점 N": f3[k]["N"][-1]}
OUT["fig3_check"] = chk
OUT["fig3_gap_widens"] = {
    "PRM-ORM 차(%p), N순": [round(a - b, 2) for a, b in zip(f3["PRM"]["pct"], f3["ORM"]["pct"])],
    "PRM-다수결 차(%p), N순": [round(a - b, 2) for a, b in zip(f3["PRM"]["pct"], f3["다수결"]["pct"])],
}
OUT["fig6_orm_decline"] = {
    q: {"ORM 최대": round(max(v["ORM"]), 4), "ORM 마지막(N=1000)": v["ORM"][-1],
        "PRM 최대": round(max(v["PRM"]), 4), "PRM 마지막(N=1000)": v["PRM"][-1]}
    for q, v in f6.items()
}

(HERE / "digitize_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1))
print(json.dumps({k: OUT[k] for k in ("fig3_check", "active_learning_2_6x", "fig3_gap_widens")}, ensure_ascii=False, indent=1))
print(json.dumps(OUT["fig6_orm_decline"], ensure_ascii=False, indent=1))
for k, v in f3.items():
    print(k, list(zip(v["N"], v["pct"])))
for k, v in f4a.items():
    print(k, list(zip(v["x_per_problem"], v["pct"])))
