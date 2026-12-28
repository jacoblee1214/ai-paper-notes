"""R2: 그림 1, 2, 3, 8, 9의 벡터 곡선을 PDF에서 읽는다(pymupdf). 학습, 표본 추출 없음.
입력: paper/paper.pdf (arXiv v3). 출력: analysis/figs_decay_reads.json
눈금 보정: 축 눈금 글자의 중심 두 점(또는 세 점)으로 선형 변환. 확대창(inset)은 자체 눈금을 쓴다.
확대창 곡선은 창 밖 구간도 PDF에 그려져 있으므로 단계 >= 1.28(x1e4)만 쓴다.
"""
import json, os
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(HERE, "..", "paper", "paper.pdf")
doc = pymupdf.open(PDF)
DR = {}


def drawings(pg):
    if pg not in DR:
        DR[pg] = doc[pg].get_drawings()
    return DR[pg]


def pts(pg, i):
    out = []
    for it in drawings(pg)[i]["items"]:
        if it[0] == "l":
            if not out:
                out.append((it[1].x, it[1].y))
            out.append((it[2].x, it[2].y))
    return out


def cal(a, b):
    s = (b[1] - a[1]) / (b[0] - a[0])
    return lambda v: a[1] + (v - a[0]) * s


def read(pg, i, xc, yc, xmin=None):
    fx, fy = cal(*xc), cal(*yc)
    P = [(fx(x), fy(y)) for x, y in pts(pg, i)]
    if xmin is not None:
        P = [p for p in P if p[0] >= xmin - 1e-9]
    return [(round(a, 4), round(b, 4)) for a, b in P]


out = {"note": "x는 학습 단계(x1e4), y는 검증 손실(또는 손실 차이). 곡선 끝점이 마지막 점."}
Q = 1.28
# ---- 그림 1: 확대창(검증 손실), 색 = Uniform(파랑), Descend(주황), Ascend(초록)
f1 = {
    "1a_constant": (1, (132, 133, 134), ((200.7, 1.35), (226.5, 1.50)), ((108.8, 2.48), (91.2, 2.64))),
    "1b_wsd": (1, (268, 269, 270), ((398.2, 1.35), (424.1, 1.50)), ((102.6, 2.46), (93.5, 2.52))),
    "1c_cosine": (1, (404, 405, 406), ((201.2, 1.35), (227.0, 1.50)), ((231.2, 2.44), (213.2, 2.52))),
    "8a_constant_preselect": (22, (133, 134, 135), ((200.7, 1.35), (226.5, 1.50)), ((474.9, 2.55), (456.2, 2.85))),
    "8b_wsd_preselect": (22, (269, 270, 271), ((398.2, 1.35), (424.1, 1.50)), ((468.9, 2.48), (459.4, 2.56))),
}
for k, (pg, ids, xc, yc) in f1.items():
    c = {n: read(pg, i, xc, yc, Q) for n, i in zip(("Uniform", "Descend", "Ascend"), ids)}
    out[k] = c
# ---- 그림 3: 확대창, 파랑 Uniform, 주황 Descend, 연주황 Descend+Folding, 초록 Ascend, 연초록 Ascend+Folding
names5 = ("Uniform", "Descend", "Descend+Folding", "Ascend", "Ascend+Folding")
f3 = {
    "3m_cosine": ((212, 213, 214, 215, 216), ((304.6, 1.35), (321.2, 1.50)), ((122.1, 2.44), (103.6, 2.52))),
    "3r_constant": ((249, 250, 251, 252, 253), ((437.0, 1.35), (453.5, 1.50)), ((124.1, 2.48), (106.1, 2.64))),
}
for k, (ids, xc, yc) in f3.items():
    out[k] = {n: read(4, i, xc, yc, Q) for n, i in zip(names5, ids)}
# ---- 그림 2(a): 감쇠 길이별 확대창, (c): 종료 학습률별 확대창. 곡선 순서 = Uniform, Ascend 쌍
pairs2a = ["Long", "Mid", "Short", "Zero"]
ids_a = (154, 155, 156, 157, 158, 159, 160, 161)
xa, ya = ((204.7, 1.35), (230.6, 1.50)), ((107.7, 2.4), (74.3, 2.6))
out["2a_decay_length_inset"] = {}
for j, n in enumerate(pairs2a):
    out["2a_decay_length_inset"][n] = {"Uniform": read(3, ids_a[2 * j], xa, ya, Q), "Ascend": read(3, ids_a[2 * j + 1], xa, ya, Q)}
pairs2c = ["1e-5", "1e-3", "2e-3", "3e-3"]
ids_c = (410, 411, 412, 413, 414, 415, 416, 417)
xc_, yc_ = ((203.4, 1.35), (229.3, 1.50)), ((229.3, 2.4), (197.0, 2.6))
out["2c_end_lr_inset"] = {}
for j, n in enumerate(pairs2c):
    out["2c_end_lr_inset"][n] = {"Uniform": read(3, ids_c[2 * j], xc_, yc_, Q), "Ascend": read(3, ids_c[2 * j + 1], xc_, yc_, Q)}
# ---- 그림 2(b), (d): 검증 손실 차이(Uniform - Ascend)
xb, yb = ((403.0, 1.3), (466.0, 1.5)), ((107.9, 0.0), (81.5, 0.05))
out["2b_diff_by_decay_length"] = {n: read(3, i, xb, yb) for n, i in zip(pairs2a, (168, 169, 170, 171))}
xd, yd = ((404.4, 1.3), (467.4, 1.5)), ((233.2, 0.0), (205.4, 0.05))
out["2d_diff_by_end_lr"] = {n: read(3, i, xd, yd) for n, i in zip(pairs2c, (424, 425, 426, 427))}
# ---- 학습률 곡선(점선): 감쇠 시작 위치와 끝 단계, 종료 학습률
def lr_curve(pg, i, xc, yc):
    P = read(pg, i, xc, yc)
    peak = max(v for _, v in P)
    k0 = next(k for k, (x, v) in enumerate(P) if v >= 0.995 * peak)  # 워밍업이 끝난 첫 점
    idx = next(k for k in range(k0, len(P)) if P[k][1] < 0.995 * peak)
    start = P[idx - 1][0]
    return dict(peak=round(peak, 4), warmup_end_step_coarse=P[k0][0], first_points=P[:4], decay_start_step=start, end_step=P[-1][0], end_lr=P[-1][1],
                decay_fraction=round((P[-1][0] - start) / P[-1][0], 4))

out["lr_curves"] = {
    "1b_wsd": lr_curve(1, 211, ((331.8, 0.0), (472.7, 1.5)), ((121.6, 0.0), (62.4, 3.0))),
    "1c_cosine_end": None,
}
P = read(1, 347, ((134.8, 0.0), (275.6, 1.5)), ((245.9, 0.0), (186.8, 3.0)))
out["lr_curves"]["1c_cosine_end"] = dict(peak=max(v for _, v in P), end_step=P[-1][0], end_lr=P[-1][1])
xa2, ya2 = ((150.2, 0.0), (267.9, 1.5)), ((120.7, 0.0), (63.0, 3.0))
out["lr_curves"]["2a"] = {n: lr_curve(3, i, xa2, ya2) for n, i in zip(("Long", "Mid", "Short"), (77, 79, 81))}
xc2, yc2 = ((148.8, 0.0), (266.6, 1.5)), ((243.5, 0.0), (185.8, 3.0))
out["lr_curves"]["2c"] = {n: lr_curve(3, i, xc2, yc2) for n, i in zip(("1e-5", "1e-3", "2e-3"), (317, 319, 321))}
# ---- 그림 9: 학습률(1e-3 단위)과 토큰(B)
tx = cal((181.2, 0.0), (431.5, 800.0))
ty = cal((240.9, 0.0), (100.2, 1.0))
def seg(i):
    return [(round(tx(x), 1), round(ty(y), 4)) for x, y in pts(25, i)]
# 점이 두 개인 직선 도형은 pts가 모두 읽는다(items 수 1-3)
out["fig9"] = {"baseline_linear": seg(44), "cdma_wsmd": seg(45), "base_phase": seg(46)}
out["fig9"]["decay_len_baseline_B"] = round(out["fig9"]["baseline_linear"][-1][0] - out["fig9"]["baseline_linear"][1][0], 1)
out["fig9"]["decay_len_cdma_B"] = round(out["fig9"]["cdma_wsmd"][2][0] - out["fig9"]["cdma_wsmd"][1][0], 1)
out["fig9"]["total_B"] = out["fig9"]["baseline_linear"][-1][0]
out["fig9"]["continual_B"] = round(out["fig9"]["total_B"] - out["fig9"]["cdma_wsmd"][0][0], 1)

json.dump(out, open(os.path.join(HERE, "figs_decay_reads.json"), "w"), indent=1)
for k in ("1a_constant", "1b_wsd", "1c_cosine", "8a_constant_preselect", "8b_wsd_preselect", "3m_cosine", "3r_constant"):
    print(k, {n: v[-1] for n, v in out[k].items()})
print(out["2b_diff_by_decay_length"].keys())
print(out["lr_curves"]); print({k: v for k, v in out["fig9"].items() if "B" in k})
