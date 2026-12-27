"""R6: 원문 그림 7(weight decay), 9(학습률), 10(워밍업), 21(β 재조정)의 벡터 값을 읽어 r6_hparam_figs_results.json에 저장한다.
방법은 digitize_figs.py와 같다. 세로 격자선(회색 가로선)과 눈금 글자(글자 중심이 격자선 2.3 pt 아래)로 선형 맞춤하고,
점 그림은 채워진 마커의 경계 상자 중심, 막대 그림은 막대 윗변, 곡선 그림은 곡선(경로)의 마지막 점을 읽는다.
색 -> 옵티마이저는 각 그림의 범례 순서로 정한다. 의존: pymupdf, numpy.
실행: tools/memguard.sh 1024 python3 optimizer_benchmark/analysis/r6_digitize_hparam_figs.py (저장소 루트에서)
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
GRAY = (0.8, 0.8, 0.8)
rc = lambda c: tuple(round(v, 2) for v in (c or ()))
COLOR = {
    (0.44, 0.45, 0.45): "Sophia", (0.19, 0.84, 0.78): "Signum", (1.0, 0.3, 0.0): "SF-AdamW",
    (1.0, 0.8, 0.0): "Lion", (0.59, 0.29, 0.0): "MARS", (0.6, 0.0, 0.6): "Prodigy",
    (0.91, 0.48, 0.62): "ADOPT", (0.12, 0.56, 1.0): "AdamW", (0.0, 0.0, 0.0): "D-Muon",
    (0.0, 0.39, 0.0): "SOAP", (1.0, 0.0, 0.0): "AdEMAMix",
}


def num(s):
    try:
        return float(s.replace(":", ".").replace("−", "-"))
    except ValueError:
        return None


def hgrid(page, x0, x1):
    out = []
    for d in page.get_drawings():
        if d["type"] == "s" and rc(d["color"]) == GRAY and len(d["items"]) == 1:
            a, b = d["items"][0][1], d["items"][0][2]
            if abs(a.y - b.y) < 0.01 and abs(min(a.x, b.x) - x0) < 12 and abs(max(a.x, b.x) - x1) < 12:
                out.append(a.y)
    return sorted(set(round(v, 1) for v in out))


def calib(page, x0, x1, ymin, ymax):
    words = page.get_text("words")
    pairs = []
    for gy in hgrid(page, x0, x1):
        if not (ymin <= gy <= ymax):
            continue
        for w in words:
            v = num(w[4])
            if v is not None and w[2] <= x0 + 2 and w[0] > x0 - 40 and abs((w[1] + w[3]) / 2 - 2.3 - gy) < 1.6:
                pairs.append((gy, v))
    pairs = sorted(set(pairs))
    A = np.polyfit([p[0] for p in pairs], [p[1] for p in pairs], 1)
    return A, max(abs(np.polyval(A, p[0]) - p[1]) for p in pairs), pairs


def tick_calib(page, xtick, ymin, ymax):
    """격자선이 없을 때: 눈금 글자 중심(x = xtick 근처) - 2.3 pt를 격자 위치로 쓴다."""
    pairs = []
    for w in page.get_text("words"):
        v = num(w[4])
        if v is not None and abs((w[0] + w[2]) / 2 - xtick) < 3 and ymin <= (w[1] + w[3]) / 2 <= ymax:
            pairs.append(((w[1] + w[3]) / 2 - 2.3, v))
    pairs = sorted(set(pairs))
    A = np.polyfit([p[0] for p in pairs], [p[1] for p in pairs], 1)
    return A, max(abs(np.polyval(A, p[0]) - p[1]) for p in pairs), pairs


res = {}

# ---- 그림 9 (쪽 8): 124M, 16.8B 토큰, 학습률 {1e-4, 3e-4, 5e-4, 1e-3, 2e-3} 최종 검증 손실
p = doc[8]
LRS = [1e-4, 3e-4, 5e-4, 1e-3, 2e-3]
for nm, (x0, x1, xr, xt) in {"fig9a": (110.5, 300.6, (140, 295), 129.3), "fig9b": (311.4, 501.5, (340, 495), 330.8)}.items():
    A, resid, pairs = tick_calib(p, xt, 100, 190)
    mk = defaultdict(list)
    for d in p.get_drawings():
        r = d["rect"]
        fl = rc(d["fill"])
        if d["type"] in ("f", "fs") and fl in COLOR and 1 < r.width < 7 and 1 < r.height < 7 and xr[0] <= r.x0 <= xr[1] and 100 < r.y0 < 190:
            mk[fl].append((r.x0 + r.width / 2, r.y0 + r.height / 2))
    ser = {}
    for col, pts in mk.items():
        pts = sorted(pts)
        if len(pts) < 3:
            continue
        # 마커 x 위치 -> 격자 인덱스(5칸 등간격: 학습률 눈금 글자 x로 매핑)
        xs = [(num(w[4]), (w[0] + w[2]) / 2) for w in p.get_text("words") if num(w[4]) in LRS and xr[0] - 10 <= (w[0] + w[2]) / 2 <= xr[1] + 10 and abs((w[1] + w[3]) / 2 - 184.0) < 2]
        xs = sorted(xs)
        loss = {}
        for q in pts:
            lr, tx = min(xs, key=lambda t: abs(t[1] - q[0]))
            if abs(tx - q[0]) > 3:  # 범례 마커 제외
                continue
            loss[str(lr)] = round(float(np.polyval(A, q[1])), 4)
        ser[COLOR[col]] = loss
    res[nm] = {"calib_resid": round(float(resid), 5), "loss_per_pt": round(abs(A[0]), 5), "final_loss_by_lr": ser}

# ---- 그림 10 (쪽 8): 124M, 워밍업 {0.27, 1, 4.2}B 토큰 막대
A, resid, pairs = tick_calib(p, 171.2, 540, 650)
bars = []
for d in p.get_drawings():
    r = d["rect"]
    if d["type"] in ("fs", "f") and r.y1 > 1000 and 5 < r.width < 14 and 530 <= r.y0 <= 660 and 140 < r.x0 < 470:
        bars.append((rc(d["fill"]), r.x0 + r.width / 2, r.y0))
    elif d["type"] == "s" and not d["fill"] and r.y1 > 1000 and 5 < r.width < 14 and 530 <= r.y0 <= 660 and 140 < r.x0 < 470:
        bars.append(((), r.x0 + r.width / 2, r.y0))
bars.sort(key=lambda b: b[1])
groups = {"warmup_0.27B": [], "warmup_1B": [], "warmup_4.2B": []}
xs_all = [b[1] for b in bars]
cut = sorted(range(1, len(xs_all)), key=lambda i: -(xs_all[i] - xs_all[i - 1]))[:2]  # 막대 사이 가장 큰 두 틈이 그룹 경계
cut = sorted(cut)
for i, (fl, x, y) in enumerate(bars):
    g = "warmup_0.27B" if i < cut[0] else ("warmup_1B" if i < cut[1] else "warmup_4.2B")
    groups[g].append((COLOR.get(fl, "Muon(hatched)" if fl == () else str(fl)), round(float(np.polyval(A, y)), 4)))
res["fig10_warmup_bars"] = {"calib_resid": round(float(resid), 5), "loss_per_pt": round(abs(A[0]), 5), "groups_left_to_right": groups,
                            "note": "워밍업 토큰 0.27/1/4.2B는 {2, 8, 32}k 스텝에 해당"}

# ---- 그림 7 (쪽 7): AdamW 등 weight decay. 곡선(경로)의 마지막 점 = 그 토큰 예산 실행의 최종 손실
p = doc[7]
TOKX = {1: 139.3, 2.1: 145.3, 4.2: 157.1, 6.3: 169.0, 8.4: 180.9, 16.8: 228.3}
LEG = {
    "fig7a": {(0.12, 0.56, 1.0): "AdamW wd0.1", (0.0, 0.16, 0.6): "AdamW wd0.5", (0.0, 0.64, 0.58): "Signum wd0.5", (0.8, 0.6, 0.0): "Lion wd0.5"},
    "fig7b": {(0.12, 0.56, 1.0): "AdamW wd0.1", (0.0, 0.36, 0.8): "AdamW no wd", (0.0, 0.16, 0.6): "AdamW wd0.5"},
}
for nm, xt, off in (("fig7a", 255.5, 0.0), ("fig7b", 255.5, 132.7)):
    pass
A_a, resid_a, _ = tick_calib(p, 122.6, 115, 175)
A_b, resid_b, _ = tick_calib(p, 255.5, 115, 175)
for nm, (xlo, xhi, A, resid) in {"fig7a": (130, 235, A_a, resid_a), "fig7b": (263, 368, A_b, resid_b)}.items():
    ser = defaultdict(dict)
    for d in p.get_drawings():
        c = rc(d["color"])
        r = d["rect"]
        if d["type"] == "s" and len(d["items"]) > 15 and c in LEG[nm] and xlo <= r.x0 and r.x1 <= xhi and 100 < r.y0 < 190:
            last = d["items"][-1]
            y = last[-1].y if hasattr(last[-1], "y") else last[2].y
            tok = min(TOKX, key=lambda k: abs(TOKX[k] + (132.7 if nm == "fig7b" else 0) - r.x1))
            ser[LEG[nm][c]][str(tok)] = round(float(np.polyval(A, y)), 4)
    res[nm] = {"calib_resid": round(float(resid), 5), "loss_per_pt": round(abs(A[0]), 5), "final_loss_by_tokens_B": dict(ser)}

# ---- 그림 21 (쪽 38): β 재조정 막대 (16.8B, 33.6B 토큰)
p = doc[38]
A, resid, pairs = tick_calib(p, 333.2, 205, 330)
NAMES = {(0.8, 0.0, 0.0): "AdEMAMix b3=0.9999", (1.0, 0.0, 0.0): "AdEMAMix b3=0.999", (0.0, 0.39, 0.0): "SOAP b2=0.999", (0.2, 0.59, 0.2): "SOAP b2=0.9999"}
out = {"16.8B": {}, "33.6B": {}}
for d in p.get_drawings():
    r = d["rect"]
    fl = rc(d["fill"])
    if d["type"] == "fs" and r.y1 > 1000 and fl in NAMES and 340 < r.x0 < 500:
        out["16.8B" if r.x0 < 420 else "33.6B"][NAMES[fl]] = round(float(np.polyval(A, r.y0)), 4)
res["fig21b_final_loss_bars"] = {"calib_resid": round(float(resid), 5), "loss_per_pt": round(abs(A[0]), 5), "bars": out}


# ---- 그림 11 (쪽 9): 스케줄러 비교(코사인, 선형, WSD). 곡선의 마지막 점 = 그 토큰 예산 실행의 최종 손실
p = doc[9]
PANELS = {
    "fig11a_Muon": (122.6, 0.0, {(0.0, 0.0, 0.0): "cosine", (0.4, 0.4, 0.4): "linear", (0.2, 0.2, 0.2): "WSD"}),
    "fig11b_Sophia": (255.5, 132.7, {(0.44, 0.45, 0.45): "cosine", (0.64, 0.65, 0.65): "linear", (0.24, 0.25, 0.25): "WSD"}),
    "fig11c_AdamW": (388.5, 265.9, {(0.12, 0.56, 1.0): "cosine", (0.0, 0.36, 0.8): "linear", (0.0, 0.16, 0.6): "WSD"}),
}
for nm, (xt, off, cmap) in PANELS.items():
    A, resid, _ = tick_calib(p, xt, 260, 330)
    ser = defaultdict(dict)
    for d in p.get_drawings():
        c = rc(d["color"])
        r = d["rect"]
        if d["type"] == "s" and len(d["items"]) > 10 and c in cmap and xt - 5 < r.x0 < xt + 160 and 260 < r.y0 < 330:
            last = d["items"][-1]
            y = last[-1].y
            tok = min(TOKX, key=lambda k: abs(TOKX[k] + off - r.x1))
            if abs(TOKX[tok] + off - r.x1) < 1.5:
                ser[cmap[c]][str(tok)] = round(float(np.polyval(A, y)), 4)
    res[nm] = {"calib_resid": round(float(resid), 5), "loss_per_pt": round(abs(A[0]), 5), "final_loss_by_tokens_B": dict(ser)}

json.dump(res, open(ROOT / "analysis" / "r6_hparam_figs_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False))
