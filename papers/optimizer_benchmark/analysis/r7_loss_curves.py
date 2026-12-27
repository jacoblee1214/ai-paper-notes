"""R7: 원문 그림 3(b, 큰 배치 행), 14(210M), 17(720M)의 벡터 손실 곡선을 읽어 AdamW 대비 옵티마이저별 손실 차이 곡선을 만들고
(1) 같은 길이 실행의 최종 격차, (2) 학습 중 부호가 바뀌는 시점, (3) 격차 크기를 잡음 대리값 SIGMA와 비교한 값을 r7_loss_curves_results.json에 저장한다.
그림 3(a)(작은 배치 행)는 PDF에서 래스터 이미지라 읽지 못한다. 색 -> 옵티마이저는 digitize_figs.py와 같다.
같은 토큰 위치에서 비교하려고 두 곡선을 공통 격자(50점)에 선형 보간한다. 곡선 끝점의 최종 손실은 보간 없이 경로의 마지막 점을 쓴다.
SIGMA = 0.002는 03 §4의 잡음 대리값(옵티마이저 사이 격차 해상도 판단에 쓴 값)이다. 시드 분산을 잰 값이 아니다.
의존: pymupdf, numpy. 실행: tools/memguard.sh 1024 python3 optimizer_benchmark/analysis/r7_loss_curves.py (저장소 루트에서)
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
rc = lambda c: tuple(round(v, 2) for v in (c or ()))
SIGMA = 0.002
COLOR = {
    (0.44, 0.45, 0.45): "Sophia", (0.19, 0.84, 0.78): "Signum", (1.0, 0.3, 0.0): "SF-AdamW",
    (1.0, 0.8, 0.0): "Lion", (0.59, 0.29, 0.0): "MARS", (0.6, 0.0, 0.6): "Prodigy",
    (0.91, 0.48, 0.62): "ADOPT", (0.12, 0.56, 1.0): "AdamW", (0.0, 0.0, 0.0): "D-Muon",
    (0.0, 0.39, 0.0): "SOAP", (1.0, 0.0, 0.0): "AdEMAMix",
}


def num(s):
    try:
        return float(s.replace(":", "."))
    except ValueError:
        return None


def words_near(words, x, ylo, yhi, tol=3):
    return sorted([(num(w[4]), (w[1] + w[3]) / 2 - 2.3) for w in words if num(w[4]) is not None and abs((w[0] + w[2]) / 2 - x) < tol and ylo <= (w[1] + w[3]) / 2 <= yhi])


def panel_curves(page, xr, yr, yt_x, tok_pos, ylo, yhi):
    """tok_pos: {토큰(B): x(pt)}. 반환: {옵티마이저: {예산: (토큰 배열, 손실 배열)}}"""
    words = page.get_text("words")
    yt = words_near(words, yt_x, ylo, yhi)
    A = np.polyfit([c for v, c in yt], [v for v, c in yt], 1)
    xs = sorted(tok_pos.items())
    Ax = np.polyfit([x for t, x in xs], [t for t, x in xs], 1)
    out = defaultdict(dict)
    for d in page.get_drawings():
        c = rc(d["color"])
        r = d["rect"]
        if d["type"] == "s" and len(d["items"]) > 10 and c in COLOR and xr[0] <= r.x0 and r.x1 <= xr[1] and yr[0] <= r.y0 and r.y1 <= yr[1]:
            pts = []
            for it in d["items"]:
                for q in (it[1], it[2]):
                    if not pts or (abs(pts[-1][0] - q.x) > 1e-6 or abs(pts[-1][1] - q.y) > 1e-6):
                        pts.append((q.x, q.y))
            pts = np.array(pts)
            budget = min(tok_pos, key=lambda k: abs(tok_pos[k] - pts[:, 0].max()))
            if abs(tok_pos[budget] - pts[:, 0].max()) > 1.5:
                continue
            t = np.polyval(Ax, pts[:, 0])
            L = np.polyval(A, pts[:, 1])
            out[COLOR[c]][budget] = (t, L)
    return out, float(max(abs(np.polyval(A, c) - v) for v, c in yt)), abs(A[0])


def analyze(curves, ref="AdamW"):
    res = {}
    base = curves[ref]
    for opt, runs in curves.items():
        if opt == ref:
            continue
        per = {}
        for b, (t, L) in runs.items():
            if b not in base:
                continue
            t0, L0 = base[b]
            lo, hi = max(t.min(), t0.min()), min(t.max(), t0.max())
            g = np.linspace(lo + 0.3 * (hi - lo), hi, 50)  # 학습 초반 30%는 워밍업·급강하라 제외
            diff = np.interp(g, t, L) - np.interp(g, t0, L0)
            sgn = np.sign(diff)
            flips = [round(float(g[i]), 2) for i in range(1, len(g)) if sgn[i] != sgn[i - 1]]
            per[str(b)] = {"final_loss": round(float(L[-1]), 4), "final_gap_vs_AdamW": round(float(L[-1] - L0[-1]), 4),
                           "final_gap_over_sigma": round(float((L[-1] - L0[-1]) / SIGMA), 1),
                           "sign_flips_at_tokens_B": flips, "max_abs_gap_last70pct": round(float(np.abs(diff).max()), 4)}
        res[opt] = per
    return res


def finals(curves):
    return {o: {str(b): round(float(L[-1]), 4) for b, (t, L) in sorted(r.items())} for o, r in curves.items()}


out = {"SIGMA_proxy": SIGMA}
ALL = {"fig17": {}, "fig14": {}, "fig3b": {}}  # 한 그림의 패널들은 같은 축이라 곡선을 합쳐 AdamW와 비교한다
# ---- 그림 17 (쪽 12): 720M, 배치 1M, 예산 8/16/48B
p = doc[12]
for nm, xr, ytx, tp in (("fig17a", (130, 235), 123.6, {8: 145.4, 16: 161.1, 48: 224.1}), ("fig17b", (262, 368), 256.5, {8: 278.3, 16: 294.1, 48: 357.0}), ("fig17c", (395, 500), 389.5, {8: 411.3, 16: 427.0, 48: 490.0})):
    cv, resid, lpp = panel_curves(p, xr, (290, 380), ytx, tp, 295, 380)
    out[nm] = {"calib_resid": round(resid, 5), "loss_per_pt": round(lpp, 5), "finals": finals(cv), "panel_has_AdamW": "AdamW" in cv}
    ALL["fig17"].update(cv)
    out["_curves_" + nm] = {o: {str(b): [[round(float(a), 3), round(float(c), 4)] for a, c in zip(t[::4], L[::4])] for b, (t, L) in r.items() if b == 48} for o, r in cv.items() if o in ("AdamW", "SOAP")}
# ---- 그림 14 (쪽 10): 210M, 배치 256x512, 예산 1..16.8B
p = doc[10]
TOK = [1, 2.1, 4.2, 6.3, 8.4, 16.8]
pan = {"fig14a": ((125, 235), 123.6, [135.5, 141.4, 153.1, 164.9, 176.7, 223.7]), "fig14b": ((258, 368), 256.5, [268.5, 274.3, 286.1, 297.8, 309.6, 356.6]),
       "fig14c": ((391, 500), 389.5, [401.4, 407.3, 419.0, 430.8, 442.5, 489.6])}
for nm, (xr, ytx, xs) in pan.items():
    cv, resid, lpp = panel_curves(p, xr, (365, 455), ytx, dict(zip(TOK, xs)), 375, 450)
    out[nm] = {"calib_resid": round(resid, 5), "loss_per_pt": round(lpp, 5), "finals": finals(cv), "panel_has_AdamW": "AdamW" in cv}
    ALL["fig14"].update(cv)
    out["_curves_" + nm] = {o: {str(b): [[round(float(a), 3), round(float(c), 4)] for a, c in zip(t[::6], L[::6])] for b, (t, L) in r.items() if b == 16.8} for o, r in cv.items() if o in ("AdamW",)}
# ---- 그림 3 (쪽 2) 큰 배치 행(b): y 눈금이 498.1.. 인 아래 행
p = doc[2]
for nm, xr, ytx, xs in (("fig3b_left", (130, 235), 123.6, [135.5, 141.4, 153.2, 164.9, 176.7, 223.7]), ("fig3b_mid", (265, 370), 259.0, [271.0, 276.8, 288.6, 300.3, 312.1, 359.1])):
    cv, resid, lpp = panel_curves(p, xr, (420, 520), ytx, dict(zip(TOK, xs)), 430, 505)
    out[nm] = {"calib_resid": round(resid, 5), "loss_per_pt": round(lpp, 5), "finals": finals(cv), "panel_has_AdamW": "AdamW" in cv}
    ALL["fig3b"].update(cv)
for fk, cvs in ALL.items():
    out[fk + "_merged_vs_AdamW"] = {"finals": finals(cvs), "vs_AdamW": analyze(cvs)}
json.dump(out, open(ROOT / "analysis" / "r7_loss_curves_results.json", "w"), ensure_ascii=False)
for k, v in out.items():
    if isinstance(v, dict) and "calib_resid" in v:
        print(k, "resid", v["calib_resid"], "optimizers", list(v["finals"]))
