"""원문 PDF(arXiv v2)의 벡터 그림에서 점을 읽어 R1-Zero의 학습 곡선을 재분석한다. 결과는 digitize_results.json.

읽는 그림(쪽은 1부터)
  쪽 4  그림 1a: AIME 2024 pass@1(파랑)과 cons@16(빨강), 사람 평균(초록 선) / 그림 1b: 응답 평균 길이(파랑, 선분 4213개)
  쪽 39 그림 9a: 반성 단어 빈도(빨강), 그림 9b: 'wait' 빈도(파랑)

축 보정은 눈금 글자(pdf 텍스트)의 중심 좌표로 한다. 보정 점검: 그림 1a의 첫 점이 본문의 15.6%,
사람 기준선이 그림 10의 37.8%와 맞는지 확인한다.
선택한 선분 길이는 벡터 선분 수로 식별했다(그림 1a 42개, 1b 4213개, 9a와 9b 47개).

실행: python3 -I analysis/digitize_figures.py   (pymupdf, numpy, scipy, 약 14 MB)
"""
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pymupdf
from scipy import stats

HERE = Path(__file__).parent
PDF = HERE.parent / "paper" / "paper.pdf"
doc = pymupdf.open(PDF)
OUT = {}


def poly(page, n_items, color=None):
    for d in doc[page - 1].get_drawings():
        if len(d["items"]) == n_items and (color is None or d["color"] == color):
            pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
            return np.array([p.x for p in pts]), np.array([p.y for p in pts]), d


def label_centers(page, y_lo, y_hi, x_lo, x_hi):
    out = {}
    for w in doc[page - 1].get_text("words"):
        t = w[4].replace(",", "")
        if y_lo < w[1] < y_hi and x_lo < w[0] < x_hi and t.replace(".", "").isdigit():
            out[float(t)] = ((w[0] + w[2]) / 2, (w[1] + w[3]) / 2)
    return out


def linfit(vals_px, centers):
    """값 -> 픽셀 선형 보정 (최소제곱)."""
    v = np.array(list(centers.keys()))
    px = np.array([centers[k] for k in centers])
    a, b = np.polyfit(v, px, 1)
    return a, b


# ---------------- 그림 1a (쪽 4, 왼쪽 패널)
xl = label_centers(4, 230, 242, 90, 290)               # 0..10000, x축
yl = label_centers(4, 90, 225, 80, 94)                # 0.2..0.9, y축
ax, bx = linfit(None, {k: v[0] for k, v in xl.items()})
ay, by = linfit(None, {k: v[1] for k, v in yl.items()})
sx, sy = lambda x: (x - bx) / ax, lambda y: (y - by) / ay
X, Yp, _ = poly(4, 42, (0.0, 0.0, 1.0))
_, Yc, _ = poly(4, 42, (1.0, 0.0, 0.0))
step = sx(X)
pass1 = sy(Yp) * 100
cons = sy(Yc) * 100
human = None
for d in doc[3].get_drawings():
    if d["color"] == (0.0, 0.5, 0.0) and len(d["items"]) == 1 and abs(d["items"][0][1].y - d["items"][0][2].y) < 0.01 and d["items"][0][1].x < 120:
        pass
    if d["color"] == (0.0, 0.5, 0.0) and len(d["items"]) == 1 and d["items"][0][2].x - d["items"][0][1].x > 150:
        human = sy(d["items"][0][1].y) * 100
OUT["fig1a_calibration_checks"] = {"first_point_step": round(float(step[0])), "first_point_pass1_pct": round(float(pass1[0]), 2), "paper_text": 15.6,
                                   "human_line_pct": round(float(human), 2), "paper_fig10_human": 37.8,
                                   "last_point_step": round(float(step[-1])), "last_point_pass1_pct": round(float(pass1[-1]), 2), "paper_text_final": 77.9}
OUT["fig1a_points"] = [{"step": int(round(s)), "pass1": round(float(a), 1), "cons16": round(float(b), 1)} for s, a, b in zip(step, pass1, cons)]
# 곡선의 잡음: 5000-10000 구간에서 국소 선형 추세를 뺀 잔차의 표준편차(단일 실행의 점간 흔들림)
m = (step >= 4000)
res = pass1[m] - np.polyval(np.polyfit(step[m], pass1[m], 1), step[m])
OUT["fig1a_resid_sd_pp_steps_ge4000"] = round(float(res.std(ddof=2)), 2)
OUT["fig1a_first_step_pass1_above_human"] = int(round(step[np.argmax(pass1 > human)]))
OUT["fig1a_cons16_values_distinct_in_k_of_30"] = sorted({round(float(v) * 30 / 100, 1) for v in cons[step > 6000]})
OUT["fig1a_cons16_last_equals_26_of_30"] = bool(abs(cons[-1] - 100 * 26 / 30) < 0.4)
OUT["fig1a_pass1_sampling_SE_pp_if_16_samples_30q_upper"] = round(100 * (0.25 / (16 * 30)) ** 0.5, 2)

# ---------------- 그림 1b (쪽 4, 오른쪽 패널): 평균 길이
xl2 = label_centers(4, 230, 242, 320, 515)
yl2 = {k: v for k, v in label_centers(4, 95, 235, 300, 320).items()}
ax2, bx2 = linfit(None, {k: v[0] for k, v in xl2.items()})
ay2, by2 = linfit(None, {k: v[1] for k, v in yl2.items()})
Xl, Yl, _ = poly(4, 4213, (0.0, 0.0, 1.0))
step_l = (Xl - bx2) / ax2
len_l = (Yl - by2) / ay2
def at(s, w=40):
    mm = abs(step_l - s) < w
    if not mm.any():                      # 곡선이 끝나는 단계(약 10,200) 뒤는 마지막 값으로 고정
        mm = abs(step_l - min(s, float(step_l.max()))) < w
    return float(len_l[mm].mean())
OUT["fig1b_mean_length_tokens"] = {str(s): round(at(s)) for s in (0, 500, 1000, 2000, 4000, 6000, 8000, 8200, 8500, 9000, 10000)}
OUT["fig1b_length_ratio_10000_over_start"] = round(at(10000) / at(0), 1)
sl_before = np.polyfit(step_l[(step_l > 7000) & (step_l < 8100)], len_l[(step_l > 7000) & (step_l < 8100)], 1)[0] * 100
sl_after = np.polyfit(step_l[(step_l > 8300) & (step_l < 8900)], len_l[(step_l > 8300) & (step_l < 8900)], 1)[0] * 100
sl_early = np.polyfit(step_l[(step_l > 1000) & (step_l < 7000)], len_l[(step_l > 1000) & (step_l < 7000)], 1)[0] * 100
OUT["fig1b_slope_tokens_per_100steps"] = {"1000-7000": round(float(sl_early)), "7000-8100": round(float(sl_before)), "8300-8900": round(float(sl_after))}
OUT["fig1b_jump_8000_to_8500_tokens"] = round(at(8500) - at(8000))
OUT["fig1b_note"] = "최대 길이는 8.2k 단계에서 32,768에서 65,536으로 바뀐다(2.1절, 부록 B.4.1). 평균 길이의 급등과 AIME의 도약(그림 1a)이 같은 구간이다."

# ---------------- 그림 9 (쪽 39)
xl9a = label_centers(39, 245, 255, 100, 285)
yl9a = label_centers(39, 95, 250, 85, 100)
a9x, b9x = linfit(None, {k: v[0] for k, v in xl9a.items()})
a9y, b9y = linfit(None, {k: v[1] for k, v in yl9a.items()})
Xa, Ya, _ = poly(39, 47, (1.0, 0.0, 0.0))
step_a = (Xa - b9x) / a9x
refl = (Ya - b9y) / a9y
xl9b = label_centers(39, 245, 255, 320, 510)
yl9b = label_centers(39, 100, 245, 305, 320)
a9bx, b9bx = linfit(None, {k: v[0] for k, v in xl9b.items()})
a9by, b9by = linfit(None, {k: v[1] for k, v in yl9b.items()})
Xb, Yb, _ = poly(39, 47, (0.0, 0.0, 1.0))
step_b = (Xb - b9bx) / a9bx
wait = (Yb - b9by) / a9by
OUT["fig9a_reflection_count"] = [{"step": int(round(s)), "count": round(float(v))} for s, v in zip(step_a, refl)]
OUT["fig9b_wait_count"] = [{"step": int(round(s)), "count": round(float(v))} for s, v in zip(step_b, wait)]
# 같은 단계의 평균 길이로 나눈 값(길이 보정). 단위는 논문에 없다(응답당인지 묶음 합인지).
len_at = np.array([at(s, 100) for s in step_a])
dens_r = refl / len_at
dens_w = wait / len_at
def q(a, lo, hi, st=step_a): return float(np.mean(a[(st >= lo) & (st <= hi)]))
OUT["fig9a_reflection_count_ratio_late_over_early"] = round(q(refl, 9000, 10400) / q(refl, 200, 1000), 1)
OUT["fig9a_mean_length_ratio_late_over_early"] = round(q(len_at, 9000, 10400) / q(len_at, 200, 1000), 1)
OUT["fig9a_count_per_token_ratio_late_over_early"] = round(q(dens_r, 9000, 10400) / q(dens_r, 200, 1000), 2)
OUT["fig9b_wait_count_by_window"] = {"<=3800": round(q(wait, 200, 3800, step_b), 1), "4000-6000": round(q(wait, 4000, 6000, step_b), 1),
                                     "6200-8000": round(q(wait, 6200, 8000, step_b), 1), "8200-10400": round(q(wait, 8200, 10400, step_b), 1),
                                     "max": round(float(wait.max())), "step_of_max": int(round(step_b[np.argmax(wait)]))}
OUT["fig9b_wait_per_length_by_window_rel"] = {k: round(q(dens_w, lo, hi, step_b) / q(dens_w, 8200, 10400, step_b), 3)
                                              for k, (lo, hi) in {"<=3800": (200, 3800), "4000-6000": (4000, 6000), "6200-8000": (6200, 8000), "8200-10400": (8200, 10400)}.items()}
rho, p = stats.spearmanr(wait, len_at)
OUT["fig9b_spearman_wait_vs_meanlength"] = [round(float(rho), 2), float(p)]
rho2, p2 = stats.spearmanr(wait, step_b)
OUT["fig9b_spearman_wait_vs_step"] = [round(float(rho2), 2), float(p2)]
# 8.2k 전후: 'wait'가 급등하는 첫 단계
first_big = int(round(step_b[np.argmax(wait > 200)]))
OUT["fig9b_first_step_wait_gt_200"] = first_big
OUT["fig9b_note"] = "wait 빈도의 최대(약 1,500)는 단계 8,600 근처이며 8.2k의 최대 길이 변경 직후다. 그림에는 실행이 하나뿐이고 오차 띠가 없다."

Path(HERE / "digitize_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in OUT.items() if not k.endswith("points") and not k.startswith(("fig9a_reflection_count\"", "fig9b_wait_count\""))
                  and k not in ("fig9a_reflection_count", "fig9b_wait_count")}, ensure_ascii=False, indent=1))
