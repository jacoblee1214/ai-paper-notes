"""원문 PDF 쪽 20 그림 10(무작위 보상, 클리핑 제거 대 유지, 시드별 곡선)에서 시드마다 값을 읽는다.

4개 설정 x 9개 시드, 위 줄 MATH-500, 아래 줄 AMC avg@8. 축 보정은 눈금 글자 좌표로 한다.
설정 순서(왼쪽에서 오른쪽): (b) 클리핑 끄기, (c) 미니배치를 롤아웃 크기로 키움, (d) 롤아웃 크기를 줄임, (e) 기본(클리핑 켬).
결과는 digitize_seeds_results.json. 실행: python -I analysis/digitize_seeds.py (pymupdf, numpy, scipy)
"""
import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pymupdf
from scipy import stats

HERE = Path(__file__).parent
doc = pymupdf.open(HERE.parent / "paper" / "paper.pdf")
page = doc[19]
nums = [((w[0] + w[2]) / 2, (w[1] + w[3]) / 2, w[4]) for w in page.get_text("words") if re.fullmatch(r"[\d.]+", w[4])]
SETTINGS = [("no_clip_impl", 72, 168, 66), ("minibatch_1024", 194, 291, 189), ("rollout_8", 317, 413, 311), ("default_clip", 439, 535, 433)]
ROWS = {"MATH-500": (180, 262, 263), "AMC@8": (278, 357, 359)}  # (y 범위 위, 아래, x눈금 y)


def fit(pts):
    v, c = zip(*pts)
    return np.polyfit(v, c, 1)


out = {}
for rname, (y0, y1, xy) in ROWS.items():
    for sname, x0, x1, ycol in SETTINGS:
        xt = [(float(t), x) for x, y, t in nums if abs(y - xy) < 1.5 and x0 - 8 < x < x1 + 8 and t in ("0", "25", "50", "75", "100", "125", "150", "175", "200")]
        yt = [(float(t), y) for x, y, t in nums if abs(x - ycol) < 2 and y0 < y < y1 + 1 and "." in t]
        ax, bx = fit(xt)
        ay, by = fit(yt)
        seeds = []
        for d in page.get_drawings():
            if d["fill"] is not None or d["color"] is None or d.get("stroke_opacity") != 1.0 or len(d["items"]) < 100:
                continue
            r = d["rect"]
            if not (x0 - 3 < r.x0 and r.x1 < x1 + 3 and y0 < r.y0 and r.y1 < y1 + 1):
                continue
            pts = [d["items"][0][1]] + [it[-1] for it in d["items"]]
            xs = np.array([(p.x - bx) / ax for p in pts])
            ys = np.array([(p.y - by) / ay for p in pts])
            seeds.append((xs, ys))
        out[(rname, sname)] = seeds
        assert len(xt) == 9 and len(yt) >= 8, (rname, sname, len(xt), len(yt))

res = {}
for (rname, sname), seeds in out.items():
    start = np.array([s[1][0] for s in seeds])
    end = np.array([s[1][-1] for s in seeds])
    last = np.array([s[0][-1] for s in seeds])
    peak = np.array([s[1].max() for s in seeds])
    res.setdefault(rname, {})[sname] = {
        "n_seeds": len(seeds),
        "start_mean": round(float(start.mean()), 4),
        "end_per_seed": [round(float(v), 4) for v in end],
        "last_step_per_seed": [round(float(v), 1) for v in last],
        "peak_per_seed": [round(float(v), 4) for v in peak],
        "end_mean": round(float(end.mean()), 4),
        "end_sd": round(float(end.std(ddof=1)), 4),
        "end_min": round(float(end.min()), 4),
        "end_max": round(float(end.max()), 4),
        "n_seed_gain_ge_10pt": int(np.sum(end - start >= 0.10)),
        "n_seed_gain_ge_5pt": int(np.sum(end - start >= 0.05)),
        "n_seed_end_below_start": int(np.sum(end < start - 0.01)),
    }
    res[rname][sname]["mean_at_steps"] = {str(k): round(float(np.mean([np.interp(k, sx, sy) for sx, sy in seeds])), 4) for k in (10, 25, 50, 100, 150, 200)}
    res[rname][sname]["sd_at_steps"] = {str(k): round(float(np.std([np.interp(k, sx, sy) for sx, sy in seeds], ddof=1)), 4) for k in (10, 25, 50, 100, 150, 200)}
    # 평균 곡선 t 구간(시드 9개, 정규 근사 아님: t 분포)
    e = end
    half = stats.t.ppf(0.975, len(e) - 1) * e.std(ddof=1) / np.sqrt(len(e))
    res[rname][sname]["end_mean_t95"] = [round(float(e.mean() - half), 4), round(float(e.mean() + half), 4)]

# 설정 사이 비교: 정확 Mann-Whitney(시드 9 대 9, 정확 분포), Welch t
cmp = {}
for rname in ROWS:
    a = np.array(res[rname]["default_clip"]["end_per_seed"])
    for other in ("no_clip_impl", "minibatch_1024", "rollout_8"):
        b = np.array(res[rname][other]["end_per_seed"])
        u = stats.mannwhitneyu(a, b, alternative="two-sided", method="exact")
        t = stats.ttest_ind(a, b, equal_var=False)
        cmp[f"{rname}: default_clip vs {other}"] = {"diff_mean": round(float(a.mean() - b.mean()), 4), "mannwhitney_exact_p": float(u.pvalue), "welch_p": float(t.pvalue)}

# 평균 곡선(위 줄, 그림 10(a))과 시드 평균의 일치 확인: 위 줄 패널 보정
top = {}
for sname, x0, x1, ycol in SETTINGS:
    xt = [(float(t), x) for x, y, t in nums if abs(y - 152) < 1.5 and x0 - 8 < x < x1 + 8 and t in ("0", "25", "50", "75", "100", "125", "150", "175", "200")]
    yt = [(float(t), y) for x, y, t in nums if abs(x - ycol - 1) < 3 and 70 < y < 147 and "." in t]
    ax, bx = fit(xt)
    ay, by = fit(yt)
    for d in page.get_drawings():
        if d["fill"] is not None or d["color"] is None or d.get("stroke_opacity") != 1.0 or len(d["items"]) < 100:
            continue
        r = d["rect"]
        if x0 - 3 < r.x0 and r.x1 < x1 + 3 and 70 < r.y0 and r.y1 < 147:
            pts = [d["items"][0][1]] + [it[-1] for it in d["items"]]
            ys = np.array([(p.y - by) / ay for p in pts])
            top[sname] = {"avg_curve_end": round(float(ys[-1]), 4), "avg_curve_start": round(float(ys[0]), 4)}
res["_top_row_average_curves_MATH"] = top
res["_comparisons"] = cmp
(HERE / "digitize_seeds_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
for r in ("MATH-500", "AMC@8"):
    for s, v in res[r].items():
        print(r, s, v["n_seeds"], "start", v["start_mean"], "end mean", v["end_mean"], "sd", v["end_sd"], "min/max", v["end_min"], v["end_max"], ">=10pt", v["n_seed_gain_ge_10pt"], "below", v["n_seed_end_below_start"])
print(top)
for k, v in cmp.items():
    print(k, v)

# ---------- 그림 8(쪽 15): 무작위 보상 확률 gamma별 곡선 ----------
p15 = doc[14]
n15 = [((w[0] + w[2]) / 2, (w[1] + w[3]) / 2, w[4]) for w in p15.get_text("words") if re.fullmatch(r"[\d.]+", w[4])]
xt = [(float(t), x) for x, y, t in n15 if abs(y - 222) < 1.5 and t in ("0", "50", "100", "150", "200", "250")]
yt = [(float(t), y) for x, y, t in n15 if abs(x - 100) < 2 and 90 < y < 200 and "." in t]
ax, bx = fit(xt)
ay, by = fit(yt)
G8 = {(0.01, 0.07, 0.34): 0.7, (0.07, 0.23, 0.73): 0.5, (0.1, 0.36, 0.9): 0.3, (0.35, 0.66, 0.99): 0.001}  # 범례 순서(어두운 색 -> 밝은 색)
fig8 = {}
for d in p15.get_drawings():
    if d["fill"] is not None or d["color"] is None or len(d["items"]) < 10:
        continue
    key = tuple(round(c, 2) for c in d["color"])
    if key in G8 and d.get("stroke_opacity") == 1.0:
        pts = [d["items"][0][1]] + [it[-1] for it in d["items"]]
        xs = np.array([(p.x - bx) / ax for p in pts])
        ys = np.array([(p.y - by) / ay for p in pts])
        base0 = ys[0]
        gain = ys[-1] - base0
        e = {"start": round(float(ys[0]), 4), "end": round(float(ys[-1]), 4), "last_step": round(float(xs[-1]), 1), "min": round(float(ys.min()), 4), "min_step": round(float(xs[ys.argmin()]), 1)}
        # 처음으로 0.65를 넘는 단계(시작 0.49-0.52 기준 +13점 이상)
        idx = np.nonzero(ys >= 0.65)[0]
        e["first_step_ge_0.65"] = round(float(xs[idx[0]]), 1) if len(idx) else None
        idx = np.nonzero(ys >= base0 + 0.5 * gain)[0]
        e["step_half_gain"] = round(float(xs[idx[0]]), 1)
        e["mean_last_50_steps"] = round(float(ys[xs >= xs[-1] - 50].mean()), 4)
        fig8[str(G8[key])] = e
fig8["0"] = {"flat_level": round(float((152.0 - by) / ay), 4), "note": "곡선이 한 수준으로 평평함(y=152pt)"}
res["_fig8_gamma_curves"] = fig8
(HERE / "digitize_seeds_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("fig8", json.dumps(fig8, ensure_ascii=False))
print("fig10 start per seed (MATH):", {s: [round(float(x[1][0]), 3) for x in out[("MATH-500", s)]] for s in ("no_clip_impl", "default_clip")})
