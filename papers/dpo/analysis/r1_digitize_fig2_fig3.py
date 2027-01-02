"""R1: 원문 PDF의 그림 2(쪽 인덱스 6)와 그림 3(쪽 인덱스 7) 벡터 도형에서 값을 읽어 프런티어 순서와 온도 강건성을 표로 재계산한다.

축 보정: 검은 눈금 표시(짧은 선)의 위치를 눈금 값에 직선 적합한다(잔차를 결과에 적음).
그림 2 왼쪽: 색이 채워진 원 = (KL, 보상) 점. 범례 안의 원은 범례 사각형보다 나중에 그려진 원으로 걸러 낸다.
그림 2 오른쪽, 그림 3: 꺾은선 꼭짓점 = 점, 같은 색의 세로선 = 오차 막대(논문이 무엇인지 적지 않음, 표시된 대로 반폭으로 읽음).
학습·모델 호출 없음. 결과: r1_digitize_fig2_fig3_results.json. 실행: python r1_digitize_fig2_fig3.py (pymupdf, numpy)
"""
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pymupdf

HERE = Path(__file__).parent
doc = pymupdf.open(HERE.parent / "paper" / "paper.pdf")


def rc(t):
    return tuple(round(x, 2) for x in t) if t else None


LEFT_COLORS = {(0.9, 0.67, 0.01): "DPO", (0.46, 0.44, 0.7): "PPO-GT (TRL)", (0.11, 0.62, 0.47): "Unlikelihood", (0.85, 0.37, 0.01): "PPO-GT (our impl.)", (0.91, 0.16, 0.54): "PPO (our impl.)", (0.4, 0.65, 0.12): "Preferred-FT"}
RIGHT_COLORS = {(0.9, 0.67, 0.01): "DPO", (0.91, 0.16, 0.54): "PPO", (0.4, 0.65, 0.12): "Preferred-FT", (0.85, 0.37, 0.01): "SFT", (0.11, 0.62, 0.47): "GPT-J", (0.46, 0.44, 0.7): "Best of 128"}


def ticks(page, x0, x1, y0, y1):
    """패널 영역(축 바깥 눈금 포함)의 검은 눈금 표시. 반환 (x 눈금들 정렬, y 눈금들 정렬)."""
    xt, yt = [], []
    for d in page.get_drawings():
        if rc(d.get("color")) != (0, 0, 0) or len(d["items"]) != 1 or d.get("fill") is None:
            continue
        r = d["rect"]
        if not (x0 - 8 <= r.x0 and r.x1 <= x1 + 1 and y0 - 1 <= r.y0 and r.y1 <= y1 + 6):
            continue
        if abs(r.x1 - r.x0) < 1e-6 and 1 < r.y1 - r.y0 < 3:
            xt.append(r.x0)
        if abs(r.y1 - r.y0) < 1e-6 and 1 < r.x1 - r.x0 < 3:
            yt.append(r.y0)
    return sorted(set(round(v, 2) for v in xt)), sorted(set(round(v, 2) for v in yt))


def fit(pos, vals):
    a, b = np.polyfit(pos, vals, 1)
    resid = float(np.max(np.abs(a * np.array(pos) + b - np.array(vals))))
    return a, b, resid


def calib(page, box, xvals, yvals_top_down):
    xt, yt = ticks(page, *box)
    assert len(xt) == len(xvals), (box, xt)
    assert len(yt) == len(yvals_top_down), (box, yt)
    ax, bx, rx = fit(xt, xvals)
    ay, by, ry = fit(yt, yvals_top_down)
    return (ax, bx, ay, by), {"x_fit_max_resid": rx, "y_fit_max_resid": ry, "n_xticks": len(xt), "n_yticks": len(yt)}


out = {}

# ---------------- 그림 2 왼쪽 ----------------
p = doc[6]
cal, info = calib(p, (131, 302, 85, 199.1), [0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20], [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
ax, bx, ay, by = cal
leg_seq = max(d["seqno"] for d in p.get_drawings() if rc(d.get("color")) == (0.8, 0.8, 0.8) and d["rect"].x0 < 300)
pts = {n: [] for n in LEFT_COLORS.values()}
for d in p.get_drawings():
    col = rc(d.get("color"))
    if col in LEFT_COLORS and d.get("fill") is not None and len(d["items"]) == 8 and d["rect"].x1 < 305 and d["rect"].y1 < 200:
        if d["seqno"] > leg_seq:            # 범례 표시
            continue
        r = d["rect"]
        pts[LEFT_COLORS[col]].append((round(float(ax * (r.x0 + r.x1) / 2 + bx), 3), round(float(ay * (r.y0 + r.y1) / 2 + by), 3)))
# 축 범위 안의 점만: KL 0–20.5, 보상 0.4–1.0 (축 밖은 없음)
out["fig2_left"] = {"_calibration": info, "n_points": {k: len(v) for k, v in pts.items()}, "points_kl_reward": {k: sorted(v) for k, v in pts.items()}}

# 프런티어(KL <= k 인 점들의 최대 보상)를 KL 격자에서 비교
grid = [2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20]
front = {}
for name, v in pts.items():
    row = []
    for g in grid:
        r = [rw for kl, rw in v if kl <= g + 1e-9]
        row.append(round(max(r), 3) if r else None)
    front[name] = row
out["fig2_left_frontier_max_reward_at_kl_le"] = {"grid": grid, **front}
gap = {}
for name in front:
    if name == "DPO":
        continue
    gap[name] = [None if (a is None or b is None) else round(a - b, 3) for a, b in zip(front["DPO"], front[name])]
out["fig2_left_dpo_minus_other_frontier"] = gap
# DPO 점이 자기 프런티어보다 낮은 점(비단조) 개수와, 어느 다른 방법이 DPO 점의 KL 구간에서 DPO 최대보다 높은 점을 갖는가
dpo = sorted(pts["DPO"])
viol = {}
for name, v in pts.items():
    if name == "DPO":
        continue
    bad = []
    for kl, rw in v:
        ref = [r for k, r in dpo if k <= kl + 1e-9]
        if ref and rw > max(ref) + 1e-9:
            bad.append((kl, rw, round(max(ref), 3)))
    viol[name] = bad
out["fig2_left_points_above_dpo_frontier(kl,reward,dpo_frontier)"] = viol
out["fig2_left_dpo_min_kl"] = min(k for k, _ in dpo)
out["fig2_left_dpo_best_reward"] = max(r for _, r in dpo)
out["fig2_left_dpo_points_at_reward_ge_0.9_min_kl"] = min(k for k, r in dpo if r >= 0.9)
out["fig2_left_ppo_family_best_reward_and_kl"] = {n: max(pts[n], key=lambda t: t[1]) for n in ("PPO (our impl.)", "PPO-GT (our impl.)", "PPO-GT (TRL)")}

# ---------------- 오른쪽 그림: 꺾은선과 오차 막대 ----------------
def line_panel(page, box, xvals, yvals_top_down, colors, polyline_min_items):
    cal, info = calib(page, box, xvals, yvals_top_down)
    ax, bx, ay, by = cal
    res = {"_calibration": info, "series": {}}
    bars = []
    for d in page.get_drawings():
        col = rc(d.get("color"))
        r = d["rect"]
        if col in colors and d.get("fill") is None and len(d["items"]) == 1 and abs(r.x1 - r.x0) < 1e-6 and box[0] < r.x0 < box[1] + 1 and r.y1 - r.y0 > 0.5 and box[2] < r.y0 and r.y1 < box[3] + 1:
            bars.append((col, r.x0, r.y0, r.y1))
    for d in page.get_drawings():
        col = rc(d.get("color"))
        if col in colors and d.get("fill") is None and len(d["items"]) >= polyline_min_items and d["rect"].x0 > box[0] - 1 and d["rect"].x1 < box[1] + 1 and d["rect"].y0 > box[2] - 1:
            P = [d["items"][0][1]] + [it[2] for it in d["items"]]
            xs = [float(ax * q.x + bx) for q in P]
            ys = [float(ay * q.y + by) for q in P]
            hw = []
            for q in P:
                bb = [b for b in bars if b[0] == col and abs(b[1] - q.x) < 0.6 and b[2] - 0.5 <= q.y <= b[3] + 0.5]
                hw.append(round(float(abs(ay) * (bb[0][3] - bb[0][2]) / 2), 4) if bb else None)
            res["series"][colors[col]] = {"x": [round(x, 3) for x in xs], "y": [round(y, 4) for y in ys], "ci_half_width": hw}
    return res


# 그림 2 오른쪽: 온도 0–1, 승률 0–0.7 (눈금 y 0.7이 위)
out["fig2_right"] = line_panel(p, (331, 499, 87.8, 201.1), [0, 0.25, 0.5, 0.75, 1.0], [0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0], RIGHT_COLORS, 4)
# 그림 3(쪽 인덱스 7)
p3 = doc[7]
L3C = {(0.9, 0.67, 0.01): "DPO", (0.4, 0.65, 0.12): "Best of 128", (0.91, 0.16, 0.54): "Preferred-FT", (0.11, 0.62, 0.47): "Pythia-2.8B"}
out["fig3_left"] = line_panel(p3, (131, 302, 85, 200.7), [0.25, 0.5, 0.75, 1.0], [0.6, 0.5, 0.4, 0.3, 0.2, 0.1], L3C, 2)
R3C = {(0.9, 0.67, 0.01): "DPO (temp 1.0)", (0.73, 0.54, 0.01): "DPO (temp 0.7)"}
out["fig3_right"] = line_panel(p3, (334, 499, 88.7, 201.1), [0, 300, 600, 900, 1200, 1500, 1800, 2100, 2400, 2700, 3000, 3300], [0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30], R3C, 12)

# ---------------- 파생 수치 ----------------
fr = out["fig2_right"]["series"]
text = {"DPO_temp0_paper": 0.61, "PPO_best_paper": 0.57}
der = {"paper_text": text}
der["DPO_best"] = max(zip(fr["DPO"]["y"], fr["DPO"]["x"]))
der["PPO_best"] = max(zip(fr["PPO"]["y"], fr["PPO"]["x"]))
der["BestOf128_best"] = max(zip(fr["Best of 128"]["y"], fr["Best of 128"]["x"]))
der["temperature_drop_temp0_to_temp1"] = {k: round(v["y"][0] - v["y"][-1], 3) for k, v in fr.items()}
der["temperature_range_max_minus_min"] = {k: round(max(v["y"]) - min(v["y"]), 3) for k, v in fr.items()}
# 승률이 k/256 꼴의 정수배인지 확인해 평가 프롬프트 수 n을 찾는다(그림 2 오른쪽의 30개 점).
Y = np.array([y for v in fr.values() for y in v["y"]])
cand = sorted((float(np.abs(Y * n - np.round(Y * n)).max()), n) for n in range(50, 1200))
der["grid_search_n_max_count_error"] = cand[:4]
n = 256
der["counts_over_256"] = {k: [int(round(y * n)) for y in v["y"]] for k, v in fr.items()}
# 오차 막대 반폭이 sqrt(p(1-p)/n)의 몇 배인가(1이면 표준오차 1개 폭)
ratio = [h / np.sqrt(y * (1 - y) / n) for v in fr.values() for y, h in zip(v["y"], v["ci_half_width"])]
der["bar_over_sqrt_p1mp_over_256"] = [round(min(ratio), 3), round(max(ratio), 3)]
# 그림 3(HH)의 오차 막대에서 n을 같은 식으로 역산(표준오차 1개 폭이라고 가정): n = p(1-p)/h^2
hh = [y * (1 - y) / h**2 for v in list(out["fig3_left"]["series"].values()) + list(out["fig3_right"]["series"].values()) for y, h in zip(v["y"], v["ci_half_width"]) if h]
der["fig3_implied_n_if_one_se_bars"] = [round(float(np.median(hh))), round(min(hh)), round(max(hh))]
Yh = np.array([y for v in list(out["fig3_left"]["series"].values()) + list(out["fig3_right"]["series"].values()) for y in v["y"]])
der["fig3_grid_search_n_max_count_error_best3"] = sorted((round(float(np.abs(Yh * m_ - np.round(Yh * m_)).max()), 3), m_) for m_ in range(50, 1200))[:3]


def wilson(k, n_, z=1.96):
    p_ = k / n_
    c = (p_ + z * z / (2 * n_)) / (1 + z * z / n_)
    h = z * np.sqrt(p_ * (1 - p_) / n_ + z * z / (4 * n_ * n_)) / (1 + z * z / n_)
    return [round(float(c - h), 3), round(float(c + h), 3)]


k_dpo, k_ppo = der["counts_over_256"]["DPO"][0], der["counts_over_256"]["PPO"][0]
der["best_case_comparison_n256"] = {"DPO_temp0": [k_dpo, wilson(k_dpo, n)], "PPO_temp0": [k_ppo, wilson(k_ppo, n)], "difference_count": k_dpo - k_ppo,
                                    "z_unpaired_binomial": round((k_dpo - k_ppo) / n / float(np.sqrt(k_dpo / n * (1 - k_dpo / n) / n + k_ppo / n * (1 - k_ppo / n) / n)), 2),
                                    "max_discordant_prompts_for_paired_z_gt_1.96": round(((k_dpo - k_ppo) / 1.96) ** 2, 1),
                                    "paired_z_if_discordant": {str(d): round((k_dpo - k_ppo) / float(np.sqrt(d)), 2) for d in (20, 37, 50, 100, 150)}}
# DPO 대 PPO의 온도별 승률 차. 오차 막대가 표준오차 1개 폭이므로 독립 가정에서 두 폭을 제곱합으로 합성한다.
diff = []
for i_, t in enumerate(fr["DPO"]["x"]):
    d_ = fr["DPO"]["y"][i_] - fr["PPO"]["y"][i_]
    se = float(np.hypot(fr["DPO"]["ci_half_width"][i_], fr["PPO"]["ci_half_width"][i_]))
    diff.append({"temp": round(t, 2), "dpo_minus_ppo": round(d_, 3), "count_diff_over_256": int(round(d_ * n)), "se_indep": round(se, 4), "z_unpaired": round(d_ / se, 2)})
der["dpo_vs_ppo_by_temperature"] = diff
# 그림 3 왼쪽
fl = out["fig3_left"]["series"]
der["fig3_left_dpo_vs_bestof128_by_temperature"] = [{"temp": round(t, 2), "dpo": fl["DPO"]["y"][i], "best128": fl["Best of 128"]["y"][i], "diff": round(fl["DPO"]["y"][i] - fl["Best of 128"]["y"][i], 3)} for i, t in enumerate(fl["DPO"]["x"])]
der["fig3_left_above_half"] = {k: [round(y, 3) for y in v["y"] if y > 0.5] for k, v in fl.items()}
fr3 = out["fig3_right"]["series"]
der["fig3_right_after_step600"] = {k: {"mean": round(float(np.mean(v["y"][2:])), 3), "min": round(min(v["y"][2:]), 3), "max": round(max(v["y"][2:]), 3)} for k, v in fr3.items()}
out["derived"] = der
(HERE / "r1_digitize_fig2_fig3_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("fig2_left_frontier_max_reward_at_kl_le", "fig2_left_dpo_minus_other_frontier", "fig2_left_points_above_dpo_frontier(kl,reward,dpo_frontier)", "derived")}, ensure_ascii=False))
print({k: out[k]["_calibration"] for k in ("fig2_left", "fig2_right", "fig3_left", "fig3_right")}, out["fig2_left"]["n_points"])
