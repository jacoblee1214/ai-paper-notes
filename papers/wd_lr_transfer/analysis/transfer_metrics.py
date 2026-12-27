"""그림 1, 6, 19에서 읽은 값(fig_reads.json)으로 학습률 전이 지표를 계산하고 표 1, 2의 숫자와 대조한다.

지표
- 폭별 최적 학습률 격자 번호(2배 간격), 폭 2배당 최적 학습률 이동(옥타브) 회귀 기울기
- 전이 후회: 가장 좁은 폭의 최적 학습률을 넓은 폭에 그대로 쓸 때의 손실 증가(같은 폭의 최소 손실 대비)
- 인접 격자 하나(2배) 벗어났을 때의 손실 증가(곡률 척도)와 폭 확대로 얻는 손실 이득(후회의 크기를 환산하는 척도)
- 안정 영역: 마커가 없는 격자점은 그림 위 끝(손실 약 4.3-4.4)을 넘은 점(발산 포함)으로 본다
실행: PYTHONDONTWRITEBYTECODE=1 python -I analysis/transfer_metrics.py
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
fr = json.load(open(os.path.join(HERE, "fig_reads.json")))
OUT = {}
W = ["128", "256", "512", "1024", "2048"]
WN = [128, 256, 512, 1024, 2048]

# 논문 표 1(최소 검증 손실, 학습률): 폭 -> (독립 WD, 표준 WD, WD 없음)
T1 = {
    "128": ((4.030, 8e-3), (4.032, 8e-3), (4.037, 1.6e-2)),
    "256": ((3.607, 8e-3), (3.597, 1.6e-2), (3.634, 3.2e-2)),
    "512": ((3.263, 1.6e-2), (3.258, 3.2e-2), (3.283, 6.4e-2)),
    "1024": ((2.991, 8e-3), (2.989, 3.2e-2), (3.012, 6.4e-2)),
    "2048": ((2.801, 8e-3), (2.798, 6.4e-2), (2.815, 6.4e-2)),
}
# 표 2(훈련 손실 마지막 100스텝 평균, 학습률): 방법 -> 폭 -> (손실, 학습률)
T2 = {
    "indep_mup_10pct": {"1x": (3.947, 8e-3), "4x": (3.232, 8e-3), "16x": (2.792, 8e-3)},
    "10pct": {"1x": (3.955, 8e-3), "4x": (3.237, 4e-3), "16x": (2.785, 4e-3)},
    "50pct": {"1x": (3.955, 1.6e-2), "4x": (3.252, 4e-3), "16x": (2.808, 4e-3)},
    "decayaway": {"1x": (3.953, 8e-3), "4x": (3.239, 8e-3), "16x": (2.800, 8e-3)},
    "exp50": {"1x": (3.953, 8e-3), "4x": (3.245, 8e-3), "16x": (2.808, 8e-3)},
}


def lr_of(i):
    return 1e-3 * 2 ** i


def curve(d):
    return {int(k): v for k, v in d["loss_by_grid_index"].items()}


def analyse(curves, widths, label_map=None):
    """curves: {폭이름: {idx: loss}} 에서 최적, 이동, 후회."""
    res = {"opt_idx": {}, "opt_lr": {}, "min_loss": {}, "edge_flag": {}, "regret_from_smallest": {}, "regret_from_prev": {},
           "one_step_up": {}, "one_step_down": {}}
    keys = list(curves)
    for w in keys:
        c = curves[w]
        i = min(c, key=c.get)
        res["opt_idx"][w] = i
        res["opt_lr"][w] = lr_of(i)
        res["min_loss"][w] = c[i]
        res["edge_flag"][w] = ("max_of_stable_range" if i == max(c) else "min_of_range" if i == min(c) else "interior")
        res["one_step_up"][w] = (c[i + 1] - c[i]) if (i + 1) in c else "off_chart"
        res["one_step_down"][w] = (c[i - 1] - c[i]) if (i - 1) in c else "off_chart"
    i0 = res["opt_idx"][keys[0]]
    for j, w in enumerate(keys):
        c = curves[w]
        res["regret_from_smallest"][w] = (c[i0] - c[res["opt_idx"][w]]) if i0 in c else "off_chart(diverged)"
        if j > 0:
            ip = res["opt_idx"][keys[j - 1]]
            res["regret_from_prev"][w] = (c[ip] - c[res["opt_idx"][w]]) if ip in c else "off_chart(diverged)"
    # 이동 기울기: log2(opt lr) vs log2(width)
    x = np.log2(widths)
    y = np.array([res["opt_idx"][w] for w in keys], float)  # 격자 번호 = log2(lr/1e-3)
    res["slope_octaves_per_width_doubling"] = float(np.polyfit(x, y, 1)[0])
    res["total_shift_octaves_first_to_last"] = float(y[-1] - y[0])
    return res


# ---- 그림 1
f1 = fr["fig1"]["panels"]
m = {"independent": 1, "standard": 1, "no_wd": 1}
fig1 = {}
for pn in ("independent", "standard", "no_wd"):
    curves = {w: curve(f1[pn]["curves"][w]) for w in W}
    a = analyse(curves, WN)
    # 실제 적용 학습률(표준·독립은 base/m): 최적 base LR / (width/128)
    a["opt_actual_lr_after_mup_division"] = {w: a["opt_lr"][w] / (int(w) / 128) for w in W} if pn != "no_wd" else None
    if pn != "no_wd":
        y = np.log2([a["opt_actual_lr_after_mup_division"][w] for w in W])
        a["slope_actual_lr_octaves_per_doubling"] = float(np.polyfit(np.log2(WN), y, 1)[0])
    fig1[pn] = a
OUT["fig1"] = fig1

# 표 1 대조
cmp1 = []
col = {"independent": 0, "standard": 1, "no_wd": 2}
for pn in col:
    for w in W:
        lo, lr = T1[w][col[pn]]
        c = curve(f1[pn]["curves"][w])
        i = min(c, key=c.get)
        cmp1.append({"panel": pn, "width": w, "table1_min": lo, "table1_lr": lr, "read_min": round(c[i], 4), "read_lr": lr_of(i),
                     "abs_diff_loss": round(abs(c[i] - lo), 4), "lr_match": abs(lr_of(i) - lr) / lr < 0.02})
OUT["table1_check"] = {"rows": cmp1, "max_abs_diff_loss": max(r["abs_diff_loss"] for r in cmp1), "all_lr_match": all(r["lr_match"] for r in cmp1)}

# 같은 폭에서 표준 대 독립의 최소 손실 차이 (표 1 숫자)
OUT["table1_std_minus_indep_min_loss"] = {w: round(T1[w][1][0] - T1[w][0][0], 4) for w in W}
OUT["table1_nowd_minus_indep_min_loss"] = {w: round(T1[w][2][0] - T1[w][0][0], 4) for w in W}
# 폭 확대로 얻는 손실 (독립 WD 최소 손실): 폭이 2배일 때
mins = [T1[w][0][0] for w in W]
OUT["loss_gain_per_width_doubling_indep"] = [round(mins[i] - mins[i + 1], 3) for i in range(4)]
# 후회를 "폭 몇 배" 상당으로 환산 (마지막 두 폭 사이 기울기: 폭 2배 = 4배 연산)
OUT["regret_in_width_doubling_equiv_using_last_gain"] = {
    "gain_per_doubling_1024_to_2048": round(mins[3] - mins[4], 3),
    "regret_0.056_equiv_doublings": round(0.056 / (mins[3] - mins[4]), 2),
}

# ---- 그림 6
f6 = fr["fig6"]["panels"]
fig6 = {}


def fam(panel, tag):
    return {w: curve(f6[panel]["curves"][f"{tag}|{w}"]) for w in ("1x", "4x", "16x")}


groups = {
    "indep_mup_10pct": fam("indep_mup", "indep_mup_10pct"),
    "10pct": fam("no_mup_linear_warmup", "10pct"),
    "50pct": fam("no_mup_linear_warmup", "50pct"),
    "exp50": fam("no_mup_extra_warmup", "exp50"),
    "decayaway": fam("no_mup_extra_warmup", "decayaway"),
}
for g, curves in groups.items():
    a = analyse(curves, [128, 512, 2048])
    fig6[g] = a
OUT["fig6"] = fig6
cmp2 = []
for g in groups:
    for w in ("1x", "4x", "16x"):
        c = groups[g][w]
        i = min(c, key=c.get)
        lo, lr = T2[g][w]
        cmp2.append({"method": g, "width": w, "table2_min": lo, "table2_lr": lr, "read_min": round(c[i], 4), "read_lr": lr_of(i),
                     "abs_diff_loss": round(abs(c[i] - lo), 4), "lr_match": abs(lr_of(i) - lr) / lr < 0.02})
OUT["table2_check"] = {"rows": cmp2, "max_abs_diff_loss": max(r["abs_diff_loss"] for r in cmp2), "all_lr_match": all(r["lr_match"] for r in cmp2)}
# 16x 최소 손실 비교(표 2): 독립 µP 대 각 대체
base16 = T2["indep_mup_10pct"]["16x"][0]
OUT["table2_16x_min_minus_indep_mup"] = {g: round(T2[g]["16x"][0] - base16, 3) for g in T2}
OUT["table2_1x_min_minus_indep_mup"] = {g: round(T2[g]["1x"][0] - T2["indep_mup_10pct"]["1x"][0], 3) for g in T2}

# ---- 그림 19 (LionAR 상대 학습률): 최적 log10 상대 LR, 격자 간격, 가장자리 여부
f19 = fr["fig19"]
fig19 = {}
for pn, v in f19.items():
    opt = {w: v["curves"][w]["min_log10_rel_lr"] for w in W}
    step = float(np.median(np.diff([p[0] for p in v["curves"]["128"]["points"]])))   # 격자 간격 (decade)
    xs = np.array([opt[w] for w in W])
    slope = float(np.polyfit(np.log2(WN), xs / math.log10(2), 1)[0])  # log2 단위 옥타브/폭 2배
    lastpt = {w: v["curves"][w]["points"][-1][0] for w in W}
    fig19[pn] = {"opt_log10_rel_lr": opt, "grid_step_decade": round(step, 4), "grid_step_octaves": round(step / math.log10(2), 3),
                 "slope_octaves_per_width_doubling": round(slope, 3),
                 "total_shift_octaves": round((xs[-1] - xs[0]) / math.log10(2), 3),
                 "mu_p_predicted_total_shift_octaves": -2.0, "mu_p_predicted_slope": -0.5,
                 "n_points": {w: len(v["curves"][w]["points"]) for w in W},
                 "min_loss": {w: v["curves"][w]["min_loss"] for w in W},
                 "highest_lr_marker_log10": lastpt}
OUT["fig19"] = fig19
# ---- 그림 6: 안정 상한 = 마커가 있는 가장 높은 격자 번호(그 다음 점은 그림 위 끝 밖). 그림 6의 폭 1x는 m = 1
OUT["fig6_stability_edge"] = {g: {w: {"max_marker_idx": max(c), "max_marker_lr": lr_of(max(c)), "loss_there": c[max(c)], "opt_idx": min(c, key=c.get)}
                                  for w, c in curves.items()} for g, curves in groups.items()}

# ---- 잡음 대리 지표: 곡선마다 최적 주변 5점(최적 +-2칸)에 log2 LR의 2차식을 맞추고 잔차 표준편차(자유도 보정)
def local_resid(c):
    i = min(c, key=c.get)
    idx = [j for j in range(i - 2, i + 3) if j in c]
    if len(idx) < 5:
        return None
    x = np.array(idx, float)
    y = np.array([c[j] for j in idx])
    co = np.polyfit(x, y, 2)
    r = y - np.polyval(co, x)
    return float(math.sqrt((r ** 2).sum() / (len(idx) - 3)))


rs = []
for pn in ("independent", "standard", "no_wd"):
    for w in W:
        v = local_resid(curve(f1[pn]["curves"][w]))
        if v is not None:
            rs.append(v)
for g, curves in groups.items():
    for w, c in curves.items():
        v = local_resid(c)
        if v is not None:
            rs.append(v)
OUT["noise_proxy_quadratic_residual_sd"] = {"n_curves": len(rs), "median": float(np.median(rs)), "mean": float(np.mean(rs)),
                                            "max": float(np.max(rs)), "values": [round(v, 4) for v in rs]}

# ---- 같은 설정의 반복 실행: 폭 1x에서는 m = 1이라 독립 µP 스케일링, exp50, decayaway의 추가 배율이 모두 항등이다.
# 따라서 그림 6의 네 곡선(독립 µP, 10 %, exp50, decayaway의 1x)은 같은 설정을 따로 돌린 결과다. 격자 점마다 네 값의 표준편차가 시드 잡음의 하한 근처 추정이다.
reps = {"indep_mup_10pct": groups["indep_mup_10pct"]["1x"], "10pct": groups["10pct"]["1x"], "exp50": groups["exp50"]["1x"], "decayaway": groups["decayaway"]["1x"]}
rows = {}
for i in range(8):
    vals = [reps[k][i] for k in reps if i in reps[k]]
    rows[str(i)] = {"values": [round(v, 4) for v in vals], "sd": float(np.std(vals, ddof=1)), "range": float(max(vals) - min(vals))}
sd_stable = [rows[str(i)]["sd"] for i in range(7)]
OUT["replicate_1x_identical_config"] = {"per_lr": rows, "median_sd_lr_idx0_6": float(np.median(sd_stable)), "mean_sd_lr_idx0_6": float(np.mean(sd_stable)),
                                        "min_loss_values_table2": [3.947, 3.955, 3.953, 3.953],
                                        "min_loss_range_table2": 0.008, "min_loss_sd_table2": float(np.std([3.947, 3.955, 3.953, 3.953], ddof=1))}

# ---- 그림 4: 정렬 비 (fan_in 2048 / fan_in 128), mu P 가정은 sqrt(2048/128) = 4
f4 = fr["fig4"]
al = {}
for pn in ("weight_alignment", "update_alignment", "alignment_ratio"):
    a = np.array(f4[pn]["fan_in_128"]); b = np.array(f4[pn]["fan_in_2048"])
    rows = {}
    for t in (100, 300, 1000, 2000, 5000, 10000, 19000):
        ya = float(np.interp(t, a[:, 0], a[:, 1])); yb = float(np.interp(t, b[:, 0], b[:, 1]))
        rows[str(t)] = {"fan_in_128": 2 ** ya, "fan_in_2048": 2 ** yb, "ratio_2048_over_128": 2 ** (yb - ya)}
    al[pn] = rows
OUT["fig4_alignment"] = al
OUT["fig4_alignment_ratio_first_step_with_width_gap_below_2x"] = None
a = np.array(f4["alignment_ratio"]["fan_in_128"]); b = np.array(f4["alignment_ratio"]["fan_in_2048"])
tt = np.arange(30, 20000, 10)
gap = 2 ** (np.interp(tt, b[:, 0], b[:, 1]) - np.interp(tt, a[:, 0], a[:, 1]))
OUT["fig4_alignment_ratio_first_step_with_width_gap_below_2x"] = int(tt[np.argmax(gap < 2.0)])
OUT["fig4_alignment_ratio_late_gap_mean_steps_2000_to_19000"] = float(np.mean(gap[(tt >= 2000) & (tt <= 19000)]))
OUT["fig4_alignment_ratio_late_value_mean_both_widths"] = float(np.mean([2 ** np.interp(tt[(tt >= 2000) & (tt <= 19000)], a[:, 0], a[:, 1]).mean(), 2 ** np.interp(tt[(tt >= 2000) & (tt <= 19000)], b[:, 0], b[:, 1]).mean()]))
json.dump(OUT, open(os.path.join(HERE, "transfer_metrics_results.json"), "w"), indent=1, ensure_ascii=False)
print("saved transfer_metrics_results.json")
