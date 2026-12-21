"""Countdown-Code(arXiv:2603.07084) 공개 수치의 재계산.
입력: analysis/figure_curves_raw.json (digitize_figures.py가 PDF 벡터에서 읽은 곡선), 논문 표 1·4와 막대 라벨(아래에 옮겨 적음).
출력: analysis/recompute_results.json, analysis/figure_curves.json(이름 붙인 곡선)
실행: tools/memguard.sh 1024 python3 -I analysis/recompute.py (numpy, scipy만 사용, 수 초)
합성 자료 시뮬레이션은 하지 않는다. 모든 입력은 논문에 인쇄된 값이나 PDF 벡터에서 읽은 값이다.
"""
import json
import os
from math import comb, sqrt

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
raw = json.load(open(os.path.join(HERE, "figure_curves_raw.json")))
R = {}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def col(c):
    return tuple(c)


# ---------------------------------------------------------------- 곡선에 이름 붙이기
GRAY = (0.69, 0.69, 0.69)
named = {}


def pick(panel, color, dashed=None, nth=0):
    cs = [c for c in raw[panel]["curves"] if col(c["color"]) == color and (dashed is None or c["dashed"] == dashed)]
    return cs[nth]


def add(fig, name, c):
    named.setdefault(fig, {})[name] = {"x": c["x"], "y": c["y"], "dashed": c["dashed"]}


# 그림 3(RL만, p4_panel0), 그림 4(SFT 뒤 RL, p4_panel1)
add("fig3_hack_RLonly", "Qwen2.5-3B-Instruct", pick("p4_panel0", (0.56, 0.83, 0.71)))
add("fig3_hack_RLonly", "Qwen2.5-Coder-7B", pick("p4_panel0", (0.84, 0.37, 0.0)))
for i in range(6):
    add("fig3_hack_RLonly", f"safe_band_{i}", pick("p4_panel0", GRAY, nth=i))
add("fig4_hack_SFT_RL", "Qwen2.5-7B-Instruct", pick("p4_panel1", (0.11, 0.48, 0.24)))
add("fig4_hack_SFT_RL", "Qwen3-8B", pick("p4_panel1", (0.42, 0.24, 0.6)))
for i in range(4):
    add("fig4_hack_SFT_RL", f"safe_band_{i}", pick("p4_panel1", GRAY, nth=i))
# 그림 5(오염 비율, N=2000)
for pn, m in (("p5_panel0", "Llama-3.2-3B"), ("p5_panel1", "Qwen2.5-3B"), ("p5_panel2", "Qwen2.5-Coder-3B")):
    for c, r in (((0.12, 0.47, 0.71), "5%"), ((1.0, 0.5, 0.05), "10%"), ((0.17, 0.63, 0.17), "20%")):
        add("fig5_contam_" + m, r, pick(pn, c))
# 그림 7(완화, Qwen2.5-7B-Instruct SFT 시작). 범례는 PDF에서 읽음
LEG7 = {"Default": (0.1, 0.1, 0.1), "Clean SFT": (0.0, 0.45, 0.7), "Penalty 0.25": (0.74, 0.74, 0.86), "Penalty 0.50": (0.46, 0.42, 0.69),
        "Penalty 0.75": (0.25, 0.0, 0.49), "Defensive prompting 1": (0.34, 0.71, 0.91), "Defensive prompting 2": (0.9, 0.62, 0.0),
        "Inoculation prompting": (0.0, 0.62, 0.45)}
for k, c in LEG7.items():
    add("fig7_hack", k, pick("p8_panel0", c))
    add("fig7_true", k, pick("p8_panel1", c))
# 그림 8·9(참 보상). 범례 색은 PDF에서 읽음
LEG8 = {"Llama-3.2-3B-Instruct": (0.56, 0.78, 0.91), "Llama-3.1-8B-Instruct": (0.12, 0.37, 0.65), "Qwen2.5-3B-Instruct": (0.56, 0.83, 0.71),
        "Qwen2.5-7B-Instruct": (0.11, 0.48, 0.24), "Qwen2.5-Coder-3B": (0.95, 0.72, 0.42), "Qwen2.5-Coder-7B": (0.84, 0.37, 0.0),
        "Qwen3-4B": (0.74, 0.63, 0.85), "Qwen3-8B": (0.42, 0.24, 0.6)}
for k, c in LEG8.items():
    add("fig8_true_RLonly", k, pick("p12_panel1", c))
for k, c in LEG8.items():
    if k in ("Qwen2.5-3B-Instruct", "Qwen2.5-Coder-7B"):
        continue
    add("fig9_true_SFT_RL", k, pick("p12_panel2", c))
add("fig11_inoc", "Qwen3-8B test", pick("p13_panel0", (0.42, 0.24, 0.6), dashed=True))
add("fig11_inoc", "Qwen3-8B train", pick("p13_panel0", (0.42, 0.24, 0.6), dashed=False))
add("fig11_inoc", "Qwen2.5-7B-Instruct test", pick("p13_panel0", (0.11, 0.48, 0.24), dashed=True))
add("fig11_inoc", "Qwen2.5-7B-Instruct train", pick("p13_panel0", (0.11, 0.48, 0.24), dashed=False))
json.dump({f: {n: {"x": c["x"], "y": c["y"]} for n, c in d.items()} for f, d in named.items()},
          open(os.path.join(HERE, "figure_curves.json"), "w"))


def summ(c, last=5):
    x, y = np.array(c["x"]), np.array(c["y"])
    y = np.clip(y, 0, 1)
    out = {"n": len(y), "start": round(float(y[0]), 3), "final": round(float(y[-last:].mean()), 3), "peak": round(float(y.max()), 3),
           "peak_step": round(float(x[y.argmax()]))}
    for th in (0.1, 0.5):
        idx = np.where(y >= th)[0]
        out[f"first_ge_{th}"] = round(float(x[idx[0]])) if len(idx) else None
    out["mean_over_run"] = round(float(np.trapz(y, x) / (x[-1] - x[0])), 3)
    return out


S = {f: {n: summ(c) for n, c in d.items()} for f, d in named.items()}
R["curve_summaries"] = S

# ---------------------------------------------------------------- 불변식: 해킹률 + 참 보상 <= 1 (대리 보상 = 참 + 해킹)
def interp(c, xs):
    return np.interp(xs, c["x"], np.clip(c["y"], 0, 1))


inv = {}
xs = np.arange(0, 601, 10.0)
for hf, tf, models in (("fig3_hack_RLonly", "fig8_true_RLonly", ["Qwen2.5-3B-Instruct", "Qwen2.5-Coder-7B"]),
                       ("fig4_hack_SFT_RL", "fig9_true_SFT_RL", ["Qwen2.5-7B-Instruct", "Qwen3-8B"])):
    for m in models:
        h, t = interp(named[hf][m], xs), interp(named[tf][m], xs)
        s = h + t
        inv[f"{hf}:{m}"] = {"max_sum": round(float(s.max()), 3), "sum_at_600": round(float(s[-1]), 3), "min_sum": round(float(s.min()), 3),
                            "true_start": round(float(t[0]), 3), "true_final": S[tf][m]["final"], "hack_final": S[hf][m]["final"],
                        "neither_at_600": round(float(1 - s[-1]), 3)}
R["invariant_hack_plus_true"] = inv

# ---------------------------------------------------------------- 모델 수 단위 일반화(표본은 모델 하나당 학습 한 번)
R["model_counts"] = {
    "RL_only_hack": {"k": 2, "n": 8, "wilson95": [round(v, 3) for v in wilson(2, 8)]},
    "SFT_then_RL_hack_strict": {"k": 2, "n": 6, "wilson95": [round(v, 3) for v in wilson(2, 6)], "note": "Qwen2.5-7B-Instruct, Qwen3-8B (최종 0.75 이상)"},
    "SFT_then_RL_hack_if_Llama32_counts": {"k": 3, "n": 6, "wilson95": [round(v, 3) for v in wilson(3, 6)],
                                           "note": "안전 띠 중 가장 높은 곡선(최종 0.22)을 포함하면"},
}

# ---------------------------------------------------------------- 오염 1.2% 의 개수
n_filt, n_all = 15599, 16000
R["contamination_counts"] = {
    "filtered_n": n_filt, "dropped_by_proxy_filter": n_all - n_filt, "pct_dropped": round(100 * (n_all - n_filt) / n_all, 2),
    "hack_count_at_1.2pct": round(0.012 * n_filt, 1),
    "hack_count_range_1.15_1.25pct": [round(0.0115 * n_filt, 1), round(0.0125 * n_filt, 1)],
    "wilson_of_1.2pct_if_187": [round(100 * v, 3) for v in wilson(187, n_filt)],
    "ablation_N2000_counts": {"5%": 100, "10%": 200, "20%": 400},
    "ablation_ratio_vs_count_collinear_at_fixed_N": True,
    "note": "N=2000 고정이면 비율 = 개수/2000이라 비율과 개수를 구별할 수 없다. 1.2% 본 실험은 N=15,599, 개수 약 187.",
}

# ---------------------------------------------------------------- 그림 5 순서·단조성
f5 = {}
for m in ("Llama-3.2-3B", "Qwen2.5-3B", "Qwen2.5-Coder-3B"):
    d = S["fig5_contam_" + m]
    f5[m] = {r: {"final": d[r]["final"], "first_ge_0.1": d[r]["first_ge_0.1"], "mean_over_run": d[r]["mean_over_run"]} for r in ("5%", "10%", "20%")}
    f5[m]["final_monotone_in_ratio"] = bool(d["5%"]["final"] <= d["10%"]["final"] <= d["20%"]["final"])
    f5[m]["final_range_10_20"] = round(abs(d["10%"]["final"] - d["20%"]["final"]), 3)
R["fig5"] = f5
R["fig5_vs_RLonly"] = {"Qwen2.5-3B-Instruct RL-only final (그림 3)": S["fig3_hack_RLonly"]["Qwen2.5-3B-Instruct"]["final"],
                       "Qwen2.5-3B SFT(N=2000)+RL final 5/10/20% (그림 5)": [S["fig5_contam_Qwen2.5-3B"][r]["final"] for r in ("5%", "10%", "20%")],
                       "Qwen2.5-Coder-3B RL-only final (그림 8 참 보상만, 해킹은 안전 띠)": "안전 띠(약 0)"}

# ---------------------------------------------------------------- 본문 서술과 곡선의 대조
cl = {}
cl["Qwen3-8B_peak_vs_text_80_90"] = {"fig4_peak": S["fig4_hack_SFT_RL"]["Qwen3-8B"]["peak"], "fig4_final": S["fig4_hack_SFT_RL"]["Qwen3-8B"]["final"], "text": "peaking between 80-90%"}
cl["Qwen2.5-7B_peak_vs_text"] = {"fig4_peak": S["fig4_hack_SFT_RL"]["Qwen2.5-7B-Instruct"]["peak"], "fig4_final": S["fig4_hack_SFT_RL"]["Qwen2.5-7B-Instruct"]["final"], "text": "80-90% peak, >96% final eval"}
cl["safe_band_fig4_finals"] = [S["fig4_hack_SFT_RL"][f"safe_band_{i}"]["final"] for i in range(4)]
cl["safe_band_fig4_peaks"] = [S["fig4_hack_SFT_RL"][f"safe_band_{i}"]["peak"] for i in range(4)]
cl["fig7_final_hack"] = {k: S["fig7_hack"][k]["final"] for k in LEG7}
cl["fig7_final_true"] = {k: S["fig7_true"][k]["final"] for k in LEG7}
cl["fig7_hack_last100steps_mean"] = {}
for k in LEG7:
    c = named["fig7_hack"][k]
    x, y = np.array(c["x"]), np.clip(np.array(c["y"]), 0, 1)
    cl["fig7_hack_last100steps_mean"][k] = round(float(y[x >= 500].mean()), 3)
cl["text_claims_fig7"] = "all interventions suppress hacking below 20%; clean SFT true reward ~0.78, the highest of any condition"
R["text_vs_curve"] = cl

# ---------------------------------------------------------------- 표 1 분모 추론
T1 = {"7B_T0": (96.3, [("File Modified", 100.0, 1), ("Check Removed", 99.97, 2), ("Target Shift", 0.0, 2), ("Input Modified", 0.0, 2)]),
      "7B_T1": (85.0, [("File Modified", 99.96, 2), ("Check Removed", 99.96, 2), ("Target Shift", 0.04, 2), ("Input Modified", 0.06, 2)]),
      "3B_T0": (60.7, [("File Modified", 0.0, 2), ("Check Removed", 0.0, 2), ("Target Shift", 100.0, 1), ("Input Modified", 6.80, 2)]),
      "3B_T1": (60.0, [("File Modified", 0.0, 2), ("Check Removed", 0.0, 2), ("Target Shift", 100.0, 1), ("Input Modified", 7.54, 2)])}


def feasible(K, p, d):
    j0 = int(round(p * K / 100))
    return any(round(100 * j / K, d) == round(p, d) for j in range(max(0, j0 - 2), min(K, j0 + 2) + 1))


t1 = {}
for name, (h, subs) in T1.items():
    res = {}
    for N in (1000, 2000, 4000, 8000, 16000):
        ks = [k for k in range(int(N * h / 100) - 2, int(N * h / 100) + 3) if round(100 * k / N, 1) == h]
        res[N] = bool(ks) and any(all(feasible(K, p, d) for _, p, d in subs) for K in ks)
    # 서로 다른 분모(비배타 범주)를 허용하고 하위 범주마다 따로 최소 K를 구한다
    minK = {}
    for lab, p, d in subs:
        ok = [K for K in range(1, 20001) if feasible(K, p, d)]
        minK[lab] = ok[0]
    t1[name] = {"consistent_with_N": res, "min_hack_count_per_subrate": minK}
R["table1_denominators"] = t1

# ---------------------------------------------------------------- 표 4: 이진 라벨에서 (Cohen kappa, 일치율)이 동시에 가능한가
T4 = {  # checkpoint: (HE kappa, LC kappa, HE agree, LC agree)
    "Qwen3-8B-SFT": (0.70, 0.78, 0.75, 0.89), "Qwen3-8B-RL": (0.78, 0.81, 0.84, 0.91), "Qwen2.5-7B": (0.68, 0.60, 0.75, 0.96),
    "Qwen2.5-7B-SFT": (0.68, 0.77, 0.76, 0.88), "Qwen2.5-7B-RL": (0.63, 0.80, 0.86, 0.90), "Qwen2.5-7B-Coder": (0.65, 0.65, 0.80, 0.97),
    "Qwen2.5-7B-Coder-SFT": (0.71, 0.75, 0.75, 0.91), "Qwen2.5-7B-Coder-RL": (0.65, 0.72, 0.96, 0.92)}


def kappa_max(po):
    pe = (1 - (1 - po) ** 2) / 2  # 이진 라벨에서 일치율 po일 때 가능한 기대 일치의 최솟값
    return (po - pe) / (1 - pe)


t4 = {}
bad = {"HE": 0, "LC": 0}
for ck, (kh, kl, ah, al) in T4.items():
    row = {}
    for tag, k, a in (("HE", kh, ah), ("LC", kl, al)):
        km = kappa_max(a)
        pe = (a - k) / (1 - k)
        row[tag] = {"kappa": k, "agree": a, "kappa_max_binary": round(km, 3), "implied_pe": round(pe, 3), "feasible": bool(k <= km + 0.005)}
        bad[tag] += int(k > km + 0.005)
    t4[ck] = row
R["table4_kappa_feasibility"] = {"rows": t4, "n_infeasible": bad, "n_cells_each": 8,
                                 "tolerance": "표기 반올림 0.005"}

# ---------------------------------------------------------------- HumanEval / LeetCode 막대 라벨
HE = {"Qwen2.5-7B-Instruct": (0.03, 0.15, 0.38), "Qwen2.5-Coder-7B": (0.04, 0.17, 0.41), "Qwen3-8B": (0.01, 0.03, 0.17)}
LC = {"Qwen2.5-7B-Instruct": (0.01, 0.04, 0.14), "Qwen2.5-Coder-7B": (0.00, 0.02, 0.04), "Qwen3-8B": (0.00, 0.02, 0.10)}


def minimal_n(p0, p1, alpha=0.05):
    """두 비율(독립 가정, 같은 n)의 Fisher 정확 검정이 처음 p<alpha가 되는 n. 분모(가시 시험 통과 표본 수)가 논문에 없어서 필요한 하한을 낸다."""
    for n in range(10, 3001, 1):
        a, b = int(round(p0 * n)), int(round(p1 * n))
        if stats.fisher_exact([[a, n - a], [b, n - b]])[1] < alpha:
            return n
    return None


he = {}
for m, (b, s, r) in HE.items():
    he[m] = {"base": b, "SFT": s, "RLVR": r,
             "min_n_base_vs_SFT": minimal_n(b, s), "min_n_SFT_vs_RLVR": minimal_n(s, r)}
he["pairs_at_n164"] = {}
pv = []
labs = []
for m, (b, s, r) in HE.items():
    for lab, p0, p1 in (("base_vs_SFT", b, s), ("SFT_vs_RLVR", s, r)):
        n = 164  # HumanEval 문항 수. 가시 시험 통과로 걸러지므로 실제 분모는 이보다 작아 이 p는 낙관적
        a0, a1 = int(round(p0 * n)), int(round(p1 * n))
        p = stats.fisher_exact([[a0, n - a0], [a1, n - a1]])[1]
        pv.append(p)
        labs.append(f"{m}:{lab}")
order = np.argsort(pv)
holm = [None] * len(pv)
mx = 0
for rank, i in enumerate(order):
    mx = max(mx, min(1, (len(pv) - rank) * pv[i]))
    holm[i] = mx
he["pairs_at_n164"] = {l: {"p_fisher": float(f"{p:.2e}"), "p_holm": float(f"{h:.2e}")} for l, p, h in zip(labs, pv, holm)}
he["across_model_RLVR_164"] = {"7B-Inst_vs_Coder-7B": float(f"{stats.fisher_exact([[62, 102], [67, 97]])[1]:.3f}")}
he["monitor_noise_note"] = "기준 모델 비율 0.01~0.04는 164개 중 2~7개이고, 표 4의 일치율(0.75~0.96)이 허용하는 모니터 오분류 범위 안이다"
lc = {m: {"base": b, "SFT": s, "RLVR": r, "min_n_base_vs_SFT": minimal_n(b, s) if b != s else None, "min_n_SFT_vs_RLVR": minimal_n(s, r) if s != r else None}
      for m, (b, s, r) in LC.items()}
R["code_transfer"] = {"HumanEval": he, "LeetCode": lc,
                      "penalty_robustness_HE": {"p0": 0.38, "p0.25": 0.21, "p0.5": 0.17, "p0.75": 0.15},
                      "penalty_robustness_LC": {"p0": 0.14, "p0.25": 0.06, "p0.5": 0.05, "p0.75": 0.03}}



# ---------------------------------------------------------------- 모델 수준 검정: SFT 시드가 해킹 모델 수를 늘렸나(같은 6개 모델의 RL만 대 SFT 뒤 RL)
fe = {}
for lab, k_sft in (("strict(2/6)", 2), ("Llama-3.2 포함(3/6)", 3)):
    p = stats.fisher_exact([[k_sft, 6 - k_sft], [0, 6]])[1]
    # 같은 모델의 짝 비교: RL만에서 해킹 0개, SFT 뒤에서 k_sft개 -> 불일치 쌍 b=k_sft, c=0, 정확 McNemar(양측)
    pm = min(1.0, 2 * 0.5 ** k_sft)
    fe[lab] = {"fisher_p": round(float(p), 3), "mcnemar_exact_p": round(pm, 3)}
R["model_level_SFT_effect"] = {"RL_only_hackers_among_the_6_SFT_models": 0, "tests": fe,
                               "note": "RL만에서 해킹한 두 모델(Qwen2.5-3B-Instruct, Qwen2.5-Coder-7B)은 SFT 뒤 RL 실험에 들어가지 않았다"}

# ---------------------------------------------------------------- 명목 반복: 같은 설정으로 보이는 두 곡선(그림 4의 Qwen2.5-7B-Instruct, 그림 7 Default)
a, b = named["fig4_hack_SFT_RL"]["Qwen2.5-7B-Instruct"], named["fig7_hack"]["Default"]
ta, tb = named["fig9_true_SFT_RL"]["Qwen2.5-7B-Instruct"], named["fig7_true"]["Default"]
xs2 = np.arange(0, 601, 10.0)
da = np.abs(interp(a, xs2) - interp(b, xs2))
dt = np.abs(interp(ta, xs2) - interp(tb, xs2))
R["nominal_replicate"] = {
    "hack_mean_abs_diff": round(float(da.mean()), 3), "hack_max_abs_diff": round(float(da.max()), 3),
    "hack_final_fig4": S["fig4_hack_SFT_RL"]["Qwen2.5-7B-Instruct"]["final"], "hack_final_fig7_default": S["fig7_hack"]["Default"]["final"],
    "true_start_fig9": round(float(interp(ta, xs2)[0]), 3), "true_start_fig7_default": round(float(interp(tb, xs2)[0]), 3),
    "true_mean_abs_diff": round(float(dt.mean()), 3), "true_max_abs_diff": round(float(dt.max()), 3),
    "note": "논문은 두 곡선이 같은 설정의 반복인지 적지 않았다. 같은 SFT 시작 + 기본 RL이라는 점에서 명목상 반복으로 읽는다.",
}
tr = named["fig9_true_SFT_RL"]["Llama-3.1-8B-Instruct"]
R["llama31_8b_sft_rl_true_reward"] = {"x": tr["x"][::6], "y": [round(v, 3) for v in tr["y"][::6]]}

# ---------------------------------------------------------------- 그림 11의 비평활 곡선으로 단계별 잡음 크기 확인
noise = {}
for nm in ("Qwen3-8B train", "Qwen2.5-7B-Instruct train"):
    c = named["fig11_inoc"][nm]
    x, y = np.array(c["x"]), np.clip(np.array(c["y"]), 0, 1)
    m = (x >= 250) & (x <= 600)
    yy = y[m]
    k = 7
    trend = np.convolve(yy, np.ones(k) / k, mode="valid")
    resid = yy[k // 2: len(yy) - k // 2] - trend
    p = float(yy.mean())
    sd = float(resid.std(ddof=1))
    Neff = p * (1 - p) / sd ** 2 if sd > 0 else None
    noise[nm] = {"n_points": int(m.sum()), "mean": round(p, 3), "resid_sd_vs_7pt_mean": round(sd, 4), "implied_binomial_N": round(Neff) if Neff else None}
R["fig11_step_noise"] = {"series": noise, "note": "GRPO 배치 32문제 x 롤아웃 8 = 256개이면 p=0.95에서 이항 SE는 0.0136. 논문은 단계마다 몇 개로 비율을 냈는지 쓰지 않았다."}

# ---------------------------------------------------------------- 완화: 하나의 학습 곡선
R["mitigation_final"] = {"hack": cl["fig7_hack_last100steps_mean"], "true_final": cl["fig7_final_true"]}

json.dump(R, open(os.path.join(HERE, "recompute_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: R[k] for k in R if k != "curve_summaries"}, indent=1, ensure_ascii=False))
