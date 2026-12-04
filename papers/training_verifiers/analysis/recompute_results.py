"""03_analysis.md의 표·그림 재계산. digitize_results.json(그림 점)과 gsm8k_stats_results.json(문항별 결과)을 읽는다.
사용: python3 -I analysis/digitize_figures.py && python3 -I analysis/gsm8k_stats.py && python3 -I analysis/recompute_results.py
-> analysis/recompute_results.json"""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import minimal_impl as mi  # noqa: E402

DIG = json.load(open(os.path.join(HERE, "digitize_results.json")))
N_TEST = 1319  # 공식 저장소 test.jsonl 문항 수(논문 본문은 "1K")
RES = {}


def by_x(marks, nd=0):
    g = defaultdict(list)
    for x, y in marks:
        g[round(x, nd)].append(y)
    return dict(sorted(g.items()))


def z_unpaired(p1, p2, n=N_TEST):
    p1, p2 = p1 / 100, p2 / 100
    return (p2 - p1) / math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)


def col(panel, c, kind="marks"):
    return DIG[panel][kind][c]


BLUE, ORANGE, GREEN, RED = "(0.12, 0.47, 0.71)", "(1.0, 0.5, 0.05)", "(0.17, 0.63, 0.17)", "(0.84, 0.15, 0.16)"

# ---- 그림 2: 미세조정 (모델 크기 x 학습 집합 크기) ----
SIZES = [500, 1000, 2000, 4000, 7470]
f2 = DIG["p5_panel0"]  # x: 학습 집합 크기, 계열: 모델 크기 3B, 6B, 12B, 175B (눈금 색 순서)
cols2 = list(f2["lines"].keys())
ft_by_model = {}
for name, c in zip(["3B", "6B", "12B", "175B"], cols2):
    ft_by_model[name] = {int(x): float(np.mean(v)) for x, v in by_x(f2["marks"][c]).items()}
RES["fig2_mean_by_model_and_train_size"] = ft_by_model
full = {m: ft_by_model[m][7470] for m in ft_by_model}
sizeB = {"3B": 3, "6B": 6, "12B": 12, "175B": 175}
xs = np.log10([sizeB[m] for m in full]); ys = np.array(list(full.values()))
slope_all, ic_all = np.polyfit(xs, ys, 1)
slope_hi, ic_hi = np.polyfit(xs[2:], ys[2:], 1)  # 12B, 175B 두 점
RES["fig2_full_data_acc"] = full
RES["fig2_loglinear_fit"] = {"all4": {"slope_pp_per_decade": slope_all, "intercept": ic_all},
                             "12B_175B": {"slope_pp_per_decade": slope_hi, "intercept": ic_hi}}
for tag, (s_, i_) in {"all4": (slope_all, ic_all), "12B_175B": (slope_hi, ic_hi)}.items():
    RES["fig2_loglinear_fit"][tag]["params_for_80pct_log10"] = float((80 - i_) / s_ + math.log10(1e9))  # 10^k 개 (단위: 개)
    RES["fig2_loglinear_fit"][tag]["params_for_80pct_B"] = float(10 ** ((80 - i_) / s_))

# ---- 그림 5: 미세조정 대 검증 (6B, 175B) ----
f5 = {"6B": DIG["p8_panel0"], "175B": DIG["p8_panel2"]}
fig5 = {}
for name, pan in f5.items():
    ft, ver = by_x(pan["marks"][BLUE]), by_x(pan["marks"][ORANGE])
    rows = {}
    for x in ft:
        a, b = ft[x], ver[x]
        rows[int(x)] = {"ft_mean": float(np.mean(a)), "ft_sd": float(np.std(a, ddof=1)), "ver_mean": float(np.mean(b)), "ver_sd": float(np.std(b, ddof=1)) if len(set(np.round(b, 2))) > 1 else None,
                        "diff_pp": float(np.mean(b) - np.mean(a)), "z_unpaired_n1319": z_unpaired(float(np.mean(a)), float(np.mean(b)))}
    fig5[name] = rows
RES["fig5"] = fig5
# 검증이 미세조정을 넘는 학습 집합 크기(로그 보간, 평균 곡선)
cross = {}
for name, rows in fig5.items():
    xs_ = sorted(rows)
    d = [rows[x]["diff_pp"] for x in xs_]
    cx = None
    for i in range(len(xs_) - 1):
        if d[i] < 0 <= d[i + 1]:
            t = -d[i] / (d[i + 1] - d[i])
            cx = float(math.exp(math.log(xs_[i]) + t * (math.log(xs_[i + 1]) - math.log(xs_[i]))))
    cross[name] = {"first_positive_size": next((x for x in xs_ if rows[x]["diff_pp"] > 0), None), "crossover_interp": cx, "diffs": dict(zip(xs_, d))}
RES["fig5_crossover"] = cross

# ---- "검증 = 모델 크기 약 30배" ----
v6, f6, f175, v175 = fig5["6B"][7470]["ver_mean"], fig5["6B"][7470]["ft_mean"], fig5["175B"][7470]["ft_mean"], fig5["175B"][7470]["ver_mean"]
claim = {"6B_verification": v6, "175B_finetuning": f175, "6B_finetuning": f6, "175B_verification": v175, "size_ratio_175_over_6": 175 / 6}
claim["6B_ver_minus_175B_ft_pp"] = v6 - f175
for tag, (s_, i_) in {"all4": (slope_all, ic_all), "12B_175B": (slope_hi, ic_hi)}.items():
    equiv = lambda acc: float(10 ** ((acc - i_) / s_))
    claim[f"equivalent_finetuned_size_B_of_6B_verification_{tag}"] = equiv(v6)
    claim[f"equivalent_finetuned_size_B_of_175B_verification_{tag}"] = equiv(v175)
    claim[f"multiplier_6B_ver_vs_6B_ft_{tag}"] = equiv(v6) / 6
    claim[f"multiplier_175B_ver_vs_175B_ft_{tag}"] = equiv(v175) / 175
claim["z_unpaired_6Bver_vs_175Bft"] = z_unpaired(f175, v6)
RES["claim_30x"] = claim

# ---- 그림 6 ----
ep = lambda panel, c: sorted((round(x, 2), y) for x, y in DIG[panel]["marks"][c] if 0 <= x <= 1.0 and y > 15)  # 범례 기호(y 이상치) 제거를 위해 y>15
def curve(panel, c):
    pts = {}
    for x, y in DIG[panel]["marks"][c]:
        pts[round(x, 2)] = y
    return pts
def clean(panel, c, xmax=1.0):
    pts = curve(panel, c)
    # 범례 점은 x가 0.05의 배수가 아닌 곳이거나 y가 주변과 크게 다르다: 0.05 배수만 남긴다
    return {x: y for x, y in pts.items() if abs(x / 0.05 - round(x / 0.05)) < 1e-6 and x <= xmax + 1e-9}
a_tok, a_sol = clean("p9_panel0", BLUE), clean("p9_panel0", ORANGE)
b_joint, b_only = clean("p9_panel2", BLUE), clean("p9_panel2", ORANGE)
RES["fig6a"] = {"token_final": a_tok[1.0], "solution_final": a_sol[1.0], "token_max": max(a_tok.values()), "solution_max": max(a_sol.values()),
                "solution_argmax_epoch": max(a_sol, key=a_sol.get), "token_at_0.5": a_tok[0.5], "solution_at_0.5": a_sol[0.5],
                "final_diff_pp": a_tok[1.0] - a_sol[1.0], "z_unpaired": z_unpaired(a_sol[1.0], a_tok[1.0]),
                "solution_drop_from_peak_pp": max(a_sol.values()) - a_sol[1.0]}
RES["fig6b"] = {"joint_final": b_joint[1.0], "only_final": b_only[1.0], "diff_pp": b_joint[1.0] - b_only[1.0], "z_unpaired": z_unpaired(b_only[1.0], b_joint[1.0]),
                "joint_ahead_at_epochs_ge_0.25": all(b_joint[x] >= b_only[x] for x in b_joint if x >= 0.25)}
f6c = DIG["p9_panel3"]["marks"]
def at(c, x=7470):
    return [y for xx, y in f6c[c] if abs(xx - x) < 5][0]
g6v6, g6v175, g175v6, g175v175 = at(BLUE), at(ORANGE), at(GREEN), at(RED)
RES["fig6c_full_data"] = {"6Bgen_6Bver": g6v6, "6Bgen_175Bver": g6v175, "175Bgen_6Bver": g175v6, "175Bgen_175Bver": g175v175,
                          "gen_effect_with_6Bver": g175v6 - g6v6, "ver_effect_with_6Bgen": g6v175 - g6v6, "gen_effect_with_175Bver": g175v175 - g6v175,
                          "ver_effect_with_175Bgen": g175v175 - g175v6, "interaction": (g175v175 - g175v6) - (g6v175 - g6v6)}

# ---- 그림 7a: 완성 수 N에 따른 6B 검증 ----
f7a = DIG["p10_panel0"]
line = [(round(x), y) for x, y in f7a["lines"][BLUE][0]]
marks7 = by_x(f7a["marks"][BLUE])
curve7 = {}
chunk = {}
for x, y in line:
    xs_ = [m for k, v in marks7.items() if abs(k - x) / x < 0.01 for m in v]
    chunks = [m for m in xs_ if abs(m - y) > 1e-6] if len(xs_) > 1 else []
    # 평균 표식을 빼면 3200/N개의 부분 집합이 남는다
    n_expected = 3200 // x
    curve7[x] = y
    chunk[x] = {"n_marks": len(xs_), "n_expected_subsets": n_expected,
                "sd_pp": float(np.std(xs_[:n_expected] if len(xs_) > n_expected else xs_, ddof=1)) if len(xs_) > 2 else None}
peakN = max(curve7, key=curve7.get)
RES["fig7a"] = {"curve": curve7, "peak_N": peakN, "peak_value": curve7[peakN], "value_at_3200": curve7[3200], "drop_peak_to_3200_pp": curve7[peakN] - curve7[3200],
                "value_at_100": curve7[100], "gain_100_to_peak_pp": curve7[peakN] - curve7[100], "subsets": chunk,
                "z_unpaired_peak_vs_3200": z_unpaired(curve7[3200], curve7[peakN])}
# 부분 집합 표준편차로 정점 대 3200의 차이를 본다: 3200의 값은 부분 집합 하나(3200/3200=1)라 반복이 없다
sd_ref = chunk[800]["sd_pp"]
RES["fig7a"]["sd_single_subset_N800_pp"] = sd_ref
RES["fig7a"]["drop_in_sd_units_using_N800_sd"] = (curve7[peakN] - curve7[3200]) / sd_ref if sd_ref else None
# 같은 문항 집합이면 짝지음이라 더 작은 오차를 기대할 수 있다. 위는 비짝 상한(보수적)에 가깝다.

# ---- 그림 7b: 상위 k 투표 ----
f7b = DIG["p10_panel2"]
cols7b = list(f7b["lines"].keys())
comps = [100, 200, 400, 800, 1600, 3200]
fig7b = {}
for comp, c in zip(comps, cols7b):
    pts = [(int(round(x)), y) for x, y in f7b["lines"][c][0]]
    kmax = max(pts, key=lambda t: t[1])
    fig7b[comp] = {"top1": pts[0][1], "best_k": kmax[0], "best_value": kmax[1], "gain_over_top1_pp": kmax[1] - pts[0][1], "all_k_vote": pts[-1][1], "points": pts}
RES["fig7b"] = fig7b

# ---- 그림 8 ----
f8a = DIG["p11_panel0"]["marks"]
d0, d2 = by_x(f8a[BLUE]), by_x(f8a[ORANGE])
RES["fig8a_finetune_dropout"] = {int(x): {"d0": float(np.mean(d0[x])), "d02": float(np.mean(d2[x])), "gain_pp": float(np.mean(d2[x]) - np.mean(d0[x]))} for x in d0}
b0, b2 = clean("p11_panel2", BLUE), clean("p11_panel2", ORANGE)
RES["fig8b_solution_level_dropout"] = {"d0_final": b0[1.0], "d02_final": b2[1.0], "gain_pp": b2[1.0] - b0[1.0], "d0_max": max(b0.values()), "d02_max": max(b2.values()), "z_unpaired": z_unpaired(b0[1.0], b2[1.0])}
c0 = {round(x, 2): y for x, y in DIG["p11_panel3"]["marks"][BLUE]}; c2 = {round(x, 2): y for x, y in DIG["p11_panel3"]["marks"][ORANGE]}
RES["fig8c_token_level_dropout"] = {"d0_final": c0[1.0], "d02_final": c2[1.0], "gain_pp": c2[1.0] - c0[1.0], "d0_max": max(c0.values()), "d02_max": max(c2.values()), "z_unpaired": z_unpaired(c0[1.0], c2[1.0])}
RES["fig8_cross_check_solution_dropout_vs_token_default"] = {"solution_d02_final": b2[1.0], "token_default_final": a_tok[1.0], "diff_pp": a_tok[1.0] - b2[1.0]}

# ---- 그림 3: 에폭과 test@1, test@100 ----
p3a = {round(x, 0): y for x, y in DIG["p6_panel0"]["marks"][BLUE]}
p3b = {round(x, 0): y for x, y in DIG["p6_panel2"]["marks"][BLUE]}
RES["fig3"] = {"test1_at_2": p3a[2.0], "test1_at_50": p3a[50.0], "test100_at_2": p3b[2.0], "test100_at_3": p3b[3.0], "test100_max": max(p3b.values()), "test100_at_50": p3b[50.0],
               "test100_max_epoch": max(p3b, key=p3b.get)}

# ---- 선택 이득의 여유: 적중 상한 대 검증기 ----
RES["selection_gap"] = {"pass_at_100_6B_gen_2ep": RES["fig3"]["test100_at_2"], "best_of_100_6B_verifier": fig5["6B"][7470]["ver_mean"],
                        "fraction_of_coverage_selected": fig5["6B"][7470]["ver_mean"] / RES["fig3"]["test100_at_2"]}

# ---- 점수 모형: 정점이 생기는 조건 (최소 구현) ----
Ns = [2 ** i for i in range(0, 20)]
peak_tab = {}
for d in (1.0, 1.5, 2.0):
    for r in (1.0, 1.1, 1.2, 1.3, 1.5):
        cur = mi.best_of_n_curve(0.3, Ns, d, r)
        i = int(np.argmax(cur))
        peak_tab[f"d={d},r={r}"] = {"peak_N": Ns[i], "peak": cur[i], "N1": cur[0], "at_2^19": cur[-1]}
RES["model_peak_table_p0.3"] = peak_tab

# 문항 이질성(Beta)을 넣은 곡선과 그림 7a의 정성 비교
Ns7 = [25, 50, 100, 200, 400, 800, 1600, 3200]
acc7 = [curve7[n] / 100 for n in Ns7]
orig_grid = mi.score_grid
mi.score_grid = lambda d, r, half_width=9.0, n=3001: orig_grid(d, r, half_width, n)
best = None
for pas in (0.8, 0.9, 0.95):
    for m in (0.08, 0.12, 0.16, 0.2, 0.25):
        a, b = mi.beta_for_mean_pass(m, pas, 100)
        for r in (1.0, 1.05, 1.1, 1.15, 1.2, 1.3):
            for d in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
                cur = np.array(mi.dataset_best_of_n(Ns7, d, r, a, b, 20))
                e = float(np.sqrt(np.mean((cur - acc7) ** 2)))
                if best is None or e < best["rmse"]:
                    best = {"rmse": e, "pass100": pas, "mean_p": m, "d": d, "r": r, "curve": [float(x) for x in cur]}
best["data_range_pp"] = 100 * (max(acc7) - min(acc7))
best["rmse_pp"] = 100 * best["rmse"]
RES["fit_fig7a_qualitative"] = best
mi.score_grid = orig_grid


# ---- 상위 k 투표 토이 (그림 7b와 방향 비교; 오답 분포와 모수는 임의 가정이다) ----
a_, b_ = mi.beta_for_mean_pass(0.12, 0.9, 100)
P = np.random.default_rng(0).beta(a_, b_, 2000)
c_, w_ = mi.gauss_levels(1.5, 1.3)
KS = [1, 3, 5, 9, 15, 30, 50, 100]
topk_demo = {}
for rho, nw in ((0.3, 6), (0.7, 6)):
    for N in (100, 400, 3200):
        r_ = mi.topk_accuracy_mc(P, c_, w_, N, KS, n_problems=2000, seed=1, n_wrong=nw, rho=rho)
        bk = max(r_, key=r_.get)
        topk_demo[f"rho={rho},N={N}"] = {"acc_pct": {str(k): round(100 * v, 1) for k, v in r_.items()}, "best_k": bk, "gain_over_top1_pp": round(100 * (r_[bk] - r_[1]), 1)}
RES["topk_toy"] = topk_demo
print("topk_toy", {k: (v["best_k"], v["gain_over_top1_pp"]) for k, v in topk_demo.items()})

# ---- 계산량 어림: "6B 검증 = 175B 미세조정 이상"일 때 추론·학습 FLOPs (풀이마다 토큰 수가 같다고 가정; 단위는 B 파라미터 x 풀이 수) ----
inf_ft175 = 175 * 1
inf_ver6_gen = 6 * 100
inf_ver6_all = 6 * 100 + 6 * 100          # 생성 100개 + 검증기가 100개를 한 번씩 읽음(문제 앞부분 재사용은 무시)
n_tr = 7473
train_ft175 = 175 * 20 * n_tr * 3           # 20 에폭, 순전파+역전파 = 3 x 순전파 (2N 토큰당 순전파)
train_gen6 = 6 * 2 * n_tr * 3
train_ver6 = 6 * (n_tr * 100 * 2) * 3       # 검증기 1 에폭: 검증 예시 747K개 + 언어 예시 747K개(같은 비율, 부록 E)
sample_ver6 = 6 * n_tr * 100 * 1            # 훈련용 풀이 747K개 생성(순전파만)
RES["flops_accounting"] = {"inference_ratio_gen_only": inf_ver6_gen / inf_ft175, "inference_ratio_gen_plus_scoring": inf_ver6_all / inf_ft175,
                           "train_175B_finetune_units": train_ft175, "train_6B_verification_path_units": train_gen6 + train_ver6 + sample_ver6,
                           "train_ratio_6Bpath_over_175B": (train_gen6 + train_ver6 + sample_ver6) / train_ft175,
                           "assumptions": "풀이당 토큰 수 동일, 학습 FLOPs = 6 x 파라미터 x 토큰, 순전파 = 2 x 파라미터 x 토큰, 문제 토큰 마스크와 KV 재사용 무시"}
print("flops", RES["flops_accounting"])

json.dump(RES, open(os.path.join(HERE, "recompute_results.json"), "w"), ensure_ascii=False, indent=1, default=float)
for k in ("fig2_full_data_acc", "fig2_loglinear_fit", "fig5_crossover", "claim_30x", "fig6a", "fig6b", "fig6c_full_data", "fig7a", "fig7b", "fig8a_finetune_dropout", "fig8b_solution_level_dropout", "fig8c_token_level_dropout", "fig3", "selection_gap", "fit_fig7a_qualitative"):
    print(k, json.dumps(RES[k], default=float)[:1800])
print({k: RES["fig5"][k][7470] for k in RES["fig5"]})
print(peak_tab)
