"""Scaling Laws for Precision (arXiv:2411.04330) 식 검산과 표 2 상수 재계산. 학습, 표본 추출 없이 닫힌 식과 1차원 수치 최적화만 쓴다.

공개된 손실 로그나 코드가 없으므로(논문에 링크 없음) 논문 표 2의 상수와 그림에서 읽은 값만 입력으로 쓴다.

섹션
  S1 식 4의 N_eff 형태 식별: 표 2의 오프셋 n이 어떻게 들어가야 그림 3 왼쪽 곡선이 나오는가
  S2 그림 6 왼쪽(INT 예측 손실) 재계산: 표 2 상수로 다섯 구성의 손실
  S3 계산 최적 정밀도 P*: 식 7(본문)·식 28(부록)·직접 최소화 대조, 비용 모형 민감도
  S4 식 6·17의 고정 정밀도 최적 배분: D*의 P 지수 부호 검산(직접 최소화)
  S5 PTQ 열화 식 2: 그림 2 선 높이 대조, 식 12·13 D_crit, 해로워지는 D/N
  S6 식 10(해석용 단순화)이 성립하는 조건, 식 9의 강건화 대 과훈련 효과의 부호
  S7 실행 수 산술, 외삽 거리, 그림 6의 순위 일치

실행(논문 폴더에서): OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 analysis/precision_checks.py
필요: numpy, scipy. 결과: analysis/precision_checks_results.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
OUT = {}

# 표 2 (부록 K)
A, ALPHA, B, E = 4.299e3, 0.4965, 1.806e4, 2.7648  # alpha = beta (tied)
GW, NW = 2.6745, 0.3037
GI, NI = 2.2102, 1.4072
GKV, NKV = 0.9578, 2.4185
CT, GD, GN, GPOST = 0.0598, 0.5068, 0.3439, 0.5907
BETA = ALPHA
GBAR = (GW + GI + GKV) / 3


def f_none(P, g):
    return 1 - np.exp(-P / g)


def f_off(P, g, n):
    """오프셋을 지수에 넣은 꼴 1 - exp(-(P/g - n))"""
    return 1 - np.exp(-(P / g - n))


def neff_ratio(P, mode):
    P = np.asarray(P, float)
    if mode == "product_nooffset":
        return f_none(P, GW) * f_none(P, GI) * f_none(P, GKV)
    if mode == "product_offset":
        return f_off(P, GW, NW) * f_off(P, GI, NI) * f_off(P, GKV, NKV)
    if mode == "tied_gbar_cube":
        return f_none(P, GBAR) ** 3
    raise ValueError(mode)


def loss(N, D, P, mode):
    ne = N * neff_ratio(P, mode)
    return A * ne ** (-ALPHA) + B * D ** (-BETA) + E


# ------------------------------------------------------------------ S1
s1 = {"gbar_mean_of_three_gammas": GBAR}
# 그림 3 왼쪽에서 읽은 값(눈금 읽기, 오차 약 +-0.05): P=3, 4, 6, 8
reads = {"weights": {3: 0.55, 8: 0.93}, "kv": {3: 0.51, 4: 0.80}, "acts": {3: -0.03, 6: 0.72}, "tied": {3: -0.02, 4: 0.17, 6: 0.60}}
grid = [3, 4, 5, 6, 8, 10, 12, 16]
comp = {}
for name, g, n in [("weights", GW, NW), ("acts", GI, NI), ("kv", GKV, NKV)]:
    comp[name] = {
        "no_offset": {p: float(f_none(p, g)) for p in grid},
        "offset_exp(P/g-n)": {p: float(f_off(p, g, n)) for p in grid},
    }
s1["components"] = comp
s1["tied"] = {
    "product_nooffset": {p: float(neff_ratio(p, "product_nooffset")) for p in grid},
    "product_offset": {p: float(neff_ratio(p, "product_offset")) for p in grid},
    "cube_gbar": {p: float(neff_ratio(p, "tied_gbar_cube")) for p in grid},
}
s1["figure3_reads_approx"] = reads
# 4배 이상 커져야 한다는 주장: N_eff/N <= 0.25가 되는 P
for mode in ["product_nooffset", "product_offset", "tied_gbar_cube"]:
    f = lambda p: float(neff_ratio(p, mode)) - 0.25
    try:
        s1.setdefault("P_where_Neff_over_N_is_quarter", {})[mode] = brentq(f, 1.01 if mode != "product_nooffset" else 0.1, 8)
    except ValueError:
        s1.setdefault("P_where_Neff_over_N_is_quarter", {})[mode] = None
s1["Neff_over_N_at_4bit"] = {m: float(neff_ratio(4, m)) for m in ["product_nooffset", "product_offset", "tied_gbar_cube"]}
s1["Neff_over_N_at_3bit"] = {m: float(neff_ratio(3, m)) for m in ["product_nooffset", "product_offset", "tied_gbar_cube"]}
s1["N_needed_factor_at_4bit"] = {m: float(1 / neff_ratio(4, m)) for m in ["product_nooffset", "product_offset", "tied_gbar_cube"]}
OUT["S1"] = s1

# ------------------------------------------------------------------ S2 그림 6 왼쪽
cfgs = [("INT4", 1.76e9, 4), ("INT6", 1.17e9, 6), ("INT8", 0.88e9, 8), ("INT16", 0.44e9, 16), ("INT32", 0.22e9, 32)]
fig6_pred_read = [3.172, 3.093, 3.090, 3.140, 3.230]  # 그림 6 왼쪽 막대 읽기(오차 약 +-0.005)
fig6_emp_read = [3.233, 2.997, 3.009, 3.057, 3.198]  # 그림 1 오른쪽·그림 6 가운데에 숫자 표기(FP, 같은 N*P)
D16 = 16e9
s2 = {"D_tokens": D16, "configs": [c[0] for c in cfgs], "N_times_P": [c[1] * c[2] for c in cfgs], "fig6_pred_read": fig6_pred_read, "fig6_empirical_FP_labelled": fig6_emp_read}
for mode in ["product_nooffset", "product_offset", "tied_gbar_cube"]:
    vals = [float(loss(N, D16, P, mode)) for _, N, P in cfgs]
    s2[mode] = {"loss": vals, "max_abs_err_vs_read": float(np.max(np.abs(np.array(vals) - fig6_pred_read))), "argmin": cfgs[int(np.argmin(vals))][0]}
# 순위 일치(예측 읽기 대 실제 FP): 스피어만
rho, p = spearmanr(fig6_pred_read, fig6_emp_read)
s2["spearman_pred_vs_empirical"] = {"rho": float(rho), "p_two_sided": float(p), "n": 5}
s2["empirical_order_low_to_high"] = [cfgs[i][0] for i in np.argsort(fig6_emp_read)]
s2["predicted_order_low_to_high"] = [cfgs[i][0] for i in np.argsort(fig6_pred_read)]
s2["FP6_minus_FP8"] = fig6_emp_read[1] - fig6_emp_read[2]
OUT["S2"] = s2

# ------------------------------------------------------------------ S3 P*
s3 = {}
# (a) 일반 원리: 최적 P는 Neff(P)/P^k를 최대화한다. 따라서 A, B, alpha, beta, E, C에 무관하다.
def pstar_argmax(neff_fn, cost=lambda p: p, lo=1.5, hi=40):
    r = minimize_scalar(lambda p: -float(neff_fn(p)) / cost(p), bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
    return float(r.x)


for mode in ["product_nooffset", "product_offset", "tied_gbar_cube"]:
    s3.setdefault("argmax_Neff_over_P", {})[mode] = pstar_argmax(lambda p, m=mode: neff_ratio(p, m), lo=3.2 if mode == "product_offset" else 1.0)
# (b) 오프셋 없는 입방체: 닫힌 식. 3x/(e^x-1)=1 이므로 x*=?, P*=x*·gamma
xstar = brentq(lambda x: 3 * x - (math.exp(x) - 1), 0.5, 5)
s3["cube_closed_form_x_star"] = xstar
s3["cube_P_star_for_gbar"] = xstar * GBAR
s3["gamma_bar_needed_for_P_star_7_to_8"] = [7 / xstar, 8 / xstar]


# (c) 식 7(본문, 계수 3a/g)과 식 28(부록, 계수 3/g)을 직접 풀어 대조
def eq_main(P):  # (3a/g) u^((3a+1)/(3a)) e^{-P/g} = u / P
    u = (1 - math.exp(-P / GBAR)) ** (-3 * ALPHA)
    return (3 * ALPHA / GBAR) * u ** ((3 * ALPHA + 1) / (3 * ALPHA)) * math.exp(-P / GBAR) - u / P


def eq_app(P):  # (3/g) ...
    u = (1 - math.exp(-P / GBAR)) ** (-3 * ALPHA)
    return (3 / GBAR) * u ** ((3 * ALPHA + 1) / (3 * ALPHA)) * math.exp(-P / GBAR) - u / P


s3["eq7_main_text_root"] = brentq(eq_main, 0.3, 40)
s3["eq28_appendix_root"] = brentq(eq_app, 0.3, 40)

# (d) 직접 최소화: 고정 C에서 (N, P)를 연속 최적화(D는 제약으로 소거)
def direct_pstar(C, mode, cost_pow=1.0):
    def L(x):
        lnN, P = x
        N = math.exp(lnN)
        D = C / (6 / 16 * N * P ** cost_pow * 16 ** (1 - cost_pow))
        return float(loss(N, D, P, mode))

    best = None
    for P0 in [4, 6, 8, 12]:
        for lnN0 in [math.log(1e8), math.log(1e10)]:
            r = minimize(L, [lnN0, P0], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-14, "maxiter": 4000})
            if best is None or r.fun < best.fun:
                best = r
    return float(best.x[1]), math.exp(best.x[0]), float(best.fun)


dp = {}
for mode in ["tied_gbar_cube"]:
    dp[mode] = {f"{C:.0e}": direct_pstar(C, mode) for C in [1e19, 1e21, 1e23, 1e25]}
s3["direct_minimisation_tied_gbar_cube(P*, N*, L*)_by_C"] = dp["tied_gbar_cube"]
# 오프셋 있는 곱 꼴(P>3.2에서만 유효)
dpo = {f"{C:.0e}": direct_pstar(C, "product_offset") for C in [1e19, 1e21, 1e23, 1e25]}
s3["direct_minimisation_product_offset(P*, N*, L*)_by_C"] = dpo

# (e) 비용 모형 민감도: 비용 c(P) = P + overhead 또는 P^k
sens = {}
for ov in [0, 2, 4, 8]:
    sens[f"cost=P+{ov}"] = {m: pstar_argmax(lambda p, m=m: neff_ratio(p, m), cost=lambda p, ov=ov: p + ov, lo=3.2 if m == "product_offset" else 1.0) for m in ["tied_gbar_cube", "product_offset"]}
for k in [0.5, 0.75, 1.0, 1.25]:
    sens[f"cost=P^{k}"] = {m: pstar_argmax(lambda p, m=m: neff_ratio(p, m), cost=lambda p, k=k: p ** k, lo=3.2 if m == "product_offset" else 1.0, hi=60) for m in ["tied_gbar_cube", "product_offset"]}
s3["cost_sensitivity"] = sens
# 감마 민감도(입방체)
s3["gamma_bar_sensitivity_cube"] = {str(g): xstar * g for g in [1.5, 1.947, 2.5, 3.0, 3.5, 4.0]}
# 가중치만 양자화(식 3, 한 번 곱): Neff/P는 단조 증가라 최댓값 없음
s3["weights_only_ratio_Neff_over_P_monotone_decreasing_check"] = [float(f_none(p, GW) / p) for p in [3, 4, 6, 8, 12, 16]]
# (f) 고정 C에서 정밀도별 최적 손실과 16비트 대비 이득(오프셋 곱 꼴), 16비트가 같은 손실에 이르려면 필요한 계산량 배수
def opt_loss(C, P, mode="product_offset"):
    def Lf(lnN):
        N = math.exp(lnN)
        D = C / (6 / 16 * N * P)
        return float(loss(N, D, P, mode))

    r = minimize_scalar(Lf, bounds=(math.log(1e6), math.log(1e14)), method="bounded", options={"xatol": 1e-10})
    return float(r.fun)


C0 = 1e22
s3["loss_vs_P_at_C1e22_product_offset"] = {P: opt_loss(C0, P) for P in [4, 5, 6, 7, 8, 10, 12, 16, 32]}
L7 = opt_loss(C0, 7.0)
mult = {}
for P in [6, 8, 12, 16]:
    mult[P] = brentq(lambda lc: opt_loss(10 ** lc, P) - L7, 21, 26)
s3["compute_multiplier_for_P_to_match_loss_at_P7_C1e22"] = {P: 10 ** (m - 22) for P, m in mult.items()}
s3["delta_loss_16_minus_7"] = opt_loss(C0, 16) - L7
OUT["S3"] = s3

# ------------------------------------------------------------------ S4 고정 P 최적 배분
s4 = {}


def fixed_P_opt(C, P, mode="tied_gbar_cube"):
    def Lf(lnN):
        N = math.exp(lnN)
        D = C / (6 / 16 * N * P)
        return float(loss(N, D, P, mode))

    r = minimize_scalar(Lf, bounds=(math.log(1e6), math.log(1e13)), method="bounded", options={"xatol": 1e-10})
    N = math.exp(r.x)
    return N, C / (6 / 16 * N * P)


C0 = 1e22
ref16 = fixed_P_opt(C0, 16)
rows = {}
for P in [3.5, 4, 6, 8, 12, 16, 32]:
    N, D = fixed_P_opt(C0, P)
    rows[P] = {"N_ratio_to_16bit": N / ref16[0], "D_ratio_to_16bit": D / ref16[1]}
s4["numeric"] = rows
# 식 17(본문 식 6)의 인쇄된 지수와 직접 유도한 지수
a = b = ALPHA
u = lambda P: (1 - math.exp(-P / GBAR)) ** (-3 * a)
pred = {}
for P in [3.5, 4, 6, 8, 12, 16, 32]:
    n_form = u(P) ** (1 / (a + b)) / u(16) ** (1 / (a + b)) * (P / 16) ** (-b / (a + b))
    d_printed = (1 - math.exp(-P / GBAR)) ** (3 * a / (a + b)) / (1 - math.exp(-16 / GBAR)) ** (3 * a / (a + b)) * (P / 16) ** (+b / (a + b))
    d_derived = (1 - math.exp(-P / GBAR)) ** (3 * a / (a + b)) / (1 - math.exp(-16 / GBAR)) ** (3 * a / (a + b)) * (P / 16) ** (-a / (a + b))
    pred[P] = {"N_printed_eq6": n_form, "D_printed_eq6": d_printed, "D_derived": d_derived}
s4["formulas"] = pred
# 오프셋 곱 꼴로도 같은 계산: P가 낮을 때 D*가 16비트보다 작아지는 구간
refo = fixed_P_opt(C0, 16, "product_offset")
rows = {}
for P in [3.5, 4, 4.5, 5, 6, 8, 12, 16, 32]:
    N, D = fixed_P_opt(C0, P, "product_offset") if P > 3.4 else (float("nan"), float("nan"))
    rows[P] = {"N_ratio_to_16bit": N / refo[0], "D_ratio_to_16bit": D / refo[1]}
s4["numeric_product_offset"] = rows
OUT["S4"] = s4

# ------------------------------------------------------------------ S5 PTQ 열화
def delta(N, D, Ppost, Neff=None):
    Neff = N if Neff is None else Neff
    return CT * D ** GD / Neff ** GN * math.exp(-Ppost / GPOST)


s5 = {}
# 그림 2 아래 줄에서 읽은 적합선 높이(눈금 읽기, 곱 +-30%)
lines = {
    "N=30M, D/N=30": {"N": 30e6, "DN": 30, "read": {3: 0.105, 4: 0.018, 5: 0.0034, 6: 0.0006}},
    "N=30M, D/N=930": {"N": 30e6, "DN": 930, "read": {3: 0.55, 4: 0.105, 5: 0.020, 6: 0.0037}},
    "N=220M, D/N=2.5": {"N": 220e6, "DN": 2.5, "read": {3: 0.05, 4: 0.0093, 5: 0.0017, 6: 0.0003}},
    "N=220M, D/N=55": {"N": 220e6, "DN": 55, "read": {3: 0.14, 4: 0.027, 5: 0.0048, 6: 0.0009}},
}
rows = {}
for k, v in lines.items():
    D = v["N"] * v["DN"]
    rows[k] = {P: {"computed": delta(v["N"], D, P), "read": r, "ratio": delta(v["N"], D, P) / r} for P, r in v["read"].items()}
s5["figure2_fit_lines"] = rows
# 점(관측)과 선의 격차를 읽은 예: 30M INT6 첫 점 1.3e-3 대 선 6e-4; 220M INT3 마지막 점 0.10 대 선 0.14
s5["figure2_points_vs_line_examples"] = {"N=30M INT6 D/N=30 point/line": 1.3e-3 / 6e-4, "N=30M INT5 D/N=30 point/line": 5.2e-3 / 3.4e-3, "N=220M INT3 D/N=55 point/line": 0.10 / 0.14, "N=220M INT4 D/N=55 point/line": 0.020 / 0.027}


# D_crit 식 13과 식 12의 beta 누락
def dcrit(N, Ppost):
    return (BETA * B * N ** GN * math.exp(Ppost / GPOST) / (GD * CT)) ** (1 / (GD + BETA))


def dcrit_eq12_as_printed(N, Ppost):
    return (B * N ** GN * math.exp(Ppost / GPOST) / (GD * CT)) ** (1 / (GD + BETA))


s5["Dcrit_tokens"] = {}
for N in [30e6, 220e6, 1e9, 8e9]:
    s5["Dcrit_tokens"][f"N={N:.0e}"] = {f"P={P}": {"D_crit": dcrit(N, P), "D_over_N": dcrit(N, P) / N, "if_beta_omitted(eq12 as printed)": dcrit_eq12_as_printed(N, P) / N} for P in [3, 4, 5, 6, 8]}


# 손실 곡선이 올라가는지: 그림 2 위 왼쪽(N=30M, INT3) 최소점의 D/N
def post_loss(N, D, P):
    return A * N ** (-ALPHA) + B * D ** (-BETA) + E + delta(N, D, P)


mins = {}
for N in [30e6, 60e6, 110e6, 220e6]:
    for P in [3, 4]:
        Ds = np.logspace(8.5, 13, 4000)
        v = [post_loss(N, d, P) for d in Ds]
        i = int(np.argmin(v))
        mins[f"N={N:.0e},P={P}"] = {"argmin_D/N": float(Ds[i] / N) if 0 < i < len(Ds) - 1 else None, "argmin_at_boundary": bool(i in (0, len(Ds) - 1)), "analytic_Dcrit/N": dcrit(N, P) / N}
s5["post_loss_minimum"] = mins
s5["figure2_read_min_DN_N30M_INT3"] = "약 100-120 (그림 2 위 왼쪽 INT3 곡선의 최저점)"
# 오차는 식 2가 어느 정도 흔들리는가: 비율 점/선 로그 표준편차(읽은 예)
OUT["S5"] = s5

# ------------------------------------------------------------------ S6 식 10, 식 9의 부호
s6 = {}
# 식 9의 구성: e^{-Ppost/gpost}[1-e^{-Cw(Pw-Ppost)}]. 식 10은 e^{-P/g} = sigma^2로 두고 Cw=1일 때 sigma_PTQ^2 - sigma_tr^2라 주장
rows = {}
for Pw, Pp in [(8, 4), (6, 4), (16, 4), (5, 3)]:
    exact = math.exp(-Pp / GPOST) * (1 - math.exp(-(Pw - Pp)))
    eq10_literal = math.exp(-Pp / GPOST) - math.exp(-Pw / GW)  # sigma_PTQ^2 - sigma_tr^2 (sigma_PTQ^2:=e^{-Ppost/gpost}, sigma_tr^2:=e^{-Pw/gw})
    rows[f"Pw={Pw},Ppost={Pp}"] = {"eq9_bracket_form": exact, "eq10_difference_form": eq10_literal, "ratio": eq10_literal / exact}
s6["eq9_vs_eq10_Cw1"] = rows
s6["note"] = "두 식이 같으려면 gamma_post = gamma_w = 1 이어야 한다(e^{-Pp/g}(1-e^{-(Pw-Pp)}) = e^{-Pp} - e^{-Pw})."
# 강건화 대 과훈련: Pw를 Pp+1에서 16으로 올릴 때 델타의 방향. Cw는 표 2에 없으므로 격자.
N, D, Pp = 110e6, 13e9, 4
rob = {}
for Cw in [0.1, 0.3, 1.0, 3.0]:
    series = {}
    for Pw in [5, 6, 8, 12, 16]:
        # Neff = N * (1-e^{-(Pw/g - n)}) (가중치만, Pa Pkv는 고정 고정밀)
        ne = N * float(f_off(Pw, GW, NW))
        series[Pw] = CT * D ** GD / ne ** GN * math.exp(-Pp / GPOST) * (1 - math.exp(-Cw * (Pw - Pp)))
    rob[f"Cw={Cw}"] = series
s6["delta_vs_Pw_for_N110M_D13B_Ppost4"] = rob
OUT["S6"] = s6

# ------------------------------------------------------------------ S7 산술
s7 = {}
Ns, Ds = [30, 60, 110, 220], [1.5, 3, 6, 13, 26]
s7["grid_pairs"] = len(Ns) * len(Ds)
s7["pairs_after_removing_two_at_26B"] = len(Ns) * len(Ds) - 2
s7["runs_per_pair_if_8x3+1_baseline"] = 8 * 3 + 1
s7["sweep_runs"] = (len(Ns) * len(Ds) - 2) * (8 * 3 + 1)
s7["paper_total_runs"] = 465
s7["unexplained"] = 465 - s7["sweep_runs"]
# 외삽 거리
s7["extrapolation"] = {
    "largest_fit_N": 220e6,
    "validation_N": 1.76e9,
    "ratio_validation_vs_fit_N": 1.76e9 / 220e6,
    "llama3_405B_vs_220M": 405e9 / 220e6,
    "llama3_8B_D_over_N": 15e12 / 8e9,
    "llama3_15T_vs_26B": 15e12 / 26e9,
    "figure6_right_D_up_to_1000T_vs_26B": 1e15 / 26e9,
    "ptq_max_D_over_N_fitted_approx": 930,
    "figure9_appendix_D_over_N_up_to": 1e5,
}
# Llama-3 8B에서 고정 N 최적 P (오프셋 없는 입방체와 오프셋 곱 꼴), C = 6 N D (16비트 기준)
def fixed_N_pstar(N, C, mode):
    def L(P):
        D = C / (6 / 16 * N * P)
        return float(loss(N, D, P, mode))

    r = minimize_scalar(L, bounds=(3.3, 40), method="bounded", options={"xatol": 1e-9})
    return float(r.x), float(r.fun)


s7["fixed_N_Pstar"] = {}
for name, N, D in [("8B,15T", 8e9, 15e12), ("70B,15T", 70e9, 15e12), ("405B,15T", 405e9, 15e12)]:
    C = 6 * N * D
    s7["fixed_N_Pstar"][name] = {m: fixed_N_pstar(N, C, m) for m in ["tied_gbar_cube", "product_offset"]}
OUT["S7"] = s7

# ------------------------------------------------------------------ S8 부록 E.3 추론 비용 모형(그림 9)과 고정 N의 P* 기울기
s8 = {}


def inf_opt(Cinf):
    """min over (N, D) of A N^-a + B D^-b + E + delta_PTQ(N, D, P), P = Cinf / (2N). BF16 학습 가정(N_eff = N)."""

    def L(x):
        lnN, lnD = x
        N, D = math.exp(lnN), math.exp(lnD)
        P = Cinf / (2 * N)
        if P < 2.0 or P > 40:
            return 1e9
        return A * N ** -ALPHA + B * D ** -BETA + E + CT * D ** GD / N ** GN * math.exp(-P / GPOST)

    best = None
    for lnN0 in [math.log(Cinf / 2 / 6), math.log(Cinf / 2 / 9), math.log(Cinf / 2 / 12)]:
        for lnD0 in [math.log(1e12), math.log(1e14), math.log(1e16)]:
            r = minimize(L, [lnN0, lnD0], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-15, "maxiter": 8000})
            if best is None or r.fun < best.fun:
                best = r
    N, D = math.exp(best.x[0]), math.exp(best.x[1])
    return {"P_star": Cinf / (2 * N), "N_star": N, "D_star": D, "D_over_N": D / N}


s8["inference_cost_model"] = {f"{c:.0e}": inf_opt(c) for c in [3e9, 3e10, 3e11, 3e12, 3e13, 3e14]}
s8["figure9_reads_approx"] = {"3e9": {"P": 6.2, "D": 2.5e12}, "3e11": {"P": 8.0, "D": 3e14}, "3e12": {"P": 9.0, "D": 1.5e15}, "4e14": {"P": 11.2, "D": 5e17}}
# 고정 N에서 P*(C)의 ln C 기울기(부록 E.2.2의 지배 균형 P* ~ beta*gamma*ln C)
slopes = {}
for mode in ["tied_gbar_cube", "product_offset"]:
    pts = []
    for lc in [20, 24, 28, 32, 36]:
        N = 1e9
        C = 10 ** lc
        r = minimize_scalar(lambda P: float(loss(N, C / (6 / 16 * N * P), P, mode)), bounds=(3.3, 80), method="bounded", options={"xatol": 1e-10})
        pts.append((lc, float(r.x)))
    slopes[mode] = {"points_log10C_Pstar": pts, "slope_per_lnC_last_two": (pts[-1][1] - pts[-2][1]) / ((pts[-1][0] - pts[-2][0]) * math.log(10))}
s8["fixed_N_1e9_Pstar_vs_lnC"] = slopes
s8["paper_asymptote_beta_times_gamma_bar"] = BETA * GBAR
OUT["S8"] = s8

# S2 보충: INT 예측(재계산)과 FP 실측의 차이
s2["recomputed_minus_FP_empirical"] = [float(a - b) for a, b in zip(s2["product_offset"]["loss"], fig6_emp_read)]
s2["mean_abs_recomputed_minus_FP"] = float(np.mean(np.abs(s2["recomputed_minus_FP_empirical"])))

(HERE / "precision_checks_results.json").write_text(json.dumps(OUT, indent=1, default=float, ensure_ascii=False))
print(json.dumps(OUT, indent=1, default=float, ensure_ascii=False))
