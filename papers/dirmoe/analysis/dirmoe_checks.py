"""DirMoE (arXiv:2602.09001) 검산. 닫힌 식, 정확한 구적(Gauss-Jacobi), 전부 계산으로만 한다. 몬테카를로(표본 평균)는 쓰지 않는다.

  V1  보조정리 1: E[H(p)] = (lam*S2/B + 1)/(lam*B + 1)  ← 닫힌 식과 정확한 구적(E=3, E=8) 대조
  V2  정리 1: f'(lam) = (a-b)/(b*lam+1)^2 부호, 극한, 부등식 B^2 > S2
  V3  칼리브레이터: 식 12(r), 식 15, 일반 역함수, 식 16/19(정확한 분산과 대조), 닫힌 식 lam(m, v), 표 4 정합성
  V4  라우터 대수: 식 6의 one-hot 성질, 선택 그래디언트 -theta_j/theta_a, E[z~] 대 sigmoid(l) (구적)
  V5  부록 A.1: 베르누이 KL의 2차 근사, 코시-슈바르츠 하한(식 17), lam_sparsity 대응
  V6  표 2 재계산: 평균, 기준선 출처(ReMoE 표 2와 대조), 입도 점검, 표준오차, BoolQ 다수 클래스
  V7  표 1 산술, 그림 7a/6c에서 읽은 활성 전문가 수, 라우터 파라미터 산술
  V8  그림 5(래스터)에서 읽은 막대로 만든 전문가 부하 지표 (analysis/fig5_reads.json, read_fig5.py)

실행: OMP_NUM_THREADS=1 python3 -I analysis/dirmoe_checks.py   (numpy, scipy, sympy; 1초 안팎)
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit, gammaln, logit, roots_jacobi

ROOT = Path(__file__).resolve().parents[1]
OUT = {}


# ---------------------------------------------------------------- 정확한 Dirichlet 기댓값 (stick-breaking + Gauss-Jacobi)
def dir_expect(alpha, f, n=3):
    """E_{p~Dir(alpha)}[f(p)] 를 정확히 계산한다. f 는 각 stick 변수에 대해 차수 <= 2n-1 인 다항식이어야 한다.
    p_i = v_i * prod_{j<i}(1-v_j),  v_i ~ Beta(alpha_i, sum_{j>i} alpha_j) 독립. 노드 n^(E-1)개, 표본 없음."""
    alpha = np.asarray(alpha, float)
    E = len(alpha)
    tails = np.cumsum(alpha[::-1])[::-1]  # tails[i] = sum_{j>=i} alpha_j
    nodes, weights = [], []
    for i in range(E - 1):
        a, b = tails[i + 1], alpha[i]
        x, w = roots_jacobi(n, a - 1, b - 1)  # 가중 (1-x)^(a-1) (1+x)^(b-1) -> t=(1+x)/2, t^(b-1)(1-t)^(a-1)
        nodes.append((x + 1) / 2)
        weights.append(w / w.sum())
    total = 0.0
    for idx in itertools.product(range(n), repeat=E - 1):
        v = [nodes[i][k] for i, k in enumerate(idx)]
        w = np.prod([weights[i][k] for i, k in enumerate(idx)])
        p = np.empty(E)
        rem = 1.0
        for i in range(E - 1):
            p[i] = v[i] * rem
            rem *= 1 - v[i]
        p[E - 1] = rem
        total += w * f(p)
    return total


def H_formula(lam, beta):
    beta = np.asarray(beta, float)
    B, S2 = beta.sum(), (beta**2).sum()
    return (lam * S2 / B + 1) / (lam * B + 1)


# ---------------------------------------------------------------- V1
v1 = []
for beta in ([1, 1, 1], [2.0, 0.5, 0.25], [3.0, 1.0, 0.1]):
    for lam in (0.3, 1.0, 4.0):
        ex = dir_expect(lam * np.array(beta), lambda p: (p**2).sum())
        v1.append(dict(E=3, beta=beta, lam=lam, quad=ex, formula=H_formula(lam, beta), absdiff=abs(ex - H_formula(lam, beta))))
E8, k8 = 8, 1
for m in (0.7, 0.8, 0.9):
    r = m / (1 - m) * (E8 - k8) / k8
    beta = np.array([r] + [1.0] * 7) * 0.005  # alpha_lo = 0.005 (표 4)
    for lam in (0.5, 20.0):
        ex = dir_expect(lam * beta, lambda p: (p**2).sum())
        v1.append(dict(E=8, m=m, alpha_lo=0.005, lam=lam, quad=ex, formula=H_formula(lam, beta), absdiff=abs(ex - H_formula(lam, beta))))
OUT["V1_lemma1"] = v1
OUT["V1_max_absdiff"] = max(x["absdiff"] for x in v1)

# ---------------------------------------------------------------- V2
import sympy as sp

lam_s, a_s, b_s = sp.symbols("lam a b", positive=True)
fs = (a_s * lam_s + 1) / (b_s * lam_s + 1)
fprime = sp.simplify(sp.diff(fs, lam_s))
OUT["V2_fprime_symbolic"] = str(fprime)
OUT["V2_fprime_matches_paper"] = sp.simplify(fprime - (a_s - b_s) / (b_s * lam_s + 1) ** 2) == 0
rng = np.random.default_rng(0)  # 불평등 확인용 고정 격자(추정 아님)
viol = 0
checked = 0
for _ in range(2000):
    Ecount = int(rng.integers(2, 17))
    beta = np.exp(rng.normal(0, 2, Ecount))
    B, S2 = beta.sum(), (beta**2).sum()
    checked += 1
    if not (B**2 > S2 and S2 / B - B < 0):
        viol += 1
OUT["V2_B2_gt_S2"] = dict(checked=checked, violations=viol)
beta = np.array([39.67, 1, 1, 1, 1, 1, 1, 1]) * 0.005
OUT["V2_limits"] = dict(
    f_lam_1e_m9=float(H_formula(1e-9, beta)),
    f_lam_1e_p9=float(H_formula(1e9, beta)),
    sum_m2=float(((beta / beta.sum()) ** 2).sum()),
    monotone_on_grid=bool(np.all(np.diff([H_formula(l, beta) for l in np.logspace(-6, 6, 400)]) < 0)),
)
# E=1 반례: 정리의 E>=2 조건 (B^2 = S2)
OUT["V2_E1_degenerate"] = dict(B2_minus_S2=float((np.array([2.0]).sum()) ** 2 - (np.array([2.0]) ** 2).sum()))

# ---------------------------------------------------------------- V3
def ratio_r(m, E, k):  # 식 12
    return m / (1 - m) * (E - k) / k


def m_from_r(r, E, k):  # 식 11
    return k * r / (k * r + (E - k))


v3 = {}
v3["eq12_roundtrip"] = [dict(m=m, r=ratio_r(m, 8, 1), m_back=m_from_r(ratio_r(m, 8, 1), 8, 1)) for m in (0.7, 0.8, 0.85, 0.9)]


def lam_eq16(m, v, s, E, ahi, alo):
    return (m * (1 - m) / v - 1) / (s * ahi + (E - s) * alo)


def lam_closed(m, v, E, k, alo):  # r 이 식 12 일 때 식 16 의 닫힌 형태: C = alo*(E-k)/(1-m)
    return (m * (1 - m) / v - 1) * (1 - m) / ((E - k) * alo)


chk = []
for m in (0.7, 0.8, 0.85, 0.9):
    alo = 0.005
    ahi = ratio_r(m, 8, 1) * alo
    l16 = lam_eq16(m, 0.01, 1, 8, ahi, alo)
    # 정확한 구적으로 Var(T) 를 계산해 v_tar 와 비교 (T = theta_1)
    al = l16 * np.array([ahi] + [alo] * 7)
    ET = dir_expect(al, lambda p: p[0])
    ET2 = dir_expect(al, lambda p: p[0] ** 2)
    chk.append(dict(m=m, r=ahi / alo, lam_eq16=l16, lam_closed=lam_closed(m, 0.01, 8, 1, alo), ET=ET, VarT_quad=ET2 - ET**2, v_tar=0.01))
v3["eq16_check"] = chk
# 표 4 정합성
tab4 = {}
alo, lam_q = 0.005, 20.0
tab4["r_m085"] = ratio_r(0.85, 8, 1)
tab4["r_m090"] = ratio_r(0.90, 8, 1)
tab4["alpha_hi_from_r085_alo0.005"] = ratio_r(0.85, 8, 1) * alo
tab4["alpha_hi_from_r090_alo0.005"] = ratio_r(0.90, 8, 1) * alo
tab4["table_alpha_hi"] = 1.99
tab4["alo_needed_for_alpha_hi_1.99_with_r085"] = 1.99 / ratio_r(0.85, 8, 1)
for m in (0.85, 0.9):
    tab4[f"lam_eq16_m{m}_v0.01_alo0.005"] = lam_closed(m, 0.01, 8, 1, alo)
tab4["lam_eq16_with_table_alpha_hi_1.99_m0.9"] = lam_eq16(0.9, 0.01, 1, 8, 1.99, 0.005)
tab4["v_tar_for_lam20_m0.9_alo0.005"] = 0.9 * 0.1 / (1 + 20 * 0.005 * 7 / 0.1)
tab4["prior_inactive_concentration_lam0.5"] = 0.5 * 0.005
tab4["prior_inactive_concentration_lam0.3"] = 0.3 * 0.005
v3["table4"] = tab4
# 식 15 와 일반 역함수
def lam_general(h, beta):
    beta = np.asarray(beta, float)
    B, S2 = beta.sum(), (beta**2).sum()
    return (1 - h) / (h * B - S2 / B)


v3["eq15_vs_general_symmetric"] = [dict(h=h, eq15=(1 - h) / (h * 8 - 1), general=float(lam_general(h, np.ones(8)))) for h in (0.2, 0.5, 0.9)]
beta2 = np.array([ratio_r(0.9, 8, 1)] + [1.0] * 7)  # DirMoE 형 두 수준 기저 (m=0.9, k=1, E=8)
floor = float((beta2**2).sum() / beta2.sum() ** 2)
lam15 = (1 - 0.5) / (0.5 * 8 - 1)
v3["two_level_floor_sum_m2"] = floor
v3["eq15_misuse"] = dict(
    h_target=0.5,
    lam_eq15=lam15,
    actual_E_H=float(H_formula(lam15, beta2)),
    actual_E_H_quad=dir_expect(lam15 * beta2, lambda p: (p**2).sum()),
    general_lam_for_h05=float(lam_general(0.5, beta2)),
)
OUT["V3_calibrators"] = v3

# ---------------------------------------------------------------- V4
def route(z, theta):
    x = z * theta
    return x / x.sum()


theta = np.array([0.9, 0.02, 0.01, 0.01, 0.02, 0.01, 0.02, 0.01])
e0 = np.eye(8)[0]
v4 = {"onehot_r": route(e0, theta).tolist()}
# 선택 그래디언트: d r_a / d z_j = -theta_j/theta_a (z 가 one-hot 일 때), 유한차분으로 확인
fd = []
for j in range(1, 8):
    h = 1e-7
    zp = e0.copy()
    zp[j] += h
    fd.append(dict(j=j, finite_diff=float((route(zp, theta)[0] - route(e0, theta)[0]) / h), formula=float(-theta[j] / theta[0])))
v4["grad_r_a_wrt_z_j"] = fd
v4["max_abs_fd_error"] = max(abs(x["finite_diff"] - x["formula"]) for x in fd)
m, E_, k_ = 0.9, 8, 1
v4["mean_ratio_inactive_over_active"] = ((1 - m) / (E_ - k_)) / m


def Ez(l, tau, n=200001):  # E[sigmoid((l+g)/tau)], g~Logistic: g=logit(u), u~U(0,1) 을 중점법으로 적분
    u = (np.arange(n) + 0.5) / n
    return float(expit((l + logit(u)) / tau).mean())


rows = []
for tau in (2.0, 1.0, 0.3):
    for l in (-3.9, -1.0, 0.0, 2.0):
        rows.append(dict(tau=tau, l=l, E_ztilde=Ez(l, tau), sigmoid_l=float(expit(l)), diff=Ez(l, tau) - float(expit(l))))
v4["Ez_vs_sigmoid"] = rows
# 초기: 표 4 의 편향 l = tau0*logit(k/E)  (tau0=2)
l0 = 2.0 * float(logit(1 / 8))
v4["init"] = dict(l0=l0, sum_E_z_tau2=8 * Ez(l0, 2.0), sum_sigmoid=8 * float(expit(l0)), target_k=1)
OUT["V4_router_algebra"] = v4

# ---------------------------------------------------------------- V5
def dber(p, q):
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


pi = 1 / 8
v5 = {"bernoulli_kl_second_order": [dict(p=p, exact=dber(p, pi), approx=(p - pi) ** 2 / (2 * pi * (1 - pi))) for p in (0.10, 0.125, 0.15, 0.2, 0.3)]}
rng = np.random.default_rng(1)
viol = 0
for _ in range(20000):  # 코시-슈바르츠 부등식 점검 (결정적 부등식, 추정 아님)
    p = rng.random(8)
    lhs = ((p - pi) ** 2).sum()
    rhs = (p.sum() - 1) ** 2 / 8
    viol += lhs < rhs - 1e-12
v5["cauchy_schwarz_violations_of_20000"] = int(viol)
v5["lam_sparsity_map"] = dict(E=8, k=1, factor_2E_pi_1mpi=2 * 8 * pi * (1 - pi), beta_z_for_lam_sparsity_001=0.01 * 2 * 8 * pi * (1 - pi))
OUT["V5_appendix_A1"] = v5

# ---------------------------------------------------------------- V6 표 2
T2 = {
    "Hash": [19.28, 45.45, 54.95, 29.68, 31.44, 63.06, 27.66, 38.79],
    "Lory": [20.31, 42.97, 49.54, 28.75, 32.35, 62.24, 27.75, 37.70],
    "SparseMixer-v2": [19.80, 46.72, 45.96, 30.24, 34.12, 62.89, 29.00, 38.39],
    "EC": [18.86, 42.97, 60.21, 29.14, 29.26, 61.92, 27.37, 38.53],
    "Switch MoE (reproduced)": [20.09, 44.23, 57.83, 29.68, 32.97, 63.55, 27.96, 39.47],
    "ReMoE": [20.22, 46.68, 54.16, 30.26, 35.94, 63.55, 29.38, 40.03],
    "DirMoE": [20.57, 46.20, 61.52, 29.93, 36.44, 63.75, 29.52, 41.13],
}
# ReMoE 논문(arXiv:2412.14711) 표 2 (같은 칸 순서). Dense 와 dMoE 포함
REMOE_T2 = {
    "Dense": [19.45, 43.35, 54.40, 28.61, 31.09, 61.97, 28.52, 38.20],
    "Hash": [19.28, 45.45, 54.95, 29.68, 31.44, 63.06, 27.66, 38.79],
    "Lory": [20.31, 42.97, 49.54, 28.75, 32.35, 62.24, 27.75, 37.70],
    "SparseMixer-v2": [19.80, 46.72, 45.96, 30.24, 34.12, 62.89, 29.00, 38.39],
    "EC": [18.86, 42.97, 60.21, 29.14, 29.26, 61.92, 27.37, 38.53],
    "dMoE": [20.05, 45.16, 57.83, 29.83, 32.97, 63.55, 28.33, 39.67],
    "ReMoE": [20.22, 46.68, 54.16, 30.26, 35.94, 63.55, 29.38, 40.03],
}
tasks = ["ARC-c", "ARC-e", "BoolQ", "HellaSwag", "LAMBADA", "PIQA", "RACE"]
v6 = {"avg_recompute": {k: dict(reported=v[7], recomputed=round(float(np.mean(v[:7])), 2), diff=round(float(np.mean(v[:7])) - v[7], 3)) for k, v in T2.items()}}
v6["row_identical_to_remoe_table2"] = {k: (T2[k] == REMOE_T2[k]) for k in ("Hash", "Lory", "SparseMixer-v2", "EC", "ReMoE")}
sw, dm = T2["Switch MoE (reproduced)"], REMOE_T2["dMoE"]
v6["switch_vs_remoe_dMoE"] = {t: dict(switch=sw[i], dMoE=dm[i], equal=sw[i] == dm[i]) for i, t in enumerate(tasks)}
v6["switch_cells_equal_to_dMoE"] = sum(sw[i] == dm[i] for i in range(7))
# 입도 점검: 보고값이 어떤 평가셋 크기 N 에서 정수 정답 수/N 의 반올림과 일치하는가
SIZES = {"ARC-c": [1172, 299], "ARC-e": [2376, 570], "BoolQ": [3270], "HellaSwag": [10042], "LAMBADA": [5153], "PIQA": [1838], "RACE": [3498, 1436, 4934]}


def fits(val, N):
    k = round(val * N / 100)
    return any(round(100 * kk / N, 2) == val for kk in (k - 1, k, k + 1))


gran = {}
for row, vals in {**{k: v for k, v in REMOE_T2.items() if k != "Dense"}, **{"DirMoE": T2["DirMoE"], "Switch MoE (reproduced)": T2["Switch MoE (reproduced)"]}}.items():
    gran[row] = {t: {str(N): fits(vals[i], N) for N in SIZES[t]} for i, t in enumerate(tasks)}
v6["granularity_fit"] = gran
# 입도 요약: 표준 크기(첫 번째 N)에서 맞는 칸 수 / 7
std = {t: SIZES[t][0] for t in tasks}
v6["granularity_summary_standard_N"] = {row: sum(fits(v[i], std[t]) for i, t in enumerate(tasks)) for row, v in {**{k: v for k, v in REMOE_T2.items() if k != "Dense"}, "DirMoE": T2["DirMoE"], "Switch MoE (reproduced)": T2["Switch MoE (reproduced)"]}.items()}
# RACE 는 두 후보 중 하나라도 맞으면 인정
def fits_any(t, val):
    return any(fits(val, N) for N in SIZES[t])


v6["granularity_summary_any_N"] = {row: sum(fits_any(t, v[i]) for i, t in enumerate(tasks)) for row, v in {**{k: v for k, v in REMOE_T2.items() if k != "Dense"}, "DirMoE": T2["DirMoE"], "Switch MoE (reproduced)": T2["Switch MoE (reproduced)"]}.items()}
# 표준오차
NSTD = {"ARC-c": 1172, "ARC-e": 2376, "BoolQ": 3270, "HellaSwag": 10042, "LAMBADA": 5153, "PIQA": 1838, "RACE": 3498}
n = np.array([NSTD[t] for t in tasks], float)
d = {}
for base in ("Switch MoE (reproduced)", "ReMoE", "EC", "Hash", "SparseMixer-v2", "Lory"):
    a, b = np.array(T2["DirMoE"][:7]) / 100, np.array(T2[base][:7]) / 100
    diff = float((a - b).mean() * 100)
    va, vb = a * (1 - a) / n, b * (1 - b) / n
    se0 = float(math.sqrt((va + vb).sum()) / 7 * 100)  # 짝짓지 않음(상관 0) 평균 차이 SE
    se5 = float(math.sqrt((va + vb - 2 * 0.5 * np.sqrt(va * vb)).sum()) / 7 * 100)  # 문항 정오 상관 0.5 가정
    z0 = diff / se0
    p0 = math.erfc(abs(z0) / math.sqrt(2))
    d[base] = dict(avg_diff=round(diff, 2), se_unpaired=round(se0, 2), z_unpaired=round(z0, 2), p_unpaired=p0, se_rho05=round(se5, 2), z_rho05=round(diff / se5, 2))
v6["avg_diff_vs_baselines"] = d
# Holm (6 비교, 짝짓지 않음 p)
ps = sorted((d[b]["p_unpaired"], b) for b in d)
holm = {}
for i, (p, b) in enumerate(ps):
    holm[b] = min(1.0, (len(ps) - i) * p)
v6["holm_adjusted_p_unpaired"] = holm
# 칸별 차이(DirMoE - Switch)와 개별 SE
cell = {}
for i, t in enumerate(tasks):
    a, b = T2["DirMoE"][i] / 100, sw[i] / 100
    se = math.sqrt(a * (1 - a) / n[i] + b * (1 - b) / n[i]) * 100
    cell[t] = dict(diff=round((a - b) * 100, 2), se_unpaired=round(se, 2), z=round((a - b) * 100 / se, 2))
v6["cell_diff_vs_switch"] = cell
v6["boolq_majority_class_pct"] = round(100 * 2033 / 3270, 2)  # BoolQ 검증 2033/3270 이 yes
v6["boolq_rows_vs_majority"] = {k: dict(boolq=v[2], below_majority=v[2] < 100 * 2033 / 3270) for k, v in T2.items()}
v6["boolq_share_of_avg_gain_vs_switch"] = round((T2["DirMoE"][2] - sw[2]) / 7 / (T2["DirMoE"][7] - sw[7]), 3)
v6["avg_gain_without_boolq_vs_switch"] = round(float(np.mean([T2["DirMoE"][i] - sw[i] for i in range(7) if i != 2])), 2)
v6["arc_c_chance_pct"] = 25.0
v6["ref_seed_sd_7B_pp_range_quantifying_variance"] = [0.21, 2.15]
OUT["V6_table2"] = v6

# ---------------------------------------------------------------- V7
v7 = {}
it_v, it_d = 431.5, 437.3
tp_v, tp_d = 138.2, 137.2
v7["iteration_time_ratio"] = it_d / it_v
v7["iteration_time_overhead_pct"] = 100 * (it_d / it_v - 1)
v7["throughput_ratio"] = tp_d / tp_v
v7["throughput_deficit_pct"] = 100 * (1 - tp_d / tp_v)
v7["tflops_times_time_ratio"] = (tp_d * it_d) / (tp_v * it_v)
v7["claim_less_than_1pct_holds_for"] = dict(iteration_time=bool(it_d / it_v - 1 < 0.01), throughput=bool(1 - tp_d / tp_v < 0.01))
v7["fig7a_read_avg_active_experts"] = 1.08  # 그림 7a 의 파랑 실선(눈으로 읽음, 오차 약 0.02)
v7["fig6c_zmean_read"] = {"lam_sparsity_0": 0.31, "0.001": 0.25, "0.01": 0.15}
v7["fig6c_sum_ztilde"] = {k: round(8 * v, 2) for k, v in v7["fig6c_zmean_read"].items()}
# 라우터 파라미터 (은닉 d=768 은 ReMoE 표 1 의 Small 설정에서 가정. DirMoE 논문은 은닉 크기를 적지 않음)
d_model, L, E = 768, 12, 8
v7["router_params_assume_d768"] = dict(topk_router=L * d_model * E, dirmoe_three_heads=3 * L * d_model * E, extra=2 * L * d_model * E, extra_pct_of_182M=100 * 2 * L * d_model * E / 182e6)
v7["backbone_185M_vs_182M_gap"] = 185e6 - 182e6
v7["tokens_per_step_ReMoE_batch512_ctx1024"] = 512 * 1024
v7["tokens_60k_steps_B"] = 60000 * 512 * 1024 / 1e9
v7["table3_global_batch_if_microbatch32_x_accum512"] = 32 * 512
OUT["V7_efficiency_params"] = v7

# ---------------------------------------------------------------- V8
f5 = ROOT / "analysis" / "fig5_reads.json"
if f5.exists():
    R = json.loads(f5.read_text())
    v8 = {}
    for model, layers in R.items():
        v8[model] = {}
        for layer, M in layers.items():
            M = np.array(M)
            Mn = M / M.sum(1, keepdims=True)  # 영역별 합이 1이 되게 정규화(읽기 편향 보정)
            load = Mn.mean(0)  # 영역 가중치를 같게 둔 전문가 부하
            v8[model][layer] = dict(
                domain_sums_raw=np.round(M.sum(1), 3).tolist(),
                load_equal_domain_weights=np.round(load, 3).tolist(),
                max_over_mean=round(float(load.max() / load.mean()), 3),
                min_over_mean=round(float(load.min() / load.mean()), 3),
                cv=round(float(load.std() / load.mean()), 3),
                zero_cells=int((M < 0.005).sum()),
                max_cell=round(float(Mn.max()), 3),
                mean_domain_entropy_over_log8=round(float(np.mean([-(r[r > 0] * np.log(r[r > 0])).sum() / math.log(8) for r in Mn])), 3),
            )
    OUT["V8_fig5_balance"] = v8

(ROOT / "analysis" / "dirmoe_checks_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
print("V1 max |quad-formula| =", OUT["V1_max_absdiff"])
print("V2 fprime matches paper:", OUT["V2_fprime_matches_paper"], OUT["V2_B2_gt_S2"], OUT["V2_limits"])
print("V3", json.dumps(OUT["V3_calibrators"], ensure_ascii=False, default=float)[:1800])
print("V4", json.dumps({k: v for k, v in OUT["V4_router_algebra"].items() if k != "Ez_vs_sigmoid"}, ensure_ascii=False, default=float))
print("V4 Ez", [(r["tau"], r["l"], round(r["E_ztilde"], 4), round(r["sigmoid_l"], 4)) for r in OUT["V4_router_algebra"]["Ez_vs_sigmoid"]])
print("V5", json.dumps(OUT["V5_appendix_A1"], default=float)[:900])
print("V6", json.dumps({k: v for k, v in OUT["V6_table2"].items() if k not in ("granularity_fit",)}, ensure_ascii=False, default=float))
print("V7", json.dumps(OUT["V7_efficiency_params"], default=float))
if "V8_fig5_balance" in OUT:
    print("V8", json.dumps(OUT["V8_fig5_balance"], default=float))
