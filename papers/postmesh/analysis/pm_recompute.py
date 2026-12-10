"""PostMesh(arXiv:2611.34319 v1) 논문 표 재계산, 식 유도 검산, 통계 점검.

입력은 논문 인쇄 표(표 1, 2, 5, 6, 7)와 식뿐이다. 객체별 결과, 생성 메시, 학습 코드는 공개되어 있지 않다.
그래서 표 사이의 항등식, 본문 서술의 산술, 보상 식의 상수, 손실의 기울기, VLM 선호율의 표본 오차를 계산한다.
모든 계산은 결정적이다(난수·재표집·학습 반복·모델 추론 없음). 구간은 해석식(Wilson, 이항, 정규)이다.

실행: python3 -I analysis/pm_recompute.py  (numpy, scipy, sympy)  -> analysis/pm_results.json
"""
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp
from scipy import stats

HERE = Path(__file__).resolve().parent
R = {}

# ---- 인쇄 표 ---------------------------------------------------------------------------------
# 표 1: TS QS DFF Frag CD HD ECD SI NME UVd Faces s/mesh, VLM 선호율(PostMesh 대 해당 방법)
COLS = ["TS", "QS", "DFF", "Frag", "CD", "HD", "ECD", "SI", "NME", "UVd", "Faces", "sec"]
UP = {"TS": True, "QS": True}  # 나머지는 낮을수록 좋음 (Faces, sec 제외)
T1 = {
    "FastMesh V4K": [0.559, 0.035, 0.990, 1.000, 3.247, 8.315, 5.736, 35.33, 79.43, 450.53, 12490, 26.98],
    "MeshAnything": [0.746, 0.756, 0.319, 0.317, 5.055, 15.624, 9.823, 11.07, 2.88, 166.74, 439, 68.73],
    "MeshAnything V2": [0.782, 0.776, 0.335, 0.620, 4.704, 14.496, 9.556, 12.35, 4.63, 121.55, 1045, 73.77],
    "Mesh Silksong": [0.708, 0.790, 0.090, 0.533, 2.981, 9.735, 5.654, 2.52, 1.88, 63.55, 2344, 471.84],
    "MeshFlow": [0.575, 0.466, 0.206, 0.743, 2.760, 6.169, 8.149, 3.43, 11.04, 84.26, 609, 2.17],
    "PostMesh": [0.706, 0.804, 0.121, 0.647, 2.697, 6.089, 8.123, 1.50, 4.78, 70.08, 728, 2.53],
}
VLM = {"FastMesh V4K": 0.925, "MeshAnything": 0.825, "MeshAnything V2": 0.725, "Mesh Silksong": 0.625, "MeshFlow": 0.800}
# 표 5 (같은 300개), 표 6 (루프 세분화 지표)
T5 = {
    "Dense input": [0.655, 0.711, 0.000, 0.083, 2.299, 5.615, 3.711, 95091, None],
    "QEM": [0.527, 0.321, 0.024, 0.083, 2.343, 6.132, 4.902, 611, 3.45],
    "Isotropic remeshing": [0.492, 0.169, 0.014, 0.083, 2.471, 7.845, 7.484, 1442, 10.24],
    "MeshFlow": [0.575, 0.466, 0.206, 0.743, 2.760, 6.169, 8.149, 609, 2.17],
    "PostMesh": [0.706, 0.804, 0.121, 0.647, 2.697, 6.089, 8.123, 728, 2.53],
}
T5_COLS = ["TS", "QS", "DFF", "Frag", "CD", "HD", "ECD", "Faces", "sec"]
T6 = {  # Flip, Self-int, Crease, NM edge, Charts
    "FastMesh V4K": [0.09, 35.33, 0.13, 79.43, 450.5],
    "MeshAnything": [1.83, 11.07, 2.31, 2.88, 166.7],
    "MeshAnything V2": [1.34, 12.35, 2.45, 4.63, 121.6],
    "Mesh Silksong": [0.77, 2.52, 0.66, 1.88, 63.6],
    "MeshFlow": [1.10, 3.43, 0.39, 11.04, 84.3],
    "PostMesh": [0.51, 1.50, 0.16, 4.78, 70.1],
}
# 표 2: 전체 설정의 절대값(200개)과 나머지 행의 변화량 [QS, TS, DFF, Frag]
T2_FULL = [0.746, 0.672, 0.111, 0.663]
T2 = {
    "-tess/sliv/val": [-0.201, -0.066, 0.033, -0.045],
    "-strips/tess": [-0.142, -0.044, 0.018, 0.047],
    "-silhouette": [-0.055, -0.020, -0.008, -0.025],
    "-depth": [-0.097, -0.033, 0.013, 0.035],
    "-tiny/stray": [-0.045, -0.011, 0.039, 0.017],
    "SFT only": [-0.206, -0.055, 0.091, 0.137],
    "RAFT": [-0.323, -0.099, 0.182, 0.205],
    "Flow-GRPO": [-0.298, -0.095, 0.102, 0.145],
}
N_TEST, N_ABL, N_VLM = 300, 200, 60


def r3(x):
    return None if x is None else round(float(x), 4)


# ---- 1. 표 사이의 합치성 ---------------------------------------------------------------------
sec1 = {}
rows = []
for m in ("MeshFlow", "PostMesh"):
    a = dict(zip(COLS, T1[m]))
    b = dict(zip(T5_COLS, T5[m]))
    mism = {k: (a[k], b[k]) for k in T5_COLS if abs(a[k] - b[k]) > 1e-9}
    rows.append({"method": m, "table1_vs_table5_mismatch": mism})
sec1["T1_vs_T5"] = rows
mx = 0.0
det = {}
for m in T1:
    si, nme, uv = T1[m][7], T1[m][8], T1[m][9]
    d = [abs(si - T6[m][1]), abs(nme - T6[m][3]), abs(uv - T6[m][4])]
    det[m] = [r3(x) for x in d]
    mx = max(mx, *d)
sec1["T1_vs_T6_max_abs_diff"] = r3(mx)  # UV는 표 6이 소수 한 자리 반올림
sec1["T1_vs_T6_detail"] = det
pm, mf = T6["PostMesh"], T6["MeshFlow"]
sec1["text_claims_ratio_PostMesh_over_MeshFlow"] = {
    "flip(0.51/1.10)": r3(pm[0] / mf[0]), "self_int(1.50/3.43)": r3(pm[1] / mf[1]),
    "crease(0.16/0.39)": r3(pm[2] / mf[2]), "NM_edge(4.78/11.04)": r3(pm[3] / mf[3]),
    "charts_dist(70.1 vs 84.3)": r3(pm[4] / mf[4]),
}
# 속도
sec1["speed"] = {
    "AR_over_PostMesh_range": [r3(26.98 / 2.53), r3(471.84 / 2.53)],
    "PostMesh_over_MeshFlow": r3(2.53 / 2.17),
    "PostMesh_extra_pct": r3((2.53 / 2.17 - 1) * 100),
    "sec_per_face_ms": {m: r3(T1[m][11] / T1[m][10] * 1000) for m in T1},
    "AR_token_cap": {"Silksong_51_of_300": r3(51 / 300), "MeshAnythingV2_82_of_300": r3(82 / 300)},
}
# 이긴 지표 수 (표 1의 10개 품질 지표, 방향 고려; Faces와 s/mesh 제외)
wins = {}
for base in ("FastMesh V4K", "MeshAnything", "MeshAnything V2", "Mesh Silksong", "MeshFlow"):
    w, l, t = [], [], []
    for i, c in enumerate(COLS[:10]):
        a, b = T1["PostMesh"][i], T1[base][i]
        better = a > b if c in UP else a < b
        (t if a == b else (w if better else l)).append(c)
    wins[base] = {"win": w, "lose": l, "n_win": len(w), "n_lose": len(l)}
sec1["wins_of_PostMesh_over_baseline_10_metrics"] = wins
R["table_consistency"] = sec1

# ---- 2. 보상 식 ------------------------------------------------------------------------------
lam = {"sil": Fraction(1, 5), "depth": Fraction(1, 5), "QS": Fraction(3, 20), "TS": Fraction(1, 10),
       "sliver": Fraction(1, 20), "val": Fraction(1, 20), "tiny": Fraction(1, 10), "stray": Fraction(1, 10),
       "dens": Fraction(3, 20)}
literal = sum(lam.values())
alt = literal - Fraction(1, 10)  # 0.1(t_n + t_stray)를 쌍 전체 0.1(각 0.05)로 읽을 때
R["reward_weights"] = {
    "literal_eq13_sum": str(literal), "literal_eq13_sum_float": float(literal),
    "if_pair_share_is_0.1_total_sum": str(alt),
    "note": "식 (13)을 인쇄된 그대로 읽으면 가중 합 1.10, tiny/stray 쌍을 합쳐 0.1(각 0.05)로 읽으면 1.00",
}
# 그림 4의 ω
w_r = 0.749
loser = [0.701, 0.673, 0.638, 0.538]
gaps = [w_r - x for x in loser]
omega = [g / max(gaps) for g in gaps]
R["fig4_omega"] = {"gaps": [r3(g) for g in gaps], "omega_recomputed": [r3(o) for o in omega],
                   "omega_printed": [0.23, 0.36, 0.53, 1.00],
                   "max_abs_diff": r3(max(abs(a - b) for a, b in zip(omega, [0.23, 0.36, 0.53, 1.00])))}
# 면 수 목표와 보상
c0, c1 = 4.60, 0.471


def rdens(F, Fref):
    Ft = math.exp(c0 + c1 * math.log(Fref))
    return Ft, max(0.0, min(1.0, 1 - abs(math.log2(F / Ft)) / 2.5))


ft, r_mf = rdens(609, 609)
_, r_pm = rdens(728, 609)
R["face_target"] = {
    "Ft_at_Fref_609": r3(ft), "ratio_Ft_over_609": r3(ft / 609),
    "rdens_at_609": r3(r_mf), "rdens_at_728(Fref=609)": r3(r_pm),
    "reward_gain_from_dens_term_(0.15x)": r3(0.15 * (r_pm - r_mf)),
    "band_factor_2^2.5": r3(2 ** 2.5),
    "Ft_for_Fref_in_100_1000_3000": {str(f): r3(math.exp(c0 + c1 * math.log(f))) for f in (100, 1000, 3000)},
    "fixed_point_Ft_equals_Fref": r3(math.exp(c0 / (1 - c1))),
    "note": "Fref8는 8개 표본 중앙값, 여기서는 표 1의 평균 면 수 609를 대용으로 썼다(대략값)",
}

# ---- 3. 손실 유도 (sympy) -------------------------------------------------------------------
beta, gam = sp.symbols("beta gamma", positive=True)
lw, rw = sp.symbols("l_w l_w_ref", real=True)
K = 3
ll = sp.symbols("l1:%d" % (K + 1), real=True)
rl = sp.symbols("r1:%d" % (K + 1), real=True)
om = sp.symbols("o1:%d" % (K + 1), positive=True)
sig = lambda x: 1 / (1 + sp.exp(-x))
phi = lambda d: sp.log(1 + sp.exp(beta * d / 2))
dj = [(lw - rw) - (ll[j] - rl[j]) for j in range(K)]
L = sum(om[j] * phi(dj[j]) for j in range(K)) / sum(om) + gam * lw
# (a) phi = softplus = -log sigmoid(-beta d / 2)
d = sp.symbols("d", real=True)
ident = sp.simplify(sp.log(1 + sp.exp(beta * d / 2)) - (-sp.log(sig(-beta * d / 2))))
# (b) 기울기: 기호 미분과 닫힌 식을 임의의 유리수 점 세 곳에서 비교(큰 simplify를 피함)
gw = sp.diff(L, lw)
gl = [sp.diff(L, ll[j]) for j in range(K)]
gw_expect = (beta / 2) * sum(om[j] * sig(beta * dj[j] / 2) for j in range(K)) / sum(om) + gam
gl_expect = [-(beta / 2) * om[j] * sig(beta * dj[j] / 2) / sum(om) for j in range(K)]
pts = [
    {beta: 2000, gam: 1, lw: 0.0011, rw: 0.0007, ll[0]: 0.0021, ll[1]: 0.0015, ll[2]: 0.0030, rl[0]: 0.0010, rl[1]: 0.0012, rl[2]: 0.0020, om[0]: 0.23, om[1]: 0.36, om[2]: 1.0},
    {beta: 500, gam: 0.5, lw: 0.2, rw: 0.1, ll[0]: 0.3, ll[1]: 0.25, ll[2]: 0.15, rl[0]: 0.2, rl[1]: 0.2, rl[2]: 0.3, om[0]: 1.0, om[1]: 1.0, om[2]: 1.0},
    {beta: 3, gam: 2, lw: -0.4, rw: 0.3, ll[0]: 0.5, ll[1]: -0.2, ll[2]: 0.1, rl[0]: 0.1, rl[1]: 0.7, rl[2]: -0.3, om[0]: 0.5, om[1]: 2.0, om[2]: 0.1},
]
err_w = max(abs(float((gw - gw_expect).subs(p_))) for p_ in pts)
err_l = max(abs(float((gl[j] - gl_expect[j]).subs(p_))) for p_ in pts for j in range(K))
err_anti = max(abs(float((gw - gam + sum(gl)).subs(p_))) for p_ in pts)
# (c) 초기(theta = ref, d_j = 0)
at0 = {lw: 0, rw: 0, **{ll[j]: 0 for j in range(K)}, **{rl[j]: 0 for j in range(K)}}
gw0 = sp.simplify(gw.subs(at0))
vals = {om[0]: 0.23, om[1]: 0.36, om[2]: 1.0}
gl0 = [sp.simplify(gl[j].subs(at0).subs(vals)) for j in range(K)]
# (e) 목록식(top-1 softmax) 대비 승자 기울기. d_j가 모두 d일 때
dd = sp.symbols("dd", real=True)
list_gw = (beta / 2) * (K * sp.exp(beta * dd / 2)) / (1 + K * sp.exp(beta * dd / 2))
# (f) RPO가 DPO 승자 기울기를 넘는 마진: (beta/2) sigmoid(beta d/2) = gamma -> d* = (2/beta) ln(2 gamma / (beta - 2 gamma))
b_val, g_val = 2000, 1.0
dstar_val = (2 / b_val) * math.log(2 * g_val / (b_val - 2 * g_val))
resid = float(((b_val / 2) * sig(b_val * dstar_val / 2) - g_val))
R["loss_derivation"] = {
    "phi_equals_neg_log_sigmoid": str(ident),
    "grad_winner_vs_closed_form_max_abs_err(3 points)": err_w,
    "grad_losers_vs_closed_form_max_abs_err(3 points)": err_l,
    "grad_winner_at_init": str(gw0),
    "grad_winner_at_init_value(beta=2000,gamma=1)": float(gw0.subs({beta: b_val, gam: g_val})),
    "grad_losers_at_init(omega=.23/.36/1, beta=2000)": [float(g.subs({beta: b_val, gam: g_val})) for g in gl0],
    "winner_minus_gamma_plus_losers_max_abs(3 points)": err_anti,
    "d_star_residual": resid,
    "pairwise_winner_grad_at_d0_over_beta": 0.25,
    "listwise_top1_winner_grad_at_d0_over_beta(K=3)": float((list_gw.subs(dd, 0) / beta)),
    "rpo_overtakes_dpo_margin_d_star(beta=2000,gamma=1)": r3(dstar_val),
    "rpo_share_of_winner_grad_at_init": r3(g_val / (b_val / 4 + g_val)),
    "interpretation": ("패자 수와 무관하게 승자 쪽 DPO 기울기는 가중 평균이라 최대 beta/2, 초기값 beta/4. "
                       "목록식 softmax는 K=3에서 초기 승자 기울기가 1.5배(3beta/8). RPO(gamma=1)는 초기 기울기의 약 0.2%이고 "
                       "마진 d가 -6.9e-3(오차 평균 제곱 단위)보다 더 내려가면 DPO를 넘는다."),
}

# ---- 4. 잡음 수준 분포 -------------------------------------------------------------------------
s, u = sp.symbols("s u", positive=True)
sigma = sp.symbols("sigma", positive=True)
sig_u = 3 * u / (1 + 2 * u)
u_of_sigma = sp.solve(sp.Eq(sigma, sig_u), u)[0]
pdf = sp.simplify(sp.diff(u_of_sigma, sigma))
R["noise_level"] = {
    "sigma_u_form": "sigma = s*u/(1+(s-1)*u) with s=3 (time shift)",
    "inverse_u_of_sigma": str(u_of_sigma),
    "pdf_sigma": str(pdf),
    "pdf_at_0": float(pdf.subs(sigma, 0)), "pdf_at_0.5": float(pdf.subs(sigma, sp.Rational(1, 2))),
    "pdf_at_1": float(pdf.subs(sigma, 1)),
    "median_sigma": float(sig_u.subs(u, sp.Rational(1, 2))),
    "P_sigma_gt_0.5": float(1 - u_of_sigma.subs(sigma, sp.Rational(1, 2))),
    "clamp": "[1e-3, 1]",
}

# ---- 5. 교차 주의 LoRA의 기울기가 0인가 (작은 고정 배열, 유한 차분) ------------------------------
rng = np.random.RandomState(0)


def attn_out(params, x, y, bv_on):
    Wq, Wk, Wv, Wo = params["Wq"], params["Wk"], params["Wv"], params["Wo"]
    q = x @ (Wq + params["Bq"] @ params["Aq"]).T + params["bq"]
    k = y @ (Wk + params["Bk"] @ params["Ak"]).T + params["bk"]
    v = y @ (Wv + params["Bv"] @ params["Av"]).T + (params["bv"] if bv_on else 0)
    sc = q @ k.T / np.sqrt(q.shape[1])
    p = np.exp(sc - sc.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    h = p @ v
    return h @ (Wo + params["Bo"] @ params["Ao"]).T + params["bo"]


def num_grad(params, key, x, y, G, bv_on):
    g = np.zeros_like(params[key])
    eps = 1e-6
    for idx in np.ndindex(*params[key].shape):
        old = params[key][idx]
        params[key][idx] = old + eps
        f1 = np.sum(attn_out(params, x, y, bv_on) * G)
        params[key][idx] = old - eps
        f2 = np.sum(attn_out(params, x, y, bv_on) * G)
        params[key][idx] = old
        g[idx] = (f1 - f2) / (2 * eps)
    return g


dim, r, n_tok = 4, 2, 3
base = {k: rng.randn(dim, dim) for k in ("Wq", "Wk", "Wv", "Wo")}
for nm in ("q", "k", "v", "o"):
    base["A" + nm] = rng.randn(r, dim)
    base["B" + nm] = rng.randn(dim, r) * 0.5
for nm in ("q", "k", "v", "o"):
    base["b" + nm] = rng.randn(dim)
x = rng.randn(n_tok, dim)
G = rng.randn(n_tok, dim)
y_zero = np.zeros((5, dim))      # 기하 모드: 조건 임베딩이 0 (공식 코드의 make_empty_visual_embeds, torch.zeros)
y_real = rng.randn(5, dim)
cross = {}
for label, y, bv_on in (("zero_cond_bv_nonzero", y_zero, True), ("zero_cond_bv_zero", y_zero, False),
                        ("real_cond", y_real, True)):
    cross[label] = {}
    for nm in ("q", "k", "v", "o"):
        gA = num_grad(base, "A" + nm, x, y, G, bv_on)
        gB = num_grad(base, "B" + nm, x, y, G, bv_on)
        cross[label][nm] = float(max(np.abs(gA).max(), np.abs(gB).max()))
R["cross_attn_lora_grad_max_abs"] = {
    "setup": "dim 4, rank 2, 3 query tokens, 5 key tokens, float64, 중앙 차분 eps 1e-6, 시드 0",
    **cross,
    "reading": "조건이 0이면 q, k, v LoRA의 기울기는 0이다. out_proj LoRA는 v의 편향이 0이 아니면 0이 아니다",
}

# ---- 6. 학습 비용 산술 -------------------------------------------------------------------------
samples = 2 * 1000 * 16
R["training_accounting"] = {
    "samples_generated": samples,
    "inputs_visited_per_round": 1000 * 4, "epochs_per_round": 4.0,
    "sampling_GPUh_at_batch1_2.17s": r3(samples * 2.17 / 3600), "sampling_GPUh_at_batch1_2.53s": r3(samples * 2.53 / 3600),
    "render_score_GPUh_0.135s": r3(samples * 0.135 / 3600),
    "paper_total_GPUh": 10,
    "implied_min_batch_speedup_for_10h": r3(samples * 2.17 / 3600 / 10),
    "note": "논문은 샘플링 배치 크기를 적지 않았다. 표의 s/mesh는 배치 1 기준이다.",
}
lora_modules = 16 * 6
d_, m_ = sp.symbols("d m", positive=True)
per_block = 32 * (4 * 2 * d_ + (d_ + m_ * d_) + (m_ * d_ + d_))
R["lora_params"] = {
    "modules_96_is_16_blocks_x_6": lora_modules == 96,
    "per_block_formula": str(sp.expand(per_block)), "total_formula_16_blocks": str(sp.expand(16 * per_block)),
    "example_d1024_m4": float(sp.expand(16 * per_block).subs({d_: 1024, m_: 4})),
    "note": "은닉 차원 d와 MLP 비율 m은 논문에 없다. 블록 16개와 모듈 6개는 96이라는 숫자에서 역산한 가정",
}

# ---- 7. 통계 -----------------------------------------------------------------------------------
def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


vlm = {}
pvals = []
names = list(VLM)
for nm in names:
    p = VLM[nm]
    k_obj = p * N_VLM       # 객체 점수(0, 0.5, 1)의 합
    lo60, hi60 = wilson(k_obj, N_VLM)
    lo120, hi120 = wilson(p * 120, 120)
    z60 = (p - 0.5) / math.sqrt(0.25 / N_VLM)
    z120 = (p - 0.5) / math.sqrt(0.25 / 120)
    p60 = 2 * (1 - stats.norm.cdf(abs(z60)))
    p120 = 2 * (1 - stats.norm.cdf(abs(z120)))
    # 이항 정확 검정(반점수는 올림·내림 두 경우)
    lo_k, hi_k = math.floor(k_obj), math.ceil(k_obj)
    bt = sorted(stats.binomtest(k, N_VLM, 0.5).pvalue for k in {lo_k, hi_k})
    vlm[nm] = {"rate": p, "objects_equiv_wins": r3(k_obj),
               "wilson95_object_n60": [r3(lo60), r3(hi60)], "wilson95_trial_n120": [r3(lo120), r3(hi120)],
               "z_vs_50pct_n60": r3(z60), "p_n60_normal": r3(p60), "p_n120_normal": r3(p120),
               "p_exact_binom_n60_range": [r3(bt[0]), r3(bt[-1])]}
    pvals.append(p60)
# Holm (n=60 정규 근사)
order = np.argsort(pvals)
holm = {}
m_ = len(pvals)
run = 0.0
for rank, idx in enumerate(order):
    adj = min(1.0, (m_ - rank) * pvals[idx])
    run = max(run, adj)
    holm[names[idx]] = r3(run)
for nm in names:
    vlm[nm]["p_holm_n60"] = holm[nm]
R["vlm_preference"] = vlm
R["vlm_preference_note"] = ("객체 60개, 각 객체는 두 순서의 평균(0, 0.5, 1). n=60은 객체 단위(군집을 존중, 반점수는 비율로 취급), "
                            "n=120은 순서 두 번을 독립으로 센 낙관적 구간. 두 순서가 같은 객체에서 강하게 일치하면 n=60 쪽이 맞다.")


def two_prop(p1, n1, p2, n2):
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = (p1 - p2) / se
    return {"diff": r3(p1 - p2), "se_unpaired": r3(se), "z": r3(z), "p_two_sided": r3(2 * (1 - stats.norm.cdf(abs(z))))}


R["frag_300"] = {
    "PostMesh_vs_MeshFlow": two_prop(0.647, 300, 0.743, 300),
    "PostMesh_vs_MeshAnythingV2": two_prop(0.647, 300, 0.620, 300),
    "PostMesh_vs_Silksong": two_prop(0.647, 300, 0.533, 300),
    "PostMesh_wilson95": [r3(x) for x in wilson(0.647 * 300, 300)],
    "note": "대응(같은 객체) 정보가 없어 무대응 z. 같은 객체의 대응이 양의 상관이면 실제 SE는 더 작다.",
}
se1 = math.sqrt(0.663 * 0.337 / N_ABL)
se_d = math.sqrt(2) * se1
R["table2_frag_noise"] = {
    "SE_single_proportion_n200": r3(se1), "SE_difference_uncorrelated": r3(se_d),
    "delta_over_SE_diff": {k: r3(v[3] / se_d) for k, v in T2.items()},
    "delta_QS_over_SE_note": "QS는 객체별 비율이라 SD 미상. 표 2의 QS 변화(-0.045 ~ -0.323)는 SD 0.3이면 SE_diff 0.03",
    "note": "각 행은 재학습 1회(시드 반복 없음)이고, 변화량의 재학습 변동은 포함되지 않았다. 아래 값은 표본 오차만.",
}
# QS 차이 0.014(PostMesh .804 대 Silksong .790): 유의하려면 객체별 SD가 얼마 이하여야 하나(무대응)
need_sd = 0.014 / (1.96 * math.sqrt(2 / N_TEST))
R["qs_vs_silksong"] = {"diff": 0.014, "max_per_object_SD_for_p05_unpaired": r3(need_sd),
                       "SE_diff_if_SD_0.3": r3(0.3 * math.sqrt(2 / N_TEST)), "SE_diff_if_SD_0.4": r3(0.4 * math.sqrt(2 / N_TEST))}
# 부록 D: 200개 중 156개가 더 가깝다(동률 5개)
R["component_count_sign_test"] = {"closer_156_of_195_nonties": r3(156 / 195),
                                  "p_binom_two_sided": float(stats.binomtest(156, 195, 0.5).pvalue)}
# 표 2의 절대값 환산(표 1의 300개 값과 집합이 다르므로 참고용)
abs_ablation = {k: [r3(a + b) for a, b in zip(T2_FULL, v)] for k, v in T2.items()}
R["table2_absolute_values"] = {"full": T2_FULL, "rows": abs_ablation,
                               "MeshFlow_QS_on_300_(other_set)": 0.466, "MeshFlow_TS_on_300": 0.575,
                               "rows_below_MeshFlow_QS": [k for k, v in abs_ablation.items() if v[0] < 0.466],
                               "caveat": "표 2는 200개 별도 집합, 기반 MeshFlow 행이 없다. 300개 집합의 0.466과는 직접 비교할 수 없다."}
# ECD와 면 수 (표 1, 6개 방법)
faces = np.array([T1[m][10] for m in T1], dtype=float)
ecd = np.array([T1[m][6] for m in T1])
rho = stats.spearmanr(np.log(faces), ecd)
R["ecd_vs_faces"] = {"spearman_rho": r3(rho.statistic), "p": r3(rho.pvalue), "n_methods": 6,
                     "reading": "탐색적. 면이 많을수록 ECD가 낮다는 저자 추측과 방향이 같다"}
# 어디까지가 보상과 겹치는가 (표 1 개선량 상대비)
imp = {}
for i, c in enumerate(COLS[:10]):
    a, b = T1["PostMesh"][i], T1["MeshFlow"][i]
    imp[c] = r3((a - b) / b * 100)
R["postmesh_vs_meshflow_relative_change_pct"] = imp

(HERE / "pm_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", HERE / "pm_results.json")
for k in ("reward_weights", "fig4_omega", "face_target", "noise_level", "cross_attn_lora_grad_max_abs"):
    print(k, json.dumps(R[k], ensure_ascii=False)[:600])
