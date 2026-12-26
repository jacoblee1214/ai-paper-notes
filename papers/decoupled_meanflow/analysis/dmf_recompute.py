"""Decoupled MeanFlow (arXiv:2510.24474) 인쇄된 표와 식의 재계산 (CPU, 수 초, numpy/scipy/sympy만).

모델 학습·추론·표본 추출·몬테카를로는 없습니다. 닫힌 식, 구적(quadrature), 표 산술만 합니다.
결과: dmf_recompute_results.json
"""
import json
import math
import os

import numpy as np
import sympy as sp
from scipy import integrate, stats
from scipy.special import expit, logit, ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}


def r4(x, n=4):
    return None if x is None else float(np.round(x, n))


# ---------------------------------------------------------------- S1 파라미터·FLOPs (표 6)
def dit_params(D, L, p, C=4, learn_sigma=False, mlp=4.0, nclass=1000, extra_r_embed=False):
    out_c = 2 * C if learn_sigma else C
    blk = (6 * D * D + 6 * D) + (3 * D * D + 3 * D) + (D * D + D) + (D * int(mlp * D) + int(mlp * D)) + (int(mlp * D) * D + D)
    emb_t = (256 * D + D) + (D * D + D)
    emb_y = (nclass + 1) * D
    patch = p * p * C * D + D
    fin = (D * 2 * D + 2 * D) + (D * p * p * out_c + p * p * out_c)
    total = L * blk + emb_t + emb_y + patch + fin
    if extra_r_embed:
        total += emb_t
    return total


def dit_macs(D, L, p, N, C=4, learn_sigma=False, mlp=4.0):
    out_c = 2 * C if learn_sigma else C
    per_tok_layer = (3 * D * D + D * D + 2 * mlp * D * D) + 2 * N * D
    per_tok = L * per_tok_layer + p * p * C * D + D * p * p * out_c
    cond = L * 6 * D * D + 2 * D * D + 256 * D + D * D  # adaLN, final adaLN, t-embedder (샘플당 한 번)
    return N * per_tok + cond


cfgs = {
    "B/2-256": dict(D=768, L=12, p=2, N=256, paper_params=130, paper_flops=23.1),
    "L/2-256": dict(D=1024, L=24, p=2, N=256, paper_params=458, paper_flops=80.7),
    "XL/2-256": dict(D=1152, L=28, p=2, N=256, paper_params=675, paper_flops=118.6),
    "XL/2-512": dict(D=1152, L=28, p=2, N=1024, paper_params=675, paper_flops=524.6),
}
s1 = {}
for k, c in cfgs.items():
    pr = dit_params(c["D"], c["L"], c["p"])
    pr_ls = dit_params(c["D"], c["L"], c["p"], learn_sigma=True)
    pr_mf = dit_params(c["D"], c["L"], c["p"], extra_r_embed=True)
    mac = dit_macs(c["D"], c["L"], c["p"], c["N"]) / 1e9
    s1[k] = dict(
        params_M_no_sigma=r4(pr / 1e6, 2), params_M_learn_sigma=r4(pr_ls / 1e6, 2), params_M_with_extra_r_embedder=r4(pr_mf / 1e6, 2),
        extra_r_embedder_M=r4((pr_mf - pr) / 1e6, 3), paper_params_M=c["paper_params"], macs_G=r4(mac, 2), paper_flops_G=c["paper_flops"],
        macs_rel_err_pct=r4(100 * (mac - c["paper_flops"]) / c["paper_flops"], 2),
    )
# 디코더 블록 수와 비율 (표 6의 DMF depth)
s1["decoder_blocks"] = {
    "B/2": dict(L=12, d=8, dec=4, frac=r4(4 / 12)), "L/2": dict(L=24, d=18, dec=6, frac=r4(6 / 24)), "XL/2": dict(L=28, d=20, dec=8, frac=r4(8 / 28)),
    "XL/2_w/o_FT_Fig3": dict(L=28, d=22, dec=6, frac=r4(6 / 28)),
}
# 디코더 블록 파라미터 몫 (블록당 18D^2+15D, 임베더 제외)
D = 1152
blk = 18 * D * D + 15 * D
s1["decoder_param_share_XL_d20"] = r4(8 * blk / dit_params(1152, 28, 2), 4)
OUT["S1_params_flops"] = s1

# ---------------------------------------------------------------- S2 인쇄된 표의 상대 차이와 잡음 가정
def cmp_pair(name, a, b, covs=(0.01, 0.02)):
    """a: 비교 대상(인쇄값), b: DMF(인쇄값). 낮을수록 좋음. 상대 개선율, 학습 시드 변동계수(CoV) 가정 아래 z."""
    rel = (a - b) / a
    res = dict(name=name, base=a, dmf=b, rel_gain_pct=r4(100 * rel, 2))
    for cv in covs:
        sd = cv * math.sqrt(a * a + b * b)
        z = (a - b) / sd
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        res[f"z_cov{int(cv*100)}"] = r4(z, 2)
        res[f"p_cov{int(cv*100)}"] = float(f"{p:.3g}")
    res["breakeven_cov_pct"] = r4(100 * abs(a - b) / (1.96 * math.sqrt(a * a + b * b)), 2)
    return res


t2 = [
    cmp_pair("T2 B/2 1-NFE: MF 240ep vs DMF 200ep", 6.17, 6.08),
    cmp_pair("T2 B/2 1-NFE: MF 240ep vs DMF 240ep", 6.17, 5.63),
    cmp_pair("T2 L/2 1-NFE: MF 240ep vs DMF 200ep", 3.84, 3.45),
    cmp_pair("T2 L/2 1-NFE: MF 240ep vs DMF 240ep", 3.84, 3.24),
    cmp_pair("T2 XL/2 1-NFE: MF 240ep vs DMF 200ep", 3.43, 3.02),
    cmp_pair("T2 XL/2 1-NFE: MF 240ep vs DMF 240ep", 3.43, 2.83),
    cmp_pair("T2 XL/2 2-NFE: MF 240ep vs DMF 240ep", 2.93, 2.56),
]
t1_no_mg = [  # 1-step FID, MG 없음, REPA 없음 (표 1)
    cmp_pair("T1 1-step MF-L/2 vs DMF d=12", 20.6, 21.9),
    cmp_pair("T1 1-step MF-L/2 vs DMF d=16", 20.6, 20.1),
    cmp_pair("T1 1-step MF-L/2 vs DMF d=18", 20.6, 19.3),
    cmp_pair("T1 1-step MF-L/2 vs DMF d=20", 20.6, 19.5),
]
t1_rest = [
    cmp_pair("T1 1-step MG: MF vs DMF d=18", 5.27, 4.53),
    cmp_pair("T1 2-step MG: MF vs DMF d=18", 4.09, 3.58),
    cmp_pair("T1 1-step REPA: MF vs DMF d=18", 15.8, 14.2),
    cmp_pair("T1 2-step REPA: MF vs DMF d=18", 12.6, 11.8),
    cmp_pair("T1 1-step MG+REPA: MF vs DMF d=18", 3.65, 3.10),
    cmp_pair("T1 2-step MG+REPA: MF vs DMF d=18", 2.63, 2.51),
]
t5 = [  # 표 5: 시간 제안 분포(1-step FID). 기준은 (-0.4,-0.4)
    cmp_pair("T5 (-0.4,-0.4) vs (0.4,-0.4)", 20.3, 19.7),
    cmp_pair("T5 (0.4,-0.4) vs (0.4,-0.8)", 19.7, 19.6),
    cmp_pair("T5 (0.4,-0.8) vs (0.4,-1.2)", 19.6, 19.3),
    cmp_pair("T5 (-0.4,-0.4) vs (0.4,-1.2)", 20.3, 19.3),
]
t1_depth = [  # 표 1 DMF 깊이 비교 (최저 d=18 기준)
    cmp_pair("T1 DMF d=16 vs d=18", 20.1, 19.3),
    cmp_pair("T1 DMF d=20 vs d=18", 19.5, 19.3),
    cmp_pair("T1 DMF d=12 vs d=18", 21.9, 19.3),
]
t8 = [  # 표 8(256, 200K): 1-step FID 기준 인접 설정 비교
    cmp_pair("T8 d=22 omega .5 vs .6 (200K)", 2.91, 2.60),
    cmp_pair("T8 d=22 vs d=20 at omega .6 (200K)", 2.60, 2.46),
    cmp_pair("T8 d=20 proposal (-.4,-.4) vs (.4,-1.2) at omega .6 (200K)", 2.46, 2.25),
    cmp_pair("T8 d=20 (.4,-1.2) 200K vs 400K", 2.25, 2.16),
]
t34 = [  # 표 3, 4: 가장 가까운 비교 대상
    cmp_pair("T4 4-NFE DMF-XL/2+ 1.68 vs AYF-S* 1.70 (280M)", 1.70, 1.68),
    cmp_pair("T4 2-NFE DMF 1.75 vs sCD-XXL 1.88 (1.5B)", 1.88, 1.75),
    cmp_pair("T4 1-NFE DMF 2.12 vs sCD-XXL 2.28 (1.5B)", 2.28, 2.12),
    cmp_pair("T3 1-NFE DMF 2.16 vs StyleGAN-XL 2.30", 2.30, 2.16),
    cmp_pair("T3 2-NFE DMF 1.64 vs MF-XL/2+ 2.20 (1000ep)", 2.20, 1.64),
    cmp_pair("T3 4-NFE DMF 1.51 vs SiT-XL/2+REPA 1.37 (434 NFE)", 1.37, 1.51),
]
# 마지막 줄은 DMF가 나쁜 쪽이라 z 부호가 음수
OUT["S2_tables"] = dict(table2=t2, table1_nomg=t1_no_mg, table1_other=t1_rest, table1_depth=t1_depth, table5=t5, table8=t8, tables34=t34,
                        assumption="학습 시드 FID 변동계수(CoV) 1%와 2%를 가정(meanflow 분석과 같은 가정, 외부 요약 기반, 이 논문 자료로는 확인 불가). 두 실행 차의 SD = CoV*sqrt(f1^2+f2^2).")

# 본문 3.10 대 표 2 2.83 불일치와 표 1/표 5 상호 점검
OUT["S2_text_checks"] = dict(
    text_claim_xl_1step=3.10, table2_xl_1step_240ep=2.83, table1_L2_mg_repa_dmf=3.10,
    table5_row4_equals_table1_d18_nomg=dict(table5=(19.3, 79.0, 531.6), table1_d18=(19.3, 79.0, 531.6)),
    table5_first_row_vs_table1_MF=dict(table5_dmf_with_MF_proposal=20.3, table1_MF=20.6, gain_pct=r4(100 * (20.6 - 20.3) / 20.6, 2)),
    table2_L_params_vs_table6=dict(table2=459, table6=458),
    note_time_proposal_text="부록 A.2 본문은 (0.4,1.2), 표 5 캡션·표 6은 (0.4,-1.2)",
)

# ---------------------------------------------------------------- S3 NFE 계산 (표 3, 4, 7)
def heun_nfe(steps):
    return steps + (steps - 1)  # fm_euler_sampler(heun=True): 스텝마다 1회 + 마지막 제외 보정 1회


nfe = {}
for name, steps, frac in [("Heun128 [0,0.7] (256)", 128, 0.7), ("Heun128 [0,0.8] (512)", 128, 0.8)]:
    ev = heun_nfe(steps)
    nfe[name] = dict(model_evals=ev, cfg_doubled_nfe_approx=r4(ev * (1 + frac), 1))
nfe["SDE250 [0,0.7]"] = dict(model_evals=250, approx=r4(250 * 1.7, 1), paper=425)
nfe["SDE250 [0,0.8]"] = dict(model_evals=250, approx=r4(250 * 1.8, 1), paper=449)
nfe["SDE250 [0,1.0]"] = dict(model_evals=250, approx=500, paper=500)
nfe["ratio_256"] = dict(baseline_nfe=434, dmf_nfe=4, ratio=r4(434 / 4, 2), claim="over 100x")
nfe["ratio_512"] = dict(baseline_nfe=460, dmf_nfe=4, ratio=r4(460 / 4, 2))
nfe["gflops_256"] = dict(baseline_tflops=r4(434 * 118.6 / 1000, 2), dmf_4step_gflops=r4(4 * 118.6, 1), dmf_1step_gflops=118.6)
OUT["S3_nfe"] = nfe

# ---------------------------------------------------------------- S4 적응형 Cauchy 손실 (식 5, 6, 8, 9)와 코드의 log_lv_loss
phi, L, eps, c = sp.symbols("phi L epsilon c", positive=True)
paper = sp.log(sp.exp(-phi) * L + 1) + phi / 2  # 식 6 (L = ||.||^2)
dphi = sp.diff(paper, phi)
phi_star = sp.solve(sp.Eq(dphi, 0), phi)
paper_opt_value = sp.simplify(paper.subs(phi, sp.log(L)))
code_lv = sp.symbols("lv", real=True)
code = sp.log(sp.exp(-code_lv) * L + eps) + code_lv  # loss.py log_lv_loss
code_simplified = sp.simplify(sp.expand_log(code, force=True))
dcode = sp.simplify(sp.diff(code, code_lv))
gauss = sp.exp(-code_lv) * L / 2 + code_lv / 2  # 식 8 (EDM2식 가우시안)
gauss_star = sp.solve(sp.Eq(sp.diff(gauss, code_lv), 0), code_lv)
s4 = dict(
    paper_eq6_phi_star=[str(s) for s in phi_star],
    paper_eq6_value_at_phi_star=str(paper_opt_value),
    paper_eq6_grad_wrt_theta_at_phi_star="(1/2) * dL/dtheta / L  (=> 0.5*d log L)",
    gauss_eq8_u_star=[str(s) for s in gauss_star],
    code_dloss_dlv=str(dcode),
    code_loss_equals="log(L + epsilon*exp(lv))  (sympy 단순화: " + str(code_simplified) + ")",
)
# 수치: 코드식은 lv에 대해 엄격 증가 -> 하한 log(m) (lv -> -inf), 논문식은 lv=log L에서 최소
grid = np.linspace(-30, 10, 4001)
eps_c = 0.01
tab = []
for m in [1e-3, 1e-2, 1e-1, 1.0, 10.0]:
    f_code = np.log(np.exp(-grid) * m + eps_c) + grid
    f_paper = np.log(np.exp(-grid) * m + 1) + grid / 2
    tab.append(dict(m=m, code_argmin_lv=r4(grid[np.argmin(f_code)], 2), code_min=r4(f_code.min(), 4), code_limit_log_m=r4(math.log(m), 4),
                    code_is_monotone_increasing=bool(np.all(np.diff(np.log(m + eps_c * np.exp(grid))) > 0)),
                    paper_argmin_phi=r4(grid[np.argmin(f_paper)], 2), paper_log_m=r4(math.log(m), 4)))
s4["numeric_check_grid_lv_-30_to_10"] = tab
# 유효 가중치 w = dLoss/dm 비교: 논문식(최적 phi) 1/(2m), 코드식 1/(m+eps*e^lv)
ms = np.array([1e-3, 1e-2, 1e-1, 1.0, 10.0])
s4["effective_weight_dLoss_dm"] = dict(
    m=ms.tolist(),
    paper_at_optimum=(1 / (2 * ms)).round(4).tolist(),
    code_lv_neg20=(1 / (ms + eps_c * np.exp(-20))).round(4).tolist(),
    code_lv_0=(1 / (ms + eps_c)).round(4).tolist(),
    eq5_logLc_c_0p01=(1 / (ms + 0.01)).round(4).tolist(),
)
# 합 대 평균: ||.||^2 = D*m, D=4*32*32=4096. 식 6의 phi와 코드 lv의 관계: phi' = phi - log D
s4["sum_vs_mean_shift"] = dict(D=4096, log_D=r4(math.log(4096), 4),
                               note="식 6의 e^{-phi}||.||^2 = e^{-(phi-logD)} m 이므로 phi' = phi - log D. 같은 최적점 log 구조이지만 코드는 +1 대신 +0.01, phi/2 대신 lv")
OUT["S4_loss"] = s4

# ---------------------------------------------------------------- S5 시간 제안 분포 (부록 A.2)
def ln_pdf(z, mu):
    zl = logit(z)
    return np.exp(-0.5 * (zl - mu) ** 2) / np.sqrt(2 * np.pi) / (z * (1 - z))


def ln_cdf(z, mu):
    return ndtr(logit(z) - mu)


def f_max(z, m1, m2):
    return ln_pdf(z, m1) * ln_cdf(z, m2) + ln_pdf(z, m2) * ln_cdf(z, m1)


def f_min(z, m1, m2):
    return ln_pdf(z, m1) * (1 - ln_cdf(z, m2)) + ln_pdf(z, m2) * (1 - ln_cdf(z, m1))


zs = np.linspace(1e-6, 1 - 1e-6, 400001)
s5 = {}
for (m1, m2) in [(-0.4, -0.4), (0.4, -0.4), (0.4, -0.8), (0.4, -1.2)]:
    fm_, fn_ = f_max(zs, m1, m2), f_min(zs, m1, m2)
    I_max, I_min = np.trapz(fm_, zs), np.trapz(fn_, zs)
    # 닫힌 식 vs CDF 수치 미분 점검
    Fmax = ln_cdf(zs, m1) * ln_cdf(zs, m2)
    Fmin = 1 - (1 - ln_cdf(zs, m1)) * (1 - ln_cdf(zs, m2))
    dF = np.gradient(Fmax, zs)
    dG = np.gradient(Fmin, zs)
    mid = (zs > 0.02) & (zs < 0.98)
    err_max = float(np.max(np.abs(dF[mid] - fm_[mid]) / (fm_[mid] + 1e-9)))
    err_min = float(np.max(np.abs(dG[mid] - fn_[mid]) / (fn_[mid] + 1e-9)))
    Et, Er = np.trapz(zs * fm_, zs), np.trapz(zs * fn_, zs)

    def prob_r_lt(a):
        return float(np.interp(a, zs, Fmin))

    def prob_t_gt(a):
        return float(1 - np.interp(a, zs, Fmax))

    # t-r 분포: 독립 X1,X2에서 |X1-X2|. 이중 적분 대신 격자 합
    g = np.linspace(1e-4, 1 - 1e-4, 4001)
    p1 = ln_pdf(g, m1)
    p2 = ln_pdf(g, m2)
    w1 = p1 / p1.sum()
    w2 = p2 / p2.sum()
    d = np.abs(g[:, None] - g[None, :])
    joint = w1[:, None] * w2[None, :]
    P_gap_lt = {str(a): r4(float(joint[d < a].sum()), 4) for a in (0.05, 0.1, 0.2)}
    E_gap = float((joint * d).sum())
    s5[f"({m1},{m2})"] = dict(
        integral_f_max=r4(I_max, 6), integral_f_min=r4(I_min, 6), max_rel_err_density_vs_cdf_derivative=(float(f"{max(err_max, err_min):.2e}")),
        E_t=r4(Et), E_r=r4(Er), E_t_minus_r=r4(Et - Er), E_abs_X1_minus_X2_grid=r4(E_gap),
        P_r_lt_0p05=r4(prob_r_lt(0.05)), P_r_lt_0p1=r4(prob_r_lt(0.1)), P_r_lt_0p25=r4(prob_r_lt(0.25)), P_t_gt_0p9=r4(prob_t_gt(0.9)),
        P_gap_lt=P_gap_lt,
    )
s5["table5_fid_1step"] = {"(-0.4,-0.4)": 20.3, "(0.4,-0.4)": 19.7, "(0.4,-0.8)": 19.6, "(0.4,-1.2)": 19.3}
keys = ["(-0.4,-0.4)", "(0.4,-0.4)", "(0.4,-0.8)", "(0.4,-1.2)"]
fid_vals = [20.3, 19.7, 19.6, 19.3]
s5["spearman_vs_fid"] = {
    f: r4(stats.spearmanr([s5[k][f] for k in keys], fid_vals).statistic, 3)
    for f in ("E_r", "E_t", "E_t_minus_r", "P_r_lt_0p05", "P_r_lt_0p1", "P_r_lt_0p25")
}
s5["spearman_note"] = "점 4개(FID 하나씩, 단일 실행)라 방향 확인용. 표 5는 mu1과 mu2를 함께 바꿔서 t의 분포도 같이 변한다(E_t 0.53 -> 0.60-0.64)."
OUT["S5_time_proposal"] = s5

# ---------------------------------------------------------------- S6 샘플러 식 (식 7, 부록 C)과 CTM-gamma의 잡음 분산
gam, r = sp.symbols("gamma r", positive=True)
s_paper = (1 - gam) * r / (1 - gam * r)
alpha_ratio_paper = sp.simplify((1 - r) / (1 - s_paper))
fresh_paper = sp.simplify(r - s_paper * alpha_ratio_paper)
carried_paper = sp.simplify(s_paper * alpha_ratio_paper)
ident_s = sp.simplify(s_paper / (1 - s_paper) - (1 - gam) * r / (1 - r))
m_paper_sym = sp.sqrt(sp.simplify(carried_paper ** 2 + fresh_paper ** 2)) / r
s6 = dict(
    paper_s_over_1ms_identity_residual=str(ident_s),
    paper_alpha_ratio=str(alpha_ratio_paper),
    paper_fresh_noise_coeff=str(fresh_paper),
    paper_carried_noise_coeff=str(carried_paper),
    paper_noise_std_ratio_to_target=str(sp.simplify(m_paper_sym)),
    claim_restart_gamma1_s=str(s_paper.subs(gam, 1)), claim_euler_gamma0_s=str(sp.simplify(s_paper.subs(gam, 0))),
)


def m_paper(g):
    return math.sqrt((1 - g) ** 2 + g ** 2)


def m_code(g, rr):
    s = rr * math.sqrt(1 - g ** 2)
    a = (1 - rr) / (1 - s)
    carried = s * a
    fresh = 1 - a
    return math.sqrt(carried ** 2 + fresh ** 2) / rr


T9 = {0.00: (1.51, 60.0, 280.1), 0.01: (1.75, 55.8, 283.2), 0.02: (2.12, 53.8, 283.1), 0.04: (3.12, 55.7, 274.0), 0.10: (7.79, 93.8, 219.3),
      0.50: (31.7, 335.5, 83.3), 0.90: (5.55, 61.6, 291.6), 0.96: (3.03, 47.9, 326.8), 0.98: (2.39, 50.0, 328.0), 0.99: (2.17, 52.8, 326.6), 1.00: (1.99, 56.8, 322.7)}
# 표 9 열 순서: FID, FD_DINOv2, IS (본문의 gamma=0.96 FDD 47.9, gamma=0.98 IS 328.0과 일치 확인)
rows = []
gs = sorted(T9)
for g in gs:
    mp = m_paper(g)
    mc = np.mean([m_code(g, rr) for rr in (0.75, 0.5, 0.25)])
    rows.append(dict(gamma=g, fid=T9[g][0], m_paper=r4(mp, 4), m_code_mean_over_steps=r4(float(mc), 4), deficit_paper_pct=r4(100 * (1 - mp), 2), deficit_code_pct=r4(100 * (1 - mc), 2)))
s6["table9_fid_vs_noise_deficit"] = rows
fids = np.array([x["fid"] for x in rows])
defp = np.array([x["deficit_paper_pct"] for x in rows])
defc = np.array([x["deficit_code_pct"] for x in rows])
s6["spearman_fid_vs_deficit_paper"] = r4(stats.spearmanr(fids, defp).statistic, 3)
s6["spearman_fid_vs_deficit_code"] = r4(stats.spearmanr(fids, defc).statistic, 3)
# gamma <-> 1-gamma 대칭 쌍 (논문식 결함은 정확히 대칭)
pairs = [(0.01, 0.99), (0.02, 0.98), (0.04, 0.96), (0.10, 0.90)]
s6["symmetric_pairs_paper_form_same_deficit"] = [dict(g=a, g_mirror=b, deficit_pct=r4(100 * (1 - m_paper(a)), 3), fid=T9[a][0], fid_mirror=T9[b][0]) for a, b in pairs]
OUT["S6_samplers"] = s6

# ---------------------------------------------------------------- S7 모델 가이던스와 CFG 대응 (식 4, 부록 식 10)
w = sp.symbols("omega")
vt, vu, vc = sp.symbols("v_t v_u v_c")
vc_sol = sp.solve(sp.Eq(vc, vt + w * (vc - vu)), vc)[0]
s_cfg = sp.simplify((vc_sol - vu) / (vt - vu))
OUT["S7_model_guidance"] = dict(
    fixed_point_v_cond=str(sp.simplify(vc_sol)), equals_uncond_plus_scale_times=str(s_cfg),
    omega_to_cfg_scale={str(o): r4(1 / (1 - o), 3) for o in (0.5, 0.55, 0.6)},
    note="omega=0.5 -> CFG 2.0, omega=0.6 -> CFG 2.5. 식 10의 v(x,t,y)는 학습된 u(x,t,t,y) 자신이므로 부트스트랩 목표",
)

# ---------------------------------------------------------------- S8 훈련 계산량 (표 2 주장 "DMF가 MF보다 FLOPs가 적다")
def train_flops_dmf(ep_fm, ep_ft, c_ft):
    return 3.0 * ep_fm + c_ft * ep_ft  # 단위: 순전파 F x 에폭 (F = 샘플당 순전파)


s8 = dict(unit="forward-F per sample x epoch", fm_step_cost_F=3.0,
          note="논문은 FLOPs 계산식을 적지 않음(그림 4 가로축 단위 없음). 아래는 비용 모델에 따른 손익분기.")
# DMF 미세조정 한 스텝(샘플당): FM 가지 3F + MG 순전파 2F, MF 가지 MG 2F + JVP 순전파 j*F + 역전파 2F  (코드의 loss.py 읽기)
bk = []
for j in (2.0, 2.5, 3.0):
    c_dmf = (3 + 2) + (2 + j + 2)
    # MF 기준선: 한 스텝 비용을 c_mf (순전파 단위)로 둔다. 손익분기 c_mf*
    for ep_ft in (40, 80):
        total = train_flops_dmf(160, ep_ft, c_dmf)
        mf_epochs = 240
        c_break = total / mf_epochs
        bk.append(dict(jvp_forward_cost_F=j, dmf_ft_step_cost_F=c_dmf, dmf_total_epochs_ft=ep_ft, dmf_total=total, mf_breakeven_step_cost_F=r4(c_break, 2),
                       mf_breakeven_over_fm_cost=r4(c_break / 3, 2)))
s8["breakeven"] = bk
s8["reading"] = "DMF 총량이 MF보다 작으려면 MF의 한 스텝이 순수 FM의 (표의 마지막 열)배보다 비싸야 한다. MeanFlow 논문의 JVP 오버헤드는 약 16%(`meanflow` 분석), 목표 CFG 순전파 추가는 추정 +67%이므로 두 조합이면 약 1.9배."
s8["meanflow_step_cost_over_fm_est"] = dict(jvp_only=1.16, jvp_plus_cfg_target=r4(1.16 * 1.67, 2))
s8["xl_plus_total"] = dict(fm_epochs_repa=800, ft_epochs=80, mf_plus_epochs=1000, note="DMF-XL/2+의 플로 모델 800에폭은 공식 REPA 체크포인트 재사용(부록 E). MF-XL/2+ 1000에폭과의 FLOPs 비교는 논문에 없음")
OUT["S8_training_compute"] = s8


# ---------------------------------------------------------------- S9 가우시안 자료의 정확한 평균 속도: 디코더가 t를 몰라도 되는가
t_, r_, x_ = sp.symbols("t r x", positive=True)
sig = sp.sqrt((1 - t_) ** 2 + t_ ** 2)          # 데이터 N(0,1), 선형 경로 x_t = (1-t)x0 + t eps 의 표준편차
sig_r = sig.subs(t_, r_)
k_t = sp.simplify(sp.diff(sig, t_) / sig)         # 정확한 순간 속도장 v(x,t) = k(t) x
A = (sig_r / sig - 1) / (r_ - t_)                 # 정확한 평균 속도 u(x,t,r) = A(t,r) x (선형 ODE의 흐름 사상)
A_lim = sp.simplify(sp.limit(A, r_, t_))
dA_dt = sp.diff(A, t_)
vals = []
for tt in (0.9, 0.7, 0.5, 0.3):
    vals.append(dict(t=tt, A_t_to_0=r4(float(A.subs({t_: tt, r_: 1e-9})), 5), v_coeff=r4(float(k_t.subs(t_, tt)), 5),
                     dA_dt_at_r0=r4(float(dA_dt.subs({t_: tt, r_: 1e-9})), 5)))
OUT["S9_gaussian_flow_map"] = dict(
    k_t=str(k_t), A_limit_r_to_t_minus_k_residual=str(sp.simplify(A_lim - k_t)),
    check_A_depends_on_t_at_fixed_r="dA/dt != 0 (아래 수치)", values=vals,
    reading="정확한 u(x,t,r)=A(t,r)x에서 A는 t에도 의존한다. 논문 3.1의 '디코더는 t가 필요 없다'는 정확한 flow map에서는 성립하지 않고, DMF 구조는 t 정보를 인코더 출력 h를 통해 디코더로 넘긴다는 뜻으로만 읽을 수 있다.",
)

# ---------------------------------------------------------------- S10 loss.py의 텐서 모양 (정적 읽기의 확인용, 저장소 코드는 실행하지 않음)
# log_lv_loss: mean_loss 모양 (B,), lv 모양 (B,1,1,1) (dmft.py forward의 logvar.view(-1,1,1,1))
rng = np.random.default_rng(0)
B = 4
mean_loss = rng.uniform(0.05, 1.0, size=(B,))
lv = rng.normal(size=(B, 1, 1, 1))
val = np.log((1 / np.exp(lv)) * mean_loss + 0.01) + lv
OUT["S10_loss_py_broadcast"] = dict(
    mean_loss_shape=list(mean_loss.shape), lv_shape=list(lv.shape), result_shape=list(val.shape),
    reading="결과가 (B,1,1,B): lv_i가 모든 표본 j의 오차와 짝지어진다. loss.mean()은 B x B 항을 평균한다. 표본 i의 (t_i,r_i)에서 나온 lv_i가 자기 오차가 아니라 배치 전체 오차 분포에 맞춰진다.",
    per_sample_weight_formula="w_j = mean_i 1/(m_j + 0.01*exp(lv_i)) (표본 j의 theta 경사에 곱해지는 가중), d/dlv_i > 0 은 그대로",
)

with open(os.path.join(HERE, "dmf_recompute_results.json"), "w") as f:
    json.dump(OUT, f, ensure_ascii=False, indent=1)
print("ok", len(json.dumps(OUT)))
