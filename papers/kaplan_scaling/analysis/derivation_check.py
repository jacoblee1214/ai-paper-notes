"""Kaplan 외(2020)의 식 유도와 본문 수치를 다시 계산한다(03 1절). 결과는 derivation_check_results.json.

- D1  식 2.1 N = 12 n d^2 와 식 2.2/표 1의 순전파 FLOPs를 무작위 초기화한 작은 트랜스포머(torch, 순전파만)로 센 값과 비교
- D2  표 1에서 뺀 임베딩·디임베딩 계산이 모델 크기별로 얼마나 큰가, 그리고 그 정의가 N(C) 지수에 주는 영향(장난감 계산)
- D3  부록 B의 식 B.3 - B.10을 sympy와 수치 최소화로 다시 유도, 논문 수치(Cc, 지수, 상수) 대조
- D4  식 4.3 - 4.4, 식 5.4 - 5.5, 식 6.7 - 6.8, 식 B.12 - B.17과 본문의 산술 수치

실행: python3 analysis/derivation_check.py   (torch는 D1에서만 쓰고, 없으면 D1을 건너뛴다)
"""
import json
import math
import os

import numpy as np

import minimal_impl as mi
from minimal_impl import PAPER, PF_DAY


# ---------------------------------------------------------------- D1 파라미터 수와 FLOPs (torch)
def torch_param_flops_check(configs=((2, 64, 128), (4, 96, 128), (6, 128, 256)), n_vocab=1000):
    """configs: (n_layer, d_model, n_ctx). 무작위 초기화 모델의 순전파만 돌린다(가중치 갱신 없음, 배치 1)."""
    import torch
    import torch.nn as nn
    from torch.utils.flop_counter import FlopCounterMode

    class Block(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

        def forward(self, x):
            h = self.ln1(x)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1)  # 마스크 없이 전체 T x T
            x = x + self.proj(att @ v)
            return x + self.fc2(torch.relu(self.fc1(self.ln2(x))))

    out = []
    torch.manual_seed(0)
    for n_layer, d, T in configs:
        blocks = nn.ModuleList(Block(d) for _ in range(n_layer))
        n_ne = sum(p.numel() for p in blocks.parameters())
        x = torch.randn(1, T, d)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            h = x
            for b in blocks:
                h = b(h)
        total = fc.get_total_flops()
        per_token = total / T
        N = mi.n_params(n_layer, d)
        kap = mi.flops_forward_per_token(n_layer, d, T)
        out.append(dict(n_layer=n_layer, d_model=d, n_ctx=T, params_counted=n_ne, params_12nd2=N,
                        param_ratio=n_ne / N, exact_formula=n_layer * (12 * d * d + 13 * d),
                        flops_per_token_counted=per_token, flops_table1=kap,
                        flops_ratio_counted_over_table1=per_token / kap,
                        attn_part_counted=per_token - 2 * N, attn_part_table1=2 * n_layer * T * d,
                        note="마스크 없는 전체 어텐션은 QK^T와 AV 두 번이라 토큰당 4 n T d. 표 1의 2 n T d는 인과 마스크로 평균 T/2개만 보는 경우와 같다"))
    return out


# ---------------------------------------------------------------- D2 임베딩 제외의 영향
def aspect_shape(N, aspect=40.0):
    """N = 12 n d^2, d = aspect * n 을 풀어 (n_layer, d_model)을 반환(실수)."""
    d = (aspect * N / 12.0) ** (1.0 / 3.0)
    return d / aspect, d


def embed_exclusion(sizes=(1e4, 1e5, 1e6, 1e7, 1e8, 1e9), aspect=40.0, n_vocab=50257, n_ctx=1024):
    rows = []
    for N in sizes:
        n, d = aspect_shape(N, aspect)
        extra = 4 * d + 2 * d * n_vocab
        kap = 2 * N + 2 * n * n_ctx * d
        rows.append(dict(N_nonembed=N, n_layer=n, d_model=d, N_total=N + (n_vocab + n_ctx) * d,
                         total_over_nonembed=(N + (n_vocab + n_ctx) * d) / N,
                         flops_full_over_kaplan=(kap + extra) / kap,
                         deembed_share_of_full=2 * d * n_vocab / (kap + extra)))
    return rows


def local_exponent_toy(p_kaplan=0.73, aspect=40.0, lo=2e4, hi=1e8, n_vocab=50257, n_ctx=1024):
    """장난감: 비임베딩 N이 계산량 Ck = 6 N D 에 대해 정확히 N ~ Ck^p 라고 가정하고(p = 0.73), 같은 점들을
    '총 파라미터 N_tot'와 '디임베딩까지 센 계산량 C_full'로 다시 적었을 때의 지수(로그-로그 회귀)와 국소 지수를 구한다.
    모양은 d_model / n_layer = aspect로 고정(논문 5절: 모양에 둔감). 이것은 Pearce와 Song(2024)의 주장을 이 가정 아래에서
    숫자로 확인하는 것이지, 그들의 결과 재현이 아니다."""
    Ns = np.geomspace(lo, hi, 60)
    ln_ck, ln_cf, ln_nt = [], [], []
    for N in Ns:
        n, d = aspect_shape(N, aspect)
        kap = 2 * N + 2 * n * n_ctx * d                      # 토큰당 순전파
        full = kap + 4 * d + 2 * d * n_vocab
        ln_ck.append(math.log(N) / p_kaplan)                  # Ck ~ N^(1/p)
        ln_cf.append(math.log(N) / p_kaplan + math.log(full / kap))
        ln_nt.append(math.log(N + (n_vocab + n_ctx) * d))
    ln_n = np.log(Ns)
    slope = lambda x, y: float(np.polyfit(x, y, 1)[0])
    loc = np.gradient(np.array(ln_nt), np.array(ln_cf))
    return dict(p_kaplan=p_kaplan, aspect=aspect, N_range=[lo, hi],
                exponent_Nne_vs_Ck=slope(ln_ck, ln_n),
                exponent_Nne_vs_Cfull=slope(ln_cf, ln_n),
                exponent_Ntot_vs_Ck=slope(ln_ck, ln_nt),
                exponent_Ntot_vs_Cfull=slope(ln_cf, ln_nt),
                local_Ntot_vs_Cfull_at_lo_mid_hi=[float(loc[0]), float(loc[len(loc) // 2]), float(loc[-1])])


# ---------------------------------------------------------------- D3 부록 B
def appendix_b(aN=0.076, aS=0.76, aB=0.21, Nc=8.8e13, Sc=2.1e3, Bs=2.1e8):
    import sympy as sp

    # B.4에서 B.5: 최적 조건 aN/aS (Nc/N)^aN = (6 B* Sc N / (L^(1/aB) C))^aS 이면 L = (1 + aN/aS) (Nc/N)^aN
    x, y, a_n, a_s = sp.symbols("x y alpha_N alpha_S", positive=True)   # x = (Nc/N)^aN, y = 둘째 항
    L = x + y
    cond = sp.Eq(a_n / a_s * x, y)
    b5 = sp.simplify(L.subs(y, sp.solve(cond, y)[0]) - (1 + a_n / a_s) * x)

    # 식 1.8: 지수 세 개의 합이 1
    a_b = sp.symbols("alpha_B", positive=True)
    ac = 1 / (1 / a_s + 1 / a_b + 1 / a_n)
    sum_exp = sp.simplify(ac / a_n + ac / a_b + ac / a_s)

    fc = mi.frontier_constants(aN, aS, Nc, Sc, Bs, aB)
    rows = []
    for Cpf in (1e-6, 1e-3, 1.0, 1e3):
        C = Cpf * PF_DAY
        n_num, l_num = mi.numeric_optimal_n(C, aN, aS, Nc, Sc, Bs, aB)
        S_num = C / (6 * n_num * mi.b_crit(l_num, Bs, aB))
        rows.append(dict(C_pf_days=Cpf, N_numeric=n_num, N_closed_B9=float(fc["N_of_C"](C)), L_numeric=l_num,
                         L_closed_B6=float((fc["C_c"] / C) ** fc["alpha_C"]), S_numeric=S_num, S_closed_B10=float(fc["S_of_C"](C)),
                         L_over_Linf=l_num / (Nc / n_num) ** aN, one_plus_aN_over_aS=1 + aN / aS))
    ex = mi.optimal_exponents(aN, aS, aB)
    Cc_pf = fc["C_c"] / PF_DAY
    # 상수: 논문 표 5·6과 B.8에서 유도한 값
    Cc_plot_S = mi.frontier_constants(aN, aS, Nc, Sc / 2.0, Bs, aB)["C_c"] / PF_DAY     # Sc를 절반(그림 4 점선에서 읽힌 값)으로 둘 때
    Be = Bs * PAPER["C_cmin"] ** (-PAPER["alpha_Cmin"] / PAPER["alpha_B"])
    Ne_derived = float(fc["N_of_C"](PF_DAY))
    return dict(
        sympy_B4_to_B5_residual=str(b5), sympy_exponent_sum_simplified=str(sum_exp),
        exponents=ex, alpha_C_B7=ex["alpha_Cmin"], C_c_pf_days_from_B8=Cc_pf, C_c_pf_days_if_Sc_halved=Cc_plot_S,
        N_at_1_pf_day_derived=Ne_derived, N_e_paper=PAPER["N_e"],
        B_e_from_Bstar_and_Table5=Be, B_e_paper=PAPER["B_e"],
        S_e_from_Ne_Be=PF_DAY / (6 * PAPER["N_e"] * PAPER["B_e"]), S_e_paper=PAPER["S_e"],
        D_e_from_Ne=2 * PF_DAY / (6 * PAPER["N_e"]), D_e_paper=PAPER["D_e"],
        numeric_vs_closed=rows,
        alpha_C_if_alpha_B=dict(zip(("0.17", "0.19", "0.21", "0.25"), (mi.alpha_c_min(aN, aS, b) for b in (0.17, 0.19, 0.21, 0.25)))),
        alpha_B_needed_for_alpha_C_0054=1.0 / (1.0 / 0.054 - 1.0 / aS - 1.0 / aN),
    )


# ---------------------------------------------------------------- D4 산술
def arithmetic():
    aN, aD, aS, aB = 0.076, 0.095, 0.76, 0.21
    t2 = mi.TABLE2
    out = {}
    out["double_N_factor_2^-aN"] = 2 ** (-aN)
    out["8x_model_data_factor_8^(aN/aD) table2"] = 8 ** (t2["alpha_N"] / t2["alpha_D"])
    out["8x_model_data_factor_8^0.74"] = 8 ** 0.74
    out["Bcrit_doubles_for_loss_decrease"] = 1 - 0.5 ** (aB)  # L이 몇 % 줄 때 Bcrit가 2배인가: L^-4.76 = 2
    out["22pct_compute_per_1pct_loss"] = 1.01 ** (1 / 0.05)
    out["eq44_coef_delta002_table2"] = float(mi.data_needed(1.0, 0.02, **{k: t2[k] for k in ("alpha_N", "alpha_D", "N_c", "D_c")}))
    out["eq44_exp"] = t2["alpha_N"] / t2["alpha_D"]
    # 식 5.4 - 5.5: B = Bcrit에서 S = 2 Smin, C = 2 Cmin
    Bc = 3.0e5
    out["Cmin_over_C_at_B_eq_Bcrit"] = float(mi.c_min(1.0, Bc, Bc))
    out["Smin_over_S_at_B_eq_Bcrit"] = float(mi.s_min(1.0, Bc, Bc))
    # 논문의 배치 B = 2^19 토큰이 임계 배치가 되는 손실
    B0 = 2 ** 19
    out["loss_where_Bcrit_equals_2^19"] = (PAPER["B_star"] / B0) ** PAPER["alpha_B"]
    out["B2^19_over_Bcrit_at_L"] = {str(L): float(B0 / mi.b_crit(L)) for L in (5.0, 4.0, 3.0, 2.5)}
    out["Cmin_over_C_at_L"] = {str(L): float(1 / (1 + B0 / mi.b_crit(L))) for L in (5.0, 4.0, 3.0, 2.5)}
    # 부록 B.3
    f1, f2 = aN / aS, 0.02
    out["B12_Nf_over_Nf'"] = ((1 + f1) / (1 + f2)) ** (1 / aN)
    out["B13_Sf_over_Sf'"] = ((1 + 1 / f1) / (1 + 1 / f2)) ** (1 / aS)
    out["B14_Cf_over_Cf'"] = out["B12_Nf_over_Nf'"] * out["B13_Sf_over_Sf'"]
    # B.16, B.17 (그림 12)
    out["B16_compute_at_0.6x"] = float(mi.excess_compute(0.6, aN, aS))
    out["B16_compute_at_2.2x"] = float(mi.excess_compute(2.2, aN, aS))
    out["B17_steps_at_2.2x"] = float(mi.excess_steps(2.2, aN, aS))
    xs = np.geomspace(0.3, 5, 2000)
    cc = mi.excess_compute(xs, aN, aS)
    out["B16_argmin_ratio_and_value"] = [float(xs[np.argmin(cc)]), float(cc.min())]
    ok = xs[cc <= 1.2]
    out["B16_ratio_range_within_20pct"] = [float(ok.min()), float(ok.max())]
    # 식 6.2, 6.5, 6.6, 6.7
    out["eq6.2_pS_by_subtraction"] = 1 - 0.73 - 0.24
    out["eq6.2_Bcrit_exponent_0.05*4.8"] = 0.05 * 4.8
    out["eq6.5_alphaC_over_alphaN_with_0.054"] = 0.054 / 0.076
    out["eq6.6_D_exponent_0.74*0.73"] = 0.74 * 0.73
    n_e, p_n = PAPER["N_e"], PAPER["p_N"]
    out["eq6.7_D_coef_from_Ne_0.73"] = 2 * PF_DAY / (6 * n_e)
    out["eq6.7_D_exp_from_p_N"] = 1 - p_n
    out["eq6.7_paper_coef_exp"] = [4e10, 0.26]
    # 식 6.8 교점: L(Cmin) = L(D(Cmin)). 두 가지 D(Cmin) 모두, Cc는 표 5와 그림 13 값 모두
    res = []
    for Cc_label, Cc in (("Table5 3.1e8", 3.1e8), ("Fig13 2.3e8", 2.3e8)):
        for D_label, De, pD in (("2.2e10 C^0.27 (from Ne)", 2 * PF_DAY / (6 * n_e), 0.27), ("Table6 2e10 C^0.27", 2e10, 0.27), ("eq6.7 4e10 C^0.26", 4e10, 0.26)):
            f = lambda lnC: 0.05 * (math.log(Cc) - lnC) - 0.095 * (math.log(PAPER["D_c"]) - math.log(De) - pD * lnC)
            lo, hi = 0.0, 40.0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if f(lo) * f(mid) <= 0:
                    hi = mid
                else:
                    lo = mid
            C = math.exp(0.5 * (lo + hi))
            res.append(dict(Cc=Cc_label, D_of_C=D_label, C_star_pf_days=C, N_star=PAPER["N_e"] * C ** 0.73, D_star=De * C ** pD,
                            L_star=(Cc / C) ** 0.05))
    out["eq6.8_intersections"] = res
    out["paper_eq6.8"] = dict(C=1e4, N=1e12, D=1e12, L=1.7)
    return out


def main(out_json):
    res = {}
    try:
        res["D1_torch_param_flops"] = torch_param_flops_check()
    except ImportError:
        res["D1_torch_param_flops"] = "torch 없음, 건너뜀"
    res["D2_embed_exclusion"] = embed_exclusion()
    res["D2_local_exponent_toy"] = {f"aspect{a}": local_exponent_toy(aspect=a) for a in (20.0, 40.0, 80.0)}
    res["D3_appendix_B"] = appendix_b()
    res["D4_arithmetic"] = arithmetic()
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    return res


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    main(os.path.join(here, "derivation_check_results.json"))
    print("wrote derivation_check_results.json")
