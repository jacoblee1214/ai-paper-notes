"""Polar Express 검산 실험. 결과는 results.json에 저장한다. 학습 없음, 작은 고정 시드 행렬(차원 <= 256).

실행: OMP_NUM_THREADS=1 python3 run_experiments.py   (analysis/ 폴더에서)
"""
import json
import math
from pathlib import Path

import torch

from minimal_impl import (F64, fast_rect_iterate, flops_fast_rect, JORDAN, NS3, NS5, PAPER, PAPER_RAW, YOU, coeff_at, exact_polar, flops_per_iter,
                          gaussian_matrix, lower_bounds, minimax_lp, optimal_composition, optimal_cubic,
                          optimal_quintic, polar_iterate, poly, scalar_error, scalar_map, spectral_error,
                          synthetic_matrix, MatmulCounter)

torch.set_num_threads(1)
OUT = {}
PAPER_CUSHION = 0.02407327424182761  # 부록 A Implementation 2의 기본값


def f(x):
    return float(x)


# ------------------------------------------------------------ E1 Implementation 1 계수 재생성
def e1():
    res = {}
    for name, cush in [("cushion_0.02407327424182761(Impl 2 기본값)", PAPER_CUSHION),
                       ("cushion_0.02(공식 저장소 기본값)", 0.02)]:
        reg = optimal_composition(1e-3, 8, 5, 0.0, cush)
        rows = []
        for t, (r, g) in enumerate(zip(PAPER_RAW, reg)):
            rel = max(abs(x - y) / abs(x) for x, y in zip(r, g))
            rows.append({"t": t + 1, "paper": r, "regenerated": g, "max_rel_diff": rel})
        res[name] = rows
    # 안전 계수 적용 후 공식 저장소 파일의 coeffs_list와 논문 Implementation 1 비교
    repo = optimal_composition(1e-3, 10, 5, 1e-2, 0.02)
    res["repo_vs_paper_after_safety_first_row"] = {"paper": PAPER[0], "repo": repo[0]}
    return res


# ------------------------------------------------------------ E2 Remez 대 선형계획
def e2():
    rows = []
    for l in [1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3, 0.6, 0.9]:
        co, E = optimal_quintic(l, 1.0, True)
        lp_co, lp_E = minimax_lp(l, 1.0, 5)
        rows.append({"l": l, "E_remez": E, "E_lp": lp_E, "rel_E": abs(E - lp_E) / E,
                     "rel_coef": max(abs(a - b) / abs(a) for a, b in zip(co, lp_co))})
    cub = []
    for l in [1e-3, 0.1, 0.5]:
        a, b = optimal_cubic(l, 1.0)
        (la, lb), lE = minimax_lp(l, 1.0, 3)
        cub.append({"l": l, "a": a, "b": b, "E_formula": 1.0 - float(poly((a, b), torch.tensor(l, dtype=F64))),
                    "E_lp": lE, "rel_coef": max(abs(a - la) / abs(a), abs(b - lb) / abs(b))})
    return {"quintic": rows, "cubic": cub}


# ------------------------------------------------------------ E3 정리 3.1: l_t, 오차 = 1 - l_{T+1}
def e3():
    raw = optimal_composition(1e-3, 10, 5, 0.0, 0.0)
    ls = lower_bounds(raw, 1e-3, 10)
    rows = []
    for T in range(1, 9):
        rows.append({"T": T, "l_T+1": ls[T], "err_formula(1-l_T+1)": 1 - ls[T],
                     "err_grid": scalar_error(raw, 1e-3, 1.0, T),
                     "err_paper_stabilized": scalar_error(PAPER, 1e-3, 1.0, T),
                     "err_ns5": scalar_error(NS5, 1e-3, 1.0, T), "err_jordan": scalar_error(JORDAN, 1e-3, 1.0, T)})
    # 단계 t 다항식이 [l_t, u_t]를 [l_{t+1}, 2 - l_{t+1}]로 보내는지(식 10)
    imgs = []
    u = 1.0
    for t in range(6):
        xs = torch.cat([torch.linspace(ls[t], u, 40001, dtype=F64), torch.logspace(math.log10(ls[t]), math.log10(u), 40001, dtype=F64)])
        y = poly(raw[t], xs)
        imgs.append({"t": t + 1, "l_t": ls[t], "u_t": u, "min": f(y.min()), "max": f(y.max()),
                     "pred_min": ls[t + 1], "pred_max": 2 - ls[t + 1]})
        u = 2 - ls[t + 1]
    return {"table": rows, "images": imgs}


# ------------------------------------------------------------ E4 T = 2 탐욕 최적성: p1 주변 탐색
def e4():
    g = torch.Generator().manual_seed(0)
    l = 1e-3

    def obj(c1):
        """p1 계수 c1을 고정했을 때 p2를 최적으로 고른 뒤의 최악 오차."""
        xs = torch.cat([torch.linspace(l, 1.0, 20001, dtype=F64), torch.logspace(math.log10(l), 0, 20001, dtype=F64)])
        y = poly(tuple(c1), xs)
        a, b = f(y.min()), f(y.max())
        if a <= 0:
            return 1.0
        # [a, b]에서 최적 p2의 오차 = [a/b, 1]에서 최적 오차 (홀수 다항식 공간이 스케일에 불변)
        (_, E) = optimal_quintic(a / b, 1.0, True)
        return E

    base = optimal_composition(l, 1, 5)[0]
    greedy_E = 1 - lower_bounds(optimal_composition(l, 2, 5), l, 2)[2]
    base_obj = obj(base)
    best = base_obj
    worse = 0
    N = 600
    for _ in range(N):
        scale = 10 ** (-3 + 3 * float(torch.rand(1, generator=g)))
        c = [x * (1 + scale * float(torch.randn(1, generator=g))) for x in base]
        v = obj(c)
        best = min(best, v)
        worse += v >= base_obj - 1e-12
    return {"greedy_error_T2": greedy_E, "obj_at_greedy_p1": base_obj, "best_found_by_random_search": best,
            "n_perturbations": N, "n_not_better": worse}


# ------------------------------------------------------------ E5 반복 횟수별 극분해 오차
def curves(M, methods, steps, normalize, scale_eps):
    P = exact_polar(M)
    out = {}
    for name, co in methods.items():
        hist = polar_iterate(M, co, steps, normalize=normalize, scale_eps=scale_eps, record=True)
        out[name] = [spectral_error(X, P) for X in hist]
    return out


def e5():
    T = 30
    syn = synthetic_matrix(256, 1e-6, 1.0, seed=0)
    syn = syn / torch.linalg.matrix_norm(syn, ord=2)  # sigma_max = 1, sigma_min = 1e-6 (논문 그림 3 설정)
    methods = {"NS5": NS5, "Jordan": JORDAN, "You(6)": YOU}
    for l in [1e-8, 1e-6, 1e-4]:
        methods[f"PE l={l:g}"] = optimal_composition(l, T, 5, 1e-2, PAPER_CUSHION)
    res = {"synthetic_spec_norm": curves(syn, methods, T, "none", 0.0)}
    # 같은 행렬을 Implementation 1처럼 프로베니우스 노름으로 정규화
    res["synthetic_fro_norm_impl1"] = curves(syn, methods, T, "fro", 0.01)
    synfro = float(torch.linalg.matrix_norm(syn, ord="fro"))
    res["synthetic_fro_over_spec"] = synfro
    # Implementation 1 계수(l = 1e-3, 안전 계수 포함)로 가우스 행렬
    paper_methods = {"NS5": NS5, "Jordan": JORDAN, "You(6)": YOU, "PE Impl1": PAPER}
    for name, (m, n) in {"gauss_256x256": (256, 256), "gauss_256x128": (256, 128), "gauss_128x256": (128, 256)}.items():
        M = gaussian_matrix(m, n, seed=1)
        s = torch.linalg.svdvals(M)
        res[name] = {"sigma_max_over_fro": f(s[0] / torch.linalg.matrix_norm(M, ord="fro")),
                     "sigma_min_over_fro": f(s[-1] / torch.linalg.matrix_norm(M, ord="fro")),
                     "curves": curves(M, paper_methods, 10, "fro", 0.01)}
    return res


# ------------------------------------------------------------ E6 Newton-Schulz 초기 정체, 반복 횟수 비율
def first_below(errs, thr):
    for i, e in enumerate(errs):
        if e <= thr:
            return i + 1
    return None


def e6():
    out = {}
    for l in [1e-3, 1e-6]:
        pe = optimal_composition(l, 60, 5, 0.0, 0.0)
        ls = lower_bounds(pe, l, 60)
        pe_err = [1 - ls[t] for t in range(1, 61)]
        ns_err = [scalar_error(NS5, l, 1.0, t, n=4001) for t in range(1, 61)]
        rows = {}
        for thr in [0.5, 0.1, 1e-2, 1e-3, 1e-6, 1e-10]:
            a, b = first_below(pe_err, thr), first_below(ns_err, thr)
            rows[str(thr)] = {"PE": a, "NS5": b, "ratio": (b / a) if a and b else None}
        out[f"l={l:g}"] = {"iters_to_error": rows, "ns5_error_t17": ns_err[16], "ns5_error_t10": ns_err[9],
                           "pe_error_t5": pe_err[4], "pe_error_t10": pe_err[9]}
    return out


# ------------------------------------------------------------ E7 정리 3.3 부등식 수치 점검
def e7():
    rows = []
    for d, base in [(3, NS3), (5, NS5)]:
        q = (d - 1) // 2
        for l in [0.3, 0.5, 0.7, 0.9]:
            pe = optimal_composition(l, 4, d, 0.0, 0.0)
            ls = lower_bounds(pe, l, 4)
            for T in range(1, 5):
                err_pe = 1 - ls[T]
                err_ns = scalar_error(base, l, 1.0, T, n=4001)
                stmt = abs(1 - l**2) ** ((q + 1) ** T)
                proof = abs(1 - l**2) ** ((d + 1) ** T)
                rows.append({"d": d, "l": l, "T": T, "err_PE": err_pe, "err_NS": err_ns, "bound_stmt(q+1)^T": stmt,
                             "bound_proof(d+1)^T": proof, "stmt_holds": err_pe <= stmt * (1 + 1e-12),
                             "proof_holds": err_pe <= proof * (1 + 1e-12), "NS_stmt_holds": err_ns <= stmt * (1 + 1e-12),
                             "NS_proof_holds": err_ns <= proof * (1 + 1e-12)})
    return rows


# ------------------------------------------------------------ E8 안전 계수·쿠션: 발산 문턱, p(x)/x 하한
def blow_threshold(coeffs, steps=40):
    lo, hi = 1.0, 1.5
    for _ in range(60):
        mid = (lo + hi) / 2
        y = scalar_map(coeffs, torch.tensor(mid, dtype=F64), steps)
        ok = bool(torch.isfinite(y)) and abs(float(y)) < 3
        lo, hi = (mid, hi) if ok else (lo, mid)
    return lo


def e8():
    L = 1e-3
    variants = {
        "raw(no safety, no cushion)": optimal_composition(L, 8, 5, 0.0, 0.0),
        "cushion only": optimal_composition(L, 8, 5, 0.0, PAPER_CUSHION),
        "safety only": optimal_composition(L, 8, 5, 1e-2, 0.0),
        "paper Impl1 (cushion + safety)": PAPER,
    }
    xs = torch.logspace(-6, math.log10(1.01), 400001, dtype=F64)
    out = {}
    for name, co in variants.items():
        ratios = [f((poly(co[t], xs) / xs).min()) for t in range(6)]
        out[name] = {"blow_up_threshold_sigma0": blow_threshold(co), "min_p_over_x_t1_6": ratios,
                     "err_T5_on_[1e-3,1]": scalar_error(co, 1e-3, 1.0, 5), "err_T6_on_[1e-3,1]": scalar_error(co, 1e-3, 1.0, 6),
                     "p_t(1)": [f(poly(c, 1.0)) for c in co[:8]]}
    # 문서의 "l_t >= u_t/10이면 p_t(x)/x >= 0.236"
    chk = []
    for l in [0.1, 0.15, 0.3, 0.6]:
        co = optimal_quintic(l, 1.0)
        x = torch.linspace(1e-6, 1.0, 200001, dtype=F64)
        chk.append({"l/u": l, "min_p_over_x_on_(0,u]": f((poly(co, x) / x).min())})
    out["ratio_claim_0.236"] = chk
    return out


# ------------------------------------------------------------ E9 5회 뒤 특이값 사상 (그림 9 아래 패널)
def e9():
    s = torch.tensor([1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 0.1, 0.5, 0.9, 1.0], dtype=F64)
    res = {"sigma": s.tolist()}
    for T in (5, 6, 8):
        res[f"PE_Impl1_T{T}"] = scalar_map(PAPER, s, T).tolist()
    res["Jordan_T5"] = scalar_map(JORDAN, s, 5).tolist()
    res["You_T6"] = scalar_map(YOU, s, 6).tolist()
    res["NS5_T5"] = scalar_map(NS5, s, 5).tolist()
    # 구간 [1e-3, 1]에서 PE T=5의 출력 범위
    x = torch.logspace(-3, 0, 100001, dtype=F64)
    y = scalar_map(PAPER, x, 5)
    res["PE_T5_range_on_[1e-3,1]"] = [f(y.min()), f(y.max())]
    y = scalar_map(JORDAN, x, 5)
    res["Jordan_T5_range_on_[1e-3,1]"] = [f(y.min()), f(y.max())]
    return res


# ------------------------------------------------------------ E10 bfloat16
def run_dtype(M, co, steps, dtype, scale_eps):
    X = M.to(dtype)
    return polar_iterate(X, co, steps, normalize="fro", scale_eps=scale_eps)


def e10():
    out = {}
    raw8 = optimal_composition(1e-3, 8, 5, 0.0, 0.0)
    variants = {"PE Impl1": (PAPER, 0.01), "PE raw (no safety/cushion, no 1.01)": (raw8, 0.0),
                "PE cushion only (no safety, no 1.01)": (optimal_composition(1e-3, 8, 5, 0.0, PAPER_CUSHION), 0.0),
                "PE safety only (no cushion; 1.01 norm.)": (optimal_composition(1e-3, 8, 5, 1e-2, 0.0), 0.01),
                "PE raw coeffs + 1.01 norm. only": (raw8, 0.01), "NS5": (NS5, 0.01),
                "Jordan": (JORDAN, 0.01), "You(6)": (YOU, 0.01)}
    mats = {}
    syn = synthetic_matrix(256, 1e-4, 1.0, seed=2)
    mats["synthetic_256_s[1e-4,1]"] = syn
    mats["gauss_256x128"] = gaussian_matrix(256, 128, seed=3)
    mats["gauss_128x256"] = gaussian_matrix(128, 256, seed=4)
    # 거의 계수 1: sigma_1 / ||M||_F 가 1에 아주 가깝다
    g = torch.Generator().manual_seed(5)
    u = torch.randn(256, 1, generator=g, dtype=F64)
    v = torch.randn(256, 1, generator=g, dtype=F64)
    mats["near_rank1_256"] = u @ v.T + 1e-3 * torch.randn(256, 256, generator=g, dtype=F64)
    for mname, M in mats.items():
        P = exact_polar(M)
        s = torch.linalg.svdvals(M)
        info = {"sigma1_over_fro": f(s[0] / torch.linalg.matrix_norm(M, ord="fro")), "variants": {}}
        for vname, (co, eps) in variants.items():
            steps = min(6, len(co)) if vname.startswith("You") else 6
            X64 = run_dtype(M, co, steps, F64, eps)
            Xbf = run_dtype(M, co, steps, torch.bfloat16, eps)
            Xf32 = run_dtype(M, co, steps, torch.float32, eps)
            fin = bool(torch.isfinite(Xbf.to(F64)).all())
            sbf = torch.linalg.svdvals(Xbf.to(F64)) if fin else torch.tensor([math.nan], dtype=F64)
            info["variants"][vname] = {
                "steps": steps,
                "err_f64_vs_exact": spectral_error(X64, P),
                "err_f32_vs_exact": spectral_error(Xf32, P),
                "err_bf16_vs_exact": spectral_error(Xbf, P) if fin else math.nan,
                "bf16_vs_f64_same_poly": spectral_error(Xbf, X64) if fin else math.nan,
                "bf16_sigma_max": f(sbf.max()), "bf16_sigma_min": f(sbf.min()),
                "bf16_finite": fin,
            }
        out[mname] = info
    return out


# ------------------------------------------------------------ E11 비용
def e11():
    rows = []
    for (m, n) in [(256, 256), (256, 128), (128, 256), (4096, 1024), (1024, 4096)]:
        rows.append({"m": m, "n": n, "flops_per_iter": flops_per_iter(m, n),
                     "flops_per_iter_no_transpose": flops_per_iter(m, n, False)})
    cnt = MatmulCounter()
    polar_iterate(gaussian_matrix(128, 256, 0), PAPER, 5, mm=cnt, scale_eps=0.01)
    return {"table": rows, "counted_5_steps_128x256": {"matmuls": cnt.calls, "flops": cnt.flops,
                                                      "formula": 5 * flops_per_iter(128, 256)}}


# ------------------------------------------------------------ E12 추가 점검
def cos_relfro(X, P):
    X, P = X.to(F64), P.to(F64)
    return {"cos": f((X * P).sum() / (X.norm() * P.norm())), "rel_fro": f((X - P).norm() / P.norm())}


def e12():
    out = {}
    # (a) H.1: 상대 프로베니우스 오차와 코사인 유사도 (T = 5, 6), 가우스 행렬, Implementation 1 정규화
    methods = {"NS5": NS5, "Jordan": JORDAN, "You(6)": YOU, "PE Impl1": PAPER}
    a = {}
    for name, (m, n) in {"gauss_256x256": (256, 256), "gauss_256x128": (256, 128)}.items():
        M = gaussian_matrix(m, n, seed=1)
        P = exact_polar(M)
        a[name] = {}
        for mn, co in methods.items():
            hist = polar_iterate(M, co, 6, normalize="fro", scale_eps=0.01, record=True)
            a[name][mn] = {f"T{t}": cos_relfro(hist[t - 1], P) for t in (3, 5, 6)}
    out["frobenius_and_cosine"] = a
    # (b) l을 행렬에 맞춘 PE (256x128 가우스): sigma_min / (1.01 ||M||_F)
    M = gaussian_matrix(256, 128, seed=1)
    s = torch.linalg.svdvals(M)
    fro = float(torch.linalg.matrix_norm(M, ord="fro"))
    l_eff = f(s[-1]) / (fro * 1.01)
    tuned = optimal_composition(l_eff, 10, 5, 1e-2, PAPER_CUSHION)
    P = exact_polar(M)
    cur = {"l_eff": l_eff, "sigma_max_eff": f(s[0]) / (fro * 1.01)}
    for name, co in {"PE tuned": tuned, "PE Impl1(l=1e-3)": PAPER, "Jordan": JORDAN, "You(6)": YOU, "NS5": NS5}.items():
        hist = polar_iterate(M, co, 10, normalize="fro", scale_eps=0.01, record=True)
        cur[name] = [spectral_error(X, P) for X in hist]
    # 구간 [l_eff, 1] 전체에서의 최악 오차(스칼라 사상, Jordan·You는 6단계까지)
    worst = {}
    for name, co in {"PE tuned": tuned, "Jordan": JORDAN, "You(6)": YOU, "NS5": NS5}.items():
        worst[name] = [scalar_error(co, l_eff, 1.0, t, n=4001) for t in range(1, 7)]
    cur["worst_case_over_[l_eff,1]"] = worst
    out["tuned_l_256x128"] = cur
    # (c) 잘못 맞춘 l: 합성 행렬(sigma_min = 1e-6, sigma_max = 1)에서 Jordan·You 대비 처음 앞서는 반복 횟수
    syn = synthetic_matrix(256, 1e-6, 1.0, seed=0)
    syn = syn / torch.linalg.matrix_norm(syn, ord=2)
    P = exact_polar(syn)
    cross = {}
    for l in [1e-8, 1e-6, 1e-4]:
        co = optimal_composition(l, 30, 5, 1e-2, PAPER_CUSHION)
        hist = polar_iterate(syn, co, 30, normalize="none", record=True)
        pe = [spectral_error(X, P) for X in hist]
        jr = [spectral_error(X, P) for X in polar_iterate(syn, JORDAN, 30, normalize="none", record=True)]
        yo = [spectral_error(X, P) for X in polar_iterate(syn, YOU, 6, normalize="none", record=True)]
        # 이 반복 횟수 이후 계속 Jordan보다 낮은 첫 t
        t_j = next(t + 1 for t in range(30) if all(pe[k] < jr[k] for k in range(t, 30)))
        t_j_first = next((t + 1 for t in range(30) if pe[t] < jr[t]), None)
        cross[f"l={l:g}"] = {"first_t_PE_below_Jordan": t_j_first, "first_t_PE_below_Jordan_forever": t_j,
                             "PE_err_t10": pe[9], "PE_err_t15": pe[14], "Jordan_err_t10": jr[9], "You_err_t6": yo[5],
                             "PE_err_t_1_to_6": pe[:6]}
    out["misspecified_l_synthetic"] = cross
    # (d) 직교 행렬 고정점: 입력 Q(직교, 256x256), 정규화 없이 T단계 뒤의 ||X - Q||_2
    g = torch.Generator().manual_seed(7)
    Q, _ = torch.linalg.qr(torch.randn(256, 256, generator=g, dtype=F64))
    fp = {}
    for name, co in {"NS5": NS5, "Jordan": JORDAN, "You(6)": YOU, "PE Impl1 (T=8, 마지막 Pade)": PAPER, "PE Impl1 첫 5단계만": PAPER[:5]}.items():
        T = len(co) if name.startswith("You") or "5단계" in name else 8
        fp[name] = {"T": T, "err_vs_Q": spectral_error(polar_iterate(Q, co, T, normalize="none"), Q)}
    out["orthogonal_fixed_point"] = fp
    # (e) 문서의 p(x)/x >= 0.236이 되는 l/u
    lo, hi = 1e-4, 0.5
    xx = torch.linspace(1e-6, 1.0, 100001, dtype=F64)
    for _ in range(50):
        mid = math.sqrt(lo * hi)
        r = f((poly(optimal_quintic(mid, 1.0), xx) / xx).min())
        lo, hi = (mid, hi) if r < 0.236 else (lo, mid)
    out["l_over_u_where_min_ratio_is_0.236"] = hi
    return out


# ------------------------------------------------------------ E13 부록 J Algorithm 3
def e13():
    T = 6
    out = {"break_even_alpha": 1.5 * T / (T - 1), "cost_table": [], "bf16": {}}
    for (m, n) in [(256, 128), (256, 64), (256, 32), (256, 16)]:
        out["cost_table"].append({"m": m, "n": n, "alpha": m / n, "baseline_flops": T * flops_per_iter(m, n),
                                  "alg3_flops": flops_fast_rect(m, n, T),
                                  "ratio_alg3_over_baseline": flops_fast_rect(m, n, T) / (T * flops_per_iter(m, n))})
    for (m, n) in [(256, 32), (256, 16)]:
        M = gaussian_matrix(m, n, seed=21)
        P = exact_polar(M)
        b64 = polar_iterate(M, PAPER, T, scale_eps=0.01)
        a64 = fast_rect_iterate(M, PAPER, T, scale_eps=0.01)
        bbf = polar_iterate(M.to(torch.bfloat16), PAPER, T, scale_eps=0.01)
        abf = fast_rect_iterate(M.to(torch.bfloat16), PAPER, T, scale_eps=0.01)
        out["bf16"][f"{m}x{n}"] = {"f64_alg3_vs_baseline": spectral_error(a64, b64), "err_baseline_f64": spectral_error(b64, P),
                                   "err_baseline_bf16": spectral_error(bbf, P), "err_alg3_bf16": spectral_error(abf, P),
                                   "alg3_bf16_vs_baseline_bf16": spectral_error(abf, bbf)}
    return out


if __name__ == "__main__":
    for name, fn in [("E1_coeff_regeneration", e1), ("E2_remez_vs_lp", e2), ("E3_theorem31", e3), ("E4_greedy_T2", e4),
                     ("E5_error_curves", e5), ("E6_ns_slow_start_and_ratio", e6), ("E7_theorem33", e7),
                     ("E8_safety_cushion", e8), ("E9_sigma_map", e9), ("E10_bfloat16", e10), ("E11_cost", e11), ("E12_extra", e12), ("E13_alg3", e13)]:
        OUT[name] = fn()
        print("done", name, flush=True)
    Path(__file__).with_name("results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False, allow_nan=True))
