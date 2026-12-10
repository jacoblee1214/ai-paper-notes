"""VODA (arXiv:2611.21383v1) 검증 재계산: 논문 인쇄 표와 식만 입력으로 쓴다.

  S1  식 (1)-(2) sympy 유도, SGD 폐쇄형(가중 w_i에 비례), Adam 정규화(수치), 조기 종료로 생기는 정확한 0
  S2  손수 정한 광선 하나로 식 (3)-(5) 깊이 군집, 임계값 tau의 장면 척도 의존
  S3  손수 정한 한 화소로 식 (12)-(15) RDE의 거동(제거 비율, 과제거, 전부 제거)
  S4  표 재계산(표 1, 3, 9, 13, 14, 18, 20), mAcc 분모 추정, 장면 군집 구간과 부호 검정
  S5  표 15-17(시드 3회) 대 고정 기준선의 t 검정과 Holm, 절제 차이 대 시드 잡음, 기준선 잡음 추정

난수, 재표집, 학습 반복, 모델 추론은 없다. 모두 결정적 산술과 해석식(t 분포, 이항)이다.
실행: python3 -I analysis/voda_recompute.py   (numpy, scipy, sympy; 1초 안팎)
"""
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import sympy as sp
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = {}


def r(x, n=4):
    return None if x is None else round(float(x), n)


# ---------------------------------------------------------------------------
# S1. 식 (1)-(2)
# ---------------------------------------------------------------------------
def s1():
    a1, a2, a3, f1, f2, f3, y = sp.symbols("a1 a2 a3 f1 f2 f3 y")
    T1 = 1
    T2 = T1 * (1 - a1)
    T3 = T2 * (1 - a2)
    w = [T1 * a1, T2 * a2, T3 * a3]
    F = w[0] * f1 + w[1] * f2 + w[2] * f3
    L = (F - y) ** 2
    dF = [sp.simplify(sp.diff(F, f)) for f in (f1, f2, f3)]
    # dF/df_i == w_i
    ok_w = all(sp.simplify(d - wi) == 0 for d, wi in zip(dF, w))
    # dL/df_i == w_i * dL/dF
    dLdF = sp.diff((sp.Symbol("F") - y) ** 2, sp.Symbol("F")).subs(sp.Symbol("F"), F)
    ok_chain = all(sp.simplify(sp.diff(L, f) - wi * dLdF) == 0 for f, wi in zip((f1, f2, f3), w))
    # sum w = 1 - prod(1 - a_i)
    T4 = T3 * (1 - a3)
    ok_sum = sp.simplify(sum(w) - (1 - T4)) == 0

    # 식 (6)의 기울기: d/df_i (1/|G|) ||f_i - Fhat||^2 = 2 (f_i - Fhat) / |G|, w_i가 없다
    fi, Fh, n = sp.symbols("fi Fh n")
    g_direct = sp.diff((fi - Fh) ** 2 / n, fi)
    ok_direct = sp.simplify(g_direct - 2 * (fi - Fh) / n) == 0

    # SGD 기울기 흐름(스칼라 특징, L=(F-y)^2): df_i/dt = -2 w_i (F-y), 두 Gaussian의 이동량 비는 w_2/w_1로 고정
    w1, w2 = 0.9, 1 / 255
    sgd_ratio = w2 / w1
    # 렌더에 미치는 영향은 w_i^2 (dF/dt = -2 (sum w_i^2) (F-y))
    share = (w2 ** 2) / (w1 ** 2 + w2 ** 2)

    # 한 광선의 수치 예: 앞 표면 4개, 내부 3개, 뒷벽 2개
    alpha = np.array([0.6, 0.5, 0.4, 0.3, 0.4, 0.3, 0.3, 0.9, 0.9, 0.9, 0.9])  # 마지막 두 개는 뒷벽 뒤
    T = np.concatenate([[1.0], np.cumprod(1 - alpha)])[:-1]
    wts = T * alpha
    # 표준 3DGS 래스터라이저의 조기 종료: 다음 T가 1e-4 미만이면 그 Gaussian까지 처리하고 멈춘다
    Tnext = T * (1 - alpha)
    stop_idx = int(np.argmax(Tnext < 1e-4)) if (Tnext < 1e-4).any() else len(alpha)
    wts_early = wts.copy()
    wts_early[stop_idx + 1:] = 0.0
    # Adam 한 걸음 크기: lr * g / (|g| + eps) (첫 걸음, eps=1e-15 코드값 확인: gaussian_model_ff.py Adam(eps=1e-15))
    eps = 1e-15
    resid = 1e-3
    adam = {}
    for name, wv in (("w=0.9", 0.9), ("w=1/255", 1 / 255), ("w=1e-4", 1e-4), ("w=1e-10", 1e-10), ("w=0", 0.0)):
        g = wv * resid
        adam[name] = {"grad": g, "step_over_lr": g / (abs(g) + eps) if g != 0 else 0.0}
    OUT["S1"] = {
        "dF_df_equals_w": bool(ok_w),
        "chain_rule_equals_w_times_dLdF": bool(ok_chain),
        "sum_w_equals_1_minus_prod": bool(ok_sum),
        "direct_loss_gradient_has_no_w": bool(ok_direct),
        "sgd_displacement_ratio_w2_over_w1": r(sgd_ratio, 6),
        "render_effect_share_of_low_w": r(share, 8),
        "ray": {
            "alpha": alpha.tolist(),
            "T": [r(x, 5) for x in T],
            "w": [r(x, 5) for x in wts],
            "sum_w": r(wts.sum(), 6),
            "1-prod(1-a)": r(1 - np.prod(1 - alpha), 6),
            "early_stop_after_index": stop_idx,
            "w_with_early_termination": [r(x, 5) for x in wts_early],
            "n_exact_zero_grad_early_termination": int((wts_early == 0).sum()),
            "n_below_1_255": int((wts < 1 / 255).sum()),
        },
        "adam_first_step_over_lr": adam,
    }


# ---------------------------------------------------------------------------
# S2. 식 (3)-(5) 손수 정한 광선
# ---------------------------------------------------------------------------
def cluster_ray(depths, alphas, gamma=15.0, tmin=0.05, tmax=1.0, skip_small_gaps=False):
    """논문 식 (3)-(4)을 그대로 구현. skip_small_gaps=True면 공개 코드처럼 1e-5 이하 간격을 중앙값에서 뺀다."""
    d = np.asarray(depths, float)
    a = np.asarray(alphas, float)
    order = np.argsort(d)
    d, a = d[order], a[order]
    Tm = np.concatenate([[1.0], np.cumprod(1 - a)])[:-1]
    w = Tm * a
    gaps = np.diff(d)
    if skip_small_gaps:
        gaps_for_med = gaps[gaps > 1e-5]
    else:
        gaps_for_med = gaps
    med = float(np.median(gaps_for_med)) if len(gaps_for_med) else 0.0
    tau = float(np.clip(gamma * med, tmin, tmax))
    clusters, start = [], 0
    for k in range(1, len(d)):
        if gaps[k - 1] > tau:
            clusters.append(list(range(start, k)))
            start = k
    clusters.append(list(range(start, len(d))))
    cw = [float(w[c].sum()) for c in clusters]
    best = int(np.argmax(cw))
    return {"tau": tau, "median_gap": med, "clusters": clusters, "cluster_weight": cw, "selected": best, "w": w}


def s2():
    depths = [2.00, 2.01, 2.02, 2.03, 2.20, 2.25, 2.30, 4.00, 4.02, 4.04, 4.06]
    alphas = [0.6, 0.5, 0.4, 0.3, 0.4, 0.3, 0.3, 0.9, 0.9, 0.9, 0.9]
    base = cluster_ray(depths, alphas)
    sel = base["clusters"][base["selected"]]
    res = {
        "tau": r(base["tau"]),
        "median_gap": r(base["median_gap"]),
        "clusters": base["clusters"],
        "cluster_weight": [r(x, 5) for x in base["cluster_weight"]],
        "selected_cluster_members": sel,
        "n_in_selected_cluster": len(sel),
        "n_supervised_by_rendering_w_gt_1e-3": int((base["w"] > 1e-3).sum()),
        "n_supervised_by_direct": len(sel),
    }
    # 같은 장면의 깊이를 s배 키우거나 줄였을 때(공개 코드의 tau 범위 [0.05, 1.0]는 절대값)
    scale = {}
    for s in (0.1, 0.3, 1.0, 3.0, 10.0):
        c = cluster_ray([x * s for x in depths], alphas)
        scale[str(s)] = {"tau": r(c["tau"]), "n_clusters": len(c["clusters"]),
                         "selected_members": c["clusters"][c["selected"]]}
    res["scale_dependence"] = scale
    # 공개 코드는 중앙값을 1e-5 초과 간격에서만 구한다: 겹친 깊이(간격 0)가 많은 광선에서 차이
    d2 = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.1, 2.5, 2.6]
    a2 = [0.3] * 9
    paper = cluster_ray(d2, a2)
    code = cluster_ray(d2, a2, skip_small_gaps=True)
    res["median_rule_difference"] = {
        "paper_tau": r(paper["tau"]), "code_tau": r(code["tau"]),
        "paper_n_clusters": len(paper["clusters"]), "code_n_clusters": len(code["clusters"]),
    }
    OUT["S2"] = res


# ---------------------------------------------------------------------------
# S3. RDE 한 화소 (식 12-15)
# ---------------------------------------------------------------------------
def render_depth(zs, alphas):
    z = np.asarray(zs, float)
    a = np.asarray(alphas, float)
    o = np.argsort(z)
    z, a = z[o], a[o]
    T = np.concatenate([[1.0], np.cumprod(1 - a)])[:-1]
    return float((T * a * z).sum()), float((T * a).sum())


def s3():
    # 물체 Gaussian 3개(z=2.0, 2.1, 2.2, alpha 0.5)와 벽 Gaussian 2개(z=5.0, 5.5, alpha 0.95)
    obj = [(2.0, 0.5), (2.1, 0.5), (2.2, 0.5)]
    wall = [(5.0, 0.95), (5.5, 0.95)]
    allg = obj + wall

    def D(subset):
        if not subset:
            return 0.0
        return render_depth([g[0] for g in subset], [g[1] for g in subset])[0]

    Dfull = D(allg)
    Dgt_rem = D(wall)
    dgt = Dfull - Dgt_rem

    def rde(removed):
        rem = [g for g in allg if g not in removed]
        dpred = Dfull - D(rem)
        clipped = float(np.clip(dpred, -abs(dgt), abs(dgt)))
        return {"dD_pred": r(dpred), "rde": r(abs(clipped - dgt)), "rde_over_abs_dgt": r(abs(clipped - dgt) / abs(dgt))}

    cases = {
        "완전 제거(물체 3개)": obj,
        "아무것도 안 제거": [],
        "앞 2개만(뒤 1개 남김)": obj[:2],
        "앞 1개만": obj[:1],
        "맨 뒤 1개만(가려진 쪽)": obj[2:],
        "물체 + 벽 앞층(과제거)": obj + wall[:1],
        "모든 Gaussian 제거(물체+벽 전부)": allg,
    }
    table = {k: rde(v) for k, v in cases.items()}
    w_obj = [0.5, 0.25, 0.125]
    OUT["S3"] = {
        "Dfull": r(Dfull), "Dgt_rem": r(Dgt_rem), "dD_gt": r(dgt),
        "w_object_gaussians": w_obj,
        "cases": table,
        "note": "식 (12)는 알파 가중 깊이의 합이며 정규화하지 않는다(논문 그대로). 정규화 여부와 빈 화소 처리는 논문에 없다.",
    }


# ---------------------------------------------------------------------------
# S4. 표 재계산
# ---------------------------------------------------------------------------
T1_MIOU = {  # LERF 표 1, 열: figurines, teatime, ramen, kitchen, Mean(인쇄)
    "OpenGaussian": ([49.19, 45.63, 22.34, 31.33], 37.12),
    "OpenGaussian+VODA": ([55.31, 62.89, 25.26, 28.47], 42.98),
    "LaGa": ([65.79, 60.59, 53.35, 47.47], 56.80),
    "LaGa+VODA": ([63.28, 69.05, 50.42, 58.38], 60.28),
    "GG": ([26.04, 26.10, 16.10], 22.75),
    "GG+VODA": ([51.45, 43.64, 36.09], 43.73),
    "ILGS": ([24.43, 38.70, 26.87], 30.00),
    "ILGS+VODA": ([42.36, 58.32, 48.19], 49.62),
}
T1_MACC = {
    "OpenGaussian": ([69.64, 74.58, 32.39, 50.00], 56.65),
    "OpenGaussian+VODA": ([69.64, 79.66, 36.62, 45.45], 57.84),
    "LaGa": ([89.29, 83.05, 64.79, 68.18], 76.33),
    "LaGa+VODA": ([89.29, 91.53, 67.61, 81.82], 82.56),
    "GG": ([46.43, 46.67, 33.33], 42.14),
    "GG+VODA": ([82.14, 80.00, 66.67], 76.27),
    "ILGS": ([50.00, 75.00, 55.56], 60.19),
    "ILGS+VODA": ([75.00, 91.67, 77.78], 81.48),
}
T3 = {  # Removal-3D: (table, kitchen, room) 마다 (mIoU, mRDE), Mean(인쇄)
    "OpenGaussian": ([(57.87, 43.31), (37.46, 29.05), (63.26, 45.56)], (52.87, 39.31)),
    "OpenGaussian+VODA": ([(65.76, 29.39), (52.38, 13.00), (64.55, 39.64)], (60.90, 27.34)),
    "LaGa": ([(77.02, 43.95), (66.23, 22.99), (84.55, 43.85)], (75.93, 36.93)),
    "LaGa+VODA": ([(79.79, 32.25), (70.87, 8.16), (86.54, 24.56)], (79.07, 21.66)),
    "GG": ([(25.57, 52.65), (18.52, 33.92), (34.59, 63.57)], (26.23, 50.05)),
    "GG+VODA": ([(35.94, 41.59), (18.66, 20.29), (35.93, 52.47)], (30.18, 38.12)),
    "ILGS": ([(27.14, 50.76), (26.94, 32.86), (40.88, 66.31)], (31.66, 49.98)),
    "ILGS+VODA": ([(37.24, 45.19), (31.46, 18.40), (47.54, 43.34)], (38.75, 35.65)),
}
BASES = ["OpenGaussian", "LaGa", "GG", "ILGS"]
T_CRIT = {2: stats.t.ppf(0.975, 2), 3: stats.t.ppf(0.975, 3)}


def denominators(pcts, nmax=120):
    """각 백분율이 k/n의 소수 둘째 자리 반올림과 같은 n(<=nmax)의 집합. 같은 칸 안의 값들은 같은 n이어야 한다."""
    sets = []
    for p in pcts:
        ok = set()
        for n in range(1, nmax + 1):
            for k in range(0, n + 1):
                if round(100.0 * k / n + 1e-9, 2) == round(p, 2):
                    ok.add(n)
                    break
        sets.append(ok)
    inter = set.intersection(*sets) if sets else set()
    return sorted(inter)


def cluster_ci(diffs):
    d = np.asarray(diffs, float)
    n = len(d)
    mean = d.mean()
    sd = d.std(ddof=1)
    se = sd / math.sqrt(n)
    tc = stats.t.ppf(0.975, n - 1)
    t = mean / se if se > 0 else float("inf")
    p = 2 * (1 - stats.t.cdf(abs(t), n - 1))
    return {"n": n, "mean": r(mean, 2), "sd": r(sd, 2), "se": r(se, 2), "ci95": [r(mean - tc * se, 1), r(mean + tc * se, 1)],
            "t": r(t, 2), "p": r(p, 3), "ci_excludes_0": bool(mean - tc * se > 0 or mean + tc * se < 0)}


def sign_p(k, n):
    """한쪽 부호 검정(귀무: 개선 확률 1/2)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def s4():
    res = {}
    # 표 1: 평균 재계산과 장면별 변화
    t1 = {}
    for b in BASES:
        for metric, tab in (("mIoU", T1_MIOU), ("mAcc", T1_MACC)):
            base, v = tab[b], tab[b + "+VODA"]
            mb, mv = float(np.mean(base[0])), float(np.mean(v[0]))
            diffs = [x - y for x, y in zip(v[0], base[0])]
            t1[f"{b}/{metric}"] = {
                "mean_base_calc": r(mb, 2), "mean_base_printed": base[1],
                "mean_voda_calc": r(mv, 2), "mean_voda_printed": v[1],
                "max_abs_gap": r(max(abs(mb - base[1]), abs(mv - v[1])), 3),
                "per_scene_diff": [r(x, 2) for x in diffs],
                "n_scene_up": int(sum(x > 0 for x in diffs)), "n_scene": len(diffs),
                "scene_cluster": cluster_ci(diffs),
            }
    res["table1"] = t1

    # mAcc 분모
    den = {}
    for b in BASES:
        for sc in range(len(T1_MACC[b][0])):
            vals = [T1_MACC[b][0][sc], T1_MACC[b + "+VODA"][0][sc]]
            den[f"{b}/scene{sc}"] = denominators(vals, 120)[:12]
    res["macc_denominators_le120_first12"] = den

    # 표 3
    t3 = {}
    for b in BASES:
        base, v = T3[b], T3[b + "+VODA"]
        for mi, name in enumerate(("mIoU", "mRDE")):
            bv = [x[mi] for x in base[0]]
            vv = [x[mi] for x in v[0]]
            mb, mv = float(np.mean(bv)), float(np.mean(vv))
            diffs = [x - y for x, y in zip(vv, bv)]
            if name == "mRDE":
                diffs = [-x for x in diffs]  # 감소량을 양수로
            t3[f"{b}/{name}"] = {
                "mean_base_calc": r(mb, 2), "mean_base_printed": base[1][mi],
                "mean_voda_calc": r(mv, 2), "mean_voda_printed": v[1][mi],
                "max_abs_gap": r(max(abs(mb - base[1][mi]), abs(mv - v[1][mi])), 3),
                "per_scene_improvement": [r(x, 2) for x in diffs],
                "n_scene_improved": int(sum(x > 0 for x in diffs)),
                "scene_cluster": cluster_ci(diffs),
            }
    res["table3"] = t3
    # 장면 12칸 중 개선, 부호 검정(칸이 독립이 아님을 감안해 장면 군집 부호 검정도 함께)
    n_cells = 12
    k_rde = sum(t3[f"{b}/mRDE"]["n_scene_improved"] for b in BASES)
    k_iou = sum(t3[f"{b}/mIoU"]["n_scene_improved"] for b in BASES)
    res["table3_sign"] = {
        "cells": n_cells, "mRDE_improved": k_rde, "mIoU_improved": k_iou,
        "p_cells_independent_assumption": sign_p(k_rde, n_cells),
        "p_min_with_3_scene_clusters": sign_p(3, 3),
    }
    # 기준선별 평균 개선을 장면 평균(기준선 4개 평균)으로 한 번 더 묶으면 군집 3개
    scene_means = []
    for s in range(3):
        scene_means.append(float(np.mean([T3[b][0][s][1] - T3[b + "+VODA"][0][s][1] for b in BASES])))
    res["table3_scene_means_mRDE_gain"] = {"values": [r(x, 2) for x in scene_means], "cluster": cluster_ci(scene_means)}

    # 표 9: 낮은 기여 비율 차이
    t9 = {"Figurines": (25.1, 59.3), "Ramen": (15.1, 21.5), "Teatime": (7.5, 18.6), "Kitchen": (6.9, 17.1), "Room": (10.5, 26.4), "Table": (23.3, 36.5)}
    res["table9_low_w_gap_pp"] = {k: r(v[1] - v[0], 1) for k, v in t9.items()}
    t9z = {"Figurines": (10.6, 18.7), "Ramen": (6.4, 10.9), "Teatime": (3.7, 8.5), "Kitchen": (4.4, 10.3), "Room": (4.7, 12.8), "Table": (6.6, 14.3)}
    res["table9_zero_gap_pp"] = {k: r(v[1] - v[0], 1) for k, v in t9z.items()}
    res["table9_note"] = "본문 10.2-15.9pp는 Kitchen 10.2, Table 13.2, Room 15.9와 일치(이 셋을 Removal-3D로 읽을 때). 표의 LERF/Removal-3D 묶음 표기는 그렇게 읽히지 않는다."

    # 표 13
    t13 = {"OG": (39.22, 39.09, 31.46, 32.42, 26.81, 27.12), "GG": (49.80, 46.82, 39.23, 34.84, 39.13, 34.96)}
    chk = {}
    for k, (bi, bb, ni, nb, fi, fb) in t13.items():
        chk[k] = {"d_int_nopush": r(bi - ni, 2), "d_bnd_nopush": r(bb - nb, 2), "d_int_full": r(bi - fi, 2), "d_bnd_full": r(bb - fb, 2)}
    res["table13_deltas"] = chk
    # 표 13 합성 대 전체 mRDE(경계 3-5%): 가중평균이 전체와 얼마나 어긋나는가
    tot = {"OG base": (39.31, 39.22, 39.09), "OG -push": (32.63, 31.46, 32.42), "OG full": (27.34, 26.81, 27.12),
           "GG base": (50.05, 49.80, 46.82), "GG -push": (38.25, 39.23, 34.84), "GG full": (38.12, 39.13, 34.96)}
    comb = {}
    for k, (t, i, b) in tot.items():
        lo, hi = 0.95 * i + 0.05 * b, 0.97 * i + 0.03 * b
        comb[k] = {"overall": t, "pixel_weighted_95_97": [r(min(lo, hi), 2), r(max(lo, hi), 2)], "gap_to_nearest": r(min(abs(t - lo), abs(t - hi)) if not (min(lo, hi) <= t <= max(lo, hi)) else 0.0, 2)}
    res["table13_vs_overall"] = comb

    # 표 14 산술
    og = (124.1, 183.3, 55.8, 3.0)
    gg = (75.7, 302.3, 219.9, 7.0)
    res["table14"] = {
        "OG_ratio": r(og[1] / og[0], 3), "OG_pct": r((og[1] / og[0] - 1) * 100, 1),
        "GG_ratio": r(gg[1] / gg[0], 3), "GG_pct": r((gg[1] / gg[0] - 1) * 100, 1),
        "OG_added_ms": r(og[1] - og[0], 1), "OG_parts_ms": r(og[2] + og[3], 1),
        "GG_added_ms": r(gg[1] - gg[0], 1), "GG_parts_ms": r(gg[2] + gg[3], 1),
        "GG_5000_iter_minutes": r(5000 * (gg[1] - gg[0]) / 1000 / 60, 1),
        "OG_iters_for_10min_if_every_iter": r(600 / ((og[1] - og[0]) / 1000), 0),
        "OG_amortized_per_iter_ms_if_T5": r((og[1] - og[0]) / 1.0, 1),
        "GG_rasterizer_share_of_added": r(gg[2] / (gg[1] - gg[0]), 3),
        "OG_rasterizer_share_of_added": r(og[2] / (og[1] - og[0]), 3),
    }

    # 표 18-20
    t18 = {"SPIn-NeRF/OG": ((0.339, 0.493), (9.22, 9.20)), "SPIn-NeRF/GG": ((0.675, 0.728), (9.82, 9.78)),
           "360-USID/OG": ((0.195, 0.207), (0.601, 0.609)), "360-USID/GG": ((0.347, 0.553), (3.034, 2.911))}
    res["table18_rel_change"] = {k: {"iou_abs": r(v[0][1] - v[0][0], 3), "proxy_rde_rel_pct": r((v[1][1] - v[1][0]) / v[1][0] * 100, 2)} for k, v in t18.items()}
    t20 = {"Overall": (12, 41, 27), "OpenGaussian": (12, 21, 24), "GG": (0, 20, 3)}
    t20r = {}
    for k, (bw, vw, ti) in t20.items():
        n = bw + vw
        p = 2 * min(sign_p(vw, n), 1.0) if n else 1.0
        t20r[k] = {"n_total": bw + vw + ti, "non_tie": n, "voda_win_rate_non_tie": r(vw / n, 3), "sign_test_two_sided_p": r(min(p, 1.0), 6),
                   "wilson95": [r(x, 3) for x in wilson(vw, n)]}
    t20r["Overall_check_sum"] = 12 + 41 + 27
    t20r["OG+GG_equals_overall"] = [12 + 0, 21 + 20, 24 + 3] == [12, 41, 27]
    res["table20"] = t20r
    OUT["S4"] = res


def wilson(k, n, z=1.959964):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


# ---------------------------------------------------------------------------
# S5. 시드 3회(표 15-17) 대 고정 기준선
# ---------------------------------------------------------------------------
def one_sample(mean, sd, base, n=3):
    se = sd / math.sqrt(n)
    t = (mean - base) / se
    p = 2 * (1 - stats.t.cdf(abs(t), n - 1))
    tc = stats.t.ppf(0.975, n - 1)
    return {"diff": r(mean - base, 2), "sd": sd, "t": r(t, 2), "p": r(p, 4), "ci95": [r(mean - base - tc * se, 2), r(mean - base + tc * se, 2)],
            "diff_in_sd": r((mean - base) / sd, 2)}


def holm(pvals, alpha=0.05):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = r(running, 4)
    return out


def s5():
    tests = {
        # (VODA 평균, sd, 기준선) 표 15 LERF mIoU
        "LERF/OpenGaussian": (42.29, 0.80, 37.12), "LERF/LaGa": (60.17, 0.78, 56.80),
        "LERF/GG": (44.07, 0.31, 22.75), "LERF/ILGS": (49.27, 0.52, 30.00),
        # 표 16 ScanNet mIoU
        "ScanNet/OG19": (28.32, 1.12, 26.20), "ScanNet/OG15": (28.75, 1.00, 28.00), "ScanNet/OG10": (35.93, 0.99, 34.57),
        "ScanNet/LaGa19": (34.51, 1.25, 32.20), "ScanNet/LaGa15": (38.26, 1.06, 37.19), "ScanNet/LaGa10": (45.51, 1.24, 43.06),
        # 표 17 Removal-3D (mRDE는 감소가 개선이라 부호를 뒤집어 다룬다)
        "R3D/OG mIoU": (58.16, 2.62, 52.87), "R3D/OG mRDE": (-30.69, 2.92, -39.31),
        "R3D/LaGa mIoU": (77.71, 1.53, 75.93), "R3D/LaGa mRDE": (-22.08, 0.45, -36.93),
        "R3D/GG mIoU": (30.23, 0.68, 26.23), "R3D/GG mRDE": (-36.74, 2.50, -50.05),
        "R3D/ILGS mIoU": (37.62, 0.99, 31.66), "R3D/ILGS mRDE": (-36.59, 1.24, -49.98),
    }
    out = {k: one_sample(*v) for k, v in tests.items()}
    pv = {k: v["p"] for k, v in out.items()}
    holm_all = holm(pv)
    for k in out:
        out[k]["holm_p_18"] = holm_all[k]
        out[k]["sig_at_0.05_holm"] = bool(holm_all[k] < 0.05)
    # 기준선 잡음 감각: 같은 GG 기준선의 두 평가(표 3/17의 50.05, 표 12의 46.4)와 mIoU(26.23 대 26.4)
    base_pair = {"GG mRDE": (50.05, 46.4), "GG mIoU": (26.23, 26.4)}
    bsd = {k: r(abs(a - b) / math.sqrt(2), 2) for k, (a, b) in base_pair.items()}
    # 그 기준선 잡음(df=1 추정, 매우 불안정)을 더한 감도 검정: se = sqrt(sd_v^2/3 + sd_b^2)
    sens = {}
    for k in ("R3D/OG mRDE", "R3D/LaGa mRDE", "R3D/GG mRDE", "R3D/ILGS mRDE"):
        m, sd, b = tests[k]
        sdb = bsd["GG mRDE"]
        se = math.sqrt(sd * sd / 3 + sdb * sdb)
        t = (m - b) / se
        p = 2 * (1 - stats.t.cdf(abs(t), 1))
        sens[k] = {"diff": r(m - b, 2), "t_df1": r(t, 2), "p_df1": r(p, 3)}
    # 표 12: t=30K가 주 실험과 같은 설정이라면 표 3의 GG+VODA(38.12)와 비교
    t12 = {"mRDE_t30K": 30.2, "mRDE_main_table3": 38.12, "mRDE_table17_mean": 36.74, "mRDE_table17_sd": 2.50,
           "gap_to_table3": r(38.12 - 30.2, 2), "gap_in_table17_sd": r((38.12 - 30.2) / 2.50, 2),
           "mIoU_t30K": 31.1, "mIoU_main": 30.18}
    # 시드 잡음 대비: 절제 차이
    abl = {}
    sd = {"OG_LERF": 0.80, "GG_LERF": 0.31, "OG_R3D_mIoU": 2.62, "OG_R3D_mRDE": 2.92, "GG_R3D_mIoU": 0.68, "GG_R3D_mRDE": 2.50}
    abl["push_effect"] = {
        "OG LERF mIoU 42.57->42.98": r((42.98 - 42.57) / sd["OG_LERF"], 2),
        "GG LERF mIoU 42.89->43.73": r((43.73 - 42.89) / sd["GG_LERF"], 2),
        "OG R3D mIoU 57.90->60.90": r((60.90 - 57.90) / sd["OG_R3D_mIoU"], 2),
        "OG R3D mRDE 32.63->27.34": r((32.63 - 27.34) / sd["OG_R3D_mRDE"], 2),
        "GG R3D mIoU 29.57->30.18": r((30.18 - 29.57) / sd["GG_R3D_mIoU"], 2),
        "GG R3D mRDE 38.25->38.12": r((38.25 - 38.12) / sd["GG_R3D_mRDE"], 2),
    }
    abl["alpha_weighting_effect_LERF_mIoU"] = {
        "OG 40.63->42.98": r((42.98 - 40.63) / sd["OG_LERF"], 2),
        "GG 43.22->43.73": r((43.73 - 43.22) / sd["GG_LERF"], 2),
        "mAcc GG 76.27->76.27": 0.0,
    }
    abl["sensitivity_range_vs_sd"] = {"gamma_sweep_range_pt": 0.43, "clamp_sweep_range_pt": 1.03, "sd_GG_LERF": 0.31,
                                      "gamma_range_in_sd": r(0.43 / 0.31, 2), "clamp_range_in_sd": r(1.03 / 0.31, 2)}
    abl["injection_timing_vs_sd"] = {
        "mRDE t0..t30K": [32.2, 24.1, 25.0, 30.2], "mIoU t0..t30K": [33.1, 32.1, 32.2, 31.1],
        "t10K vs t30K mRDE diff in sd(2.50)": r((30.2 - 24.1) / 2.50, 2),
        "t10K vs t30K mIoU diff in sd(0.68)": r((32.1 - 31.1) / 0.68, 2),
    }
    # 표 4의 Rendering(군집만) 행: 기준선보다 낮은가
    abl["rendering_variant_vs_baseline_GG_LERF"] = {"rendering+push": 12.40, "baseline": 22.75, "diff": r(12.40 - 22.75, 2)}

    # 주 표(첫 실행) 대 3회 평균: 유리한 쪽인가(높을수록 좋은 지표는 +, mRDE는 낮을수록 좋아 부호 반전)
    pairs = {
        "LERF OG": (42.98, 42.29, 0.80, 1), "LERF LaGa": (60.28, 60.17, 0.78, 1), "LERF GG": (43.73, 44.07, 0.31, 1), "LERF ILGS": (49.62, 49.27, 0.52, 1),
        "R3D OG mIoU": (60.90, 58.16, 2.62, 1), "R3D LaGa mIoU": (79.07, 77.71, 1.53, 1), "R3D GG mIoU": (30.18, 30.23, 0.68, 1), "R3D ILGS mIoU": (38.75, 37.62, 0.99, 1),
        "R3D OG mRDE": (27.34, 30.69, 2.92, -1), "R3D LaGa mRDE": (21.66, 22.08, 0.45, -1), "R3D GG mRDE": (38.12, 36.74, 2.50, -1), "R3D ILGS mRDE": (35.65, 36.59, 1.24, -1),
    }
    fr = {k: r(sg * (a - m), 2) for k, (a, m, sd_, sg) in pairs.items()}
    frs = {k: r(sg * (a - m) / sd_, 2) for k, (a, m, sd_, sg) in pairs.items()}
    k_fav = sum(v > 0 for v in fr.values())
    first_run = {"favorable_gap": fr, "favorable_gap_in_sd": frs, "n_favorable": k_fav, "n": len(fr),
                 "sign_p_one_sided": sign_p(k_fav, len(fr)), "max_abs_gap_in_sd": max(abs(v) for v in frs.values())}
    OUT["S5"] = {"first_run_vs_mean": first_run, "tests_vs_fixed_baseline": out, "baseline_sd_from_two_evaluations": bsd,
                 "sensitivity_with_baseline_noise_mRDE": sens, "table12_vs_main": t12, "ablation_vs_noise": abl}


if __name__ == "__main__":
    s1()
    s2()
    s3()
    s4()
    s5()
    (HERE / "voda_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", HERE / "voda_results.json")
