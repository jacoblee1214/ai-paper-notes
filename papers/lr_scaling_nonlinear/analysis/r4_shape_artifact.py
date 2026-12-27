"""R4: 곡선 모양이 D에 따라 변할 때 3차 적합이 만드는 가짜 곡률을 결정적으로 계산한다(몬테카를로 없음).

절차(모든 N에 대해, 공개 `adamw_wsd` 표)
  1. 각 D에서 실측 (x = -k, 손실)을 3차 적합해 최적점 b̂(D)와 모양을 읽는다: κ_L = L''(b̂ - 1), κ_R = L''(b̂ + 1) (격자 한 칸 양쪽의 곡률).
  2. 진짜 최적점은 b_true(D) = (b̂의 log2 D에 대한 직선 적합)으로 놓는다. 곡률 0, 즉 η*가 정확히 로그 선형이다.
  3. 진짜 곡선은 b_true에서 최소이고 양쪽 곡률이 κ_L, κ_R인 조각 이차식 L = c + κ/2 (x - b_true)^2 로 둔다. 같은 격자(결측 포함)에서 값을 만들고
     실측과 같은 3차 적합으로 b̂_syn(D)를 구해 log2 D에 대한 이차 계수 a_syn을 본다. 진짜 곡률이 0이므로 a_syn은 전부 적합기와 격자의 인공물이다.
  4. 대조: (a) 모양이 D에 따라 변함(κ_L(D), κ_R(D)), (b) 폭만 변함(κ = (κ_L + κ_R)/2), (c) 모양 고정(κ의 평균, 비대칭 포함), (d) 대칭·고정.
조각 이차식은 3차식으로 정확히 표현되지 않으므로 적합기 편향이 나올 수 있다. 어느 모양 모형이 맞는지는 실측으로 정할 수 없고, 이 계산은 "이런 모양 변화가 얼마의 가짜 곡률을 만들 수 있는가"의 크기만 준다.
실행: OMP_NUM_THREADS=1 python3 r4_shape_artifact.py   (analysis/ 폴더에서, numpy)
"""
import json
from pathlib import Path

import numpy as np

from load_data import PARAMS, grid
from lrfit import cubic_min, quad_coef

HERE = Path(__file__).resolve().parent
STEP_TOK = 5e5


def shape_at(x, y):
    m = np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 5:
        return None
    c = np.polyfit(x, y, 3)  # [a3, a2, a1, a0]
    b, se, st = cubic_min(x, y)
    if not np.isfinite(b):
        return None
    d2 = lambda t: 6 * c[0] * t + 2 * c[1]
    return b, max(d2(b - 1), 1e-6), max(d2(b + 1), 1e-6), max(d2(b), 1e-6)


def synth(x, b, kl, kr, p=2.0):
    """b에서 최소이고 b ± 1에서 곡률이 κ_L, κ_R인 조각 거듭제곱 곡선 L = κ |z|^p / (p (p-1))."""
    z = x - b
    k = np.where(z < 0, kl, kr)
    return k * np.abs(z) ** p / (p * (p - 1))


def cubic_min_safe(x, y):
    """lrfit.cubic_min과 같되, 3차 계수가 사실상 0이면(대칭 이차식) 포물선 꼭짓점을 쓴다."""
    m = np.isfinite(y)
    c = np.polyfit(x[m], y[m], 3)
    if abs(c[0]) < 1e-12 * max(abs(c[1]), 1e-12):
        return float(-c[2] / (2 * c[1]))
    return cubic_min(x, y)[0]


def a_of(Dlog, bhat):
    m = np.isfinite(bhat)
    return float(quad_coef(Dlog[m], bhat[m])[0]) if m.sum() >= 5 else float("nan")


def main():
    g = grid()
    out = {}
    for dim in sorted(g):
        steps, ks, V = g[dim]
        x = -ks.astype(float)
        rows = []
        for i, s in enumerate(steps):
            sh = shape_at(x, V[i])
            if sh is not None:
                rows.append((i, float(s) * STEP_TOK) + sh)
        if len(rows) < 6:
            continue
        idx = np.array([r[0] for r in rows]); D = np.array([r[1] for r in rows]); bh = np.array([r[2] for r in rows])
        kl = np.array([r[3] for r in rows]); kr = np.array([r[4] for r in rows])
        Dl = np.log2(D)
        a_real = a_of(Dl, bh)
        lin = np.polyfit(Dl, bh, 1)
        b_true = np.polyval(lin, Dl)
        kmean = 0.5 * (kl + kr)
        variants = {
            "a_shape_varies": (kl, kr),
            "b_width_only": (kmean, kmean),
            "c_shape_fixed_asym": (np.full_like(kl, kl.mean()), np.full_like(kr, kr.mean())),
            "d_symmetric_fixed": (np.full_like(kl, kmean.mean()), np.full_like(kr, kmean.mean())),
        }
        res = {"a_real_cubic": a_real, "n_D": int(len(D)), "kappa_L_range": [float(kl.min()), float(kl.max())], "kappa_R_range": [float(kr.min()), float(kr.max())],
               "kappa_R_over_L_range": [float((kr / kl).min()), float((kr / kl).max())],
               "b_true_range": [float(b_true.min()), float(b_true.max())], "variants": {}}
        for pw in (1.5, 2.0, 3.0):
            for name, (a_l, a_r) in variants.items():
                bs = []
                for j, i in enumerate(idx):
                    y = synth(x, b_true[j], a_l[j], a_r[j], pw)
                    y = np.where(np.isfinite(V[i]), y, np.nan)
                    bs.append(cubic_min_safe(x, y))
                bs = np.array(bs)
                a_syn = a_of(Dl, bs)
                res["variants"][f"p={pw:g}_{name}"] = {"a_syn": a_syn, "frac_of_real": a_syn / a_real if a_real else None,
                                                       "max_abs_bias_log2": float(np.nanmax(np.abs(bs - b_true)))}
        out[str(int(PARAMS[dim] / 1e6))] = res
        v = res["variants"]
        print("N=%4dM 실측 a=%.4f | p=2 합성: 모양변화 %.4f, 폭만 %.4f, 모양고정 %.4f, 대칭고정 %.4f | p=1.5 모양변화 %.4f, p=3 모양변화 %.4f | κ_R/κ_L %.2f–%.2f" % (
            PARAMS[dim] / 1e6, a_real, v["p=2_a_shape_varies"]["a_syn"], v["p=2_b_width_only"]["a_syn"], v["p=2_c_shape_fixed_asym"]["a_syn"], v["p=2_d_symmetric_fixed"]["a_syn"],
            v["p=1.5_a_shape_varies"]["a_syn"], v["p=3_a_shape_varies"]["a_syn"], res["kappa_R_over_L_range"][0], res["kappa_R_over_L_range"][1]))
    (HERE / "r4_shape_artifact_results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
