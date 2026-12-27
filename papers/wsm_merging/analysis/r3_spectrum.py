"""R3: 곡률 스펙트럼(멱법칙)을 가정해 `03` §4의 1차원 닫힌 식을 모드별로 합산하고 병합 대 감쇠의 기대 손실을 비교한다.

모형: 곡률 u_i = u_max * i^(-a) (i = 1..D, η = 1 단위), 모드별 독립 이차 모형 x_{t+1} = (1 - η_t u_i) x_t - η_t ξ_t.
기대 초과 손실 = (1/2) Σ_i u_i E[x_i(N)^2], E[x^2] = α² (μ_i² + V0_i) + Σ β² σ_i²  (`wsm_checks.py`의 닫힌 선형 재귀 계수 그대로).
 - 시작은 상수 학습률 정상 분포(V0_i = σ_i²/(u_i(2 - u_i)))에 초기 편향 μ_i² = B·V0_i를 더한 것. B = 0은 잡음만.
 - 잡음 모형 flat: σ_i² = 1(모든 모드), hessian: σ_i² = u_i/u_max(곡률에 비례).
 - 감쇠 = 1-sqrt를 0까지(N = 12 × 1500 스텝), 병합 = k = 12, 간격 1500 스텝(평균 또는 1-sqrt 가중).
모드는 i를 로그 간격 300개 노드로 잡고 사다리꼴 가중으로 합한다. 표본 추출 없음. 한 실행 수십 초.
실행: OMP_NUM_THREADS=1 python3 r3_spectrum.py   (analysis/ 폴더에서, numpy)
"""
import json
from pathlib import Path

import numpy as np

from wsm_checks import FAMILIES, affine_coeffs_const, affine_coeffs_decay, affine_coeffs_merge, c_from_w

HERE = Path(__file__).resolve().parent
K, M = 12, 1500
N = K * M
TAU = np.arange(N) / N
LR_SQRT = 1 - np.sqrt(TAU)
T_ = np.arange(1, K + 1) / (K + 1)
C_MEAN = np.full(K + 1, 1 / (K + 1))
C_SQRT = c_from_w(FAMILIES["sqrt"](T_))


def mode_terms(u):
    """한 곡률 u에서 방식별 (α², Σβ²). 상수는 마지막 값."""
    a_c, b_c = affine_coeffs_const(u, N)
    a_d, b_d = affine_coeffs_decay(u, LR_SQRT)
    a_m, b_m = affine_coeffs_merge(u, C_MEAN, M)
    a_s, b_s = affine_coeffs_merge(u, C_SQRT, M)
    return {"const": (a_c ** 2, float((b_c ** 2).sum())), "decay": (a_d ** 2, float((b_d ** 2).sum())),
            "merge_mean": (a_m ** 2, float((b_m ** 2).sum())), "merge_sqrt": (a_s ** 2, float((b_s ** 2).sum()))}


def main():
    D = 10000
    idx = np.unique(np.round(np.geomspace(1, D, 300)).astype(int)).astype(float)
    w = np.gradient(idx)  # 사다리꼴 가중(모드 수)
    out = {"setup": "곡률 u_i = u_max i^-a, D = 10000, 노드 %d개, k = 12, 간격 1500 스텝, 감쇠 1-sqrt" % len(idx), "rows": []}
    cache = {}
    for a in (1.0, 1.5, 2.0):
        for u_max in (0.5, 1.0):
            u = u_max * idx ** (-a)
            key = (a, u_max)
            cache[key] = [mode_terms(float(x)) for x in u]
            for noise in ("flat", "hessian"):
                sig2 = np.ones_like(u) if noise == "flat" else u / u_max
                V0 = sig2 / (u * (2 - u))
                for B in (0.0, 1.0, 10.0, 100.0):
                    L = {}
                    for meth in ("const", "decay", "merge_mean", "merge_sqrt"):
                        tot = 0.0
                        for i, (ui, wi) in enumerate(zip(u, w)):
                            a2, sb = cache[key][i][meth]
                            tot += wi * 0.5 * ui * (a2 * (B * V0[i] + V0[i]) + sb * sig2[i])
                        L[meth] = float(tot)
                    row = {"a": a, "u_max": u_max, "noise": noise, "B": B, "loss": L,
                           "merge_mean_over_decay": L["merge_mean"] / L["decay"], "merge_sqrt_over_decay": L["merge_sqrt"] / L["decay"],
                           "decay_over_const": L["decay"] / L["const"]}
                    out["rows"].append(row)
                    print("a=%.1f umax=%.1f %-7s B=%-5g 손실 상수 %.4g 감쇠 %.4g 병합(평균) %.4g 병합(1-sqrt) %.4g | 평균/감쇠 %.3f 1-sqrt/감쇠 %.3f" % (
                        a, u_max, noise, B, L["const"], L["decay"], L["merge_mean"], L["merge_sqrt"], row["merge_mean_over_decay"], row["merge_sqrt_over_decay"]))
    (HERE / "r3_spectrum_results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
