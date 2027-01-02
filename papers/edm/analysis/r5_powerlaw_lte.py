"""R5: 멱법칙 스펙트럼 다차원 가우시안의 국소 절단 오차 σ 프로필 (그림 13b 대응).

성분 k의 분산 v_k = c k^-alpha (k = 1..K, K <= 4096), 평균 v_k 합이 sigma_data^2 = 0.25가 되게 c를 정한다.
성분별 닫힌 식 잡음 제거기 D_k = v_k/(v_k+s^2) x_k이므로 ODE dx/ds = a(s) x, a = s/(v_k+s^2)는 선형이다.
스텝 시작 상태를 정확한 해의 분포 N(0, v_k + s_a^2)로 두면 한 스텝 오차의 제곱 기댓값이 닫힌 식이다
(표본 추출, 몬테카를로 없음). 오차 = |스텝 증폭률 - 정확한 증폭률| * sqrt(v_k + s_a^2), 성분 평균의 제곱근.
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from minimal_impl import edm_sigmas  # noqa: E402

DT = torch.float64


def step_errors(v, sa, sb):
    """v: (K,) 성분 분산. 한 스텝 (sa -> sb)의 오일러·헌 RMS 오차(성분 평균)."""
    h = sb - sa
    a_a = sa / (v + sa ** 2)
    a_b = sb / (v + sb ** 2)
    exact = torch.sqrt((v + sb ** 2) / (v + sa ** 2))
    euler = 1 + h * a_a
    heun = 1 + 0.5 * h * (a_a + a_b * (1 + h * a_a))
    sd = torch.sqrt(v + sa ** 2)
    e = (torch.sqrt(torch.mean(((euler - exact) * sd) ** 2)).item(),
         torch.sqrt(torch.mean(((heun - exact) * sd) ** 2)).item())
    return e


def profile(alpha, K, N, rho, sigma_data=0.5):
    k = torch.arange(1, K + 1, dtype=DT)
    v = k ** (-alpha)
    v = v * (sigma_data ** 2 * K / v.sum())
    sig = edm_sigmas(N, rho=rho)
    rows = []
    for i in range(1, N):  # 마지막 스텝(sigma_{N-1} -> 0)은 오일러 한 스텝이라 제외(E4와 같음)
        eu, he = step_errors(v, float(sig[i - 1]), float(sig[i]))
        rows.append((float(sig[i]), eu, he))
    return v, rows


def main():
    out = {"setup": "v_k = c k^-alpha, mean v = 0.25, EDM 일정 sigma in [0.002, 80], 정확한 시작 분포, 닫힌 식 기댓값"}
    RHOS = (1, 2, 3, 5, 7, 10)
    for K in (256, 4096):
        for alpha in (0.5, 1.0, 1.5, 2.0):
            key = f"K{K}_alpha{alpha}"
            res = {}
            for N in (18, 64):
                r2 = {}
                for rho in RHOS:
                    v, rows = profile(alpha, K, N, rho)
                    rng = [r for r in rows if 0.01 <= r[0] <= 30]
                    he = [r[2] for r in rng]
                    lo, hi = float(v.min().sqrt()), float(v.max().sqrt())
                    sup = [r[2] for r in rows if lo <= r[0] <= hi]
                    mx = max(rows, key=lambda r: r[2])
                    r2[str(rho)] = {
                        "max_heun": mx[2], "sigma_at_max_heun": mx[0],
                        "heun_max_over_min_in_0.01_30": max(he) / min(he),
                        "max_euler": max(r[1] for r in rows),
                        "heun_max_over_min_in_spectrum_support": max(sup) / min(sup) if len(sup) > 1 else None,
                    }
                r2["best_flat_rho"] = min(RHOS, key=lambda r: r2[str(r)]["heun_max_over_min_in_0.01_30"])
                r2["best_flat_rho_support"] = min(RHOS, key=lambda r: r2[str(r)]["heun_max_over_min_in_spectrum_support"] or 1e99)
                r2["best_max_rho"] = min(RHOS, key=lambda r: r2[str(r)]["max_heun"])
                res[f"N{N}"] = r2
            vv = (0.25 * K / (torch.arange(1, K + 1, dtype=DT) ** (-alpha)).sum()) * torch.arange(1, K + 1, dtype=DT) ** (-alpha)
            res["spectrum_sigma_range"] = [float(vv.min().sqrt()), float(vv.max().sqrt())]
            out[key] = res
    # 참고: 곡선(K=4096, alpha=1, N=64)
    curves = {}
    for rho in RHOS:
        _, rows = profile(1.0, 4096, 64, rho)
        curves[str(rho)] = {"sigma": [r[0] for r in rows], "heun": [r[2] for r in rows]}
    out["curve_K4096_alpha1_N64"] = curves
    (HERE / "r5_powerlaw_lte_results.json").write_text(json.dumps(out, indent=1))
    for key, res in out.items():
        if not key.startswith("K"):
            continue
        for N in ("N18", "N64"):
            r = res[N]
            line = " ".join(f"rho{rho}:{r[str(rho)]['heun_max_over_min_in_0.01_30']:.3g}({(r[str(rho)]['heun_max_over_min_in_spectrum_support'] or 0):.3g})/{r[str(rho)]['max_heun']:.2g}" for rho in RHOS)
            print(key, N, "flat-best", r["best_flat_rho"], "flat-support", r["best_flat_rho_support"], "max-best", r["best_max_rho"], "|", line)


if __name__ == "__main__":
    main()
