"""R5·R7: 다른 5단계 계수(Gram Newton-Schulz 저장소의 Polar Express 계수, You, CANS)와 PRISM의 적응 α(정확한 최소화, 스케치 없음)를 이 폴더의 Polar Express와 비교한다.
또 2609.33047이 말하는 적응의 상한을 보려고, 입력 스펙트럼을 정확히 안다고 가정한 구간 최적(minimax) 합성과 고정 구간 합성을 비교한다.
학습 없음, 차원 256 이하, 고정 시드. 실행: OMP_NUM_THREADS=1 python3 r5_r7_coeff_adaptive_compare.py (analysis/ 폴더에서)
계수 출처: GNS = Dao-AILab/gram-newton-schulz coefficients.py(POLAR_EXPRESS_COEFFICIENTS는 논문 원계수를 안전 계수 1.05로 나눔),
You 5단계 = 같은 파일, CANS = arXiv:2506.10935 부록 J (eps=0.3, order=5), PRISM = arXiv:2601.22137 표 1·식 (3)(d=2, [l, u] = [3/8, 29/20]).
CANS 계수는 정규화 방식이 논문에서 정해지지 않아 모두 같은 프로베니우스 정규화(1 + 0.01)를 쓴다.
"""
import json
import math
from pathlib import Path

import torch

from minimal_impl import (F64, PAPER, PAPER_RAW, apply_safety, exact_polar, gaussian_matrix, optimal_composition, polar_iterate,
                          scalar_error, scalar_map, spectral_error, synthetic_matrix)

YOU5 = [(4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377), (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046), (2.8366, -3.0525, 1.2012)]
GNS_PE = apply_safety(PAPER_RAW[:5], 1.05)[:4] + [PAPER_RAW[4]]  # 아래에서 GNS 방식으로 다시 만든다
GNS_PE = [(a / 1.05, b / 1.05**3, c / 1.05**5) for (a, b, c) in PAPER_RAW[:5]]  # coefficients.py: 5개 모두에 1.05를 적용(마지막 포함)
CANS5 = [(8.492217149995927, -25.194520609944842, 18.698048862325017), (4.219515965675824, -3.1341586924049167, 0.5835102469062495),
         (4.102486923388631, -3.0527342942729288, 0.5742243021935801), (3.6850049522776493, -2.756862315006488, 0.5405198817097779),
         (2.734387280007103, -2.036641382834855, 0.4592314693659632)]
CANS4 = [(8.420293602126344, -24.910491192120688, 18.472094206318726), (4.101228661246281, -3.0518555467946813, 0.5741241025302702),
         (3.6809819251109155, -2.75396502307162, 0.5401902781108926), (2.7280916801566666, -2.0315492757300913, 0.45866431681858805)]
JORDAN5 = [(3.4445, -4.7750, 2.0315)] * 5
SETS = {"PE_paper_impl1(1.01)": (PAPER[:5], 5), "PE_gns_safety1.05": (GNS_PE, 5), "You5": (YOU5, 5), "Jordan5": (JORDAN5, 5), "CANS_eps0.3_5": (CANS5, 5), "CANS_eps0.3_4": (CANS4, 4)}


def prism_polar(M, T, l=3 / 8, u=29 / 20, scale_eps=0.01):
    """PRISM 5차 직교화(표 1): X <- X (I + R/2 + a R^2), R = I - X^T X, a = argmin_{a in [l,u]} ||I - (X^T X)(I + R/2 + a R)^2||_F^2.
    식 (3)의 정확한 최소화(스케치 없음)를 R의 고유값으로 푼다. 반환: (T번 뒤 X, 각 단계 a 목록)."""
    X = M
    tr = X.shape[0] < X.shape[1]
    if tr:
        X = X.mT
    X = X / (X.norm() * (1 + scale_eps) + 1e-7)
    alphas = []
    grid = torch.linspace(l, u, 20001, dtype=F64)
    for _ in range(T):
        R = torch.eye(X.shape[1], dtype=F64) - X.mT @ X
        lam = torch.linalg.eigvalsh(R)
        g = 1 + lam[:, None] / 2 + grid[None, :] * lam[:, None] ** 2
        m = ((1 - (1 - lam[:, None]) * g**2) ** 2).sum(0)
        a = float(grid[m.argmin()])
        alphas.append(round(a, 4))
        X = X @ (torch.eye(X.shape[1], dtype=F64) + R / 2 + a * (R @ R))
    return (X.mT if tr else X), alphas


def main():
    out = {}
    # 1) 스칼라 최악 오차 (float64), [lo, 1]
    out["scalar_max_err"] = {}
    for lo in (1e-2, 1e-3, 1e-4):
        out["scalar_max_err"][f"lo={lo:g}"] = {k: scalar_error(c, lo, 1.0, T) for k, (c, T) in SETS.items()}
    xs = torch.logspace(-3, 0, 4001, dtype=F64)
    out["scalar_range_after_T_on_[1e-3,1]"] = {k: [float(scalar_map(c, xs, T).min()), float(scalar_map(c, xs, T).max())] for k, (c, T) in SETS.items()}
    out["matmuls"] = {k: 3 * T for k, (c, T) in SETS.items()}
    # 2) 행렬 오차 (float64와 bfloat16), 고정 시드 행렬
    mats = {"synthetic_256_s[1e-3,1]": synthetic_matrix(256, 1e-3, 1.0, seed=2), "gauss_256x256": gaussian_matrix(256, 256, seed=3),
            "gauss_256x128": gaussian_matrix(256, 128, seed=4), "gauss_256x64": gaussian_matrix(256, 64, seed=5)}
    out["matrix_spectral_err"] = {}
    for name, M in mats.items():
        P = exact_polar(M)
        row = {}
        for k, (c, T) in SETS.items():
            row[k] = {"f64": spectral_error(polar_iterate(M, c, T, scale_eps=0.01), P),
                      "bf16": spectral_error(polar_iterate(M.to(torch.bfloat16), c, T, scale_eps=0.01), P)}
        X, al = prism_polar(M, 5)
        row["PRISM_exact_alpha_5"] = {"f64": spectral_error(X, P), "alphas": al}
        out["matrix_spectral_err"][name] = row
    # 3) 적응의 상한: 입력 스펙트럼을 정확히 알 때의 구간 최적 합성(5단계, 스칼라 최악 오차와 행렬 오차) 대 고정 구간 PE
    out["oracle_interval"] = {}
    for name, M in mats.items():
        s = torch.linalg.svdvals(M.to(F64))
        smax, smin = float(s[0]), float(s[-1])
        l_true = smin / smax
        P = exact_polar(M)
        co = optimal_composition(max(l_true, 1e-6), 5, 5, 1e-2, 0.0)  # l이 너무 작으면 1e-6로 자름
        X = polar_iterate(M / smax * (1 / 1.0), co, 5, normalize="none")
        fro_scaled_max = smax / float(M.norm())
        out["oracle_interval"][name] = {"sigma_min_over_max": l_true, "sigma_max_over_fro": fro_scaled_max,
                                        "oracle_minimax_5_scalar_err": scalar_error(co, max(l_true, 1e-6), 1.0, 5),
                                        "oracle_minimax_5_matrix_err_f64": spectral_error(X, P),
                                        "fixed_PE_paper_5_matrix_err_f64": out["matrix_spectral_err"][name]["PE_paper_impl1(1.01)"]["f64"]}
    Path("r5_r7_coeff_adaptive_compare_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
