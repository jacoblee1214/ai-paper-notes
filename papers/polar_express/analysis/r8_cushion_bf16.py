"""R8: 논문 부록 A Implementation 1 계수(cushion=0.0241)와 공식 저장소 기본 계수(cushion=0.02)의 비교.

계수 차이, float64 스칼라 합성 오차, bfloat16 행렬 오차를 같은 입력에서 잰다. 학습 없음, 차원 256 이하.
실행: OMP_NUM_THREADS=1 python3 r8_cushion_bf16.py   (analysis/ 폴더에서)
"""
import json
from pathlib import Path

import torch

from minimal_impl import (F64, PAPER, exact_polar, gaussian_matrix, optimal_composition, polar_iterate,
                          scalar_error, spectral_error, synthetic_matrix)

REPO = optimal_composition(1e-3, 10, 5, 1e-2, 0.02)  # 공식 저장소 polar_express.py의 coeffs_list 생성 호출과 같다


def rel(a, b):
    return max(abs(x - y) / abs(y) for x, y in zip(a, b))


def main():
    out = {"coef_rel_diff_per_step": [rel(REPO[t], PAPER[min(t, len(PAPER) - 1)]) for t in range(10)]}
    out["coef_step1"] = {"paper_with_safety": PAPER[0], "repo": REPO[0]}
    out["scalar_err_f64"] = {}
    for T in (5, 6, 8):
        out["scalar_err_f64"][f"T={T}"] = {
            "paper": scalar_error(PAPER, 1e-3, 1.0, T), "repo": scalar_error(REPO, 1e-3, 1.0, T)}
    mats = {"synthetic_256_s[1e-4,1]": synthetic_matrix(256, 1e-4, 1.0, seed=2),
            "gauss_256x128": gaussian_matrix(256, 128, seed=3),
            "gauss_128x256": gaussian_matrix(128, 256, seed=4)}
    out["matrix"] = {}
    for name, M in mats.items():
        P = exact_polar(M)
        row = {}
        for T in (5, 6, 8):
            r = {}
            for lab, co in (("paper", PAPER), ("repo", REPO)):
                r[lab] = {"f64": spectral_error(polar_iterate(M, co, T, scale_eps=0.01), P),
                          "bf16": spectral_error(polar_iterate(M.to(torch.bfloat16), co, T, scale_eps=0.01), P)}
            Xp = polar_iterate(M.to(torch.bfloat16), PAPER, T, scale_eps=0.01)
            Xr = polar_iterate(M.to(torch.bfloat16), REPO, T, scale_eps=0.01)
            r["bf16_paper_vs_repo"] = spectral_error(Xp, Xr)
            row[f"T={T}"] = r
        out["matrix"][name] = row
    Path("r8_cushion_bf16_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
