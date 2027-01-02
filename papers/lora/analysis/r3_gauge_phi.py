"""R3: 같은 ΔW = BA를 주는 (B, A)의 게이지 자유도가 식 (4)의 부분공간 유사도 phi(i, j)를 얼마나 바꾸는가.

(B, A) -> (B G^-1, G A) 는 ΔW를 바꾸지 않는다. A = U S V^T라 하면 GA의 오른쪽 특이벡터는 V R (R은 r x r 직교행렬)이고,
G = U S R'^T S^-1 U^T 로 임의의 R'를 실현할 수 있다(A' = U S (V R')^T). 그래서 상위 i개 방향의 부분공간은 행 공간 안에서 임의로 돌아간다(i = r이면 불변).
phi(i, j) = ||U_A[:, :i]^T U_B[:, :j]||_F^2 / min(i, j), U_A = V_A R_A, U_B = V_B R_B 이면 R_A, R_B에 대해 2차(각각 2차 모멘트)이므로
하르 측도(또는 부호 있는 순열군) 평균이 닫힌 식이다:
    E_G phi(i, j) = max(i, j) * ||V_A^T V_B||_F^2 / (r_A r_B) = max(i, j) * phi_full / max(r_A, r_B),   phi_full = phi(r_A, r_B).
양쪽 게이지의 궤도 범위: phi(1, 1) = (a^T M b)^2, M = V_A^T V_B, a, b 단위벡터 -> [0, sigma_max(M)^2].
학습 없음, 무작위 행렬, 전수(군 평균)와 닫힌 식. 결과: r3_gauge_phi_results.json. 실행: python r3_gauge_phi.py (torch, minimal_impl과 같은 폴더)
"""
import itertools
import json
from pathlib import Path

import torch

import minimal_impl as m

HERE = Path(__file__).parent
DT = m.DT


def orth(k, r, seed):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(k, r, generator=g, dtype=DT))
    return Q


def gauge_phi(VA, VB, RA, RB, i, j):
    return m.phi(VA @ RA, VB @ RB, i, j)


def closed_form(i, j, phi_full, rA, rB):
    return max(i, j) * phi_full / max(rA, rB)


def group_average(VA, VB, i, j):
    """부호 있는 순열군(rA, rB 각각)의 전원소 곱집합 평균. 2차 모멘트가 하르 측도와 같아 정확히 닫힌 식이 된다."""
    rA, rB = VA.shape[1], VB.shape[1]
    GA, GB = list(m.signed_permutations(rA)), list(m.signed_permutations(rB))
    tot = 0.0
    for RA in GA:
        UA = VA @ RA
        for RB in GB:
            tot += float(m.phi(UA, VB @ RB, i, j))
    return tot / (len(GA) * len(GB))


def rotation_with_first_column(c, seed):
    """첫 열이 단위벡터 c인 r x r 직교행렬."""
    r = c.shape[0]
    g = torch.Generator().manual_seed(seed)
    M = torch.cat([c.reshape(-1, 1), torch.randn(r, r - 1, generator=g, dtype=DT)], 1)
    Q, _ = torch.linalg.qr(M)
    if float(Q[:, 0] @ c) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def main():
    out = {}
    # --- 1. 닫힌 식을 군 전원소 평균과 대조 (rA = 3, rB = 4, 비포함 행 공간) ---
    VA, VB = orth(8, 3, 1), orth(8, 4, 2)
    phi_full = float(m.phi(VA, VB, 3, 4))
    rows = {}
    for i, j in ((1, 1), (1, 2), (2, 3), (3, 4), (2, 4)):
        avg = group_average(VA, VB, i, j)
        cf = closed_form(i, j, phi_full, 3, 4)
        rows[f"i={i},j={j}"] = {"group_average": avg, "closed_form": cf, "abs_diff": abs(avg - cf)}
    out["group_average_vs_closed_form_rA3_rB4"] = {"phi_full": phi_full, "group_sizes": [len(list(m.signed_permutations(3))), len(list(m.signed_permutations(4)))], "rows": rows}

    # --- 2. r = 8 대 64, d = 256, 행 공간 포함(A8 = A64의 앞 8행, 같은 시드에서 나온 두 랭크를 가정) ---
    d, rA, rB = 256, 8, 64
    g = torch.Generator().manual_seed(5)
    A64 = torch.randn(rB, d, generator=g, dtype=DT)
    A8 = A64[:rA].clone()
    UA0, SA, VA0 = torch.linalg.svd(A8, full_matrices=False)
    VA = VA0.T
    VB = m.right_singular(A64)
    phi_nat = {f"i={i},j={j}": float(m.phi(VA, VB, i, j)) for i, j in ((1, 1), (1, 8), (8, 8), (8, 64), (4, 4))}
    phi_full = float(m.phi(VA, VB, rA, rB))
    hg = {f"i={i},j={j}": closed_form(i, j, phi_full, rA, rB) for i, j in ((1, 1), (1, 8), (8, 8), (8, 64), (4, 4))}
    M = VA.T @ VB
    smax2 = float(torch.linalg.svdvals(M)[0] ** 2)
    out["r8_vs_r64_nested"] = {"d": d, "phi_full": phi_full, "natural_gauge_phi": phi_nat, "haar_gauge_average_closed_form": hg, "orbit_range_phi_1_1_both_gauges": [0.0, smax2], "orbit_range_phi_1_1_A8_gauge_only_B64_natural": [0.0, float((VA @ VA.T @ VB[:, 0]).pow(2).sum())],
                              "paper_threshold": 0.5, "haar_average_phi_1_1_is_1_over_r_max": 1.0 / rB}

    # --- 3. 실제 게이지 변환 G로 궤도의 끝점을 만들어 phi(1, 1)을 다시 계산 ---
    # A8의 상위 방향을 B 쪽 1번 방향 u_B = VB[:, 0]에 최대로 맞추거나(최대), 직교하게(0) 돌린다.
    uB = VB[:, 0]
    c_max = VA.T @ uB
    c_max = c_max / c_max.norm()
    # 행 공간 안에서 uB와 직교인 단위벡터: 계수 공간에서 c_max에 직교
    g2 = torch.Generator().manual_seed(9)
    z = torch.randn(rA, generator=g2, dtype=DT)
    c_min = z - (z @ c_max) * c_max
    c_min = c_min / c_min.norm()
    res = {}
    for name, c in (("aligned", c_max), ("orthogonal", c_min)):
        Rp = rotation_with_first_column(c, 3)                    # R'의 첫 열 = c
        G = UA0 @ torch.diag(SA) @ Rp.T @ torch.diag(1 / SA) @ UA0.T
        Aprime = G @ A8                                          # 같은 ΔW를 주려면 B' = B G^-1
        VAp = m.right_singular(Aprime)
        res[name] = {"phi_1_1": float(m.phi(VAp, VB, 1, 1)), "phi_8_8": float(m.phi(VAp, VB, 8, 8)), "phi_8_64": float(m.phi(VAp, VB, 8, 64)),
                     "cond_G": float(torch.linalg.cond(G)), "A_row_space_unchanged": float((VAp @ VAp.T - VA @ VA.T).abs().max())}
    # 양쪽 게이지를 모두 돌려 phi(1, 1)을 최대로(M = V_A^T V_B의 최대 특이쌍에 맞춤) 만든다
    UM, SM, VMh = torch.linalg.svd(M)
    a_star, b_star = UM[:, 0], VMh[0]
    UB0, SB, _ = torch.linalg.svd(A64, full_matrices=False)
    RpA, RpB = rotation_with_first_column(a_star, 3), rotation_with_first_column(b_star, 4)
    GA = UA0 @ torch.diag(SA) @ RpA.T @ torch.diag(1 / SA) @ UA0.T
    GB = UB0 @ torch.diag(SB) @ RpB.T @ torch.diag(1 / SB) @ UB0.T
    res["both_gauges_aligned"] = {"phi_1_1": float(m.phi(m.right_singular(GA @ A8), m.right_singular(GB @ A64), 1, 1)), "sigma_max_M_sq": float(SM[0] ** 2),
                                  "phi_8_64": float(m.phi(m.right_singular(GA @ A8), m.right_singular(GB @ A64), 8, 64))}
    # 같은 ΔW 확인: B 임의, B' = B G^-1이면 B' A' = B A
    Bm = torch.randn(64, rA, generator=torch.Generator().manual_seed(4), dtype=DT)
    Rp = rotation_with_first_column(c_max, 3)
    G = UA0 @ torch.diag(SA) @ Rp.T @ torch.diag(1 / SA) @ UA0.T
    res["delta_W_unchanged_max_abs_diff"] = float((Bm @ torch.linalg.inv(G) @ (G @ A8) - Bm @ A8).abs().max())
    out["explicit_gauge_endpoints_r8_vs_r64"] = res

    # --- 4. 여러 (rA, rB) 조합의 1/max(rA, rB) 기준: phi_full = 1(포함)일 때 phi(1,1)의 하르 게이지 평균 ---
    out["haar_gauge_average_phi_1_1_nested_by_ranks"] = {f"rA={a},rB={b}": 1.0 / max(a, b) for a, b in ((1, 4), (4, 8), (8, 16), (8, 64), (16, 64), (64, 64))}
    (HERE / "r3_gauge_phi_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["group_average_vs_closed_form_rA3_rB4"], indent=0)[:600])
    print(json.dumps({k: out["r8_vs_r64_nested"][k] for k in ("phi_full", "natural_gauge_phi", "haar_gauge_average_closed_form", "orbit_range_phi_1_1_both_gauges", "orbit_range_phi_1_1_A8_gauge_only_B64_natural")}))
    print(json.dumps(out["explicit_gauge_endpoints_r8_vs_r64"]))


if __name__ == "__main__":
    main()
