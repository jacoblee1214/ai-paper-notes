"""논문의 인쇄 수치(부록 B 표 1–3, §4 노크아웃, 부록 C 표 4)를 다시 계산하고, 고정 시드 토이의 결정적 결과를 저장한다.

난수 표집은 없다. 토이는 minimal_impl.ResidualNet(seed=0)과 고정 입력 두 개, 그리고 손으로 쓴 게이트다.
실행: python3 analysis/recompute.py  -> analysis/recompute_results.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from scipy.stats import spearmanr

import minimal_impl as m

HERE = Path(__file__).resolve().parent

# 표 1 (arXiv v2 부록 B): 머리, 그룹, PIE, PIE 순위, NIE, NIE 순위, INT, 세 값의 95% CI 반폭(PIE, NIE, INT)
TABLE1 = [
    ("L9H9", "NMH", 2.575, 1, 0.294, 12, -2.281, 0.073, 0.037, 0.066),
    ("L9H6", "NMH", 1.085, 2, -0.473, 142, -1.558, 0.058, 0.029, 0.065),
    ("L10H0", "NMH", 0.821, 3, 0.378, 10, -0.443, 0.065, 0.037, 0.037),
    ("L10H10", "BNMH", 0.481, 4, 0.113, 20, -0.368, 0.031, 0.019, 0.020),
    ("L10H6", "BNMH", 0.309, 5, 0.177, 15, -0.132, 0.040, 0.031, 0.014),
    ("L10H1", "BNMH", 0.257, 6, 0.110, 21, -0.146, 0.029, 0.020, 0.013),
    ("L9H7", "BNMH", 0.154, 9, 0.336, 11, 0.181, 0.012, 0.020, 0.015),
    ("L10H2", "BNMH", 0.126, 11, 0.052, 29, -0.074, 0.031, 0.024, 0.013),
    ("L9H0", "BNMH", 0.076, 12, -0.024, 128, -0.100, 0.013, 0.008, 0.011),
    ("L11H9", "BNMH", 0.030, 16, 0.045, 33, 0.015, 0.018, 0.017, 0.003),
    ("L11H2", "BNMH", -0.361, 142, -0.359, 141, 0.002, 0.035, 0.033, 0.005),
    ("L11H10", "NNMH", -0.849, 143, -0.828, 143, 0.021, 0.040, 0.039, 0.006),
    ("L10H7", "NNMH", -1.614, 144, -1.249, 144, 0.365, 0.064, 0.057, 0.027),
    ("L8H10", "S-Inh", 0.254, 7, 0.960, 4, 0.706, 0.018, 0.036, 0.032),
    ("L7H9", "S-Inh", 0.197, 8, 0.991, 3, 0.794, 0.013, 0.033, 0.031),
    ("L7H3", "S-Inh", 0.127, 10, 0.505, 6, 0.378, 0.014, 0.024, 0.021),
    ("L8H6", "S-Inh", -0.021, 133, 1.214, 1, 1.236, 0.020, 0.060, 0.064),
    ("L3H0", "DTH", 0.000, 63, 0.544, 5, 0.544, 0.009, 0.018, 0.020),
    ("L0H10", "DTH", -0.012, 129, 0.172, 16, 0.184, 0.007, 0.016, 0.016),
    ("L0H1", "DTH", -0.142, 139, 0.181, 14, 0.322, 0.021, 0.025, 0.035),
    ("L5H5", "Induction", 0.020, 19, 1.082, 2, 1.062, 0.016, 0.034, 0.037),
    ("L5H9", "Induction", 0.006, 32, 0.380, 9, 0.374, 0.006, 0.029, 0.029),
    ("L6H9", "Induction", 0.001, 52, 0.443, 8, 0.442, 0.003, 0.033, 0.033),
    ("L5H8", "Induction", 0.001, 59, 0.106, 22, 0.106, 0.003, 0.011, 0.012),
    ("L4H11", "PTH", 0.001, 62, 0.451, 7, 0.451, 0.003, 0.023, 0.023),
    ("L2H2", "PTH", -0.008, 123, 0.059, 26, 0.067, 0.002, 0.007, 0.007),
]
# 표 2: 머리, NIE, xINT(NMH 묶음)
TABLE2_NIE_XINT_NMH = {
    "L10H10": (0.113, -0.015), "L10H6": (0.177, 0.097), "L10H1": (0.110, 0.017), "L9H7": (0.336, 0.028),
    "L10H2": (0.052, 0.260), "L9H0": (-0.024, 0.009), "L11H9": (0.045, 0.066), "L11H2": (-0.359, 0.596),
}
# 표 3: S-Inh 머리 x (DTH, Induction, PTH 9개 | NNMH L10H7, L11H10)
TABLE3 = {
    "L7H3": [-0.012, -0.064, -0.043, -0.067, -0.025, -0.046, -0.023, -0.004, -0.037, 0.173, 0.112],
    "L7H9": [-0.049, -0.099, -0.051, -0.240, -0.131, -0.072, -0.099, -0.012, -0.127, 0.366, 0.249],
    "L8H6": [-0.050, -0.167, -0.060, -0.503, -0.295, -0.087, -0.162, -0.031, -0.252, 0.630, 0.420],
    "L8H10": [-0.036, -0.116, -0.027, -0.203, -0.069, -0.018, -0.118, -0.013, -0.079, 0.447, 0.220],
}
# 표 4 (부록 C): 평균 소거 하의 MLP 쌍 xINT
TABLE4_MEAN = {"0x1": -0.286, "0x2": -0.391, "0x3": -0.361, "1x2": 0.216, "1x3": -0.039, "2x3": 0.134}


def table1_checks():
    rows = []
    for name, grp, pie, pr, nie, nr, intv, cp, cn, ci in TABLE1:
        resid = nie - pie - intv
        # 세 값이 각각 소수 셋째 자리에서 반올림되었으므로 |잔차| <= 0.0015
        rows.append({"head": name, "group": grp, "resid": round(resid, 6), "ok": abs(resid) <= 0.0015 + 1e-9})
    maxabs = max(abs(r["resid"]) for r in rows)
    nie_v = [r[4] for r in TABLE1]
    pie_v = [r[2] for r in TABLE1]
    rho = spearmanr(nie_v, pie_v).statistic
    return {"rows": rows, "max_abs_resid": maxabs, "all_within_rounding": all(r["ok"] for r in rows),
            "spearman_nie_pie_26_circuit_heads": float(rho)}


def table1_claims():
    d = {r[0]: r for r in TABLE1}
    bnmh_like = ["L10H10", "L10H6", "L10H1", "L9H0"]
    ctx = [r for r in TABLE1 if r[1] in ("DTH", "Induction", "PTH")]
    return {
        "four_name_mover_like_backups_pie_ranks": [d[h][3] for h in bnmh_like],
        "four_name_mover_like_backups_nie_ranks": [d[h][5] for h in bnmh_like],
        "l9h0_pie_nie_gap_logit": round(d["L9H0"][2] - d["L9H0"][4], 3),
        "context_nine_nie_ranks": sorted(r[5] for r in ctx),
        "context_nine_nie_in_top_half_of_26": sum(1 for r in ctx if r[5] <= 13),
        "context_nine_pie_ranks": sorted(r[3] for r in ctx),
        "context_nine_pie_in_top26": sum(1 for r in ctx if r[3] <= 26),
        "sinh_pie_range": [min(r[2] for r in TABLE1 if r[1] == "S-Inh"), max(r[2] for r in TABLE1 if r[1] == "S-Inh")],
        "int_sign_by_group": {g: [r[6] > 0 for r in TABLE1 if r[1] == g] for g in
                               ("NMH", "BNMH", "NNMH", "S-Inh", "DTH", "Induction", "PTH")},
        "l9h9_int_over_pie": round(d["L9H9"][6] / d["L9H9"][2], 4),
    }


def table2_checks():
    out = {h: round(nie + x, 3) for h, (nie, x) in TABLE2_NIE_XINT_NMH.items()}
    return {"nie_after_nmh_ablated": out}


def table3_checks():
    allneg = all(v < 0 for vals in TABLE3.values() for v in vals[:9])
    allpos = all(v > 0 for vals in TABLE3.values() for v in vals[9:])
    d = {r[0]: r[4] for r in TABLE1}
    return {"36_dth_ind_pth_pairs_all_negative": allneg, "8_nnmh_pairs_all_positive": allpos,
            "l10h7_nie_without_l8h6": round(d["L10H7"] + TABLE3["L8H6"][9], 3),
            "l11h10_nie_without_l8h6": round(d["L11H10"] + TABLE3["L8H6"][10], 3)}


def knockout_checks():
    """§4: 전부 지움 3.68, 회로만 4.75, 바깥만 1.44, xINT = -2.52, 회로를 지운 상태에서 바깥을 지움 +1.08(상승)."""
    nie_c, nie_cbar, all_ = 4.75, 1.44, 3.68
    xint_c = all_ - nie_c - nie_cbar
    return {"xINT_from_eq2": round(xint_c, 3), "paper_xINT": -2.52,
            "effect_of_ablating_outside_given_circuit_ablated": round(all_ - nie_c, 3),
            "difference_of_two_effects": round(nie_cbar - (all_ - nie_c), 3)}


def table4_checks():
    nie1, nie2, both = 0.374, 0.517, 1.107
    return {"xINT_1x2_from_eq2": round(both - nie1 - nie2, 3), "paper_1x2": TABLE4_MEAN["1x2"]}


def toy_results():
    net = m.ResidualNet(seed=0)
    g = torch.Generator().manual_seed(123)
    xa = torch.randn(net.d, generator=g, dtype=m.DT)
    xap = torch.randn(net.d, generator=g, dtype=m.DT)
    pp = m.PatchPair(net, xa, xap)
    heads = pp.heads()
    singles = {i: m.four_way(*pp.single(i)) for i in heads}
    ints_h, bound_ratio = {}, {}
    for i in heads:
        zp, dM, dB, psi = pp.mediator_bypass(i)
        val, hmax = m.int_by_hessian(psi, zp, dM, dB, 16)
        ints_h[i] = float(val)
        bound_ratio[str(i)] = float(dM.norm() * dB.norm()) * hmax / abs(float(val))
    # 보간 (그림 2): INT(s)/s
    zp, dM, dB, psi = pp.mediator_bypass(heads[-1])
    interp = {str(s): float(m.int_interpolated(psi, zp, dM, dB, s)) / s for s in (1.0, 0.5, 0.1, 0.01, 0.001)}
    # 곡률 스케일
    gains = {}
    for gain in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6):
        n2 = m.ResidualNet(seed=0, gain=gain)
        p2 = m.PatchPair(n2, xa, xap)
        gains[str(gain)] = max(abs(float(m.four_way(*p2.single(i))["int"])) for i in p2.heads())
    # 정리 4.1 전수 (64개 부분집합)
    Y = pp.noising_table()
    res41 = max(abs(float(m.theorem41_residual(Y, C))) for C in m.subsets(heads))
    # clamped 관계 (임베딩 포함)
    cl = pp.clamped()
    Yc = cl.table()
    rel = max(abs(float(m.four_way(*cl.single(i))["int"]) - float(m.int_from_cross(Yc, net.comps, i))) for i in net.comps)
    # 재계산 방식의 헤드 INT와 노이징 표의 -sum xINT가 얼마나 다른가 (clamped 관계가 재계산에서는 깨진다)
    gap = {i: float(singles[i]["int"]) - float(m.int_from_cross(Y, heads, i)) for i in heads}
    return {
        "per_head_nie_pie_int": {str(i): {k: float(v) for k, v in singles[i].items()} for i in heads},
        "int_by_hessian_quadrature_n16": {str(i): ints_h[i] for i in heads},
        "curvature_bound_over_abs_int": bound_ratio,
        "max_abs_diff_corners_vs_hessian": max(abs(ints_h[i] - float(singles[i]["int"])) for i in heads),
        "int_over_s_interpolation_last_head": interp,
        "max_abs_int_by_gain": gains,
        "theorem41_max_residual_all_64_subsets": res41,
        "clamped_int_equals_minus_sum_xint_max_resid": rel,
        "recompute_semantics_gap_int_minus_minus_sum_xint_heads_only": {str(k): v for k, v in gap.items()},
        "n_xint_terms": {"k=6": m.n_xint_terms(6), "k=26": m.n_xint_terms(26), "k=144": str(m.n_xint_terms(144))},
    }


def affine_path_overlap():
    """완전 아핀 모형: 단일 헤드 INT는 0이지만 서로 다른 층 헤드 쌍의 xINT는 0이 아니다(경로 겹침)."""
    net = m.ResidualNet(seed=0, linear=True)
    g = torch.Generator().manual_seed(5)
    p = m.PatchPair(net, torch.randn(net.d, generator=g, dtype=m.DT), torch.randn(net.d, generator=g, dtype=m.DT))
    Y = p.noising_table()
    low, high = [1, 2, 3], [4, 5, 6]
    return {
        "max_abs_single_head_int": max(abs(float(m.four_way(*p.single(i))["int"])) for i in p.heads()),
        "max_abs_xint_cross_layer_pairs": max(abs(float(m.xint(Y, {i, j}))) for i in low for j in high),
        "max_abs_xint_same_layer_pairs": max(abs(float(m.xint(Y, {i, j}))) for grp in (low, high) for i in grp for j in grp if i < j),
        "max_abs_xint_all_subsets_size_ge2": max(abs(float(m.xint(Y, T))) for T in m.subsets(p.heads()) if len(T) >= 2),
    }


def gate_results():
    out = {}
    for name, g in (("AND", m.and_gate()), ("OR", m.or_gate()), ("AND3", m.and3_gate()), ("KNOCKOUT", m.knockout_gate())):
        Y, per = m.effects_table(g)
        comps = g.comps
        d = {"per_component": {str(i): {k: str(v) for k, v in per[i].items()} for i in comps},
             "xINT": {"".join(map(str, sorted(T))): str(m.xint(Y, T)) for T in m.subsets(comps) if len(T) >= 2},
             "Y": {"".join(map(str, sorted(S))) or "empty": str(v) for S, v in Y.items()}}
        out[name] = d
    return out


def main():
    res = {
        "table1": table1_checks(),
        "table1_claims": table1_claims(),
        "table2": table2_checks(),
        "table3": table3_checks(),
        "knockout_section4": knockout_checks(),
        "table4_appendix_c": table4_checks(),
        "toy_residual_net_seed0": toy_results(),
        "affine_net_path_overlap": affine_path_overlap(),
        "gates": gate_results(),
    }
    (HERE / "recompute_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote recompute_results.json")


if __name__ == "__main__":
    main()
