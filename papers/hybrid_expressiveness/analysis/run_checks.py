"""201 검산 스크립트. 학습 없음, CPU, 결정적(무작위 없음). 결과는 results.json.

실행: python3 run_checks.py   (analysis 폴더에서, torch와 numpy 필요, 입력 100만 개 열거 포함 약 10-20초)
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimal_impl import (  # noqa: E402
    FuncCompTask, HandWeightedTransformer, Thm11Constants, condition_12_lhs, counting_threshold_n,
    covered_by_theorem_1_1, eva_state_report, evaluate_exhaustive, final_margin, induction_excess,
    linear_state_bits, paper_intermediate_bound, phi_binary, phi_onehot, sparse_bits_lower_bound,
    twosum_linear_bits, twosum_prefix_classes,
)

OUT = {}

# 1. (L+1)층 구성: 모든 입력 열거
rows = []
for m, ns in [(2, [2]), (3, [1]), (1, [3]), (2, [1, 1]), (2, [1, 2]), (2, [2, 1])]:
    t = FuncCompTask(m, ns)
    total, correct, dev = evaluate_exhaustive(t, HandWeightedTransformer(t), chunk=8192)
    rows.append({"m": m, "ns": ns, "L": t.L, "tokens": t.n_tokens, "layers": t.L + 1,
                 "inputs": total, "correct": correct, "max_read_dev": dev})
OUT["construction_exhaustive"] = rows

# 2. 통제 실험
t = FuncCompTask(2, [2])
ctl = {}
for name, model in [("drop_copy_layer", HandWeightedTransformer(t, ablate_copy=True)),
                    ("beta_0.5", HandWeightedTransformer(t, beta=0.5)),
                    ("beta_8", HandWeightedTransformer(t, beta=8.0)),
                    ("beta_40", HandWeightedTransformer(t, beta=40.0))]:
    total, correct, dev = evaluate_exhaustive(t, model)
    ctl[name] = {"inputs": total, "correct": correct, "max_read_dev": dev}
OUT["controls_m2_n2"] = ctl

# 3. 함수 평가: 선형 attention 상태와 충돌
eva = []
for n in (3, 4, 5):
    for name, codes in (("binary", phi_binary(n)), ("onehot", phi_onehot(n))):
        r = eva_state_report(n, codes)
        r["features"] = name
        r["certificate"] = None if r["certificate"] is None else [list(r["certificate"][0]), list(r["certificate"][1]), r["certificate"][2]]
        eva.append(r)
OUT["eva_linear_state"] = eva

# 4. 개수 세기 손익분기 (정리 A.3: L H d(d+1) p < n log2 n 이면 못 푼다)
cfgs = [("H=32,d=128,p=16", 32, 128, 16), ("H=16,d=128,p=16", 16, 128, 16), ("H=16,d=128,p=32", 16, 128, 32),
        ("H=8,d=64,p=16", 8, 64, 16)]
rows = []
for name, H, d, p in cfgs:
    bits = linear_state_bits(H, d, p)
    rows.append({"config": name, "state_bits_per_layer": bits,
                 "n_star_by_layers": {str(Ll): counting_threshold_n(Ll * bits) for Ll in (1, 4, 24, 100)}})
OUT["counting_threshold"] = rows

# 5. 2-Sum, 희소 attention
OUT["twosum_classes"] = [{"M": M, "B": B, "classes": twosum_prefix_classes(M, B)} for M, B in [(6, 3), (8, 3), (7, 2)]]
OUT["sparse_bits"] = [{"n": n, "B": B, "log2_sum_binom": round(sparse_bits_lower_bound(n, B), 3),
                       "B_log2_n_over_B": round(B * math.log2(n / B), 3)} for n, B in [(1024, 8), (4096, 16), (65536, 64)]]

OUT["twosum_linear_bits"] = [{"n": n, "n_log2_n": n * math.log2(n), "M=n^2": round(twosum_linear_bits(n * n, n), 1),
                              "M=2n": round(twosum_linear_bits(2 * n, n), 1), "M=4n": round(twosum_linear_bits(4 * n, n), 1)}
                             for n in (64, 256, 1024)]

# 6. 정리 1.1 상수
rows = []
for L in (2, 3, 4):
    for q in (2, 2 ** 16):
        c = Thm11Constants(L, q)
        n = c.input_length()
        row = {"L": L, "q": q, "log2_n": round(math.log2(n), 1), "log2_bound": 4 * 16 ** L * math.log2(q),
               "n_le_bound": n <= c.length_bound(), "linear_layers_2^(3L^2)": 2 ** (3 * L * L)}
        if L <= 3:
            row["final_margin_log10"] = round(math.log10(final_margin(c)), 2)
        gaps = {}
        for l in range(2, L):
            diff, rel = induction_excess(c, l)
            gaps[str(l)] = rel  # 계수 4에서 (필요-허용)/허용의 log2
        row["induction_excess_log2"] = gaps
        rows.append(row)
OUT["theorem_constants"] = rows

bad12, bad_paper = 0, []
grid = 0
for L in (2, 3, 4):
    for H in (1, 2, 8, 32):
        for d in (1, 2, 16, 128, 1024):
            for p in (1, 16):
                if H * d * p < 2:
                    continue
                grid += 1
                c = Thm11Constants(L, H * d * p)
                lhs = max(condition_12_lhs(H, d, p, L, u) for u in range(1, L))
                bad12 += lhs > c.sqrtK
                if lhs > paper_intermediate_bound(H, d, p, L):
                    bad_paper.append([L, H, d, p])
OUT["condition_12"] = {"grid_points": grid, "violations_of_eq12": bad12,
                       "paper_intermediate_bound_fails": len(bad_paper), "examples": bad_paper[:4]}

# 7. 실제 모델과 비교
real = [("Jamba(52B, 32층)", 4, 28), ("Nemotron-H 8B(52층)", 4, 24), ("Nemotron-H 56B(118층)", 10, 54)]
rows = []
for name, nfull, nlin in real:
    rows.append({"model": name, "full_layers": nfull, "linear_layers": nlin,
                 "hops_by_our_construction": nfull - 1, "linear_per_full": round(nlin / nfull, 2)})
OUT["real_models"] = rows
q16 = 2 ** 16
OUT["min_length_for_theorem"] = [{"L": L, "linear_layers_needed": 2 ** (3 * L * L),
                                  "log2_min_n_at_Hdp=2^16": 4 * 16 ** L * 16} for L in (2, 3, 4, 5)]
OUT["coverage"] = {
    "FLLL x3 (L=4)": covered_by_theorem_1_1("FLLLFLLLFLLL", 4),
    "LLLFLLLFLLL (L=3, 첫 층 선형)": covered_by_theorem_1_1("LLLFLLLFLLL", 3),
}

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w", encoding="utf-8") as f:
    json.dump(OUT, f, ensure_ascii=False, indent=1)
print(json.dumps({k: OUT[k] for k in ("construction_exhaustive", "controls_m2_n2")}, ensure_ascii=False)[:1500])
