"""03 절의 식 유도 검산(sympy 기호 계산 + 고정 수치). 난수·표집 없음.
실행: python semantic_uncertainty/analysis/derivation_checks.py  -> derivation_results.json
"""
import itertools
import json
import os
import sys

import sympy as sp

sys.path.insert(0, os.path.dirname(__file__))
import minimal_impl as m  # noqa: E402

out = {}
p, q, a, b, c = sp.symbols("p q a b c", positive=True)


def H(*ps):
    return -sum(x * sp.log(x) for x in ps)


# D1. 사슬 규칙: H(S) - H(C) = sum_c P(c) H(S | c)  (군집 {a,b}, {c}), a+b+c 임의의 양수 확률(정규화 전 식으로 검산)
tot = a + b + c
HS = H(a / tot, b / tot, c / tot)
HC = H((a + b) / tot, c / tot)
Hcond = ((a + b) / tot) * H(a / (a + b), b / (a + b)) + (c / tot) * 0
diff = sp.simplify(sp.expand_log(HS - HC - Hcond, force=True))
out["D1_chain_rule_symbolic_zero"] = bool(diff == 0)


# D2. 식 4의 기댓값(참 p(c) 사용, M개 독립 추출): K=2, M=1,2,3 기호 계산
def eq4_expect(probs, M):
    K = len(probs)
    tot = 0
    for tup in itertools.product(range(K), repeat=M):
        w = sp.prod([probs[i] for i in tup])
        dist = sorted(set(tup))
        tot += w * sum(-sp.log(probs[i]) for i in dist) / len(dist)
    return tot


p2 = [p, 1 - p]
res = {}
for M in (1, 2, 3, 4):
    e = eq4_expect(p2, M)
    d = sp.simplify(sp.expand_log(e - H(p, 1 - p), force=True))
    res[f"M={M}"] = str(d)
out["D2_K2_eq4_minus_H_symbolic"] = res
# 균형 p=1/2에서 M=3 편향 0, p=4/5에서 양수
e3 = sp.simplify(eq4_expect(p2, 3) - H(p, 1 - p))
out["D2_K2_M3_bias_at_half"] = float(e3.subs(p, sp.Rational(1, 2)))
out["D2_K2_M3_bias_at_4_5"] = float(e3.subs(p, sp.Rational(4, 5)))
# M=3 닫힌 식: E = -(p^3+1.5pq) log p - (q^3+1.5pq) log q
closed = -(p**3 + sp.Rational(3, 2) * p * (1 - p)) * sp.log(p) - ((1 - p) ** 3 + sp.Rational(3, 2) * p * (1 - p)) * sp.log(1 - p)
out["D2_K2_M3_closed_form_matches"] = bool(sp.simplify(sp.expand_log(eq4_expect(p2, 3) - closed, force=True)) == 0)

# K=3, M=2: 불편
pp = sp.symbols("p1 p2 p3", positive=True)
e32 = eq4_expect(list(pp), 2)
out["D2_K3_M2_unbiased"] = bool(sp.simplify(sp.expand_log(e32 - H(*pp), force=True).subs(pp[2], 1 - pp[0] - pp[1])) == 0)

# D3. M -> infinity 극한: |D| -> K 이므로 -(1/K) sum log p_c, 균등일 때만 H
out["D3_limit_eq4_p=(0.8,0.2)"] = float(-(sp.log(sp.Rational(4, 5)) + sp.log(sp.Rational(1, 5))) / 2)
out["D3_H_p=(0.8,0.2)"] = float(H(sp.Rational(4, 5), sp.Rational(1, 5)))
out["D3_numeric_M400"] = m.exact_expectations([0.8, 0.2], 400)["eq4_distinct"]

# D4. 표 1 재계산(자연로그)
t1 = {"scenario1_entropy": m.shannon([0.5, 0.4, 0.1]), "scenario2_semantic_entropy": m.shannon([0.9, 0.1])}
out["D4_table1"] = t1

# D5. 식 4 정의에서 합치기가 단조가 아닌 반례와 Shannon 판의 값
lp = [0.45, 0.45, 0.05, 0.05]
import numpy as np  # noqa: E402

L = np.log(lp)
out["D5_merge_counterexample"] = {
    "eq4_before": m.se_eq4(L, [0, 1, 2, 3]),
    "eq4_after_merge_two_large": m.se_eq4(L, [0, 0, 1, 2]),
    "shannon_before": m.se_shannon(L, [0, 1, 2, 3]),
    "shannon_after": m.se_shannon(L, [0, 0, 1, 2]),
}

# D6. 길이 정규화 확률은 합이 1이 아니다: 같은 문장 10개, 기하 평균 확률 0.5
out["D6_unnormalised_mass"] = {
    "mass": 10 * 0.5,
    "eq4_value": m.se_eq4(np.log([0.5] * 10), [0] * 10),
    "code_value_shift5": m.se_official_code(np.log([0.5] * 10), [0] * 10),
    "shannon_value": m.se_shannon(np.log([0.5] * 10), [0] * 10),
}

# D7. 비추이 함의에서의 군집 수: 세 알고리즘(그래프 {(0,3),(2,3)})
eqf = lambda i, j: {(0, 3), (3, 0), (2, 3), (3, 2)}.__contains__((i, j))  # noqa: E731
out["D7_three_algorithms"] = {
    "first_member": sorted(map(sorted, m.cluster_first_member(4, eqf))),
    "pairwise_overwrite": sorted(map(sorted, m.cluster_pairwise_overwrite(4, eqf))),
    "components": sorted(map(sorted, m.cluster_components(4, eqf))),
    "pairwise_overwrite_over_24_orders_distinct": len(
        {m.cluster_pairwise_overwrite(4, eqf, order=o) for o in itertools.permutations(range(4))}
    ),
}

# D8. 표본 6개의 분할 수(Bell 수)
out["D8_bell6"] = sum(1 for _ in m.set_partitions(range(6)))

here = os.path.dirname(__file__)
json.dump(out, open(os.path.join(here, "derivation_results.json"), "w"), indent=1, ensure_ascii=False, default=str)
print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
