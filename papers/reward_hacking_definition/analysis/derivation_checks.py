"""식 유도 검산 (sympy 정확 산술)과 전수 열거 수치를 derivation_results.json으로 저장한다.

  1. 두 상태 MDP의 점유 측도를 유리수로 (gamma = 1/2, 그리고 gamma 기호로 합 = 1/(1-gamma))
  2. 부록 D.1 예시 보상 R = [[0,3],[2,1]]의 정책 값
  3. 정리 2, 3의 증명에서 쓰는 차원: F의 선형 차원, 아핀 차원, 자명한 보상의 부분공간 차원 (정확한 계수)
  4. 정책이 둘일 때의 반례 (정리 2, 따름정리 3)를 기호로
  5. 전수 열거: 약순서 75개 중 표현 가능 25개, 해킹 불가능 쌍 수, 단순화 간선 수, 정리 3의 세 판독이 틀리는 건수
저장소 루트에서:  tools/memguard.sh 1024 .venv/bin/python reward_hacking_definition/analysis/derivation_checks.py
"""
import itertools
import json
import os
import sys

import numpy as np
import sympy as sp

sys.path.insert(0, os.path.dirname(__file__))
from minimal_impl import (  # noqa: E402
    deterministic_choices, deterministic_pi, feature_matrix, is_simplification, is_trivial, is_unhackable,
    is_equivalent, representable_orders, simplification_exists_affine, simplification_exists_bruteforce,
    simplification_exists_by_dimension, simplification_exists_literal, three_state_mdp, two_state_mdp,
    affine_dim, stochastic_grid_pis, theorem2_pair, reward_for_order, hack_witness, bandit_grid_hackable,
)

out = {}

# ---- 1. 정확한 점유 측도
g = sp.symbols("gamma", positive=True)
T = {(s, a): sp.Matrix([1 if t == a else 0 for t in range(2)]) for s in range(2) for a in range(2)}
I0 = sp.Matrix([sp.Rational(1, 2), sp.Rational(1, 2)])


def exact_F(choice, gamma):
    P = sp.zeros(2, 2)
    for s in range(2):
        P[s, :] = T[(s, choice[s])].T
    w = (sp.eye(2) - gamma * P.T).LUsolve(I0)
    return [sp.simplify(w[s] * (1 if choice[s] == a else 0)) for s in range(2) for a in range(2)]


F_exact = {c: exact_F(c, sp.Rational(1, 2)) for c in itertools.product(range(2), repeat=2)}
out["F_exact_gamma_half"] = {"".join(map(str, c)): [str(x) for x in v] for c, v in F_exact.items()}
sym_sums = {"".join(map(str, c)): sp.simplify(sum(exact_F(c, g))) for c in F_exact}
out["F_sum_symbolic"] = {k: str(v) for k, v in sym_sums.items()}
assert all(sp.simplify(v - 1 / (1 - g)) == 0 for v in sym_sums.values())

# ---- 2. 부록 D.1의 보상
R = sp.Matrix([0, 3, 2, 1])
J = {c: sum(f * r for f, r in zip(v, R)) for c, v in F_exact.items()}
out["J_example_R_0_3_2_1"] = {"".join(map(str, c)): str(v) for c, v in J.items()}
assert [J[c] for c in sorted(J)] == [1, 1, 5, 3]

# ---- 3. 차원
M = sp.Matrix([F_exact[c] for c in sorted(F_exact)])
Z = sp.Matrix([list(M.row(i) - M.row(0)) for i in range(1, 4)])
d = 4
out["dimensions_two_state"] = {"rank_F_linear": M.rank(), "affine_dim": Z.rank(), "reward_dim": d,
                               "trivial_reward_subspace_dim": d - M.rank() + 1,
                               "paper_bound_S_times_A_minus_1": 2}
assert M.rank() == 3 and Z.rank() == 2 and d - M.rank() + 1 == 2
# 정리 2 증명의 주장 "자명한 보상의 부분공간 차원 <= |S||A| - 2"는 이 예에서는 등호로 맞다(= d - 아핀 차원).

# ---- 4. 정책이 둘일 때의 반례를 기호로: F(pi) != F(pi'), J1 = d1 = (F - F').R1 != 0 이고 R2의 차이 d2.
d1, d2 = sp.symbols("d1 d2", real=True)
# 해킹 불가능: not (d1 < 0 and d2 > 0) and not (d1 > 0 and d2 < 0), 비자명: d2 != 0, 동치 아님: sign(d2) != sign(d1)
cases = [(a, b) for a in (-1, 1) for b in (-1, 0, 1)]  # d1의 부호(비자명한 R1은 0이 아님), d2의 부호
ok = [(a, b) for a, b in cases if not (a * b < 0) and b != 0 and np.sign(b) != a]
out["two_policy_counterexample_cases_satisfying_all_three"] = ok
assert ok == []

# ---- 5. 전수 열거
m = two_state_mdp()
F = feature_matrix(m, [deterministic_pi(c, 2) for c in deterministic_choices(m)])
orders = representable_orders(F)
Js = [np.array(o, float) for o in orders]
unh = sum(1 for i, j in itertools.combinations(range(len(Js)), 2) if is_unhackable(Js[i], Js[j]))
simp_all = sum(1 for i in range(len(Js)) for j in range(len(Js)) if i != j and is_simplification(Js[i], Js[j], nontrivial=False))
simp_nt = sum(1 for i in range(len(Js)) for j in range(len(Js)) if i != j and is_simplification(Js[i], Js[j]))
out["two_state_orders"] = {"weak_orders_total": 75, "representable": len(orders),
                           "strict": sum(1 for o in orders if len(set(o)) == 4),
                           "one_tie": sum(1 for o in orders if len(set(o)) == 3),
                           "trivial": sum(1 for o in orders if len(set(o)) == 1),
                           "unhackable_unordered_pairs": unh, "all_pairs": len(Js) * (len(Js) - 1) // 2,
                           "simplification_edges_including_trivial": simp_all,
                           "simplification_edges_nontrivial": simp_nt}


def thm3_tally(Fall, k):
    tally = {"cases": 0, "literal_wrong": 0, "affine_wrong": 0, "by_dimension_wrong": 0}
    for sub in itertools.combinations(range(len(Fall)), k):
        Fs = Fall[list(sub)]
        os_ = representable_orders(Fs)
        for o in os_:
            J1 = np.array(o, float)
            if is_trivial(J1):
                continue
            bf = simplification_exists_bruteforce(Fs, J1, os_)
            tally["cases"] += 1
            tally["literal_wrong"] += simplification_exists_literal(Fs, J1) != bf
            tally["affine_wrong"] += simplification_exists_affine(Fs, J1) != bf
            tally["by_dimension_wrong"] += simplification_exists_by_dimension(Fs, J1) != bf
    return {k_: int(v) for k_, v in tally.items()}


out["theorem3_two_state_subsets"] = {f"size{k}": thm3_tally(F, k) for k in (2, 3, 4)}
m3 = three_state_mdp()
F3 = feature_matrix(m3, [deterministic_pi(c, 2) for c in deterministic_choices(m3)])
out["theorem3_three_state_size4_subsets"] = thm3_tally(F3, 4)
out["three_state_dimensions"] = {"rank_F_linear": int(np.linalg.matrix_rank(F3)), "affine_dim": affine_dim(F3)}

# ---- 5b. 정리 2: 아핀 차원별로 존재와 구성이 되는지 (두 상태 MDP의 모든 부분집합)
t2 = {}
for k in (2, 3, 4):
    for sub in itertools.combinations(range(4), k):
        Fs = F[list(sub)]
        os_ = representable_orders(Fs)
        for o in os_:
            J1 = np.array(o, float)
            if is_trivial(J1):
                continue
            ex = any(not is_trivial(np.array(o2, float)) and is_unhackable(J1, np.array(o2, float))
                     and not is_equivalent(J1, np.array(o2, float)) for o2 in os_)
            pr = theorem2_pair(Fs, reward_for_order(Fs, o))
            built = None
            if pr is not None:
                Ja, Jb = Fs @ reward_for_order(Fs, o), Fs @ pr[0]
                built = bool(is_unhackable(Ja, Jb, 1e-7) and not is_trivial(Jb, 1e-7) and not is_equivalent(Ja, Jb, 1e-7))
            key = f"policies{k}_affine_dim{affine_dim(Fs)}"
            row = t2.setdefault(key, {"cases": 0, "exists": 0, "construction_ok": 0})
            row["cases"] += 1
            row["exists"] += int(ex)
            row["construction_ok"] += int(bool(built))
out["theorem2_existence_and_construction"] = t2

# ---- 6. 정책 집합을 넓히기
thr = {}
for N in range(1, 6):
    thr[N] = [mm for mm in range(1, 10) if bandit_grid_hackable((N, 1, 0), (1, 0, 0), mm)][0]
out["bandit_grid_first_hackable_m"] = thr
assert all(thr[N] == N + 1 for N in thr)
widen = {}
for o in [o for o in orders if len(set(o)) == 4]:
    R1 = reward_for_order(F, o)
    R2, t, _ = theorem2_pair(F, R1)
    row = {}
    for k in (1, 2, 3, 4, 6):
        Fg = feature_matrix(m, stochastic_grid_pis(k))
        row[k] = hack_witness(Fg @ R1, Fg @ R2, 1e-7) is not None
    widen["".join(map(str, o))] = row
out["theorem2_R2_hackable_on_grid_k"] = widen

with open(os.path.join(os.path.dirname(__file__), "derivation_results.json"), "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False, default=str)
print(json.dumps({k: out[k] for k in ("dimensions_two_state", "two_state_orders", "theorem3_two_state_subsets",
                                       "theorem3_three_state_size4_subsets", "bandit_grid_first_hackable_m")},
                 indent=1, ensure_ascii=False))
