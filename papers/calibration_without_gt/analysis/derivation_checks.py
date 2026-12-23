"""식 유도 검산(sympy). 결과는 derivation_results.json. 실행: python3 derivation_checks.py"""
import json
from pathlib import Path

import sympy as sp

HERE = Path(__file__).resolve().parent
out = {}
K = 3
q = sp.symbols("q0:3", positive=True)
p = sp.symbols("p0:3", positive=True)
v = sp.symbols("v0:3", positive=True)
qs, ps, vs = sp.Matrix(q), sp.Matrix(p), sp.Matrix(v)
e = [sp.Matrix([1 if i == j else 0 for i in range(K)]) for j in range(K)]
simplex = {q[2]: 1 - q[0] - q[1], p[2]: 1 - p[0] - p[1], v[2]: 1 - v[0] - v[1]}

losses = {
    "brier": (lambda qq, y: sum((qq[i] - (1 if i == y else 0)) ** 2 for i in range(K)),
              lambda qq: sum(x ** 2 for x in qq) - 1, lambda qq: 2 * sp.Matrix(qq)),
    "log": (lambda qq, y: -sp.log(qq[y]),
            lambda qq: sum(x * sp.log(x) for x in qq), lambda qq: sp.Matrix([sp.log(x) + 1 for x in qq])),
}


def Gfun(name, qq):
    return losses[name][1](qq)


def grad(name, qq):
    return losses[name][2](qq)


for name, (ell, G, gG) in losses.items():
    res = {}
    # (a) G(q) = -E_{Y~q} ℓ(q, Y)
    expr = G(q) + sum(q[y] * ell(q, y) for y in range(K))
    res["G_equals_minus_expected_loss"] = sp.simplify(expr.subs(simplex)) == 0
    # (b) Savage 표현 ℓ(q,y) = -( G(q) + <∇G(q), e_y - q> )   (보조정리 B.1; 괄호가 없으면 성립하지 않음)
    ok = all(sp.simplify((ell(q, y) + (G(q) + (gG(q).T * (e[y] - qs))[0])).subs(simplex)) == 0 for y in range(K))
    res["savage_representation"] = ok
    # (c) 후회 = Bregman: E_{Y~p}[ℓ(q,Y)-ℓ(p,Y)] = G(p)-G(q)-<∇G(q), p-q>   (식 6)
    reg = sum(p[y] * (ell(q, y) - ell(p, y)) for y in range(K))
    breg = G(p) - G(q) - (gG(q).T * (ps - qs))[0]
    res["regret_equals_bregman"] = sp.simplify((reg - breg).subs(simplex)) == 0
    # (d) 세 점 항등식 (보조정리 B.4의 증명): D(v,q0) - D(v,p) - D(p,q0) = <∇G(p) - ∇G(q0), v - p>
    D = lambda a, b: G(a) - G(b) - (gG(b).T * (sp.Matrix(a) - sp.Matrix(b)))[0]
    three = D(v, q) - D(v, p) - D(p, q) - (((gG(p) - gG(q)).T) * (vs - ps))[0]
    res["three_point_identity"] = sp.simplify(three.subs(simplex)) == 0
    out[name] = res

# 식 1: ℓ((a,c),y) = -1[y=a] + (c - 1[y=a])^2 = c^2 - 2c·1[y=a] (1[.]^2 = 1[.])
c = sp.symbols("c")
out["eq1_identity"] = {i: sp.simplify((-i + (c - i) ** 2) - (c ** 2 - 2 * c * i)) == 0 for i in (0, 1)}
# D.5: min_c E_{Y~q}[c^2 - 2c 1[y=a]] = min_c (c - q_a)^2 - q_a^2  -> c = q_a, 값 -q_a^2
qa = sp.symbols("q_a")
f = c ** 2 - 2 * c * qa
cstar = sp.solve(sp.diff(f, c), c)[0]
out["D5_conf_bayes_risk"] = {"c_star": str(cstar), "value": str(sp.simplify(f.subs(c, cstar)))}

# 예제 1.1: 임의의 확장(집단 A, B의 실제 사건 비율 a, b)에서 이득 = D(η,q) - D(η,h*)  (클래스 합 Brier, 이진: ||η-q||^2 = 2(η1-q1)^2)
a, b = sp.symbols("a b")
gain = sp.Rational(1, 2) * (2 * ((a - sp.Rational(1, 10)) ** 2 - (a - sp.Rational(2, 10)) ** 2)) \
    + sp.Rational(1, 2) * (2 * ((b - sp.Rational(7, 10)) ** 2 - (b - sp.Rational(8, 10)) ** 2))
gain = sp.expand(gain)
mu = sp.symbols("mu")
g_mu = sp.simplify(gain.subs({a: 2 * mu - b}))
out["example_1_1"] = {"gain_closed_form": str(gain), "gain_at_a_plus_b_eq_1": str(sp.simplify(gain.subs(b, 1 - a))),
                      "gain_in_terms_of_true_rate_mu": str(g_mu), "break_even_mu": str(sp.solve(sp.Eq(g_mu, 0), mu)[0]),
                      "eps_ref_at_break_even": str(2 * abs(sp.solve(sp.Eq(g_mu, 0), mu)[0] - sp.Rational(1, 2)))}
# 정리 C.1: Brier에서 B^2 = 4A, 충분조건 A > B sqrt(eps) <=> eps < A/4
A = sp.symbols("A", positive=True)
eps = sp.symbols("epsilon", positive=True)
Bsym = 2 * sp.sqrt(A)
out["thm_C1_brier"] = {"B": "2*sqrt(A)", "condition": str(sp.solve(sp.Eq(A, Bsym * sp.sqrt(eps)), eps)[0])}
(HERE / "derivation_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
