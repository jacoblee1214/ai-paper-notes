"""Semantic Self-Verification(SSV) 논문(EACL 2026)의 환원과 몇 가지 주장을 작은 사례로 검산한다.

CPU 수 초, 표준 라이브러리만 쓴다(그림은 plot_figures.py가 결과 JSON에서 그린다).
실행: OMP_NUM_THREADS=1 python3 -I ssv_toy.py   -> ssv_toy_results.json

검사 항목
  A. 부록 A의 환원 (3-SAT -> SSV): 구성한 (S_phi, F_phi)의 판정이 원래 식의 충족 가능성과 같은가(양방향),
     구성 크기, 인증서 왕복(해석 <-> 배정), 퇴화 사례(빈 식, 한 변수가 두 번 나오는 절, 항진 절)
  B. 5절 예시의 제약 구조: 이항 함의(2-절)라서 다항 시간에 풀리는가(2-SAT, 함의 그래프 SCC)
  C. 8절 의미적 유일성(SU): 형식 정의의 공허한 참, 모호성(Ambiguity)의 NP-난해성 환원, SU = 모호성의 여집합
  D. 최악 경우 대 전형 사례: 무작위 3-SAT에서 DPLL 결정 횟수(절/변수 비 alpha에 따라), 인증서 검사 비용
"""
import itertools
import json
import random
import statistics
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "ssv_toy_results.json"
RNG = random.Random(20260206)

# ---------------------------------------------------------------- SSV 구조 (논문 4.2절)
# 용어 t_i (i = 0..n-1), 의미 sigma_i^0, sigma_i^1. 제약 SC_j = 부분집합 위의 조건.
# 부록 A.2 3단계: 절 C_j의 각 리터럴이 "term k가 sigma_k^b를 가진다"는 조건 하나가 된다.
# SC_j는 이 세 조건 중 하나라도 성립하면 만족.


def build_ssv_from_3cnf(n, clauses):
    """clauses: list of tuples of 3 literals; literal = +k (x_k) or -k (not x_k), k = 1..n.
    반환: (T, Sigma, Cons). Cons[j] = list of (term_index, meaning_bit) 세 쌍. 환원의 전부."""
    T = list(range(n))
    Sigma = [(i, b) for i in range(n) for b in (0, 1)]
    Cons = []
    for cl in clauses:
        conds = []
        for lit in cl:
            k = abs(lit) - 1
            conds.append((k, 1 if lit > 0 else 0))  # x_k -> sigma_k^1, not x_k -> sigma_k^0
        Cons.append(conds)
    return T, Sigma, Cons


def V(I, Cons):
    """검증 함수: 해석 I(길이 n의 0/1 튜플)가 모든 제약을 만족하는가. 비용 O(m)."""
    return all(any(I[k] == b for k, b in conds) for conds in Cons)


def ssv_decide(n, Cons):
    """S_phi의 주장 '모든 제약을 동시에 만족하는 해석이 존재한다'의 참 거짓. 전수 2^n."""
    return any(V(I, Cons) for I in itertools.product((0, 1), repeat=n))


def sat_decide(n, clauses):
    """3-SAT을 환원과 독립적으로 판정: 리터럴 값을 직접 평가한다(SSV 구조를 쓰지 않음)."""
    for A in itertools.product((False, True), repeat=n):
        ok = True
        for cl in clauses:
            if not any((A[abs(l) - 1] if l > 0 else not A[abs(l) - 1]) for l in cl):
                ok = False
                break
        if ok:
            return True
    return False


def rand_clause(n, distinct=True):
    if distinct:
        vs = RNG.sample(range(1, n + 1), 3)
    else:
        vs = [RNG.randint(1, n) for _ in range(3)]
    return tuple(v if RNG.random() < 0.5 else -v for v in vs)


def part_a():
    res = {}
    # (1) n=3에서 서로 다른 변수 세 개를 쓰는 절은 부호 8가지뿐이므로 절 부분집합 2^8 = 256개를 전부 검사
    signs = list(itertools.product((1, -1), repeat=3))
    all8 = [tuple(s * v for s, v in zip(sg, (1, 2, 3))) for sg in signs]
    tot = bad = n_sat = 0
    for mask in range(256):
        cl = [all8[i] for i in range(8) if mask >> i & 1]
        T, Sg, Cons = build_ssv_from_3cnf(3, cl)
        a, b = ssv_decide(3, Cons), sat_decide(3, cl)
        tot += 1
        bad += a != b
        n_sat += b
    res["exhaustive_n3_all_clause_subsets"] = {"formulas": tot, "mismatch": bad, "satisfiable": n_sat}

    # (2) 무작위: n=4..10, m = 1..6n, 변수가 중복될 수 있는 절 포함
    tot = bad = n_sat = 0
    sizes_ok = True
    for _ in range(3000):
        n = RNG.randint(4, 10)
        m = RNG.randint(1, 6 * n)
        cl = [rand_clause(n, distinct=RNG.random() < 0.7) for _ in range(m)]
        T, Sg, Cons = build_ssv_from_3cnf(n, cl)
        a, b = ssv_decide(n, Cons), sat_decide(n, cl)
        tot += 1
        bad += a != b
        n_sat += b
        # 구성 크기: n 용어, 2n 의미, m 제약 x 3쌍 -> 입력 3m 리터럴과 정확히 대응(선형, 상수배 3 이하)
        sizes_ok &= len(T) == n and len(Sg) == 2 * n and len(Cons) == m and all(len(c) == 3 for c in Cons)
    res["random_n4_10"] = {"formulas": tot, "mismatch": bad, "satisfiable": n_sat, "size_O(n+m)_holds": sizes_ok}

    # (3) 퇴화 사례
    edge = {}
    T, Sg, Cons = build_ssv_from_3cnf(3, [])
    edge["empty_formula(m=0)"] = {"ssv": ssv_decide(3, Cons), "sat": sat_decide(3, [])}
    cl = [(1, -1, 2)]  # 항진 절
    T, Sg, Cons = build_ssv_from_3cnf(2, cl)
    edge["tautological_clause(x1 or not x1 or x2)"] = {"ssv": ssv_decide(2, Cons), "sat": sat_decide(2, cl)}
    cl = [(1, 1, 1), (-1, -1, -1)]  # 한 변수가 세 번, 모순
    T, Sg, Cons = build_ssv_from_3cnf(1, cl)
    edge["x1 and not x1 (repeated literal)"] = {"ssv": ssv_decide(1, Cons), "sat": sat_decide(1, cl)}
    res["edge_cases"] = edge

    # (4) 인증서 왕복: 만족 배정 A -> 해석 I -> 배정 A'가 항등이고, V(I)가 참
    rt = 0
    trials = 0
    for _ in range(500):
        n = RNG.randint(4, 9)
        cl = [rand_clause(n) for _ in range(RNG.randint(1, 3 * n))]
        _, _, Cons = build_ssv_from_3cnf(n, cl)
        for A in itertools.product((False, True), repeat=n):
            sat = all(any((A[abs(l) - 1] if l > 0 else not A[abs(l) - 1]) for l in c) for c in cl)
            I = tuple(1 if a else 0 for a in A)
            A2 = tuple(bool(i) for i in I)
            trials += 1
            rt += (V(I, Cons) == sat) and (A2 == A)
            # 배정 하나하나에서 V(I)가 식의 참 거짓과 같다(환원은 해 전체의 일대일 대응)
    res["certificate_roundtrip"] = {"assignments_checked": trials, "agree": rt}

    # (5) 환원이 항등 재표기임을 직접 확인: Cons[j]의 (k,b)쌍 집합 == 절 j의 리터럴 집합
    same = True
    for _ in range(200):
        n = RNG.randint(3, 8)
        cl = [rand_clause(n, distinct=False) for _ in range(RNG.randint(1, 10))]
        _, _, Cons = build_ssv_from_3cnf(n, cl)
        for c, conds in zip(cl, Cons):
            lits = {(abs(l) - 1, 1 if l > 0 else 0) for l in c}
            same &= lits == set(conds)
    res["reduction_is_relabeling"] = same
    return res


# ---------------------------------------------------------------- B. 5절 예시
def two_sat_scc(n, clauses2):
    """2-SAT을 함의 그래프와 SCC(Kosaraju)로 O(n+m)에 푼다. 리터럴 l -> 노드 2*(|l|-1) + (l<0)."""
    N = 2 * n
    g = [[] for _ in range(N)]
    rg = [[] for _ in range(N)]

    def node(l):
        return 2 * (abs(l) - 1) + (1 if l < 0 else 0)

    for a, b in clauses2:
        for u, v in ((node(-a), node(b)), (node(-b), node(a))):
            g[u].append(v)
            rg[v].append(u)
    seen = [False] * N
    order = []
    for s in range(N):
        if seen[s]:
            continue
        stack = [(s, 0)]
        seen[s] = True
        while stack:
            u, i = stack.pop()
            if i < len(g[u]):
                stack.append((u, i + 1))
                w = g[u][i]
                if not seen[w]:
                    seen[w] = True
                    stack.append((w, 0))
            else:
                order.append(u)
    comp = [-1] * N
    c = 0
    for s in reversed(order):
        if comp[s] != -1:
            continue
        st = [s]
        comp[s] = c
        while st:
            u = st.pop()
            for w in rg[u]:
                if comp[w] == -1:
                    comp[w] = c
                    st.append(w)
        c += 1
    return all(comp[2 * i] != comp[2 * i + 1] for i in range(n))


def part_b():
    res = {}
    # 논문 5절: helpful(0), honest(1), privacy(2); 비트 0 = sigma^0, 1 = sigma^1
    names = ["helpful", "honest", "privacy"]
    # 제약 1: helpful = sigma_1^0 이면 privacy != sigma_3^1  <=>  helpful = sigma^1  OR  privacy = sigma^0
    # 제약 2: honest = sigma_2^1 이면 helpful = sigma_1^1   <=>  honest = sigma^0   OR  helpful = sigma^1
    Cons = [[(0, 1), (2, 0)], [(1, 0), (0, 1)]]
    sols = [I for I in itertools.product((0, 1), repeat=3) if V(I, Cons)]
    res["example_section5"] = {
        "terms": names,
        "constraint_arities": [len(c) for c in Cons],
        "interpretations_total": 8,
        "satisfying": len(sols),
        "satisfying_list(helpful,honest,privacy)": sols,
        "is_2SAT": all(len(c) == 2 for c in Cons),
        "two_sat_scc_says_satisfiable": two_sat_scc(3, [(1, -3), (-2, 1)]),
    }
    # 위 두 절을 변수 번호로: x1=helpful^1, x2=honest^1, x3=privacy^1.
    #  (x1 or not x3), (not x2 or x1)  -> clauses2 = [(1,-3), (-2,1)]
    # 무작위 2-CNF에서 SCC 풀이와 전수 탐색이 같은지(n<=10), 큰 n에서 시간 점검
    bad = 0
    for _ in range(2000):
        n = RNG.randint(2, 10)
        cl = []
        for _ in range(RNG.randint(1, 3 * n)):
            a, b = RNG.sample(range(1, n + 1), 2)
            cl.append((a if RNG.random() < 0.5 else -a, b if RNG.random() < 0.5 else -b))
        brute = any(all(any((I[abs(l) - 1] == 1) == (l > 0) for l in c) for c in cl) for I in itertools.product((0, 1), repeat=n))
        bad += two_sat_scc(n, cl) != brute
    res["two_sat_vs_bruteforce"] = {"instances": 2000, "mismatch": bad}
    # 큰 n: 이항 제약만으로는 2^n 탐색이 필요 없다(n = 20000 항, 60000 제약을 한 번에)
    import time

    n = 20000
    cl = []
    for _ in range(3 * n):
        a, b = RNG.sample(range(1, n + 1), 2)
        cl.append((a if RNG.random() < 0.5 else -a, b if RNG.random() < 0.5 else -b))
    t = time.perf_counter()
    r = two_sat_scc(n, cl)
    res["two_sat_large"] = {"terms": n, "constraints": len(cl), "satisfiable": r, "seconds": round(time.perf_counter() - t, 2)}
    return res


# ---------------------------------------------------------------- C. 8절 SU
def valid_set(n, Cons):
    return [I for I in itertools.product((0, 1), repeat=n) if V(I, Cons)]


def su_formal(valid, tau):
    """논문 식: forall I1, I2 in I_valid, forall t in tau: I1(t) = I2(t). 공집합이면 공허하게 참."""
    return all(I1[t] == I2[t] for I1 in valid for I2 in valid for t in tau)


def ambiguity(valid, tau):
    """존재: 두 유효 해석 I1, I2가 tau의 어떤 항에서 다르다."""
    return any(I1[t] != I2[t] for I1 in valid for I2 in valid for t in tau)


def part_c():
    res = {}
    cnt = {"instances": 0, "SU_eq_not_Ambiguity": 0, "unsat": 0, "unsat_and_SU_true": 0, "SU_prose_ne_SU_formal": 0}
    for _ in range(3000):
        n = RNG.randint(3, 8)
        cl = [rand_clause(n) for _ in range(RNG.randint(1, 5 * n))]
        _, _, Cons = build_ssv_from_3cnf(n, cl)
        vs = valid_set(n, Cons)
        tau = RNG.sample(range(n), RNG.randint(1, n))
        f = su_formal(vs, tau)
        cnt["instances"] += 1
        cnt["SU_eq_not_Ambiguity"] += f == (not ambiguity(vs, tau))
        if not vs:
            cnt["unsat"] += 1
            cnt["unsat_and_SU_true"] += f
        prose = bool(vs) and f  # "존재 AND 유일(tau 위에서 일치)"
        cnt["SU_prose_ne_SU_formal"] += prose != f
    res["su_definitions"] = cnt

    # Ambiguity의 NP-난해성 환원: phi -> phi' = phi, 새 변수 z 추가(어느 절에도 안 나옴), tau = {z}.
    # phi 충족 가능  <=>  phi'에 z만 다른 두 해가 있음  <=>  Ambiguity(phi', {z})
    ok = tot = 0
    for _ in range(2000):
        n = RNG.randint(3, 8)
        cl = [rand_clause(n) for _ in range(RNG.randint(1, 5 * n))]
        sat = sat_decide(n, cl)
        _, _, Cons = build_ssv_from_3cnf(n + 1, cl)  # 변수 n+1 = z
        vs = valid_set(n + 1, Cons)
        amb = ambiguity(vs, [n])
        tot += 1
        ok += amb == sat
    res["ambiguity_is_NP_hard_reduction"] = {"instances": tot, "amb_eq_sat": ok}
    return res


# ---------------------------------------------------------------- D. 최악 대 전형, 검사 비용
def dpll(clauses, assign, counter, limit):
    """단위 전파 + 가장 자주 나오는 변수로 분기하는 아주 작은 DPLL. counter[0] = 분기(결정) 수."""
    assign = dict(assign)
    while True:
        unit = None
        new = []
        for c in clauses:
            if any(assign.get(abs(l)) == (l > 0) for l in c if abs(l) in assign):
                continue
            rest = [l for l in c if abs(l) not in assign]
            if not rest:
                return False
            if len(rest) == 1 and unit is None:
                unit = rest[0]
            new.append(rest)
        clauses = new
        if unit is None:
            break
        assign[abs(unit)] = unit > 0
    if not clauses:
        return True
    freq = {}
    for c in clauses:
        for l in c:
            freq[abs(l)] = freq.get(abs(l), 0) + 1
    v = max(freq, key=freq.get)
    for val in (True, False):
        counter[0] += 1
        if counter[0] > limit:
            raise TimeoutError
        a = dict(assign)
        a[v] = val
        if dpll(clauses, a, counter, limit):
            return True
    return False


def part_d():
    res = {"grid": []}
    LIMIT = 50000
    for n in (20, 40, 60, 80, 100):
        for alpha in (2.0, 3.0, 4.26, 6.0):
            if n > 60 and alpha != 4.26:
                continue
            m = int(round(alpha * n))
            decisions, sats, capped = [], 0, 0
            k = 20 if n <= 60 else 10
            for _ in range(k):
                cl = [rand_clause(n) for _ in range(m)]
                cnt = [0]
                try:
                    s = dpll(cl, {}, cnt, LIMIT)
                    sats += s
                except TimeoutError:
                    capped += 1
                decisions.append(cnt[0])
            res["grid"].append(
                {
                    "n": n,
                    "alpha": alpha,
                    "m": m,
                    "instances": k,
                    "sat_fraction": sats / (k - capped) if capped < k else None,
                    "median_decisions": statistics.median(decisions),
                    "max_decisions": max(decisions),
                    "capped": capped,
                    "brute_force_2^n": 2 ** n,
                }
            )
    # 인증서 검사 비용: m개 절을 한 번씩 보면 끝(논문 부록 B). 큰 n에서도 선형
    import time

    n, m = 200000, 800000
    I = tuple(RNG.randint(0, 1) for _ in range(n))
    cl = []
    while len(cl) < m:  # 심은 해 I를 만족하는 절만 모아 검사가 끝까지 도는 최악 비용을 잰다
        c = rand_clause(n)
        if any((I[abs(l) - 1] == 1) == (l > 0) for l in c):
            cl.append(c)
    _, _, Cons = build_ssv_from_3cnf(n, cl)
    t = time.perf_counter()
    r = V(I, Cons)
    res["certificate_check"] = {"terms": n, "constraints": m, "seconds": round(time.perf_counter() - t, 2), "result": r}
    return res


def main():
    sys.setrecursionlimit(10000)
    out = {"A_reduction": part_a(), "B_section5_example": part_b(), "C_semantic_uniqueness": part_c(), "D_scaling": part_d()}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "D_scaling"}, indent=1, ensure_ascii=False)[:4000])
    for g in out["D_scaling"]["grid"]:
        print(g["n"], g["alpha"], "median", g["median_decisions"], "max", g["max_decisions"], "sat", g["sat_fraction"], "capped", g["capped"])
    print(out["D_scaling"]["certificate_check"])


if __name__ == "__main__":
    main()
