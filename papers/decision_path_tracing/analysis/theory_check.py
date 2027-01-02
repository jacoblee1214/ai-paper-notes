"""정리 1(기대 평가 횟수)과 정리 2(합집합 참조의 신뢰도)의 식을 다시 유도하고 검산한다.

모델 추론도 몬테카를로도 쓰지 않는다. 논문의 확률 모형(부분집합마다 독립으로 확률 p로 인과)에서
기대값은 닫힌 식이므로 정확히 계산한다. 정수와 lgamma만 쓴다.

검산 항목
  T1a  합 항등식 sum_{i=1}^{s-1} C(n,i) C(n-i,s-i) = C(n,s) (2^s - 2)   (부록 G.1의 식 (7) 아래)
  T1b  모형에서 크기 s 부분집합이 평가될 확률은 (1-p)^(2^s-2)이고, 그 기대 평가 횟수는 sum_s C(n,s)(1-p)^(2^s-2)
       (n=4에서 모든 2^15 배정을 열거해 확인)
  T1c  논문의 Lemma 1 식(곱해진 (1-p), max(0,.), 포함배제 m항)을 그대로 계산해 정확한 값과 비교
  T1d  O(n^floor(log2(1/p+2)))가 n <= 14 범위에서 2^n보다 작은가
  T1e  p를 고정하고 n을 키웠을 때 log(기대 평가 횟수)/log(n)이 상수로 수렴하는가
  T2   정리 2의 p_hat 식에 관측한 k, s_avg, n을 넣은 값 (recompute_paths_results.json 필요)
실행: python3 analysis/theory_check.py     결과: analysis/theory_check_results.json
"""
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

# 논문 표 F/G의 (모델, n, 전체 p)
PAIRS = [("GPT2-xs", 14, 0.0192), ("Pythia-14m", 6, 0.0587), ("Pythia-1b", 10, 0.0860),
         ("ViT-tiny", 8, 0.0590), ("DeiT-tiny", 8, 0.1470)]


def exact_evals(n, p):
    """모형에서 기대 평가 횟수. 크기 s 부분집합은 진부분집합 2^s-2개가 모두 비인과일 때만 평가된다."""
    return sum(math.comb(n, s) * (1 - p) ** (2 ** s - 2) for s in range(1, n + 1))


def exact_k(n, p):
    """기대 최소 인과 집합 수와 평균 크기. 부분집합이 평가되고 인과이면 선택된다."""
    ks = [math.comb(n, s) * p * (1 - p) ** (2 ** s - 2) for s in range(1, n + 1)]
    k = sum(ks)
    s_avg = sum(s * v for s, v in zip(range(1, n + 1), ks)) / k
    return k, s_avg


def paper_lemma1(n, p):
    """부록 식 (9)를 그대로 계산한다. C(a,b)는 b<0 또는 a<b이면 0."""
    def C(a, b):
        return math.comb(a, b) if 0 <= b <= a else 0
    total = n
    for s in range(2, n + 1):
        inner = 0
        for i in range(1, s):
            M = math.floor(p * math.comb(n, i))
            for m in range(1, M + 1):
                inner += (-1) ** m * math.comb(M, m) * C(n - m * i, s - m * i)
        total += (1 - p) * max(0, math.comb(n, s) + inner)
    return total


def first_order(n, p):
    """m=1 항만 남긴 식 (10)."""
    return n + (1 - p) * sum(max(0.0, math.comb(n, s) * (1 - p * (2 ** s - 2))) for s in range(2, n + 1))


def brute_force_expected(n, p):
    """모든 (2^n - 1)개 비공집합의 인과 여부 배정을 열거해 평가 횟수의 기대값을 직접 센다."""
    subsets = [frozenset(c) for s in range(1, n + 1) for c in itertools.combinations(range(n), s)]
    total = 0.0
    for bits in itertools.product([0, 1], repeat=len(subsets)):
        causal = {s for s, b in zip(subsets, bits) if b}
        prob = 1.0
        for b in bits:
            prob *= p if b else (1 - p)
        selected = []
        evals = 0
        for s in subsets:  # 크기 순으로 나열되어 있다
            if any(t < s for t in selected):
                continue
            evals += 1
            if s in causal:
                selected.append(s)
        total += prob * evals
    return total


def log_exact_evals(n, p):
    """큰 n용. log sum_s C(n,s)(1-p)^(2^s-2)."""
    terms = []
    lp = math.log1p(-p)
    for s in range(1, n + 1):
        lc = math.lgamma(n + 1) - math.lgamma(s + 1) - math.lgamma(n - s + 1)
        e = lc + (2 ** s - 2) * lp if s < 60 else -math.inf
        terms.append(e)
        if s > 1 and e < max(terms) - 60:
            break
    m = max(terms)
    return m + math.log(sum(math.exp(t - m) for t in terms))


def main():
    out = {}
    # T1a
    ok = all(sum(math.comb(n, i) * math.comb(n - i, s - i) for i in range(1, s)) == math.comb(n, s) * (2 ** s - 2)
             for n in range(2, 25) for s in range(2, n + 1))
    out["T1a_identity_holds_n2_24"] = ok

    # T1b
    bf = brute_force_expected(4, 0.3)
    out["T1b_brute_force_n4_p0.3"] = {"enumerated": bf, "closed_form": exact_evals(4, 0.3)}

    # T1c, T1d
    rows = []
    for name, n, p in PAIRS:
        s_star = math.floor(math.log2(1 / p + 2))
        ex = exact_evals(n, p)
        rows.append({
            "model": name, "n": n, "p": p, "two_pow_n": 2 ** n,
            "exact_expected_evals": ex, "exact_fraction_of_2n": ex / 2 ** n,
            "paper_lemma1_value": paper_lemma1(n, p), "first_order_eq10": first_order(n, p),
            "s_star_floor": s_star, "n_pow_s_star": n ** s_star,
            "bound_exceeds_2n": n ** s_star > 2 ** n,
            "exact_E_k": exact_k(n, p)[0], "exact_mean_set_size": exact_k(n, p)[1],
        })
    out["T1cd"] = rows

    # T1e
    asym = {}
    for p in (0.02, 0.05, 0.2):
        s_star = math.floor(math.log2(1 / p + 2))
        r = {}
        for n in (14, 50, 200, 1000, 10 ** 4, 10 ** 5, 10 ** 6):
            le = log_exact_evals(n, p)
            r[str(n)] = {"log_evals_over_log_n": le / math.log(n), "evals_over_n_pow_sstar": math.exp(le - s_star * math.log(n))}
        asym[str(p)] = {"s_star_floor": s_star, "by_n": r}
    out["T1e_asymptotics"] = asym

    # T2: p_hat 식
    path = HERE / "recompute_paths_results.json"
    if path.exists():
        rp = json.load(open(path))["settings"]
        t2 = {}
        for key, v in rp.items():
            n = v["n"]
            k, s = v["mean_num_sets_per_block"], v["mean_set_size"]
            phat = (1 - (1 - s / n) ** k) ** n
            model, ds = key.split("|")
            p_est = v["p_est_overall"]
            t2[key] = {"n": n, "k_obs": k, "s_avg_obs": s, "p_hat_eq4_at_means": phat,
                       "reliability_eq4": p_est + (1 - p_est) * phat,
                       "p_hat_mean_over_blocks_indep": v["theorem2_phat_mean_under_independence"],
                       "frac_blocks_union_equals_all_nodes_observed": v["frac_blocks_fully_covered_observed"]}
        out["T2"] = t2
    with open(HERE / "theory_check_results.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    print("T1a identity:", out["T1a_identity_holds_n2_24"])
    print("T1b brute force vs closed form:", out["T1b_brute_force_n4_p0.3"])
    for r in rows:
        print("{model:11s} n={n:2d} p={p:.4f} 2^n={two_pow_n:6d} exact={exact_expected_evals:9.1f} ({exact_fraction_of_2n:.3f} of 2^n) "
              "paperLemma1={paper_lemma1_value:9.1f} eq10={first_order_eq10:9.1f} n^s*={n_pow_s_star} (s*={s_star_floor}) exceeds2^n={bound_exceeds_2n} "
              "E[k]={exact_E_k:.2f} size={exact_mean_set_size:.2f}".format(**r))
    for p, d in asym.items():
        print("p=", p, "s*=", d["s_star_floor"], {n: round(v["log_evals_over_log_n"], 2) for n, v in d["by_n"].items()},
              {n: round(v["evals_over_n_pow_sstar"], 2) for n, v in d["by_n"].items()})
    if "T2" in out:
        for k, v in out["T2"].items():
            print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    main()
