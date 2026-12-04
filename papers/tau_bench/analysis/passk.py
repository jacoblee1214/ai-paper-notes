"""pass^k / pass@k 추정량의 정확식 검산 (표준 라이브러리 + numpy, 1초 미만).

논문 §3의 추정량
    pass^k = E_task[ C(c,k) / C(n,k) ],   pass@k = 1 - E_task[ C(n-c,k) / C(n,k) ]
이 과제별 성공 확률 p의 k제곱 E[p^k], 1-E[(1-p)^k]의 불편 추정량임을 Fraction으로 정확히 확인하고,
추정량의 분산 닫힌 식을 열거(enumeration) 결과와 대조한다.

실행: python3 -I passk.py   (결과: passk_results.json)
"""
import json
import sys
from fractions import Fraction
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent


def est_hat(c, n, k):
    """과제 하나의 pass^k 추정값 C(c,k)/C(n,k)."""
    return Fraction(comb(c, k), comb(n, k))


def est_at(c, n, k):
    """과제 하나의 pass@k 추정값 1 - C(n-c,k)/C(n,k)."""
    return 1 - Fraction(comb(n - c, k), comb(n, k))


def binom_pmf(n, c, p):
    return comb(n, c) * p**c * (1 - p) ** (n - c)


def exact_mean_hat(n, k, p):
    return sum(binom_pmf(n, c, p) * est_hat(c, n, k) for c in range(n + 1))


def exact_mean_at(n, k, p):
    return sum(binom_pmf(n, c, p) * est_at(c, n, k) for c in range(n + 1))


def var_hat_enum(n, k, p):
    """열거로 구한 Var[C(c,k)/C(n,k)] (c ~ Bin(n,p))."""
    m2 = sum(binom_pmf(n, c, p) * est_hat(c, n, k) ** 2 for c in range(n + 1))
    return m2 - p ** (2 * k)


def var_hat_closed(n, k, p):
    """U-통계량 분산 닫힌 식.
    추정량은 n번 중 k개 부분집합 S 각각의 'S 전부 성공' 지시자의 평균이다.
    두 부분집합이 j개를 공유할 확률은 C(k,j)C(n-k,k-j)/C(n,k)이고 그때 E[I_S I_S'] = p^(2k-j).
    """
    tot = Fraction(0)
    for j in range(k + 1):
        if n - k < k - j:
            continue
        w = Fraction(comb(k, j) * comb(n - k, k - j), comb(n, k))
        tot += w * p ** (2 * k - j)
    return tot - p ** (2 * k)


def var_at_closed(n, k, p):
    """pass@k 추정량 분산. 1-pass@k는 '실패 k개' 지시자라서 q=1-p에 같은 식을 쓴다."""
    return var_hat_closed(n, k, 1 - p)


def main():
    out = {"unbiased": {}, "variance": {}, "examples": {}, "relations": {}}
    # 1) 불편성: n=1..8, k=1..n, p in {0, 1/10, ..., 1}
    ps = [Fraction(i, 10) for i in range(11)]
    bad = 0
    cnt = 0
    for n in range(1, 9):
        for k in range(1, n + 1):
            for p in ps:
                cnt += 1
                if exact_mean_hat(n, k, p) != p**k:
                    bad += 1
                if exact_mean_at(n, k, p) != 1 - (1 - p) ** k:
                    bad += 1
    out["unbiased"] = {"cases_checked": cnt * 2, "mismatches": bad}
    # k > n이면 C(n,k)=0이라 정의되지 않음
    out["unbiased"]["note"] = "k>n에서는 C(n,k)=0이라 추정량이 정의되지 않는다 (pass^8에는 과제당 n>=8번이 필요)"

    # 2) 분산 닫힌 식 대 열거
    bad = 0
    cnt = 0
    for n in range(1, 9):
        for k in range(1, n + 1):
            for p in ps:
                cnt += 1
                if var_hat_enum(n, k, p) != var_hat_closed(n, k, p):
                    bad += 1
    out["variance"] = {"cases_checked": cnt, "mismatches": bad}

    # 3) 작은 예: 과제 하나, p=0.6, n=4/8, k별 SD
    ex = {}
    for n in (3, 4, 8, 16):
        row = {}
        for k in (1, 2, 4, 8):
            if k > n:
                continue
            p = Fraction(3, 5)
            row[str(k)] = {
                "mean_pk": float(p**k),
                "sd_single_task": float(var_hat_closed(n, k, p)) ** 0.5,
            }
        ex[f"n={n}"] = row
    out["examples"]["single_task_p0.6"] = ex

    # 4) n이 크면 SD가 p^k(1-p^k)/... 로 어떻게 줄어드는지 (k=1은 p(1-p)/n)
    chk = {}
    for n in (3, 4, 8):
        p = Fraction(3, 5)
        chk[str(n)] = {
            "var_k1_closed": float(var_hat_closed(n, 1, p)),
            "p(1-p)/n": float(p * (1 - p) / n),
        }
    out["examples"]["k1_check"] = chk

    # 5) pass^k와 pass@k의 관계: p 분포가 {0, 1/2, 1} 각 1/3인 12과제 예
    dist = [Fraction(0)] * 4 + [Fraction(1, 2)] * 4 + [Fraction(1)] * 4
    rel = {}
    for k in (1, 2, 4, 8):
        hat = sum(p**k for p in dist) / len(dist)
        at = sum(1 - (1 - p) ** k for p in dist) / len(dist)
        mean_p = sum(dist) / len(dist)
        rel[str(k)] = {
            "pass_hat_k": float(hat),
            "pass_at_k": float(at),
            "jensen_lower_(mean_p)^k": float(mean_p**k),
            "jensen_upper_1-(1-mean_p)^k": float(1 - (1 - mean_p) ** k),
        }
    out["relations"]["three_point_example"] = rel
    out["relations"]["note"] = (
        "pass^k <= pass^1 <= pass@k 는 항상 성립하고, Jensen에 의해 pass^k >= (pass^1)^k, "
        "pass@k <= 1-(1-pass^1)^k 이다. 과제 난이도가 균일(p_t가 모두 같음)할 때만 등호이고, "
        "과제별 편차가 클수록 pass^k 곡선이 (pass^1)^k보다 위로 뜬다."
    )
    # 6) 셀 하나에서 n번 모두 실패(0/n) 또는 모두 성공(n/n)일 때의 Clopper-Pearson 95% 구간 (닫힌 식)
    cp = {}
    for n in (3, 4, 5, 8, 10):
        a = 0.025 ** (1 / n)
        cp[str(n)] = {"all_fail_upper": 1 - a, "all_success_lower": a}
    out["relations"]["clopper_pearson_all_or_none"] = cp

    (HERE / "passk_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("unbiased", "variance")}, ensure_ascii=False))
    print(json.dumps(out["examples"]["single_task_p0.6"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
