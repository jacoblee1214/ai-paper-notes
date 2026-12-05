"""포지션 논문의 논거를 닫힌 식으로 점검한다(모델 호출·시뮬레이션 없음, 정확 계산).

F1. 고정 정책에서 표집만으로 닿는 천장: best-of-N(완벽한 검증기)와 다수결의 정확식.
F2. 질문(실험) 선택 장난감: 가설 H개 중 참을 가려내는 데 필요한 실험 수의 기대값.
    - 제안 분포(= 정책)가 균형 질문을 내놓는 비율에 따라 무작위 선택과 정보 선택의 격차가 어떻게 바뀌는가
    - "N개 제안 중 예측 정보 이득이 큰 것을 고른다"(best-of-N + 정보 점수)가 격차를 얼마나 닫는가
실행: python3 -I formal_checks.py  (저장소 루트에서 tools/memguard.sh 1024 로 감쌈)
"""
import json, math
from pathlib import Path
import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent


# ---------- F1 ----------
def n_for_confidence(p, conf=0.95):
    """정답 확률 p인 표본을 독립으로 뽑을 때 하나라도 정답일 확률이 conf 이상이 되는 최소 N."""
    return math.ceil(math.log(1 - conf) / math.log(1 - p))


def plurality_prob(probs, m):
    """답 3개 분포 probs에서 m개 표집 다수결이 probs[0]을 고를 확률(동점이면 동점 답끼리 균등 선택)."""
    a, b, c = probs
    tot = 0.0
    for i in range(m + 1):
        for j in range(m - i + 1):
            k = m - i - j
            w = math.exp(math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(j + 1) - math.lgamma(k + 1)
                         + i * math.log(a) + j * math.log(b) + k * math.log(c))
            mx = max(i, j, k)
            if i == mx:
                tot += w / [i, j, k].count(mx)
    return tot


# ---------- F2 ----------
def p_identified(q, H, steps):
    """steps = [(비율 pi, rho)] 형태의 질문 제안 혼합. q번 질문 뒤 참 가설이 나머지 H-1개와 모두 구별될 확률.
    각 질문은 가설마다 독립 베르누이(rho)로 'yes'가 되는 무작위 부분집합 질의이고, 정책이 질문을 내놓는 방식이 steps.
    단순화: 정책 제안은 균형(rho=0.5) 아니면 희소(rho0) 두 종류, 선택 규칙이 균형을 고를 확률이 pi."""
    pi, rho0 = steps
    ks = np.arange(q + 1)
    wk = binom.pmf(ks, q, pi)  # 균형 질문 수 k
    total = 0.0
    for k in ks:
        if wk[k] < 1e-15:
            continue
        n_sp = q - k
        js = np.arange(n_sp + 1)  # 희소 질문 중 참 가설이 yes인 수
        wj = binom.pmf(js, n_sp, rho0)
        # 참 가설과 같은 응답일 확률(다른 가설 하나가 아직 구별되지 않을 확률)
        r = (0.5 ** k) * (rho0 ** js) * ((1 - rho0) ** (n_sp - js))
        total += wk[k] * float(np.sum(wj * (1.0 - r) ** (H - 1)))
    return total


def expected_queries(H, pi, rho0, qmax=4000, tol=1e-10):
    e = 0.0
    for q in range(qmax):
        t = 1.0 - p_identified(q, H, (pi, rho0))
        e += t
        if t < tol:
            break
    return e


def main():
    out = {"F1": {}, "F2": {}}
    # F1-a: 정답 확률 p가 작은 문항에서 완벽한 검증기가 있을 때 필요한 표본 수
    out["F1"]["N95"] = {str(p): n_for_confidence(p) for p in (0.1, 0.01, 1e-3, 1e-4)}
    # F1-b: 다수결의 점근값은 정답이 단독 최빈인가에 달림
    out["F1"]["plurality"] = {}
    for label, probs in (("정답이 최빈 (0.40, 0.35, 0.25)", (0.40, 0.35, 0.25)), ("정답이 둘째 (0.35, 0.40, 0.25)", (0.35, 0.40, 0.25))):
        out["F1"]["plurality"][label] = {str(m): round(plurality_prob(probs, m), 4) for m in (1, 5, 11, 21, 41, 81)}
    # F2: 질문 선택
    # 균형 질문 최적은 ceil(log2 H)
    table = []
    for H in (16, 64, 256):
        opt = math.ceil(math.log2(H))
        row = {"H": H, "greedy": opt}
        for rho0 in (0.5, 0.2, 0.1):
            row[f"random_rho{rho0}"] = round(expected_queries(H, 0.0, rho0), 2)
        # best-of-N + 정보 점수: 제안 중 균형 질문 비율 a=0.05, 나머지는 희소(rho0=0.1)
        a = 0.05
        for N in (1, 4, 16, 64):
            pi = 1 - (1 - a) ** N
            row[f"bestofN_N{N}"] = round(expected_queries(H, pi, 0.1), 2)
        table.append(row)
    out["F2"]["table"] = table
    # 확인: H=2, rho=0.5이면 기대 2 (같은 응답이 나오는 동안 기하분포)
    out["F2"]["sanity_H2_random"] = round(expected_queries(2, 0.0, 0.5), 6)
    # 확인: rho=0.5 무작위 질의의 닫힌 식 sum_q [1-(1-2^-q)^(H-1)]
    for H in (16, 64, 256):
        cf = sum(1 - (1 - 2.0 ** -q) ** (H - 1) for q in range(200))
        out["F2"][f"closed_form_H{H}_rho0.5"] = round(cf, 4)
    (HERE / "formal_checks_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
