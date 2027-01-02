"""균형 손실 sum f_i P_i의 하한 탐색 (식 12-14, f는 N'/(K'T) 정규화). 학습하지 않는 순수 최적화 산술이다.

문제: 토큰마다 점수 p_t(softmax 출력)가 top-K' 규칙으로 집합 S_t를 고른다. 점수가 고른 전문가 쪽이 고르지 않은 쪽보다 크거나 같다는 제약만 지키면서
L = sum_i f_i P_i = (N'/K') sum_{a,b} w_a w_b (1_{S_a} . p_b)를 줄일 수 있는 한계. 토큰 유형 = (S, p의 꼭짓점). 꼭짓점은
  (i) S 안 부분집합 R에 균등하게 몰린 점수(나머지 0), (ii) S 합집합 U(U는 S 밖의 부분집합)에 균등한 점수(동률).
유형 위 가중치 w를 단체(simplex) 위에서 곱셈 가중치 갱신으로 줄인다(국소 탐색, 시작점 여러 개). 찾은 값은 진짜 하한의 **상계**다(국소 해).
허브 구성의 닫힌 식 N'/(K'(N'-K'+1))(K' >= 2)과 K' = 1의 Switch 분석 값(N'=2에서 7/8)을 같이 기록한다.
실행: python balance_floor_search.py  (CPU, 1분 안팎, 메모리 수백 MB 이하)
"""
import itertools
import json
import time
from pathlib import Path

import numpy as np


def token_types(N, K):
    out = []
    for S in itertools.combinations(range(N), K):
        non = [i for i in range(N) if i not in S]
        ind = np.zeros(N)
        ind[list(S)] = 1
        for r in range(1, K + 1):
            for R in itertools.combinations(S, r):
                p = np.zeros(N)
                p[list(R)] = 1 / r
                out.append((ind, p))
        for u in range(1, len(non) + 1):
            for U in itertools.combinations(non, u):
                idx = list(S) + list(U)
                p = np.zeros(N)
                p[idx] = 1 / len(idx)
                out.append((ind, p))
    return out


def search(N, K, starts, iters, seed=0):
    T = token_types(N, K)
    A = np.array([t[0] for t in T])
    P = np.array([t[1] for t in T])
    Q = (N / K) * A @ P.T
    Qs = (Q + Q.T) / 2
    rng = np.random.default_rng(seed)
    best = np.inf
    for _ in range(starts):
        w = rng.dirichlet(np.ones(len(T)) * 0.3)
        for _ in range(iters):
            g = 2 * Qs @ w
            w = w * np.exp(-(g - g.min()))
            w /= w.sum()
        best = min(best, float(w @ Qs @ w))
    return best, len(T)


def hub(N, K):
    return N / (K * (N - K + 1)) if K >= 2 else 1.0


if __name__ == "__main__":
    here = Path(__file__).parent
    out = {}
    for N, K, starts, iters in [(2, 1, 20, 1500), (3, 1, 20, 1500), (4, 1, 20, 1500), (4, 2, 20, 1500), (6, 2, 20, 1500),
                                (6, 3, 20, 1500), (8, 2, 8, 1500), (8, 4, 8, 1500)]:
        t = time.time()
        v, n = search(N, K, starts, iters)
        out[f"{N},{K}"] = {"N_prime": N, "K_prime": K, "types": n, "local_search_min": round(v, 4), "hub_closed_form": round(hub(N, K), 4),
                           "seconds": round(time.time() - t, 1)}
        print(N, K, out[f"{N},{K}"])
    (here / "balance_floor_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
