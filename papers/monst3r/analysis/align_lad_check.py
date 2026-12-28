"""R3(a): 합성 깊이 분포(두꺼운 꼬리, 100만 점, 고정 격자)에서 공개 평가 코드의 Adam 정렬(lr 1e-4, 1000회)과
닫힌 LAD 정렬(IRLS)의 Abs Rel을 비교한다. numpy+scipy.special, 무작위 수 없음(분위수 격자와 결정적 잡음).
실행: tools/memguard.sh 1024 python align_lad_check.py (BLAS 스레드 1). 결과는 align_lad_check_results.json."""
import json
import os
import numpy as np
from scipy.special import ndtri

HERE = os.path.dirname(os.path.abspath(__file__))
N = 1_000_000
u = (np.arange(N) + 0.5) / N
# 두꺼운 꼬리 깊이: 로그정규(중앙값 8 m, sigma 0.9)의 분위수 격자, 0.1–80 m로 자름
g = np.clip(8.0 * np.exp(0.9 * ndtri(u)), 0.1, 80.0)
# 결정적 잡음: 분위수 격자를 소수 스트라이드로 섞은 정규 분위수(상대 오차 5%)
perm = (np.arange(N, dtype=np.int64) * 7919) % N
noise = 0.05 * ndtri(u[perm])


def adam_align(p, g, lr=1e-4, iters=1000, b1=0.9, b2=0.999, eps=1e-8):
    s, t = float(np.median(g) / np.median(p)), 0.0
    m = np.zeros(2); v = np.zeros(2)
    for i in range(1, iters + 1):
        sg = np.sign(s * p + t - g)
        grad = np.array([sg @ p, sg.sum()])
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad ** 2
        step = lr * (m / (1 - b1 ** i)) / (np.sqrt(v / (1 - b2 ** i)) + eps)
        s -= step[0]; t -= step[1]
    return s, t


def irls_lad(p, g, iters=50, eps=1e-6):
    """sum|s p + t - g| 의 IRLS. 가중 최소제곱 50회. 시작은 일반 최소제곱."""
    A = np.stack([p, np.ones_like(p)], 1)
    x = np.linalg.lstsq(A, g, rcond=None)[0]
    for _ in range(iters):
        w = 1.0 / np.maximum(np.abs(A @ x - g), eps)
        Aw = A * w[:, None]
        x = np.linalg.solve(A.T @ Aw, Aw.T @ g)
    return x[0], x[1]


def absrel(s, t, p, g):
    return float(np.mean(np.abs(s * p + t - g) / g))


cases = {"무이동": (1.0, 0.0), "이동 3 m": (1.0, 3.0), "척도 0.8, 이동 3 m": (0.8, 3.0), "척도 0.3, 이동 10 m": (0.3, 10.0)}
out = {"N": N, "깊이 분위수 요약": {q: round(float(np.quantile(g, q)), 3) for q in (0.01, 0.5, 0.9, 0.99)}}
for name, (s0, t0) in cases.items():
    p = (g - t0) / s0 * (1 + noise)      # 정답 정렬(s0, t0) 근처의 예측, 상대 잡음 5%
    s_med = float(np.median(g) / np.median(p))
    sa, ta = adam_align(p, g)
    sl, tl = irls_lad(p, g)
    out[name] = {"true_s": s0, "true_t": t0,
                 "adam": [round(sa, 4), round(ta, 4)], "lad": [round(sl, 4), round(tl, 4)],
                 "absrel_median_scale": round(absrel(s_med, 0.0, p, g), 4),
                 "absrel_adam": round(absrel(sa, ta, p, g), 4),
                 "absrel_lad": round(absrel(sl, tl, p, g), 4),
                 "L1_adam_over_lad": round(float(np.sum(np.abs(sa * p + ta - g)) / np.sum(np.abs(sl * p + tl - g))), 4)}
json.dump(out, open(os.path.join(HERE, "align_lad_check_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
