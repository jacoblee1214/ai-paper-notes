"""그림 3d의 비필터 곡선을 닫힌 식으로 확인한다(몬테카를로 없음).

비필터 반복(필터 없음, 직전 라운드 추정량으로만 합성)은 방향마다 e_{k+1} = e_k + N(0, 1/n_k)이다.
그래서 E e_k^2 = 1/n0 + sum_j 1/n_j 이고, p=8 방향의 합 ||e||^2 / sigma^2 는 (1/n0 + sum 1/n_j) * chi^2_8 이다.
chi_8의 평균 2.74, 표준편차 0.70(상대 25%)이라 단일 궤적은 기댓값에서 크게 흔들린다.
읽은 값: 그림 3d 비필터 점선의 60라운드 끝(파랑 500->2000 약 0.71, 빨강 1000->4000 약 0.72, 초록 2000->8000 약 0.31).
가정: 학습 표본 수 a->b 는 라운드별 n_k의 선형 증가, n0 = 100(본문 5.1), 한 방향당 표본 수.
"""
import json
import os

import numpy as np
from scipy.special import gamma

HERE = os.path.dirname(os.path.abspath(__file__))
p, n0, K = 8, 100, 60
mean_chi = np.sqrt(2) * gamma((p + 1) / 2) / gamma(p / 2)
sd_chi = np.sqrt(p - mean_chi**2)
read = {"500->2000": (500, 2000, 0.71), "1000->4000": (1000, 4000, 0.72), "2000->8000": (2000, 8000, 0.31)}
out = {"chi8_mean": float(mean_chi), "chi8_sd": float(sd_chi), "rows": []}
for name, (a, b, obs) in read.items():
    n = np.linspace(a, b, K)
    v = 1 / n0 + np.sum(1 / n)
    exp_norm = float(np.sqrt(v) * mean_chi)
    sd = float(np.sqrt(v) * sd_chi)
    out["rows"].append(dict(schedule=name, var_per_dir=float(v), expected_norm=exp_norm, sd_norm=sd,
                            read_norm=obs, z=float((obs - exp_norm) / sd)))
json.dump(out, open(os.path.join(HERE, "unfiltered_walk_results.json"), "w"), indent=1)
for r in out["rows"]:
    print(r)
