"""R5: 얇은 껍질 광선에서 계층 샘플링(5.2절)이 껍질을 놓치는 임계를 결정적 격자로 스캔한다. 무작위 표본, 학습, 모델은 없다.

설정: 광선 [2, 6]을 거친 표본 N_c = 64개(간격 h = 1/16)로 나눈다(공식 설정 N_samples = 64). 표본 위치는 식 2에서 u = 0.5로 고정한 칸 중심이다.
껍질은 가우시안 밀도 σ(t) = τ / (w sqrt(2 pi)) exp(-(t - c)^2 / (2 w^2)) 이고 광학 깊이 ∫σ = τ 이다.
무작위 층화 표본의 위상은 여기서 껍질 중심 c를 한 간격 h 안에서 균일한 격자 K = 64 점으로 옮기는 것으로 대신한다(결정적 평균, 표본마다 따로 흔드는 효과는 넣지 않음).
거친 단계: 표본 σ로 식 3의 가중치를 만들고, 공식 코드와 같이 중점 구간과 w[1:-1] (+1e-5)로 정밀 표본 N_f = 128개를 결정적 격자(det)로 뽑는다.
판정: 거친+정밀 표본의 합집합으로 계산한 광학 깊이 Σ σ_i δ_i (식 3, 구간 시작점 값)가 참 τ의 50% 이내면 "잡음", 아니면 "놓침".
실행: python r5_thin_shell_scan.py -> r5_thin_shell_scan_results.json
"""
import json
import math
from pathlib import Path

import torch

from minimal_impl import hierarchical_samples, interval_lengths, render_weights, stratified_samples

torch.set_num_threads(1)
D = torch.float64
OUT = Path(__file__).with_name("r5_thin_shell_scan_results.json")
TN, TF, NC, NF, K = 2.0, 6.0, 64, 128, 64
H = (TF - TN) / NC


def sigma_fn(t, c, w, tau):
    return tau / (w * math.sqrt(2 * math.pi)) * torch.exp(-0.5 * ((t - c) / w) ** 2)


def optical_depth(t, c, w, tau):
    d = interval_lengths(t, last=0.0)  # 마지막 간격은 0(식 3은 N-1개 간격만 정의)
    return float((sigma_fn(t, c, w, tau) * d).sum())


def trial(c, w, tau):
    t = stratified_samples(TN, TF, NC, torch.full((NC,), 0.5, dtype=D))
    sig = sigma_fn(t, c, w, tau)
    wts, _ = render_weights(sig, interval_lengths(t, last=1e10))
    union, fine = hierarchical_samples(t, wts, NF, u=None, official=True)
    near = float(((fine - c).abs() <= 3 * w).double().mean())
    return optical_depth(t, c, w, tau), optical_depth(union, c, w, tau), near


ratios = [0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.2, 0.3, 0.5, 1.0]  # w / h
taus = [1.0, 4.0]
res = {"setup": dict(N_coarse=NC, N_fine=NF, h=H, phases=K, near_window="±3w", miss_if="|τ_hat/τ - 1| > 0.5"), "scan": []}
for tau in taus:
    for r in ratios:
        w = r * H
        miss_c = miss_u = 0
        near = []
        for k in range(K):
            c = 0.5 * (TN + TF) + (k / K - 0.5) * H + 0.0  # 한 간격 안에서 위상 이동
            tc, tu, nr = trial(c, w, tau)
            miss_c += abs(tc / tau - 1) > 0.5
            miss_u += abs(tu / tau - 1) > 0.5
            near.append(nr)
        res["scan"].append(dict(tau=tau, w_over_h=r, w=w, coarse_miss_fraction=miss_c / K, union_miss_fraction=miss_u / K,
                                mean_fine_fraction_within_3w=sum(near) / K, min_fine_fraction_within_3w=min(near)))
# 임계: 합집합이 모든 위상에서 잡는 가장 작은 w/h, 그리고 위상의 절반 이상을 잡는 가장 작은 w/h
res["threshold"] = {}
for tau in taus:
    rows = [r for r in res["scan"] if r["tau"] == tau]
    ok_all = [r["w_over_h"] for r in rows if r["union_miss_fraction"] == 0]
    ok_half = [r["w_over_h"] for r in rows if r["union_miss_fraction"] <= 0.5]
    res["threshold"][str(tau)] = dict(min_w_over_h_all_phases_caught=min(ok_all) if ok_all else None,
                                      min_w_over_h_half_phases_caught=min(ok_half) if ok_half else None)
OUT.write_text(json.dumps(res, indent=1))
print("h =", H)
for r in res["scan"]:
    print(f"tau {r['tau']:>3} w/h {r['w_over_h']:5.2f}  거친만 놓침 {r['coarse_miss_fraction']:.2f}  합집합 놓침 {r['union_miss_fraction']:.2f}  정밀 표본 ±3w 안 평균 {r['mean_fine_fraction_within_3w']:.2f} 최소 {r['min_fine_fraction_within_3w']:.2f}")
print(res["threshold"])
