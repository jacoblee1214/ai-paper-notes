"""R3 (2027-01-02): 두 봉우리 혼합의 모드 간격 스윕. 학습 없음, 몬테카를로 없음(구적법, 분위수 격자, 결정적 이분법, 표 고정점).

데이터 p_data = 0.5 N(-m, s^2) + 0.5 N(+m, s^2), s = 0.1 고정, 간격 gap = 2m / s (토이 A는 m = 0.5라 gap = 10).
각 간격에서
  (a) 정확한 일관성 함수의 립시츠 상수 L*(t) = max_x p_t(x) / p_eps(f*(x, t)) (중심 99.8 % 질량 위, 닫힌 식 도함수)
  (b) CD 고정점(오일러, 헌)과 CT 고정점의 한 번 평가 오차(p_T 분위수 257점 RMS), N = 16, 64, 256 (격자 rho = 7)
  (c) N = 12 고정점의 1단계 대 2단계 W2(tau는 격자 위 전수 탐색, 정답 분포와의 W2를 쓰므로 낙관적)
실행: OMP_NUM_THREADS=1 ... tools/memguard.sh 1024 <python> r3_mode_gap_sweep.py <gap> [gap ...]"""
import json
import math
import sys
import time
from pathlib import Path

import torch

from minimal_impl import (
    EPS, GMM1D, T_MAX, CDFixedPoint, TabFixedPoint, T, cm_time_grid, exact_consistency, multistep_law, quantile_grid,
    w2_to_gmm,
)

HERE = Path(__file__).parent
S = 0.1


def toy(gap: float) -> GMM1D:
    m = gap * S / 2.0
    return GMM1D([0.5, 0.5], [-m, m], [S, S])


def noisy_pdf(g: GMM1D, x, sigma):
    v = g.s ** 2 + T(sigma) ** 2
    return (g.w * torch.exp(-0.5 * (T(x)[..., None] - g.m) ** 2 / v) / torch.sqrt(2 * math.pi * v)).sum(-1)


def lipschitz_star(g: GMM1D, t: float, n: int = 20001) -> float:
    q = g.noisy_quantile(T([0.001, 0.999]), t)
    xs = torch.linspace(float(q[0]), float(q[1]), n, dtype=torch.float64)
    fx = exact_consistency(g, xs, t)
    return float((noisy_pdf(g, xs, t) / noisy_pdf(g, fx, EPS)).max())


def rms(e):
    return float(torch.sqrt((e ** 2).mean()))


def greedy_tau(f, g, ts, n_atoms=512):
    best = None
    for i in range(1, len(ts) - 1):
        w = w2_to_gmm(multistep_law(f, [T(ts[i])], n_atoms=n_atoms), g)
        if best is None or w < best[0]:
            best = (w, float(ts[i]))
    return best


def run_gap(gap: float) -> dict:
    g = toy(gap)
    out = {"gap": gap, "m": gap * S / 2.0}
    out["L_star"] = {str(t): lipschitz_star(g, t) for t in (0.3, 1.0, 5.0)}
    zero = T(0.0)   # 대칭이라 f*(0, t) = 0이고 갭 중앙 x = 0의 도함수는 닫힌 식 p_t(0) / p_eps(0)
    out["L_star_x0_closed_form"] = {str(t): float(noisy_pdf(g, zero, t) / noisy_pdf(g, zero, EPS)) for t in (0.3, 1.0, 5.0)}
    fp = {}
    for N in (16, 64, 256):
        ts = cm_time_grid(N)
        xT = g.noisy_quantile(quantile_grid(257), ts[-1])
        ref = exact_consistency(g, xT, ts[-1])
        fp[str(N)] = {
            "cd_euler": rms(CDFixedPoint(g, ts, 1)(xT, ts[-1]) - ref),
            "cd_heun": rms(CDFixedPoint(g, ts, 2)(xT, ts[-1]) - ref),
            "ct": rms(TabFixedPoint(g, ts, "ct", M=6001)(xT, ts[-1]) - ref),
        }
    out["fixed_point_error"] = fp
    ts = cm_time_grid(12)
    gain = {}
    for label, f in (("cd_euler", CDFixedPoint(g, ts, 1)), ("cd_heun", CDFixedPoint(g, ts, 2)),
                     ("ct", TabFixedPoint(g, ts, "ct", M=6001))):
        one = w2_to_gmm(multistep_law(f, [], n_atoms=512), g)
        two, tau = greedy_tau(f, g, ts)
        gain[label] = {"w2_1step": one, "w2_2step": two, "tau": tau, "reduction_pct": 100.0 * (1 - two / one)}
    out["two_step_N12"] = gain
    return out


def main():
    gaps = [float(a) for a in sys.argv[1:]] or [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0]
    res = {"settings": {"s": S, "N_grid": "rho = 7", "M_ct": 6001}, "gaps": {}}
    t0 = time.time()
    for gap in gaps:
        res["gaps"][str(gap)] = run_gap(gap)
        print("gap", gap, round(time.time() - t0, 1), "s", flush=True)
    (HERE / "r3_mode_gap_sweep_results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
