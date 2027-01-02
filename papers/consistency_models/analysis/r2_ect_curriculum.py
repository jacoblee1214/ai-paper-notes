"""R2 (2027-01-02): CT 고정점 오차를 일반 (t -> r) 쌍의 매핑 함수 r(t)로 비교한다. 학습 없음, 몬테카를로 없음.

교사 없이 theta^- = stopgrad(theta)로 수렴한 CT 모델의 고정점은 매핑 함수 r(t)만으로 정해진다(03 §4 (c)의 재귀를 격자가 아닌 임의의 사슬
T -> r(T) -> r(r(T)) -> ... -> eps로 일반화). 학습 경로(커리큘럼)는 고정점을 바꾸지 못하고, 커리큘럼의 각 단계가 수렴했다고 가정하면 단계마다 다른
고정점을 차례로 지난다. 여기서는 그 고정점 열의 한 번 평가 오차를 본다.
  - ECT(arXiv:2406.14548, 식 15): r/t = 1 - q^(-a n(t)), a = floor(iters / d), q = 2(CIFAR-10). n(t) = 1 + 8 sigmoid(-t)는 n = 1로 둔다:
    논문이 적은 "q = 256이 r/t = 0.99", "끝에서 r/t = 0.99"가 n = 1의 값이고, n(t)를 식 그대로 t < 1(n 3-5)에 쓰면 Delta t / t = 2^(-5a)라 사슬이 끝나지 않는다.
    a = 0이면 r = 0(경계 eps)이라 고정점이 잡음 제거기 D와 같다(확산 사전학습 = 가장 느슨한 일관성 조건).
  - 비교용으로 논문의 rho = 7 격자(03 §4 (c)).
CD 고정점(교사 솔버 오일러·헌)은 같은 사슬 위에서 비교한다(CTM처럼 교사 솔버를 쓰는 쌍 손실의 고정점).
실행: OMP_NUM_THREADS=1 ... tools/memguard.sh 1024 python r2_ect_curriculum.py [toy ...]"""
import json
import math
import sys
import time
from pathlib import Path

import torch

from minimal_impl import (
    EPS, GMM1D, T_MAX, CDFixedPoint, TabFixedPoint, T, cm_time_grid, exact_consistency, quantile_grid,
)

HERE = Path(__file__).parent
TOYS = {
    "A": GMM1D([0.5, 0.5], [-0.5, 0.5], [0.1, 0.1]),
    "B": GMM1D([0.6, 0.3, 0.1], [-0.4, 0.3, 0.9], [0.15, 0.05, 0.3]),
    "G": GMM1D([1.0], [0.3], [0.4]),
}


def ect_n(t: float, k: float = 8.0, b: float = 1.0) -> float:
    return 1.0 + k / (1.0 + math.exp(b * t))


def chain_to_grid(next_fn, t_max: float = T_MAX, eps: float = EPS) -> torch.Tensor:
    """T에서 r = next_fn(t)를 반복해 eps 아래로 내려가면 eps에서 끊는다. 오름차순 격자."""
    ts = [t_max]
    while ts[-1] > eps * (1 + 1e-9):
        r = next_fn(ts[-1])
        if r <= eps or r >= ts[-1] * (1 - 1e-12):
            r = eps
        ts.append(r)
    return torch.tensor(ts[::-1], dtype=torch.float64)


def ect_grid(a: int, q: float = 2.0) -> torch.Tensor:
    """n = 1인 ECT 매핑 함수: r = t (1 - q^-a). a = 0이면 r = 0이라 격자는 [eps, T]."""
    if a == 0:
        return torch.tensor([EPS, T_MAX], dtype=torch.float64)
    return chain_to_grid(lambda t: t * (1.0 - q ** (-a)))


def rms(e):
    return float(torch.sqrt((e ** 2).mean()))


def errors(g: GMM1D, ts: torch.Tensor, M: int = 4001, with_ct: bool = True) -> dict:
    xT = g.noisy_quantile(quantile_grid(257), ts[-1])
    ref = exact_consistency(g, xT, ts[-1])
    out = {"K": len(ts)}
    out["cd_euler_rms"] = rms(CDFixedPoint(g, ts, 1)(xT, ts[-1]) - ref)
    out["cd_heun_rms"] = rms(CDFixedPoint(g, ts, 2)(xT, ts[-1]) - ref)
    if with_ct:
        out["ct_rms"] = rms(TabFixedPoint(g, ts, "ct", M=M)(xT, ts[-1]) - ref)
    return out


def ict_prop1_pair_diff(xi: float, th: float, th_minus: float, smin: float, sig: float, dsig: float) -> float:
    """iCT(arXiv:2310.14189) 명제 1의 토이: p_data = delta(xi), f_theta(x, s) = (smin / s) x + (1 - smin / s) theta.
    같은 z로 x_{s+ds} = xi + (s + ds) z, x_s = xi + s z를 만들면 f_theta(x_{s+ds}, s+ds) - f_{theta^-}(x_s, s)는 z에 무관하다(z 항이 smin z로 서로 지워짐).
    ds -> 0에서 (1 - smin / s)(theta - theta^-)로 수렴하고 xi에는 의존하지 않는다(theta^- != theta이면 데이터 신호가 없음)."""
    hi, lo = sig + dsig, sig
    a = smin * xi * (1.0 / hi - 1.0 / lo)
    return a + (1 - smin / hi) * th - (1 - smin / lo) * th_minus


def main():
    names = sys.argv[1:] or ["A", "B", "G"]
    res = {"settings": {"ect": "r/t = 1 - q^(-a), q = 2 (n(t) = 1)", "M": 4001,
                        "note": "TabFixedPoint(ct) 표 해상도 4001(03 §4 (c)는 6001, 보간 오차는 아래 interp_check로 확인)"}}
    res["ict_prop1_toy"] = {
        f"dsig={d}": {f"xi={xi}": {"theta_eq": ict_prop1_pair_diff(xi, 0.3, 0.3, 0.002, 1.0, d),
                                   "theta_neq": ict_prop1_pair_diff(xi, 0.3, 0.1, 0.002, 1.0, d)} for xi in (0.0, 0.7)}
        for d in (1e-1, 1e-2, 1e-3, 1e-4)}
    res["ict_prop1_toy"]["limit_theta_neq"] = (1 - 0.002 / 1.0) * (0.3 - 0.1)
    t0 = time.time()
    for nm in names:
        g = TOYS[nm]
        r = {"ect": {}, "rho7": {}}
        for a in range(0, 8):
            r["ect"][str(a)] = errors(g, ect_grid(a))
            print(nm, "a", a, r["ect"][str(a)]["K"], round(time.time() - t0, 1), flush=True)
        for N in (4, 8, 16, 32, 64, 128, 256):
            r["rho7"][str(N)] = errors(g, cm_time_grid(N))
        res[nm] = r
        res[nm + "_elapsed_s"] = time.time() - t0
        print(nm, "done", round(time.time() - t0, 1), "s", flush=True)
    (HERE / f"r2_ect_curriculum_{'_'.join(names)}_results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
