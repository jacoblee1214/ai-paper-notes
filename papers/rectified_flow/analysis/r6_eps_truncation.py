"""R6: 공식 코드의 시간 절단 eps = 1e-3(04 D1, D5)이 1차원 닫힌 식 토이의 t = 0 한 스텝 평균과 종점 사상에 주는 영향.

공식 코드는 학습과 표집에서 t를 [eps, 1]에서 쓰고(RK45는 (eps, T)에서 Z0부터 적분, 오일러는 시각 라벨 i/N*(T - eps) + eps에 스텝 폭 1/N),
정확한 속도장 v^X(x, t)(닫힌 식)로 그 표집 규약을 그대로 흉내 내 t = 0부터의 정확한 흐름과 비교한다. 초기점은 pi0의 분위수 격자 2048점, 몬테카를로 없음.
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from minimal_impl import DT, Mix1D, T, gauss, quantile_grid, rf_interp, velocity  # noqa: E402

EPS = 1e-3
TOYS = {
    "GAUSS": (gauss(0.0, 1.0), gauss(2.0, 0.5)),
    "BIMODAL": (gauss(0.0, 1.0), Mix1D([0.5, 0.5], [-1.0, 1.0], [0.1, 0.1])),
    "MIXMIX": (Mix1D([0.5, 0.5], [-1.0, 1.0], [0.3, 0.3]), Mix1D([0.5, 0.3, 0.2], [-2.0, 0.0, 2.5], [0.2, 0.2, 0.2])),
}


def rk4(vf, z, t0, t1, n):
    h = (t1 - t0) / n
    for i in range(n):
        t = t0 + i * h
        k1 = vf(z, t)
        k2 = vf(z + 0.5 * h * k1, t + 0.5 * h)
        k3 = vf(z + 0.5 * h * k2, t + 0.5 * h)
        k4 = vf(z + h * k3, t + h)
        z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return z


def w2_to(z1, target):
    zs, _ = torch.sort(z1)
    u = (torch.arange(zs.numel(), dtype=DT) + 0.5) / zs.numel()
    return float(torch.sqrt(((zs - target.quantile(u)) ** 2).mean()))


def euler_labels(vf, z0, N, official):
    z = z0.clone()
    for i in range(N):
        t = (i / N * (1 - EPS) + EPS) if official else i / N
        z = z + vf(z, t) / N
    return z


def main():
    ip = rf_interp()
    out = {"eps": EPS}
    for name, (pi0, pi1) in TOYS.items():
        z0, _, _ = quantile_grid(pi0, 2048)
        vf = lambda z, t: velocity(z, t, pi0, pi1, ip)
        exact = rk4(vf, z0, 0.0, 1.0, 400)
        late = rk4(vf, z0, EPS, 1.0, 400)  # 공식 RK45 규약: Z0에서 t = eps부터 적분
        one_exact = z0 + vf(z0, 0.0)
        one_eps = z0 + vf(z0, EPS)
        res = {
            "exact_flow_W2_to_pi1": w2_to(exact, pi1),
            "late_start_W2_to_pi1": w2_to(late, pi1),
            "late_start_rms_vs_exact": float(((late - exact) ** 2).mean().sqrt()),
            "late_start_max_vs_exact": float((late - exact).abs().max()),
            "one_step_t0_spread": float(one_exact.std()),
            "one_step_eps_max_dev_from_EX1": float((one_eps - pi1.mean).abs().max()),
            "one_step_eps_rms_dev_from_EX1": float(((one_eps - pi1.mean) ** 2).mean().sqrt()),
            "one_step_eps_std": float(one_eps.std()),
            "one_step_eps_W2_to_pi1": w2_to(one_eps, pi1), "one_step_t0_W2_to_pi1": w2_to(one_exact, pi1),
            "euler": {},
        }
        for N in (1, 2, 5, 10, 100):
            a = euler_labels(vf, z0, N, official=False)
            b = euler_labels(vf, z0, N, official=True)
            res["euler"][str(N)] = {"W2_exact_labels": w2_to(a, pi1), "W2_official_labels": w2_to(b, pi1),
                                    "rms_between": float(((a - b) ** 2).mean().sqrt())}
        out[name] = res
    (HERE / "r6_eps_truncation_results.json").write_text(json.dumps(out, indent=1))
    for name, r in out.items():
        if name == "eps":
            continue
        print(name, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k != "euler"})
        for N, e in r["euler"].items():
            print("   N", N, {k: round(v, 6) for k, v in e.items()})


if __name__ == "__main__":
    main()
