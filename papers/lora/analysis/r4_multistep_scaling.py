"""R4: 10스텝 이하의 SGD와 Adam에서 배율(alpha/r, alpha/sqrt(r), alpha)별 출력 변화를 랭크별로 잰다(03 §2의 첫 스텝 닫힌 식의 확장).

작은 선형 모듈 h = W0 x + s B A x (d_in = 256, d_out = 64, alpha = 8, 한 번 뽑은 W0와 x, 무작위 타깃, 손실 0.5 ||h - y||^2, 배치 원소 1개).
A는 N(0, 1/d_in) 초기화, B = 0. A와 B를 모두 갱신한다(스텝 2부터 A의 기울기가 0이 아님). 10스텝 이하, float64, CPU. 학습 루프가 아니라 10스텝 갱신.
 - SGD: eta = 0.01(첫 스텝 표와 같은 값)과 eta = 1e-4 두 개
 - Adam: eta = 0.01, 베타 (0.9, 0.999), eps = 1e-8, 편향 보정. 스텝 1은 -eta sign(g)라 03 §2의 첫 스텝과 같은 값이다.
측정: ||h_t - h_0|| (t = 1..10)와 손실 비 L_t / L_0. 발산하면 손실이 1e3배 이상인 경우로 표시.
결과: r4_multistep_scaling_results.json. 실행: python r4_multistep_scaling.py (torch, minimal_impl과 같은 폴더)
"""
import json
from pathlib import Path

import torch

import minimal_impl as m

HERE = Path(__file__).parent
DT = m.DT
RANKS = (8, 32, 64, 128, 256)
MODES = ("alpha_over_r", "alpha_over_sqrt_r", "const")
STEPS = 10


def setup(mode, r):
    L = m.LoRALinear(torch.randn(64, 256, generator=torch.Generator().manual_seed(1), dtype=DT), r=r, alpha=8.0, mode=mode, generator=torch.Generator().manual_seed(7))
    g = torch.Generator().manual_seed(3)
    x, y = torch.randn(1, 256, generator=g, dtype=DT), torch.randn(1, 64, generator=g, dtype=DT)
    return L, x, y


def run(mode, r, opt, eta):
    L, x, y = setup(mode, r)
    with torch.no_grad():
        h0 = L.forward(x).clone()
    A, B = L.A, L.B
    st = {"mA": torch.zeros_like(A), "vA": torch.zeros_like(A), "mB": torch.zeros_like(B), "vB": torch.zeros_like(B)}
    dh, loss_ratio = [], []
    loss0 = float(0.5 * (h0 - y).pow(2).sum())
    for t in range(1, STEPS + 1):
        A.grad = None
        B.grad = None
        h = L.forward(x)
        (0.5 * (h - y).pow(2).sum()).backward()
        with torch.no_grad():
            for P, key in ((A, "A"), (B, "B")):
                g = P.grad
                if opt == "sgd":
                    P -= eta * g
                else:
                    st["m" + key] = 0.9 * st["m" + key] + 0.1 * g
                    st["v" + key] = 0.999 * st["v" + key] + 0.001 * g * g
                    mh = st["m" + key] / (1 - 0.9**t)
                    vh = st["v" + key] / (1 - 0.999**t)
                    P -= eta * mh / (vh.sqrt() + 1e-8)
        with torch.no_grad():
            ht = L.forward(x)
        dh.append(float((ht - h0).norm()))
        loss_ratio.append(float(0.5 * (ht - y).pow(2).sum()) / loss0)
    return dh, loss_ratio


def main():
    L0, x0, y0 = setup("alpha_over_r", 8)
    with torch.no_grad():
        target_distance = float((y0 - L0.forward(x0)).norm())         # 배치 원소 하나라 손실을 0까지 줄일 수 있고 출력 변화는 이 거리에서 포화
    res = {"setup": {"d_in": 256, "d_out": 64, "alpha": 8.0, "steps": STEPS, "ranks": list(RANKS), "target_distance_||y-h0||": target_distance}}
    for opt, eta in (("sgd", 0.01), ("sgd", 1e-4), ("adam", 0.01)):
        block = {}
        for mode in MODES:
            rows = {}
            for r in RANKS:
                dh, lr_ = run(mode, r, opt, eta)
                rows[str(r)] = {"dh": dh, "loss_ratio": lr_, "diverged": bool(max(lr_) > 1e3 or any(v != v for v in lr_))}
            # 랭크 불변성: 스텝 t에서 ||dh||(r = 256) / ||dh||(r = 32)
            inv = {str(t): rows["256"]["dh"][t - 1] / rows["32"]["dh"][t - 1] for t in (1, 2, 5, 10)}
            block[mode] = {"by_rank": rows, "dh_ratio_r256_over_r32": inv}
        res[f"{opt}_eta={eta}"] = block
    (HERE / "r4_multistep_scaling_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for key, block in res.items():
        if key == "setup":
            continue
        print(key)
        for mode, v in block.items():
            print("  ", mode, {t: round(x, 3) for t, x in v["dh_ratio_r256_over_r32"].items()}, "diverged", [r for r, d in v["by_rank"].items() if d["diverged"]],
                  "dh10", {r: round(d["dh"][-1], 2) for r, d in v["by_rank"].items()}, "loss10", {r: round(d["loss_ratio"][-1], 3) for r, d in v["by_rank"].items()})


if __name__ == "__main__":
    main()
