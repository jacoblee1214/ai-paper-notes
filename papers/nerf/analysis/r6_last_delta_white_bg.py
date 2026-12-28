"""R6: 공식 코드의 마지막 δ = 1e10과 흰 배경 항 (1 - acc)의 상호작용 크기. 닫힌 식 산술이고 모델·학습은 없다.

공식 `raw2outputs`(run_nerf.py 93-163행)는 마지막 표본의 δ_N을 1e10으로 두고, white_bkgd이면 rgb + (1 - acc)를 반환한다.
마지막 표본의 σ_N = ReLU(raw)이 아주 작은 양수여도 α_N = 1 - exp(-σ_N 1e10)은 1이 되어, 남은 투과 T_N 전부가 마지막 표본의 색 c_N으로 가고 배경(흰색)은 사라진다.
여기서는 같은 σ 수열에 대해 (공식) δ_N = 1e10 대 (대안) δ_N = 평균 간격 h = 1/16 으로 화소를 계산해 차이를 잰다.
float32(공식 TF 구현의 자료형)와 float64를 둘 다 센다. 광선의 앞 N-1개 표본은 σ = 0(빈 공간)으로 두어 T_N = 1에서 시작하고, T_N < 1인 경우는 앞쪽에 불투명도 1 - T_N의 얇은 막을 두어 만든다.
실행: python r6_last_delta_white_bg.py -> r6_last_delta_white_bg_results.json
"""
import json
import math
from pathlib import Path

import torch

from minimal_impl import composite_official

torch.set_num_threads(1)
OUT = Path(__file__).with_name("r6_last_delta_white_bg_results.json")
N, H = 64, 1.0 / 16
t = torch.linspace(2.0, 6.0, N, dtype=torch.float64)
sigma_tails = [0.0] + [10.0 ** e for e in range(-14, 3)]  # σ_N (ReLU 뒤)
T_levels = [1.0, 0.5, 0.1]
c_last_logit = 0.0  # c_N = sigmoid(0) = 0.5 (회색)


def pixel(dtype, sigma_N, T_N, last_delta):
    """흰 배경 합성 화소(채널 평균 아님, 모든 채널 같음) = Σ w_i c_i + (1 - acc)."""
    z = t.to(dtype)
    sig = torch.zeros(N, dtype=dtype)
    # 앞쪽 얇은 막: 표본 3에 σ δ = -ln T_N 이 되는 밀도, 그 색은 검정(logit -20, c ≈ 0)
    if T_N < 1.0:
        sig[3] = -math.log(T_N) / (z[4] - z[3])
    sig[-1] = sigma_N
    raw_rgb = torch.zeros(N, 3, dtype=dtype)
    raw_rgb[3] = -20.0
    raw_rgb[-1] = c_last_logit
    if last_delta == "official":
        rgb, w, acc = composite_official(sig, raw_rgb, z)
    else:  # 대안: 마지막 δ를 평균 간격 h로
        delta = torch.cat([z[1:] - z[:-1], torch.full((1,), H, dtype=dtype)])
        alpha = 1 - torch.exp(-sig * delta)
        T = torch.cumprod(torch.cat([torch.ones(1, dtype=dtype), 1 - alpha + 1e-10]), 0)[:-1]
        w = alpha * T
        rgb = (w[:, None] * torch.sigmoid(raw_rgb)).sum(0)
        acc = w.sum()
    return float((rgb + (1 - acc))[0]), float(acc), float(w[-1])


res = {"setup": dict(N=N, h=H, c_last=0.5, front_film_color="검정(≈0)"), "rows": []}
for dtype, name in [(torch.float32, "float32"), (torch.float64, "float64")]:
    for T_N in T_levels:
        for s in sigma_tails:
            po, ao, wo = pixel(dtype, s, T_N, "official")
            pa, aa, wa = pixel(dtype, s, T_N, "alt")
            res["rows"].append(dict(dtype=name, T_N=T_N, sigma_N=s, pixel_official=po, acc_official=ao, last_weight_official=wo,
                                    pixel_alt=pa, acc_alt=aa, abs_diff=abs(po - pa)))
# 기울기: d pixel / d σ_N 을 autograd로(float64), 공식 대 대안
def grad_pixel(sigma_N, T_N, last_delta):
    s = torch.tensor(sigma_N, dtype=torch.float64, requires_grad=True)
    z = t
    sig_front = torch.zeros(N, dtype=torch.float64)
    raw_rgb = torch.zeros(N, 3, dtype=torch.float64)
    raw_rgb[3] = -20.0
    front = torch.zeros(N, dtype=torch.float64)
    if T_N < 1.0:
        front[3] = -math.log(T_N) / (z[4] - z[3])
    sig = front + torch.nn.functional.one_hot(torch.tensor(N - 1), N).double() * s
    d = torch.cat([z[1:] - z[:-1], torch.full((1,), 1e10 if last_delta == "official" else H, dtype=torch.float64)])
    alpha = 1 - torch.exp(-sig * d)
    T = torch.cumprod(torch.cat([torch.ones(1, dtype=torch.float64), 1 - alpha + 1e-10]), 0)[:-1]
    w = alpha * T
    pix = (w[:, None] * torch.sigmoid(raw_rgb)).sum(0)[0] + (1 - w.sum())
    pix.backward()
    return float(s.grad)


res["grad"] = [dict(sigma_N=s, T_N=1.0, grad_official=grad_pixel(s, 1.0, "official"), grad_alt=grad_pixel(s, 1.0, "alt"))
               for s in [1e-12, 1e-11, 1e-10, 3e-10, 1e-9, 1e-8, 1e-6, 1e-3, 1.0]]
# 흰 배경이 보이려면 σ_N 이 얼마 이하여야 하나: 공식 δ에서 화소 오차 < 0.01 (T_N = 1)
rows = [r for r in res["rows"] if r["dtype"] == "float64" and r["T_N"] == 1.0]
res["sigma_N_for_error_below_1pct_official"] = max(r["sigma_N"] for r in rows if abs(r["pixel_official"] - 1.0) < 0.01)
res["sigma_N_for_error_below_1pct_alt"] = max(r["sigma_N"] for r in rows if abs(r["pixel_alt"] - 1.0) < 0.01)
OUT.write_text(json.dumps(res, indent=1))
print("흰 배경 유지(오차 <1%) 최대 σ_N: 공식", res["sigma_N_for_error_below_1pct_official"], " 대안(δ_N=h)", res["sigma_N_for_error_below_1pct_alt"])
for r in res["rows"]:
    if r["dtype"] == "float32" and r["T_N"] in (1.0, 0.5):
        print(f"{r['dtype']} T_N {r['T_N']:.1f} σ_N {r['sigma_N']:.0e}  공식 화소 {r['pixel_official']:.4f} (acc {r['acc_official']:.4f})  대안 {r['pixel_alt']:.4f}")
for g in res["grad"]:
    print(g)
