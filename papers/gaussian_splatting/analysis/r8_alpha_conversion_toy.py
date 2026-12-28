"""R8: 3DGS의 (o, Σ)를 부피 (κ, Σ)로 바꿔(τ0 = -ln(1 - o)) 광선 구적으로 렌더했을 때 3DGS 렌더와의 차이를 계산한다(P1의 토이판). 학습 없음, float64.

설정: 정사영 카메라, 깊이로 충분히 떨어진(평균 깊이 간격 4, 깊이 방향 표준편차 0.4) 3D Gaussian 셋이 화면에서 겹쳐 있다. 깊이 정렬 오차가 없는 조건이라 차이는 알파 프로파일 때문이다.
  3DGS 렌더 : α_i(p) = o exp(-q_i(p)/2), 깊이 순서로 알파 합성 (식 2-3)
  변환 렌더  : 같은 Σ에서 중심 광학 깊이 τ0 = -ln(1 - o)인 부피 Gaussian의 정확한 선적분 τ_i(p) = τ0 exp(-q_i(p)/2), α_i = 1 - exp(-τ_i) 로 합성
  검증      : 변환 렌더를 z축 구적(밀도 합, 6001점)으로도 계산해 같은지 확인(깊이 분리 조건)
o ∈ {0.1, 0.3, 0.5, 0.8, 0.95, 0.99}. 값은 화소 [0, 1] 범위 RGB, PSNR은 최댓값 1 기준이다.
실행: python r8_alpha_conversion_toy.py -> r8_alpha_conversion_toy_results.json
"""
import json
import math
from pathlib import Path

import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
OUT = Path(__file__).with_name("r8_alpha_conversion_toy_results.json")
N = 41
GX = torch.linspace(-3, 3, N)
PX, PY = torch.meshgrid(GX, GX, indexing="xy")
P = torch.stack([PX, PY], -1).reshape(-1, 2)
ZS = torch.linspace(-9, 9, 6001)
DZ = float(ZS[1] - ZS[0])

MU = torch.tensor([[-0.8, 0.0, -4.0], [0.0, 0.3, 0.0], [0.8, -0.2, 4.0]])      # 화면에서 겹치고 깊이로 4씩 떨어짐
SXY = [torch.diag(torch.tensor([s * s, s * s])) for s in (1.0, 1.1, 0.9)]
VZ = 0.4 ** 2
COLORS = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def q_of(i):
    d = P - MU[i, :2]
    return torch.einsum("pi,ij,pj->p", d, torch.linalg.inv(SXY[i]), d)


def over(alpha):
    """깊이 순서(i 오름차순)로 알파 합성. alpha (G, P)."""
    T = torch.cumprod(torch.cat([torch.ones(1, alpha.shape[1]), 1 - alpha[:-1]], 0), 0)
    return (T[..., None] * alpha[..., None] * COLORS[:, None]).sum(0)


def volume_quadrature(tau0):
    """깊이 분리 조건에서 변환한 부피를 z축 구적으로 렌더(밀도 합과 밀도 가중 평균 색)."""
    out = torch.zeros(P.shape[0], 3)
    amp = [tau0 * torch.exp(-0.5 * q_of(i)) / math.sqrt(2 * math.pi * VZ) for i in range(3)]
    for s in range(0, P.shape[0], 200):
        sl = slice(s, s + 200)
        dens = torch.stack([amp[i][sl, None] * torch.exp(-0.5 * (ZS[None] - MU[i, 2]) ** 2 / VZ) for i in range(3)])  # (3, p, Z)
        sig = dens.sum(0)
        col = (dens[..., None] * COLORS[:, None, None]).sum(0) / sig.clamp(min=1e-300)[..., None]
        T = torch.exp(-(torch.cumsum(sig, -1) - sig) * DZ)
        out[sl] = (T[..., None] * (1 - torch.exp(-sig * DZ))[..., None] * col).sum(1)
    return out


def psnr(a, b):
    mse = float(((a - b) ** 2).mean())
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


res = {"rows": []}
for o in (0.1, 0.3, 0.5, 0.8, 0.95, 0.99):
    tau0 = -math.log(1 - o)
    q = torch.stack([q_of(i) for i in range(3)])
    splat = over(o * torch.exp(-0.5 * q))
    conv = over(1 - torch.exp(-tau0 * torch.exp(-0.5 * q)))
    covered = (o * torch.exp(-0.5 * q)).max(0).values > 0.01
    diff = (splat - conv).abs().max(-1).values
    row = dict(o=o, tau0=tau0, psnr=psnr(splat, conv), max_abs_diff=float(diff.max()), mean_abs_diff_covered=float(diff[covered].mean()),
               converted_is_larger_everywhere=bool(((conv - splat).sum(-1) >= -1e-12).all()))
    if o in (0.5, 0.95):
        row["quadrature_vs_converted_max_abs"] = float((volume_quadrature(tau0) - conv).abs().max())
    res["rows"].append(row)
OUT.write_text(json.dumps(res, indent=1))
for r in res["rows"]:
    print(r)
