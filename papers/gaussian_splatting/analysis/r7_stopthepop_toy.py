"""R7: StopThePop류 화소별(계층) 정렬을 토이로 구현해 `03` §5의 정렬 오차가 줄어드는지 본다. 학습·무작위 없음, float64, CPU.

설정: 정사영 카메라(광선이 z축 방향), 3D Gaussian 둘, 화소 격자 41x41 (x, y in [-3, 3]).
화소 p의 광선 위에서 Gaussian i의 밀도는 z에 대한 1차원 Gaussian이다: 정밀도 P_zz = (Σ⁻¹)_zz, 봉우리 z*_i(p) = μ_z - (Σ⁻¹)_{z,xy}(p - μ_xy)/P_zz,
광학 깊이 τ_i(p) = κ_i exp(-1/2 dᵀ Σ_xy⁻¹ d) sqrt(2π / P_zz) (d = p - μ_xy, 선적분이 정확).
렌더 방식:
  exact : 밀도 합과 밀도 가중 평균 색의 부피 적분(z 구적 6001점) — 03 §5와 같은 '정확한 렌더' 모델
  mean  : 3DGS식. 모든 화소에서 평균 깊이 μ_z 순서로 정렬, 알파 α_i = 1 - exp(-τ_i)로 합성
  pixel : 화소마다 광선 위 봉우리 z*_i(p) 순서로 정렬(StopThePop의 화소별 정렬의 극한)
  tile  : 8x8 화소 타일마다 타일 중심의 z*_i 순서로 정렬(계층 정렬이 타일까지만 내려간 근사)
세 정렬이 같은 알파 합성 모델을 쓰므로, mean과 pixel의 차이는 순서만의 효과이고 pixel의 남은 오차는 '겹치는 밀도를 따로 합성하는 모델'의 차이다.
실행: python r7_stopthepop_toy.py -> r7_stopthepop_toy_results.json
"""
import json
import math
from pathlib import Path

import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
OUT = Path(__file__).with_name("r7_stopthepop_toy_results.json")
N = 41
GX = torch.linspace(-3, 3, N)
PX, PY = torch.meshgrid(GX, GX, indexing="xy")
P = torch.stack([PX, PY], -1).reshape(-1, 2)  # (1681, 2)
ZS = torch.linspace(-9, 9, 6001)
DZ = float(ZS[1] - ZS[0])


def rot_from_axis(axis):
    """첫 열이 axis인 회전행렬(나머지 두 열은 직교 보충)."""
    a = torch.tensor(axis, dtype=torch.float64)
    a = a / a.norm()
    helper = torch.tensor([0.0, 1.0, 0.0]) if abs(a[1]) < 0.9 else torch.tensor([1.0, 0.0, 0.0])
    b = torch.cross(a, helper, dim=0)
    b = b / b.norm()
    c = torch.cross(a, b, dim=0)
    return torch.stack([a, b, c], 1)


def gaussian(mu, axis, scales, tau0):
    R = rot_from_axis(axis)
    S = torch.diag(torch.tensor(scales) ** 2)
    cov = R @ S @ R.T
    prec = torch.linalg.inv(cov)
    mu = torch.tensor(mu)
    sxy = cov[:2, :2]
    pzz = prec[2, 2]
    # 중심 광선(p = mu_xy)에서 광학 깊이가 tau0가 되도록 kappa 설정
    kappa = tau0 / math.sqrt(2 * math.pi / float(pzz))
    return dict(mu=mu, prec=prec, sxy_inv=torch.linalg.inv(sxy), pzz=float(pzz), kappa=kappa)


def per_pixel(g):
    d = P - g["mu"][:2]
    zpeak = g["mu"][2] - (d @ g["prec"][:2, 2]) / g["pzz"]
    tau = g["kappa"] * torch.exp(-0.5 * torch.einsum("pi,ij,pj->p", d, g["sxy_inv"], d)) * math.sqrt(2 * math.pi / g["pzz"])
    return zpeak, tau


def exact_render(gs, colors):
    zpeak = []
    taus = []
    for g in gs:
        z, t = per_pixel(g)
        zpeak.append(z)
        taus.append(t)
    zpeak, taus = torch.stack(zpeak), torch.stack(taus)       # (G, P)
    var = 1.0 / torch.tensor([g["pzz"] for g in gs])[:, None]  # (G, 1)
    out = torch.zeros(P.shape[0], 3)
    for s in range(0, P.shape[0], 200):
        sl = slice(s, s + 200)
        amp = taus[:, sl] / torch.sqrt(2 * math.pi * var)               # 봉우리 밀도
        dens = amp[:, :, None] * torch.exp(-0.5 * (ZS[None, None] - zpeak[:, sl, None]) ** 2 / var[:, :, None])  # (G, p, Z)
        sig = dens.sum(0)
        col = (dens[..., None] * colors[:, None, None]).sum(0) / sig.clamp(min=1e-300)[..., None]
        T = torch.exp(-(torch.cumsum(sig, -1) - sig) * DZ)
        out[sl] = (T[..., None] * (1 - torch.exp(-sig * DZ))[..., None] * col).sum(1)
    return out, zpeak, taus


def sequential(keys, taus, colors):
    """keys: (G, P) 정렬 키(작은 것이 앞). 알파 합성."""
    order = torch.argsort(keys, dim=0)                        # (G, P)
    a = 1 - torch.exp(-torch.gather(taus, 0, order))
    c = colors[order]                                          # (G, P, 3)
    T = torch.cumprod(torch.cat([torch.ones(1, a.shape[1]), 1 - a[:-1]], 0), 0)
    return (T[..., None] * a[..., None] * c).sum(0)


def tile_keys(zfun, gs, tile=8):
    """타일 중심에서의 z* 순서를 타일 안 모든 화소에 쓴다."""
    keys = torch.zeros(len(gs), P.shape[0])
    ix = (torch.arange(N) // tile)
    for ty in range(ix.max() + 1):
        for tx in range(ix.max() + 1):
            xs = torch.nonzero(ix == tx).squeeze(-1)
            ys = torch.nonzero(ix == ty).squeeze(-1)
            cx, cy = GX[xs].mean(), GX[ys].mean()
            idx = (ys[:, None] * N + xs[None, :]).reshape(-1)
            for i, g in enumerate(gs):
                d = torch.stack([cx, cy]) - g["mu"][:2]
                keys[i, idx] = g["mu"][2] - (d @ g["prec"][:2, 2]) / g["pzz"]
    return keys


colors = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
scenes = {
    "X 교차(타원 둘이 xz 평면에서 X, 평균 깊이 거의 같음)": [
        gaussian([0.0, 0.0, 0.05], [1, 0, 1], [1.6, 0.35, 0.35], 1.5),
        gaussian([0.0, 0.0, 0.0], [1, 0, -1], [1.6, 0.35, 0.35], 1.5)],
    "완만한 기울기(같은 방향으로 기울어 순서 안 바뀜)": [
        gaussian([0.0, 0.0, 0.0], [1, 0, 0.4], [1.6, 0.35, 0.35], 1.5),
        gaussian([0.0, 0.0, 2.5], [1, 0, 0.4], [1.6, 0.35, 0.35], 1.5)],
    "겹침 없음(깊이 12 떨어짐, 둥근 모양)": [
        gaussian([0.0, 0.0, -6.0], [0, 0, 1], [0.5, 0.5, 0.5], 1.5),
        gaussian([0.0, 0.0, 6.0], [0, 0, 1], [0.5, 0.5, 0.5], 1.5)],
}
res = {"grid": N, "tile": 8, "z_samples": int(ZS.numel()), "scenes": {}}
for name, gs in scenes.items():
    ex, zpeak, taus = exact_render(gs, colors)
    mean_keys = torch.stack([g["mu"][2].expand(P.shape[0]) for g in gs])
    img = {"mean": sequential(mean_keys, taus, colors), "pixel": sequential(zpeak, taus, colors), "tile": sequential(tile_keys(None, gs), taus, colors)}
    row = {}
    true_first = torch.argmin(zpeak, 0)
    mean_first = torch.argmin(mean_keys, 0)
    covered = taus.max(0).values > 0.01
    row["pixels_with_order_differing_from_pixel_sort"] = int(((true_first != mean_first) & covered).sum())
    row["covered_pixels"] = int(covered.sum())
    for k, v in img.items():
        e = (v - ex).abs().max(-1).values
        row[k] = dict(max_abs_err=float(e.max()), mean_abs_err_over_covered=float(e[covered].mean()))
    res["scenes"][name] = row
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
for n, r in res["scenes"].items():
    print(n, json.dumps(r, ensure_ascii=False))
