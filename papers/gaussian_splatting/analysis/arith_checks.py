"""minimal_impl.py로 03·04에 쓰는 수치를 재는 스크립트(학습 없음, CPU, 수 초).

- 3DGS 알파 프로파일 대 정확한 부피 알파의 최대 차이(광학 깊이별)
- 깊이 방향으로 겹칠 때 정렬 합성 대 부피 렌더링의 오차
- 1차 근사(식 5)의 상대 오차 대 Gaussian 크기
- 타일 렌더러와 조밀 렌더러의 차이 대 빠진 알파 합 상한
- 반지름 산식, 기대 타일 수, 래스터라이저 메모리 표(해상도 x Gaussian 수 x 복제 배수)
- autograd 대 유한 차분 최대 상대 오차, 부록 A 식 (11) 오차, float32 T 복원 오차
결과는 arith_results.json에 저장한다.
"""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as m  # noqa: E402
import test_minimal_impl as t  # noqa: E402

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))


def alpha_gap():
    q = torch.linspace(0, 20, 2000)
    rows = {}
    for tau0 in [0.01, 0.05, 0.5, 1.0, 2.0, 5.0]:
        o = 1 - math.exp(-tau0)
        gap = (t.exact_alpha_profile(torch.tensor(tau0), q) - o * torch.exp(-0.5 * q))
        rows[str(tau0)] = dict(center_alpha=round(o, 4), max_gap=round(gap.max().item(), 4),
                               at_mahalanobis_sq=round(q[gap.argmax()].item(), 2),
                               alpha_exact_at_q9=round(t.exact_alpha_profile(torch.tensor(tau0), torch.tensor(9.0)).item(), 5),
                               alpha_splat_at_q9=round(o * math.exp(-4.5), 5))
    return rows


def ordering_error():
    zs = torch.linspace(-30, 40, 280001)
    colors = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    kappa = torch.tensor([1.5, 4.0])
    out = {}
    for name, mu, var in [("separated_dz12_sd0.5", [0.0, 12.0], [0.25, 0.25]), ("nested_big_and_small", [0.0, 1.0], [2.25, 0.04]),
                          ("close_equal_width", [0.0, 0.5], [0.25, 0.25])]:
        mu, var = torch.tensor(mu), torch.tensor(var)
        ex = t.ray_volume_render(kappa, mu, var, colors, zs)
        sq = t.sequential_alpha_render(kappa, mu, var, colors)
        out[name] = dict(exact=[round(x, 4) for x in ex.tolist()], sorted_alpha=[round(x, 4) for x in sq.tolist()],
                         max_abs_err=float((ex - sq).abs().max()))
    return out


def linearization_error():
    q = torch.tensor([0.8, 0.3, -0.4, 0.3])
    q = q / q.norm()
    mean, f = torch.tensor([0.4, -0.3, 4.0]), 100.0
    nodes, w1 = np.polynomial.hermite_e.hermegauss(9)
    nodes, w1 = torch.tensor(nodes), torch.tensor(w1) / math.sqrt(2 * math.pi)
    grid = torch.stack(torch.meshgrid(nodes, nodes, nodes, indexing="ij"), -1).reshape(-1, 3)
    w = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).reshape(-1)
    out = {}
    for sc in [0.8, 0.4, 0.2, 0.1, 0.05, 0.025]:
        cov = m.covariance_3d(torch.tensor([1.0, 0.5, 0.3]) * sc, q)
        c2, _ = m.project_covariance(cov, mean, torch.eye(3), torch.zeros(3), f, f)
        pts = mean + grid @ torch.linalg.cholesky(cov).T
        u = torch.stack([f * pts[:, 0] / pts[:, 2], f * pts[:, 1] / pts[:, 2]], -1)
        mu = (w[:, None] * u).sum(0)
        ex = ((u - mu).T * w) @ (u - mu)
        out[str(sc)] = dict(rel_err=float((ex - c2).norm() / ex.norm()), sigma_max_over_depth=round(sc / 4.0, 4))
    return out


def tiled_vs_dense():
    res = []
    for seed in range(3):
        g = torch.Generator().manual_seed(100 + seed)
        H = W = 48
        cam = t.make_cam(W, H)
        means, scales, quats, op, col = t.make_scene(30, g, scale=(0.05, 0.2))
        bg = torch.tensor([0.2, 0.2, 0.2])
        dense, _, _ = m.render(means, scales, quats, op, col, cam, H, W, bg=bg, code_rules=False)
        tiled, _, b = m.render_tiled(means, scales, quats, op, col, cam, H, W, bg=bg, code_rules=False)
        tiled_code, _, _ = m.render_tiled(means, scales, quats, op, col, cam, H, W, bg=bg, code_rules=True)
        res.append(dict(seed=seed, instances=b["num_rendered"], gaussians=30, instances_per_gaussian=round(b["num_rendered"] / 30, 2),
                        max_abs_diff_dense_vs_tiled_plain=float((dense - tiled).abs().max()),
                        max_abs_diff_dense_vs_tiled_code_rules=float((dense - tiled_code).abs().max())))
    return res


def radius_table():
    rows = {}
    for lam in [0.3, 0.5, 1.0, 4.0, 25.0, 100.0, 400.0]:
        cov = lam * torch.eye(2)
        rows[str(lam)] = dict(code_radius=int(m.screen_radius(cov)), plain_3sigma_ceil=math.ceil(3 * math.sqrt(lam)),
                              expected_tiles=round(m.tiles_touched_expected(int(m.screen_radius(cov))), 2))
    return rows


def memory_table():
    rows = []
    for name, (H, W) in {"1080p": (1080, 1920), "bicycle-like 1237x822": (822, 1237)}.items():
        for P in [1e6, 3.11e6, 5e6]:
            for k in [2, 5, 10, 20]:
                r = m.rasterizer_bytes(int(P), int(P * k), H, W)
                rows.append(dict(resolution=name, gaussians_million=P / 1e6, tiles_per_gaussian=k,
                                 geometry_MB=round(r["geometry"] / 1e6, 1), binning_MB=round(r["binning"] / 1e6, 1),
                                 image_MB=round(r["image"] / 1e6, 1), total_MB=round(r["total"] / 1e6, 1),
                                 binning_MB_without_sort_temp=round(int(P * k) * 24 / 1e6, 1)))
    ranges_per_tile_only = 8 * math.ceil(1080 / 16) * math.ceil(1920 / 16)
    return dict(rows=rows, image_ranges_actual_1080p_MB=round(1080 * 1920 * 8 / 1e6, 2),
                image_ranges_if_per_tile_MB=round(ranges_per_tile_only / 1e6, 3),
                geometry_bytes_per_gaussian=sum(m.GEOMETRY_FIELDS.values()),
                params_bytes_per_gaussian=4 * m.PARAMS_PER_GAUSSIAN,
                training_state_bytes_per_gaussian=m.training_state_bytes(1),
                training_state_GB_at_3p11M=round(m.training_state_bytes(3110000) / 1e9, 2),
                gaussians_million_to_reach_20GB_training_state=round(20e9 / m.training_state_bytes(1) / 1e6, 1))


def gradient_checks():
    g = torch.Generator().manual_seed(40)
    H = W = 12
    cam = t.make_cam(W, H, fx=40.0)
    means, scales, quats, op, col = t.make_scene(4, g, spread=0.3, depth=(3.0, 5.0), scale=(0.1, 0.25))
    wts = torch.randn(H, W, 3, generator=g)
    params = dict(means=means, log_s=scales.log(), quat=quats * 1.3, op_logit=torch.logit(op), col=col)
    order = torch.argsort(m.prepare_splats(means, scales, quats, op, cam)["depth"])

    def loss_fn(p):
        img, _, _ = m.render(p["means"], p["log_s"].exp(), p["quat"], torch.sigmoid(p["op_logit"]), p["col"], cam, H, W,
                             bg=torch.zeros(3), order=order)
        return (img * wts).sum()

    leaves = {k: v.clone().requires_grad_(True) for k, v in params.items()}
    loss_fn(leaves).backward()
    out = {}
    for name in params:
        def f(x, name=name):
            p = {k: v.detach() for k, v in params.items()}
            p[name] = x
            return loss_fn(p).item()

        fd = t.finite_difference(f, params[name].detach())
        auto = leaves[name].grad
        out[name] = dict(max_abs_grad=float(fd.abs().max()), max_abs_err=float((auto - fd).abs().max()),
                         rel_err=float((auto - fd).abs().max() / fd.abs().max().clamp(min=1e-3)))
    gq = torch.Generator().manual_seed(4)
    q = (t.rand_unit_quat(1, gq)[0] * 0.9).requires_grad_(True)
    s = 0.1 + torch.rand(3, generator=gq)
    jac = torch.autograd.functional.jacobian(lambda qq: m.scaled_rotation(s, qq, normalize=False), q).permute(2, 0, 1)
    out["paper_eq11_max_abs_err"] = float((jac - t.paper_dM_dq(q.detach(), s)).abs().max())
    return out


def recover_T_error():
    out = {}
    for n in [20, 60, 200]:
        g = torch.Generator().manual_seed(30)
        alpha = 0.05 + 0.5 * torch.rand(n, generator=g)
        alpha = torch.minimum(alpha, torch.tensor(0.99))
        fwd = torch.cumprod(1 - alpha, 0)
        expected = torch.cat([torch.ones(1), fwd[:-1]]).flip(0)
        a32 = alpha.to(torch.float32)
        rec = torch.stack(m.recover_transmittance(torch.prod(1 - a32), a32.flip(0).tolist())).to(torch.float64)
        valid = expected > 1e-30
        out[str(n)] = dict(final_T=float(fwd[-1]), max_rel_err_float32=float(((rec - expected).abs() / expected)[valid].max()))
    return out


def main():
    out = dict(alpha_gap=alpha_gap(), ordering_error=ordering_error(), linearization_error=linearization_error(),
               tiled_vs_dense=tiled_vs_dense(), radius_table=radius_table(), memory=memory_table(),
               gradient_checks=gradient_checks(), recover_T_float32=recover_T_error())
    json.dump(out, open(os.path.join(HERE, "arith_results.json"), "w"), indent=1, ensure_ascii=False)
    for k in ["alpha_gap", "ordering_error", "linearization_error", "tiled_vs_dense", "radius_table", "gradient_checks", "recover_T_float32"]:
        print(k, json.dumps(out[k], ensure_ascii=False))
    mem = out["memory"]
    print({k: v for k, v in mem.items() if k != "rows"})
    for r in mem["rows"]:
        if r["gaussians_million"] == 3.11 and r["tiles_per_gaussian"] in (5, 10):
            print(r)


if __name__ == "__main__":
    main()
