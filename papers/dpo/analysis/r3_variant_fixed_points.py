"""R3: IPO, cDPO(label smoothing), DPOP의 모집단 손실을 03 §4의 토이(시퀀스 27개 표, 쌍은 참조에서, 라벨은 BT)에서 계산한다.

손실은 u = log pi - log pi_ref (로그 비율)와 h_ab = u_a - u_b로 쓴다. p* = sigma(R_a - R_b), 쌍 분포 mu는 참조 곱 분포(대각 제외).
  DPO    : CE(p*, sigma(beta h))
  cDPO   : CE(p', sigma(beta h)), p' = (1 - eps) p* + eps (1 - p*)         (저자 코드의 label_smoothing)
  IPO    : p (h - tau)^2 + (1 - p)(h + tau)^2, tau = 1/(2 beta)            (저자 코드의 ipo 분기)
  DPOP   : DPO에 승자 항 -lambda max(0, -u_w)를 마진 안에 더함 (arXiv:2402.13228 초록 수준에서 알려진 형태, 본문 식은 확인하지 않음)
고정점: DPO는 pi*, IPO는 닫힌 식(아래), cDPO와 DPOP는 뉴턴 스텝 많아야 10번(학습 루프가 아니라 27차원 볼록 문제의 정확한 풀이 시도, 잔차를 결과에 적음).
학습·표본 추출 없음. 결과: r3_variant_fixed_points_results.json. 실행: python r3_variant_fixed_points.py
"""
import json
from pathlib import Path

import torch
from torch.autograd.functional import hessian
from torch.nn import functional as F

import minimal_impl as m

torch.set_default_dtype(torch.float64)
HERE = Path(__file__).parent
V, T = 3, 3
g = torch.Generator().manual_seed(0)
ref_theta = torch.randn(V + 1, V, generator=g)
seqs = m.all_sequences(V, T)
R = torch.randn(27, generator=g)
ref = m.seq_logprobs(ref_theta, seqs)
q = ref.exp()
mu = m.pair_weights(q)
P = torch.sigmoid(R.unsqueeze(-1) - R.unsqueeze(-2))      # p*(a > b)


def losses(u, beta, kind, eps=0.0, lam=0.0):
    """u: [27] 로그 비율(정규화된 pi에 대한). 모집단 손실의 정확한 합."""
    h = u.unsqueeze(-1) - u.unsqueeze(-2)
    if kind in ("dpo", "cdpo"):
        pp = P if kind == "dpo" else (1 - eps) * P + eps * (1 - P)
        ce = -(pp * F.logsigmoid(beta * h) + (1 - pp) * F.logsigmoid(-beta * h))
    elif kind == "ipo":
        tau = 1.0 / (2 * beta)
        ce = P * (h - tau) ** 2 + (1 - P) * (h + tau) ** 2
    elif kind == "dpop":
        pen = lam * torch.relu(-u)                          # 승자로 뽑힐 때의 벌점 max(0, log ref / pi)
        a = beta * (h - pen.unsqueeze(-1))                  # (a, b)에서 a가 승자
        b = beta * (-h - pen.unsqueeze(-2))                 # 같은 쌍에서 b가 승자: 마진 u_b - u_a, 벌점 pen_b
        ce = -(P * F.logsigmoid(a) + (1 - P) * F.logsigmoid(b))
    else:
        raise ValueError(kind)
    return (mu * ce).sum()


def L_of_z(z, beta, kind, **kw):
    lp = F.log_softmax(z, -1)
    return losses(lp - ref, beta, kind, **kw)


def grad_z(z, beta, kind, **kw):
    zz = z.clone().requires_grad_(True)
    (gz,) = torch.autograd.grad(L_of_z(zz, beta, kind, **kw), zz)
    return gz


def rlhf_grad(z, beta):
    return m.rlhf_grad_logits(z, ref, R, beta)


def summarize(lp, beta):
    u = lp - ref
    opt = m.optimal_logp(ref, R, beta)
    Rc = R - R.mean()
    uc = u - u.mean()
    slope = float((uc * Rc).sum() / (Rc * Rc).sum())          # u를 R에 회귀한 기울기 (DPO 고정점에서는 1/beta)
    return {"KL(fp||pi*)": float(m.kl(lp, opt)), "KL(fp||ref)": float(m.kl(lp, ref)), "E_fp[R]": float((lp.exp() * R).sum()),
            "mass_on_argmax_R": float(lp.exp()[R.argmax()]), "slope_u_on_R_times_beta": slope * beta,
            "corr_u_R": float(torch.corrcoef(torch.stack([u, R]))[0, 1]), "u_range(max-min)": float(u.max() - u.min())}


def ipo_fixed_point(beta):
    """IPO 모집단 최솟점(닫힌 식). 손실은 u의 차이에만 의존하는 이차식이고 곱 분포 쌍에서 라플라시안이 q_a (u_a - ubar)에 비례해
    u_a = c + tau * sum_b q_b (2 p*_ab - 1) 가 된다. c는 sum q e^u = 1로 정한다(이분법 없이 logsumexp)."""
    tau = 1.0 / (2 * beta)
    s = (2 * P - 1)
    s = s - torch.diag(torch.diag(s))
    u0 = tau * (s * q.unsqueeze(0)).sum(-1)                  # sum_b q_b s_ab
    c = -torch.logsumexp(ref + u0, 0)
    return ref + u0 + c


def newton(z0, beta, kind, steps=10, **kw):
    z = z0.clone()
    trace = []
    for i in range(steps + 1):
        gz = grad_z(z, beta, kind, **kw)
        trace.append(float(gz.abs().max()))
        if i == steps:
            break
        H = hessian(lambda zz: L_of_z(zz, beta, kind, **kw), z)
        d = -torch.linalg.pinv(H, rcond=1e-10) @ gz
        t, L0 = 1.0, float(L_of_z(z, beta, kind, **kw))
        while t > 1e-6 and float(L_of_z(z + t * d, beta, kind, **kw)) > L0 - 1e-4 * t * float(gz @ -d if False else -(gz @ d)):
            t *= 0.5
        z = z + t * d
    return z, trace


def main():
    out = {"setup": {"N": 27, "beta_list": [0.1, 0.5, 1.0]}}
    opt_by_beta = {b: m.optimal_logp(ref, R, b) for b in (0.1, 0.5, 1.0)}

    # --- 1. 참조에서의 방향 (z = ref, 즉 u = 0) ---
    D1 = {}
    for beta in (0.1, 0.5, 1.0):
        gd = -grad_z(ref, beta, "dpo")
        gr = rlhf_grad(ref, beta)
        row = {"cos(dpo,rlhf)": float(F.cosine_similarity(gd, gr, dim=0))}
        for name, kind, kw in (("cdpo0.1", "cdpo", dict(eps=0.1)), ("cdpo0.3", "cdpo", dict(eps=0.3)), ("ipo", "ipo", {}), ("dpop_lam50", "dpop", dict(lam=50.0))):
            gv = -grad_z(ref, beta, kind, **kw)
            row[name] = {"cos_with_dpo": float(F.cosine_similarity(gv, gd, dim=0)), "norm_ratio_to_dpo": float(gv.norm() / gd.norm())}
        D1[f"beta={beta}"] = row
    out["1_direction_at_reference"] = D1
    # 참조에서 작은 단계(DPO 방향으로 노름 0.2) 떨어진 점에서 방향: DPOP의 벌점이 켜지는가
    D1b = {}
    for beta in (0.1, 0.5):
        z1 = ref + 0.2 * (-grad_z(ref, beta, "dpo")) / (-grad_z(ref, beta, "dpo")).norm()
        gd = -grad_z(z1, beta, "dpo")
        gp = -grad_z(z1, beta, "dpop", lam=50.0)
        u1 = F.log_softmax(z1, -1) - ref
        D1b[f"beta={beta}"] = {"cos(dpop,dpo)_after_small_dpo_step": float(F.cosine_similarity(gp, gd, dim=0)), "n_sequences_with_u_negative": int((u1 < 0).sum()), "norm_ratio": float(gp.norm() / gd.norm())}
    out["1b_dpop_direction_after_small_step"] = D1b

    # --- 2. 고정점 ---
    D2 = {}
    for beta in (0.1, 0.5, 1.0):
        opt = opt_by_beta[beta]
        row = {"dpo": {**summarize(opt, beta), "grad_max_abs": float(grad_z(opt, beta, "dpo").abs().max())}}
        ipo = ipo_fixed_point(beta)
        row["ipo"] = {**summarize(ipo, beta), "grad_max_abs": float(grad_z(ipo, beta, "ipo").abs().max()),
                      "u_minus_c_bound_1_over_2beta": 1.0 / (2 * beta), "max_abs(u - mean_q u)": float((ipo - ref - (q * (ipo - ref)).sum()).abs().max())}
        for eps in (0.1, 0.3):
            z, tr = newton(opt.clone(), beta, "cdpo", steps=10, eps=eps)
            lp = F.log_softmax(z, -1)
            row[f"cdpo_eps{eps}"] = {**summarize(lp, beta), "newton_grad_trace": tr, "newton_steps": 10}
        z, tr = newton(opt.clone(), beta, "dpop", steps=10, lam=50.0)
        lp = F.log_softmax(z, -1)
        row["dpop_lam50"] = {**summarize(lp, beta), "newton_grad_trace": tr, "newton_steps": 10, "min_u": float((lp - ref).min()),
                             "grad_max_abs_at_pi_star": float(grad_z(opt, beta, "dpop", lam=50.0).abs().max()),
                             "n_u_negative_at_pi_star": int(((opt - ref) < 0).sum()), "n_u_negative_at_dpop_point": int(((lp - ref) < 0).sum())}
        D2[f"beta={beta}"] = row
    out["2_fixed_points"] = D2

    # --- 3. DPOP: pi_ref가 정확한 최솟점이 되는 lambda의 문턱 ---
    # 참조(u = 0)에서 정규화 접평면(sum q_a d_a = 0)의 모든 방향 d에 대해 단측 방향 도함수가 0 이상이면 pi_ref가 (볼록 손실의) 전역 최솟점이다.
    # 방향 도함수 = g . d + lam * sum_a c_a max(0, -d_a) (g: DPO 부분의 u 기울기, c_a: 벌점 계수). 둘 다 beta에 비례하므로 문턱 lambda는 beta와 무관하다.
    from scipy.optimize import linprog


    def dpop_parts():
        u = torch.zeros(27, requires_grad=True)
        s_ = torch.zeros(27, requires_grad=True)
        h = u.unsqueeze(-1) - u.unsqueeze(-2)
        a = (h - s_.unsqueeze(-1))                    # beta = 1, lambda = 1 (s_ = max(0, -u)를 독립 변수로)
        b = (-h - s_.unsqueeze(-2))
        L = (mu * -(P * F.logsigmoid(a) + (1 - P) * F.logsigmoid(b))).sum()
        gu, gs = torch.autograd.grad(L, (u, s_))
        return gu.detach().numpy(), gs.detach().numpy()


    g_u, c_s = dpop_parts()
    qn = q.numpy()


    def min_dirderiv(lam):
        # 변수 [d (27), t (27)], t_a >= max(0, -d_a), 최소화 g.d + lam c.t, sum q d = 0, |d| <= 1
        cost = list(g_u) + list(lam * c_s)
        A_ub = [[-1.0 if j == a_ else 0.0 for j in range(27)] + [-1.0 if j == a_ else 0.0 for j in range(27)] for a_ in range(27)]   # -d_a - t_a <= 0
        res = linprog(cost, A_ub=A_ub, b_ub=[0.0] * 27, A_eq=[list(qn) + [0.0] * 27], b_eq=[0.0], bounds=[(-1, 1)] * 27 + [(0, None)] * 27, method="highs")
        return float(res.fun)


    lo, hi = 0.0, 1e4
    for _ in range(60):
        mid = (lo + hi) / 2
        if min_dirderiv(mid) < -1e-12:
            lo = mid
        else:
            hi = mid
    out["3_dpop_reference_optimality"] = {"lambda_threshold_for_pi_ref_to_be_minimizer": hi, "min_dirderiv_at_lambda_0(beta=1 scale)": min_dirderiv(0.0),
                                         "min_dirderiv_at_1.5x_threshold": min_dirderiv(1.5 * hi), "min_dirderiv_at_0.5x_threshold": min_dirderiv(0.5 * hi),
                                         "note": "threshold independent of beta; lambda = 50 is the commonly cited default (original text not checked)"}
    print(out["3_dpop_reference_optimality"])
    (HERE / "r3_variant_fixed_points_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for b, row in D2.items():
        print(b)
        for k, v in row.items():
            print("  ", k, {a: (round(c, 5) if isinstance(c, float) else c) for a, c in v.items() if a not in ("newton_grad_trace",)}, "trace", [f"{x:.1e}" for x in v.get("newton_grad_trace", [])][:12])
    print(json.dumps(out["1_direction_at_reference"], indent=1)); print(json.dumps(out["1b_dpop_direction_after_small_step"], indent=1))


if __name__ == "__main__":
    main()
