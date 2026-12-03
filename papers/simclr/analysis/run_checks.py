"""수치 확인. 학습 없음. 결과는 results.json.

실행: OMP_NUM_THREADS=1 python run_checks.py   (CPU, 수 초, 메모리 100 MB 미만)
"""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import minimal_impl as M

OUT = Path(__file__).with_name("results.json")
R = {}


def f(x, nd=6):
    return round(float(x), nd)


# ------------------------------------------------------------------ 1. 손실 항등식
def sec_loss():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(512, 128, generator=g, dtype=torch.float64)  # N = 256
    out = {"N": 256, "d": 128}
    for tau in [0.05, 0.1, 0.5, 1.0]:
        a, b = M.nt_xent_loss(z, tau), M.nt_xent_as_cross_entropy(z, tau)
        out[f"tau={tau}"] = {"loss": f(a), "abs_diff_vs_cross_entropy": float(abs(a - b)),
                             "official_two_view_over_paper": f(M.nt_xent_two_view_form(z[0::2], z[1::2], tau) / a)}
    n = 8
    e = torch.eye(2 * n + 1, dtype=torch.float64)
    zc = math.sqrt(0.5) * e[2 * n] + math.sqrt(0.5) * e[: 2 * n]
    out["equal_similarity_N=8"] = {"loss": f(M.nt_xent_loss(zc, 0.1), 12), "log(2N-1)": f(math.log(2 * n - 1), 12)}
    # 손실의 범위(정규화 있을 때): 양성 s+, 음성 모두 s-로 같을 때 닫힌 식
    rng = {}
    for tau in [0.05, 0.1, 0.5, 1.0]:
        m = 2 * 4096 - 2  # N = 4096
        lo = math.log(1 + m * math.exp(-2 / tau))
        hi = math.log(1 + m * math.exp(2 / tau))
        rng[f"tau={tau}"] = {"min(s+=1,s-=-1)": f(lo, 8), "max(s+=-1,s-=1)": f(hi, 4),
                             "uniform_logits": f(math.log(m + 1), 4)}
    out["range_N=4096"] = rng
    # 정규화 없음: 노름 배율에 따른 손실 (양성 같고 나머지 직교인 구성)
    base = torch.repeat_interleave(torch.eye(16, dtype=torch.float64), 2, dim=0)  # N = 16
    out["scale_effect_N=16_tau=10"] = {
        "no_norm": {str(lam): f(M.nt_xent_loss(lam * base, 10.0, normalize=False), 8) for lam in [1, 3, 10, 30, 100]},
        "norm": {str(lam): f(M.nt_xent_loss(lam * base, 10.0, normalize=True), 8) for lam in [1, 3, 10, 30, 100]},
    }
    return out


# ------------------------------------------------------------------ 2. 표 2 기울기와 음성 가중
def sec_gradient():
    g = torch.Generator().manual_seed(1)
    d, K, m = 128, 16, 4095  # 중심 K개 군집, 음성 후보 4095개(N = 2048 기준 2N-1 = 4095에서 양성 제외하면 4094)
    centers = F.normalize(torch.randn(K, d, generator=g, dtype=torch.float64), dim=1)
    # 군집 내 코사인이 약 0.5가 되도록 노이즈를 섞는다
    def pt(c):
        return F.normalize(c + 1.0 * torch.randn(d, generator=g, dtype=torch.float64), dim=0)
    u = pt(centers[0])
    vp = F.normalize(u + 0.3 * torch.randn(d, generator=g, dtype=torch.float64), dim=0)
    negs = torch.stack([pt(centers[i % K]) for i in range(m - 1)])  # m-1 = 4094개 음성
    s_neg = negs @ u
    out = {"setup": {"d": d, "clusters": K, "negatives": int(negs.shape[0]),
                     "cos(u,v+)": f(vp @ u), "neg_cos_mean": f(s_neg.mean()), "neg_cos_std": f(s_neg.std()),
                     "neg_cos_max": f(s_neg.max())}}
    rows = {}
    for tau in [10.0, 1.0, 0.5, 0.1, 0.05, 0.01]:
        uu = u.clone().requires_grad_(True)
        cand = torch.cat([vp[None], negs], 0)
        nl = uu @ vp / tau - torch.logsumexp(cand @ uu / tau, 0)
        (gr,) = torch.autograd.grad(nl, uu)
        closed = M.table2_grad(u, vp, negs, tau)
        p = M.pos_neg_weights(u, vp, negs, tau)
        pn = p[1:]
        top = torch.topk(s_neg, 41).indices  # 상위 1%
        ent = float(-(p * p.log()).sum())
        rows[f"tau={tau}"] = {
            "max_abs_diff_autograd_vs_table2": float((gr - closed).abs().max()),
            "p_positive": f(p[0]), "neg_total_weight": f(pn.sum()),
            "effective_negatives": f(M.effective_count(pn), 2),
            "share_of_neg_weight_in_top1pct": f(pn[top].sum() / pn.sum(), 4),
            "max_neg_weight_over_median": f(pn.max() / pn.median(), 4),
            "grad_norm": f(gr.norm(), 4),
            "softmax_entropy_nats": f(ent, 3),
        }
    out["by_tau"] = rows
    out["log_K"] = f(math.log(m), 4)
    return out


# ------------------------------------------------------------------ 3. 정렬·균일성
def sec_align_uniform():
    g = torch.Generator().manual_seed(2)
    out = {}
    # (a) 식 항등: 손실 = 정렬 항 + log-sum 항
    z = torch.randn(256, 64, generator=g, dtype=torch.float64)
    zn = F.normalize(z, dim=1)
    ident = {}
    for tau in [0.1, 0.5]:
        a, b = M.nt_xent_loss(z, tau), M.nt_xent_alignment_uniformity_form(z, tau)
        d2 = torch.cdist(zn, zn).pow(2)
        pos = M.positive_index(256)
        align_term = (d2[torch.arange(256), pos] / (2 * tau)).mean()
        ident[f"tau={tau}"] = {"loss": f(a), "form": f(b), "abs_diff": float(abs(a - b)),
                               "align_term(|zi-zj|^2/(2tau))": f(align_term), "logsum_term": f(a - align_term)}
    out["identity"] = ident
    # (b) 임베딩 종류별 정렬·균일성 (t = 2, alpha = 2)
    d = 64
    N = 256
    base = F.normalize(torch.randn(N, d, generator=g, dtype=torch.float64), dim=1)

    def pair(noise):
        a = F.normalize(base + noise * torch.randn(N, d, generator=g, dtype=torch.float64), dim=1)
        b = F.normalize(base + noise * torch.randn(N, d, generator=g, dtype=torch.float64), dim=1)
        return a, b

    rows = {}
    for name, (a, b) in {
        "uniform_sphere_noise0.1": pair(0.1), "uniform_sphere_noise0.5": pair(0.5),
        "uniform_sphere_independent_views": (base, F.normalize(torch.randn(N, d, generator=g, dtype=torch.float64), dim=1)),
        "collapsed_all_equal": (F.normalize(torch.ones(N, d, dtype=torch.float64), dim=1),) * 2,
        "rank3_subspace": tuple(F.normalize(x @ torch.randn(3, d, generator=g, dtype=torch.float64), dim=1)
                                 for x in (torch.randn(N, 3, generator=g, dtype=torch.float64),) * 2),
    }.items():
        both = torch.cat([a, b])
        rows[name] = {"alignment": f(M.alignment(a, b), 4), "uniformity": f(M.uniformity(both), 4)}
    out["embeddings"] = rows
    # (c) 무작위 초기화 SimCLR 장난감: h와 z=g(h)의 정렬·균일성 (학습 없음)
    torch.manual_seed(0)
    x = torch.rand(4, 3, 32, 32)
    ge = torch.Generator().manual_seed(3)
    for head in ["nonlinear", "linear"]:
        torch.manual_seed(0)
        model = M.SimCLR(64, 32, head)
        with torch.no_grad():
            b = M.two_view_batch(x, ge)
            h, zz = model(b)
        res = {}
        for nm, e in [("h", h), ("z", zz)]:
            en = F.normalize(e.double(), dim=1)
            res[nm] = {"alignment": f(M.alignment(en[0::2], en[1::2]), 4), "uniformity": f(M.uniformity(en), 4)}
        res["nt_xent_tau0.5_on_z"] = f(M.nt_xent_loss(zz, 0.5), 4)
        res["log(2N-1)"] = f(math.log(7), 4)
        out[f"random_init_toy_{head}"] = res
    return out


# ------------------------------------------------------------------ 4. 산술
def sec_arith():
    out = {}
    out["negatives_per_positive"] = {str(n): M.negatives_per_positive(n) for n in [256, 4096, 8192]}
    out["sim_matrix_MB_fp32"] = {str(n): f(M.sim_matrix_bytes(n) / 1e6, 1) for n in [256, 4096, 8192]}
    out["lr_batch4096"] = M.scaled_lr(4096)
    rn = {}
    for w in (1, 2, 4):
        p, m = M.resnet50_stats(w)
        _, m_he = M.resnet50_stats(w, stride_on_3x3=False)
        rn[f"{w}x"] = {"params_M": f(p / 1e6, 2), "GMACs_stride3x3": f(m / 1e9, 2), "GMACs_stride1x1": f(m_he / 1e9, 2)}
    rn["1x_with_fc_params"] = M.resnet50_stats(1, with_fc=True)[0]
    out["resnet50"] = rn
    # 각주 2: 128 TPU v3 코어에서 4096 배치, 100 에폭, 약 1.5시간
    imgs = 1_281_167  # ImageNet-1k 학습 이미지 수(외부 사실)
    secs = 1.5 * 3600
    steps = 100 * imgs / 4096
    total = M.training_cost(100, imgs, 2, M.resnet50_stats(1)[1])
    out["footnote2_100ep_bs4096"] = {
        "steps": f(steps, 0), "image_views_per_s": f(100 * imgs * 2 / secs, 0),
        "image_views_per_s_per_core": f(100 * imgs * 2 / secs / 128, 1),
        "total_exaFLOPs": f(total / 1e18, 2), "sustained_PFLOPs": f(total / secs / 1e15, 3),
        "note": "fwd 2*MACs, bwd 2x fwd, 두 뷰. 투영 헤드, LARS, 입력 파이프라인 제외. TPU 최고 성능은 외부 사실이라 계산하지 않음",
    }
    # 학습 규모: 1000에폭 4x
    m4 = M.resnet50_stats(4)[1]
    t4 = M.training_cost(1000, imgs, 2, m4)
    out["resnet50_4x_1000ep"] = {"total_exaFLOPs": f(t4 / 1e18, 1), "ratio_vs_R50_100ep": f(t4 / total, 1)}
    return out


# ------------------------------------------------------------------ 5. 논문 표 재계산·표본 오차
def se(p, n):
    return math.sqrt(p * (1 - p) / n)


def sec_tables():
    out = {}
    n = 50_000  # ImageNet val
    out["se_at_50000"] = {f"p={p}": f(100 * se(p, n), 3) for p in [0.5, 0.645, 0.693, 0.765, 0.8]}
    out["ci95_halfwidth_at_p0.765"] = f(100 * 1.96 * se(0.765, n), 3)

    def z_unpaired(a, b, n=n):
        pa, pb = a / 100, b / 100
        s = math.sqrt(se(pa, n) ** 2 + se(pb, n) ** 2) * 100
        return {"diff": f(a - b, 2), "se_unpaired": f(s, 3), "z": f((a - b) / s, 2)}

    out["table1_color_strength_adjacent"] = {
        "1/8->1/4": z_unpaired(61.0, 59.6), "1/4->1/2": z_unpaired(62.6, 61.0),
        "1/2->1": z_unpaired(63.2, 62.6), "1->1(+Blur)": z_unpaired(64.5, 63.2)}
    out["tableB2_broader_aug_gain"] = {"R50 +0.7": z_unpaired(70.0, 69.3), "2x +0.2": z_unpaired(74.4, 74.2),
                                       "4x +0.3": z_unpaired(76.8, 76.5)}
    out["table5_temperature"] = {"0.1 vs 0.05": z_unpaired(64.4, 59.7), "0.1 vs 0.5": z_unpaired(64.4, 60.7),
                                 "0.5 vs 1": z_unpaired(60.7, 58.0), "no-norm tau10 vs tau100": z_unpaired(57.2, 57.0)}
    out["table6"] = {"SimCLR4x vs CPCv2-L": z_unpaired(76.5, 71.5), "SimCLR R50 vs CPCv2 R50": z_unpaired(69.3, 63.8),
                     "SimCLR R50 vs MoCo R50": z_unpaired(69.3, 60.6)}
    out["R50_vs_supervised_B8"] = z_unpaired(78.3, 76.5)  # 4x 지도 기준선 대 SimCLR 4x
    # 요약문 주장 산술
    out["abstract_relative_gains"] = {
        "top1_76.5_vs_71.5(CPCv2)": f(100 * (76.5 / 71.5 - 1), 2),
        "top5_1pct_85.8_vs_77.9(CPCv2)": f(100 * (85.8 / 77.9 - 1), 2),
        "alexnet_100x_fewer_labels": "1%/100% = 0.01",
    }
    # Table 5의 엔트로피 상한: 후보 K개면 ln K
    out["table5_entropy_cap"] = {"ln(4096)": f(math.log(4096), 3), "ln(8191)": f(math.log(8191), 3),
                                 "paper_tau1_entropy": 8.3,
                                 "implied_min_K_for_8.3": f(math.exp(8.3), 0),
                                 "deficit_if_K=8191": f(math.log(8191) - 8.3, 3),
                                 "deficit_if_K=4096": f(math.log(4096) - 8.3, 3)}
    # Table 8: 12개 데이터셋 수치 비교(검정은 예측값이 필요해 재계산 불가)
    names = ["Food", "CIFAR10", "CIFAR100", "Birdsnap", "SUN397", "Cars", "Aircraft", "VOC2007", "DTD", "Pets", "Caltech101", "Flowers"]
    lin_s = [76.9, 95.3, 80.2, 48.4, 65.9, 60.0, 61.2, 84.2, 78.9, 89.2, 93.9, 95.0]
    lin_u = [75.2, 95.7, 81.2, 56.4, 64.9, 68.8, 63.8, 83.8, 78.7, 92.3, 94.1, 94.2]
    ft_s = [89.4, 98.6, 89.0, 78.2, 68.1, 92.1, 87.0, 86.6, 77.8, 92.1, 94.1, 97.6]
    ft_u = [88.7, 98.3, 88.7, 77.8, 67.0, 91.4, 88.0, 86.5, 78.8, 93.2, 94.2, 98.0]
    ft_r = [88.3, 96.0, 81.9, 77.0, 53.7, 91.3, 84.8, 69.4, 64.1, 82.7, 72.5, 92.5]
    out["table8_numeric_wins_simclr_over_supervised"] = {
        "linear": [n for n, a, b in zip(names, lin_s, lin_u) if a > b],
        "fine_tuned": [n for n, a, b in zip(names, ft_s, ft_u) if a > b],
        "linear_count": sum(a > b for a, b in zip(lin_s, lin_u)), "fine_tuned_count": sum(a > b for a, b in zip(ft_s, ft_u)),
        "fine_tuned_simclr_ge_random_init": sum(a > c for a, c in zip(ft_s, ft_r)),
    }
    # CIFAR-10 (테스트 10,000장) 한 쌍: 98.6 대 98.3, B.9의 94.0 대 95.1
    n10 = 10_000
    out["cifar10_test_10000"] = {"finetune 98.6 vs 98.3": z_unpaired(98.6, 98.3, n10), "B.9 linear 94.0 vs 95.1": z_unpaired(94.0, 95.1, n10)}
    return out


if __name__ == "__main__":
    R["loss"] = sec_loss()
    R["gradient"] = sec_gradient()
    R["align_uniform"] = sec_align_uniform()
    R["arith"] = sec_arith()
    R["tables"] = sec_tables()
    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(R, ensure_ascii=False, indent=1))
