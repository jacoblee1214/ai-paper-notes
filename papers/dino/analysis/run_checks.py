"""03_analysis.md에 쓰는 수치를 계산해 results.json으로 저장한다. 학습 없음, 고정 텐서와 닫힌 식, 순수 산술.

실행: python3 run_checks.py  (dino/analysis에서, 수 초)
"""
import json
import math
from pathlib import Path

import torch

from minimal_impl import (DTYPE, cosine_schedule, ema_weights, entropy, head_param_count,
                          multicrop_cost, n_loss_terms, teacher_probs, update_center, vit_macs, crop_tokens)

OUT = Path(__file__).with_name("results.json")
res = {}

# ------------------------------------------------------------------ A. 샤프닝과 센터링의 2x2 (고정 로짓, 한 스텝)
K, B = 64, 32
g0 = torch.Generator().manual_seed(0)
noise = torch.randn(B, K, generator=g0, dtype=DTYPE)
mu = (torch.rand(K, generator=g0, dtype=DTYPE) - 0.5) * 0.2
mu[0] = 0.9  # 입력과 무관한 공통 성분: 0번 차원이 지배(코사인 로짓이라 [-1, 1] 안)


def stats(g, center, tau):
    p = teacher_probs(g, center, tau)
    h = entropy(p).mean().item()
    pm = p.mean(0)
    jsd = (entropy(pm) - entropy(p).mean()).item()  # 샘플별 목표가 서로 얼마나 다른가
    return {"h": h, "jsd": jsd, "max_mean_mass": pm.max().item()}


table = {}
for sigma in (0.0, 0.01, 0.05, 0.2):
    g = mu + sigma * noise
    cmean = g.mean(0, keepdim=True)
    zero = torch.zeros(1, K, dtype=DTYPE)
    table[str(sigma)] = {
        "neither(c=0,tau=1)": stats(g, zero, 1.0),
        "center_only(c=mean,tau=1)": stats(g, cmean, 1.0),
        "sharpen_only(c=0,tau=0.04)": stats(g, zero, 0.04),
        "both(c=mean,tau=0.04)": stats(g, cmean, 0.04),
    }
res["A_2x2"] = {"K": K, "B": B, "logK": math.log(K), "mu0": 0.9, "table": table}

# 2차 근사 h ~ log K - Var_k(r)/(2 tau^2) 와 정확한 값
approx = []
for sigma in (0.01, 0.02, 0.05):
    g = mu + sigma * noise
    r = g - g.mean(0, keepdim=True)
    for tau in (0.1, 0.04):
        exact = entropy(teacher_probs(g, g.mean(0, keepdim=True), tau)).mean().item()
        var = r.var(dim=1, unbiased=False).mean().item()
        approx.append({"sigma": sigma, "tau": tau, "s_over_tau": math.sqrt(var) / tau, "exact_h": exact,
                       "approx_h": math.log(K) - var / (2 * tau ** 2)})
res["A_second_order"] = approx

# 엔트로피 대 온도(고정 로짓 하나), 단조성과 극한
g = mu + 0.05 * noise[0]
res["A_entropy_vs_tau"] = {str(t): entropy(torch.softmax(g / t, -1)).item()
                           for t in (10.0, 1.0, 0.5, 0.1, 0.07, 0.04, 0.02, 0.005)}

# ------------------------------------------------------------------ B. 센터 EMA의 지연
lag = {}
g = mu + 0.05 * noise
gbar = g.mean(0, keepdim=True)
iters_per_epoch = 1281167 // 1024  # ImageNet 학습 1,281,167장, 배치 1024
for m in (0.0, 0.9, 0.99, 0.999):
    c = torch.zeros(1, K, dtype=DTYPE)
    row = {}
    for step in range(1, 3001):
        c = update_center(c, g, m)
        if step in (1, 10, 100, 1000, 3000):
            p = teacher_probs(g, c, 0.04)
            row[str(step)] = {"h": entropy(p).mean().item(),
                              "center_residual": (c - gbar).abs().max().item()}
    steps95 = math.log(0.05) / math.log(m) if 0 < m < 1 else 1.0
    lag[str(m)] = {"entropy_after_steps": row, "steps_to_95pct": steps95,
                   "epochs_to_95pct": steps95 / iters_per_epoch}
res["B_center_lag"] = {"iters_per_epoch": iters_per_epoch, "by_m": lag}

# ------------------------------------------------------------------ C. 교사 EMA 가중치 (순수 산술)
ema = {}
for epochs in (100, 300):
    T = epochs * iters_per_epoch
    lam = cosine_schedule(0.996, 1.0, T)
    w0, w = ema_weights(lam)
    log_w0 = torch.log(lam).sum().item()
    var_factor = (w ** 2).sum().item() + w0.item() ** 2  # 학생 가중치가 독립이고 분산이 같다고 한 교사 분산 / 학생 분산
    cum = torch.cumsum(torch.flip(w, [0]), 0)
    ema[str(epochs)] = {
        "iters": T, "lam_start": lam[0].item(), "lam_mid": lam[T // 2].item(), "lam_end": lam[-1].item(),
        "log10_weight_on_initial": log_w0 / math.log(10),
        "weight_on_first_epoch": w[:iters_per_epoch].sum().item(),
        "weight_on_last_epoch": w[-iters_per_epoch:].sum().item(),
        "weight_on_last_10pct_of_iters": w[-T // 10:].sum().item(),
        "weight_sum_check": (w.sum() + w0).item(),
        "window_start": 1 / (1 - lam[0].item()), "window_mid": 1 / (1 - lam[T // 2].item()),
        "iid_variance_factor": var_factor,
        "iid_variance_factor_const_0.996": (1 - 0.996) / (1 + 0.996),
    }
res["C_teacher_ema"] = ema

# ------------------------------------------------------------------ D. 무작위 초기화 머리의 로짓 퍼짐
Kbig, d = 16384, 256
gen = torch.Generator().manual_seed(1)
zs = torch.nn.functional.normalize(torch.randn(4, d, generator=gen, dtype=DTYPE), dim=-1)
ws = torch.nn.functional.normalize(torch.randn(Kbig, d, generator=gen, dtype=DTYPE), dim=-1)
cos = zs @ ws.t()
std = cos.std(dim=1, unbiased=False).mean().item()
rand_head = {"K": Kbig, "d": d, "cos_std": std, "one_over_sqrt_d": 1 / math.sqrt(d), "logK": math.log(Kbig), "by_tau": {}}
for tau in (0.04, 0.07, 0.1):
    h = entropy(torch.softmax(cos / tau, -1)).mean().item()
    s = std / tau
    rand_head["by_tau"][str(tau)] = {"h_exact": h, "h_gaussian_formula": math.log(Kbig) - s ** 2 / 2, "s": s}
res["D_random_head"] = rand_head

# ------------------------------------------------------------------ E. 멀티 크롭 계산량과 표 8
base = multicrop_cost(0)
mc = {}
for nl in (0, 2, 6, 10):
    s, t, tot = multicrop_cost(nl)
    mc[str(nl)] = {"n_terms": n_loss_terms(nl), "student_tokens": 2 * crop_tokens(224) + nl * crop_tokens(96),
                   "student_macs_G": s / 1e9, "total_cost_ratio": tot / base[2],
                   "pixel_ratio": (2 * 224 ** 2 + nl * 96 ** 2) / (2 * 224 ** 2)}
t100 = {"0": 15.3, "2": 17.0, "6": 20.3, "10": 24.2}
t300 = {"0": 45.9, "2": 51.0, "6": 60.9, "10": 72.6}
mem = {"0": 9.3, "2": 10.5, "6": 12.9, "10": 15.4}
for k in mc:
    mc[k]["table8_mem_ratio"] = mem[k] / mem["0"]
    mc[k]["table8_time_ratio_100ep"] = t100[k] / t100["0"]
    mc[k]["table8_300_over_100"] = t300[k] / t100[k]
res["E_multicrop_cost"] = {"vit_s16_macs_G_224": vit_macs(197) / 1e9, "by_local_crops": mc}

# ------------------------------------------------------------------ F. 투영 머리 매개변수
res["F_head_params"] = {
    "vit_s_head_no_g": head_param_count(384, 65536), "vit_s_head_with_g": head_param_count(384, 65536, weight_g=True),
    "vit_b_head_no_g": head_param_count(768, 65536),
    "last_layer_only": 256 * 65536, "vit_s_backbone_M_paper": 21,
}

# ------------------------------------------------------------------ G. 논문 표 재계산
t2 = {"vit_s_baselines_lin": {"BYOL": 71.4, "MoCov2": 72.7, "SwAV": 73.5},
      "vit_s_baselines_knn": {"BYOL": 66.6, "MoCov2": 64.4, "SwAV": 66.3}, "dino_vit_s": (77.0, 74.5)}
t13 = {"lin": {"MoCov2": 71.6, "BYOL": 71.4, "SwAV": 71.8, "DINO": 76.1},
       "knn": {"MoCov2": 62.0, "BYOL": 66.6, "SwAV": 64.7, "DINO": 72.8}}
tab = {}
tab["table2_gain_lin"] = 77.0 - max(t2["vit_s_baselines_lin"].values())
tab["table2_gain_knn"] = 74.5 - max(t2["vit_s_baselines_knn"].values())
tab["table13_gain_lin_300ep"] = 76.1 - max(v for k, v in t13["lin"].items() if k != "DINO")
tab["table13_gain_knn_300ep"] = 72.8 - max(v for k, v in t13["knn"].items() if k != "DINO")
tab["vit_b8_vs_simclrv2_params_ratio"] = 794 / 85
tab["vit_b8_vs_simclrv2_speed_ratio"] = 63 / 46
tab["vit_b8_vs_simclrv2_lin_diff"] = 80.1 - 79.8
tab["imagenet_val_se_at_0.80_pct"] = 100 * math.sqrt(0.8 * 0.2 / 50000)
tab["imagenet_val_se_at_0.77_pct"] = 100 * math.sqrt(0.77 * 0.23 / 50000)
tab["table7_multicrop_gain_knn_lin"] = (72.8 - 67.9, 76.1 - 72.5)
tab["table7_mse_vs_ce_lin"] = 62.4 - 76.1
tab["table7_predictor_lin"] = 75.6 - 76.1
tab["table7_sk_lin"] = 76.0 - 76.1
tab["table3_dino_minus_sup_vits16"] = {"ROx_M": 41.8 - 33.5, "ROx_H": 13.7 - 8.9, "RPar_M": 63.1 - 63.0, "RPar_H": 34.4 - 37.2}
tab["table4_dino_minus_sup_vitb16"] = 81.7 - 76.4
sup = {"Cifar10": 99.0, "Cifar100": 89.5, "INat18": 70.7, "INat19": 76.6, "Flwrs": 98.2, "Cars": 92.1, "INet": 79.9}
dno = {"Cifar10": 99.0, "Cifar100": 90.5, "INat18": 72.0, "INat19": 78.2, "Flwrs": 98.5, "Cars": 93.0, "INet": 81.5}
supb = {"Cifar10": 99.0, "Cifar100": 90.8, "INat18": 73.2, "INat19": 77.7, "Flwrs": 98.4, "Cars": 92.1, "INet": 81.8}
dnob = {"Cifar10": 99.1, "Cifar100": 91.7, "INat18": 72.6, "INat19": 78.6, "Flwrs": 98.8, "Cars": 93.0, "INet": 82.8}
d6 = {"S": {k: round(dno[k] - sup[k], 1) for k in sup}, "B": {k: round(dnob[k] - supb[k], 1) for k in sup}}
alld = list(d6["S"].values()) + list(d6["B"].values())
tab["table6_deltas"] = d6
tab["table6_counts"] = {"positive": sum(x > 0 for x in alld), "zero": sum(x == 0 for x in alld), "negative": sum(x < 0 for x in alld)}
tab["table5_davis_b8_minus_b16"] = 71.4 - 62.3
tab["jaccard_gaps"] = {"dino_minus_sup": 45.9 - 27.3, "dino_minus_random": 45.9 - 22.0, "byol_minus_dino": 47.8 - 45.9}
tab["table9_bs128_vs_1024"] = 59.9 - 57.9
res["G_tables"] = tab

OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print("saved", OUT)
