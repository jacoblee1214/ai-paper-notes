"""03 분석의 수치를 만드는 스크립트. 학습 없음: 표 산술, 닫힌 식, 전수 열거 토이의 한 스텝과 10스텝."""
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

import minimal_impl as m

out = {}

# --- 1. 쌍 비교 손실 ---
rows = []
for K in (2, 4, 9):
    c = m.rm_forward_counts(K)
    rows.append({"K": K, **c, "zero_reward_loss": m.rm_loss_one_prompt(torch.zeros(K), list(range(K))).item()})
out["rm_counts"] = rows
out["rm_prompt_weight_ratio_K9_vs_K4_flat"] = math.comb(9, 2) / math.comb(4, 2)

# --- 2. BT 일치율과 천장 ---
bt = {}
for name, a in [("train_labelers_agree_0.726", 0.726), ("heldout_labelers_agree_0.773", 0.773), ("researcher_agree_0.73", 0.73)]:
    s = m.solve_bt_scale(a)
    ag, ceil = m.bt_agreement_and_ceiling(s)
    bt[name] = {"scale_s": s, "agreement": ag, "ceiling_accuracy": ceil}
out["bt_ceiling"] = bt
out["rm_reported_accuracy"] = {"train_group_0.724": 0.724, "heldout_group_0.696": 0.696}

# --- 3. 표본 수와 신뢰구간 ---
cases = {"175B_vs_GPT3_0.85_pm3": (0.85, 0.03), "175B_vs_prompted_0.71_pm4": (0.71, 0.04),
         "vs_FLAN_0.78_pm4": (0.78, 0.04), "vs_T0_0.79_pm4": (0.79, 0.04),
         "vs_SFT_0.734_pm2": (0.734, 0.02), "agree_train_0.726_pm1.5": (0.726, 0.015),
         "agree_heldout_0.773_pm1.3": (0.773, 0.013), "rm_in_group_0.724_pm0.4": (0.724, 0.004),
         "rm_heldout_0.696_pm0.9": (0.696, 0.009)}
out["implied_n"] = {k: m.implied_n(p, h) for k, (p, h) in cases.items()}
out["halfwidth_if_n_3196_p0.85"] = m.binom_halfwidth(0.85, 3196)
out["design_effect_vs_3196"] = (0.03 / m.binom_halfwidth(0.85, 3196)) ** 2

# --- 4. 그림 1에서 읽은 승률(대 175B SFT)과 BT 전이성 ---
fig1 = {"PPO-ptx": [0.525, 0.555, 0.66], "PPO": [0.525, 0.575, 0.627], "SFT": [0.348, 0.403, 0.50],
        "GPT-prompted": [0.227, 0.265, 0.41], "GPT": [0.14, 0.192, 0.24]}
out["fig1_read_values_1.3B_6B_175B"] = fig1
out["bt_implied"] = {
    "1.3B_PPO-ptx_vs_175B_GPT": m.bt_implied_winrate(fig1["PPO-ptx"][0], fig1["GPT"][2]),
    "1.3B_PPO-ptx_vs_175B_SFT(direct_in_fig)": fig1["PPO-ptx"][0],
    "175B_PPO-ptx_vs_175B_GPT(reported 0.85)": m.bt_implied_winrate(fig1["PPO-ptx"][2], fig1["GPT"][2]),
    "175B_PPO-ptx_vs_175B_prompted(reported 0.71)": m.bt_implied_winrate(fig1["PPO-ptx"][2], fig1["GPT-prompted"][2]),
    "175B_PPO-ptx_vs_FLAN(reported 0.78, FLAN vs SFT 0.298)": m.bt_implied_winrate(fig1["PPO-ptx"][2], 0.298),
    "175B_PPO-ptx_vs_T0(reported 0.79, T0 vs SFT 0.268)": m.bt_implied_winrate(fig1["PPO-ptx"][2], 0.268),
}

# --- 5. 계산량 ---
gpt3 = m.pfs_days(m.train_flops(175e9, 300e9))
sft_tokens_epoch = 12845 * (437 + 38) + 1533 * (153 + 88)      # 표 11의 평균 길이
sft_6nd = m.pfs_days(m.train_flops(175e9, sft_tokens_epoch * 16))
ptx_full_ctx = m.pfs_days(m.train_flops(175e9, 8 * 256_000 * 2048))
ptx_mean_len = m.pfs_days(m.train_flops(175e9, 8 * 256_000 * 199))  # RM 프롬프트 평균 길이(표 9)를 대용
out["compute_pfs_days"] = {"gpt3_6ND": gpt3, "paper_gpt3": 3640, "paper_sft175": 4.9, "paper_ppo_ptx175": 60,
                           "sft175_6ND_16epochs": sft_6nd, "sft_tokens_per_epoch": sft_tokens_epoch,
                           "ptx_gradient_only_full_2048_ctx": ptx_full_ctx, "ptx_gradient_only_199_tokens": ptx_mean_len,
                           "ratio_ppo_ptx_to_gpt3": 60 / 3640, "ratio_sft_to_gpt3": 4.9 / 3640,
                           "ptx_tokens_full_ctx": 8 * 256_000 * 2048}

# --- 6. 토이: V=3, T=3 전수 열거 ---
V, T = 3, 3
g = torch.Generator().manual_seed(0)
ref = torch.randn(V + 1, V, generator=g)
seqs = m.all_sequences(V, T)
R = torch.randn(seqs.shape[0], generator=g)
ref_lp = m.seq_logprobs(ref, seqs)
toy = {"n_sequences": int(seqs.shape[0]), "ref_entropy": float(-(ref_lp.exp() * ref_lp).sum())}

th = (ref + 0.6 * torch.randn(V + 1, V, generator=torch.Generator().manual_seed(7))).requires_grad_(True)
(ga,) = torch.autograd.grad(m.exact_objective(th, ref, seqs, R, 0.3), th)
toy["grad_maxdiff_rtg_vs_autograd"] = float((m.pg_grad_reward_to_go(th.detach(), ref, seqs, R, 0.3) - ga).abs().max())
toy["grad_maxdiff_fullreturn_vs_autograd"] = float((m.pg_grad_full_return(th.detach(), ref, seqs, R, 0.3) - ga).abs().max())

# 최적해
for beta in (0.02, 0.5, 5.0):
    star = m.optimal_policy_logits(ref_lp, R, beta)
    J = float((star.exp() * (R - beta * (star - ref_lp))).sum())
    toy[f"optimal_beta{beta}"] = {"J": J, "betalogZ": float(beta * torch.logsumexp(ref_lp + R / beta, 0)),
                                  "KL_to_ref": float(m.seq_kl(star, ref_lp)), "E_R": float((star.exp() * R).sum()),
                                  "mass_on_argmaxR": float(star.exp()[R.argmax()])}
toy["ref_E_R"] = float((ref_lp.exp() * R).sum())
toy["ref_mass_on_argmaxR"] = float(ref_lp.exp()[R.argmax()])

# 한 스텝, 스텝 폭별 KL
steps = {}
for lr in (0.005, 0.01, 0.02, 0.04):
    t1 = m.gradient_steps(ref, lambda t: m.exact_objective(t, ref, seqs, R, 0.02), lr, 1)
    lp = m.seq_logprobs(t1, seqs)
    steps[str(lr)] = {"KL": float(m.seq_kl(lp, ref_lp)), "dE_R": float((lp.exp() * R).sum() - (ref_lp.exp() * R).sum())}
toy["one_step_vs_lr"] = steps
toy["one_step_KL_ratio_2x_lr"] = steps["0.02"]["KL"] / steps["0.01"]["KL"]

# 10 스텝, beta별
ten = {}
for beta in (0.0, 0.02, 0.5, 5.0):
    t10 = m.gradient_steps(ref, lambda t: m.exact_objective(t, ref, seqs, R, beta), 0.5, 10)
    lp = m.seq_logprobs(t10, seqs)
    ten[str(beta)] = {"KL": float(m.seq_kl(lp, ref_lp)), "E_R": float((lp.exp() * R).sum()),
                      "J": float(m.exact_objective(t10, ref, seqs, R, beta))}
toy["ten_steps_lr0.5"] = ten

# ptx: 사전학습 분포 D_pt를 ref와 다른 분포로 두고 한 스텝, gamma별
w_pt = F.softmax(torch.randn(seqs.shape[0], generator=torch.Generator().manual_seed(11)) * 1.5, 0)
pt_ll = lambda t: float((w_pt * m.seq_logprobs(t, seqs)).sum())
ptx = {}
for gamma in (0.0, 1.0, 10.0, 27.8):
    obj = lambda t, gamma=gamma: m.ppo_ptx_objective(t, ref, ref, seqs, R, 0.02, gamma, seqs, w_pt)
    t1 = m.gradient_steps(ref, obj, 0.002, 1)
    lp = m.seq_logprobs(t1, seqs)
    ptx[str(gamma)] = {"d_ptx_loglik": pt_ll(t1) - pt_ll(ref), "dE_R": float((lp.exp() * R).sum() - (ref_lp.exp() * R).sum()),
                       "KL_to_ref": float(m.seq_kl(lp, ref_lp))}
toy["ptx_one_step_lr0.002"] = ptx
grad_norms = {}
th = ref.clone().requires_grad_(True)
(gJ,) = torch.autograd.grad(m.exact_objective(th, ref, seqs, R, 0.02), th)
(gP,) = torch.autograd.grad((w_pt * m.seq_logprobs(th, seqs)).sum(), th)
grad_norms = {"|grad J|": float(gJ.norm()), "|grad ptx loglik|": float(gP.norm()), "cos": float((gJ * gP).sum() / (gJ.norm() * gP.norm()))}
toy["grad_norms_at_ref"] = grad_norms
out["toy"] = toy

Path(__file__).parent.joinpath("run_checks_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
