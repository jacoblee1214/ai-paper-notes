"""03 분석의 수치를 만드는 스크립트. 학습 없음: 닫힌 식, 전수 열거 토이, 한 스텝과 10스텝 이내의 갱신만 쓴다(표본 추출 없음).

토이: instructgpt, dpo 분석과 같은 시드 0의 참조 표(어휘 3, 길이 3, 시퀀스 27개)와 보상 R. 정답 = R > 0.3.
실행: PYTHONPATH=analysis python analysis/run_checks.py (저장소 루트에서 memguard로 감싸 실행)
"""
import json
import math
from pathlib import Path

import torch

import minimal_impl as m

HERE = Path(__file__).parent
V, T = 3, 3
out = {}

g = torch.Generator().manual_seed(0)
ref = torch.randn(V + 1, V, generator=g)
R = torch.randn(27, generator=g)
seqs, L = m.all_sequences(V, T)
corr = (R > 0.3).to(torch.get_default_dtype())
p_ref = (m.seq_probs(ref, seqs, L) * corr).sum()
Jtok = m.token_jacobian(ref, seqs, L)
gt = m.true_policy_gradient(ref, seqs, L, corr)
out["toy"] = {"n_sequences": 27, "n_correct_sequences": int(corr.sum()), "p_ref_correct": p_ref.item(), "grad_p_norm": gt.norm().item(), "n_params": ref.numel()}

# --- 1. 결과 감독 GRPO의 기대 기울기 = c(p, G) x 참 기울기 (전수 열거) ---
rows = []
for G in (2, 3, 4):
    for std in (False, True):
        for ddof in (0, 1):
            if not std and ddof == 1:
                continue
            gg, _ = m.expected_group_gradient(ref, seqs, L, G, lambda i: m.outcome_adv_tok(i, corr, 3, ddof, std), length_norm=False, Jtok=Jtok)
            c_enum = (gg @ gt / (gt @ gt)).item()
            c_closed = m.grpo_scale_factor(p_ref, G, ddof=ddof, std=std).item()
            rows.append({"G": G, "std": std, "ddof": ddof, "n_groups": 27**G, "c_enumerated": c_enum, "c_closed_form": c_closed,
                         "cosine_with_true_gradient": m.cosine(gg, gt), "max_abs_residual": (gg - c_closed * gt).abs().max().item()})
out["scale_factor_enumeration"] = rows

ps = torch.tensor([0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99])
tab = {}
for G in (4, 8, 16, 64):
    c = m.grpo_scale_factor(ps, G)
    tab[str(G)] = {"p": ps.tolist(), "c_std": c.tolist(), "c_mean_only": (G - 1) / G, "ratio_std_over_mean_only": (c / ((G - 1) / G)).tolist(), "limit_1_over_sqrt_p1mp": (1 / torch.sqrt(ps * (1 - ps))).tolist()}
out["scale_factor_vs_p"] = tab

# --- 2. 길이 정규화 (1/|o|): 고정 길이는 배율만, 길이가 다르면 방향이 돈다 ---
leaf_seqs, leaf_L = m.eos_leaves(V, T, 0)
fixed = {}
for G in (2, 3):
    a = lambda i: m.outcome_adv_tok(i, corr, 3)
    g0, _ = m.expected_group_gradient(ref, seqs, L, G, a, length_norm=False, Jtok=Jtok)
    g1, _ = m.expected_group_gradient(ref, seqs, L, G, a, length_norm=True, Jtok=Jtok)
    fixed[str(G)] = {"ratio_norm_over_plain": (g1 @ g0 / (g0 @ g0)).item(), "cosine": m.cosine(g0, g1)}
out["length_norm_fixed_length"] = fixed

drift = []
for s in range(20):
    gs = torch.Generator().manual_seed(100 + s)
    rf = torch.randn(V + 1, V, generator=gs)
    r = (torch.randn(15, generator=gs) > 0).to(torch.get_default_dtype())
    if r.sum() in (0, 15):
        continue
    Jt = m.token_jacobian(rf, leaf_seqs, leaf_L)
    gtl = m.true_policy_gradient(rf, leaf_seqs, leaf_L, r)

    def lenmean(th, sel):
        pp = m.seq_probs(th, leaf_seqs, leaf_L)
        return (pp * sel * leaf_L).sum() / (pp * sel).sum()

    def dd(sel, gv):
        th = rf.clone().requires_grad_(True)
        (gg,) = torch.autograd.grad(lenmean(th, sel), th)
        return (gg.reshape(-1) @ gv).item()

    row = {"seed": 100 + s, "p_correct": (m.seq_probs(rf, leaf_seqs, leaf_L) * r).sum().item(), "mean_len_wrong": lenmean(rf, 1 - r).item(), "mean_len_correct": lenmean(rf, r).item()}
    for ln in (False, True):
        gg, _ = m.expected_group_gradient(rf, leaf_seqs, leaf_L, 4, lambda i: m.outcome_adv_tok(i, r, 3), length_norm=ln, Jtok=Jt)
        gg = gg / gg.norm()
        key = "norm" if ln else "plain"
        row[f"cos_{key}"] = m.cosine(gg, gtl)
        row[f"dlen_wrong_{key}"] = dd(1 - r, gg)
        row[f"dlen_correct_{key}"] = dd(r, gg)
    drift.append(row)
out["length_norm_variable_length"] = {
    "n_seeds": len(drift),
    "wrong_longer_with_norm_count": sum(d["dlen_wrong_norm"] > d["dlen_wrong_plain"] for d in drift),
    "correct_shorter_with_norm_count": sum(d["dlen_correct_norm"] < d["dlen_correct_plain"] for d in drift),
    "cos_norm_min": min(d["cos_norm"] for d in drift), "cos_norm_mean": sum(d["cos_norm"] for d in drift) / len(drift),
    "rows": drift,
}

# --- 2b. 연속(보상 모델 점수) 보상: 평균만 빼면 배율만, 표준편차를 나누면 방향도 돈다 (논문의 GRPO는 보상 모델 점수를 씀, 표 10) ---
graded = []
gt_R = m.true_policy_gradient(ref, seqs, L, R)
for G in (2, 3, 4):
    for std in (False, True):
        gg, _ = m.expected_group_gradient(ref, seqs, L, G, lambda i: m.outcome_adv_tok(i, R, 3, 0, std), length_norm=False, Jtok=Jtok)
        graded.append({"G": G, "std": std, "cosine_with_grad_E_R": m.cosine(gg, gt_R), "scale_over_grad_E_R": (gg @ gt_R / (gt_R @ gt_R)).item()})
out["graded_reward_direction"] = graded

# --- 3. 기준선과 분산 (G = 2, 3, 4 전수 열거): Online RFT(I(o)) 대 평균 기준선 대 표준편차 나눔 ---
var_rows = []
for G in (2, 3, 4):
    for name, fn in (("online_rft_I(o)", lambda i: corr[i].unsqueeze(-1).expand(-1, -1, 3)),
                     ("mean_baseline", lambda i: m.outcome_adv_tok(i, corr, 3, 0, False)),
                     ("grpo_std", lambda i: m.outcome_adv_tok(i, corr, 3, 0, True))):
        mean, var = m.group_gradient_moments(ref, seqs, L, G, fn, length_norm=False, Jtok=Jtok)
        var_rows.append({"G": G, "method": name, "signal_scale_vs_true": (mean @ gt / (gt @ gt)).item(), "total_variance": var.item(), "signal_sq": (mean**2).sum().item(), "noise_over_signal": (var / (mean**2).sum()).item()})
out["baseline_variance"] = var_rows

# --- 4. k1, k2, k3 (식 4): 기댓값, 분산, 기울기 ---
def perturbed(rf, s, scale):
    return rf + scale * torch.randn(rf.shape, generator=torch.Generator().manual_seed(s))

k_rows = []
for scale in (0.1, 0.5, 1.0):
    th = perturbed(ref, 3, scale)
    kl = m.exact_seq_kl(th, ref, seqs, L).item()
    row = {"perturbation_scale": scale, "KL_pi_ref_exact": kl, "KL_ref_pi_exact": m.exact_seq_kl(th, ref, seqs, L, reverse=True).item()}
    for nm, est in (("k1", m.k1), ("k2", m.k2), ("k3", m.k3)):
        row[f"E_{nm}"] = m.expected_seq_estimator(th, ref, seqs, L, est).item()
        row[f"Var_{nm}"] = m.estimator_variance(th, ref, seqs, L, est).item()
    tp, tr = m.token_logprobs(th, seqs, L), m.token_logprobs(ref, seqs, L)
    mk = m._mask(L, 3)
    row["min_token_k1"] = (m.k1(tp, tr)[mk > 0]).min().item()
    row["min_token_k3"] = (m.k3(tp, tr)[mk > 0]).min().item()
    row["prob_mass_of_sequences_with_negative_seq_k1"] = float((m.seq_probs(th, seqs, L) * ((m.k1(tp, tr) * mk).sum(-1) < 0)).sum())
    k_rows.append(row)
out["kl_estimators"] = k_rows

grad_rows = []
for scale in (0.3, 0.6, 1.0):
    th0 = perturbed(ref, 9, scale)
    probs = m.seq_probs(th0, seqs, L)
    mk = m._mask(L, 3)

    def grad_of(est):
        th = th0.clone().requires_grad_(True)
        e = (probs * (est(m.token_logprobs(th, seqs, L), m.token_logprobs(ref, seqs, L)) * mk).sum(-1)).sum()
        return torch.autograd.grad(e, th)[0]

    def grad_fn(f):
        t2 = th0.clone().requires_grad_(True)
        return torch.autograd.grad(f(t2), t2)[0]

    g1, g2, g3 = grad_of(m.k1), grad_of(m.k2), grad_of(m.k3)
    g_rev = grad_fn(lambda t: m.prefix_fixed_token_kl(th0, t, ref, seqs, L, forward=False))
    g_fwd = grad_fn(lambda t: m.prefix_fixed_token_kl(th0, t, ref, seqs, L, forward=True))
    g_seq = grad_fn(lambda t: m.exact_seq_kl(t, ref, seqs, L))
    g_seq_rev = grad_fn(lambda t: m.exact_seq_kl(t, ref, seqs, L, reverse=True))
    grad_rows.append({
        "perturbation_scale": scale,
        "norm_E_grad_k1": g1.norm().item(), "norm_E_grad_k2": g2.norm().item(), "norm_E_grad_k3": g3.norm().item(),
        "k3_vs_prefix_fixed_reverse_KL_maxdiff": (g3 - g_rev).abs().max().item(),
        "k3_vs_prefix_fixed_forward_KL_maxdiff": (g3 - g_fwd).abs().max().item(),
        "k2_vs_prefix_fixed_forward_KL_maxdiff": (g2 - g_fwd).abs().max().item(),
        "k3_vs_sequence_forward_KL_grad_cosine": m.cosine(g3.reshape(-1), g_seq.reshape(-1)),
        "k3_vs_sequence_reverse_KL_grad_cosine": m.cosine(g3.reshape(-1), g_seq_rev.reshape(-1)),
        "k2_vs_sequence_forward_KL_grad_cosine": m.cosine(g2.reshape(-1), g_seq.reshape(-1)),
        "k3_grad_norm_over_seq_forward_KL_grad_norm": (g3.norm() / g_seq.norm()).item(),
    })
out["kl_estimator_gradients"] = grad_rows

# --- 5. 과정 감독: 이상적인 PRM(2토큰 접두사의 정확한 성공확률)을 써도 방향은 참 기울기와 다르다 ---
probs = m.seq_probs(ref, seqs, L).reshape(3, 3, 3)
cond = probs / probs.sum(-1, keepdim=True)
V2 = (cond * corr.reshape(3, 3, 3)).sum(-1).reshape(9, 1).expand(9, 3).reshape(27)


def proc_adv(kind):
    def f(idx):
        if kind == "value":
            r1, r2 = V2[idx], corr[idx]
        else:  # 증분(이득): 단계 1 = V2 - p, 단계 2 = 결과 - V2
            r1, r2 = V2[idx] - p_ref, corr[idx] - V2[idx]
        allr = torch.cat([r1, r2], -1)
        mean, std = allr.mean(-1, keepdim=True), allr.std(-1, correction=0, keepdim=True)
        n1 = torch.where(std > 0, (r1 - mean) / std.clamp_min(1e-300), torch.zeros_like(r1))
        n2 = torch.where(std > 0, (r2 - mean) / std.clamp_min(1e-300), torch.zeros_like(r2))
        A = torch.zeros(idx.shape[0], idx.shape[1], 3)
        A[:, :, 0], A[:, :, 1], A[:, :, 2] = n1 + n2, n1 + n2, n2
        return A
    return f


proc = []
for G in (2, 3):
    row = {"G": G}
    gg, _ = m.expected_group_gradient(ref, seqs, L, G, lambda i: m.outcome_adv_tok(i, corr, 3), length_norm=False, Jtok=Jtok)
    row["outcome_cosine"] = m.cosine(gg, gt)
    for kind in ("value", "increment"):
        gg, _ = m.expected_group_gradient(ref, seqs, L, G, proc_adv(kind), length_norm=False, Jtok=Jtok)
        row[f"process_{kind}_cosine"] = m.cosine(gg, gt)
    proc.append(row)
out["process_supervision"] = {"note": "단계 1 = 토큰 1-2, 단계 2 = 토큰 3. value: 단계 보상이 접두사 성공확률, increment: 접두사 성공확률의 증분", "rows": proc}

# --- 6. 통합 패러다임 한 표: 방법별 한 스텝 (자료원 x 기울기 계수) ---
# 이상적 토큰 이점 A_t = E[r | 접두사 t] - E[r | 접두사 t-1] (PPO에서 GAE(1,1)에 정확한 가치 함수를 쓴 경우)
pr3 = m.seq_probs(ref, seqs, L).reshape(3, 3, 3)
c3 = corr.reshape(3, 3, 3)
v3 = c3
v2 = (pr3 * c3).sum(-1) / pr3.sum(-1)
v1 = (pr3 * c3).sum((-1, -2)) / pr3.sum((-1, -2))
v0 = p_ref
A_ppo = torch.zeros(3, 3, 3, 3)
A_ppo[..., 0] = (v1 - v0).reshape(3, 1, 1).expand(3, 3, 3)
A_ppo[..., 1] = (v2 - v1.unsqueeze(-1)).unsqueeze(-1).expand(3, 3, 3)
A_ppo[..., 2] = v3 - v2.unsqueeze(-1)
A_ppo = A_ppo.reshape(27, 3)
p_sft = m.seq_probs(ref, seqs, L)
P_human = torch.softmax(torch.randn(27, generator=torch.Generator().manual_seed(5)), 0)
pair = p_sft[:, None] * corr[:, None] * (p_sft * (1 - corr))[None, :] / p_sft[:, None].new_tensor(1.0)
pair = (p_sft * corr).unsqueeze(1) * (p_sft * (1 - corr)).unsqueeze(0)
pair = pair / pair.sum()
beta = 0.1
GC_dpo = m.gc_dpo_sequence_level(ref, ref, seqs, L, beta)
methods = {}
methods["SFT(무작위 사람 분포 P)"] = (m.unified_expected_grad(ref, seqs, L, P_human, torch.ones(27, 3), Jtok), "GC = 1")
methods["SFT(자기 표본)"] = (m.unified_expected_grad(ref, seqs, L, p_sft, torch.ones(27, 3), Jtok), "GC = 1, 자료원 = 현재 정책")
methods["RFT = Online RFT (시작점)"] = (m.unified_expected_grad(ref, seqs, L, p_sft, corr[:, None].expand(27, 3), Jtok), "GC = I(o)")
methods["DPO (o+ 정답, o- 오답, beta 0.1)"] = (beta * m.dpo_grad_unified(ref, ref, seqs, L, pair, GC_dpo, Jtok), "GC = sigma(beta l_b - beta l_a) (시퀀스 수준)")
methods["PPO (이상적 토큰 이점)"] = (m.unified_expected_grad(ref, seqs, L, p_sft, A_ppo, Jtok), "GC = A_t")
gG4, _ = m.expected_group_gradient(ref, seqs, L, 4, lambda i: m.outcome_adv_tok(i, corr, 3), length_norm=True, Jtok=Jtok)
methods["GRPO (G = 4, 표준편차 나눔, 1/|o|)"] = (gG4, "GC = A_hat + beta(ref/pi - 1)")
uni = []
lr = 0.3
for name, (gr, gc) in methods.items():
    th1 = ref + lr * gr.reshape(ref.shape)
    uni.append({
        "method": name, "gradient_coefficient": gc, "grad_norm": gr.norm().item(),
        "cosine_with_true_grad_p": m.cosine(gr, gt) if gr.norm() > 1e-12 else None,
        "scale_over_true_grad_p": (gr @ gt / (gt @ gt)).item(),
        "delta_p_one_step_lr_0.3": ((m.seq_probs(th1, seqs, L) * corr).sum() - p_ref).item(),
        "KL_after_one_step": m.exact_seq_kl(th1, ref, seqs, L).item(),
    })
out["unified_paradigm_one_step"] = {"lr": lr, "p_ref": p_ref.item(), "rows": uni}

# RFT(고정 자료원)와 Online RFT의 10스텝 (갱신 규칙 자체의 비교이고 수렴이 아님)
GC = corr[:, None].expand(27, 3)
g_off = lambda th: m.unified_expected_grad(th, seqs, L, p_sft, GC, m.token_jacobian(th, seqs, L))
g_on = lambda th: m.unified_expected_grad(th, seqs, L, m.seq_probs(th, seqs, L), GC, m.token_jacobian(th, seqs, L))
steps = []
for k in (1, 5, 10):
    a = m.ascent_steps(ref, g_off, 2.0, k)
    b = m.ascent_steps(ref, g_on, 2.0, k)
    steps.append({"steps": k, "p_offline_RFT": (m.seq_probs(a, seqs, L) * corr).sum().item(), "p_online_RFT": (m.seq_probs(b, seqs, L) * corr).sum().item(),
                  "KL_offline": m.exact_seq_kl(a, ref, seqs, L).item(), "KL_online": m.exact_seq_kl(b, ref, seqs, L).item(), "param_distance": (a - b).norm().item()})
out["rft_vs_online_rft_steps_lr2"] = steps

# 식 (14)를 토큰 하나의 비율로 읽은 판의 오차 (DPO 분석의 토이와 같은 참조, 약간 섭동한 현재 정책)
th_d = perturbed(ref, 6, 0.6)
Jd = m.token_jacobian(th_d, seqs, L)
t = th_d.clone().requires_grad_(True)
g_true = torch.autograd.grad(m.objective_dpo(t, ref, seqs, L, pair, 1.0), t)[0].reshape(-1)
dpo_rows = []
GCs = m.gc_dpo_sequence_level(th_d, ref, seqs, L, 1.0)
dpo_rows.append({"reading": "길이 정규화한 시퀀스 수준", "max_abs_error_vs_autograd": (g_true - m.dpo_grad_unified(th_d, ref, seqs, L, pair, GCs, Jd)).abs().max().item()})
for tt in range(3):
    GCt = m.gc_dpo_tokenwise_as_printed(th_d, ref, seqs, L, 1.0, tt)
    e = (g_true - m.dpo_grad_unified(th_d, ref, seqs, L, pair, GCt, Jd))
    dpo_rows.append({"reading": f"위치 t={tt + 1}의 토큰 하나", "max_abs_error_vs_autograd": e.abs().max().item(), "relative_error": (e.norm() / g_true.norm()).item()})
out["dpo_eq14_readings_beta1"] = dpo_rows
# beta 계수: 식 (13)은 beta를 적지 않았다
t = th_d.clone().requires_grad_(True)
g_b = torch.autograd.grad(m.objective_dpo(t, ref, seqs, L, pair, 0.3), t)[0].reshape(-1)
GCb = m.gc_dpo_sequence_level(th_d, ref, seqs, L, 0.3)
gu = m.dpo_grad_unified(th_d, ref, seqs, L, pair, GCb, Jd)
out["dpo_eq13_missing_beta"] = {"beta": 0.3, "ratio_autograd_over_eq13_form_norm": (g_b.norm() / gu.norm()).item(), "max_abs_diff_after_dividing_by_beta": (g_b / 0.3 - gu).abs().max().item()}

# --- 7. Maj@K와 Pass@K의 정확한 토이 (답 클래스 4개, 질문 16개) ---
gz = torch.Generator().manual_seed(3)
z0 = 1.2 * torch.randn(16, 4, generator=gz)
z0[:, 0] += 1.2  # 정답 클래스가 평균적으로 유리(Pass@1 약 0.46, MATH의 Instruct 수준)
Ks = [1, 4, 8, 16, 32, 64]


def summarize(z):
    pi = torch.softmax(z, -1)
    return {"pass1_mean": pi[:, 0].mean().item(),
            "Pass@K": [m.pass_at_k(pi[:, 0], K).mean().item() for K in Ks],
            "Maj@K": [m.maj_at_k(pi, K).mean().item() for K in Ks]}


base = summarize(z0)
toy = {"K": Ks, "n_prompts": 16, "base": base, "p_per_prompt_base": torch.softmax(z0, -1)[:, 0].tolist()}
# 학습률 0.045는 10스텝 뒤 Pass@1 증분이 그림 7의 +6.3-6.7점과 비슷해지도록 고른 하나의 값(나머지 수치는 이 값에서 나온 결과)
for G, lr_ in ((64, 0.045),):
    z = z0.clone()
    tr = []
    for s in range(10):
        z = m.class_grpo_step(z, G, lr_)
        if s in (0, 4, 9):
            sm = summarize(z)
            sm["steps"] = s + 1
            tr.append(sm)
    toy[f"G{G}_lr{lr_}"] = {"trajectory": tr}
    fin = tr[-1]
    toy[f"G{G}_lr{lr_}"]["delta_after_10"] = {"Pass@K": [a - b for a, b in zip(fin["Pass@K"], base["Pass@K"])], "Maj@K": [a - b for a, b in zip(fin["Maj@K"], base["Maj@K"])]}
    pn = torch.softmax(z, -1)[:, 0]
    toy[f"G{G}_lr{lr_}"]["p_per_prompt_after"] = pn.tolist()
    toy[f"G{G}_lr{lr_}"]["all_prompts_p_increase"] = bool((pn > torch.softmax(z0, -1)[:, 0]).all())
# 질문별 기울기 크기 배율: 정답률이 낮은 질문은 한 스텝에서 거의 움직이지 않는다
pz = torch.softmax(z0, -1)[:, 0]
cz = m.grpo_scale_factor(pz, 64)
toy["logit_step_size_per_prompt_G64"] = {"p": pz.tolist(), "c": cz.tolist(), "c_times_p": (cz * pz).tolist()}
out["class_level_maj_pass_toy"] = toy

json.dump(out, open(HERE / "run_checks_results.json", "w"), indent=1)
print(json.dumps({k: (v if k in ("toy",) else "...") for k, v in out.items()}, indent=1))
