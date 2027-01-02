"""03 분석의 수치를 만드는 스크립트. 학습 없음: 닫힌 식, 전수 열거 토이, 한 스텝과 10스텝 이내의 갱신만 쓴다."""
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

import minimal_impl as m

V, T = 3, 3
out = {}

g = torch.Generator().manual_seed(0)
ref_theta = torch.randn(V + 1, V, generator=g)
seqs = m.all_sequences(V, T)
R = torch.randn(27, generator=g)
ref = m.seq_logprobs(ref_theta, seqs)

# --- 1. 최적해, 암묵 보상(식 4, 5), InstructGPT 분석 03 3절 표와 같은 토이 ---
rows = []
for beta in (0.02, 0.5, 5.0):
    opt = m.optimal_logp(ref, R, beta)
    rh = m.implicit_reward(opt, ref, beta)
    diff = R - rh
    rows.append({
        "beta": beta,
        "J_star=beta_log_Z": beta * m.log_partition(ref, R, beta).item(),
        "KL(pi*||ref)": m.kl(opt, ref).item(),
        "E_pi*[R]": (opt.exp() * R).sum().item(),
        "mass_on_argmax_R": opt.exp()[R.argmax()].item(),
        "ref_mass_on_argmax_R": ref.exp()[R.argmax()].item(),
        "implicit_reward_minus_R_spread(max-min)": (diff.max() - diff.min()).item(),
        "R_minus_implicit=beta_log_Z": diff[0].item(),
    })
out["optimum_table"] = rows

# --- 2. 두 프롬프트: Z(x)가 프롬프트마다 다르고 식 (6)에서 약분 ---
refs, Rs = [], []
for s in (1, 2):
    gg = torch.Generator().manual_seed(s)
    refs.append(m.seq_logprobs(torch.randn(V + 1, V, generator=gg), seqs))
    Rs.append(2.0 * torch.randn(27, generator=gg))
refs, Rs = torch.stack(refs), torch.stack(Rs)
beta = 0.3
opt2 = m.optimal_logp(refs, Rs, beta)
out["two_prompts"] = {
    "beta": beta,
    "log_Z": m.log_partition(refs, Rs, beta).tolist(),
    "eq6_vs_BT_max_abs_diff": (m.pref_prob_from_policy(opt2, refs, beta) - m.bt_prob(Rs)).abs().max().item(),
    "shift_invariance_max_abs_diff_policy": (m.optimal_logp(refs, Rs + torch.tensor([[3.7], [-12.0]]), beta) - opt2).abs().max().item(),
    "eq9_sum_pi_ref_exp(r'/beta)": (refs + m.project_reward(Rs, refs, beta) / beta).exp().sum(-1).tolist(),
}

# --- 3. 기울기: 손 유도 대 autograd (쌍 (w, l) = (4, 17)) ---
beta = 0.5
theta = ref_theta + 0.5 * torch.randn(ref_theta.shape, generator=torch.Generator().manual_seed(5))
th = theta.clone().requires_grad_(True)
lp = m.seq_logprobs(th, seqs)
loss = -F.logsigmoid(m.dpo_margin(lp[4], lp[17], ref[4], ref[17], beta))
(auto,) = torch.autograd.grad(loss, th)
hand = m.dpo_grad_closed_form(theta, ref_theta, seqs, 4, 17, beta)
out["grad_markov_max_abs_diff"] = (auto - hand).abs().max().item()
mu = m.pair_weights(ref.exp())
zz = (ref + torch.randn(27, generator=torch.Generator().manual_seed(12))).requires_grad_(True)
(auto_p,) = torch.autograd.grad(m.population_dpo_loss(zz[None], ref[None], R[None], beta, mu), zz)
out["grad_population_max_abs_diff"] = (auto_p - m.population_dpo_grad_logits(zz.detach()[None], ref[None], R[None], beta, mu)[0]).abs().max().item()

# --- 4. 한 스텝이 선호 응답의 로그 확률을 올리는가 ---
disp = []
for seed in range(6):
    gs = torch.Generator().manual_seed(seed)
    th_ref = torch.randn(V + 1, V, generator=gs)
    neg = sum(1 for w in range(27) for l in range(27) if w != l and m.first_order_logp_change(th_ref, seqs, w, l).item() < 0)
    disp.append({"seed": seed, "pairs": 27 * 26, "chosen_logprob_first_order_decrease": neg, "fraction": neg / (27 * 26)})
out["markov_likelihood_displacement_first_order"] = disp
# 실제 스텝으로 확인한 한 쌍(시드 0)
neg_pairs = [(w, l) for w in range(27) for l in range(27) if w != l and m.first_order_logp_change(ref_theta, seqs, w, l).item() < 0]
w, l = neg_pairs[0]


def Lm(t):
    lp_ = m.seq_logprobs(t, seqs)
    return -F.logsigmoid(m.dpo_margin(lp_[w], lp_[l], ref[w], ref[l], 0.1))


th1 = m.gradient_steps(ref_theta, Lm, 1e-3, 1)
lp1 = m.seq_logprobs(th1, seqs)
out["markov_displacement_example_seed0"] = {
    "pair(w,l)": [w, l],
    "seq_w": seqs[w].tolist(), "seq_l": seqs[l].tolist(),
    "delta_log_pi_w": (lp1[w] - ref[w]).item(), "delta_log_pi_l": (lp1[l] - ref[l]).item(),
    "loss_before": Lm(ref_theta).item(), "loss_after": Lm(th1).item(),
}
# 시퀀스 수준 표에서는 한 번도 없음
cnt = 0
for w_ in range(27):
    for l_ in range(27):
        if w_ == l_:
            continue

        def Ll(t):
            lp_ = F.log_softmax(t, -1)
            return -F.logsigmoid(m.dpo_margin(lp_[w_], lp_[l_], ref[w_], ref[l_], 0.1))

        d = F.log_softmax(m.gradient_steps(ref, Ll, 0.5, 1), -1) - ref
        cnt += int(d[w_] <= 0)
out["logits_table_chosen_decrease_count_of_702"] = cnt

# --- 5. DPO 모집단 기울기와 RLHF 기울기의 방향(참조에서, 쌍은 참조에서 뽑음) ---
beta = 0.5
mu = m.pair_weights(ref.exp())
cos = {}
for s in (1e-3, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0):
    Rs_ = s * R
    gd = -m.population_dpo_grad_logits(ref[None], ref[None], Rs_[None], beta, mu)[0]
    gr = m.rlhf_grad_logits(ref, ref, Rs_, beta)
    cos[str(s)] = F.cosine_similarity(gd, gr, dim=0).item()
out["cosine_dpo_vs_rlhf_logits_at_ref_by_reward_scale"] = cos

# 쌍 분포가 참조가 아닐 때(균등 쌍, 오프라인 데이터가 참조와 다른 정책에서 왔다고 가정): 방향 코사인
mu_u = m.pair_weights(torch.ones(27) / 27)
cos_u = {}
for s_ in (1e-3, 1.0, 10.0):
    Rs_ = s_ * R
    gd = -m.population_dpo_grad_logits(ref[None], ref[None], Rs_[None], 0.5, mu_u)[0]
    gr = m.rlhf_grad_logits(ref, ref, Rs_, 0.5)
    cos_u[str(s_)] = F.cosine_similarity(gd, gr, dim=0).item()
out["cosine_dpo_vs_rlhf_logits_uniform_pairs"] = cos_u

# 마르코프 표 파라미터 공간에서의 코사인(참조에서), 그리고 한 스텝 뒤의 J 변화
Rb = R
Zb = lambda t: m.seq_logprobs(t, seqs)
th0 = ref_theta.clone().requires_grad_(True)
Ld = m.population_dpo_loss(Zb(th0)[None], ref[None], Rb[None], beta, mu)
(gd_t,) = torch.autograd.grad(Ld, th0)
th0 = ref_theta.clone().requires_grad_(True)
J0 = m.rlhf_objective(Zb(th0), ref, Rb, beta)
(gr_t,) = torch.autograd.grad(J0, th0)
out["cosine_dpo_vs_rlhf_markov_theta_at_ref"] = F.cosine_similarity((-gd_t).flatten(), gr_t.flatten(), dim=0).item()
step = 0.5
Jd = m.rlhf_objective(Zb(ref_theta - step * gd_t / gd_t.norm()), ref, Rb, beta).item()
Jr = m.rlhf_objective(Zb(ref_theta + step * gr_t / gr_t.norm()), ref, Rb, beta).item()
out["markov_one_normalized_step_J"] = {"J_ref": J0.item(), "J_after_dpo_direction": Jd, "J_after_rlhf_direction": Jr, "step_norm": step}

# --- 6. 시퀀스 수준 표에서 10스텝: KL(pi*||pi_theta) ---
beta = 0.5
opt = m.optimal_logp(ref, R, beta)
Lp = lambda t: m.population_dpo_loss(t[None], ref[None], R[None], beta, mu)
z, traj = ref.clone(), []
for i in range(11):
    lpz = F.log_softmax(z, -1)
    traj.append({"step": i, "KL(pi*||pi)": m.kl(opt, lpz).item(), "J": m.rlhf_objective(z, ref, R, beta).item(),
                 "dpo_pop_loss": Lp(z).item()})
    if i < 10:
        z = m.gradient_steps(z, Lp, lr=5.0, steps=1)
out["dpo_logits_10_steps(beta=0.5,lr=5)"] = traj
out["dpo_pop_loss_floor"] = m.population_entropy_floor(R[None], mu).item()
out["J_at_optimum"] = (beta * m.log_partition(ref, R, beta)).item()
out["convexity_note"] = "D is affine in z, cross-entropy is convex in D, so the population loss is convex in z"

# --- 7. 5.2절 분산 ---
var = {}
for name, z_ in (("at_optimum", m.optimal_logp(ref, R, 0.5)), ("at_reference", ref.clone())):
    logZ_term = 0.5 * m.log_partition(ref, R, 0.5).item()
    v = [m.reinforce_moments(z_, ref, R, 0.5, c)[1].item() for c in (0.0, 1.0, 2.0)]
    a = (v[0] - 2 * v[1] + v[2]) / 2
    b = v[1] - v[0] - a
    cstar = -b / (2 * a)
    var[name] = {"var_c0": v[0], "var_c=beta_logZ": m.reinforce_moments(z_, ref, R, 0.5, logZ_term)[1].item(),
                 "c_star_min_variance": cstar, "beta_logZ": logZ_term,
                 "var_at_c_star": m.reinforce_moments(z_, ref, R, 0.5, cstar)[1].item()}
out["reinforce_variance(beta=0.5)"] = var

# --- 8. 결정적 라벨 쌍 하나: 마진이 끝없이 커짐, 그리고 label smoothing의 유한 최소 ---
beta, w, l = 0.1, 2, 13
z = ref.clone()
ms, ws = [], []
for _ in range(10):
    lp_ = F.log_softmax(z, -1)
    mg = m.dpo_margin(lp_[w], lp_[l], ref[w], ref[l], beta).item()
    ms.append(mg)
    ws.append(torch.sigmoid(torch.tensor(-mg)).item())
    z = m.gradient_steps(z, lambda t: -F.logsigmoid(m.dpo_margin(F.log_softmax(t, -1)[w], F.log_softmax(t, -1)[l], ref[w], ref[l], beta)), lr=50.0)
out["single_pair_margins_10_steps(lr=50,beta=0.1)"] = ms
out["single_pair_grad_weights"] = ws
lp_ = F.log_softmax(z, -1)
out["single_pair_final_KL(pi||ref)"] = m.kl(lp_, ref).item()
out["label_smoothing_finite_margin"] = {str(e): m.logit(1 - e) for e in (0.05, 0.2, 0.4)}

# --- 9. 마르코프 표가 담지 못하는 것 ---
out["cond_mutual_info_I(y1;y3|y2)"] = {
    "ref": m.cond_mutual_info_13_given_2(ref, V).item(),
    **{f"pi*_beta={b}": m.cond_mutual_info_13_given_2(m.optimal_logp(ref, R, b), V).item() for b in (0.02, 0.5, 5.0)},
}

# --- 10. 논문 수치 산술 ---
# 5.2절 표 2: GPT-4 승률 대 사람 (TL;DR), 논문 표에서 옮김
out["table2_reported"] = {"N_respondents": {"DPO": 272, "SFT": 122, "PPO-1": 199},
                           "human_win_pct": {"DPO": 58, "SFT": 43, "PPO-1": 17}}
# Wilson 95% 구간(닫힌 식): 사람 승률 58% (N=272), 43% (N=122), 17% (N=199)


def wilson(p, n, z_=1.96):
    den = 1 + z_**2 / n
    c = (p + z_**2 / (2 * n)) / den
    h = z_ * math.sqrt(p * (1 - p) / n + z_**2 / (4 * n**2)) / den
    return [c - h, c + h]


out["table2_wilson95_human_win"] = {k: wilson(p / 100, n) for k, p, n in (("DPO", 58, 272), ("SFT", 43, 122), ("PPO-1", 17, 199))}
out["table2_agreement_N_note"] = "표 2는 일치율의 표본 수(판정 수)를 적지 않음"
# 6.2절: DPO 61% 대 PPO 57% (TL;DR, GPT-4 판정). 평가 프롬프트 수는 논문 본문에 없음 -> n별 반폭
p1, p2 = 0.61, 0.57
out["tldr_winrate_gap_0.04_halfwidth_by_n"] = {str(n): 1.96 * math.sqrt(p1 * (1 - p1) / n) for n in (256, 500, 1000, 2000)}

# 6.4절 표 2: 우연 일치를 뺀 일치도(Cohen kappa와 같은 형태)와 판정 쌍의 상관을 반영한 유효 표본 수
t2 = {"DPO": dict(n=272, human=0.58, gpt4C=0.54, gpt4S=0.47, hh=0.65, gH_C=0.67, gH_S=0.70),
      "SFT": dict(n=122, human=0.43, gpt4C=0.32, gpt4S=0.27, hh=None, gH_C=0.79, gH_S=0.77),
      "PPO-1": dict(n=199, human=0.17, gpt4C=0.12, gpt4S=0.13, hh=0.87, gH_C=0.85, gH_S=0.86)}


def chance(pa, pb):
    return pa * pb + (1 - pa) * (1 - pb)


kap = {}
for k, d in t2.items():
    row = {}
    if d["hh"] is not None:
        c = chance(d["human"], d["human"])  # 두 사람의 승률이 같다고 본 근사
        row["human_human"] = {"agree": d["hh"], "chance": c, "kappa": (d["hh"] - c) / (1 - c)}
    for nm, ga, ag in (("gpt4C_human", d["gpt4C"], d["gH_C"]), ("gpt4S_human", d["gpt4S"], d["gH_S"])):
        c = chance(ga, d["human"])
        row[nm] = {"agree": ag, "chance": c, "kappa": (ag - c) / (1 - c)}
    kap[k] = row
out["table2_kappa_approx"] = kap
# DPO 대 PPO-0의 사람 판정은 비교 하나를 두 사람이 봄(일치 65%): 쌍 내 상관 rho ~ 2a - 1, 설계 효과 1 + rho
rho = 2 * 0.65 - 1
deff = 1 + rho
neff = 272 / deff
out["table2_dpo_human_winrate_effective_n"] = {"rho": rho, "design_effect": deff, "n_eff": neff, "wilson95_naive": wilson(0.58, 272), "wilson95_neff": wilson(0.58, neff),
                                              "note": "D.3: 150 comparisons x 2 raters - 25 missing = 275, ties dropped -> 272"}

Path(__file__).parent.joinpath("run_checks_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False)[:6000])
