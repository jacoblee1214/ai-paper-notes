"""R2: 길이가 다른 시퀀스로 토이를 확장해 DPO 암묵 보상과 SimPO식 평균 로그 확률 보상의 길이 의존성을 전수 열거로 비교한다.

시퀀스: 내용 토큰 {0, 1} 위의 길이 1..4 문자열 뒤에 EOS가 붙는 30개(2+4+8+16). 길이 4에서는 EOS가 강제된다(시작 상태에서는 EOS 금지).
정책 (a) 시퀀스 수준 표(로짓 30개), (b) 마르코프 표 theta[3, 3] (상태: 직전 토큰 0, 1 또는 시작; 행동: 토큰 0, 1, EOS).
학습·표본 추출 없음: 전수 열거, 한 스텝 갱신, 닫힌 식 고정점(정규화 상수는 이분법으로 푸는 스칼라 근).
결과: r2_length_toy_results.json. 실행: python r2_length_toy.py (torch 필요, minimal_impl과 같은 폴더에서)
"""
import json
from itertools import product
from pathlib import Path

import torch
from torch.nn import functional as F

import minimal_impl as m

torch.set_default_dtype(torch.float64)
HERE = Path(__file__).parent
EOS, START, MAXLEN = 2, 2, 4          # 마르코프 표의 행 2가 시작 상태, 열 2가 EOS


def all_seqs():
    """반환: 길이 리스트(내용 토큰 수)와 각 시퀀스의 내용 토큰 튜플. 사전순(길이, 내용)."""
    seqs = []
    for L in range(1, MAXLEN + 1):
        seqs += list(product(range(2), repeat=L))
    return seqs


SEQS = all_seqs()
LENS = torch.tensor([len(s) for s in SEQS], dtype=torch.float64)
N = len(SEQS)


def seq_logprobs_markov(theta):
    """theta [3, 3]. 시작 상태에서는 EOS 금지, 길이 4 다음에는 EOS 강제. 반환 [N] 시퀀스 로그 확률(EOS 확률 포함)."""
    mask_start = torch.tensor([0.0, 0.0, float("-inf")])
    rows = [F.log_softmax(theta[0] + torch.zeros(3), -1), F.log_softmax(theta[1], -1), F.log_softmax(theta[2] + mask_start, -1)]
    lp = torch.stack(rows)                    # [3, 3]: 행 0,1 = 직전 토큰, 행 2 = 시작
    out = []
    for s in SEQS:
        prev, tot = START, 0.0
        for t in s:
            tot = tot + lp[prev, t]
            prev = t
        if len(s) < MAXLEN:
            tot = tot + lp[prev, EOS]         # 길이 4는 EOS 강제(확률 1)
        out.append(tot)
    return torch.stack(out)


def make_ref(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(3, 3, generator=g)


def grad_norm_sq_by_length(theta):
    """log pi(y)의 theta에 대한 기울기 제곱 노름, 길이별 평균."""
    res = {L: [] for L in range(1, MAXLEN + 1)}
    for i, s in enumerate(SEQS):
        th = theta.detach().clone().requires_grad_(True)
        lp = seq_logprobs_markov(th)[i]
        (g,) = torch.autograd.grad(lp, th)
        res[len(s)].append(float((g * g).sum()))
    return {L: sum(v) / len(v) for L, v in res.items()}


def mean_len(logp):
    return float((logp.exp() * LENS).sum())


def ref_pair_weights(ref_logp):
    return m.pair_weights(ref_logp.exp())


# ---- SimPO식 보상: r~(y) = (beta / |y|) log pi(y), 길이 |y|는 EOS를 뺀 내용 토큰 수 ----
def simpo_fixed_point(R, beta, tol=1e-14):
    """감마 = 0 모집단 손실의 전역 최솟점: r~ = R + c (라벨 확률 BT), log pi(y) = |y| (R_y + c) / beta, 정규화가 c를 정한다.

    c는 sum_y exp(|y|(R_y + c)/beta) = 1의 유일한 근(c에 대해 단조 증가)이고 이분법으로 푼다(닫힌 식의 스칼라 근, 갱신 아님).
    """
    lo, hi = -50.0 * beta - float(R.abs().max()), 50.0 * beta + float(R.abs().max())
    f = lambda c: float(torch.logsumexp(LENS * (R + c) / beta, 0))
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    c = (lo + hi) / 2
    return LENS * (R + c) / beta, c


def simpo_loss_population(logp, R, beta, gamma, mu):
    """쌍 (y1, y2)를 mu에서 뽑고 라벨을 p* = sigma(R1 - R2)로 뽑을 때 SimPO 손실의 기댓값. logp [N]."""
    r = beta * logp / LENS
    D = r.unsqueeze(-1) - r.unsqueeze(-2)
    p = torch.sigmoid(R.unsqueeze(-1) - R.unsqueeze(-2))
    ce = -(p * F.logsigmoid(D - gamma) + (1 - p) * F.logsigmoid(-D - gamma))
    return (mu * ce).sum()


def dpo_loss_population(logp, ref_logp, R, beta, mu):
    return m.population_dpo_loss(logp[None], ref_logp[None], R[None], beta, mu)


def main():
    out = {}
    theta_ref = make_ref(0)
    ref = seq_logprobs_markov(theta_ref)
    out["setup"] = {"n_sequences": N, "ref_sums_to_1": float(ref.exp().sum()), "ref_mean_length": mean_len(ref), "n_by_length": {L: int((LENS == L).sum()) for L in range(1, MAXLEN + 1)},
                    "ref_prob_mass_by_length": {L: float(ref.exp()[LENS == L].sum()) for L in range(1, MAXLEN + 1)}}

    # --- A. 마르코프 파라미터화에서 log pi(y)의 기울기 노름은 길이와 함께 커지는가 (시퀀스 로짓 표에서는 길이와 무관) ---
    out["A_grad_norm_sq_log_pi_by_length_markov"] = grad_norm_sq_by_length(theta_ref)
    pi = ref.exp()
    out["A_grad_norm_sq_log_pi_by_length_logits_table"] = {str(L): float(((1 - pi[LENS == L]) ** 2 + (pi.pow(2).sum() - pi[LENS == L] ** 2)).mean()) for L in range(1, MAXLEN + 1)}

    # --- B. 길이와 무관한 보상에서 DPO 모집단 기울기의 한 스텝(마르코프 표): 기대 길이와 암묵 보상의 길이별 변화 ---
    g = torch.Generator().manual_seed(7)
    R0 = torch.randn(N, generator=g)                      # 무작위 보상에서 길이에 대한 선형 성분을 빼서 표본 상관을 정확히 0으로 만듦
    Lc = LENS - LENS.mean()
    R0 = R0 - R0.mean()
    R0 = R0 - (R0 * Lc).sum() / (Lc * Lc).sum() * Lc
    cor = float(torch.corrcoef(torch.stack([R0, LENS]))[0, 1])
    mu = ref_pair_weights(ref)
    B = {"R_length_correlation": cor}
    for tag, R in (("neutral_R0", R0), ("length_bonus_R0_plus_0.5len", R0 + 0.5 * LENS)):
        for beta in (0.1, 1.0):
            th = theta_ref.detach().clone().requires_grad_(True)
            L = dpo_loss_population(seq_logprobs_markov(th), ref, R, beta, mu)
            (gth,) = torch.autograd.grad(L, th)
            th0 = theta_ref.detach().clone().requires_grad_(True)
            J = (seq_logprobs_markov(th0).exp() * R).sum() - beta * m.kl(seq_logprobs_markov(th0), ref)
            (gJ,) = torch.autograd.grad(J, th0)
            row = {}
            for name, d in (("dpo", -gth), ("rlhf", gJ)):
                step = 0.3 * d / d.norm()                # 같은 노름의 한 스텝
                logp1 = seq_logprobs_markov(theta_ref + step)
                u = (logp1 - ref)
                row[name] = {"mean_len_after": mean_len(logp1), "mean_len_change": mean_len(logp1) - mean_len(ref),
                             "mean_abs_logratio_by_length": {str(Lg): float(u[LENS == Lg].abs().mean()) for Lg in range(1, MAXLEN + 1)},
                             "J_after": float((logp1.exp() * R).sum() - beta * m.kl(logp1, ref)), "J_ref": float((ref.exp() * R).sum())}
            row["cosine_dpo_vs_rlhf_theta"] = float(F.cosine_similarity((-gth).flatten(), gJ.flatten(), dim=0))
            B[f"{tag}|beta={beta}"] = row
    out["B_one_step_markov"] = B

    # --- C. 고정점: DPO는 pi*, SimPO(감마 0)는 pi ∝ exp(|y|(R + c)/beta). 기대 길이 비교 ---
    C = {}
    for tag, R in (("neutral_R0", R0), ("length_bonus_R0_plus_0.5len", R0 + 0.5 * LENS), ("length_bonus_R0_plus_0.2len", R0 + 0.2 * LENS)):
        for beta in (0.5, 1.0, 2.0):
            opt = m.optimal_logp(ref, R, beta)
            lp_s, c = simpo_fixed_point(R, beta)
            floor = float(m.population_entropy_floor(R[None], mu))
            # 고정점에서 모집단 손실이 엔트로피 하한에 닿고 기울기가 0인지
            zs = lp_s.clone().requires_grad_(True)
            Ls = simpo_loss_population(F.log_softmax(zs, -1), R, beta, 0.0, mu)
            (gz,) = torch.autograd.grad(Ls, zs)
            zg = lp_s.clone().requires_grad_(True)
            Lg = simpo_loss_population(F.log_softmax(zg, -1), R, beta, 0.5, mu)
            (gzg,) = torch.autograd.grad(Lg, zg)
            zd = opt.clone().requires_grad_(True)
            Ld = dpo_loss_population(F.log_softmax(zd, -1), ref, R, beta, mu)
            (gzd,) = torch.autograd.grad(Ld, zd)
            C[f"{tag}|beta={beta}"] = {
                "mean_length": {"ref": mean_len(ref), "dpo_fixed_point": mean_len(opt), "simpo_fixed_point": mean_len(lp_s)},
                "simpo_c": c, "simpo_sums_to_1": float(lp_s.exp().sum()),
                "simpo_loss_at_simpo_fp_minus_floor": float(Ls) - floor, "simpo_grad_max_abs_at_fp": float(gz.abs().max()),
                "simpo_gamma0.5_grad_max_abs_at_gamma0_fp": float(gzg.abs().max()),
                "dpo_loss_at_pi_star_minus_floor": float(Ld) - floor, "dpo_grad_max_abs_at_pi_star": float(gzd.abs().max()),
                "corr_logpi_vs_R": {"dpo": float(torch.corrcoef(torch.stack([opt, R]))[0, 1]), "simpo": float(torch.corrcoef(torch.stack([lp_s, R]))[0, 1])},
                "corr_logpi_vs_len": {"ref": float(torch.corrcoef(torch.stack([ref, LENS]))[0, 1]), "dpo": float(torch.corrcoef(torch.stack([opt, LENS]))[0, 1]), "simpo": float(torch.corrcoef(torch.stack([lp_s, LENS]))[0, 1])},
                "kl_simpo_from_pi_star": float(m.kl(lp_s, opt)),
                "implicit_reward_minus_R_range_dpo(max-min)": float(((opt - ref) * beta - R).max() - ((opt - ref) * beta - R).min()),
                "simpo_reward_minus_R_range(max-min)": float((beta * lp_s / LENS - R).max() - (beta * lp_s / LENS - R).min()),
            }
    out["C_fixed_points"] = C

    # --- D. DPO 고정점에서는 암묵 보상 r^ = beta log(pi/pi_ref)가 R과 상수 차이뿐 (길이 무관), SimPO 보상 r~ = R + c (길이 무관), 그러나 log pi는 길이를 곱한다 ---
    beta = 1.0
    opt = m.optimal_logp(ref, R0, beta)
    lp_s, c = simpo_fixed_point(R0, beta)
    D = {"dpo_implicit_reward_minus_R_spread": float(((opt - ref) * beta - R0).max() - ((opt - ref) * beta - R0).min()),
         "simpo_reward_minus_R_spread": float((beta * lp_s / LENS - R0).max() - (beta * lp_s / LENS - R0).min()),
         "simpo_log_pi_over_len_minus_R_over_beta_equals_c_over_beta": float(((lp_s / LENS) - R0 / beta - c / beta).abs().max())}
    out["D_reward_identities"] = D

    (HERE / "r2_length_toy_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("setup", "A_grad_norm_sq_log_pi_by_length_markov", "A_grad_norm_sq_log_pi_by_length_logits_table", "D_reward_identities")}, indent=1))
    for k, v in out["B_one_step_markov"].items():
        if isinstance(v, dict):
            print(k, {n: (round(v[n]["mean_len_change"], 4), round(v[n]["J_after"] - v[n]["J_ref"], 4)) for n in ("dpo", "rlhf")}, round(v["cosine_dpo_vs_rlhf_theta"], 4))
    for k, v in out["C_fixed_points"].items():
        print(k, {a: round(b, 3) for a, b in v["mean_length"].items()}, "simpo grad", v["simpo_grad_max_abs_at_fp"], "gamma grad", round(v["simpo_gamma0.5_grad_max_abs_at_gamma0_fp"], 4), "dpo grad", v["dpo_grad_max_abs_at_pi_star"])


if __name__ == "__main__":
    main()
