"""R4: 길이 <= 6인 종료 토큰 표 정책(잎 1,093개)에서 길이 정규화 편향, k3 기울기, 집계 방식(GRPO, Dr. GRPO, DAPO 토큰 단위, GSPO 시퀀스 비율)을 전수 열거로 비교한다.

정책: 토큰 4개(0 = 종료, 1-3 = 내용), 길이 T까지의 마르코프 표 theta[5, 4], 종료 토큰을 내거나 길이 T에 닿으면 끝. T = 6이면 잎 1,093개(03 §1의 토이 (b)를 T = 3에서 6으로 확장).
보상: 잎마다 독립으로 P(정답) = 0.3(길이와 무관, 시드 20개). 모든 기댓값은 잎 전수 합이다. 표본 추출 없음.
- 시퀀스 수준 가중 w(o)만 쓰는 집계(GRPO, 길이 정규화 없는 판, Dr. GRPO, GSPO의 on-policy 1스텝)는 교환 가능성으로 닫힌 식이 된다:
  E[g] = sum_o pi(o) w(o) a(r(o)) grad log pi(o), a(1) = E_{K' ~ Bin(G-1, p)}[A+(K'+1)], a(0) = E[A-(K')]. 그래서 G = 8, 64도 정확히 구한다.
- DAPO의 토큰 단위 집계는 분모가 그룹의 총 토큰 수라 다른 표본과 얽힌다. 정확한 값은 G = 2만 구한다(쌍 전수 합, 1.19M쌍을 행렬 곱으로).
학습 없음. 결과: r4_length6_enumeration_results.json. 실행: python r4_length6_enumeration.py (torch, minimal_impl과 같은 폴더)
"""
import json
import math
from pathlib import Path

import torch

import minimal_impl as m

torch.set_default_dtype(torch.float64)
HERE = Path(__file__).parent
V = 4                      # 토큰 0 = 종료


def build(T, seed=0):
    seqs, L = m.eos_leaves(V, T, eos=0)
    g = torch.Generator().manual_seed(seed)
    theta = torch.randn(V + 1, V, generator=g)
    return seqs, L, theta


def binom_pmf(n, p):
    return [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]


def coef_a(p, G, std=True):
    """a(1), a(0): 그룹에서 다른 G - 1개 표본이 정답인 개수 K' ~ Bin(G - 1, p)일 때 한 표본의 기대 이점(정답이면 a1, 오답이면 a0)."""
    pm = binom_pmf(G - 1, p)
    a1 = a0 = 0.0
    for k, w in enumerate(pm):
        K1 = k + 1                      # 정답 표본이 들어 있을 때 그룹의 정답 수
        if std:
            a1 += w * (math.sqrt((G - K1) / K1) if K1 < G else 0.0)
            a0 += w * (-math.sqrt(k / (G - k)) if k > 0 else 0.0)
        else:
            a1 += w * (1 - K1 / G)
            a0 += w * (0 - k / G)
    return a1, a0


def seq_level_gradient(pi, correct, J, Lt, G, std, length_norm):
    p = float(pi[correct].sum())
    a1, a0 = coef_a(p, G, std)
    a = torch.where(correct, torch.tensor(a1), torch.tensor(a0))
    w = (1.0 / Lt) if length_norm else torch.ones_like(Lt)
    return torch.einsum("n,np->p", pi * a * w, J)


def dapo_token_level_g2(pi, correct, J, Lt):
    """G = 2, 표준편차 나눔: 정답 + 오답 쌍에서 A = +1, -1, 분모는 두 응답의 토큰 수 합. 기울기 = 2 sum_{c, w} pi_c pi_w (J_c - J_w) / (L_c + L_w)."""
    c, w = correct.nonzero().squeeze(-1), (~correct).nonzero().squeeze(-1)
    M = pi[c].unsqueeze(1) * pi[w].unsqueeze(0) / (Lt[c].unsqueeze(1) + Lt[w].unsqueeze(0))
    return 2 * (torch.einsum("cw,cp->p", M, J[c]) - torch.einsum("cw,wp->p", M, J[w]))


def grpo_sample_level_g2(pi, correct, J, Lt):
    """G = 2 GRPO(1/|o_i|, std)을 같은 식으로 직접 쌍 합으로: (1/2) * 2 sum_{c, w} pi_c pi_w (J_c / L_c - J_w / L_w)."""
    c, w = correct.nonzero().squeeze(-1), (~correct).nonzero().squeeze(-1)
    pc, pw = pi[c], pi[w]
    return pw.sum() * torch.einsum("c,cp->p", pc / Lt[c], J[c]) - pc.sum() * torch.einsum("w,wp->p", pw / Lt[w], J[w])


def cos(a, b):
    return float(a @ b / (a.norm() * b.norm()))


def length_stats_grad(theta, seqs, L, correct):
    """E[|o| | 오답], E[|o| | 정답]의 theta 기울기(1차 변화 계산용)."""
    th = theta.detach().clone().requires_grad_(True)
    pi = m.seq_probs(th, seqs, L)
    Lt = L.to(pi.dtype)
    fw = (pi * (~correct) * Lt).sum() / (pi * (~correct)).sum()
    fc = (pi * correct * Lt).sum() / (pi * correct).sum()
    fm = (pi * Lt).sum()
    gw, gc, gm = [torch.autograd.grad(f, th, retain_graph=True)[0].reshape(-1) for f in (fw, fc, fm)]
    return gw, gc, gm


def main():
    out = {"setup": {"V": V, "seeds": 20, "p_correct": 0.3}}
    # ---------- 1. 길이 정규화 편향: T = 3..6, G = 8, 64, 20개 보상 ----------
    tab = {}
    for T in (3, 4, 5, 6):
        seqs, L, theta = build(T)
        N = seqs.shape[0]
        Lt = L.to(torch.get_default_dtype())
        J = m.seq_jacobian(theta, seqs, L)
        pi = m.seq_probs(theta, seqs, L)
        rows = []
        for s in range(20):
            gs = torch.Generator().manual_seed(100 + s)
            correct = torch.rand(N, generator=gs) < 0.3
            if correct.sum() == 0 or correct.all():
                continue
            true_g = torch.einsum("n,np->p", pi * correct, J)
            gw, gc, gm = length_stats_grad(theta, seqs, L, correct)
            row = {"p": float(pi[correct].sum())}
            for G in (8, 64):
                variants = {"grpo_lennorm_std": (True, True), "grpo_nolennorm_std": (True, False), "dr_grpo_mean_const": (False, False)}
                gg = {}
                for name, (std, ln) in variants.items():
                    gg[name] = seq_level_gradient(pi, correct, J, Lt, G, std, ln)
                for name, g in gg.items():
                    step = 0.1 * g / g.norm()
                    row[f"G{G}|{name}"] = {"cos_true": cos(g, true_g), "d_len_wrong": float(gw @ step), "d_len_correct": float(gc @ step), "d_mean_len": float(gm @ step), "scale_over_true": float(g @ true_g / (true_g @ true_g))}
            # G = 2: DAPO 토큰 단위, GRPO 표본 단위(쌍 합), Dr. GRPO(평균만 빼고 상수 분모: 0.5 * 참 기울기)
            gd = dapo_token_level_g2(pi, correct, J, Lt)
            gs2 = grpo_sample_level_g2(pi, correct, J, Lt)
            gg2 = seq_level_gradient(pi, correct, J, Lt, 2, True, True)
            row["G2_check_pairsum_equals_closed_form_max_abs"] = float((gs2 - gg2).abs().max())
            for name, g in (("dapo_token_level", gd), ("grpo_lennorm_std", gs2), ("grpo_nolennorm_std", seq_level_gradient(pi, correct, J, Lt, 2, True, False)), ("dr_grpo_mean_const", seq_level_gradient(pi, correct, J, Lt, 2, False, False))):
                step = 0.1 * g / g.norm()
                row[f"G2|{name}"] = {"cos_true": cos(g, true_g), "d_len_wrong": float(gw @ step), "d_len_correct": float(gc @ step), "d_mean_len": float(gm @ step)}
            rows.append(row)

        def agg(G, name, key):
            v = [r[f"G{G}|{name}"][key] for r in rows]
            return sum(v) / len(v)

        def count_more(G, a, b, key, sign=1):
            return sum(sign * (r[f"G{G}|{a}"][key] - r[f"G{G}|{b}"][key]) > 0 for r in rows)

        summary = {"n_leaves": N, "n_seeds_used": len(rows), "mean_len_ref": float((pi * Lt).sum()), "G2_pairsum_vs_closed_form_max_abs": max(r["G2_check_pairsum_equals_closed_form_max_abs"] for r in rows)}
        for G in (2, 8, 64):
            names = ["grpo_lennorm_std", "grpo_nolennorm_std", "dr_grpo_mean_const"] + (["dapo_token_level"] if G == 2 else [])
            summary[f"G{G}"] = {n: {"cos_true_mean": round(agg(G, n, "cos_true"), 4), "cos_true_min": round(min(r[f"G{G}|{n}"]["cos_true"] for r in rows), 4),
                                    "d_len_wrong_mean": round(agg(G, n, "d_len_wrong"), 5), "d_len_correct_mean": round(agg(G, n, "d_len_correct"), 5), "d_mean_len_mean": round(agg(G, n, "d_mean_len"), 5)} for n in names}
            summary[f"G{G}"]["count_wrong_longer_lennorm_than_nolennorm"] = count_more(G, "grpo_lennorm_std", "grpo_nolennorm_std", "d_len_wrong")
            summary[f"G{G}"]["count_correct_shorter_lennorm_than_nolennorm"] = count_more(G, "grpo_lennorm_std", "grpo_nolennorm_std", "d_len_correct", sign=-1)
            if G == 2:
                summary[f"G{G}"]["count_wrong_longer_dapo_than_lennorm"] = count_more(G, "dapo_token_level", "grpo_lennorm_std", "d_len_wrong")
                summary[f"G{G}"]["count_wrong_longer_dapo_than_nolennorm"] = count_more(G, "dapo_token_level", "grpo_nolennorm_std", "d_len_wrong")
        tab[f"T={T}"] = {"summary": summary, "rows": rows if T == 6 else None}
    out["length_norm_and_aggregation"] = tab

    # ---------- 2. GSPO: on-policy 1스텝은 GRPO(길이 정규화)와 같은 기울기, 두 번째 갱신(off-policy)에서 다름 ----------
    seqs, L, theta = build(6)
    N = seqs.shape[0]
    Lt = L.to(torch.get_default_dtype())
    pi_old = m.seq_probs(theta, seqs, L)
    gs = torch.Generator().manual_seed(100)
    correct = torch.rand(N, generator=gs) < 0.3
    a1, a0 = coef_a(float(pi_old[correct].sum()), 2, True)
    a = torch.where(correct, torch.tensor(a1), torch.tensor(a0))
    lp_old = m.token_logprobs(theta, seqs, L)

    def obj(th, kind):
        lp = m.token_logprobs(th, seqs, L)
        logr = (lp - lp_old.detach())                          # 토큰별 로그 비율 (길이 밖은 0)
        if kind == "grpo_token_ratio":
            per = (logr.exp() * m._mask(L, seqs.shape[1])).sum(-1) / Lt      # (1/|o|) sum_t ratio_t
        elif kind == "gspo_seq_ratio":
            per = (logr.sum(-1) / Lt).exp()                    # (pi / pi_old)^(1/|o|)
        return (pi_old * a * per).sum()

    def g_at(th, kind):
        t = th.detach().clone().requires_grad_(True)
        return torch.autograd.grad(obj(t, kind), t)[0].reshape(-1)

    on = {k: g_at(theta, k) for k in ("grpo_token_ratio", "gspo_seq_ratio")}
    gspo = {"on_policy_max_abs_diff_grpo_vs_gspo": float((on["grpo_token_ratio"] - on["gspo_seq_ratio"]).abs().max()), "on_policy_cos": cos(on["grpo_token_ratio"], on["gspo_seq_ratio"])}
    for d in (0.05, 0.2, 0.5):
        th2 = theta + d * on["gspo_seq_ratio"].reshape(theta.shape) / on["gspo_seq_ratio"].norm()       # 한 스텝 뒤(같은 표본 그룹 재사용)
        g1, g2 = g_at(th2, "grpo_token_ratio"), g_at(th2, "gspo_seq_ratio")
        gspo[f"after_step_norm_{d}"] = {"cos_grpo_vs_gspo": cos(g1, g2), "norm_ratio_gspo_over_grpo": float(g2.norm() / g1.norm())}
    out["gspo_vs_grpo_G2_T6_seed100"] = gspo

    # ---------- 3. k3 기울기: T = 3..6에서 접두사 고정 역방향 KL과의 일치, 정방향 KL 기울기와의 코사인과 노름비 ----------
    k3rows = {}
    for T in (3, 4, 5, 6):
        seqs, L, theta_ref = build(T)
        rows = []
        for scale in (0.3, 0.5, 1.0):
            th0 = theta_ref + scale * torch.randn(theta_ref.shape, generator=torch.Generator().manual_seed(3))
            th = th0.clone().requires_grad_(True)
            e = m.expected_seq_estimator(th, theta_ref, seqs, L, m.k3)
            (gk3,) = torch.autograd.grad(e, th)
            th = th0.clone().requires_grad_(True)
            (grev,) = torch.autograd.grad(m.prefix_fixed_token_kl(th0, th, theta_ref, seqs, L, forward=False), th)
            th = th0.clone().requires_grad_(True)
            (gfwd_tok,) = torch.autograd.grad(m.prefix_fixed_token_kl(th0, th, theta_ref, seqs, L, forward=True), th)
            th = th0.clone().requires_grad_(True)
            (gseq,) = torch.autograd.grad(m.exact_seq_kl(th, theta_ref, seqs, L), th)
            rows.append({"scale": scale, "k3_vs_prefix_fixed_reverse_max_abs": float((gk3 - grev).abs().max()), "k3_vs_token_forward_max_abs": float((gk3 - gfwd_tok).abs().max()),
                         "cos_k3_vs_seq_forward_KL_grad": cos(gk3.reshape(-1), gseq.reshape(-1)), "norm_ratio_k3_over_seq_forward": float(gk3.norm() / gseq.norm()),
                         "seq_KL": float(m.exact_seq_kl(th0, theta_ref, seqs, L)), "mean_len": float((m.seq_probs(th0, seqs, L) * L).sum())})
        k3rows[f"T={T}"] = rows
    out["k3_gradient_T3_to_T6"] = k3rows
    (HERE / "r4_length6_enumeration_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for T, v in tab.items():
        print(T, json.dumps({k: v["summary"][k] for k in ("n_leaves", "mean_len_ref", "G2_pairsum_vs_closed_form_max_abs")}))
        for G in ("G2", "G8", "G64"):
            print("  ", G, json.dumps(v["summary"][G]))
    print(json.dumps(gspo))
    for T, rows in k3rows.items():
        print(T, [{a: round(b, 4) if isinstance(b, float) else b for a, b in r.items()} for r in rows])


if __name__ == "__main__":
    main()
