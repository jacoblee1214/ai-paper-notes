"""03_analysis.md의 수치를 만든다(학습 없음, CPU, 수 초). 결과는 results.json.
실행: python3 run_checks.py
기울기는 autograd로 값 한 번만 계산한다(가중치 갱신 없음).
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

import minimal_impl as m

OUT = Path(__file__).with_name("results.json")
R = {}


# ------------------------------------------------------------ 1. 각주 4: Var(q.k) = d_k
def check_variance():
    g = torch.Generator().manual_seed(0)
    rows = []
    for dk in (1, 4, 16, 64, 256, 1024):
        res = {"d_k": dk}
        for name, sampler in {
            "gaussian": lambda *s: torch.randn(*s, generator=g),
            "uniform_unit_var": lambda *s: (torch.rand(*s, generator=g) - 0.5) * math.sqrt(12),
            "rademacher": lambda *s: torch.randint(0, 2, s, generator=g).float() * 2 - 1,
        }.items():
            dots = []
            for _ in range(5):  # 5 x 2000 표본
                q, k = sampler(2000, dk), sampler(2000, dk)
                dots.append((q * k).sum(-1))
            dots = torch.cat(dots)
            res[name] = {"mean": dots.mean().item(), "var": dots.var().item(), "var_over_dk": dots.var().item() / dk}
        # 위반 사례: 성분 분산 s^2 이면 d_k s^4 ; q = k(완전 상관)이면 분산 2 d_k, 평균 d_k
        q = torch.randn(10000, dk, generator=g)
        res["correlated_q_eq_k"] = {"mean": (q * q).sum(-1).mean().item(), "var": (q * q).sum(-1).var().item(), "pred_mean": dk, "pred_var": 2 * dk}
        q2, k2 = 2 * torch.randn(10000, dk, generator=g), 2 * torch.randn(10000, dk, generator=g)
        res["std2"] = {"var": (q2 * k2).sum(-1).var().item(), "pred_var": 16 * dk}
        rows.append(res)
    R["variance"] = rows


# ------------------------------------------------------------ 2. softmax 포화와 기울기
def check_saturation(n_keys=64, trials=300, dv=64):
    g = torch.Generator().manual_seed(1)
    rows = []
    for dk in (4, 16, 64, 256, 1024, 4096):
        out = {"d_k": dk}
        for scaled in (False, True):
            maxp, ent, frac99, jf, glog, gq = [], [], [], [], [], []
            for _ in range(trials // 50):
                q = torch.randn(50, 1, dk, generator=g, requires_grad=True)
                K = torch.randn(50, n_keys, dk, generator=g)
                V = torch.randn(50, n_keys, dv, generator=g)
                gout = torch.randn(50, 1, dv, generator=g)
                s = (q @ K.transpose(1, 2)) * (1 / math.sqrt(dk) if scaled else 1.0)
                s.retain_grad()
                p = torch.softmax(s, -1)
                loss = ((p @ V) * gout).sum()
                loss.backward()
                with torch.no_grad():
                    maxp.append(p.max(-1).values.flatten())
                    ent.append(-(p * (p + 1e-30).log()).sum(-1).flatten())
                    frac99.append((p.max(-1).values.flatten() > 0.99).float())
                    pp = p[:, 0]
                    J = torch.diag_embed(pp) - pp[:, :, None] * pp[:, None, :]  # softmax 야코비안
                    jf.append(J.flatten(1).norm(dim=1))
                    glog.append(s.grad[:, 0].norm(dim=-1))
                    gq.append(q.grad[:, 0].norm(dim=-1))
            c = lambda x: torch.cat(x).float()
            out["scaled" if scaled else "unscaled"] = {
                "mean_max_p": c(maxp).mean().item(), "mean_entropy_nats": c(ent).mean().item(), "frac_max_p_gt_0.99": c(frac99).mean().item(),
                "mean_jacobian_fro": c(jf).mean().item(), "mean_grad_wrt_logits_norm": c(glog).mean().item(), "mean_grad_wrt_q_norm": c(gq).mean().item()}
        rows.append(out)
    R["saturation"] = {"n_keys": n_keys, "uniform_entropy": math.log(n_keys), "rows": rows}


# ------------------------------------------------------------ 3. 다중 머리: 곱셈 수와 어텐션 행렬 메모리, 랭크
def check_multihead():
    d, n = 512, 128
    rows = []
    for h in (1, 2, 4, 8, 16, 32, 64):
        dk = d // h
        proj = 4 * n * d * d  # Q, K, V, O 투영 (h에 무관)
        score = h * n * n * dk  # QK^T
        av = h * n * n * dk  # P V
        rows.append({"h": h, "d_k": dk, "params_attention": m.attention_params(d, h, dk, dk), "macs_projection": proj,
                     "macs_scores_plus_av": score + av, "attn_matrix_entries": h * n * n,
                     "max_rank_of_bilinear_form_per_head": dk})
    R["multihead"] = {"d_model": d, "n": n, "rows": rows}


# ------------------------------------------------------------ 4. 위치 인코딩
def check_pe():
    d, L = 512, 2048
    pe = m.sinusoidal_pe(L, d, torch.float64)
    Mk = {k: m.shift_matrix(k, d) for k in (1, 10, 100)}
    err = {k: (pe[k:] - pe[: L - k] @ Mk[k].T).abs().max().item() for k in Mk}
    w = m.pe_frequencies(d)
    wave = 2 * math.pi / w
    dots = {k: (pe[0] @ pe[k]).item() / (d / 2) for k in (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)}
    # 정규화 내적 sum_i cos(w_i k) / (d/2): 거리에 따른 변화
    ks = torch.arange(0, L)
    prof = torch.cos(ks[:, None] * w[None, :]).sum(1) / (d / 2)
    mono = bool((prof[1:200] <= prof[:199] + 1e-12).all())
    # 한 바퀴 못 도는 주파수 쌍의 비율
    frac_not_wrapped = {Lm: (wave > Lm).double().mean().item() for Lm in (512, 2048, 8192)}
    # 임의 쌍선형 형식 A에서 p 의존성(상대 위치 attention에 필요한 구조)
    g = torch.Generator().manual_seed(0)
    dd, LL, k = 64, 400, 6
    pe2 = m.sinusoidal_pe(LL, dd, torch.float64)
    A = torch.randn(dd, dd, dtype=torch.float64, generator=g) / math.sqrt(dd)
    s_rand = ((pe2[: LL - k] @ A) * pe2[k:]).sum(-1)
    A2 = torch.zeros(dd, dd, dtype=torch.float64)
    a, b = torch.randn(dd // 2, dtype=torch.float64, generator=g), torch.randn(dd // 2, dtype=torch.float64, generator=g)
    for i in range(dd // 2):
        A2[2 * i:2 * i + 2, 2 * i:2 * i + 2] = torch.tensor([[a[i], b[i]], [-b[i], a[i]]])
    s_comm = ((pe2[: LL - k] @ A2) * pe2[k:]).sum(-1)
    R["pe"] = {"d_model": d, "shift_matrix_max_abs_error": err, "wavelength_min": wave.min().item(), "wavelength_max": wave.max().item(),
               "wavelength_ratio_max_over_2pi": (wave.max() / (2 * math.pi)).item(),
               "normalized_dot_PE0_PEk": dots, "profile_monotone_k_0_199": mono,
               "profile_min_k_0_2047": prof.min().item(), "profile_at": {str(k): prof[k].item() for k in (1, 10, 50, 100, 500, 1000, 2047)},
               "frac_pairs_not_completing_one_period": frac_not_wrapped,
               "bilinear_score_std_over_p": {"random_A": s_rand.std().item(), "random_A_mean_abs": s_rand.abs().mean().item(), "commuting_A": s_comm.std().item()},
               "dot_PEp_PEp+k_minus_PEp_PEp-k": (pe[500] @ pe[513] - pe[500] @ pe[487]).item()}


# ------------------------------------------------------------ 5. Table 1: 연산 수와 경로 길이
def reach_layers(adj_fn, n, max_layers=2000):
    """한 층에서 i가 j를 볼 수 있는 불리언 행렬 powers; 모든 쌍이 연결되는 최소 층 수(그래프 최대 경로 길이)."""
    A = adj_fn(n)
    P = torch.eye(n, dtype=torch.bool)
    for L in range(1, max_layers):
        P = (P.float() @ A.float() > 0)
        if P.all():
            return L
    return None


def check_table1():
    d = 512
    rows = []
    for n in (32, 64, 128, 256, 512, 1024, 4096):
        sa_core = 2 * n * n * d  # QK^T + PV (MAC)
        sa_proj = 4 * n * d * d
        rnn = n * d * d  # 바닐라 RNN: 단계당 d x d 행렬-벡터 곱 하나 (Table 1의 O(n d^2) 상수 1)
        lstm = 8 * n * d * d  # LSTM: 4 게이트 x (입력 d x d + 은닉 d x d)
        rows.append({"n": n, "d": d, "selfattn_core_macs": sa_core, "selfattn_with_projections_macs": sa_core + sa_proj,
                     "rnn_macs": rnn, "lstm_macs": lstm, "core_over_rnn": sa_core / rnn, "core_over_lstm": sa_core / lstm,
                     "selfattn_full_layer_over_lstm": (sa_core + sa_proj) / lstm})
    # 연산량이 같아지는 n (핵심 항만): 2 n^2 d = c n d^2 -> n = c d / 2
    cross = {"core_vs_rnn_n_equals": d / 2, "core_vs_lstm_n_equals": 4 * d, "full_layer_vs_lstm_n_equals": "2n^2 d + 4 n d^2 = 8 n d^2 -> n = 2d"}
    # 경로 길이 (최대 경로 길이 = 모든 쌍이 서로의 출력에 영향을 줄 때까지 필요한 층 수)
    n = 64
    full = lambda n: torch.ones(n, n)
    def restricted(r):
        return lambda n: ((torch.arange(n)[:, None] - torch.arange(n)[None, :]).abs() <= r).float()
    def conv(k):
        return lambda n: ((torch.arange(n)[:, None] - torch.arange(n)[None, :]).abs() <= k // 2).float()
    def dilated_receptive_field(k, layers, n_pad=400):
        """중앙 위치의 수용 영역 크기. 층 j의 커널 간격 k^j (경계 효과를 피하려고 넉넉한 길이)."""
        c = n_pad // 2
        field = {c}
        for j in range(layers):
            step = k ** j
            field = {i + off * step for i in field for off in range(-(k // 2), k // 2 + 1)}
        return len(field)
    def dilated_layers_to_cover(k, n):
        L = 0
        while dilated_receptive_field(k, L) < n:
            L += 1
        return L
    path = {"n": n, "self_attention_layers": reach_layers(full, n),
            "restricted_radius_r": {str(r): {"layers": reach_layers(restricted(r), n), "ceil((n-1)/r)": math.ceil((n - 1) / r)} for r in (1, 2, 4, 8)},
            "conv_contiguous_k3": {"layers": reach_layers(conv(3), n), "ceil((n-1)/(k//2))": math.ceil((n - 1) / 1)},
            "conv_dilated_k3_layers": dilated_layers_to_cover(3, n), "dilated_k3_receptive_field_by_layer": [dilated_receptive_field(3, L) for L in range(1, 6)], "log_3(n)": math.log(n, 3), "recurrent_sequential_steps": n - 1}
    R["table1"] = {"ops": rows, "crossing": cross, "path": path}


# ------------------------------------------------------------ 6. 파라미터 수
TABLE3 = [  # (이름, N, d_model, d_ff, h, d_k, d_v, 논문 params(M) 또는 None, PPL, BLEU)
    ("base", 6, 512, 2048, 8, 64, 64, 65, 4.92, 25.8),
    ("A h=1", 6, 512, 2048, 1, 512, 512, None, 5.29, 24.9),
    ("A h=4", 6, 512, 2048, 4, 128, 128, None, 5.00, 25.5),
    ("A h=16", 6, 512, 2048, 16, 32, 32, None, 4.91, 25.8),
    ("A h=32", 6, 512, 2048, 32, 16, 16, None, 5.01, 25.4),
    ("B dk=16", 6, 512, 2048, 8, 16, 64, 58, 5.16, 25.1),
    ("B dk=32", 6, 512, 2048, 8, 32, 64, 60, 5.01, 25.4),
    ("C N=2", 2, 512, 2048, 8, 64, 64, 36, 6.11, 23.7),
    ("C N=4", 4, 512, 2048, 8, 64, 64, 50, 5.19, 25.3),
    ("C N=8", 8, 512, 2048, 8, 64, 64, 80, 4.88, 25.5),
    ("C d=256", 6, 256, 2048, 8, 32, 32, 28, 5.75, 24.5),
    ("C d=1024", 6, 1024, 2048, 8, 128, 128, 168, 4.66, 26.0),
    ("C dff=1024", 6, 512, 1024, 8, 64, 64, 53, 5.12, 25.4),
    ("C dff=4096", 6, 512, 4096, 8, 64, 64, 90, 4.75, 26.2),
    ("D drop=0.0", 6, 512, 2048, 8, 64, 64, None, 5.77, 24.6),
    ("D drop=0.2", 6, 512, 2048, 8, 64, 64, None, 4.95, 25.5),
    ("D ls=0.0", 6, 512, 2048, 8, 64, 64, None, 4.67, 25.3),
    ("D ls=0.2", 6, 512, 2048, 8, 64, 64, None, 5.47, 25.7),
    ("E learned PE", 6, 512, 2048, 8, 64, 64, None, 4.92, 25.7),
    ("big", 6, 1024, 4096, 16, 64, 64, 213, 4.33, 26.4),
]


def check_params():
    rows = []
    for name, N, d, dff, h, dk, dv, rep, ppl, bleu in TABLE3:
        nonemb = m.count_params(d, dff, N, 0, h, dk, dv, embeddings=False)
        r = {"name": name, "non_embedding": nonemb, "with_V37000_shared": nonemb + 37000 * d, "reported_M": rep}
        if rep is not None:
            emb_implied = rep * 1e6 - nonemb
            r["implied_embedding_M"] = emb_implied / 1e6
            r["implied_V"] = emb_implied / d
            r["implied_V_range_for_rounding"] = [(emb_implied - 0.5e6) / d, (emb_implied + 0.5e6) / d]
            r["gap_vs_V37000_M"] = rep - (nonemb + 37000 * d) / 1e6
        rows.append(r)
    # 어휘 크기별 base 총합
    base_tot = {str(V): m.count_params(512, 2048, 6, V) / 1e6 for V in (32000, 32768, 37000, 40000, 41000)}
    big_tot = {str(V): m.count_params(1024, 4096, 6, V, h=16) / 1e6 for V in (32000, 32768, 37000, 40000, 41000)}
    # 공유하지 않은 경우
    untied = {"base_V37000_untied_M": m.count_params(512, 2048, 6, 37000, tie=False) / 1e6, "big_V37000_untied_M": m.count_params(1024, 4096, 6, 37000, h=16, tie=False) / 1e6}
    # 편향을 쓰는 경우의 증가량
    bias_extra = (m.count_params(512, 2048, 6, 37000, attn_bias=True) - m.count_params(512, 2048, 6, 37000)) / 1e6
    # 최소제곱: 모든 보고된 행에서 공통 V를 구함 (행마다 d가 다르므로 가중)
    xs = np.array([r["implied_embedding_M"] for r in rows if "implied_V" in r])
    ds = np.array([row[2] for row, r in zip(TABLE3, rows) if "implied_V" in r], dtype=float)
    V_ls = float((xs * 1e6 * ds).sum() / (ds ** 2).sum())
    R["params"] = {"rows": rows, "base_total_by_V_M": base_tot, "big_total_by_V_M": big_tot, "untied": untied, "attn_bias_extra_base_M": bias_extra,
                   "common_V_least_squares": V_ls,
                   "learned_pe_extra_if_len5000_M": 5000 * 512 / 1e6,
                   "base_nonembedding_breakdown": {"attention_module": m.attention_params(512, 8, 64, 64), "ffn": 2 * 512 * 2048 + 2048 + 512, "layer_norm": 1024,
                                                   "encoder_layer": m.attention_params(512, 8, 64, 64) + 2 * 512 * 2048 + 2048 + 512 + 2 * 1024,
                                                   "decoder_layer": 2 * m.attention_params(512, 8, 64, 64) + 2 * 512 * 2048 + 2048 + 512 + 3 * 1024}}


# ------------------------------------------------------------ 7. Table 2 FLOPs
def check_flops():
    tf = {"K80": 2.8, "K40": 3.7, "M40": 6.0, "P100": 9.5}
    base = 12 * 3600 * 8 * tf["P100"] * 1e12
    big = 3.5 * 24 * 3600 * 8 * tf["P100"] * 1e12
    base_steps = 100_000 * 0.4 * 8 * tf["P100"] * 1e12
    big_steps = 300_000 * 1.0 * 8 * tf["P100"] * 1e12
    # 6 * 파라미터 * 토큰 추정: 한 스텝 원천 25000, 목표 25000 토큰. 인코더 토큰은 인코더 층 + 임베딩 조회(곱셈 없음), 디코더 토큰은 디코더 층 + 출력 투영
    def sixpd(d, dff, h, N, V, steps):
        enc = N * (m.attention_params(d, h, d // h, d // h) + 2 * d * dff)
        dec = N * (2 * m.attention_params(d, h, d // h, d // h) + 2 * d * dff) + V * d  # V d: softmax 앞 선형 변환
        per_step = 6 * 25000 * (enc + dec)
        return per_step * steps, per_step
    b6, bstep = sixpd(512, 2048, 8, 6, 37000, 100_000)
    g6, gstep = sixpd(1024, 4096, 16, 6, 37000, 300_000)
    # 어텐션 점수 항(n^2 d): 문장 길이 n ~ 30 가정이라 작음. 길이 n, 문장 수 25000/n
    def attn_extra(d, N, n, steps):
        sents = 25000 / n
        per_sent = N * (2 * n * n * d) * 1 + N * (2 * (2 * n * n * d)) + N * (2 * n * n * d)  # 인코더 self, 디코더 self + 크로스(2), 대략
        return 6 * sents * per_sent * steps
    R["flops"] = {
        "base_12h_8gpu_9.5T": base, "big_3.5d_8gpu_9.5T": big, "paper_base": 3.3e18, "paper_big": 2.3e19,
        "base_ratio_to_paper": base / 3.3e18, "big_ratio_to_paper": big / 2.3e19,
        "base_from_steps_100k_x_0.4s": base_steps, "big_from_steps_300k_x_1.0s": big_steps,
        "base_hours_from_steps": 100_000 * 0.4 / 3600, "big_days_from_steps": 300_000 * 1.0 / 86400,
        "sixPD_base_total": b6, "sixPD_big_total": g6, "sixPD_base_over_stated_flops": b6 / base, "sixPD_big_over_stated_flops": g6 / big,
        "attn_score_extra_base_n30": attn_extra(512, 6, 30, 100_000), "attn_score_extra_big_n30": attn_extra(1024, 6, 30, 300_000),
        "p100_peak_fp32_sxm2_T": 10.6, "p100_peak_fp32_pcie_T": 9.3,
        "tflops_assumption_over_sxm2_peak": 9.5 / 10.6,
        "cost_ratio_big_vs_convs2s_single_enfr": 2.3e19 / 1.5e20, "cost_ratio_big_vs_gnmt_rl_single_enfr": 2.3e19 / 1.4e20,
        "cost_ratio_base_vs_convs2s_single_ende": 3.3e18 / 9.6e18, "cost_ratio_big_vs_convs2s_single_ende": 2.3e19 / 9.6e18,
        "bleu_margins": {"ende_big_minus_best_ensemble_convs2s": 28.4 - 26.36, "ende_base_minus_best_ensemble": 27.3 - 26.36,
                         "enfr_big_minus_best_single_moe_v7_41.8": 41.8 - 40.56, "enfr_big_minus_best_single_moe_v1_41.0": 41.0 - 40.56,
                         "enfr_big_v7_minus_best_ensemble_convs2s": 41.8 - 41.29, "enfr_big_v1_minus_best_ensemble_convs2s": 41.0 - 41.29}}


# ------------------------------------------------------------ 8. label smoothing, Table 3 재계산
def check_ls_and_table3():
    V, eps = 37000, 0.1
    q = torch.full((V,), eps / V, dtype=torch.float64)
    q[0] += 1 - eps  # 정답 토큰 0
    # 최소 평활 손실의 최소해는 p = q. 그 점의 기울기(p - q)는 0이고, 맞춤 분포 p=q 에서의 단일 정답 NLL:
    p_star = q[0].item()
    floor_nll = -math.log(p_star)
    # 같은 모델의 균일 불확실 비율: PPL 하한 = 1/p_star (정답 토큰 기준, 학습 데이터에서 완벽히 맞췄을 때)
    # Table 3 (D) 재계산
    rows = {n: (ppl, bleu) for n, *_, ppl, bleu in TABLE3}
    ppl = np.array([t[8] for t in TABLE3]); bleu = np.array([t[9] for t in TABLE3])
    from scipy.stats import spearmanr, pearsonr
    rho = spearmanr(ppl, bleu)
    pr = pearsonr(np.log(ppl), bleu)
    base = rows["base"]
    deltas = {n: {"dPPL": round(v[0] - base[0], 2), "dBLEU": round(v[1] - base[1], 1)} for n, v in rows.items()}
    R["ls_table3"] = {"V": V, "eps": eps, "p_star_correct": p_star, "min_nll_nats": floor_nll, "min_ppl_on_train_one_hot": math.exp(floor_nll),
                      "min_nll_if_eps_0.2": -math.log(0.2 / V + 0.8),
                      "grad_at_minimizer_max_abs": (torch.softmax(torch.log(q), 0) - q).abs().max().item(),
                      "spearman_ppl_bleu_20rows": {"rho": rho.statistic, "p": rho.pvalue},
                      "pearson_logppl_bleu": {"r": pr.statistic, "p": pr.pvalue}, "n_rows": len(ppl),
                      "deltas_vs_base": deltas,
                      "bleu_resolution": "BLEU은 소수 첫째 자리(0.1)까지만 보고되고 행마다 단일 실행, 시드 없음"}


if __name__ == "__main__":
    torch.set_num_threads(1)
    for f in (check_variance, check_saturation, check_multihead, check_pe, check_table1, check_params, check_flops, check_ls_and_table3):
        f()
        print("done", f.__name__)
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("wrote", OUT)
