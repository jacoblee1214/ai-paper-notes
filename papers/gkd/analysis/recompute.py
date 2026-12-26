"""GKD 논문 수치의 재계산과 최소 구현의 정확한 수치. 결과는 recompute_results.json.

  1. 논문 Figure 6, 7(히트맵 수치를 그림에서 옮김)의 순서 주장 점검과 GSM8K 표본 오차(Wilson, 비짝 z)
  2. 부록 A.2 표본 추출 오버헤드 산술(학생/교사 크기 비, 암시되는 디코딩 비효율 kappa)
  3. 학습 스텝 대 데이터 크기(에포크) 산술
  4. 최소 구현의 열거 결과: 연쇄 법칙, 온정책 값, 기울기 분해, 문맥 무시 학생의 정지점

학습 없음, 표본 평균 없음. 실행: python recompute.py (수 초 안, 메모리 수십 MB)
"""
import json
import math
from pathlib import Path

import torch

import minimal_impl as M

torch.set_default_dtype(torch.float64)
OUT = {}

# ---------------------------------------------------------------------------
# 1. 논문 표(그림에서 옮긴 수치)
# ---------------------------------------------------------------------------
COLS = ["Forward KL", "JSD(0.1)", "JSD(0.5)", "JSD(0.9)", "Reverse KL"]
FIG6_SMALL = {"100": [0.55, 0.85, 0.77, 0.79, 0.46], "50": [0.50, 0.71, 0.57, 0.43, 0.38], "0": [0.08, 0.28, 0.26, 0.29, 0.27]}
FIG6_BASE = {"100": [0.55, 0.71, 0.58, 0.58, 0.47], "50": [0.52, 0.48, 0.54, 0.40, 0.34], "0": [0.22, 0.38, 0.17, 0.11, 0.02]}
FIG7_GSM = {"100": [8.8, 7.6, 7.0, 6.7, 8.0], "50": [6.8, 6.2, 6.4, 5.9, 6.9], "0": [4.7, 5.1, 5.1, 5.0, 5.7]}


def monotone_in_lambda(tab):
    return [tab["100"][j] >= tab["50"][j] >= tab["0"][j] for j in range(5)]


OUT["fig6_small_lambda_monotone"] = monotone_in_lambda(FIG6_SMALL)
OUT["fig6_base_lambda_monotone"] = monotone_in_lambda(FIG6_BASE)
OUT["fig7_gsm8k_lambda_monotone"] = monotone_in_lambda(FIG7_GSM)
OUT["monotone_columns_total"] = sum(sum(v) for v in [OUT["fig6_small_lambda_monotone"], OUT["fig6_base_lambda_monotone"], OUT["fig7_gsm8k_lambda_monotone"]])
OUT["monotone_columns_of"] = 15


def wilson(p, n, z=1.959964):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def two_prop_z(p1, p2, n):
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    return (p1 - p2) / se, se


N_GSM = 1319  # GSM8K 테스트 분할 문항 수(논문 본문에는 없음. 공개 데이터셋 설명 기준, 이 분석에서 직접 확인하지는 못함)
BASE_T5BASE = 10.16  # Figure 7 캡션: 증류 전 T5-base 정확도(%)
gsm = {}
for lam in ("100", "50", "0"):
    for j, c in enumerate(COLS):
        acc = (BASE_T5BASE + FIG7_GSM[lam][j]) / 100
        lo, hi = wilson(acc, N_GSM)
        gsm[f"lam{lam}|{c}"] = {"acc_pct": round(acc * 100, 2), "wilson95_pct": [round(lo * 100, 2), round(hi * 100, 2)]}
OUT["gsm8k_t5base_n1319_wilson"] = gsm
pairs = [
    ("lam100 fwd vs lam0 fwd", "100", 0, "0", 0),
    ("lam100 fwd vs lam100 JSD(0.1)", "100", 0, "100", 1),
    ("lam100 fwd vs lam100 rev", "100", 0, "100", 4),
    ("lam100 rev vs lam0 rev", "100", 4, "0", 4),
    ("lam50 fwd vs lam0 fwd", "50", 0, "0", 0),
]
zs = {}
for name, l1, j1, l2, j2 in pairs:
    p1 = (BASE_T5BASE + FIG7_GSM[l1][j1]) / 100
    p2 = (BASE_T5BASE + FIG7_GSM[l2][j2]) / 100
    z, se = two_prop_z(p1, p2, N_GSM)
    zs[name] = {"diff_pt": round((p1 - p2) * 100, 2), "unpaired_se_pt": round(se * 100, 2), "z_unpaired": round(z, 2)}
OUT["gsm8k_t5base_unpaired_z"] = zs
OUT["gsm8k_note"] = "비짝 z는 같은 문항을 쓰는 짝지음(McNemar)보다 보수적이다. 3시드 평균은 시드 잡음만 줄이고 문항 표본 오차는 줄이지 못한다. 불일치 문항 수가 없어 McNemar는 계산하지 못했다."

# ---------------------------------------------------------------------------
# 2. 부록 A.2 표본 추출 오버헤드
# ---------------------------------------------------------------------------
params = {"small": 77e6, "base": 250e6, "large": 800e6, "XL": 3e9}
paper_ratio = {"small": 38, "base": 12, "large": 3.8}
paper_overhead = {"small": 1.8, "base": 2.0, "large": 2.2}
ov = {}
for k in ("small", "base", "large"):
    ratio_calc = params["XL"] / params[k]
    ov[k] = {
        "ratio_paper": paper_ratio[k],
        "ratio_from_param_counts": round(ratio_calc, 2),
        "overhead_paper": paper_overhead[k],
        "implied_kappa": round(M.implied_decode_penalty(paper_ratio[k], paper_overhead[k]), 2),
        "fixed_flop_model_overhead_if_kappa_1": round(1 + 2 * 1 / (2 * paper_ratio[k] + 6), 4),
    }
OUT["appendix_A2_sampling_overhead"] = ov
OUT["palm_540b_over_t5_small"] = round(540e9 / params["small"], 0)

# ---------------------------------------------------------------------------
# 3. 스텝 수 대 데이터 크기
# ---------------------------------------------------------------------------
ep = {}
ep["xsum_steps_x_batch"] = 40000 * 32
ep["xsum_full_train_from_subsample_fractions"] = [1000 / 0.005, 10000 / 0.05, 50000 / 0.25]
ep["xsum_epochs_full"] = round(40000 * 32 / 200000, 2)
ep["xsum_epochs_on_1K_subsample"] = round(40000 * 32 / 1000, 1)
ep["gsm8k_steps_x_batch"] = 40000 * 32
ep["gsm8k_epochs_over_5p3K_cot_pairs"] = round(40000 * 32 / 5300, 1)
OUT["epochs"] = ep

# ---------------------------------------------------------------------------
# 4. 최소 구현의 열거 수치
# ---------------------------------------------------------------------------
exact = {}
sp = M.Space(3, 3)
g = torch.Generator().manual_seed(2)
thT = sp.random_theta(g)
thS = [t.clone().requires_grad_(True) for t in sp.random_theta(g)]
rT, rS = sp.logp_rows(thT), sp.logp_rows(thS)
lT, lS = sp.seq_logp(rT), sp.seq_logp(rS)
fwd, rev = M.seq_kl(lT, lS).item(), M.seq_kl(lS, lT).item()
gT = M.token_div_per_seq(sp, rT, rS, "fkl")
gS = M.token_div_per_seq(sp, rT, rS, "rkl")
exact["random_V3_L3"] = {
    "n_sequences": sp.S,
    "seq_forward_kl": fwd,
    "seq_reverse_kl": rev,
    "token_sum_fkl_under_teacher_prefixes": (lT.exp() * gT).sum().item(),
    "token_sum_rkl_under_student_prefixes": (lS.exp() * gS).sum().item(),
    "gkd_onpolicy_forward_kl_value": (lS.exp() * gT).sum().item(),
    "gkd_onpolicy_reverse_kl_value_equals_seq_reverse_kl": (lS.exp() * gS).sum().item(),
}
exact["random_V3_L3"]["chain_rule_max_abs_err"] = max(
    abs(exact["random_V3_L3"]["token_sum_fkl_under_teacher_prefixes"] - fwd),
    abs(exact["random_V3_L3"]["token_sum_rkl_under_student_prefixes"] - rev),
)
full = M.flat_grad(M.grad_of(M.seq_kl(lS, lT), thS))
gkd = M.flat_grad(M.grad_of(M.gkd_loss(sp, rT, rS, "rkl", 1.0), thS))
fut = M.flat_grad(M.grad_of(M.future_term_loss(sp, rT, rS), thS))
exact["reverse_kl_gradient_decomposition"] = {
    "norm_full_sequence_gradient": full.norm().item(),
    "norm_gkd_onpolicy_gradient": gkd.norm().item(),
    "norm_future_term": fut.norm().item(),
    "max_abs_residual_full_minus_gkd_minus_future": (full - gkd - fut).abs().max().item(),
    "cosine_gkd_vs_full": float(torch.dot(gkd, full) / (gkd.norm() * full.norm())),
}
g_on = M.grad_of(M.gkd_loss(sp, rT, rS, "fkl", 1.0), thS)
g_seq = M.grad_of(M.seq_kl(lT, lS), thS)
exact["forward_kl_gradient_onpolicy_vs_sequence_by_position"] = [(a - b).abs().max().item() for a, b in zip(g_on, g_seq)]

# 일반화 JSD의 극한
P = torch.softmax(torch.tensor([0.5, -0.2, 1.1, 0.0, -0.9, 0.3]), -1)
Q = torch.softmax(torch.tensor([-0.4, 0.8, 0.1, 0.6, 0.2, -1.0]), -1)
lp, lq = P.log(), Q.log()
fk, rk = M.kl_rows(lp, lq).item(), M.kl_rows(lq, lp).item()
lim = {"KL(P||Q)": fk, "KL(Q||P)": rk, "rows": []}
for b in (1e-1, 1e-2, 1e-3, 1e-4):
    lim["rows"].append({
        "beta": b,
        "JSD(b)/b": M.jsd_rows(lp, lq, b).item() / b,
        "JSD(1-b)/b": M.jsd_rows(lp, lq, 1 - b).item() / b,
    })
OUT_J = lim
exact["jsd_limits"] = lim

# 문맥을 보지 못하는 학생과 이봉 교사
sp2 = M.Space(3, 2)
th1 = torch.tensor([[0.0, 0.0, -3.0]])
th2 = torch.tensor([[3.0, 0.0, -3.0], [0.0, 3.0, -3.0], [0.0, 0.0, 0.0]])
rows = sp2.logp_rows([th1, th2])
joint = (rows[0][0][:, None] + rows[1]).detach()
pj = joint.exp()
marg = torch.stack([pj.sum(1), pj.sum(0)])
q1g, q2g = M.gkd_reverse_blind_fixed_point(sp2, rows)
qg = torch.stack([q1g, q2g])
a, b = M.meanfield_fixed_point(joint, torch.tensor([0.8, 0.1, 0.1]), torch.tensor([0.8, 0.1, 0.1]))
qm = torch.stack([a, b])
logT = sp2.seq_logp(rows)


def stats(q):
    fr = M.free_logits_from_probs(q)
    lq_ = M.seq_logp_of_blind(sp2, fr)
    return {
        "q_pos0": [round(x, 4) for x in q[0].tolist()],
        "q_pos1": [round(x, 4) for x in q[1].tolist()],
        "seq_reverse_kl": M.seq_kl(lq_, logT).item(),
        "seq_forward_kl": M.seq_kl(logT, lq_).item(),
        "mass_on_off_diagonal_(0,1)+(1,0)": (q[0, 0] * q[1, 1] + q[0, 1] * q[1, 0]).item(),
    }


exact["bimodal_teacher_blind_student"] = {
    "teacher_p_pos0": [round(x, 4) for x in rows[0][0].exp().tolist()],
    "teacher_mass_on_(0,0)+(1,1)": (pj[0, 0] + pj[1, 1]).item(),
    "teacher_mass_on_(0,1)+(1,0)": (pj[0, 1] + pj[1, 0]).item(),
    "forward_kl_minimizer_marginal_product": stats(marg),
    "reverse_kl_one_mode_local_minimum": stats(qm),
    "gkd_onpolicy_reverse_kl_fixed_point": stats(qg),
    "max_abs_diff_gkd_fixed_point_vs_marginal_product": (qg - marg).abs().max().item(),
}

OUT["exact_enumeration"] = exact

path = Path(__file__).with_name("recompute_results.json")
path.write_text(json.dumps(OUT, indent=1, ensure_ascii=False))
print(json.dumps({k: OUT[k] for k in ("monotone_columns_total", "gsm8k_t5base_unpaired_z", "appendix_A2_sampling_overhead", "epochs")}, indent=1, ensure_ascii=False))
print(json.dumps(OUT["exact_enumeration"], indent=1, ensure_ascii=False))
