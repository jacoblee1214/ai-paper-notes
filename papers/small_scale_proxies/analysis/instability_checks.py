"""small_scale_proxies: 학습 없이 확인하는 식과 성질 (초기화 시점 순전파·역전파, 최대 10스텝의 닫힌 식 갱신).
 A. attention logit이 q,k 가중치 크기의 4승 분산(표준편차 2승)으로 커지는가, softmax 엔트로피가 얼마나 무너지는가
 B. qk-layernorm이 logit을 어떻게 묶는가 (가중치 크기 불변, 상한 sqrt(d_h) * g_q * g_k)
 C. 그림 10의 g(z)=kappa z/RMS(z) 이식에서 logit 크기가 kappa인가 kappa^2인가
 D. 부록 C 식 (6) layernorm 기울기를 autograd와 대조하고, 입력 크기에 대해 -1차 동차인지 확인
 E. z-loss 기울기 식을 autograd와 대조, 균일 이동 방향의 기울기
 F. AdamW epsilon: 기울기 RMS가 eps 근처일 때 갱신 RMS (10스텝, 편향 보정 포함)
 G. 분리/결합 weight decay: 시간 상수와 평형 가중치 RMS (닫힌 식)
실행(저장소 루트에서): OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 tools/memguard.sh 1024 .venv/bin/python -I small_scale_proxies/analysis/instability_checks.py
의존: torch, numpy. 학습 없음, 가중치 갱신 없음, CPU. 차원은 d=256, d_h=64, L=256, 배치 2.
"""
import json
import math
import resource
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(1)
torch.manual_seed(0)
ROOT = Path(__file__).resolve().parents[1]
R = {}

def entropy_stats(logits):
    """logits: [B,H,L,L] 인과 마스크 적용 후 softmax. 행별 엔트로피 평균(정규화: log(허용 길이)로 나눔)과 최대 확률 평균."""
    B, H, L, _ = logits.shape
    mask = torch.tril(torch.ones(L, L, dtype=torch.bool))
    lg = logits.masked_fill(~mask, float("-inf"))
    p = torch.softmax(lg.double(), -1)
    ent = -(p * torch.log(p.clamp_min(1e-300))).sum(-1)               # [B,H,L]
    norm = torch.log(torch.arange(1, L + 1, dtype=torch.double))       # 행 i는 i+1개 위치를 볼 수 있음
    rows = slice(8, None)                                              # 첫 몇 행은 허용 길이가 너무 짧아 제외
    return float((ent[..., rows] / norm[rows]).mean()), float(p.max(-1).values[..., rows].mean())

def trunc_normal_fanin(shape, fan_in):
    """Flax variance_scaling(1.0, fan_in, truncated_normal): 절단 정규분포의 분산이 1/fan_in이 되도록 보정."""
    std = math.sqrt(1.0 / fan_in) / 0.87962566103423978
    return torch.nn.init.trunc_normal_(torch.empty(shape), std=std, a=-2 * std, b=2 * std)

d, H, dh, L, B = 256, 4, 64, 256, 2
x = torch.randn(B, L, d)
x = x / x.pow(2).mean(-1, keepdim=True).sqrt()      # 사전 정규화 뒤 단위 RMS 입력
Wq, Wk = trunc_normal_fanin((d, H * dh), d), trunc_normal_fanin((d, H * dh), d)
print("가중치 RMS (초기화)", float(Wq.pow(2).mean().sqrt()), "목표", 1 / math.sqrt(d))

def attn_logits(Wq_, Wk_, qk_ln=False, gq=1.0, gk=1.0):
    q = (x @ Wq_).view(B, L, H, dh).transpose(1, 2)
    k = (x @ Wk_).view(B, L, H, dh).transpose(1, 2)
    if qk_ln:
        ln = lambda t: torch.nn.functional.layer_norm(t, (dh,), eps=1e-6)
        q, k = gq * ln(q), gk * ln(k)
    return q @ k.transpose(-1, -2) / math.sqrt(dh)

# ---- A, B
rowsA = []
for s in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
    for qk_ln in (False, True):
        lg = attn_logits(Wq * s, Wk * s, qk_ln)
        e, pm = entropy_stats(lg)
        rowsA.append({"s": s, "qk_ln": qk_ln, "max_logit": float(lg.max()), "logit_std": float(lg.std()), "ent_norm": round(e, 4), "mean_max_p": round(pm, 4)})
R["A_B_scale_sweep"] = rowsA
no = [r for r in rowsA if not r["qk_ln"]]
slope = np.polyfit(np.log([r["s"] for r in no]), np.log([r["logit_std"] for r in no]), 1)[0]
R["A_logit_std_vs_weight_scale_slope"] = float(slope)
print("A. 가중치 배율 s에 대한 logit 표준편차의 로그-로그 기울기 =", round(slope, 3), "(식: 2)")
for r in rowsA:
    if r["s"] in (1, 4, 16, 64, 256): print("  ", r)
ln_rows = [r for r in rowsA if r["qk_ln"]]
R["B_qkln_max_logit_range"] = [min(r["max_logit"] for r in ln_rows), max(r["max_logit"] for r in ln_rows)]
print("B. qk-layernorm 최대 logit 범위(s=1..256 전체):", R["B_qkln_max_logit_range"], " 상한 sqrt(d_h) =", math.sqrt(dh))
# 이득 g를 키우면 상한이 g_q g_k sqrt(d_h)로 같이 커지는지
gain_rows = []
for g in (1.0, 4.0, 16.0):
    lg = attn_logits(Wq, Wk, True, g, g)
    gain_rows.append({"g": g, "max_logit": float(lg.max()), "bound": g * g * math.sqrt(dh)})
R["B_gain"] = gain_rows
print("B. 이득 g:", gain_rows)

# ---- C: 그림 10 이식 g(z)=kappa z/RMS(z) (q, k 둘 다에 적용했다고 읽을 때)
rowsC = []
for kappa in [1, 3, 10, 100, 1000, 10000]:
    q = torch.randn(B, H, L, dh).double(); k = torch.randn(B, H, L, dh).double()
    gq = kappa * q / q.pow(2).mean(-1, keepdim=True).sqrt()
    gk = kappa * k / k.pow(2).mean(-1, keepdim=True).sqrt()
    lg = gq @ gk.transpose(-1, -2) / math.sqrt(dh)
    e, pm = entropy_stats(lg)
    rowsC.append({"kappa": kappa, "max_logit": float(lg.max()), "std_logit": float(lg.std()), "max_over_kappa": float(lg.max()) / kappa,
                  "max_over_kappa2": float(lg.max()) / kappa ** 2, "ent_norm": round(e, 4), "mean_max_p": round(pm, 4)})
R["C_transplant_both"] = rowsC
print("C. g(z)를 q와 k 둘 다에 적용 (무작위 q,k):")
for r in rowsC: print("  ", {k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in r.items()})
# q에만 적용하면 logit은 kappa 규모
rowsC1 = []
for kappa in [10, 1000]:
    q = torch.randn(B, H, L, dh).double(); k = torch.randn(B, H, L, dh).double()
    gq = kappa * q / q.pow(2).mean(-1, keepdim=True).sqrt()
    lg = gq @ k.transpose(-1, -2) / math.sqrt(dh)
    rowsC1.append({"kappa": kappa, "std_logit": float(lg.std()), "max_logit": float(lg.max())})
R["C_transplant_q_only"] = rowsC1
print("C'. q에만 적용:", rowsC1)

# ---- D: layernorm 기울기 식 (6)
n = 512
xx = torch.randn(n, dtype=torch.double); xx = xx - xx.mean()
alpha = torch.rand(n, dtype=torch.double) + 0.5
eps_ln = 1e-6
gz = torch.randn(n, dtype=torch.double)            # 위에서 오는 dl/dz
def ln_eq1(v):
    m = v.pow(2).mean() + eps_ln
    return alpha * v / m.sqrt()
xv = xx.clone().requires_grad_(True)
(ln_eq1(xv) * gz).sum().backward()
auto = xv.grad.clone()
m = xx.pow(2).mean() + eps_ln
closed = (alpha * gz - (alpha * gz * xx).sum() / (n * m) * xx) / m.sqrt()   # 식 (6)
err6 = float((auto - closed).abs().max())
# 논문 식 (6)을 글자 그대로(안쪽 항이 x를 곱함, 계수 1/(n m^(1/2)))와 x를 m^(1/2)로 나눈 정규화 입력으로 읽은 두 가지
lit = (alpha * gz - (gz * alpha * xx).sum() / (n * m.sqrt()) * xx) / m.sqrt()
lit_norm = (alpha * gz - (gz * alpha * xx).sum() / (n * m.sqrt()) * (xx / m.sqrt())) / m.sqrt()
err6_lit = float((auto - lit).abs().max()); err6_litnorm = float((auto - lit_norm).abs().max())
# 입력 RMS가 10인 경우(m ~ 100)에서 같은 비교: 글자 그대로의 (6)은 m=1 근처에서만 맞는다
x10 = (xx * 10).clone().requires_grad_(True); (ln_eq1(x10) * gz).sum().backward(); m10 = x10.detach().pow(2).mean() + eps_ln
lit10 = (alpha * gz - (gz * alpha * x10.detach()).sum() / (n * m10.sqrt()) * x10.detach()) / m10.sqrt()
lit10n = (alpha * gz - (gz * alpha * x10.detach()).sum() / (n * m10.sqrt()) * (x10.detach() / m10.sqrt())) / m10.sqrt()
err6_lit10 = float((x10.grad - lit10).abs().max() / x10.grad.abs().max()); err6_litnorm10 = float((x10.grad - lit10n).abs().max() / x10.grad.abs().max())
# 입력 크기 s배에서 기울기 -1차 동차
hom = []
for s in (1.0, 10.0, 100.0, 1000.0):
    xs = (xx * s).clone().requires_grad_(True)
    (ln_eq1(xs) * gz).sum().backward()
    hom.append({"s": s, "grad_norm": float(xs.grad.norm()), "ratio_to_s1": float(xs.grad.norm() / auto.norm())})
R["D_ln_grad"] = {"max_abs_err_eq6_vs_autograd": err6, "err_literal_eq6_raw_x": err6_lit, "err_literal_eq6_normalized_x": err6_litnorm, "rel_err_literal_rms10": err6_lit10, "rel_err_normalized_rms10": err6_litnorm10, "homogeneity": hom}
print("D. 유도한 식(계수 1/(n m)) vs autograd 최대 오차 =", err6, "| 논문 식 (6) 글자 그대로(x 원본):", err6_lit, "| x를 sqrt(m)로 나눈 읽기:", err6_litnorm, "| RMS 10 입력의 상대 오차(글자 그대로/정규화 읽기):", err6_lit10, err6_litnorm10)
print("D. 입력 크기 배율 s에 대한 기울기 노름 비:", [(h["s"], round(h["ratio_to_s1"], 5)) for h in hom], "(1/s 이면 일치)")

# ---- E: z-loss
V = 2048
y = torch.randn(V, dtype=torch.double) * 3
target = 7
c_z = 1e-4
def total_loss(y_, c=c_z):
    logZ = torch.logsumexp(y_, 0)
    return -(y_[target] - logZ) + c * logZ ** 2
yv = y.clone().requires_grad_(True); total_loss(yv).backward()
p = torch.softmax(y, 0); onehot = torch.zeros(V, dtype=torch.double); onehot[target] = 1
logZ0 = torch.logsumexp(y, 0)
closedE = (p - onehot) + 2 * c_z * logZ0 * p
errE = float((yv.grad - closedE).abs().max())
# 균일 이동 y + t*1 : CE는 불변, z-loss는 c (logZ + t)^2
ts = [-50.0, -10.0, 0.0, 10.0, 50.0]
shift = [{"t": t, "CE": float(-(torch.log_softmax(y + t, 0)[target])), "zloss": float(c_z * (torch.logsumexp(y + t, 0)) ** 2)} for t in ts]
# 합성 기울기의 1-방향 성분
sum_ce = float((p - onehot).sum()); sum_z = float((2 * c_z * logZ0 * p).sum())
ratio_rows = []
for shiftv in (0.0, 10.0, -10.0, -50.0, -100.0):
    yy = y + shiftv
    pp = torch.softmax(yy, 0); lz = torch.logsumexp(yy, 0)
    ce_g = (pp - onehot).norm(); z_g = (2 * c_z * lz * pp).norm()
    ratio_rows.append({"shift": shiftv, "logZ": float(lz), "z_over_ce_grad_norm": float(z_g / ce_g)})
R["E_zloss"] = {"max_abs_err": errE, "ce_grad_sum": sum_ce, "zloss_grad_sum": sum_z, "target_sum_2c_logZ": float(2 * c_z * logZ0), "shift": shift, "ratio": ratio_rows}
print("E. z-loss 기울기 식 vs autograd 최대 오차 =", errE, "| CE 기울기 합", sum_ce, "| z-loss 기울기 합", sum_z, "= 2c*logZ =", float(2 * c_z * logZ0))
print("E. 균일 이동에서 z-loss/CE 기울기 노름비:", [(r["logZ"].__round__(1), round(r["z_over_ce_grad_norm"], 5)) for r in ratio_rows])

# ---- F: AdamW epsilon (10스텝, 편향 보정). 무작위 기울기, 평균 0 잡음 및 일정 부호
def adam_updates(grads, b1=0.9, b2=0.95, eps=1e-8):
    m = np.zeros_like(grads[0]); v = np.zeros_like(grads[0]); out = []
    for t, g in enumerate(grads, 1):
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        out.append((m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps))
    return out
rng = np.random.default_rng(0)
rowsF = []
for gr in [1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-12]:
    gs_noise = [gr * rng.standard_normal(200000) for _ in range(10)]
    u_noise = adam_updates(gs_noise)[-1]
    gs_const = [np.full(8, gr) for _ in range(10)]
    u_const = adam_updates(gs_const)[-1][0]
    rowsF.append({"grad_rms": gr, "update_rms_noise_step10": float(np.sqrt((u_noise ** 2).mean())), "update_const_grad_step10": float(u_const),
                  "const_closed_form_g_over_g_plus_eps": gr / (gr + 1e-8)})
R["F_adam_eps"] = rowsF
print("F. 기울기 RMS -> 갱신 RMS (eps=1e-8, 10스텝):")
for r in rowsF: print("  ", {k_: float(f"{v:.4g}") for k_, v in r.items()})

# ---- G: weight decay 분리 vs 결합 (닫힌 식)
rowsG = []
lam_ind, lam_c = 1e-4, 0.1
for eta in [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]:
    rate_ind = lam_ind                    # 단계당 감쇠율 s_t * lam
    rate_cpl = eta * lam_c                # 단계당 감쇠율 s_t * eta * lam
    rowsG.append({"eta": eta, "decay_per_step_independent": rate_ind, "decay_per_step_coupled": rate_cpl,
                  "tau_steps_independent": 1 / rate_ind, "tau_steps_coupled": 1 / rate_cpl,
                  "eq_rms_independent_per_u": eta / math.sqrt(2 * rate_ind), "eq_rms_coupled_per_u": eta / math.sqrt(2 * rate_cpl)})
R["G_wd"] = rowsG
print("G. eta, 단계당 감쇠율(분리/결합), 평형 RMS/u(분리/결합), 시간 상수(분리/결합):")
for r in rowsG:
    print(f"   eta={r['eta']:.0e}  decay {r['decay_per_step_independent']:.1e}/{r['decay_per_step_coupled']:.1e}  eqRMS/u {r['eq_rms_independent_per_u']:.3g}/{r['eq_rms_coupled_per_u']:.3g}  tau {r['tau_steps_independent']:.3g}/{r['tau_steps_coupled']:.3g}")
print("   두 방식이 같아지는 eta =", lam_ind / lam_c)

# ---- H: bfloat16 해상도 (논문은 bf16 학습; NanoDO는 bf16 einsum 결과를 fp32로 올려 softmax). 추측용 산수
rowsH = []
for v in (10.0, 100.0, 1e3, 1e4, 1e5):
    t = torch.tensor(v, dtype=torch.bfloat16)
    nxt = torch.nextafter(t, torch.tensor(float("inf"), dtype=torch.bfloat16))
    rowsH.append({"logit": v, "bf16_spacing": float(nxt) - float(t)})
R["H_bf16_spacing"] = rowsH
print("H. bf16에서 logit 값 근처의 표현 간격:", [(r["logit"], r["bf16_spacing"]) for r in rowsH])

peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6 if hasattr(resource, "getrusage") else None
R["peak_rss_mb_getrusage"] = peak_mb
print("peak RSS MB (getrusage):", round(peak_mb, 1))
(ROOT / "analysis" / "instability_checks_results.json").write_text(json.dumps(R, indent=1))
